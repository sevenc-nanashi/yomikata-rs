use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use tokenizers::{
    AddedToken, Tokenizer, models::wordpiece::WordPiece,
    pre_tokenizers::whitespace::WhitespaceSplit,
};
use tract_onnx::prelude::*;

const MAX_WORDPIECES: usize = 126; // The Python model uses 128 tokens, including [CLS] and [SEP].

#[derive(Deserialize)]
struct LabelEncoder {
    class_to_index: HashMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuriganaToken {
    pub surface: String,
    pub reading: Reading,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reading {
    Kana(String),
    Unknown,
    NotTarget,
}

pub struct Dbert {
    tokenizer: Tokenizer,
    model: Arc<TypedRunnableModel>,
    labels: Vec<String>,
    surface_ids: HashSet<u32>,
    cls: u32,
    sep: u32,
}

impl Dbert {
    /// Loads the tokenizer, labels, and ONNX model embedded at build time.
    #[cfg(any(feature = "bundle-int8", feature = "bundle-fp32"))]
    pub fn load_bundled() -> Result<Self> {
        #[cfg(feature = "bundle-fp32")]
        const BUNDLED_MODEL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/model.onnx"));
        #[cfg(not(feature = "bundle-fp32"))]
        const BUNDLED_MODEL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/model-int8.onnx"));

        Self::load_parts(
            include_bytes!(concat!(env!("OUT_DIR"), "/vocab.txt")),
            include_bytes!(concat!(env!("OUT_DIR"), "/added_tokens.json")),
            include_bytes!(concat!(env!("OUT_DIR"), "/label_encoder.json")),
            || {
                tract_onnx::onnx()
                    .model_for_read(&mut std::io::Cursor::new(BUNDLED_MODEL))
                    .context("load bundled ONNX model")
            },
        )
    }

    /// Loads the tokenizer, labels, and `model.onnx` from the bundle directory.
    pub fn load(bundle: impl AsRef<Path>) -> Result<Self> {
        let bundle = bundle.as_ref();
        Self::load_with_model(bundle, bundle.join("model.onnx"))
    }

    /// Loads the tokenizer and labels from the bundle directory with a separate ONNX model path.
    pub fn load_with_model(bundle: impl AsRef<Path>, model_path: impl AsRef<Path>) -> Result<Self> {
        let bundle = bundle.as_ref();
        let model_path = model_path.as_ref();
        let read = |filename| {
            let path = bundle.join(filename);
            fs::read(&path).with_context(|| format!("read {}", path.display()))
        };
        Self::load_parts(
            &read("vocab.txt")?,
            &read("added_tokens.json")?,
            &read("label_encoder.json")?,
            || {
                tract_onnx::onnx()
                    .model_for_path(model_path)
                    .with_context(|| format!("load {}", model_path.display()))
            },
        )
    }

    fn load_parts(
        vocab: &[u8],
        added_tokens: &[u8],
        label_encoder: &[u8],
        load_model: impl FnOnce() -> Result<InferenceModel>,
    ) -> Result<Self> {
        let vocab = WordPiece::read_bytes(vocab)
            .map_err(anyhow::Error::msg)
            .context("read vocab.txt")?;
        let wordpiece = WordPiece::builder()
            .vocab(vocab)
            .build()
            .map_err(anyhow::Error::msg)
            .context("load vocab.txt")?;
        let mut tokenizer = Tokenizer::new(wordpiece);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        let special = ["[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]"];
        for token in special {
            ensure!(
                tokenizer.token_to_id(token).is_some(),
                "missing token {token}"
            );
        }
        tokenizer.add_special_tokens(&special.map(|token| AddedToken::from(token, true)));

        let mut added: Vec<_> = serde_json::from_slice::<HashMap<String, u32>>(added_tokens)
            .context("parse added_tokens.json")?
            .into_iter()
            .collect();
        added.sort_unstable_by_key(|(_, id)| *id);
        tokenizer.add_tokens(
            &added
                .iter()
                .map(|(token, _)| AddedToken::from(token, false))
                .collect::<Vec<_>>(),
        );
        for (token, id) in added {
            ensure!(
                tokenizer.token_to_id(&token) == Some(id),
                "unexpected token ID for {token}"
            );
        }

        let encoder: LabelEncoder =
            serde_json::from_slice(label_encoder).context("parse label_encoder.json")?;
        let mut labels: Vec<_> = encoder.class_to_index.into_iter().collect();
        labels.sort_unstable_by_key(|(_, index)| *index);
        ensure!(!labels.is_empty(), "empty label encoder");
        let mut surface_ids = HashSet::new();
        for (expected, (label, index)) in labels.iter().enumerate() {
            ensure!(*index == expected, "unexpected label ID for {label}");
            if label != "<OTHER>" {
                let (surface, _) = label
                    .split_once(':')
                    .with_context(|| format!("invalid label {label}"))?;
                surface_ids.insert(
                    tokenizer
                        .token_to_id(surface)
                        .with_context(|| format!("missing surface token {surface}"))?,
                );
            }
        }
        let labels = labels.into_iter().map(|(label, _)| label).collect();
        let cls = tokenizer.token_to_id("[CLS]").context("missing [CLS]")?;
        let sep = tokenizer.token_to_id("[SEP]").context("missing [SEP]")?;

        let model = load_model()?;
        ensure!(
            model
                .input_outlets()?
                .iter()
                .map(|outlet| model.node(outlet.node).name.as_str())
                .eq(["input_ids", "attention_mask", "token_type_ids"]),
            "unexpected ONNX inputs"
        );
        let model = model.into_optimized()?.into_runnable()?;
        Ok(Self {
            tokenizer,
            model,
            labels,
            surface_ids,
            cls,
            sep,
        })
    }

    /// Returns the model's supported word surfaces in sorted order, with candidate readings in model label order.
    pub fn supported_words(&self) -> BTreeMap<&str, Vec<&str>> {
        let mut words = BTreeMap::<_, Vec<_>>::new();
        for label in &self.labels {
            if let Some((surface, kana)) = label.split_once(':') {
                words.entry(surface).or_default().push(kana);
            }
        }
        words
    }

    /// Returns one token per WordPiece, without the `##` continuation prefix.
    pub fn furigana(&self, words: &[&str]) -> Result<Vec<FuriganaToken>> {
        let encoding = self
            .tokenizer
            .encode(words, false)
            .map_err(anyhow::Error::msg)?;
        let ids = encoding.get_ids();
        let tokens = encoding.get_tokens();
        let ids = &ids[..ids.len().min(MAX_WORDPIECES)];
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let model_ids: Vec<_> = [self.cls]
            .into_iter()
            .chain(ids.iter().copied())
            .chain([self.sep])
            .map(i64::from)
            .collect();
        let len = model_ids.len();
        let out = self.model.run(tvec![
            Tensor::from_shape(&[1, len], &model_ids)?.into(),
            Tensor::from_shape(&[1, len], &vec![1i64; len])?.into(),
            Tensor::from_shape(&[1, len], &vec![0i64; len])?.into(),
        ])?;
        let [logits] = out.as_slice() else {
            anyhow::bail!("expected one model output")
        };
        ensure!(
            logits.shape() == [1, len, self.labels.len()],
            "unexpected logits shape: {:?}",
            logits.shape()
        );
        let logits = logits.try_as_plain_ram()?.as_slice::<f32>()?;
        let mut result = Vec::with_capacity(ids.len());
        for ((&id, token), scores) in ids
            .iter()
            .zip(tokens)
            .zip(logits.chunks_exact(self.labels.len()).skip(1))
        {
            if id == self.cls || id == self.sep {
                continue;
            }
            let surface = token.strip_prefix("##").unwrap_or(token);
            let reading = if self.surface_ids.contains(&id) {
                let (index, _) = scores
                    .iter()
                    .enumerate()
                    .rev()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .context("no label scores")?;
                match self.labels[index].split_once(':') {
                    Some((label_surface, kana)) if label_surface == surface => {
                        Reading::Kana(kana.to_owned())
                    }
                    _ => Reading::Unknown,
                }
            } else {
                Reading::NotTarget
            };
            result.push(FuriganaToken {
                surface: surface.to_owned(),
                reading,
            });
        }
        Ok(result)
    }
}
