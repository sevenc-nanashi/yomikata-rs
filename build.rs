#[cfg(any(feature = "bundle-int8", feature = "bundle-fp32"))]
use sha2::{Digest, Sha256};
#[cfg(any(feature = "bundle-int8", feature = "bundle-fp32"))]
use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{self, Read, Write},
    path::PathBuf,
    time::Duration,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=YOMIKATA_MODEL_DIR");
    #[cfg(any(feature = "bundle-int8", feature = "bundle-fp32"))]
    bundle_model()?;
    Ok(())
}

#[cfg(any(feature = "bundle-int8", feature = "bundle-fp32"))]
fn bundle_model() -> Result<(), Box<dyn Error>> {
    const BASE_URL: &str = "https://huggingface.co/sevenc-nanashi/yomikata-onnx/resolve/ab4c0856eddfb143d7ba0b8bd79d259cd5f10360/models/v1";
    let model = if cfg!(feature = "bundle-fp32") {
        (
            "model.onnx",
            "7967bd2baf049d8538b3745c71c0fe6e5381b6ac0686f2ca0d423ba5b040e93d",
        )
    } else {
        (
            "model-int8.onnx",
            "c080dffd8785b2a8443ddcfe1c268d36145bd4c34a9f9102e6be8017330b0408",
        )
    };
    let assets = [
        (
            "vocab.txt",
            "e21d5c1dbce89cc21bf82a9940656214d5313035f7d567f9654aefa320cf64d5",
        ),
        (
            "added_tokens.json",
            "d846fd146db3130595997e00f60474e2b451a01cd3c821b8d9ad2a3ea919a700",
        ),
        (
            "label_encoder.json",
            "c3c11255ab759e7af7a53a46fb2ff4026e390df92cbc9422c60c36cf5bf0f4a7",
        ),
        model,
    ];
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is not set")?);
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        for (filename, _) in assets {
            fs::write(out_dir.join(filename), [])?;
        }
        return Ok(());
    }

    let local_dir = env::var_os("YOMIKATA_MODEL_DIR").map(PathBuf::from);
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .into();
    for (filename, expected) in assets {
        let source = local_dir.as_ref().map(|dir| dir.join(filename));
        if let Some(path) = &source {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        let dest = out_dir.join(filename);
        match File::open(&dest) {
            Ok(file) => {
                if copy_and_hash(file, io::sink())? == expected {
                    continue;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("open {}: {err}", dest.display()).into()),
        }
        let input: Box<dyn Read> = if let Some(path) = source {
            Box::new(File::open(&path).map_err(|err| format!("open {}: {err}", path.display()))?)
        } else {
            let url = format!("{BASE_URL}/{filename}");
            let response = agent
                .get(&url)
                .call()
                .map_err(|err| format!("download {url}: {err}"))?;
            Box::new(response.into_body().into_reader())
        };
        let temp = out_dir.join(format!("{filename}.tmp"));
        let result = (|| -> Result<(), Box<dyn Error>> {
            let actual = copy_and_hash(input, File::create(&temp)?)?;
            if actual != expected {
                return Err(format!("SHA-256 mismatch: expected {expected}, got {actual}").into());
            }
            fs::rename(&temp, &dest)?;
            Ok(())
        })();
        if let Err(err) = result {
            if let Err(cleanup) = fs::remove_file(&temp)
                && cleanup.kind() != io::ErrorKind::NotFound
            {
                return Err(format!(
                    "bundle {filename}: {err}; remove {}: {cleanup}",
                    temp.display()
                )
                .into());
            }
            return Err(format!("bundle {filename}: {err}").into());
        }
    }
    Ok(())
}

#[cfg(any(feature = "bundle-int8", feature = "bundle-fp32"))]
fn copy_and_hash(mut input: impl Read, mut output: impl Write) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = [0; 64 * 1024];
    loop {
        let len = match input.read(&mut buf) {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if len == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        let chunk = &buf[..len];
        output.write_all(chunk)?;
        hasher.update(chunk);
    }
}
