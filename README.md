# yomikata-rs

[passaglia/yomikata](https://github.com/passaglia/yomikata) の dBert を Rust で実行し、文脈に応じて「表」のような同形異音語を読み分けます。

## 使い方

デフォルトではビルド時に [sevenc-nanashi/yomikata-onnx](https://huggingface.co/sevenc-nanashi/yomikata-onnx) から INT8 量子化モデルを取得してバイナリに同梱します。
`Dbert::load_bundled` で読み込めます。

```rust,no_run
use yomikata_rs::{Dbert, Reading};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reader = Dbert::load_bundled()?;
    let tokens = reader.furigana(&["データ", "を", "表", "に", "まとめる", "。"])?;
    for token in tokens {
        if let Reading::Kana(kana) = token.reading {
            println!("{}: {kana}", token.surface); // 表: ひょう
        }
    }
    Ok(())
}
```

入力は正規化・分割済みの単語の表層形です。

読み分け対象の単語と読みの候補は `reader.supported_words()` で取得できます。

## Feature と外部モデルの読み込み

Cargo feature でビルド時に同梱するモデルを切り替えられます。

- `bundle-int8`（デフォルト）: `model-int8.onnx` を同梱します。
- `bundle-fp32`: フル精度の `model.onnx` を同梱します（両方有効な場合はこちらが優先されます）。
- `default-features = false`: モデルを同梱しません。

同梱ビルド時に環境変数 `YOMIKATA_MODEL_DIR` を設定すると、Hugging Face からのダウンロードの代わりにそのディレクトリ内のファイルを使用します。

モデルをバイナリに同梱せず外部から読み込む場合は、`Dbert::load` または `Dbert::load_with_model` を使います。ディレクトリには `vocab.txt`、`added_tokens.json`、`label_encoder.json`（`load` の場合は加えて `model.onnx`）を置きます。

```rust,no_run
use yomikata_rs::Dbert;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // build/onnx/model.onnx を読み込む
    let _reader = Dbert::load("build/onnx")?;

    // ONNX ファイルのパスだけ差し替える
    let _reader = Dbert::load_with_model("build/onnx", "build/onnx/model-int8.onnx")?;
    Ok(())
}
```

これらのファイルは [sevenc-nanashi/yomikata-onnx](https://huggingface.co/sevenc-nanashi/yomikata-onnx) から取得するか、[エクスポート対応のフォーク](https://github.com/sevenc-nanashi/yomikata) で `make onnx` を実行して生成できます。

## ライセンス

MIT License で公開しています。

また、元の yomikata はMIT License で公開されています。

<details>
  <summary>yomikata のライセンス</summary>

```
MIT License

Copyright (c) 2022 Sam Passaglia

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
