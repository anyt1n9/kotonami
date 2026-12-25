//! 基礎の記録と文字の言語モデルを作る元の文章を読む（1 行 1 段落のテキストか、Wiki-40B の TFRecord）。

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _, Result};

/// protobuf の可変長の数。
fn varint(b: &[u8], i: &mut usize) -> Result<u64> {
    let (mut x, mut s) = (0u64, 0);
    loop {
        let c = *b.get(*i).context("TFRecord の中身が途中で切れています")?;
        *i += 1;
        x |= ((c & 0x7f) as u64) << s;
        if c < 0x80 {
            return Ok(x);
        }
        s += 7;
    }
}

/// protobuf の欄（番号, 中身）。長さつきの欄だけを返す。
fn fields(b: &[u8]) -> Result<Vec<(u64, &[u8])>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let key = varint(b, &mut i)?;
        match key & 7 {
            0 => {
                varint(b, &mut i)?;
            }
            1 => i += 8,
            2 => {
                let n = varint(b, &mut i)? as usize;
                let v = b.get(i..i + n).context("TFRecord の中身が途中で切れています")?;
                out.push((key >> 3, v));
                i += n;
            }
            5 => i += 4,
            w => bail!("知らない protobuf の形です（{w}）"),
        }
    }
    Ok(out)
}

/// tf.train.Example の "text" の中身。
fn example_text(rec: &[u8]) -> Result<Option<String>> {
    for (_, feats) in fields(rec)? {
        for (_, entry) in fields(feats)? {
            let (mut name, mut val) = (None, None);
            for (h, x) in fields(entry)? {
                match h {
                    1 => name = Some(x),
                    2 => val = Some(x),
                    _ => {}
                }
            }
            if name == Some(b"text".as_slice()) {
                if let Some(v) = val {
                    for (_, bl) in fields(v)? {
                        if let Some((_, s)) = fields(bl)?.into_iter().next() {
                            return Ok(Some(String::from_utf8(s.to_vec())?));
                        }
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Wiki-40B の TFRecord から本文の段落を取り出す（記事の名前と見出しは捨てる）。
pub fn wiki40b(path: &Path, out: &mut String) -> Result<()> {
    let b = fs::read(path).with_context(|| format!("{} を読めません", path.display()))?;
    let mut i = 0;
    while i + 12 <= b.len() {
        let n = u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
        let rec = b.get(i + 12..i + 12 + n).context("TFRecord が途中で切れています")?;
        i += 12 + n + 4;
        let Some(text) = example_text(rec)? else {
            continue;
        };
        let mut para = false;
        for line in text.split('\n') {
            match line {
                "_START_ARTICLE_" | "_START_SECTION_" => para = false,
                "_START_PARAGRAPH_" => para = true,
                _ if para && !line.is_empty() => {
                    for p in line.split("_NEWLINE_").filter(|p| !p.is_empty()) {
                        out.push_str(p);
                        out.push('\n');
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// 文章のファイルを読んで、1 行 1 段落にしてつなげる。
pub fn read_texts(files: &[PathBuf]) -> Result<String> {
    let mut text = String::new();
    for p in files {
        if p.to_string_lossy().contains(".tfrecord") {
            wiki40b(p, &mut text)?;
        } else {
            text.push_str(&fs::read_to_string(p).with_context(|| format!("{} を読めません", p.display()))?);
            text.push('\n');
        }
    }
    Ok(text)
}
