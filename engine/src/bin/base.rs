//! 一般の文章から、基礎の記録（多くの人の書き方）を作る。
//!
//! 使い方：kotonami-base --out data/base/base.tsv [--min 5] [--threads 4] 文章 … [--tri 文章 …]
//! 文章は、1 行 1 段落のテキストか、Wiki-40B の TFRecord（名前に .tfrecord を含むもの。scripts/build_base.sh が取ってくる）。
//! あなたの記録と同じ数え方で数え（読みごとの表記・直前の語ごとの表記・辞書にない名詞）、助詞のあとの語は
//! その前の内容語・助詞との組でも数える。min 回より少ないものは捨てる（基礎の記録を小さくする）。
//! --tri のあとの文章（青空文庫のように、表記が今と違う文章）は、助詞の前の内容語との組だけに数える
//! （「傘を」のあとの「さす」のような語の選び方は今と同じでも、読みごとの表記（坐る・積った）は古いため）。

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::{Analyzer, Unit};
use kotonami_engine::base::{BaseModel, TriCounts};
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::text::{sentences, splitlines};
use kotonami_engine::user_model::UserModel;
use kotonami_engine::{data_dir, mozc_dir, sudachi_dic};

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
fn wiki40b(path: &Path, out: &mut String) -> Result<()> {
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
fn read_texts(files: &[PathBuf]) -> Result<String> {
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

/// 空でない段落を（段落, 組だけに数えるか）にする。
fn paras(text: &str, only: bool) -> Vec<(&str, bool)> {
    splitlines(text).into_iter().filter(|l| !l.trim().is_empty()).map(|l| (l, only)).collect()
}

fn main() -> Result<()> {
    let (mut out, mut min, mut threads, mut files, mut tri_files) = (None, 5u32, 4usize, Vec::new(), Vec::new());
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(it.next().context("--out のあとにファイルがありません")?)),
            "--min" => min = it.next().context("--min のあとに数がありません")?.parse()?,
            "--threads" => threads = it.next().context("--threads のあとに数がありません")?.parse::<usize>()?.max(1),
            "--tri" => tri_files.push(PathBuf::from(it.next().context("--tri のあとにファイルがありません")?)),
            s if s.starts_with("--") => bail!("知らない引数です：{s}"),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let out = out.context("--out が要ります")?;
    if files.is_empty() && tri_files.is_empty() {
        bail!("文章のファイルを渡してください");
    }
    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let (text, tri_text) = (read_texts(&files)?, read_texts(&tri_files)?);
    let lines: Vec<(&str, bool)> = paras(&text, false).into_iter().chain(paras(&tri_text, true)).collect();
    for (only, name) in [(false, "段落"), (true, "組だけに数える段落")] {
        let ls: Vec<&str> = lines.iter().filter(|x| x.1 == only).map(|x| x.0).collect();
        if !ls.is_empty() {
            eprintln!("{name} {}・{} 字", ls.len(), ls.iter().map(|l| l.chars().count()).sum::<usize>());
        }
    }
    // 手間がほぼ同じになるように、続いた段落のまとまりに分ける（組だけに数える段落は、長い単位に分けないので半分と見る）。
    // まとまりを順に足し合わせるので、分け方によらず結果は同じ
    let cost = |(l, only): &(&str, bool)| if *only { l.len() / 2 } else { l.len() };
    let total: usize = lines.iter().map(cost).sum();
    let mut chunks: Vec<Vec<(&str, bool)>> = vec![Vec::new()];
    let mut acc = 0usize;
    for l in &lines {
        if acc >= total.div_ceil(threads) * chunks.len() {
            chunks.push(Vec::new());
        }
        acc += cost(l);
        chunks.last_mut().unwrap().push(*l);
    }
    let dic = sudachi_dic(&data);
    let models: Vec<(UserModel, TriCounts)> = std::thread::scope(|s| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let (sysdict, dic) = (&sysdict, &dic);
                s.spawn(move || -> Result<(UserModel, TriCounts)> {
                    let mut analyzer = Analyzer::open(dic)?;
                    let (mut m, mut tri) = (UserModel::new(), TriCounts::new());
                    for &(line, only) in chunk {
                        for sent in sentences(line) {
                            let a = analyzer.tokens(&sent, Unit::A);
                            if !only {
                                let c = analyzer.tokens(&sent, Unit::C);
                                m.learn_tokens(&a, &c, sysdict);
                            }
                            tri.count(&a);
                        }
                    }
                    Ok((m, tri))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("数える途中で止まりました")).collect::<Result<Vec<_>>>()
    })?;
    drop(lines);
    drop(text);
    drop(tri_text);
    let mut models = models.into_iter();
    let (mut base, mut tri) = models.next().unwrap_or_default();
    for (m, t) in models {
        base.merge(m);
        tri.merge(t);
    }
    base.prune(min);
    tri.prune(min);
    BaseModel::write(&base, &tri, &out)?;
    let z = BaseModel::open(&out)?.sizes();
    eprintln!(
        "{}：読み {}・直前の語との組 {}・助詞の前の語との組 {}・辞書にない名詞 {}（{min} 回以上）",
        out.display(),
        z.readings,
        z.pairs,
        z.triples,
        z.words
    );
    Ok(())
}
