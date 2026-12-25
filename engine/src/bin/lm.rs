//! 一般の文章から、文字の並びの言語モデル（data/base/charlm.bin）を作る。
//!
//! 使い方：kotonami-lm --out data/base/charlm.bin [--order 4] [--prune 0,0,3,8] 文章 … [--weight N 文章 …]
//! 文章は、1 行 1 段落のテキストか、Wiki-40B の TFRecord（基礎の記録と同じ）。段落を文に分け（。！？ で切る）、
//! 文字の並びを数える。--weight N のあとの文章は、回数を N 倍して数える（日常の短い文のように、少ないが大事な文章）。
//! 確率の出し方とファイルの形は charlm.rs。

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::charlm::{norm_char, sentences, Counter, LmOpts};
use kotonami_engine::corpus::read_texts;
use kotonami_engine::text::splitlines;

fn main() -> Result<()> {
    let (mut out, mut files, mut weighted) = (None, Vec::new(), Vec::<(u32, PathBuf)>::new());
    let mut opt = LmOpts::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(it.next().context("--out のあとにファイルがありません")?)),
            "--order" => opt.order = it.next().context("--order のあとに数がありません")?.parse()?,
            "--prune" => {
                opt.prune = it
                    .next()
                    .context("--prune のあとに数がありません")?
                    .split(',')
                    .map(|x| x.trim().parse())
                    .collect::<Result<_, _>>()?
            }
            "--weight" => {
                let n: u32 = it.next().context("--weight のあとに数がありません")?.parse()?;
                if n == 0 {
                    bail!("--weight は 1 以上にしてください");
                }
                weighted.push((n, PathBuf::from(it.next().context("--weight N のあとにファイルがありません")?)));
            }
            s if s.starts_with("--") => bail!("知らない引数です：{s}"),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let out = out.context("--out が要ります")?;
    if !(2..=4).contains(&opt.order) {
        bail!("--order は 2〜4 にしてください");
    }
    if files.is_empty() && weighted.is_empty() {
        bail!("文章のファイルを渡してください");
    }
    let mut texts: Vec<(u32, String)> = vec![(1, read_texts(&files)?)];
    for (n, p) in &weighted {
        texts.push((*n, read_texts(std::slice::from_ref(p))?));
    }
    // 文に分ける（文字の id を決めるため、先に文字を数える）
    let sents: Vec<Vec<(&str, u32)>> =
        texts.iter().map(|(n, t)| splitlines(t).into_iter().flat_map(sentences).map(|s| (s, *n)).collect()).collect();
    let mut cc: HashMap<char, u64> = HashMap::new();
    let mut n_sent = 0usize;
    let mut n_char = 0usize;
    for (s, times) in sents.iter().flatten() {
        n_sent += 1;
        for c in s.chars() {
            *cc.entry(norm_char(c)).or_insert(0) += *times as u64;
            n_char += 1;
        }
    }
    eprintln!("文 {n_sent}・{n_char} 字・文字の種類 {}", cc.len());
    let mut counter = Counter::new(&cc, opt.order);
    for (s, times) in sents.iter().flatten() {
        counter.add(s, *times);
    }
    drop(sents);
    drop(texts);
    let lm = counter.finish(&opt);
    lm.write(&out)?;
    let size = std::fs::metadata(&out)?.len();
    eprintln!(
        "{}：次数 {}・並びの数 {:?}（間引き {:?}）・{:.1} MB",
        out.display(),
        lm.order,
        lm.sizes(),
        opt.prune,
        size as f64 / 1e6
    );
    Ok(())
}
