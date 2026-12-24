//! 一般の文章から、基礎の記録（多くの人の書き方）を作る。
//!
//! 使い方：kotonami-base --out data/base/base.tsv [--min 5] [--key-min 2] [--threads 4]
//!         [--topic-min 5] [--topic-lr 1.0] [--topic-g2 20] [--topic-top 50] [--emb-dim 32] [--emb-min 30]
//!         文章 … [--tri 文章 …] [--weight N 文章 …]
//! 文章は、1 行 1 段落のテキストか、Wiki-40B の TFRecord（名前に .tfrecord を含むもの。scripts/build_base.sh が取ってくる）。
//! あなたの記録と同じ数え方で数え（読みごとの表記・直前の語ごとの表記・辞書にない名詞）、助詞のあとの語は
//! その前の内容語・助詞との組でも数える（読みごとの表記と、「を」のあとは語の芯ごとにも）。min 回より少ないものは捨てる
//! （基礎の記録を小さくする。語の芯ごとの組は、活用形をまとめても回数が少ないので key-min 回）。
//! --tri のあとの文章（青空文庫のように、表記が今と違う文章）は、助詞の前の内容語との組だけに数える
//! （「傘を」のあとの「さす」のような語の選び方は今と同じでも、読みごとの表記（坐る・積った）は古いため）。
//! --weight N のあとの文章（日常の短い文のように、少ないが大事な文章）は、語と組の回数を N 倍して数える
//! （話題の段落としては 1 回だけ数える。同じ段落を N 回数えると、偶然より多く一緒に出るかの検定がゆがむ）。
//! 話題の基礎：同じ読みにほかの語がある語（観賞・鑑賞・干渉）ごとに、同じ段落に偶然より多く出る語の芯を、
//! 両方が出た段落が --topic-min 以上・対数比が --topic-lr 以上・対数尤度比 G² が --topic-g2 以上のものから、
//! G² の大きい順に --topic-top 語まで残す（--tri の文章は使わない）。
//! 語のベクトル：話題と同じ段落の語の芯から --emb-dim 次元のベクトルを作り、--emb-min 以上の段落に出た語のものを残す
//! （embed.rs。--emb-dim 0 なら作らない）。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::{Analyzer, Unit};
use kotonami_engine::base::{BaseModel, TopicCounts, TopicOpts, TriCounts};
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::embed::EmbOpts;
use kotonami_engine::text::{sentences, splitlines, word_key};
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

/// 空でない段落を（段落, 組だけに数えるか, 何倍に数えるか）にする。
fn paras(text: &str, only: bool, times: u32) -> Vec<(&str, bool, u32)> {
    splitlines(text).into_iter().filter(|l| !l.trim().is_empty()).map(|l| (l, only, times)).collect()
}

/// 話題の候補にする語の芯：同じ読みに、min 回以上出た内容語の芯が 2 つ以上あるもの（かんしょう → 観賞・鑑賞・干渉）。
fn topic_targets(m: &UserModel, min: u32) -> HashSet<String> {
    let mut out = HashSet::new();
    for c in m.uni.values() {
        let mut keys: Vec<(&str, u32)> = Vec::new();
        for (k, &n) in c.iter().filter(|x| x.0 .1.is_content()) {
            if let Some(w) = word_key(&k.0) {
                match keys.iter_mut().find(|x| x.0 == w) {
                    Some(x) => x.1 += n,
                    None => keys.push((w, n)),
                }
            }
        }
        keys.retain(|x| x.1 >= min);
        if keys.len() >= 2 {
            out.extend(keys.into_iter().map(|x| x.0.to_string()));
        }
    }
    out
}

fn main() -> Result<()> {
    let (mut out, mut min, mut threads, mut files, mut tri_files) = (None, 5u32, 4usize, Vec::new(), Vec::new());
    let mut key_min = 2u32;
    let mut weighted: Vec<(u32, PathBuf)> = Vec::new();
    let mut topt = TopicOpts { min_pair: 5, min_lr: 1.0, min_g2: 20.0, top: 50 };
    let mut eopt = EmbOpts::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(it.next().context("--out のあとにファイルがありません")?)),
            "--min" => min = it.next().context("--min のあとに数がありません")?.parse()?,
            "--key-min" => key_min = it.next().context("--key-min のあとに数がありません")?.parse()?,
            "--threads" => threads = it.next().context("--threads のあとに数がありません")?.parse::<usize>()?.max(1),
            "--tri" => tri_files.push(PathBuf::from(it.next().context("--tri のあとにファイルがありません")?)),
            "--weight" => {
                let n: u32 = it.next().context("--weight のあとに数がありません")?.parse()?;
                if n == 0 {
                    bail!("--weight は 1 以上にしてください");
                }
                weighted.push((n, PathBuf::from(it.next().context("--weight N のあとにファイルがありません")?)));
            }
            "--topic-min" => topt.min_pair = it.next().context("--topic-min のあとに数がありません")?.parse()?,
            "--topic-lr" => topt.min_lr = it.next().context("--topic-lr のあとに数がありません")?.parse()?,
            "--topic-g2" => topt.min_g2 = it.next().context("--topic-g2 のあとに数がありません")?.parse()?,
            "--topic-top" => topt.top = it.next().context("--topic-top のあとに数がありません")?.parse()?,
            "--emb-dim" => eopt.dim = it.next().context("--emb-dim のあとに数がありません")?.parse()?,
            "--emb-min" => eopt.out_df = it.next().context("--emb-min のあとに数がありません")?.parse()?,
            s if s.starts_with("--") => bail!("知らない引数です：{s}"),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let out = out.context("--out が要ります")?;
    if files.is_empty() && tri_files.is_empty() && weighted.is_empty() {
        bail!("文章のファイルを渡してください");
    }
    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let (text, tri_text) = (read_texts(&files)?, read_texts(&tri_files)?);
    let w_texts: Vec<(u32, String)> =
        weighted.iter().map(|(n, p)| Ok((*n, read_texts(std::slice::from_ref(p))?))).collect::<Result<_>>()?;
    let mut lines: Vec<(&str, bool, u32)> =
        paras(&text, false, 1).into_iter().chain(paras(&tri_text, true, 1)).collect();
    for (n, t) in &w_texts {
        lines.extend(paras(t, false, *n));
    }
    let mut kinds: Vec<(bool, u32)> = Vec::new();
    for l in &lines {
        if !kinds.contains(&(l.1, l.2)) {
            kinds.push((l.1, l.2));
        }
    }
    for (only, times) in kinds {
        let ls: Vec<&str> = lines.iter().filter(|x| (x.1, x.2) == (only, times)).map(|x| x.0).collect();
        let name = match (only, times) {
            (true, _) => "組だけに数える段落".to_string(),
            (false, 1) => "段落".to_string(),
            (false, n) => format!("{n} 倍に数える段落"),
        };
        eprintln!("{name} {}・{} 字", ls.len(), ls.iter().map(|l| l.chars().count()).sum::<usize>());
    }
    // 手間がほぼ同じになるように、続いた段落のまとまりに分ける（組だけに数える段落は、長い単位に分けないので半分と見る）。
    // まとまりを順に足し合わせるので、分け方によらず結果は同じ
    let cost = |(l, only, _): &(&str, bool, u32)| if *only { l.len() / 2 } else { l.len() };
    let total: usize = lines.iter().map(cost).sum();
    let mut chunks: Vec<Vec<(&str, bool, u32)>> = vec![Vec::new()];
    let mut acc = 0usize;
    for l in &lines {
        if acc >= total.div_ceil(threads) * chunks.len() {
            chunks.push(Vec::new());
        }
        acc += cost(l);
        chunks.last_mut().unwrap().push(*l);
    }
    let dic = sudachi_dic(&data);
    let models: Vec<(UserModel, TriCounts, TopicCounts)> = std::thread::scope(|s| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let (sysdict, dic) = (&sysdict, &dic);
                s.spawn(move || -> Result<(UserModel, TriCounts, TopicCounts)> {
                    let mut analyzer = Analyzer::open(dic)?;
                    let (mut m, mut tri, mut topic) = (UserModel::new(), TriCounts::new(), TopicCounts::new());
                    for &(line, only, times) in chunk {
                        let mut keys = Vec::new();
                        for sent in sentences(line) {
                            let a = analyzer.tokens(&sent, Unit::A);
                            if !only {
                                let c = analyzer.tokens(&sent, Unit::C);
                                keys.extend(m.learn_tokens(&a, &c, sysdict));
                                for _ in 1..times {
                                    m.learn_tokens(&a, &c, sysdict);
                                }
                            }
                            for _ in 0..times {
                                tri.count(&a);
                            }
                        }
                        topic.add(&keys);
                    }
                    Ok((m, tri, topic))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("数える途中で止まりました")).collect::<Result<Vec<_>>>()
    })?;
    drop(lines);
    drop(text);
    drop(tri_text);
    drop(w_texts);
    let mut models = models.into_iter();
    let (mut base, mut tri, mut topic) = models.next().unwrap_or_default();
    for (m, t, p) in models {
        base.merge(m);
        tri.merge(t);
        topic.merge(p);
    }
    base.prune(min);
    tri.prune(min, key_min);
    let targets = topic_targets(&base, topt.min_pair);
    let table = topic.finish(|k| targets.contains(k), topt, 8);
    let emb = topic.embed(eopt);
    drop(topic);
    BaseModel::write(&base, &tri, &table, &emb, &out)?;
    let z = BaseModel::open(&out)?.sizes();
    eprintln!(
        "{}：読み {}・直前の語との組 {}・助詞の前の語との組 {}・辞書にない名詞 {}（{min} 回以上）・芯の組 {}（{key_min} 回以上）・話題 {} 語 {} 組（段落 {}）・語のベクトル {} 語（{} 次元）",
        out.display(),
        z.readings,
        z.pairs,
        z.triples,
        z.words,
        z.key_pairs,
        z.topic_keys,
        z.topic_pairs,
        table.units,
        z.emb_words,
        emb.dim
    );
    Ok(())
}
