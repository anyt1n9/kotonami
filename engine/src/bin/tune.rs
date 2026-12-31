//! 強さを 1 つずつ動かして、調整用の文章で C（学習＋文脈）の完全一致を比べる。
//!
//! kotonami-tune --train 学習用1.md 学習用2.md --dev 調整用.md
//!
//! 試験に使う文章は、ここに渡さない（最後の試験の数字が、合わせ込みで良く見えないように）。
//! 基礎の記録は data/base/base.tsv、文字の言語モデルは data/base/charlm.bin があれば使う（--no-base・--no-lm で使わない）。
//!
//! 基礎の強さを合わせる（Rust 版だけ）：
//!
//! kotonami-tune --base-params --test 文章1.txt --test-docs 文章2.txt [--keep 調整用.md] [--whole] [--rounds 2] [--threads 4] [--floor 0.25] [--from '{...}'] [--keys a,b] [--no-lm]
//!
//! 記録が空で文脈がある条件（E）で、基礎の記録と文脈にかかわる強さ（BASE_KEYS）を 1 つずつ、今の値の
//! 0.5・0.7・1.4・2 倍（0 なら ZERO_TRY の値。正にも負にもなる強さは SIGNED の数を足す）に動かし、文章ごとの完全一致の平均が EPS より上がり、
//! しかもどの文章も --floor（ポイント、既定 0.25）より下がらなければ変える（ある種の文章だけのために、ほかを下げない）。
//! --keep の文章は平均に入れず、下がらないことだけを確かめる（はじめの値からも、--floor より下がらない）。
//! --keep の文章は、文脈なし（A）でも同じように確かめる。
//! --keys で、動かす強さを選べる（既定は BASE_KEYS のすべて）。4 つの値は並べて測る（--threads）。--test-docs の文章は、空の行で別の文書に分ける（--docs と同じ）。
//! ここに渡す文章は、基礎の記録を数えるのに使っていない文章にする（数えた文章で合わせると、記録を覚えているだけになる）。
//! 試験に使う文章も渡さない。

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::base::BaseModel;
use kotonami_engine::charlm::CharLm;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::{Context, Converter, Params};
use kotonami_engine::eval::{lev, lines, run};
use kotonami_engine::user_model::{doc_name, UserModel};
use kotonami_engine::{base_file, charlm_file, data_dir, mozc_dir, open_charlm, sudachi_dic};

/// 基礎の強さを合わせるときに動かす強さ。
const BASE_KEYS: [&str; 33] = [
    "temp",
    "margin",
    "base_alpha",
    "base_beta",
    "base_cap",
    "base_cap_bi",
    "base_tri",
    "base_cap_tri",
    "base_word_cost",
    "base_word_w",
    "w_base_topic",
    "base_topic_cap",
    "w_emb",
    "w_cache",
    "w_next",
    "next_kappa",
    "next_cap",
    "next_func",
    "w_key",
    "key_kappa",
    "key_cap",
    "w_key_next",
    "seg_w",
    "seg_cap",
    "seg_base",
    "seg_tri",
    "seg_kappa",
    "seg_disc",
    "seg_base_cap",
    "seg_start",
    "lm_w",
    "lm_char",
    "lm_change",
];

/// 正にも負にもなる強さ（掛けずに足して動かす。足す数）。
const SIGNED: [(&str, [f64; 4]); 1] = [("lm_char", [-0.5, -0.2, 0.2, 0.5])];

/// 今の値が 0 の強さを試す値。
const ZERO_TRY: [f64; 4] = [0.1, 0.3, 1.0, 3.0];

/// これより上がったときだけ値を変える（完全一致の平均、ポイント）。
const EPS: f64 = 0.05;

const GRID: [(&str, &[f64]); 7] = [
    ("alpha", &[2.0, 4.0, 8.0, 16.0]),
    ("beta", &[0.5, 1.0, 2.0]),
    ("gamma", &[2.0, 4.0, 8.0, 16.0]),
    ("seg_w", &[0.0, 150.0, 300.0, 450.0]),
    ("margin", &[2000.0, 3000.0, 4500.0]),
    ("w_topic", &[0.0, 0.3, 1.0, 2.0]),
    ("w_cache", &[0.0, 500.0, 1500.0, 3000.0]),
];

/// 有効数字 3 桁に丸める（表示と、値を書き写しやすくするため）。
fn round3(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let k = 10f64.powi(2 - x.abs().log10().floor() as i32);
    (x * k).round() / k
}

/// 合わせるのに使う 1 文書（または 1 行）：句ごとの（読み・正解・ほかの正解・直前の印・文脈）。
type Doc = Vec<(String, String, Vec<String>, &'static str, Option<Context>)>;

/// 1 組の強さで、文章ごとの完全一致（％）と、全体の文字の正解率（％）を測る（evaluate の E と同じ数え方）。
fn score_sets(
    sysdict: &SystemDictionary,
    base: &BaseModel,
    lm: Option<&CharLm>,
    sets: &[Vec<Doc>],
    m: &serde_json::Map<String, serde_json::Value>,
) -> Result<(Vec<f64>, f64)> {
    let p: Params = serde_json::from_value(serde_json::Value::Object(m.clone()))?;
    let empty = UserModel::new();
    let (mut per, mut errs, mut chars) = (Vec::new(), 0usize, 0usize);
    for set in sets {
        let (mut n, mut exact) = (0usize, 0usize);
        for doc in set {
            let conv = Converter::new(sysdict, Some(&empty), p.clone()).with_base(Some(base)).with_lm(lm);
            for (reading, surface, alts, prev, ctx) in doc {
                let out = conv.convert_text(reading, ctx.as_ref(), prev);
                n += 1;
                exact += usize::from(out == *surface || alts.contains(&out));
                errs += std::iter::once(surface).chain(alts).map(|s| lev(&out, s)).min().unwrap_or(0);
                chars += surface.chars().count();
            }
        }
        per.push(100.0 * exact as f64 / n.max(1) as f64);
    }
    Ok((per, 100.0 - 100.0 * errs as f64 / chars.max(1) as f64))
}

/// 基礎の強さを合わせる（--base-params）。
fn tune_base(args: Vec<String>) -> Result<()> {
    let (mut tests, mut whole, mut rounds, mut threads, mut from) = (Vec::new(), false, 2usize, 4usize, None);
    let (mut floor, mut use_lm, mut only) = (0.25, true, None::<Vec<String>>);
    // 文章ごとの（ファイル, 空の行で文書に分けるか, 平均に入れるか）
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--test" => {
                tests.push((PathBuf::from(it.next().context("--test のあとにファイルがありません")?), false, true))
            }
            "--test-docs" => {
                tests.push((PathBuf::from(it.next().context("--test-docs のあとにファイルがありません")?), true, true))
            }
            "--keep" => {
                tests.push((PathBuf::from(it.next().context("--keep のあとにファイルがありません")?), false, false))
            }
            "--whole" => whole = true,
            "--rounds" => rounds = it.next().context("--rounds のあとに数がありません")?.parse()?,
            "--threads" => threads = it.next().context("--threads のあとに数がありません")?.parse::<usize>()?.max(1),
            "--from" => from = Some(it.next().context("--from のあとに JSON がありません")?),
            "--floor" => floor = it.next().context("--floor のあとに数がありません")?.parse()?,
            "--no-lm" => use_lm = false,
            "--keys" => {
                let ks: Vec<String> = it
                    .next()
                    .context("--keys のあとに強さの名前がありません")?
                    .split(',')
                    .map(str::to_string)
                    .collect();
                if let Some(k) = ks.iter().find(|k| !BASE_KEYS.contains(&k.as_str())) {
                    bail!("動かせない強さです：{k}");
                }
                only = Some(ks);
            }
            other => bail!("知らない引数です：{other}"),
        }
    }
    if !tests.iter().any(|t| t.2) {
        bail!("--test か --test-docs が要ります");
    }
    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let base = BaseModel::open(&base_file(&data))?;
    let lm = open_charlm(&charlm_file(&data), use_lm)?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    let mut best: serde_json::Map<String, serde_json::Value> = match &from {
        Some(j) => serde_json::from_str(j)?,
        None => serde_json::Map::new(),
    };
    // 文脈は、合わせる強さによらないので、はじめに 1 回だけ作る
    let first: Params = serde_json::from_value(serde_json::Value::Object(best.clone()))?;
    let mut sets: Vec<Vec<Doc>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut used: Vec<bool> = Vec::new();
    for (path, docs, in_mean) in &tests {
        let name: String = path.file_stem().map_or(String::new(), |s| s.to_string_lossy().into());
        let text = fs::read_to_string(path).with_context(|| format!("{} を読めません", path.display()))?;
        let mut set = Vec::new();
        for (items, _) in lines(&text, &mut analyzer, *docs, whole, false) {
            let doc: Doc = items
                .into_iter()
                .map(|it| {
                    let ctx = Context::from_text(&it.context, &mut analyzer, first.context_chars);
                    (it.reading, it.surface, it.alts, it.prev, Some(ctx))
                })
                .collect();
            set.push(doc);
        }
        if !in_mean {
            // 文脈なし（A）の組も作る
            let a: Vec<Doc> = set
                .iter()
                .map(|d| d.iter().map(|(r, s, al, p, _)| (r.clone(), s.clone(), al.clone(), *p, None)).collect())
                .collect();
            sets.push(a);
            names.push(format!("{name}(A)"));
            used.push(false);
        }
        sets.push(set);
        names.push(name);
        used.push(*in_mean);
    }
    drop(analyzer);
    let show = |per: &[f64]| names.iter().zip(per).map(|(n, v)| format!("{n} {v:.2}")).collect::<Vec<_>>().join("・");
    let mean = |per: &[f64]| {
        let v: Vec<f64> = per.iter().zip(&used).filter(|(_, u)| **u).map(|(x, _)| *x).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (mut cur_per, mut cur_ch) = score_sets(&sysdict, &base, lm.as_ref(), &sets, &best)?;
    let mut cur = mean(&cur_per);
    let start_per = cur_per.clone();
    println!("はじめ {cur:.3}（{}・文字 {cur_ch:.3}）", show(&cur_per));
    let defaults = serde_json::to_value(Params::default())?;
    for round in 1..=rounds {
        let mut changed = false;
        for key in BASE_KEYS.iter().copied().filter(|k| only.as_ref().is_none_or(|o| o.iter().any(|x| x == k))) {
            let v = best.get(key).or_else(|| defaults.get(key)).and_then(|x| x.as_f64()).context("知らない強さです")?;
            let tries: Vec<f64> = if let Some((_, d)) = SIGNED.iter().find(|x| x.0 == key) {
                d.iter().map(|x| round3(v + x)).collect()
            } else if v == 0.0 {
                ZERO_TRY.to_vec()
            } else {
                [0.5, 0.7, 1.4, 2.0].iter().map(|f| round3(v * f)).collect()
            };
            let cands: Vec<serde_json::Map<String, serde_json::Value>> = tries
                .iter()
                .map(|&t| {
                    let mut m = best.clone();
                    m.insert(key.into(), serde_json::json!(t));
                    m
                })
                .collect();
            let mut res: Vec<(Vec<f64>, f64)> = Vec::new();
            for chunk in cands.chunks(threads) {
                let out: Vec<Result<(Vec<f64>, f64)>> = std::thread::scope(|sc| {
                    let hs: Vec<_> =
                        chunk.iter().map(|m| sc.spawn(|| score_sets(&sysdict, &base, lm.as_ref(), &sets, m))).collect();
                    hs.into_iter().map(|h| h.join().expect("測る途中で止まりました")).collect()
                });
                for r in out {
                    res.push(r?);
                }
            }
            let mut line = format!("{round}：{key} {v}");
            let mut pick: Option<(usize, f64, f64)> = None;
            for (i, (per, c)) in res.iter().enumerate() {
                let s = mean(per);
                line.push_str(&format!(" | {} → {s:.3}", tries[i]));
                let kept = (0..per.len()).all(|j| per[j] >= cur_per[j] - floor && per[j] >= start_per[j] - floor);
                if s > cur + EPS && kept && pick.is_none_or(|(_, ps, pc)| (s, *c) > (ps, pc)) {
                    pick = Some((i, s, *c));
                }
            }
            if let Some((i, s, c)) = pick {
                best.insert(key.into(), serde_json::json!(tries[i]));
                (cur, cur_ch, changed) = (s, c, true);
                cur_per = res[i].0.clone();
                line.push_str(&format!("  ⇒ {}（{}）", tries[i], show(&res[i].0)));
            }
            println!("{line}");
        }
        println!(
            "{round} 回目のあと {cur:.3}（{}・文字 {cur_ch:.3}）{}",
            show(&cur_per),
            serde_json::Value::Object(best.clone())
        );
        if !changed {
            break;
        }
    }
    println!("best {}", serde_json::Value::Object(best));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--base-params") {
        return tune_base(args[1..].to_vec());
    }
    let (mut train, mut dev, mut no_base, mut use_lm) = (Vec::new(), None, false, true);
    let mut it = args.into_iter().peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--train" => {
                while let Some(v) = it.next_if(|v| !v.starts_with("--")) {
                    train.push(PathBuf::from(v));
                }
            }
            "--dev" => dev = Some(PathBuf::from(it.next().context("--dev のあとにファイルがありません")?)),
            "--no-base" => no_base = true,
            "--no-lm" => use_lm = false,
            other => bail!("知らない引数です：{other}"),
        }
    }
    let dev = dev.context("--dev が要ります")?;
    if train.is_empty() {
        bail!("--train が要ります");
    }

    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    let path = base_file(&data);
    let base = if !no_base && path.exists() { Some(BaseModel::open(&path)?) } else { None };
    let lm = open_charlm(&charlm_file(&data), use_lm)?;
    let mut user = UserModel::new();
    for p in &train {
        user.start_doc(&doc_name(p));
        user.learn_text(&fs::read_to_string(p)?, &mut analyzer, &sysdict);
        user.end_doc();
    }
    let dev = lines(&fs::read_to_string(&dev)?, &mut analyzer, false, false, false);
    let mut best = serde_json::Map::new();
    for (k, vals) in GRID {
        let mut res = Vec::new();
        for &v in vals {
            let mut m = best.clone();
            m.insert(k.into(), serde_json::json!(v));
            let p: Params = serde_json::from_value(serde_json::Value::Object(m))?;
            let r = run(
                &sysdict,
                &mut analyzer,
                None,
                base.as_ref(),
                lm.as_ref(),
                None,
                None,
                Some(&user),
                &dev,
                &p,
                false,
                false,
                "C",
                None,
            );
            res.push((r.exact_pct, r.char_pct, v));
        }
        // 完全一致、文字の正解率、値の大きい順（tune.py と同じ）
        res.sort_by(|a, b| b.partial_cmp(a).unwrap());
        best.insert(k.into(), serde_json::json!(res[0].2));
        let shown: Vec<String> = res.iter().map(|(e, c, v)| format!("({v}, {e:?}, {c:?})")).collect();
        println!("{k} [{}]", shown.join(", "));
    }
    println!("best {}", serde_json::Value::Object(best));
    Ok(())
}
