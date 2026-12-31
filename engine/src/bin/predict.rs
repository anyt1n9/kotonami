//! 次の語の予測を測る：文章の語の頭を少し打ったところで、その語が予測の何位に出るか。
//!
//! 文章を形態素解析で語に分け、漢字かカタカナを含む内容語ごとに、左の文章（正しく打てたものとする）と、
//! その語の読みの頭だけを渡して予測させる。打ち方は 3 つ：
//!   1 字   ローマ字の最初の 1 字だけ（はれ なら h。母音で始まる語は かな 1 字と同じ）
//!   かな1  かな 1 字（は。きょ のように小さい字が続けば、それまで）
//!   かな2  かな 2 字（はれ）
//! 予測の表記が、その位置からの文章の頭と合い、形態素解析の 1 語より短くなければ正解（晴れ・降っ）。
//!
//! 条件：A 辞書と基礎だけ、E 文脈も（話題・文書内の繰り返し）、C あなたの記録（--train で学ぶ）と文脈。
//! 使い方：kotonami-predict --test 文章 [--docs] [--conds AE] [--train a.md ...] [--params JSON] [--limit 語の数]
//!         [--dump 候補.jsonl]（語ごとの候補と値を書き出す。重みを合わせるのに使う）
//!         [--gpt 置き場所 | --no-gpt]（文字の GPT-2。既定は data/chargpt にあれば使う）
//!         [--old]（比べるために、前からの予測変換 predict で測る。打ちかけのローマ字と左の文章は見ない）

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::{Analyzer, Unit};
use kotonami_engine::base::BaseModel;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::{Converter, NextCand, Params};
use kotonami_engine::reverse::Reader;
use kotonami_engine::romaji::first_letter;
use kotonami_engine::text::{is_kanji_or_kata, last_chars, splitlines};
use kotonami_engine::user_model::{doc_name, prev_marker, UserModel};
use kotonami_engine::{base_file, chargpt_dir, charlm_file, data_dir, mozc_dir, open_chargpt, open_charlm, sudachi_dic};
use serde_json::json;

const VARIANTS: [&str; 3] = ["1字", "かな1", "かな2"];

/// (語の数, 1 位, 3 位まで, 5 位まで, 時間)
type Stat = (usize, usize, usize, usize, f64);

/// 読みを、かな 1 字ずつ（小さい ゃ・ゅ・ょ などは前の字につけて）に分ける。
fn kana_units(r: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for c in r.chars() {
        if "ゃゅょぁぃぅぇぉゎ".contains(c) && !out.is_empty() {
            out.last_mut().unwrap().push(c);
        } else {
            out.push(c.to_string());
        }
    }
    out
}

/// 打ち方ごとの (打った読み, 打ちかけのローマ字)。
fn typed(units: &[String], var: usize) -> Option<(String, String)> {
    match var {
        0 => {
            let u = &units[0];
            if "あいうえお".contains(u.as_str()) {
                Some((u.clone(), String::new()))
            } else {
                Some((String::new(), first_letter(u)?.to_string()))
            }
        }
        1 => Some((units[0].clone(), String::new())),
        _ => (units.len() >= 2).then(|| (units[..2].concat(), String::new())),
    }
}

fn main() -> Result<()> {
    let mut test: Option<PathBuf> = None;
    let (mut docs, mut conds, mut params, mut limit) = (false, "AE".to_string(), "{}".to_string(), 0usize);
    let mut gpt_dir: Option<PathBuf> = None;
    let mut no_gpt = false;
    let mut old = false;
    let mut train: Vec<PathBuf> = Vec::new();
    let mut dump: Option<PathBuf> = None;
    let mut it = std::env::args().skip(1);
    let mut in_train = false;
    while let Some(a) = it.next() {
        match a.as_str() {
            "--test" => test = it.next().map(PathBuf::from),
            "--docs" => docs = true,
            "--conds" => conds = it.next().context("--conds のあとに条件を")?,
            "--params" => params = it.next().context("--params のあとに JSON を")?,
            "--limit" => limit = it.next().context("--limit のあとに数を")?.parse()?,
            "--dump" => dump = it.next().map(PathBuf::from),
            "--gpt" => gpt_dir = it.next().map(PathBuf::from),
            "--no-gpt" => no_gpt = true,
            "--old" => old = true,
            "--train" => {
                in_train = true;
                continue;
            }
            _ if in_train && !a.starts_with("--") => {
                train.push(PathBuf::from(a));
                continue;
            }
            _ => bail!("知らない引数：{a}"),
        }
        in_train = false;
    }
    let test = test.context("--test で文章を")?;
    let params: Params = serde_json::from_str(&params).context("--params の JSON が読めません")?;
    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    let base = BaseModel::open(&base_file(&data))?;
    let lm = open_charlm(&charlm_file(&data), true)?.context("文字の言語モデルがありません")?;
    let gpt = open_chargpt(&gpt_dir.unwrap_or_else(|| chargpt_dir(&data)), !no_gpt)?;
    if gpt.is_none() {
        eprintln!("文字の GPT-2：使わない");
    }
    let index = sysdict.surface_index();
    let reader = Reader::new(&sysdict, &index, Some(&base));
    let mut user = UserModel::new();
    for p in &train {
        let text = fs::read_to_string(p).with_context(|| format!("{} を読めません", p.display()))?;
        user.start_doc(&doc_name(p));
        user.learn_text(&text, &mut analyzer, &sysdict);
        user.end_doc();
    }
    let empty = UserModel::new();
    let text = fs::read_to_string(&test)?;
    let mut out = match &dump {
        Some(p) => Some(std::io::BufWriter::new(fs::File::create(p)?)),
        None => None,
    };
    // (条件, 打ち方) → (語の数, 1 位, 3 位まで, 5 位まで, 時間)
    let mut stat: Vec<Vec<Stat>> = vec![vec![(0, 0, 0, 0, 0.0); 3]; conds.len()];
    let mut so_far = String::new();
    let mut n_words = 0usize;
    'outer: for line in splitlines(&text) {
        if docs && line.trim().is_empty() {
            so_far.clear();
            continue;
        }
        let toks = analyzer.tokens(line, Unit::A);
        let mut off = 0usize;
        for t in &toks {
            let Some(o) = line[off..].find(t.surface.as_str()).map(|i| off + i) else {
                continue;
            };
            off = o + t.surface.len();
            let Some(r) = t.reading.as_deref() else { continue };
            if !t.content || !t.surface.chars().any(is_kanji_or_kata) || r.is_empty() {
                continue;
            }
            if limit > 0 && n_words >= limit {
                break 'outer;
            }
            n_words += 1;
            let left = format!("{so_far}{}", &line[..o]);
            let rest = &line[o..];
            let gold_len = t.surface.chars().count();
            let hit = |s: &str| rest.starts_with(s) && s.chars().count() >= gold_len;
            // 直前の語の右の品詞 ID（文の頭なら 0。日本語でない字のあとはわからない）
            let sent = left.rsplit(['。', '！', '？', '!', '?', '\n']).next().unwrap_or("").trim_start();
            let prev_rid = if sent.is_empty() {
                Some(0)
            } else {
                reader.morphs(sent).last().and_then(|m| m.reading.as_ref().map(|_| m.rid))
            };
            let units = kana_units(r);
            for (ci, cond) in conds.chars().enumerate() {
                let um = match cond {
                    'C' => Some(&user),
                    'E' => Some(&empty),
                    _ => None,
                };
                let conv = Converter::new(&sysdict, um, params.clone()).with_base(Some(&base)).with_lm(Some(&lm)).with_gpt(gpt.as_ref());
                let ctx = (cond != 'A').then(|| reader.context(&left, params.context_chars));
                for v in 0..3 {
                    let Some((kana, pend)) = typed(&units, v) else { continue };
                    let t0 = Instant::now();
                    let cands: Vec<NextCand> = if old {
                        Vec::new()
                    } else {
                        conv.next_cands(&left, &kana, &pend, prev_rid, ctx.as_ref(), if out.is_some() { 300 } else { 10 })
                    };
                    let olds: Vec<String> = if old && pend.is_empty() {
                        conv.predict(&kana, ctx.as_ref(), 10, prev_marker(&left)).into_iter().map(|c| c.surface).collect()
                    } else {
                        Vec::new()
                    };
                    let dt = t0.elapsed().as_secs_f64();
                    let rank = if old { olds.iter().position(|s| hit(s)) } else { cands.iter().position(|c| hit(&c.surface)) };
                    let st = &mut stat[ci][v];
                    st.0 += 1;
                    st.4 += dt;
                    match rank {
                        Some(0) => {
                            st.1 += 1;
                            st.2 += 1;
                            st.3 += 1;
                        }
                        Some(1..=2) => {
                            st.2 += 1;
                            st.3 += 1;
                        }
                        Some(3..=4) => st.3 += 1,
                        _ => {}
                    }
                    if let Some(w) = out.as_mut() {
                        // 重みを変えて並べ直せるように、上位 300 と正解の候補を書く
                        let mut keep: Vec<&NextCand> = cands.iter().take(300).collect();
                        if let Some(k) = rank.filter(|&k| k >= 300) {
                            keep.push(&cands[k]);
                        }
                        let cs: Vec<_> = keep
                            .iter()
                            .map(|c| {
                                json!([c.surface, c.reading, c.lp, c.cost, c.conn, c.freq, c.extra, c.user, c.ctx, hit(&c.surface), c.g1, c.gpt])
                            })
                            .collect();
                        writeln!(
                            w,
                            "{}",
                            json!({"c": cond.to_string(), "v": VARIANTS[v], "left": last_chars(&left, 20), "gold": t.surface,
                                   "n": cands.len(), "rank": rank, "cands": cs})
                        )?;
                    }
                }
            }
        }
        so_far.push_str(line);
    }
    eprintln!("{} 語", n_words);
    for (ci, cond) in conds.chars().enumerate() {
        for (v, name) in VARIANTS.iter().enumerate() {
            let (n, a, b, c, dt) = stat[ci][v];
            if n == 0 {
                continue;
            }
            let pc = |x: usize| 100.0 * x as f64 / n as f64;
            println!(
                "{cond} {name:5} {n:5} 語：1 位 {:.1}%・3 位まで {:.1}%・5 位まで {:.1}%（1 回 {:.0} ms）",
                pc(a),
                pc(b),
                pc(c),
                1000.0 * dt / n as f64
            );
        }
    }
    Ok(())
}
