//! あなたの文章で、変換の精度を測る（evaluate・tune から使う）。
//!
//! 学習に使っていない文章の各句（句読点・英数字で区切った日本語のまとまり）を、読みに戻してから変換し、
//! 元の表記と一致するかを数える。カーソルの前の文脈は、その文書の中で前にある文章（最大 300 字）。
//! Python の試作（evaluate.py）と同じ句を同じ順で作る。

use std::time::Instant;

use indexmap::IndexMap;
use serde::Serialize;

use crate::analyze::{Analyzer, Token, Unit};
use crate::base::BaseModel;
use crate::dictionary::SystemDictionary;
use crate::engine::{Context, Converter, Params};
use crate::text::{has_kanji, last_chars, sentences, splitlines};
use crate::user_model::{prev_marker, UserModel};

/// 句の区切りにする品詞（記号・空白）。
const BREAK_POS: [&str; 3] = ["補助記号", "空白", "記号"];

/// 確かめる 1 句。
#[derive(Clone, Debug)]
pub struct Item {
    pub reading: String,
    pub surface: String,
    /// カーソルの前の文章（最大 300 字）
    pub context: String,
    /// 直前の語の印（<BOS>・<NUM>）
    pub prev: &'static str,
}

/// 文字単位の編集距離。
pub fn lev(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, &cb) in b.iter().enumerate() {
            cur.push((prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + usize::from(ca != cb)));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// 句読点の「、」「。」。whole のとき、句を分けずに読みに入れる（打つときも、文を打ち終えてから変換するので）。
const PUNCT: [&str; 2] = ["、", "。"];

/// 行ごとに、(その行の句の一覧, 行) を返す。docs なら空の行で文書を分ける（前の文書を文脈にしない）。
/// whole なら、句読点で分けずに 1 文（ほかの記号・英数字までのまとまり）を 1 つとして確かめる。
pub fn lines(text: &str, analyzer: &mut Analyzer, docs: bool, whole: bool) -> Vec<(Vec<Item>, String)> {
    let mut out = Vec::new();
    let mut so_far = String::new();
    for line in splitlines(text) {
        if docs && line.trim().is_empty() {
            so_far.clear();
        }
        let mut items = Vec::new();
        for sent in sentences(line) {
            let mut consumed = String::new();
            let mut before = String::new(); // 今の句が始まる前までに読んだ文
            let mut cur: Vec<Token> = Vec::new();
            let flush = |cur: &mut Vec<Token>, before: &str, items: &mut Vec<Item>| {
                if !cur.is_empty() {
                    let r: String = cur.iter().map(|t| t.reading.as_deref().unwrap()).collect();
                    let s: String = cur.iter().map(|t| t.surface.as_str()).collect();
                    if r.chars().count() >= 3 && has_kanji(&s) {
                        let ctx = format!("{so_far}{before}");
                        items.push(Item {
                            reading: r,
                            surface: s,
                            context: last_chars(&ctx, 300).to_string(),
                            prev: prev_marker(before),
                        });
                    }
                }
                cur.clear();
            };
            for mut t in analyzer.tokens(&sent, Unit::A) {
                if whole && !cur.is_empty() && PUNCT.contains(&t.surface.as_str()) {
                    t.reading = Some(t.surface.clone());
                } else if t.reading.is_none() || BREAK_POS.contains(&t.pos.as_str()) {
                    flush(&mut cur, &before, &mut items);
                    consumed.push_str(&t.surface);
                    before = consumed.clone();
                    continue;
                }
                if cur.is_empty() {
                    before = consumed.clone();
                }
                consumed.push_str(&t.surface);
                cur.push(t);
            }
            flush(&mut cur, &before, &mut items);
            so_far.push_str(&sent);
        }
        so_far.push('\n');
        out.push((items, line.to_string()));
    }
    out
}

/// 1 つの条件の結果。
#[derive(Clone, Debug, Serialize)]
pub struct Row {
    #[serde(rename = "条件")]
    pub label: String,
    #[serde(rename = "句の数")]
    pub n: usize,
    #[serde(rename = "完全一致")]
    pub exact_pct: f64,
    #[serde(rename = "文字の正解率")]
    pub char_pct: f64,
    #[serde(rename = "秒")]
    pub secs: f64,
    #[serde(skip)]
    pub exact: usize,
    #[serde(skip)]
    pub errs: usize,
    #[serde(skip)]
    pub chars: usize,
}

/// Python の round(x, nd) と同じ丸め（表示を Python の試作とそろえる）。
pub fn py_round(x: f64, nd: usize) -> f64 {
    format!("{x:.nd$}").parse().unwrap()
}

/// 句ごとの結果：(読み, 正解) → 条件 → 変換の結果。
pub type Collect = IndexMap<(String, String), IndexMap<String, String>>;

/// 1 つの条件で、すべての句を変換して数える。online なら 1 行打ち終わるたびにその行を覚える。
/// base は基礎の記録、start はあなたの記録（変換の前に学んだもの。打ちながら学ぶときは、この写しに足していく）。
#[allow(clippy::too_many_arguments)]
pub fn run(
    sysdict: &SystemDictionary,
    analyzer: &mut Analyzer,
    base: Option<&BaseModel>,
    start: Option<&UserModel>,
    test: &[(Vec<Item>, String)],
    params: &Params,
    online: bool,
    label: &str,
    mut collect: Option<&mut Collect>,
) -> Row {
    let mut user = start.cloned();
    let (mut n, mut exact, mut chars, mut errs) = (0usize, 0usize, 0usize, 0usize);
    let t0 = Instant::now();
    for (items, line) in test {
        {
            let conv = Converter::new(sysdict, user.as_ref(), params.clone()).with_base(base);
            for it in items {
                let ctx = if params.use_context && user.is_some() {
                    Some(Context::from_text(&it.context, analyzer, params.context_chars))
                } else {
                    None
                };
                let out = conv.convert_text(&it.reading, ctx.as_ref(), it.prev);
                n += 1;
                exact += usize::from(out == it.surface);
                errs += lev(&out, &it.surface);
                chars += it.surface.chars().count();
                if let Some(c) = collect.as_deref_mut() {
                    c.entry((it.reading.clone(), it.surface.clone())).or_default().insert(label.to_string(), out);
                }
            }
        }
        if online {
            if let Some(u) = user.as_mut() {
                u.learn_text(line, analyzer, sysdict);
            }
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let nf = n.max(1) as f64;
    Row {
        label: label.to_string(),
        n,
        exact_pct: py_round(100.0 * exact as f64 / nf, 1),
        char_pct: py_round(100.0 * (1.0 - errs as f64 / chars.max(1) as f64), 2),
        secs: py_round(secs, 1),
        exact,
        errs,
        chars,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance() {
        assert_eq!(lev("観賞した", "鑑賞した"), 1);
        assert_eq!(lev("", "あい"), 2);
        assert_eq!(lev("かんじ", "かんじ"), 0);
    }

    #[test]
    fn rounding() {
        assert_eq!(py_round(93.456, 1), 93.5);
        assert_eq!(py_round(98.6, 2), 98.6);
    }
}
