//! あなたの文章で、変換の精度を測る（evaluate・tune から使う）。
//!
//! 学習に使っていない文章の各句（句読点・英数字で区切った日本語のまとまり）を、読みに戻してから変換し、
//! 元の表記と一致するかを数える。カーソルの前の文脈は、その文書の中で前にある文章（最大 300 字）。
//! Python の試作（evaluate.py）と同じ句を同じ順で作る。
//! alts なら、「{聞|聴}いて」のように書いた所は、どの書き方でも正解にする（読みと文脈は最初の書き方で作る）。
//! variants なら、正解と同じ語の書き分けだけが違う結果（分かる・わかる、子供・子ども）も数える（same_words）。

use std::time::Instant;

use indexmap::IndexMap;
use serde::Serialize;

use crate::analyze::{Analyzer, Token, Unit};
use crate::base::BaseModel;
use crate::charlm::CharLm;
use crate::dictionary::SystemDictionary;
use crate::engine::{Context, Converter, Params};
use crate::reverse::Reader;
use crate::text::{has_kanji, is_hira, is_kata, last_chars, sentences, splitlines};
use crate::user_model::{prev_marker, UserModel};
use crate::zenz::{CharGpt, Zenz};

/// 句の区切りにする品詞（記号・空白）。
const BREAK_POS: [&str; 3] = ["補助記号", "空白", "記号"];

/// 確かめる 1 句。
#[derive(Clone, Debug)]
pub struct Item {
    pub reading: String,
    pub surface: String,
    /// カーソルの前の文章（最大 300 字）
    pub context: String,
    /// 直前の語の印（<BOS>・<NUM>・<MID>。user_model::prev_marker）
    pub prev: &'static str,
    /// surface のほかに正解にする書き方（「{聞|聴}いて」の 聴いて）
    pub alts: Vec<String>,
}

/// 書き方の組：(始め, 終わり, 書き方)。始めと終わりは、最初の書き方にした行の中のバイトの位置。
pub type AltGroup = (usize, usize, Vec<String>);

/// 「{聞|聴}いて」のような、どれも正しい書き方の印を読み、(最初の書き方にした行, 書き方の組) を返す。
/// | のない {…}・空の書き方・閉じていない { は、そのままの文字として残す。
pub fn parse_alts(line: &str) -> (String, Vec<AltGroup>) {
    let (mut out, mut groups, mut rest) = (String::new(), Vec::new(), line);
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        if let Some(j) = after.find(['{', '}']).filter(|&j| after.as_bytes()[j] == b'}') {
            let parts: Vec<String> = after[..j].split('|').map(str::to_string).collect();
            if parts.len() >= 2 && parts.iter().all(|p| !p.is_empty()) {
                let start = out.len();
                out.push_str(&parts[0]);
                groups.push((start, out.len(), parts));
                rest = &after[j + 1..];
                continue;
            }
        }
        out.push('{');
        rest = after;
    }
    out.push_str(rest);
    (out, groups)
}

/// 行の a バイト目から始まる s の中にある書き方の組から、s のほかの書き方を作る（最大 64 通り）。
fn variants(s: &str, a: usize, groups: &[AltGroup]) -> Vec<String> {
    let b = a + s.len();
    let (mut outs, mut pos) = (vec![String::new()], 0);
    for (gs, ge, parts) in groups.iter().filter(|g| g.0 >= a && g.1 <= b) {
        let mid = &s[pos..gs - a];
        outs = outs.iter().flat_map(|o| parts.iter().map(move |p| format!("{o}{mid}{p}"))).take(64).collect();
        pos = ge - a;
    }
    let mut v: Vec<String> = Vec::new();
    for o in outs {
        let o = o + &s[pos..];
        if o != s && !v.contains(&o) {
            v.push(o);
        }
    }
    v
}

/// 句の読み（whole のときの句読点は、そのまま）。書き方の読みが同じかを確かめるのに使う。
fn reading_of(analyzer: &mut Analyzer, s: &str) -> String {
    analyzer
        .tokens(s, Unit::A)
        .into_iter()
        .map(|t| if PUNCT.contains(&t.surface.as_str()) { t.surface } else { t.reading.unwrap_or(t.surface) })
        .collect()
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

/// 2 つの書き方が、同じ語の書き分けだけで違うか。形態素解析で語に分け、読みの切れ目がそろう所ごとに比べる：
/// - 両方に漢字があるとき：正規化した形が同じで、片方の漢字がもう片方に含まれる（子供・子ども、売上・売り上げ）。
///   漢字が違う異字同訓（揚げる・挙げる、止まる・停まる、町・街）は、意味で選ぶものなので同じとしない
/// - 片方がかなだけのとき：正規化した形が同じ（分かる・わかる、埃・ホコリ、眼鏡・メガネ）か、品詞の並びが同じで、
///   かなの語が漢字の形を持たない（置いて・おいて の おく、事・こと）。ゾウ（正規化すると 象）・像 は同じとしない
///
/// 読みが違えば（形態素解析が読み分けたもの）、同じとはしない。
pub fn same_words(analyzer: &mut Analyzer, a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (ta, tb) = (analyzer.tokens(a, Unit::A), analyzer.tokens(b, Unit::A));
    let read = |t: &Token| t.reading.clone().unwrap_or_else(|| t.surface.clone());
    let kana = |s: &str| s.chars().all(|c| is_hira(c) || is_kata(c));
    let kanji = |s: &str| -> Vec<char> { s.chars().filter(|&c| has_kanji(&c.to_string())).collect() };
    let within = |x: &[char], y: &[char]| x.iter().all(|c| y.contains(c));
    let (mut i, mut j) = (0, 0);
    while i < ta.len() || j < tb.len() {
        // 読みの切れ目がそろうまで、両方から語を足す
        let (i0, j0) = (i, j);
        let (mut ra, mut rb) = (String::new(), String::new());
        loop {
            if ra.chars().count() <= rb.chars().count() && i < ta.len() {
                ra.push_str(&read(&ta[i]));
                i += 1;
            } else if j < tb.len() {
                rb.push_str(&read(&tb[j]));
                j += 1;
            } else {
                break;
            }
            if !ra.is_empty() && ra == rb {
                break;
            }
        }
        if ra != rb {
            return false;
        }
        let (xa, xb) = (&ta[i0..i], &tb[j0..j]);
        let cat = |x: &[Token], f: fn(&Token) -> &str| -> String { x.iter().map(f).collect() };
        let (sa, sb) = (cat(xa, |t| &t.surface), cat(xb, |t| &t.surface));
        if sa == sb {
            continue;
        }
        let same_lemma = cat(xa, |t| &t.lemma) == cat(xb, |t| &t.lemma);
        let (ka, kb) = (kanji(&sa), kanji(&sb));
        let ok = if !ka.is_empty() && !kb.is_empty() {
            same_lemma && (within(&ka, &kb) || within(&kb, &ka))
        } else {
            same_lemma
                || (xa.len() == xb.len()
                    && xa.iter().zip(xb).all(|(p, q)| {
                        p.pos == q.pos
                            && (p.surface == q.surface
                                || p.lemma == q.lemma
                                || (kana(&p.surface) && !has_kanji(&p.lemma))
                                || (kana(&q.surface) && !has_kanji(&q.lemma)))
                    }))
        };
        if !ok {
            return false;
        }
    }
    true
}

/// 句読点の「、」「。」。whole のとき、句を分けずに読みに入れる（打つときも、文を打ち終えてから変換するので）。
const PUNCT: [&str; 2] = ["、", "。"];

/// 行ごとに、(その行の句の一覧, 行) を返す。docs なら空の行で文書を分ける（前の文書を文脈にしない）。
/// whole なら、句読点で分けずに 1 文（ほかの記号・英数字までのまとまり）を 1 つとして確かめる。
/// alts なら「{聞|聴}いて」の印を読む（行は最初の書き方にして返す。書き方で読みが変わるものは知らせる）。
pub fn lines(text: &str, analyzer: &mut Analyzer, docs: bool, whole: bool, alts: bool) -> Vec<(Vec<Item>, String)> {
    let mut out = Vec::new();
    let mut so_far = String::new();
    for raw in splitlines(text) {
        let (line, groups) = if alts { parse_alts(raw) } else { (raw.to_string(), Vec::new()) };
        let line = line.as_str();
        if docs && line.trim().is_empty() {
            so_far.clear();
        }
        let mut items = Vec::new();
        let mut cursor = 0;
        for sent in sentences(line) {
            // この文が行の何バイト目から始まるか（書き方の組を句に割り当てるため）
            let off = line[cursor..].find(sent.as_str()).map(|i| cursor + i);
            if let Some(o) = off {
                cursor = o + sent.len();
            }
            let mut consumed = String::new();
            let mut before = String::new(); // 今の句が始まる前までに読んだ文
            let mut cur: Vec<Token> = Vec::new();
            let flush = |cur: &mut Vec<Token>, before: &str, items: &mut Vec<Item>| {
                if !cur.is_empty() {
                    let r: String = cur.iter().map(|t| t.reading.as_deref().unwrap()).collect();
                    let s: String = cur.iter().map(|t| t.surface.as_str()).collect();
                    if r.chars().count() >= 3 && has_kanji(&s) {
                        let ctx = format!("{so_far}{before}");
                        let a = off.map(|o| o + before.len());
                        let alts = match a {
                            Some(a) if !groups.is_empty() && line.get(a..a + s.len()) == Some(s.as_str()) => {
                                variants(&s, a, &groups)
                            }
                            _ => Vec::new(),
                        };
                        items.push(Item {
                            reading: r,
                            surface: s,
                            context: last_chars(&ctx, 300).to_string(),
                            prev: prev_marker(before),
                            alts,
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
        for it in &items {
            for v in &it.alts {
                let r = reading_of(analyzer, v);
                if r != it.reading {
                    eprintln!("読みが違う書き方：{v}（{r}）／{}（{}）", it.surface, it.reading);
                }
            }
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
    /// 同じ語の書き分けだけ違う結果も正解にした完全一致（variants のときだけ）
    #[serde(rename = "書き分けを許す", skip_serializing_if = "Option::is_none")]
    pub variant_pct: Option<f64>,
    #[serde(rename = "秒")]
    pub secs: f64,
    #[serde(skip)]
    pub exact: usize,
    /// 完全一致と、書き分けだけ違う結果の数
    #[serde(skip)]
    pub variant: usize,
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
/// reader があれば、文脈と打ちながら学ぶのに、形態素解析の代わりに辞書を表記から引いたものを使う（ブラウザ版と同じ）。
/// variants なら、書き分けだけ違う結果も数える。
#[allow(clippy::too_many_arguments)]
pub fn run(
    sysdict: &SystemDictionary,
    analyzer: &mut Analyzer,
    reader: Option<&Reader>,
    base: Option<&BaseModel>,
    lm: Option<&CharLm>,
    zenz: Option<&Zenz>,
    gpt: Option<&CharGpt>,
    start: Option<&UserModel>,
    test: &[(Vec<Item>, String)],
    params: &Params,
    online: bool,
    variants: bool,
    label: &str,
    mut collect: Option<&mut Collect>,
) -> Row {
    let mut user = start.cloned();
    let (mut n, mut exact, mut chars, mut errs, mut variant) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let t0 = Instant::now();
    for (items, line) in test {
        let route = {
            let conv = Converter::new(sysdict, user.as_ref(), params.clone())
                .with_base(base)
                .with_lm(lm)
                .with_zenz(zenz)
                .with_gpt(gpt);
            for it in items {
                let ctx = match (params.use_context && user.is_some(), reader) {
                    (false, _) => None,
                    (true, Some(r)) => Some(r.context(&it.context, params.context_chars)),
                    (true, None) => Some(Context::from_text(&it.context, analyzer, params.context_chars)),
                };
                let out = conv.convert_text(&it.reading, ctx.as_ref(), it.prev);
                n += 1;
                let ok = out == it.surface || it.alts.contains(&out);
                exact += usize::from(ok);
                let only_variant = variants
                    && !ok
                    && std::iter::once(&it.surface).chain(&it.alts).any(|s| same_words(analyzer, &out, s));
                if variants {
                    variant += usize::from(ok || only_variant);
                }
                errs += std::iter::once(&it.surface).chain(&it.alts).map(|s| lev(&out, s)).min().unwrap_or(0);
                chars += it.surface.chars().count();
                if let Some(c) = collect.as_deref_mut() {
                    let e = c.entry((it.reading.clone(), it.surface.clone())).or_default();
                    if !it.alts.is_empty() && !e.contains_key("許す") {
                        e.insert("許す".to_string(), it.alts.join("／"));
                    }
                    if only_variant {
                        e.insert(format!("{label}：書き分けだけ"), "はい".to_string());
                    }
                    e.insert(label.to_string(), out);
                }
            }
            // 打ちながら学ぶとき：この行を入れる「打った文章」を、この行までの文脈で選ぶ
            match (online, items.first()) {
                (true, Some(it)) => {
                    let text = format!("{}{line}", it.context);
                    let ctx = match reader {
                        Some(r) => r.context(&text, params.context_chars),
                        None => Context::from_text(&text, analyzer, params.context_chars),
                    };
                    conv.route_typed(Some(&ctx))
                }
                _ => None,
            }
        };
        if online {
            if let Some(u) = user.as_mut() {
                if let Some(r) = route {
                    u.route_typed(r);
                }
                match reader {
                    Some(r) => {
                        r.learn_text(u, line);
                    }
                    None => u.learn_text(line, analyzer, sysdict),
                }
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
        variant_pct: variants.then(|| py_round(100.0 * variant as f64 / nf, 1)),
        secs: py_round(secs, 1),
        exact,
        variant,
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
    fn alternatives() {
        let (line, g) = parse_alts("曲を{聞|聴}いて、{きれい|綺麗}な{音}だ{a|}。{x");
        assert_eq!(line, "曲を聞いて、きれいな{音}だ{a|}。{x");
        assert_eq!(g.len(), 2);
        assert_eq!(&line[g[0].0..g[0].1], "聞");
        assert_eq!(
            variants("曲を聞いて、きれいな", 0, &g),
            ["曲を聞いて、綺麗な", "曲を聴いて、きれいな", "曲を聴いて、綺麗な"]
        );
        // 句の外の組は使わない
        assert_eq!(variants("聞いて", 6, &g), ["聴いて"]);
        assert!(variants("きれいな", 18, &g[..1]).is_empty());
    }

    #[test]
    fn rounding() {
        assert_eq!(py_round(93.456, 1), 93.5);
        assert_eq!(py_round(98.6, 2), 98.6);
    }
}
