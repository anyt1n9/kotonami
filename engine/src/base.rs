//! 基礎の記録：一般の文章から学んだ、多くの人の書き方。
//!
//! Mozc の辞書のコストは語ごとの出やすさと品詞どうしのつながりだけで、前の語は見ない。
//! そこで一般の文章（既定は Wiki-40B の日本語版。scripts/build_base.sh）から、あなたの記録と同じ形で数えたものを足す。
//! - uni   : 読みごとの表記の回数（例：さら → 皿・更）
//! - bi    : 直前の語のあとの、読みごとの表記の回数（例：「の」のあとの さら は 皿）
//! - tri   : 直前の語が助詞のとき、その前の内容語と助詞のあとの、読みごとの表記の回数
//!   （例：「写真」「を」のあとの とる は 撮る。「を」のあとだけでは「取る」が多い）
//! - 芯の組 : 内容語・「を」のあとに来た内容語の、語の芯ごとの回数（例：「床」「を」のあとの 拭）。tri と同じ所を数えるが、
//!   活用形（拭く・拭い・拭き）と送りがなをまとめるので、日常の言い回しのように回数の少ない組も残る
//!   （「を」だけ：何を・どうするかの組は、語をよく決める。ほかの助詞では、口が 悪い のように品詞をまたいでまとまり、悪くなった）。
//!   その前の語が空の行は助詞だけのあとの合計、語の芯が空の行はその前の語・助詞のあとの合計
//! - words : システム辞書にない名詞（例：しょうでんりょく → 省電力）
//! - 話題  : 同じ読みの語（観賞・鑑賞・干渉）ごとに、同じ段落に偶然より多く出る語の芯（観賞 なら 熱帯魚・水槽）。
//!   あなたの記録の cooc と同じ数え方（段落ごとの語の芯の組）。はじめて書く話題でも、文脈で候補を選べるように
//! - 語のベクトル : 同じ段落によく一緒に出る語どうしを近くに置いた、語の芯ごとの短いベクトル（embed.rs）。
//!   話題の組に残らなかった組（歯石 と 歯医者）も、近さで測れる
//!
//! 変換では、あなたの記録がない所だけに、少しだけ効かせる（engine.rs の Params の base_*）。
//! 話題は、文脈があるときにいつも足す（あなたの記録の話題とは別に。w_base_topic）。
//!
//! ファイルは 1 行 1 件のタブ区切り（UTF-8）。Python の試作（ime/base.py）も同じものを読む。
//!   u <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   b <TAB> 直前の語 <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   t <TAB> その前の語 <TAB> 直前の語（助詞） <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   g <TAB> その前の語（空なら合計） <TAB> 直前の語（助詞） <TAB> 語の芯（空なら合計） <TAB> 回数
//!   w <TAB> 読み <TAB> 表記 <TAB> 回数
//!   n <TAB> 段落の数
//!   k <TAB> 語の芯 <TAB> その語が出た段落の数
//!   c <TAB> 語の芯（候補） <TAB> 文脈の語の芯 <TAB> 両方が出た段落の数
//!   e <TAB> 語の芯 <TAB> ベクトル（1 次元 1 バイトの符号つき整数の並びを base64 にしたもの。どの行も同じ次元）
//! 文字はすべて 1 本の文字列（pool）にまとめ、鍵は並べて二分探索で引く（システム辞書と同じ）。
//! 書くときは表ごとに鍵の順（文字のコードの順）に並べる。読むときに並べ替えずに済む（並んでいなければ並べ替える）。
//! 同じ鍵の中の表記は、数えたときに初めて出た順のまま。

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::Path;

use anyhow::{bail, Context as _, Result};
use indexmap::{IndexMap, IndexSet};

use crate::analyze::{Cls, Token};
use crate::embed::{b64_decode, b64_encode, EmbOpts, EmbTable};
use crate::text::word_key;
use crate::user_model::UserModel;

/// ファイルの最初の行。2 で tri の行、3 で話題の行（n・k・c）、4 で芯の組の行（g）、5 で語のベクトルの行（e）が加わった
/// （前の版のファイルも読める。ない表は空として）。
const HEADER: &str = "# kotonami-base 5";
const HEADERS_OLD: [&str; 4] = ["# kotonami-base 1", "# kotonami-base 2", "# kotonami-base 3", "# kotonami-base 4"];

#[derive(Clone, Copy)]
struct Span {
    off: u32,
    len: u32,
}

#[derive(Clone, Copy)]
struct Key {
    a: Span,
    b: Span,
    c: Span,
    first: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct Rec {
    s: Span,
    cls: Cls,
    n: u32,
}

#[derive(Default)]
struct Table {
    keys: Vec<Key>,
    recs: Vec<Rec>,
}

/// 話題の表。語の芯は鍵の順に並べ、候補ごとの文脈の語も鍵の順に並べる（二分探索で引く）。
#[derive(Default)]
struct Topic {
    /// 段落の数
    units: u32,
    /// 語の芯 → その語が出た段落の数
    df: Vec<(Span, u32)>,
    /// 候補の語の芯 → ctx の範囲 (first, count)
    targets: Vec<(Span, u32, u32)>,
    /// 文脈の語の芯 → 両方が出た段落の数
    ctx: Vec<(Span, u32)>,
}

/// 基礎の記録。
#[derive(Default)]
pub struct BaseModel {
    pool: String,
    uni: Table,
    bi: Table,
    tri: Table,
    words: Table,
    /// 芯の組：鍵は (その前の語, 助詞, "")、表記の欄に語の芯（分類は使わない）
    keys: Table,
    topic: Topic,
    /// 表記ごとの回数（読み・分類をまたいだ uni の合計。表記の順）と、すべての回数の合計。次の語を見るときに使う
    freq: Vec<(Span, u32)>,
    total: u64,
    /// 語のベクトル：語の芯 → 行の番号（語の芯の順）、行ごとの値（emb_dim 個ずつ）と長さ
    emb_dim: usize,
    emb_keys: Vec<(Span, u32)>,
    emb_vecs: Vec<i8>,
    emb_norm: Vec<f64>,
}

/// 基礎の記録の大きさ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// 読みの数
    pub readings: usize,
    /// 直前の語との組の数
    pub pairs: usize,
    /// その前の語・助詞との組の数
    pub triples: usize,
    /// 芯の組：(その前の語, 助詞) の数（合計の行も入れて）
    pub key_pairs: usize,
    /// 辞書にない名詞の数
    pub words: usize,
    /// 話題：文脈の手がかりを持つ候補の語の芯の数
    pub topic_keys: usize,
    /// 話題：候補と文脈の語の組の数
    pub topic_pairs: usize,
    /// 語のベクトルを持つ語の芯の数
    pub emb_words: usize,
}

/// 芯の組を数える助詞。
pub const KEY_PARTICLES: [&str; 1] = ["を"];

/// (その前の内容語, 直前の助詞, 読み) → 表記ごとの回数と、(その前の内容語, 直前の助詞) → 語の芯ごとの回数（芯の組）。
/// 基礎の記録を作るときに数える。
/// 組の数が多い（一般の文章 1.7 億字で数百万）ので、文字列は 1 度だけ持ち、表は番号で持つ。並びは初めて出た順。
#[derive(Default)]
pub struct TriCounts {
    strs: IndexSet<String>,
    map: IndexMap<[u32; 3], Vec<(u32, Cls, u32)>>,
    keys: IndexMap<[u32; 2], Vec<(u32, u32)>>,
}

impl TriCounts {
    pub fn new() -> TriCounts {
        TriCounts::default()
    }

    fn id(&mut self, s: &str) -> u32 {
        match self.strs.get_index_of(s) {
            Some(i) => i as u32,
            None => self.strs.insert_full(s.to_string()).0 as u32,
        }
    }

    /// (a, b, r) の表記 s・分類 cls に n を足す。
    pub fn add(&mut self, a: &str, b: &str, r: &str, s: &str, cls: Cls, n: u32) {
        let k = [self.id(a), self.id(b), self.id(r)];
        let s = self.id(s);
        let e = self.map.entry(k).or_default();
        match e.iter_mut().find(|x| x.0 == s && x.1 == cls) {
            Some(x) => x.2 += n,
            None => e.push((s, cls, n)),
        }
    }

    /// 芯の組：(a, b) のあとの語の芯 key に n を足す。合計の行（a が空・key が空）にも足す。
    pub fn add_key(&mut self, a: &str, b: &str, key: &str, n: u32) {
        let (ia, ib, ik, ie) = (self.id(a), self.id(b), self.id(key), self.id(""));
        for (x, k) in [(ia, ik), (ia, ie), (ie, ik), (ie, ie)] {
            let e = self.keys.entry([x, ib]).or_default();
            match e.iter_mut().find(|y| y.0 == k) {
                Some(y) => y.1 += n,
                None => e.push((k, n)),
            }
        }
    }

    /// 文の短い単位の語の並びから、助詞のあとの語を、その前の内容語（名詞・動詞・形容詞・副詞）・助詞と組にして数える。
    /// 助詞が KEY_PARTICLES で、あとの語が内容語で語の芯があれば、芯の組でも数える。英数字・記号（読みのない語）をはさんだ所は数えない。
    pub fn count(&mut self, toks_a: &[Token]) {
        let (mut p2, mut p1): (Option<&Token>, Option<&Token>) = (None, None);
        for t in toks_a {
            let Some(r) = &t.reading else {
                (p2, p1) = (None, None);
                continue;
            };
            if let (Some(a), Some(b)) = (p2, p1) {
                if b.cls == Cls::P && a.cls.is_content() {
                    self.add(&a.surface, &b.surface, r, &t.surface, t.cls, 1);
                    let key = word_key(&t.surface)
                        .filter(|_| t.cls.is_content() && KEY_PARTICLES.contains(&b.surface.as_str()));
                    if let Some(k) = key {
                        self.add_key(&a.surface, &b.surface, k, 1);
                    }
                }
            }
            (p2, p1) = (p1, Some(t));
        }
    }

    /// ほかの数を足し合わせる（並びは、こちらにあった順のあとに、あちらで初めて出た順）。
    pub fn merge(&mut self, other: TriCounts) {
        let ids: Vec<u32> = other.strs.iter().map(|s| self.id(s)).collect();
        for (k, v) in other.map {
            let e = self.map.entry([ids[k[0] as usize], ids[k[1] as usize], ids[k[2] as usize]]).or_default();
            for (s, cls, n) in v {
                let s = ids[s as usize];
                match e.iter_mut().find(|x| x.0 == s && x.1 == cls) {
                    Some(x) => x.2 += n,
                    None => e.push((s, cls, n)),
                }
            }
        }
        for (k, v) in other.keys {
            let e = self.keys.entry([ids[k[0] as usize], ids[k[1] as usize]]).or_default();
            for (s, n) in v {
                let s = ids[s as usize];
                match e.iter_mut().find(|x| x.0 == s) {
                    Some(x) => x.1 += n,
                    None => e.push((s, n)),
                }
            }
        }
    }

    /// min 回より少ないものを消す（芯の組は key_min 回）。
    pub fn prune(&mut self, min: u32, key_min: u32) {
        for v in self.map.values_mut() {
            v.retain(|x| x.2 >= min);
        }
        self.map.retain(|_, v| !v.is_empty());
        for v in self.keys.values_mut() {
            v.retain(|x| x.1 >= key_min);
        }
        self.keys.retain(|_, v| !v.is_empty());
    }

    /// ((その前の語, 助詞, 読み), [(表記, 分類, 回数)]) を順に。
    #[allow(clippy::type_complexity)]
    pub fn iter(&self) -> impl Iterator<Item = ((&str, &str, &str), Vec<(&str, Cls, u32)>)> + '_ {
        let st = |i: u32| self.strs.get_index(i as usize).unwrap().as_str();
        self.map
            .iter()
            .map(move |(k, v)| ((st(k[0]), st(k[1]), st(k[2])), v.iter().map(|x| (st(x.0), x.1, x.2)).collect()))
    }

    /// 芯の組：((その前の語, 助詞), [(語の芯, 回数)]) を順に（合計の行は空の文字列）。
    #[allow(clippy::type_complexity)]
    pub fn iter_keys(&self) -> impl Iterator<Item = ((&str, &str), Vec<(&str, u32)>)> + '_ {
        let st = |i: u32| self.strs.get_index(i as usize).unwrap().as_str();
        self.keys.iter().map(move |(k, v)| ((st(k[0]), st(k[1])), v.iter().map(|x| (st(x.0), x.1)).collect()))
    }
}

/// 話題の基礎を作るときの、段落ごとの語の芯の並び（番号で持つ）。あとで候補ごとに、同じ段落に出た語を数える。
#[derive(Default)]
pub struct TopicCounts {
    strs: IndexSet<String>,
    ids: Vec<u32>,
    /// 段落ごとの ids の終わり
    ends: Vec<usize>,
}

/// 話題の組の選び方。
#[derive(Clone, Copy, Debug)]
pub struct TopicOpts {
    /// 両方が出た段落がこれより少ない組は捨てる
    pub min_pair: u32,
    /// log( P(文脈の語 | 候補) / P(文脈の語) ) がこれより小さい組は捨てる（偶然より出やすい組だけを残す）
    pub min_lr: f64,
    /// 対数尤度比 G² がこれより小さい組は捨てる（たまたまそうなっただけかもしれない組を捨てる）
    pub min_g2: f64,
    /// 候補ごとに残す文脈の語の数（G² の大きい順。まれな候補の、回数は少ないが強い組も残る）
    pub top: usize,
}

/// 2×2 の表（両方・候補だけ・文脈の語だけ・どちらもなし）の対数尤度比 G²。a は両方、nt・nk はそれぞれが出た段落の数、n は段落の数。
pub fn g2(a: u32, nt: u32, nk: u32, n: u32) -> f64 {
    let (a, nt, nk, n) = (a as f64, nt as f64, nk as f64, n as f64);
    let term = |o: f64, e: f64| if o > 0.0 { o * (o / e).ln() } else { 0.0 };
    let (b, c) = (nt - a, nk - a);
    let d = n - nt - nk + a;
    2.0 * (term(a, nt * nk / n)
        + term(b, nt * (n - nk) / n)
        + term(c, (n - nt) * nk / n)
        + term(d, (n - nt) * (n - nk) / n))
}

/// 選んだ話題の組（書く順に並んだもの）。
#[derive(Default)]
pub struct TopicTable {
    pub units: u32,
    /// (語の芯, 段落の数)。語の芯の順
    pub df: Vec<(String, u32)>,
    /// (候補の語の芯, 文脈の語の芯, 両方が出た段落の数)。(候補, 文脈) の順
    pub pairs: Vec<(String, String, u32)>,
}

impl TopicCounts {
    pub fn new() -> TopicCounts {
        TopicCounts::default()
    }

    fn id(&mut self, s: &str) -> u32 {
        match self.strs.get_index_of(s) {
            Some(i) => i as u32,
            None => self.strs.insert_full(s.to_string()).0 as u32,
        }
    }

    /// 1 段落の語の芯を足す。あなたの記録の learn_keys と同じく、重なりを除いて前から MAX_KEYS_PER_UNIT 語まで。
    pub fn add(&mut self, keys: &[String]) {
        let mut seen = HashSet::new();
        let start = self.ids.len();
        for k in keys {
            if self.ids.len() - start >= UserModel::MAX_KEYS_PER_UNIT {
                break;
            }
            if seen.insert(k.as_str()) {
                let i = self.id(k);
                self.ids.push(i);
            }
        }
        if self.ids.len() > start {
            self.ends.push(self.ids.len());
        }
    }

    /// 語のベクトルを作る（embed.rs）。
    pub fn embed(&self, opt: EmbOpts) -> EmbTable {
        let strs: Vec<&str> = self.strs.iter().map(String::as_str).collect();
        let paras: Vec<&[u32]> = self.paras().collect();
        crate::embed::build(&strs, &paras, opt)
    }

    /// 段落の数。
    pub fn units(&self) -> usize {
        self.ends.len()
    }

    /// ほかの段落を後ろに足す。
    pub fn merge(&mut self, other: TopicCounts) {
        let ids: Vec<u32> = other.strs.iter().map(|s| self.id(s)).collect();
        let base = self.ids.len();
        self.ids.extend(other.ids.iter().map(|&i| ids[i as usize]));
        self.ends.extend(other.ends.iter().map(|&e| base + e));
    }

    fn paras(&self) -> impl Iterator<Item = &[u32]> + '_ {
        let mut start = 0;
        self.ends.iter().map(move |&e| {
            let p = &self.ids[start..e];
            start = e;
            p
        })
    }

    /// is_target が真の語の芯（同じ読みにほかの語がある、候補になる語）ごとに、同じ段落に偶然より多く出る語を選ぶ。
    /// 組を数える表が大きくならないように、候補を batches 回に分けて数える（結果は同じ）。
    pub fn finish(&self, is_target: impl Fn(&str) -> bool, opt: TopicOpts, batches: usize) -> TopicTable {
        let n = self.units();
        let mut df = vec![0u32; self.strs.len()];
        for p in self.paras() {
            for &i in p {
                df[i as usize] += 1;
            }
        }
        let target: Vec<bool> =
            self.strs.iter().enumerate().map(|(i, s)| df[i] >= opt.min_pair && is_target(s)).collect();
        let st = |i: u32| self.strs.get_index(i as usize).unwrap().as_str();
        let lr = |c: u32, t: u32, k: u32| (c as f64 * n as f64 / (df[t as usize] as f64 * df[k as usize] as f64)).ln();
        let batches = batches.max(1) as u32;
        let mut kept: Vec<(u32, u32, u32)> = Vec::new();
        for b in 0..batches {
            let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
            for p in self.paras() {
                for &t in p.iter().filter(|&&t| target[t as usize] && t % batches == b) {
                    for &k in p {
                        if k != t && df[k as usize] >= opt.min_pair {
                            *cnt.entry((t, k)).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut by: HashMap<u32, Vec<(f64, u32, u32)>> = HashMap::new();
            for ((t, k), c) in cnt {
                if c < opt.min_pair || lr(c, t, k) < opt.min_lr {
                    continue;
                }
                let g = g2(c, df[t as usize], df[k as usize], n as u32);
                if g >= opt.min_g2 {
                    by.entry(t).or_default().push((g, k, c));
                }
            }
            for (t, mut v) in by {
                // G² の大きい順（同点は文字の順）
                v.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then_with(|| st(x.1).cmp(st(y.1))));
                kept.extend(v.into_iter().take(opt.top).map(|(_, k, c)| (t, k, c)));
            }
        }
        let mut used: Vec<u32> = kept.iter().flat_map(|&(t, k, _)| [t, k]).collect();
        used.sort_unstable();
        used.dedup();
        let mut out = TopicTable {
            units: n as u32,
            df: used.iter().map(|&i| (st(i).to_string(), df[i as usize])).collect(),
            pairs: kept.into_iter().map(|(t, k, c)| (st(t).to_string(), st(k).to_string(), c)).collect(),
        };
        out.df.sort_unstable();
        out.pairs.sort_unstable();
        out
    }
}

/// 1 つの鍵の表記と回数（ファイルの順）。
pub struct Counts<'a> {
    m: &'a BaseModel,
    recs: &'a [Rec],
}

impl<'a> Counts<'a> {
    /// (表記, 分類) の回数。
    pub fn get(&self, surface: &str, cls: Cls) -> u32 {
        self.recs.iter().find(|r| r.cls == cls && self.m.str(r.s) == surface).map_or(0, |r| r.n)
    }

    /// 表記の回数（分類をまたいだ合計）。
    pub fn get_any(&self, surface: &str) -> u32 {
        self.recs.iter().filter(|r| self.m.str(r.s) == surface).map(|r| r.n).sum()
    }

    /// 表記のいちばん多い分類（同数なら先に数えたもの。記録がなければ None）。
    pub fn top_cls(&self, surface: &str) -> Option<Cls> {
        let mut best: Option<(Cls, u32)> = None;
        for r in self.recs.iter().filter(|r| self.m.str(r.s) == surface) {
            if best.is_none_or(|b| r.n > b.1) {
                best = Some((r.cls, r.n));
            }
        }
        best.map(|b| b.0)
    }

    /// (表記, 回数) を順に。
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, u32)> + '_ {
        let m: &'a BaseModel = self.m;
        self.recs.iter().map(move |r| (m.str(r.s), r.n))
    }
}

impl BaseModel {
    fn str(&self, s: Span) -> &str {
        &self.pool[s.off as usize..(s.off + s.len) as usize]
    }

    fn find<'a>(&'a self, t: &'a Table, a: &str, b: &str, c: &str) -> Option<Counts<'a>> {
        let i = t.keys.binary_search_by(|k| (self.str(k.a), self.str(k.b), self.str(k.c)).cmp(&(a, b, c))).ok()?;
        let k = t.keys[i];
        Some(Counts { m: self, recs: &t.recs[k.first as usize..(k.first + k.count) as usize] })
    }

    /// 読みごとの表記の回数。
    pub fn uni(&self, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.uni, reading, "", "")
    }

    /// 直前の語のあとの、読みごとの表記の回数。
    pub fn bi(&self, prev: &str, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.bi, prev, reading, "")
    }

    /// 直前の語が助詞のとき、その前の語と助詞のあとの、読みごとの表記の回数。
    pub fn tri(&self, prev2: &str, prev: &str, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.tri, prev2, prev, reading)
    }

    /// 芯の組：その前の語 prev2（空なら合計）・助詞 prev のあとの、語の芯ごとの回数（get_any(語の芯)。空の芯は合計）。
    pub fn keys(&self, prev2: &str, prev: &str) -> Option<Counts<'_>> {
        self.find(&self.keys, prev2, prev, "")
    }

    /// システム辞書にない名詞（表記ごとの回数。分類はいつも名詞）。
    pub fn words(&self, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.words, reading, "", "")
    }

    /// 表記の回数（読み・分類をまたいだ合計。記録になければ 0）。
    pub fn surface_count(&self, surface: &str) -> u32 {
        self.freq.binary_search_by(|x| self.str(x.0).cmp(surface)).map_or(0, |i| self.freq[i].1)
    }

    /// すべての語の回数の合計。
    pub fn total_count(&self) -> u64 {
        self.total
    }

    /// 話題：段落の数（話題の表がなければ 0）。
    pub fn topic_units(&self) -> u32 {
        self.topic.units
    }

    /// 話題：語の芯が出た段落の数（記録がなければ 0）。
    pub fn key_units(&self, key: &str) -> u32 {
        let df = &self.topic.df;
        df.binary_search_by(|x| self.str(x.0).cmp(key)).map_or(0, |i| df[i].1)
    }

    /// 話題：候補の語の芯 target と文脈の語の芯 context が両方出た段落の数（残した組でなければ 0）。
    pub fn cooc(&self, target: &str, context: &str) -> u32 {
        let tp = &self.topic;
        let Ok(i) = tp.targets.binary_search_by(|x| self.str(x.0).cmp(target)) else {
            return 0;
        };
        let (_, first, count) = tp.targets[i];
        let ctx = &tp.ctx[first as usize..(first + count) as usize];
        ctx.binary_search_by(|x| self.str(x.0).cmp(context)).map_or(0, |j| ctx[j].1)
    }

    /// 語のベクトル：語の芯の行の番号（ベクトルがなければ None）。
    pub fn emb_row(&self, key: &str) -> Option<usize> {
        let ks = &self.emb_keys;
        ks.binary_search_by(|x| self.str(x.0).cmp(key)).ok().map(|i| ks[i].1 as usize)
    }

    /// 語のベクトル：2 つの行の近さ（cos。整数の内積を長さの積で割る）。
    pub fn emb_cos(&self, a: usize, b: usize) -> f64 {
        let d = self.emb_dim;
        let (x, y) = (&self.emb_vecs[a * d..(a + 1) * d], &self.emb_vecs[b * d..(b + 1) * d]);
        let dot: i32 = x.iter().zip(y).map(|(&p, &q)| p as i32 * q as i32).sum();
        dot as f64 / (self.emb_norm[a] * self.emb_norm[b])
    }

    pub fn sizes(&self) -> Sizes {
        Sizes {
            readings: self.uni.keys.len(),
            pairs: self.bi.keys.len(),
            triples: self.tri.keys.len(),
            key_pairs: self.keys.keys.len(),
            words: self.words.recs.len(),
            topic_keys: self.topic.targets.len(),
            topic_pairs: self.topic.ctx.len(),
            emb_words: self.emb_keys.len(),
        }
    }

    /// ファイルから読む。
    pub fn open(path: &Path) -> Result<BaseModel> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("{} を読めません（scripts/build_base.sh で作ってください）", path.display()))?;
        Self::parse(&text).with_context(|| format!("{} を読めません", path.display()))
    }

    /// 基礎の記録の中身（ファイルの文字列）から読む。
    pub fn parse(text: &str) -> Result<BaseModel> {
        let mut lines = text.split_terminator('\n');
        if !lines.next().is_some_and(|h| h == HEADER || HEADERS_OLD.contains(&h)) {
            bail!("基礎の記録の形ではありません");
        }
        let mut m = BaseModel::default();
        // 同じ文字列は 1 度だけ pool に入れる
        fn intern<'t>(seen: &mut HashMap<&'t str, Span>, pool: &mut String, s: &'t str) -> Span {
            *seen.entry(s).or_insert_with(|| {
                let off = pool.len() as u32;
                pool.push_str(s);
                Span { off, len: s.len() as u32 }
            })
        }
        let mut seen: HashMap<&str, Span> = HashMap::new();
        // 表ごとに、鍵と表記をファイルの順に入れ、あとで鍵だけを鍵の順に並べる（同じ鍵の行は続いている）
        let mut tables: [Table; 5] = Default::default();
        let mut last: [(&str, &str, &str); 5] = Default::default();
        // 話題の表：(語の芯, 段落の数) と (候補, 文脈の語, 段落の数)
        let mut df: Vec<(Span, u32)> = Vec::new();
        let mut pairs: Vec<(Span, Span, u32)> = Vec::new();
        for line in lines {
            let mut f = line.split('\t');
            let mut next = || f.next().with_context(|| format!("基礎の記録の行の形が違います：{line}"));
            let kind = next()?;
            if kind == "e" {
                let k = next()?;
                let v = b64_decode(next()?).with_context(|| format!("語のベクトルが読めません：{line}"))?;
                if v.is_empty() || (m.emb_dim != 0 && v.len() != m.emb_dim) {
                    bail!("語のベクトルの次元が違います：{line}");
                }
                m.emb_dim = v.len();
                let sp = intern(&mut seen, &mut m.pool, k);
                m.emb_keys.push((sp, m.emb_keys.len() as u32));
                let sq: i32 = v.iter().map(|&b| (b as i8 as i32).pow(2)).sum();
                if sq == 0 {
                    bail!("語のベクトルが 0 です：{line}");
                }
                m.emb_norm.push((sq as f64).sqrt());
                m.emb_vecs.extend(v.iter().map(|&b| b as i8));
                continue;
            }
            if matches!(kind, "n" | "k" | "c") {
                let mut sp = |x| intern(&mut seen, &mut m.pool, x);
                let num = |x: &str| x.parse::<u32>().with_context(|| format!("回数が読めません：{line}"));
                match kind {
                    "n" => m.topic.units = num(next()?)?,
                    "k" => {
                        let k = sp(next()?);
                        df.push((k, num(next()?)?));
                    }
                    _ => {
                        let (t, k) = (next()?, next()?);
                        let (t, k) = (sp(t), sp(k));
                        pairs.push((t, k, num(next()?)?));
                    }
                }
                continue;
            }
            let (t, a, b, c) = match kind {
                "u" => (0, next()?, "", ""),
                "b" => (1, next()?, next()?, ""),
                "t" => (2, next()?, next()?, next()?),
                "w" => (3, next()?, "", ""),
                "g" => (4, next()?, next()?, ""),
                _ => bail!("基礎の記録の行の形が違います：{line}"),
            };
            let s = next()?;
            let cls = if t >= 3 { "N" } else { next()? };
            let n = next()?;
            let cls = Cls::parse(cls).with_context(|| format!("知らない品詞の分類です：{cls}"))?;
            let n: u32 = n.parse().with_context(|| format!("回数が読めません：{line}"))?;
            let tb = &mut tables[t];
            if tb.keys.is_empty() || last[t] != (a, b, c) {
                let mut sp = |x| intern(&mut seen, &mut m.pool, x);
                let (sa, sb, sc) = (sp(a), sp(b), sp(c));
                tb.keys.push(Key { a: sa, b: sb, c: sc, first: tb.recs.len() as u32, count: 0 });
                last[t] = (a, b, c);
            }
            tb.keys.last_mut().unwrap().count += 1;
            let ss = intern(&mut seen, &mut m.pool, s);
            tb.recs.push(Rec { s: ss, cls, n });
        }
        drop(seen);
        let pool = &m.pool;
        let st = |s: Span| &pool[s.off as usize..(s.off + s.len) as usize];
        let key = |k: &Key| (st(k.a), st(k.b), st(k.c));
        for tb in tables.iter_mut() {
            if !tb.keys.windows(2).all(|w| key(&w[0]) < key(&w[1])) {
                tb.keys.sort_unstable_by(|x, y| key(x).cmp(&key(y)));
            }
            for w in tb.keys.windows(2) {
                if key(&w[0]) == key(&w[1]) {
                    let (a, b, c) = key(&w[0]);
                    bail!("基礎の記録に同じ鍵が 2 か所あります：{a} {b} {c}");
                }
            }
            tb.keys.shrink_to_fit();
            tb.recs.shrink_to_fit();
        }
        let [uni, bi, tri, words, keys] = tables;
        (m.uni, m.bi, m.tri, m.words, m.keys) = (uni, bi, tri, words, keys);
        if !df.windows(2).all(|w| st(w[0].0) < st(w[1].0)) {
            df.sort_unstable_by(|x, y| st(x.0).cmp(st(y.0)));
            if let Some(w) = df.windows(2).find(|w| st(w[0].0) == st(w[1].0)) {
                bail!("基礎の記録に同じ語の芯が 2 か所あります：{}", st(w[0].0));
            }
        }
        let pkey = |x: &(Span, Span, u32)| (st(x.0), st(x.1));
        if !pairs.windows(2).all(|w| pkey(&w[0]) < pkey(&w[1])) {
            pairs.sort_unstable_by(|x, y| pkey(x).cmp(&pkey(y)));
            if let Some(w) = pairs.windows(2).find(|w| pkey(&w[0]) == pkey(&w[1])) {
                let (a, b) = pkey(&w[0]);
                bail!("基礎の記録に同じ話題の組が 2 か所あります：{a} {b}");
            }
        }
        for (i, &(t, k, c)) in pairs.iter().enumerate() {
            if m.topic.targets.last().is_none_or(|x| st(x.0) != st(t)) {
                m.topic.targets.push((t, i as u32, 0));
            }
            m.topic.targets.last_mut().unwrap().2 += 1;
            m.topic.ctx.push((k, c));
        }
        m.topic.df = df;
        if !m.emb_keys.windows(2).all(|w| st(w[0].0) < st(w[1].0)) {
            m.emb_keys.sort_unstable_by(|x, y| st(x.0).cmp(st(y.0)));
            if let Some(w) = m.emb_keys.windows(2).find(|w| st(w[0].0) == st(w[1].0)) {
                bail!("基礎の記録に同じ語のベクトルが 2 か所あります：{}", st(w[0].0));
            }
        }
        // 表記ごとの回数（同じ文字列は同じ Span なので、場所で数える）
        let mut freq: HashMap<u32, (Span, u32)> = HashMap::new();
        for r in &m.uni.recs {
            freq.entry(r.s.off).or_insert((r.s, 0)).1 += r.n;
            m.total += r.n as u64;
        }
        m.freq = freq.into_values().collect();
        m.freq.sort_unstable_by(|x, y| st(x.0).cmp(st(y.0)));
        m.topic.df.shrink_to_fit();
        m.topic.targets.shrink_to_fit();
        m.topic.ctx.shrink_to_fit();
        m.emb_keys.shrink_to_fit();
        m.emb_vecs.shrink_to_fit();
        m.pool.shrink_to_fit();
        Ok(m)
    }

    /// 一般の文章から学んだ記録を、基礎の記録のファイルに書く（使うのは model の uni・bi・words と tri・芯の組、話題の表、語のベクトル）。
    pub fn write(model: &UserModel, tri: &TriCounts, topic: &TopicTable, emb: &EmbTable, path: &Path) -> Result<()> {
        if let Some(d) = path.parent() {
            fs::create_dir_all(d)?;
        }
        let f = fs::File::create(path).with_context(|| format!("{} に書けません", path.display()))?;
        let mut w = std::io::BufWriter::new(f);
        writeln!(w, "{HEADER}")?;
        let ok = |s: &str| !s.contains(['\t', '\n', '\r']);
        // 表ごとに鍵の順に書く（読むときに並べ替えずに済む）
        let mut uni: Vec<_> = model.uni.iter().collect();
        uni.sort_unstable_by(|x, y| x.0.cmp(y.0));
        for (r, c) in uni {
            for (k, n) in c {
                if ok(r) && ok(&k.0) {
                    writeln!(w, "u\t{r}\t{}\t{}\t{n}", k.0, k.1.as_str())?;
                }
            }
        }
        let mut bi: Vec<_> = model.bi.iter().collect();
        bi.sort_unstable_by(|x, y| (&x.0 .0, &x.0 .1).cmp(&(&y.0 .0, &y.0 .1)));
        for (pr, c) in bi {
            for (k, n) in c {
                if ok(&pr.0) && ok(&pr.1) && ok(&k.0) {
                    writeln!(w, "b\t{}\t{}\t{}\t{}\t{n}", pr.0, pr.1, k.0, k.1.as_str())?;
                }
            }
        }
        let mut tris: Vec<_> = tri.iter().collect();
        tris.sort_unstable_by(|x, y| x.0.cmp(&y.0));
        for ((a, b, r), c) in tris {
            for (s, cls, n) in c {
                if ok(a) && ok(b) && ok(r) && ok(s) {
                    writeln!(w, "t\t{a}\t{b}\t{r}\t{s}\t{}\t{n}", cls.as_str())?;
                }
            }
        }
        let mut keys: Vec<_> = tri.iter_keys().collect();
        keys.sort_unstable_by(|x, y| x.0.cmp(&y.0));
        for ((a, b), c) in keys {
            for (k, n) in c {
                if ok(a) && ok(b) && ok(k) {
                    writeln!(w, "g\t{a}\t{b}\t{k}\t{n}")?;
                }
            }
        }
        let mut words: Vec<_> = model.words.iter().collect();
        words.sort_unstable_by(|x, y| x.0.cmp(y.0));
        for (r, c) in words {
            for (s, n) in c {
                if ok(r) && ok(s) {
                    writeln!(w, "w\t{r}\t{s}\t{n}")?;
                }
            }
        }
        if topic.units > 0 {
            writeln!(w, "n\t{}", topic.units)?;
            for (k, n) in topic.df.iter().filter(|x| ok(&x.0)) {
                writeln!(w, "k\t{k}\t{n}")?;
            }
            for (t, k, n) in topic.pairs.iter().filter(|x| ok(&x.0) && ok(&x.1)) {
                writeln!(w, "c\t{t}\t{k}\t{n}")?;
            }
        }
        for (k, v) in emb.rows.iter().filter(|x| ok(&x.0) && x.1.len() == emb.dim) {
            let b: Vec<u8> = v.iter().map(|&x| x as u8).collect();
            writeln!(w, "e\t{k}\t{}", b64_encode(&b))?;
        }
        w.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user_model::{Pair, SurfCls};

    #[test]
    fn count_particle_pairs() {
        let tok = |s: &str, r: &str, cls: Cls| Token {
            surface: s.into(),
            reading: Some(r.into()),
            pos: String::new(),
            content: cls.is_content(),
            key: None,
            cls,
            lemma: s.into(),
            base: s.into(),
        };
        let mut tri = TriCounts::new();
        // 写真 を 撮っ た／雨 が 降っ た：読みごとの表記はどの助詞でも、語の芯は「を」のあとだけ数える
        tri.count(&[
            tok("写真", "しゃしん", Cls::N),
            tok("を", "を", Cls::P),
            tok("撮っ", "とっ", Cls::V),
            tok("た", "た", Cls::AUX),
        ]);
        tri.count(&[tok("雨", "あめ", Cls::N), tok("が", "が", Cls::P), tok("降っ", "ふっ", Cls::V)]);
        // 写真 を よく 撮る：助詞のすぐあとでない語は数えない
        tri.count(&[
            tok("写真", "しゃしん", Cls::N),
            tok("を", "を", Cls::P),
            tok("よく", "よく", Cls::ADV),
            tok("撮る", "とる", Cls::V),
        ]);
        let mut keys: Vec<_> = tri.iter_keys().map(|(k, v)| (k.0.to_string(), k.1.to_string(), v.len())).collect();
        keys.sort();
        assert_eq!(keys, [("".into(), "を".into(), 2), ("写真".into(), "を".into(), 2)]);
        let k: HashMap<_, _> = tri.iter_keys().find(|(k, _)| *k == ("写真", "を")).unwrap().1.into_iter().collect();
        assert_eq!((k.get("撮").copied(), k.get("").copied(), k.get("よく").copied()), (Some(1), Some(1), None));
    }

    #[test]
    fn round_trip() {
        let mut m = UserModel::new();
        m.uni.entry("さら".into()).or_default().insert(SurfCls("皿".into(), Cls::N), 5);
        m.uni.get_mut("さら").unwrap().insert(SurfCls("更".into(), Cls::ADV), 9);
        m.uni.entry("あ".into()).or_default().insert(SurfCls("亜".into(), Cls::N), 2);
        m.uni.entry("ざら".into()).or_default().insert(SurfCls("皿".into(), Cls::N), 1);
        m.bi.entry(Pair("の".into(), "さら".into())).or_default().insert(SurfCls("皿".into(), Cls::N), 4);
        m.words.entry("しょうでんりょく".into()).or_default().insert("省電力".into(), 7);
        let dir = std::env::temp_dir().join(format!("kotonami-base-test-{}", std::process::id()));
        let p = dir.join("base.tsv");
        let mut tri = TriCounts::new();
        tri.add("肩", "を", "いためる", "痛める", Cls::V, 4);
        let mut t2 = TriCounts::new();
        t2.add("野菜", "を", "いためる", "炒める", Cls::V, 5);
        t2.add("肩", "を", "いためる", "痛める", Cls::V, 2);
        t2.add("肩", "を", "いためる", "傷める", Cls::V, 1);
        tri.add_key("床", "を", "拭", 3);
        let mut t3 = TriCounts::new();
        t3.add_key("床", "を", "拭", 1);
        t3.add_key("床", "を", "吹", 1);
        t3.add_key("風", "が", "吹", 5);
        t2.merge(t3);
        tri.merge(t2);
        tri.prune(2, 2);
        let mut tc = TopicCounts::new();
        for para in [
            &["熱帯魚", "水槽", "観賞"][..],
            &["熱帯魚", "観賞"],
            &["映画", "鑑賞"],
            &["映画", "鑑賞", "音楽"],
            &["水槽"],
        ] {
            tc.add(&para.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        }
        tc.add(&[]); // 語のない段落は数えない
        let mut t2 = TopicCounts::new();
        t2.add(&["映画".to_string(), "観賞".to_string(), "映画".to_string()]);
        tc.merge(t2);
        assert_eq!(tc.units(), 6);
        let opt = TopicOpts { min_pair: 2, min_lr: 0.0, min_g2: 0.0, top: 1 };
        let topic = tc.finish(|k| k == "観賞" || k == "鑑賞", opt, 2);
        // 観賞：熱帯魚 2 段落（6×2/(3×2) → log 2）・映画 1 段落（捨てる）。鑑賞：映画 2 段落（6×2/(2×3) → log 2）
        assert_eq!(topic.units, 6);
        assert_eq!(
            topic.pairs,
            vec![("観賞".to_string(), "熱帯魚".to_string(), 2), ("鑑賞".to_string(), "映画".to_string(), 2)]
        );
        let emb =
            EmbTable { dim: 2, rows: vec![("映画".to_string(), vec![3, 4]), ("鑑賞".to_string(), vec![-4, 3])] };
        BaseModel::write(&m, &tri, &topic, &emb, &p).unwrap();
        let b = BaseModel::open(&p).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let u = b.uni("さら").unwrap();
        assert_eq!((u.get("皿", Cls::N), u.get("更", Cls::ADV), u.get("皿", Cls::V)), (5, 9, 0));
        assert_eq!(b.uni("あ").unwrap().get("亜", Cls::N), 2);
        assert!(b.uni("さ").is_none());
        assert_eq!(b.bi("の", "さら").unwrap().get("皿", Cls::N), 4);
        assert!(b.bi("を", "さら").is_none());
        assert_eq!(b.words("しょうでんりょく").unwrap().iter().collect::<Vec<_>>(), vec![("省電力", 7)]);
        assert_eq!(b.tri("野菜", "を", "いためる").unwrap().get("炒める", Cls::V), 5);
        let c = b.tri("肩", "を", "いためる").unwrap();
        assert_eq!((c.get("痛める", Cls::V), c.get("傷める", Cls::V)), (6, 0));
        assert!(b.tri("野菜", "を", "いため").is_none());
        // 表記ごとの回数は読みをまたいで足す（さら・ざら の 皿）
        assert_eq!((b.surface_count("皿"), b.surface_count("更"), b.surface_count("鉢")), (6, 9, 0));
        assert_eq!(b.total_count(), 17);
        assert_eq!(b.bi("の", "さら").unwrap().get_any("皿"), 4);
        assert_eq!(
            b.sizes(),
            Sizes {
                readings: 3,
                pairs: 1,
                triples: 2,
                words: 1,
                key_pairs: 4,
                topic_keys: 2,
                topic_pairs: 2,
                emb_words: 2
            }
        );
        // 語のベクトル：(3, 4) と (−4, 3) は直交、自分とは 1
        let (a, c) = (b.emb_row("映画").unwrap(), b.emb_row("鑑賞").unwrap());
        assert_eq!((b.emb_cos(a, a), b.emb_cos(a, c), b.emb_row("観賞")), (1.0, 0.0, None));
        // 芯の組：床 を のあと 拭 4・吹 1（2 回より少ないので捨てる）。合計の行も（床 を のあと 5、を のあとの 拭 4）
        let k = b.keys("床", "を").unwrap();
        assert_eq!((k.get_any("拭"), k.get_any("吹"), k.get_any("")), (4, 0, 5));
        assert_eq!((b.keys("", "を").unwrap().get_any("拭"), b.keys("", "が").unwrap().get_any("")), (4, 5));
        assert!(b.keys("床", "が").is_none());
        assert_eq!((b.topic_units(), b.key_units("観賞"), b.key_units("映画"), b.key_units("水槽")), (6, 3, 3, 0));
        assert_eq!(
            (b.cooc("観賞", "熱帯魚"), b.cooc("鑑賞", "映画"), b.cooc("観賞", "映画"), b.cooc("映画", "鑑賞")),
            (2, 2, 0, 0)
        );
    }
}
