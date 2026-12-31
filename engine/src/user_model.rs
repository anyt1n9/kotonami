//! あなたの書き方を覚えるモデル。中身はすべて PC の中だけに置く。
//!
//! 覚えるもの
//! - uni   : 読みごとに、どの表記を選んだか（例：しよう → 仕様 12 回・使用 30 回）。品詞の粗い分類ごとに分ける
//!   （キーは (表記, 分類)。助詞の「て」を何度打っても、名詞の「手」には効かないように）
//! - bi    : 直前の語のあとで、その読みにどの表記を選んだか（例：「の」のあとの しよう）
//! - cooc  : 同じ段落に一緒に出た語の芯（話題の手がかり。例：熱帯魚 と 観賞）
//! - words : システム辞書にない語（固有名詞・専門用語）。自動で自分の辞書に足す
//! - notation : 語の芯（漢字の部分とその読み）ごとに、かなと漢字のどちらで書いたか（例：繋（つな）→ かな 6 回）。
//!   活用形・複合語をまたいで効く（「つなぐ」「つないで」と書いていれば「つながない」もかなに）。
//!   かなで書いた語の漢字は、形態素解析の正規化した形から知る（「について」の「つい」は「つく」で、付く とは分ける）
//! - kana  : 読みごとに、ひらがなで書いた語が「漢字のない語」（助詞の「か」・について の「つい」）だったか、
//!   「漢字のある語をかなで書いたもの」だったか（表記の学習で、ひらがなの候補のどれだけを漢字の語の分と見るかに使う）
//!
//! - docs  : 文書ごとの記録（上と同じものを文書ごとに。上の記録は、その合計）。文書に分けて学んだときだけ持つ。
//!   変換のときは、いまの文脈がそれぞれの文書の話題にどれだけ近いかで、文書ごとの記録の重みを変える
//!   （技術の文書と写真の説明の両方を学んでも、技術の文書を打つときは技術の文書の記録が効く）。
//!   打ちながら学んだものは「打った文章」という 1 つの文書に入れる
//!
//! 並びは覚えた順のまま持つ（IndexMap）。候補を足す順・同点のときの順が、実行ごとに変わらないように。
//! 保存の形（JSON）は Python の試作（ime/user_model.py）と同じなので、どちらで覚えたものも読める。

use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use anyhow::{Context as _, Result};
use indexmap::{Equivalent, IndexMap};
use serde::{Deserialize, Serialize};

#[cfg(feature = "sudachi")]
use crate::analyze::{Analyzer, Unit};
use crate::analyze::{Cls, Token};
use crate::dictionary::SystemDictionary;
use crate::text::{has_kanji, is_digit, is_hiragana, is_ja, is_space, stem, typing_reading, word_key};
#[cfg(feature = "sudachi")]
use crate::text::{sentences, splitlines};

/// 文の頭・記号のあと（直前の語の印）。
pub const BOS: &str = "<BOS>";
/// 数字のあと（直前の語の印）。
pub const NUM: &str = "<NUM>";
/// 文の途中（直前が語・閉じ括弧・英字など。直前の語の印）。記録を引くときは <BOS> と同じに扱い、
/// 文の頭でだけ効かせること（文の頭の助詞を減点する）には使わない。
pub const MID: &str = "<MID>";
/// 読点のあと（直前の語の印）。<MID> と同じに扱うが、接尾語が来ないことだけは文の頭と同じ
/// （英字のあとには Python製 のように接尾語が来られるので、<MID> と分ける）。
pub const CMA: &str = "<CMA>";
/// 読点（このあとの印が <CMA>）。
const COMMAS: &str = "、，,";
/// このあとが文の頭になる文字（改行・文の終わり・開き括弧）。
const STARTS_AFTER: &str = "。．.！？!?「『（(【［[〈《〔｛{“‘";

/// (表記, 品詞の分類)。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SurfCls(pub String, pub Cls);

/// SurfCls を文字列を作らずに引くための鍵。
#[derive(Hash)]
pub struct SurfClsRef<'a>(pub &'a str, pub Cls);

impl Equivalent<SurfCls> for SurfClsRef<'_> {
    fn equivalent(&self, key: &SurfCls) -> bool {
        self.0 == key.0 && self.1 == key.1
    }
}

/// (直前の語, 読み)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair(pub String, pub String);

impl Hash for Pair {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.0.as_str().hash(h);
        self.1.as_str().hash(h);
    }
}

/// Pair を文字列を作らずに引くための鍵。
pub struct PairRef<'a>(pub &'a str, pub &'a str);

impl Hash for PairRef<'_> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.0.hash(h);
        self.1.hash(h);
    }
}

impl Equivalent<Pair> for PairRef<'_> {
    fn equivalent(&self, key: &Pair) -> bool {
        self.0 == key.0 && self.1 == key.1
    }
}

pub type Counts = IndexMap<SurfCls, u32>;

/// 表記の回数：(かなで書いた回数, 漢字で書いた回数)。
pub type Notation = (u32, u32);

/// 表記の記録に使う、語の芯・その読み・かなで書いたか。
/// 漢字で書いた語は表記から（付け → 付・つ）、かなで書いた語は正規化した形から（つなが → 繋ぐ・つなぐ → 繋・つな）。
pub fn notation_of(t: &Token) -> Option<(&str, &str, bool)> {
    let r = t.reading.as_deref()?;
    if has_kanji(&t.surface) {
        stem(&t.surface, r).map(|(k, rk)| (k, rk, false))
    } else if is_hiragana(&t.surface) && has_kanji(&t.lemma) && is_hiragana(&t.base) {
        stem(&t.lemma, &t.base).map(|(k, rk)| (k, rk, true))
    } else {
        None
    }
}

pub fn is_number(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| is_digit(c) || matches!(c, ',' | '.' | '，' | '．'))
}

/// カーソルの直前の文字から、直前の語の印を決める
/// （何もない・改行・文の終わり・開き括弧なら <BOS>、数字なら <NUM>、読点なら <CMA>、それ以外は <MID>）。
pub fn prev_marker(text_before: &str) -> &'static str {
    let t = text_before.trim_end_matches([' ', '\u{3000}']);
    match t.chars().last() {
        None => BOS,
        Some(c) if is_digit(c) => NUM,
        Some(c) if is_space(c) || STARTS_AFTER.contains(c) => BOS,
        Some(c) if COMMAS.contains(c) => CMA,
        Some(_) => MID,
    }
}

#[derive(Clone, Debug, Default)]
pub struct UserModel {
    pub uni: IndexMap<String, Counts>,
    pub bi: IndexMap<Pair, Counts>,
    pub key_count: IndexMap<String, u32>,
    pub cooc: IndexMap<String, IndexMap<String, u32>>,
    pub n_units: u32,
    pub words: IndexMap<String, IndexMap<String, u32>>,
    pub notation: IndexMap<Pair, Notation>,
    /// 読み → (漢字のない語の回数, 漢字のある語をかなで書いた回数)
    pub kana: IndexMap<String, (u32, u32)>,
    /// 文書ごとの記録（空なら文書を分けない。あれば uni・bi・key_count・n_units はその合計）
    pub docs: Vec<DocPart>,
    /// いま学んでいる文書（start_doc から end_doc まで。なければ「打った文章」）
    cur: Option<usize>,
    /// 打ちながら学ぶものを入れる「打った文章」（route_typed で選んだもの。なければ最初の「打った文章」）
    typed: Option<usize>,
}

/// 打ちながら学ぶものを入れる先（route_typed）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Typed {
    /// この番号の「打った文章」
    To(usize),
    /// 新しい「打った文章」
    New,
}

/// 1 つの文書から学んだ記録（m の docs は空）。
#[derive(Clone, Debug, Default)]
pub struct DocPart {
    pub name: String,
    pub m: UserModel,
}

/// ファイルから学ぶときの文書の名前（ファイルの名前）。
pub fn doc_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// 打ちながら学んだものを入れる文書の名前（2 つ目からは「打った文章 2」のように番号をつける）。
pub const TYPED_DOC: &str = "打った文章";

/// 打ちながら学んだものを入れる文書の名前か。
pub fn is_typed_doc(name: &str) -> bool {
    name == TYPED_DOC
        || name
            .strip_prefix(TYPED_DOC)
            .and_then(|r| r.strip_prefix(' '))
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}
/// 文書を分ける前に学んでいたものを入れる文書の名前。
pub const EARLIER_DOC: &str = "前の記録";

/// 覚えた量（evaluate で表示する）。
#[derive(Debug, Serialize)]
pub struct Stats {
    #[serde(rename = "読みの数")]
    pub readings: usize,
    #[serde(rename = "覚えた語の延べ数")]
    pub tokens: u64,
    #[serde(rename = "直前の語との組")]
    pub pairs: usize,
    #[serde(rename = "話題の語")]
    pub keys: usize,
    #[serde(rename = "自分の辞書に足した語")]
    pub words: usize,
    #[serde(rename = "表記を覚えた語の芯")]
    pub notation: usize,
    /// 文書を分けていなければ 0（書かない）
    #[serde(rename = "文書の数", skip_serializing_if = "is_zero")]
    pub docs: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// 覚えた語（learned_words）：表記、その読み（多く使った順）、使った回数。
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LearnedWord {
    #[serde(rename = "表記")]
    pub surface: String,
    #[serde(rename = "読み")]
    pub readings: Vec<String>,
    #[serde(rename = "回数")]
    pub count: u64,
}

fn bump(c: &mut Counts, surface: &str, cls: Cls) {
    match c.get_mut(&SurfClsRef(surface, cls)) {
        Some(n) => *n += 1,
        None => {
            c.insert(SurfCls(surface.to_string(), cls), 1);
        }
    }
}

fn bump_bi(m: &mut IndexMap<Pair, Counts>, prev: &str, r: &str, surface: &str, cls: Cls) {
    match m.get_mut(&PairRef(prev, r)) {
        Some(c) => bump(c, surface, cls),
        None => {
            let mut c = Counts::new();
            bump(&mut c, surface, cls);
            m.insert(Pair(prev.to_string(), r.to_string()), c);
        }
    }
}

/// 頻度と直前の語の記録から表記を消す。消した回数を返す。
fn forget_counts(uni: &mut IndexMap<String, Counts>, bi: &mut IndexMap<Pair, Counts>, surface: &str) -> u64 {
    let mut n = 0u64;
    for c in uni.values_mut() {
        c.retain(|k, v| {
            if k.0 == surface {
                n += *v as u64;
                false
            } else {
                true
            }
        });
    }
    bi.retain(|k, _| k.0 != surface); // その語のあとの記録は丸ごと
    for c in bi.values_mut() {
        c.retain(|k, v| {
            if k.0 == surface {
                n += *v as u64;
                false
            } else {
                true
            }
        });
    }
    n
}

fn bump_str(c: &mut IndexMap<String, u32>, k: &str) {
    match c.get_mut(k) {
        Some(n) => *n += 1,
        None => {
            c.insert(k.to_string(), 1);
        }
    }
}

fn entry<'a, V: Default>(m: &'a mut IndexMap<String, V>, k: &str) -> &'a mut V {
    if !m.contains_key(k) {
        m.insert(k.to_string(), V::default());
    }
    m.get_mut(k).unwrap()
}

/// 重なりを除いて、出てきた順に並べる。
fn dedup_ordered(keys: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = indexmap::IndexSet::new();
    for k in keys {
        seen.insert(k);
    }
    seen.into_iter().collect()
}

/// 確定した変換の 1 区切り（ブラウザ版が、形態素解析の代わりに学ぶもの）。
#[derive(Clone, Copy, Debug)]
pub struct Confirmed<'a> {
    /// 読み（ひらがな）
    pub reading: &'a str,
    /// 選んだ表記
    pub surface: &'a str,
    /// 選んだ候補の品詞の分類（engine::Candidate::cls）
    pub cls: Cls,
    /// ひらがなを選んだときの、漢字で書いた形（候補のうち一番上の漢字）。かなで書いた記録に使う
    pub kanji: Option<&'a str>,
}

/// 確定した区切りを、形態素解析の結果と同じ形の語にする。
pub fn tokens_of(segs: &[Confirmed]) -> Vec<Token> {
    segs.iter()
        .map(|c| {
            let reading = typing_reading(c.surface, c.reading);
            let pos = match c.cls {
                Cls::N => "名詞",
                Cls::V => "動詞",
                Cls::ADJ => "形容詞",
                Cls::ADV => "副詞",
                other => other.as_str(),
            };
            let lemma = match c.kanji {
                Some(k) if is_hiragana(c.surface) && has_kanji(k) => k,
                _ => c.surface,
            };
            Token {
                surface: c.surface.to_string(),
                content: c.cls.is_content() && reading.is_some(),
                reading,
                pos: pos.to_string(),
                key: word_key(c.surface).map(str::to_string),
                cls: c.cls,
                lemma: lemma.to_string(),
                base: c.reading.to_string(),
            }
        })
        .collect()
}

impl UserModel {
    pub const MAX_KEYS_PER_UNIT: usize = 60;

    pub fn new() -> UserModel {
        UserModel::default()
    }

    // ---- 学ぶ ---------------------------------------------------------

    /// 1 文ぶんの語の並びから覚える（文書に分けていれば、いま学んでいる文書の記録にも）。話題の手がかり（語の芯）を返す。
    pub fn learn_tokens(&mut self, toks_a: &[Token], toks_c: &[Token], sysdict: &SystemDictionary) -> Vec<String> {
        if let Some(d) = self.doc_index() {
            self.docs[d].m.learn_tokens_here(toks_a, toks_c, sysdict);
        }
        self.learn_tokens_here(toks_a, toks_c, sysdict)
    }

    fn learn_tokens_here(&mut self, toks_a: &[Token], toks_c: &[Token], sysdict: &SystemDictionary) -> Vec<String> {
        let mut prev = BOS.to_string(); // 文の頭・記号のあとは <BOS>、数字のあとは <NUM> を直前の語として覚える
        for t in toks_a {
            let Some(r) = &t.reading else {
                prev = if is_number(&t.surface) { NUM } else { BOS }.to_string();
                continue;
            };
            bump(entry(&mut self.uni, r), &t.surface, t.cls);
            let nt = notation_of(t);
            if is_hiragana(&t.surface) {
                let c = entry(&mut self.kana, r);
                if matches!(nt, Some((_, _, true))) {
                    c.1 += 1;
                } else {
                    c.0 += 1;
                }
            }
            if let Some((k, rk, kana)) = nt {
                let n = match self.notation.get_mut(&PairRef(k, rk)) {
                    Some(n) => n,
                    None => {
                        self.notation.insert(Pair(k.to_string(), rk.to_string()), (0, 0));
                        self.notation.last_mut().unwrap().1
                    }
                };
                if kana {
                    n.0 += 1;
                } else {
                    n.1 += 1;
                }
            }
            bump_bi(&mut self.bi, &prev, r, &t.surface, t.cls);
            prev = t.surface.clone();
        }
        let a_set: std::collections::HashSet<(Option<&str>, &str)> =
            toks_a.iter().map(|t| (t.reading.as_deref(), t.surface.as_str())).collect();
        for t in toks_c {
            // 長い単位（使用量・利用規約など）
            if let Some(r) = &t.reading {
                if !a_set.contains(&(Some(r.as_str()), t.surface.as_str())) {
                    bump(entry(&mut self.uni, r), &t.surface, t.cls);
                }
            }
        }
        for t in toks_a.iter().chain(toks_c) {
            if let (Some(r), Some(_)) = (&t.reading, &t.key) {
                if t.pos == "名詞" && r.chars().count() >= 2 && !sysdict.has(r, &t.surface) {
                    bump_str(entry(&mut self.words, r), &t.surface);
                }
            }
        }
        // 話題の手がかり（語の芯）を、出てきた順に重なりなく返す
        dedup_ordered(toks_a.iter().chain(toks_c).filter(|t| t.content).filter_map(|t| t.key.clone()))
    }

    /// 1 段落の話題の手がかり（語の芯）を覚える（文書に分けていれば、いま学んでいる文書の記録にも）。
    pub fn learn_keys(&mut self, keys: Vec<String>) {
        if let Some(d) = self.doc_index() {
            self.docs[d].m.learn_keys_here(keys.clone());
        }
        self.learn_keys_here(keys);
    }

    fn learn_keys_here(&mut self, keys: Vec<String>) {
        let mut keys = dedup_ordered(keys);
        keys.truncate(Self::MAX_KEYS_PER_UNIT); // 段落の前から MAX_KEYS_PER_UNIT 語まで
        if keys.is_empty() {
            return;
        }
        self.n_units += 1;
        for a in &keys {
            bump_str(&mut self.key_count, a);
            let ca = entry(&mut self.cooc, a);
            for b in &keys {
                if a != b {
                    bump_str(ca, b);
                }
            }
        }
    }

    /// 新しい文書を学び始める（end_doc までに学んだものを、この文書の記録にする）。
    /// まだ文書を分けていなくて、学んだものがあれば、それを先に「前の記録」という文書にする。
    pub fn start_doc(&mut self, name: &str) {
        self.split_earlier();
        self.docs.push(DocPart { name: name.to_string(), m: UserModel::new() });
        self.cur = Some(self.docs.len() - 1);
    }

    /// 文書を学び終える。何も学ばなかった文書は捨てる。このあと学ぶもの（打ちながら学ぶもの）は「打った文章」に入る。
    pub fn end_doc(&mut self) {
        if let Some(d) = self.cur.take() {
            if self.docs[d].m.is_blank() {
                self.docs.remove(d);
                self.typed = match self.typed {
                    Some(t) if t == d => None,
                    Some(t) if t > d => Some(t - 1),
                    t => t,
                };
            }
        }
    }

    /// 「打った文章」の番号（docs の中の位置）。
    pub fn typed_docs(&self) -> Vec<usize> {
        self.docs.iter().enumerate().filter(|(_, d)| is_typed_doc(&d.name)).map(|(i, _)| i).collect()
    }

    /// このあと打ちながら学ぶものを入れる「打った文章」を決める（Converter::route_typed で選ぶ）。
    /// New なら新しい「打った文章」を作る（まだ文書を分けていなくて、学んだものがあれば、それは「前の記録」にする）。
    pub fn route_typed(&mut self, to: Typed) {
        match to {
            Typed::To(i) => self.typed = Some(i),
            Typed::New => {
                self.split_earlier();
                let k = self.typed_docs().len();
                let name = if k == 0 { TYPED_DOC.to_string() } else { format!("{TYPED_DOC} {}", k + 1) };
                self.docs.push(DocPart { name, m: UserModel::new() });
                self.typed = Some(self.docs.len() - 1);
            }
        }
    }

    /// 文書を分けていないときに学んだもの（合計）を、1 つの文書にする。
    fn split_earlier(&mut self) {
        if self.docs.is_empty() && !self.is_blank() {
            self.docs.push(self.as_part(EARLIER_DOC));
        }
    }

    /// 何も学んでいないか（自分の辞書の語・表記の記録も含めて）。
    fn is_blank(&self) -> bool {
        self.n_units == 0 && self.uni.is_empty() && self.bi.is_empty() && self.words.is_empty() && self.notation.is_empty()
    }

    /// この記録（文書の並びは除く）を、1 つの文書にする。
    fn as_part(&self, name: &str) -> DocPart {
        let mut m = self.clone();
        m.docs.clear();
        m.cur = None;
        m.typed = None;
        DocPart { name: name.to_string(), m }
    }

    /// いま学んでいるものを入れる文書（文書を分けていなければ None。start_doc の外なら「打った文章」）。
    fn doc_index(&mut self) -> Option<usize> {
        if self.docs.is_empty() {
            return None;
        }
        if let Some(d) = self.cur {
            return Some(d);
        }
        if let Some(t) = self.typed.filter(|&t| self.docs.get(t).is_some_and(|d| is_typed_doc(&d.name))) {
            return Some(t);
        }
        let d = match self.docs.iter().position(|p| p.name == TYPED_DOC) {
            Some(d) => d,
            None => {
                self.docs.push(DocPart { name: TYPED_DOC.to_string(), m: UserModel::new() });
                self.docs.len() - 1
            }
        };
        Some(d)
    }

    /// 自分の文章を読ませて覚える。段落（行）ごとに話題をまとめる。
    #[cfg(feature = "sudachi")]
    pub fn learn_text(&mut self, text: &str, analyzer: &mut Analyzer, sysdict: &SystemDictionary) {
        for line in splitlines(text) {
            let mut keys = Vec::new();
            for sent in sentences(line) {
                let a = analyzer.tokens(&sent, Unit::A);
                let c = analyzer.tokens(&sent, Unit::C);
                keys.extend(self.learn_tokens(&a, &c, sysdict));
            }
            self.learn_keys(keys);
        }
    }

    /// ほかの記録を足し合わせる（並びは、こちらにあった順のあとに、あちらで初めて出た順）。
    pub fn merge(&mut self, other: UserModel) {
        // 文書を分けているなら、文書の並びもつなぐ（分けていないほうは 1 つの文書にする）
        if !self.docs.is_empty() || !other.docs.is_empty() {
            let mut theirs = other.docs.clone();
            if theirs.is_empty() && !other.is_blank() {
                theirs.push(other.as_part(EARLIER_DOC));
            }
            self.split_earlier();
            self.docs.extend(theirs);
            self.cur = None;
        }
        fn add<K: Hash + Eq>(to: &mut IndexMap<K, u32>, from: IndexMap<K, u32>) {
            for (k, n) in from {
                *to.entry(k).or_insert(0) += n;
            }
        }
        for (r, c) in other.uni {
            add(self.uni.entry(r).or_default(), c);
        }
        for (k, c) in other.bi {
            add(self.bi.entry(k).or_default(), c);
        }
        for (r, c) in other.words {
            add(self.words.entry(r).or_default(), c);
        }
        add(&mut self.key_count, other.key_count);
        for (k, c) in other.cooc {
            add(self.cooc.entry(k).or_default(), c);
        }
        self.n_units += other.n_units;
        for (k, (a, b)) in other.notation {
            let e = self.notation.entry(k).or_insert((0, 0));
            e.0 += a;
            e.1 += b;
        }
        for (r, (a, b)) in other.kana {
            let e = self.kana.entry(r).or_insert((0, 0));
            e.0 += a;
            e.1 += b;
        }
    }

    /// min 回より少ない記録を消し、話題の記録をなくす（一般の文章から作る基礎の記録を小さくする）。
    pub fn prune(&mut self, min: u32) {
        for c in self.uni.values_mut() {
            c.retain(|_, n| *n >= min);
        }
        self.uni.retain(|_, c| !c.is_empty());
        for c in self.bi.values_mut() {
            c.retain(|_, n| *n >= min);
        }
        self.bi.retain(|_, c| !c.is_empty());
        for c in self.words.values_mut() {
            c.retain(|_, n| *n >= min);
        }
        self.words.retain(|_, c| !c.is_empty());
        self.notation.retain(|_, v| v.0 + v.1 >= min);
        self.kana.retain(|_, v| v.0 + v.1 >= min);
        self.key_count.clear();
        self.cooc.clear();
        self.n_units = 0;
        self.docs.clear();
        self.cur = None;
        self.typed = None;
    }

    // ---- 使う ---------------------------------------------------------

    /// 自分の辞書に足した語（読み → 表記ごとの回数）。
    pub fn user_words(&self, reading: &str) -> Option<&IndexMap<String, u32>> {
        self.words.get(reading)
    }

    /// 読みごとに選んだ表記の回数（品詞の分類をまとめて）。
    pub fn surfaces(&self, reading: &str) -> IndexMap<&str, u32> {
        let mut c = IndexMap::new();
        if let Some(u) = self.uni.get(reading) {
            for (k, n) in u {
                *c.entry(k.0.as_str()).or_insert(0) += *n;
            }
        }
        c
    }

    // ---- 消す（本人がいつでも消せるように） ---------------------------

    /// 表記を忘れる。消した回数を返す。
    ///
    /// 表記の記録（語の芯）は、芯がその表記の中にあるものを丸ごと消す（付け を忘れると 付（つ）の記録も消える）。
    pub fn forget(&mut self, surface: &str) -> u64 {
        let mut n = 0u64;
        self.notation.retain(|k, v| {
            if surface.contains(k.0.as_str()) {
                n += v.0 as u64 + v.1 as u64;
                false
            } else {
                true
            }
        });
        if is_hiragana(surface) {
            self.kana.shift_remove(surface);
        }
        for c in self.words.values_mut() {
            if let Some(v) = c.shift_remove(surface) {
                n += v as u64;
            }
        }
        n += forget_counts(&mut self.uni, &mut self.bi, surface);
        for part in &mut self.docs {
            part.m.forget(surface);
        }
        if let Some(key) = word_key(surface) {
            // 話題の記録（一緒に出た語）からも消す
            if self.key_count.shift_remove(key).is_some() {
                if let Some(others) = self.cooc.shift_remove(key) {
                    for other in others.keys() {
                        if let Some(c) = self.cooc.get_mut(other) {
                            c.shift_remove(key);
                        }
                    }
                }
            }
        }
        n
    }

    /// 覚えた語を、使った回数の多い順に limit 個まで（同じ回数なら表記の順）。助詞・助動詞と、かな・漢字のない語
    /// （記号・数字）は入れない。query があれば、表記か読みにそれを含む語だけ（忘れさせる語を探す画面に使う）。
    pub fn learned_words(&self, query: &str, limit: usize) -> Vec<LearnedWord> {
        let query = query.trim();
        let mut by: IndexMap<&str, (u64, IndexMap<&str, u64>)> = IndexMap::new();
        for (r, c) in &self.uni {
            for (k, &n) in c {
                if matches!(k.1, Cls::P | Cls::AUX) || !k.0.chars().any(is_ja) {
                    continue;
                }
                let e = by.entry(k.0.as_str()).or_default();
                e.0 += n as u64;
                *e.1.entry(r.as_str()).or_default() += n as u64;
            }
        }
        let mut out: Vec<LearnedWord> = by
            .into_iter()
            .filter(|(s, (_, rs))| query.is_empty() || s.contains(query) || rs.keys().any(|r| r.contains(query)))
            .map(|(s, (n, rs))| {
                let mut rs: Vec<(&str, u64)> = rs.into_iter().collect();
                rs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
                LearnedWord { surface: s.to_string(), readings: rs.into_iter().map(|x| x.0.to_string()).collect(), count: n }
            })
            .collect();
        out.sort_by(|a, b| b.count.cmp(&a.count).then(a.surface.cmp(&b.surface)));
        out.truncate(limit);
        out
    }

    // ---- 保存 ---------------------------------------------------------

    pub fn stats(&self) -> Stats {
        Stats {
            readings: self.uni.len(),
            tokens: self.uni.values().flat_map(|c| c.values()).map(|&n| n as u64).sum(),
            pairs: self.bi.len(),
            keys: self.key_count.len(),
            words: self.words.values().map(|c| c.len()).sum(),
            notation: self.notation.len(),
            docs: self.docs.len(),
        }
    }

    /// 確定した変換の結果から覚える。形態素解析を使わない（ブラウザ版）。区切りは変換の区切りのまま。
    /// 話題の手がかり（語の芯）を返す（learn_keys に段落ごとに渡す）。
    pub fn learn_segments(&mut self, segs: &[Confirmed], sysdict: &SystemDictionary) -> Vec<String> {
        self.learn_tokens(&tokens_of(segs), &[], sysdict)
    }

    /// 保存の形（JSON。Python 版と同じ）にする。
    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&self.to_saved())?)
    }

    fn to_saved(&self) -> Saved {
        let enc = |c: &Counts| -> IndexMap<String, u32> {
            c.iter().map(|(k, &n)| (format!("{}\t{}", k.0, k.1.as_str()), n)).collect()
        };
        Saved {
            uni: self.uni.iter().map(|(r, c)| (r.clone(), enc(c))).collect(),
            words: self.words.clone(),
            bi: self.bi.iter().map(|(k, c)| (k.0.clone(), k.1.clone(), enc(c))).collect(),
            key_count: self.key_count.clone(),
            cooc: self.cooc.clone(),
            n_units: self.n_units,
            notation: self.notation.iter().map(|(k, v)| (k.0.clone(), k.1.clone(), v.0, v.1)).collect(),
            kana: self.kana.iter().map(|(r, v)| (r.clone(), v.0, v.1)).collect(),
            docs: self.docs.iter().map(|d| SavedDoc { name: d.name.clone(), model: d.m.to_saved() }).collect(),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, self.to_json()?).with_context(|| format!("{} に保存できません", path.display()))
    }

    pub fn load(path: &Path) -> Result<UserModel> {
        let bytes = fs::read(path).with_context(|| format!("{} を読めません", path.display()))?;
        Self::from_json(&bytes).with_context(|| format!("{} の形が違います", path.display()))
    }

    /// 保存の形（JSON）から読む。
    pub fn from_json(bytes: &[u8]) -> Result<UserModel> {
        Self::from_saved(serde_json::from_slice(bytes)?)
    }

    fn from_saved(d: Saved) -> Result<UserModel> {
        let dec = |c: IndexMap<String, u32>| -> Result<Counts> {
            c.into_iter()
                .map(|(k, n)| {
                    let (s, cls) = k.split_once('\t').context("表記と分類の区切りがありません")?;
                    let cls = Cls::parse(cls).with_context(|| format!("知らない品詞の分類です：{cls}"))?;
                    Ok((SurfCls(s.to_string(), cls), n))
                })
                .collect()
        };
        let mut m = UserModel::new();
        for (r, c) in d.uni {
            m.uni.insert(r, dec(c)?);
        }
        for (a, b, c) in d.bi {
            m.bi.insert(Pair(a, b), dec(c)?);
        }
        m.words = d.words;
        m.key_count = d.key_count;
        m.cooc = d.cooc;
        m.n_units = d.n_units;
        m.notation = d.notation.into_iter().map(|(k, rk, a, b)| (Pair(k, rk), (a, b))).collect();
        m.kana = d.kana.into_iter().map(|(r, a, b)| (r, (a, b))).collect();
        for sd in d.docs {
            m.docs.push(DocPart { name: sd.name, m: Self::from_saved(sd.model)? });
        }
        Ok(m)
    }
}

#[derive(Serialize, Deserialize)]
struct Saved {
    uni: IndexMap<String, IndexMap<String, u32>>,
    words: IndexMap<String, IndexMap<String, u32>>,
    bi: Vec<(String, String, IndexMap<String, u32>)>,
    key_count: IndexMap<String, u32>,
    cooc: IndexMap<String, IndexMap<String, u32>>,
    n_units: u32,
    /// [語の芯, その読み, かなで書いた回数, 漢字で書いた回数]（前の版の記録にはない）
    #[serde(default)]
    notation: Vec<(String, String, u32, u32)>,
    /// [読み, 漢字のない語の回数, 漢字のある語をかなで書いた回数]
    #[serde(default)]
    kana: Vec<(String, u32, u32)>,
    /// 文書ごとの記録（文書を分けていなければ書かない。前の版の記録にはない）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    docs: Vec<SavedDoc>,
}

/// 文書ごとの記録（model は、文書の並びのない Saved）。
#[derive(Serialize, Deserialize)]
struct SavedDoc {
    name: String,
    model: Saved,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers() {
        assert_eq!(prev_marker("価格は 1200"), NUM);
        assert_eq!(prev_marker("２０２６年"), MID);
        assert_eq!(prev_marker("全部で３　"), NUM);
        assert_eq!(prev_marker(""), BOS);
        assert_eq!(prev_marker("晴れた。"), BOS);
        assert_eq!(prev_marker("一行目\n"), BOS);
        assert_eq!(prev_marker("「"), BOS);
        assert_eq!(prev_marker("「本」"), MID);
        assert_eq!(prev_marker("Python "), MID);
        assert_eq!(prev_marker("晴れて、"), CMA);
        assert_eq!(prev_marker("A, "), CMA);
        assert!(is_number("1,200.5") && !is_number("") && !is_number("12a"));
    }

    #[test]
    fn keys_and_forget() {
        let mut m = UserModel::new();
        m.learn_keys(vec!["熱帯魚".into(), "観賞".into(), "熱帯魚".into()]);
        assert_eq!(m.n_units, 1);
        assert_eq!(m.cooc["熱帯魚"]["観賞"], 1);
        bump(entry(&mut m.uni, "かんしょう"), "観賞", Cls::N);
        bump(entry(&mut m.uni, "かんしょう"), "観賞", Cls::N);
        m.bi.insert(Pair("観賞".into(), "する".into()), Counts::new());
        assert_eq!(m.forget("観賞"), 2);
        assert!(m.uni["かんしょう"].is_empty());
        assert!(m.bi.is_empty());
        assert!(!m.key_count.contains_key("観賞"));
        assert!(!m.cooc["熱帯魚"].contains_key("観賞"));
    }

    #[test]
    fn learned_words_list() {
        let mut m = UserModel::new();
        for _ in 0..3 {
            bump(entry(&mut m.uni, "かんしょう"), "観賞", Cls::N);
        }
        bump(entry(&mut m.uni, "かんしょうぎょ"), "観賞", Cls::N); // 別の読みでも同じ表記なら足す
        bump(entry(&mut m.uni, "かんしょう"), "鑑賞", Cls::N);
        bump(entry(&mut m.uni, "すべて"), "すべて", Cls::N);
        bump(entry(&mut m.uni, "すべて"), "すべて", Cls::N);
        bump(entry(&mut m.uni, "を"), "を", Cls::P); // 助詞は入れない
        bump(entry(&mut m.uni, "<NUM>"), "12", Cls::N); // かな・漢字のない語も入れない
        let all = m.learned_words("", 10);
        let names: Vec<(&str, u64)> = all.iter().map(|w| (w.surface.as_str(), w.count)).collect();
        assert_eq!(names, [("観賞", 4), ("すべて", 2), ("鑑賞", 1)]);
        assert_eq!(all[0].readings, ["かんしょう", "かんしょうぎょ"]);
        // 表記か読みで探す。数を切る
        let q: Vec<String> = m.learned_words("かんしょう", 10).into_iter().map(|w| w.surface).collect();
        assert_eq!(q, ["観賞", "鑑賞"]);
        assert_eq!(m.learned_words("鑑", 10).len(), 1);
        assert_eq!(m.learned_words("", 1).len(), 1);
    }

    #[test]
    fn docs_split() {
        let mut m = UserModel::new();
        m.learn_keys(vec!["熱帯魚".into()]); // 文書に分ける前に学んだもの
        m.start_doc("写真.txt");
        m.learn_keys(vec!["写真".into(), "撮影".into()]);
        m.end_doc();
        m.start_doc("空.txt"); // 何も学ばなかった文書は残らない
        m.end_doc();
        m.learn_keys(vec!["写真".into()]); // 打ちながら学んだもの
        let names: Vec<_> = m.docs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, [EARLIER_DOC, "写真.txt", TYPED_DOC]);
        // 全体の記録は、文書ごとの記録の合計
        assert_eq!(m.n_units, 3);
        assert_eq!(m.docs.iter().map(|d| d.m.n_units).sum::<u32>(), 3);
        assert_eq!((m.key_count["写真"], m.docs[1].m.key_count["写真"], m.docs[2].m.key_count["写真"]), (2, 1, 1));
        assert!(m.docs.iter().all(|d| d.m.docs.is_empty()));
        // 保存して読み直しても、文書ごとの記録は残る
        let back = UserModel::from_json(&m.to_json().unwrap()).unwrap();
        let names: Vec<_> = back.docs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, [EARLIER_DOC, "写真.txt", TYPED_DOC]);
        assert_eq!(back.docs[1].m.key_count, m.docs[1].m.key_count);
        assert_eq!(back.stats().docs, 3);
        // 消すと、文書ごとの記録からも消える
        m.forget("写真");
        assert!(!m.key_count.contains_key("写真"));
        assert!(m.docs.iter().all(|d| !d.m.key_count.contains_key("写真")));
        assert!(is_typed_doc(TYPED_DOC) && is_typed_doc("打った文章 2") && !is_typed_doc("打った文章x") && !is_typed_doc("写真.txt"));
        // 分けていない記録は、文書の欄を書かない（前の版の記録と同じ形）
        let mut flat = UserModel::new();
        flat.learn_keys(vec!["熱帯魚".into()]);
        assert!(flat.docs.is_empty() && !String::from_utf8(flat.to_json().unwrap()).unwrap().contains("docs"));
    }

    #[test]
    fn merge_and_prune() {
        let mut a = UserModel::new();
        bump(entry(&mut a.uni, "しよう"), "仕様", Cls::N);
        let mut b = UserModel::new();
        for _ in 0..2 {
            bump(entry(&mut b.uni, "しよう"), "使用", Cls::N);
            bump(entry(&mut b.uni, "しよう"), "仕様", Cls::N);
        }
        bump(entry(&mut b.uni, "かんしょう"), "観賞", Cls::N);
        a.merge(b);
        // 並びは、こちらにあった順のあとに、あちらで初めて出た順
        assert_eq!(a.uni.keys().collect::<Vec<_>>(), ["しよう", "かんしょう"]);
        let c: Vec<_> = a.uni["しよう"].iter().map(|(k, n)| (k.0.as_str(), *n)).collect();
        assert_eq!(c, [("仕様", 3), ("使用", 2)]);
        a.prune(3);
        let c: Vec<_> = a.uni["しよう"].iter().map(|(k, n)| (k.0.as_str(), *n)).collect();
        assert_eq!(c, [("仕様", 3)]);
        assert!(!a.uni.contains_key("かんしょう"));
    }

    fn tok(surface: &str, reading: &str, lemma: &str, base: &str) -> Token {
        Token {
            surface: surface.into(),
            reading: Some(reading.into()),
            pos: "動詞".into(),
            content: true,
            key: word_key(surface).map(str::to_string),
            cls: Cls::V,
            lemma: lemma.into(),
            base: base.into(),
        }
    }

    #[test]
    fn notation() {
        // 漢字で書いた語は表記から、かなで書いた語は正規化した形から、語の芯を取る
        assert_eq!(notation_of(&tok("付け", "つけ", "付ける", "付ける")), Some(("付", "つ", false)));
        assert_eq!(notation_of(&tok("つなが", "つなが", "繋ぐ", "つなぐ")), Some(("繋", "つな", true)));
        assert_eq!(notation_of(&tok("つい", "つい", "つく", "つく")), None); // について の つい（漢字のない語）
        let mut m = UserModel::new();
        let a = [
            tok("つなが", "つなが", "繋ぐ", "つなぐ"),
            tok("つい", "つい", "つく", "つく"),
            tok("付い", "つい", "付く", "付く"),
        ];
        m.learn_tokens(&a, &[], &SystemDictionary::empty());
        assert_eq!(m.notation[&PairRef("繋", "つな")], (1, 0));
        assert_eq!(m.notation[&PairRef("付", "つ")], (0, 1));
        assert_eq!(m.kana["つなが"], (0, 1));
        assert_eq!(m.kana["つい"], (1, 0));
        m.forget("付き"); // 表記「付き」はないが、芯の「付」はその中にある
        assert!(!m.notation.contains_key(&PairRef("付", "つ")));
        assert!(m.notation.contains_key(&PairRef("繋", "つな")));
        m.forget("つなが");
        assert!(!m.kana.contains_key("つなが"));
    }
}
