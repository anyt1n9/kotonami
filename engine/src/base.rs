//! 基礎の記録：一般の文章から学んだ、多くの人の書き方。
//!
//! Mozc の辞書のコストは語ごとの出やすさと品詞どうしのつながりだけで、前の語は見ない。
//! そこで一般の文章（既定は Wiki-40B の日本語版。scripts/build_base.sh）から、あなたの記録と同じ形で数えたものを足す。
//! - uni   : 読みごとの表記の回数（例：さら → 皿・更）
//! - bi    : 直前の語のあとの、読みごとの表記の回数（例：「の」のあとの さら は 皿）
//! - tri   : 直前の語が助詞のとき、その前の内容語と助詞のあとの、読みごとの表記の回数
//!   （例：「写真」「を」のあとの とる は 撮る。「を」のあとだけでは「取る」が多い）
//! - words : システム辞書にない名詞（例：しょうでんりょく → 省電力）
//!
//! 変換では、あなたの記録がない所だけに、少しだけ効かせる（engine.rs の Params の base_*）。
//!
//! ファイルは 1 行 1 件のタブ区切り（UTF-8）。Python の試作（ime/base.py）も同じものを読む。
//!   u <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   b <TAB> 直前の語 <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   t <TAB> その前の語 <TAB> 直前の語（助詞） <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   w <TAB> 読み <TAB> 表記 <TAB> 回数
//! 文字はすべて 1 本の文字列（pool）にまとめ、鍵は並べて二分探索で引く（システム辞書と同じ）。
//! 書くときは表ごとに鍵の順（文字のコードの順）に並べる。読むときに並べ替えずに済む（並んでいなければ並べ替える）。
//! 同じ鍵の中の表記は、数えたときに初めて出た順のまま。

use std::collections::HashMap;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use anyhow::{bail, Context as _, Result};
use indexmap::{IndexMap, IndexSet};

use crate::analyze::{Cls, Token};
use crate::user_model::UserModel;

/// ファイルの最初の行。2 で tri の行が加わった（1 のファイルも読める。tri なしとして）。
const HEADER: &str = "# kotonami-base 2";
const HEADER_V1: &str = "# kotonami-base 1";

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

/// 基礎の記録。
#[derive(Default)]
pub struct BaseModel {
    pool: String,
    uni: Table,
    bi: Table,
    tri: Table,
    words: Table,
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
    /// 辞書にない名詞の数
    pub words: usize,
}

/// (その前の内容語, 直前の助詞, 読み) → 表記ごとの回数。基礎の記録を作るときに数える。
/// 組の数が多い（一般の文章 1.7 億字で数百万）ので、文字列は 1 度だけ持ち、表は番号で持つ。並びは初めて出た順。
#[derive(Default)]
pub struct TriCounts {
    strs: IndexSet<String>,
    map: IndexMap<[u32; 3], Vec<(u32, Cls, u32)>>,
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

    /// 文の短い単位の語の並びから、助詞のあとの語を、その前の内容語（名詞・動詞・形容詞・副詞）・助詞と組にして数える。
    /// 英数字・記号（読みのない語）をはさんだ所は数えない。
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
    }

    /// min 回より少ないものを消す。
    pub fn prune(&mut self, min: u32) {
        for v in self.map.values_mut() {
            v.retain(|x| x.2 >= min);
        }
        self.map.retain(|_, v| !v.is_empty());
    }

    /// ((その前の語, 助詞, 読み), [(表記, 分類, 回数)]) を順に。
    #[allow(clippy::type_complexity)]
    pub fn iter(&self) -> impl Iterator<Item = ((&str, &str, &str), Vec<(&str, Cls, u32)>)> + '_ {
        let st = |i: u32| self.strs.get_index(i as usize).unwrap().as_str();
        self.map
            .iter()
            .map(move |(k, v)| ((st(k[0]), st(k[1]), st(k[2])), v.iter().map(|x| (st(x.0), x.1, x.2)).collect()))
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

    /// システム辞書にない名詞（表記ごとの回数。分類はいつも名詞）。
    pub fn words(&self, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.words, reading, "", "")
    }

    pub fn sizes(&self) -> Sizes {
        Sizes {
            readings: self.uni.keys.len(),
            pairs: self.bi.keys.len(),
            triples: self.tri.keys.len(),
            words: self.words.recs.len(),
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
        if !matches!(lines.next(), Some(HEADER | HEADER_V1)) {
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
        let mut tables: [Table; 4] = Default::default();
        let mut last: [(&str, &str, &str); 4] = Default::default();
        for line in lines {
            let mut f = line.split('\t');
            let mut next = || f.next().with_context(|| format!("基礎の記録の行の形が違います：{line}"));
            let (t, a, b, c) = match next()? {
                "u" => (0, next()?, "", ""),
                "b" => (1, next()?, next()?, ""),
                "t" => (2, next()?, next()?, next()?),
                "w" => (3, next()?, "", ""),
                _ => bail!("基礎の記録の行の形が違います：{line}"),
            };
            let s = next()?;
            let cls = if t == 3 { "N" } else { next()? };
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
        let [uni, bi, tri, words] = tables;
        (m.uni, m.bi, m.tri, m.words) = (uni, bi, tri, words);
        m.pool.shrink_to_fit();
        Ok(m)
    }

    /// 一般の文章から学んだ記録を、基礎の記録のファイルに書く（使うのは model の uni・bi・words と tri）。
    pub fn write(model: &UserModel, tri: &TriCounts, path: &Path) -> Result<()> {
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
        let mut tri: Vec<_> = tri.iter().collect();
        tri.sort_unstable_by(|x, y| x.0.cmp(&y.0));
        for ((a, b, r), c) in tri {
            for (s, cls, n) in c {
                if ok(a) && ok(b) && ok(r) && ok(s) {
                    writeln!(w, "t\t{a}\t{b}\t{r}\t{s}\t{}\t{n}", cls.as_str())?;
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
        w.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user_model::{Pair, SurfCls};

    #[test]
    fn round_trip() {
        let mut m = UserModel::new();
        m.uni.entry("さら".into()).or_default().insert(SurfCls("皿".into(), Cls::N), 5);
        m.uni.get_mut("さら").unwrap().insert(SurfCls("更".into(), Cls::ADV), 9);
        m.uni.entry("あ".into()).or_default().insert(SurfCls("亜".into(), Cls::N), 2);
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
        tri.merge(t2);
        tri.prune(2);
        BaseModel::write(&m, &tri, &p).unwrap();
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
        assert_eq!(b.sizes(), Sizes { readings: 2, pairs: 1, triples: 2, words: 1 });
    }
}
