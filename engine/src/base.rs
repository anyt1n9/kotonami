//! 基礎の記録：一般の文章から学んだ、多くの人の書き方。
//!
//! Mozc の辞書のコストは語ごとの出やすさと品詞どうしのつながりだけで、前の語は見ない。
//! そこで一般の文章（既定は Wiki-40B の日本語版。scripts/build_base.sh）から、あなたの記録と同じ形で数えたものを足す。
//! - uni   : 読みごとの表記の回数（例：さら → 皿・更）
//! - bi    : 直前の語のあとの、読みごとの表記の回数（例：「の」のあとの さら は 皿）
//! - words : システム辞書にない名詞（例：しょうでんりょく → 省電力）
//!
//! 変換では、あなたの記録がない所だけに、少しだけ効かせる（engine.rs の Params の base_*）。
//!
//! ファイルは 1 行 1 件のタブ区切り（UTF-8）。Python の試作（ime/base.py）も同じものを読む。
//!   u <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   b <TAB> 直前の語 <TAB> 読み <TAB> 表記 <TAB> 分類 <TAB> 回数
//!   w <TAB> 読み <TAB> 表記 <TAB> 回数
//! 文字はすべて 1 本の文字列（pool）にまとめ、鍵は並べて二分探索で引く（システム辞書と同じ）。

use std::collections::HashMap;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use anyhow::{bail, Context as _, Result};

use crate::analyze::Cls;
use crate::user_model::UserModel;

/// ファイルの最初の行。
const HEADER: &str = "# kotonami-base 1";

#[derive(Clone, Copy)]
struct Span {
    off: u32,
    len: u32,
}

#[derive(Clone, Copy)]
struct Key {
    a: Span,
    b: Span,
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
    words: Table,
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

    fn find<'a>(&'a self, t: &'a Table, a: &str, b: &str) -> Option<Counts<'a>> {
        let i = t.keys.binary_search_by(|k| (self.str(k.a), self.str(k.b)).cmp(&(a, b))).ok()?;
        let k = t.keys[i];
        Some(Counts { m: self, recs: &t.recs[k.first as usize..(k.first + k.count) as usize] })
    }

    /// 読みごとの表記の回数。
    pub fn uni(&self, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.uni, reading, "")
    }

    /// 直前の語のあとの、読みごとの表記の回数。
    pub fn bi(&self, prev: &str, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.bi, prev, reading)
    }

    /// システム辞書にない名詞（表記ごとの回数。分類はいつも名詞）。
    pub fn words(&self, reading: &str) -> Option<Counts<'_>> {
        self.find(&self.words, reading, "")
    }

    /// (読みの数, 直前の語との組の数, 辞書にない名詞の数)
    pub fn sizes(&self) -> (usize, usize, usize) {
        (self.uni.keys.len(), self.bi.keys.len(), self.words.recs.len())
    }

    /// ファイルから読む。
    pub fn open(path: &Path) -> Result<BaseModel> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("{} を読めません（scripts/build_base.sh で作ってください）", path.display()))?;
        let mut lines = text.split_terminator('\n');
        if lines.next() != Some(HEADER) {
            bail!("{} は基礎の記録の形ではありません", path.display());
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
        let mut tables: [Table; 3] = Default::default();
        let mut last: [(&str, &str); 3] = Default::default();
        for line in lines {
            let mut f = line.split('\t');
            let mut next = || f.next().with_context(|| format!("基礎の記録の行の形が違います：{line}"));
            let (t, a, b) = match next()? {
                "u" => (0, next()?, ""),
                "b" => (1, next()?, next()?),
                "w" => (2, next()?, ""),
                _ => bail!("基礎の記録の行の形が違います：{line}"),
            };
            let s = next()?;
            let cls = if t == 2 { "N" } else { next()? };
            let n = next()?;
            let cls = Cls::parse(cls).with_context(|| format!("知らない品詞の分類です：{cls}"))?;
            let n: u32 = n.parse().with_context(|| format!("回数が読めません：{line}"))?;
            let tb = &mut tables[t];
            if tb.keys.is_empty() || last[t] != (a, b) {
                let (sa, sb) = (intern(&mut seen, &mut m.pool, a), intern(&mut seen, &mut m.pool, b));
                tb.keys.push(Key { a: sa, b: sb, first: tb.recs.len() as u32, count: 0 });
                last[t] = (a, b);
            }
            tb.keys.last_mut().unwrap().count += 1;
            let ss = intern(&mut seen, &mut m.pool, s);
            tb.recs.push(Rec { s: ss, cls, n });
        }
        drop(seen);
        let pool = &m.pool;
        let st = |s: Span| &pool[s.off as usize..(s.off + s.len) as usize];
        for tb in tables.iter_mut() {
            tb.keys.sort_by(|x, y| (st(x.a), st(x.b)).cmp(&(st(y.a), st(y.b))));
            for w in tb.keys.windows(2) {
                if (st(w[0].a), st(w[0].b)) == (st(w[1].a), st(w[1].b)) {
                    bail!("基礎の記録に同じ鍵が 2 か所あります：{} {}", st(w[0].a), st(w[0].b));
                }
            }
            tb.keys.shrink_to_fit();
            tb.recs.shrink_to_fit();
        }
        let [uni, bi, words] = tables;
        (m.uni, m.bi, m.words) = (uni, bi, words);
        m.pool.shrink_to_fit();
        Ok(m)
    }

    /// 一般の文章から学んだ記録を、基礎の記録のファイルに書く（使うのは uni・bi・words だけ）。
    pub fn write(model: &UserModel, path: &Path) -> Result<()> {
        if let Some(d) = path.parent() {
            fs::create_dir_all(d)?;
        }
        let f = fs::File::create(path).with_context(|| format!("{} に書けません", path.display()))?;
        let mut w = std::io::BufWriter::new(f);
        writeln!(w, "{HEADER}")?;
        let ok = |s: &str| !s.contains(['\t', '\n', '\r']);
        for (r, c) in &model.uni {
            for (k, n) in c {
                if ok(r) && ok(&k.0) {
                    writeln!(w, "u\t{r}\t{}\t{}\t{n}", k.0, k.1.as_str())?;
                }
            }
        }
        for (pr, c) in &model.bi {
            for (k, n) in c {
                if ok(&pr.0) && ok(&pr.1) && ok(&k.0) {
                    writeln!(w, "b\t{}\t{}\t{}\t{}\t{n}", pr.0, pr.1, k.0, k.1.as_str())?;
                }
            }
        }
        for (r, c) in &model.words {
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
        BaseModel::write(&m, &p).unwrap();
        let b = BaseModel::open(&p).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let u = b.uni("さら").unwrap();
        assert_eq!((u.get("皿", Cls::N), u.get("更", Cls::ADV), u.get("皿", Cls::V)), (5, 9, 0));
        assert_eq!(b.uni("あ").unwrap().get("亜", Cls::N), 2);
        assert!(b.uni("さ").is_none());
        assert_eq!(b.bi("の", "さら").unwrap().get("皿", Cls::N), 4);
        assert!(b.bi("を", "さら").is_none());
        assert_eq!(b.words("しょうでんりょく").unwrap().iter().collect::<Vec<_>>(), vec![("省電力", 7)]);
        assert_eq!(b.sizes(), (2, 1, 1));
    }
}
