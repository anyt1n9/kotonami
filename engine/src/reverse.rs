//! 辞書を表記から引いて、文章を語・読み・品詞に分ける（形態素解析の代わり）。
//!
//! ブラウザ版は形態素解析（Sudachi）を入れていないので、自分の文章から学ぶときはこれで読みをつける。
//! 変換の 1 段目と同じビタビ法を、読みではなく表記の上で行う：Mozc の辞書の語のうち表記が文章と合うものを網に並べ、
//! 語のコスト＋品詞どうしのつながりのコストが最小の並びを選ぶ（Mozc の「逆変換」と同じ考え）。
//!
//! - Mozc のコストは「その読みで、どの表記が出やすいか」なので、同じ表記の読みの選び方（上：うえ・かみ）は弱い。
//!   基礎の記録があれば、一般の文章でその表記がどの読みで何回出たか（直前の語のあとの回数を、全体の回数で均したもの。
//!   の のあとの 上 は うえ・歴史 のあとは じょう、数字のあとの 分 は ふん）で選ぶ。一番よい読みを 0 にして足すので、
//!   読みの選び方だけに効く。品詞は見ない（Mozc と形態素解析とで、同じ語の品詞の分け方が違うので。置かれ の れ など）。
//! - 左と右の品詞の大分類が違う語（青い海 のような句）は使わない。複合名詞（最適化）と接頭詞＋名詞（全画面）は 1 語に。
//! - 名詞の接尾（版・枚・件）は名詞として覚える（形態素解析と同じ分け方。学んだ回数は品詞ごとに数えるので）。
//! - 辞書にない字：カタカナの並びは 1 語の名詞（読みはひらがなにしたもの）、ひらがなと漢字は 1 字ずつ（コストを高く。
//!   読めない漢字は読みなし）、英数字・記号・空白は読みのない語にする（学ぶときは、そこで直前の語が切れる）。

use std::borrow::Cow;

#[cfg(test)]
use indexmap::IndexMap;

use crate::analyze::Cls;
use crate::base::BaseModel;
use crate::dictionary::{Entry, SurfaceIndex, SystemDictionary};
use crate::engine::Context;
use crate::text::{
    has_kanji, is_digit, is_hira, is_hiragana, is_ja, is_kata, last_chars, sentences, splitlines, to_hira,
};
use crate::user_model::{tokens_of, Confirmed, UserModel, BOS, NUM};

/// 辞書にないカタカナの並び（1 語の名詞）のコスト。辞書の語（多くは 3000〜8000）を 2 つつなぐより少し安い。
const UNK_KATA: i32 = 10000;
/// 辞書にない 1 字のコスト（ほかに分け方がないときだけ使う）。
const UNK_CHAR: i32 = 20000;
/// 読みの選び方のコストの重み（Mozc のコストは、およそ −500·log 確率）。
const READING_W: f64 = 500.0;
/// 直前の語のあとの回数を均すときの、全体の確率の重み（回数にして何回分か）。
const READING_KAPPA: f64 = 1.0;

/// 文章を分けた 1 語。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Morph {
    pub surface: String,
    /// 読み（ひらがな）。英数字・記号・読めない字は None
    pub reading: Option<String>,
    pub cls: Cls,
    /// ひらがなで書いた内容語の、漢字で書いた形（同じ読み・同じ左 ID の語のうち、コストの一番小さい漢字の語）。表記の学習に使う
    pub kanji: Option<String>,
    /// 右の品詞 ID（次の語とのつながりのコストに使う。日本語でない語は 0）
    pub rid: u16,
}

/// 同じ表記の語の読みの候補と、全体の回数からの確率。
struct Group<'s> {
    surface: &'s str,
    keys: Vec<&'s str>,
    /// 全体の確率（基礎の記録に回数がなければ同じ値）
    p_uni: Vec<f64>,
}

/// 網の 1 つの語。
struct Node<'a> {
    start: usize,
    end: usize,
    reading: Option<Cow<'a, str>>,
    lid: u16,
    rid: u16,
    /// 文の頭からこの語までの、一番小さいコストの合計
    total: i64,
    /// その並びで 1 つ前の語（None は文の頭）
    prev: Option<usize>,
}

/// 網に並べる語の候補：(終わり, 読み, 左 ID, 右 ID, コスト, 読みの候補の組と番号)。
type Cand<'a> = (usize, Option<Cow<'a, str>>, u16, u16, i32, Option<(usize, usize)>);

/// 辞書と、表記から引く索引（と、読みの選び方に使う基礎の記録）。
pub struct Reader<'a> {
    pub sys: &'a SystemDictionary,
    pub index: &'a SurfaceIndex,
    pub base: Option<&'a BaseModel>,
}

impl<'a> Reader<'a> {
    pub fn new(sys: &'a SystemDictionary, index: &'a SurfaceIndex, base: Option<&'a BaseModel>) -> Reader<'a> {
        Reader { sys, index, base }
    }

    /// 学ぶときの品詞の分類（名詞の接尾は名詞に）。
    fn cls_of(&self, lid: u16) -> Cls {
        let c = self.sys.cls.get(lid as usize).copied().unwrap_or(Cls::N);
        if c == Cls::SUF && self.sys.major.get(lid as usize).is_some_and(|m| m == "名詞") {
            Cls::N
        } else {
            c
        }
    }

    /// 1 語として使う辞書の語か：左と右の品詞の大分類が同じもの（複合名詞の 最適化・姓名は使う）と、接頭詞＋名詞（全画面）。
    /// 青い海（形容詞＋名詞）・について（連語）のような句は使わない。
    fn one_word(&self, e: &Entry) -> bool {
        if e.lid == e.rid {
            return true;
        }
        let major = |id: u16| self.sys.major.get(id as usize).map(String::as_str);
        let (l, r) = (major(e.lid), major(e.rid));
        l == r && l != Some("助詞") && l != Some("助動詞") || (l == Some("接頭詞") && r == Some("名詞"))
    }

    fn group<'s>(&self, surface: &'s str, found: &[(&'s str, Entry<'_>)]) -> Group<'s> {
        let mut keys: Vec<&str> = Vec::new();
        for (r, _) in found {
            if !keys.contains(r) {
                keys.push(r);
            }
        }
        let n = keys.len() as f64;
        let counts: Vec<f64> = match self.base {
            Some(b) if keys.len() > 1 => {
                keys.iter().map(|r| b.uni(r).map_or(0, |x| x.get_any(surface)) as f64).collect()
            }
            _ => vec![0.0; keys.len()],
        };
        let total: f64 = counts.iter().sum();
        let p_uni = counts.iter().map(|c| (c + 0.5) / (total + 0.5 * n)).collect();
        Group { surface, keys, p_uni }
    }

    /// 直前の語 prev のあとで、読みの候補 k を選ぶコスト（一番よい読みが 0）。
    fn reading_cost(&self, g: &Group, k: usize, prev: &str) -> i64 {
        if g.keys.len() < 2 {
            return 0;
        }
        let p: Vec<f64> = match self.base {
            Some(b) => {
                let c: Vec<f64> =
                    g.keys.iter().map(|r| b.bi(prev, r).map_or(0, |x| x.get_any(g.surface)) as f64).collect();
                let total: f64 = c.iter().sum();
                c.iter().zip(&g.p_uni).map(|(c, q)| (c + READING_KAPPA * q) / (total + READING_KAPPA)).collect()
            }
            None => g.p_uni.clone(),
        };
        let best = p.iter().cloned().fold(f64::MIN, f64::max);
        (-READING_W * (p[k] / best).ln()).round() as i64
    }

    /// 1 文を語に分ける。
    pub fn morphs(&self, sentence: &str) -> Vec<Morph> {
        let mut out = Vec::new();
        // 日本語の字（かな・漢字・々・ー）の並びと、それ以外の並びに分ける
        let mut start = 0;
        let mut ja: Option<bool> = None;
        for (i, c) in sentence.char_indices() {
            let j = is_ja(c);
            if ja.is_some_and(|k| k != j) {
                self.run(&sentence[start..i], ja.unwrap(), &mut out);
                start = i;
            }
            ja = Some(j);
        }
        if let Some(j) = ja {
            self.run(&sentence[start..], j, &mut out);
        }
        out
    }

    fn run(&self, run: &str, ja: bool, out: &mut Vec<Morph>) {
        if !ja {
            // 数字の並びは 1 語（学ぶときに、直前の語を <NUM> にする）、そのほかは並びごとに 1 語
            let mut start = 0;
            let mut digit: Option<bool> = None;
            for (i, c) in run.char_indices() {
                let d = is_digit(c);
                if digit.is_some_and(|k| k != d) {
                    out.push(Morph { surface: run[start..i].to_string(), reading: None, cls: Cls::OTHER, kanji: None, rid: 0 });
                    start = i;
                }
                digit = Some(d);
            }
            out.push(Morph { surface: run[start..].to_string(), reading: None, cls: Cls::OTHER, kanji: None, rid: 0 });
            return;
        }
        let sys = self.sys;
        // 文の頭・記号のあとは <BOS>、数字のあとは <NUM>（基礎の記録の、直前の語の印と同じ）
        let first_prev = match out.last() {
            Some(m) if m.reading.is_none() && m.surface.chars().all(is_digit) => NUM,
            _ => BOS,
        };
        let cs: Vec<(usize, char)> = run.char_indices().collect();
        let n = cs.len();
        let byte = |i: usize| if i < n { cs[i].0 } else { run.len() };
        let mut nodes: Vec<Node> = Vec::new();
        let mut ends: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for i in 0..n {
            if i > 0 && ends[i].is_empty() {
                continue;
            }
            let mut groups: Vec<Group> = Vec::new();
            let mut cands: Vec<Cand> = Vec::new();
            for len in 1..=self.index.max_chars.min(n - i) {
                let surface = &run[byte(i)..byte(i + len)];
                let found: Vec<_> =
                    sys.lookup_surface(self.index, surface).into_iter().filter(|(_, e)| self.one_word(e)).collect();
                if found.is_empty() {
                    continue;
                }
                let g = self.group(surface, &found);
                for (r, e) in found {
                    let k = g.keys.iter().position(|x| *x == r).unwrap();
                    cands.push((i + len, Some(Cow::Borrowed(r)), e.lid, e.rid, e.cost, Some((groups.len(), k))));
                }
                groups.push(g);
            }
            let c = cs[i].1;
            if is_kata(c) && c != 'ー' && (i == 0 || !is_kata(cs[i - 1].1)) {
                let mut j = i + 1;
                while j < n && is_kata(cs[j].1) {
                    j += 1;
                }
                let r = to_hira(&run[byte(i)..byte(j)]);
                cands.push((j, Some(Cow::Owned(r)), sys.noun_id, sys.noun_id, UNK_KATA, None));
            }
            let one = &run[byte(i)..byte(i + 1)];
            let r = if is_hira(c) {
                Some(Cow::Owned(one.to_string()))
            } else if is_kata(c) {
                Some(Cow::Owned(to_hira(one)))
            } else {
                None
            };
            cands.push((i + 1, r, sys.noun_id, sys.noun_id, UNK_CHAR, None));
            for (end, reading, lid, rid, cost, gk) in cands {
                let edge = |prev: &str| gk.map_or(0, |(g, k)| self.reading_cost(&groups[g], k, prev));
                let (best, prev) = if i == 0 {
                    (sys.conn(0, lid) as i64 + edge(first_prev), None)
                } else {
                    ends[i]
                        .iter()
                        .map(|&p| {
                            let ps = &run[byte(nodes[p].start)..byte(nodes[p].end)];
                            (nodes[p].total + sys.conn(nodes[p].rid, lid) as i64 + edge(ps), Some(p))
                        })
                        .min_by_key(|x| x.0)
                        .unwrap()
                };
                ends[end].push(nodes.len());
                nodes.push(Node { start: i, end, reading, lid, rid, total: best + cost as i64, prev });
            }
        }
        let Some(last) = ends[n].iter().copied().min_by_key(|&p| nodes[p].total + sys.conn(nodes[p].rid, 0) as i64)
        else {
            return;
        };
        let mut path = Vec::new();
        let mut cur = Some(last);
        while let Some(p) = cur {
            path.push(p);
            cur = nodes[p].prev;
        }
        for &p in path.iter().rev() {
            let nd = &nodes[p];
            let surface = run[byte(nd.start)..byte(nd.end)].to_string();
            let cls = self.cls_of(nd.lid);
            let reading = nd.reading.as_deref().map(str::to_string);
            // ひらがなの内容語は、同じ読み・同じ左 ID（活用形まで同じ）の漢字の語を、漢字で書いた形として覚える
            let kanji = match &reading {
                Some(r) if is_hiragana(&surface) && cls.is_content() => sys
                    .lookup(r)
                    .filter(|e| e.lid == nd.lid && has_kanji(e.surface))
                    .min_by_key(|e| e.cost)
                    .map(|e| e.surface.to_string()),
                _ => None,
            };
            out.push(Morph { surface, reading, cls, kanji, rid: nd.rid });
        }
    }

    /// 1 文の語を、確定した変換と同じ形（ブラウザ版が学ぶ形）にする。
    pub fn confirmed(morphs: &[Morph]) -> Vec<Confirmed<'_>> {
        morphs
            .iter()
            .map(|m| Confirmed {
                reading: m.reading.as_deref().unwrap_or(""),
                surface: &m.surface,
                cls: m.cls,
                kanji: m.kanji.as_deref(),
            })
            .collect()
    }

    /// 自分の文章を読ませて覚える（UserModel::learn_text と同じく、段落（行）ごとに話題をまとめる）。学んだ文の数を返す。
    pub fn learn_text(&self, user: &mut UserModel, text: &str) -> usize {
        let mut n = 0;
        for line in splitlines(text) {
            let mut keys = Vec::new();
            for sent in sentences(line) {
                let morphs = self.morphs(&sent);
                if morphs.iter().any(|m| m.reading.is_some()) {
                    n += 1;
                }
                keys.extend(user.learn_segments(&Self::confirmed(&morphs), self.sys));
            }
            user.learn_keys(keys);
        }
        n
    }

    /// カーソルの前の文章から文脈を作る（Context::from_text と同じ重み。語は辞書を表記から引いて分けたもの）。
    pub fn context(&self, text: &str, max_chars: usize) -> Context {
        let text = last_chars(text, max_chars);
        let n = text.chars().count() as i64;
        let mut keys: Vec<(String, i64)> = Vec::new();
        let mut pos_byte = 0usize;
        let mut pos = 0i64;
        for sent in sentences(text) {
            if let Some(i) = text[pos_byte..].find(sent.as_str()) {
                let start = pos_byte + i;
                pos += text[pos_byte..start].chars().count() as i64 + sent.chars().count() as i64;
                pos_byte = start + sent.len();
            }
            let morphs = self.morphs(&sent);
            for t in tokens_of(&Self::confirmed(&morphs)) {
                if let (true, Some(k)) = (t.content, t.key) {
                    keys.push((k, pos));
                }
            }
        }
        Context::from_keys(&keys, n).with_text(text, max_chars)
    }

    /// 語の芯の重みだけを見る（試験用）。
    #[cfg(test)]
    fn weights(&self, text: &str) -> IndexMap<String, f64> {
        self.context(text, 300).weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::{TopicCounts, TopicOpts, TriCounts};
    use crate::user_model::{Pair, SurfCls};

    /// 小さな辞書：id.def の品詞 0〜6 と、語。つながりのコストはすべて 0。
    fn dict() -> SystemDictionary {
        let id_def = "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n2 助詞,格助詞,一般,*,*,*,を\n\
                      3 動詞,自立,*,*,五段・ラ行,連用タ接続,撮る\n4 助動詞,*,*,*,特殊・タ,基本形,た\n\
                      5 名詞,接尾,助数詞,*,*,*,*\n6 形容詞,自立,*,*,形容詞・イ段,基本形,*\n";
        let words = [
            "しゃしん\t1\t1\t3000\t写真",
            "を\t2\t2\t1000\tを",
            "の\t2\t2\t1000\tの",
            "とっ\t3\t3\t4000\t撮っ",
            "とっ\t3\t3\t3500\t取っ",
            "とっ\t3\t3\t4500\tとっ",
            "た\t4\t4\t1000\tた",
            "て\t1\t1\t5000\t手",
            "かめら\t1\t1\t4000\tカメラ",
            "まい\t5\t5\t2000\t枚",
            "ぶん\t1\t1\t3000\t分",
            "ふん\t1\t1\t2900\t分",
            "あたらしいかめら\t6\t1\t1000\t新しいカメラ",
            "あたらしい\t6\t6\t3000\t新しい",
        ];
        let mut conn = vec![7i16];
        conn.extend(std::iter::repeat_n(0i16, 49));
        SystemDictionary::from_parts(id_def, &[words.join("\n")], conn).unwrap()
    }

    fn pairs(m: &[Morph]) -> Vec<(&str, Option<&str>)> {
        m.iter().map(|m| (m.surface.as_str(), m.reading.as_deref())).collect()
    }

    #[test]
    fn readings_from_surfaces() {
        let sys = dict();
        let idx = sys.surface_index();
        let r = Reader::new(&sys, &idx, None);
        let m = r.morphs("写真を撮った");
        assert_eq!(
            pairs(&m),
            [("写真", Some("しゃしん")), ("を", Some("を")), ("撮っ", Some("とっ")), ("た", Some("た"))]
        );
        assert_eq!(m[0].cls, Cls::N);
        assert_eq!(m[2].cls, Cls::V);
        // 辞書にないカタカナは 1 語の名詞、ひらがなは 1 字ずつ、英数字は読みなし、数字は 1 つ。名詞の接尾は名詞として覚える
        let m = r.morphs("デジカメ2枚とPC");
        assert_eq!(
            pairs(&m),
            [("デジカメ", Some("でじかめ")), ("2", None), ("枚", Some("まい")), ("と", Some("と")), ("PC", None)]
        );
        assert_eq!(m[2].cls, Cls::N);
        // ひらがなで書いた内容語は、同じ読み・同じ品詞の漢字の語（コストの小さいほう）を覚える。助詞は覚えない
        let m = r.morphs("とった");
        assert_eq!(m[0].surface, "とっ");
        assert_eq!(m[0].kanji.as_deref(), Some("取っ"));
        assert_eq!(r.morphs("の")[0].kanji, None);
        // 左と右の品詞が違う語（句）は使わない
        let m = r.morphs("新しいカメラ");
        assert_eq!(pairs(&m), [("新しい", Some("あたらしい")), ("カメラ", Some("かめら"))]);
    }

    #[test]
    fn readings_by_previous_word() {
        let sys = dict();
        let idx = sys.surface_index();
        // 基礎の記録：分 は全体では ぶん が多いが、数字のあとは ふん
        let mut m = UserModel::new();
        m.uni.entry("ぶん".to_string()).or_default().insert(SurfCls("分".to_string(), Cls::N), 30);
        m.uni.entry("ふん".to_string()).or_default().insert(SurfCls("分".to_string(), Cls::N), 20);
        let mut pair = |a: &str, r: &str, n: u32| {
            m.bi.entry(Pair(a.to_string(), r.to_string())).or_default().insert(SurfCls("分".to_string(), Cls::N), n);
        };
        pair("の", "ぶん", 10);
        pair(NUM, "ふん", 20);
        let opt = TopicOpts { min_pair: 1, min_lr: 0.0, min_g2: 0.0, top: 1 };
        let topic = TopicCounts::new().finish(|_| false, opt, 1);
        let dir = std::env::temp_dir().join(format!("kotonami-reverse-test-{}", std::process::id()));
        let path = dir.join("base.tsv");
        BaseModel::write(&m, &TriCounts::new(), &topic, &crate::embed::EmbTable::default(), &path).unwrap();
        let b = BaseModel::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let r = Reader::new(&sys, &idx, Some(&b));
        assert_eq!(pairs(&r.morphs("分")), [("分", Some("ぶん"))]);
        assert_eq!(pairs(&r.morphs("の分")), [("の", Some("の")), ("分", Some("ぶん"))]);
        assert_eq!(pairs(&r.morphs("5分")), [("5", None), ("分", Some("ふん"))]);
        // 基礎の記録がなければ、辞書のコストで選ぶ
        let r = Reader::new(&sys, &idx, None);
        assert_eq!(pairs(&r.morphs("の分")), [("の", Some("の")), ("分", Some("ふん"))]);
    }

    #[test]
    fn learn_and_context() {
        let sys = dict();
        let idx = sys.surface_index();
        let r = Reader::new(&sys, &idx, None);
        let mut user = UserModel::new();
        assert_eq!(r.learn_text(&mut user, "写真を撮った。\nカメラ"), 2);
        let c = &user.uni["とっ"];
        assert_eq!(c.values().sum::<u32>(), 1);
        assert!(user.bi.keys().any(|p| p.0 == "を" && p.1 == "とっ"));
        assert_eq!(user.n_units, 2);
        let w = r.weights("写真を撮った。カメラ");
        assert!(w.contains_key("写真") && w.contains_key("撮") && w.contains_key("カメラ"));
        assert!(w["カメラ"] > w["写真"]);
    }
}
