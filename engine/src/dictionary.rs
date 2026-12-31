//! システム辞書：Mozc のオープンソース版の辞書（約 128 万語）と、品詞どうしのつながりのコスト。
//!
//! 辞書の 1 行は「読み \t 左 ID \t 右 ID \t コスト \t 表記」。コストは小さいほど出やすい。
//! つながりのコストは conn(左の語の右 ID, 右の語の左 ID)（Mozc の gen_connection_data.py と同じ並び）。
//! ライセンス：Mozc は BSD-3-Clause、辞書は IPAdic と沖縄辞書（data/mozc/README.txt）。
//!
//! 文字はすべて 1 本の文字列（pool）にまとめ、語は位置と長さで持つ（1 語 12 バイト）。
//! 読みは並べて二分探索で引く（予測変換の「この読みで始まる語」もそのまま探せる）。

use std::fs;
use std::path::Path;

use anyhow::{bail, Context as _, Result};

use crate::analyze::{ipadic_class, Cls};

/// 辞書の 1 語。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry<'a> {
    pub surface: &'a str,
    pub lid: u16,
    pub rid: u16,
    pub cost: i32,
}

#[derive(Clone, Copy)]
struct EntryRec {
    off: u32,
    len: u16,
    lid: u16,
    rid: u16,
    cost: i16,
}

#[derive(Clone, Copy)]
struct ReadingRec {
    off: u32,
    len: u16,
    first: u32,
    count: u32,
}

/// 表記から語を引くための索引（語の番号を表記の順に並べたもの。約 5MB）。自分の文章に読みをつけるときに作る（reverse）。
pub struct SurfaceIndex {
    order: Vec<u32>,
    /// 網に並べる表記の長さの上限（字）
    pub max_chars: usize,
}

pub struct SystemDictionary {
    pool: String,
    readings: Vec<ReadingRec>,
    entries: Vec<EntryRec>,
    conn: Vec<i16>,
    n_ids: usize,
    /// 品詞の名前（id.def。番号の順）
    pub pos_names: Vec<String>,
    /// 品詞の大分類（名詞・動詞・助詞…）
    pub major: Vec<String>,
    /// 学習の回数を分ける粗い分類
    pub cls: Vec<Cls>,
    /// 「名詞,一般」の ID（辞書にない語に使う）
    pub noun_id: u16,
    /// 数の品詞か（名詞,数。一・二・十・百 など）
    pub num: Vec<bool>,
    /// 助数詞の品詞か（名詞,接尾,助数詞。匹・頭・台・回 など）
    pub ctr: Vec<bool>,
    /// 網（ラティス）で 1 語として見る読みの長さの上限
    pub max_key_len: usize,
}

/// connection_single_column.txt（1 行目が ID の数、そのあと conn(右 ID, 左 ID) が 1 行に 1 つ）を数の並びにする。
pub fn parse_conn(text: &str) -> Result<Vec<i16>> {
    text.split_ascii_whitespace().map(|v| Ok(v.parse::<i16>()?)).collect()
}

impl SystemDictionary {
    /// 中身のない辞書（試験用）。
    #[cfg(test)]
    pub fn empty() -> SystemDictionary {
        SystemDictionary {
            pool: String::new(),
            readings: Vec::new(),
            entries: Vec::new(),
            conn: vec![0],
            n_ids: 1,
            pos_names: Vec::new(),
            major: Vec::new(),
            cls: Vec::new(),
            noun_id: 0,
            num: vec![false],
            ctr: vec![false],
            max_key_len: 24,
        }
    }

    /// data/mozc の中身を読む（dictionary00〜09.txt・connection_single_column.txt・id.def）。
    pub fn open(data_dir: &Path) -> Result<SystemDictionary> {
        let read = |name: &str| -> Result<String> {
            let p = data_dir.join(name);
            fs::read_to_string(&p).with_context(|| {
                format!("{} を読めません（scripts/fetch_data.sh で辞書を取ってきてください）", p.display())
            })
        };
        let id_def = read("id.def")?;
        let mut raw = Vec::with_capacity(10);
        for i in 0..10 {
            raw.push(read(&format!("dictionary{i:02}.txt"))?);
        }
        let conn = parse_conn(&read("connection_single_column.txt")?)?;
        Self::from_parts(&id_def, &raw, conn)
    }

    /// 中身から作る。id_def は id.def、dicts は辞書のファイル（この順に読む）、conn は つながりのコスト
    /// （1 つ目が ID の数、そのあと conn(右 ID, 左 ID) の並び。parse_conn の結果）。ブラウザ版はファイルを使わずにこれで作る。
    pub fn from_parts(id_def: &str, dicts: &[String], mut conn: Vec<i16>) -> Result<SystemDictionary> {
        // 品詞の名前
        let pos_names: Vec<String> =
            id_def.lines().map(|l| l.split_once(' ').map_or("", |x| x.1).to_string()).collect();
        let n_ids = pos_names.len();

        // 語。ファイルの順に読み、読みごとにコストの小さい順（同じなら読んだ順）に並べる
        struct Line<'a> {
            r: &'a str,
            s: &'a str,
            lid: u16,
            rid: u16,
            cost: i16,
        }
        let mut lines: Vec<Line> = Vec::with_capacity(1_300_000);
        for text in dicts {
            for line in text.split_terminator('\n') {
                let mut f = line.split('\t');
                let (Some(r), Some(lid), Some(rid), Some(cost), Some(s)) =
                    (f.next(), f.next(), f.next(), f.next(), f.next())
                else {
                    bail!("辞書の行の形が違います：{line}");
                };
                lines.push(Line { r, s, lid: lid.parse()?, rid: rid.parse()?, cost: cost.parse()? });
            }
        }
        lines.sort_by(|a, b| a.r.cmp(b.r).then(a.cost.cmp(&b.cost))); // 安定な並べ替え

        let mut pool = String::with_capacity(32 << 20);
        let mut readings: Vec<ReadingRec> = Vec::with_capacity(760_000);
        let mut entries: Vec<EntryRec> = Vec::with_capacity(lines.len());
        for (i, l) in lines.iter().enumerate() {
            if i == 0 || lines[i - 1].r != l.r {
                readings.push(ReadingRec { off: pool.len() as u32, len: l.r.len() as u16, first: i as u32, count: 0 });
                pool.push_str(l.r);
            }
            readings.last_mut().unwrap().count += 1;
            entries.push(EntryRec {
                off: pool.len() as u32,
                len: l.s.len() as u16,
                lid: l.lid,
                rid: l.rid,
                cost: l.cost,
            });
            pool.push_str(l.s);
        }
        drop(lines);

        // つながりのコスト：先頭が ID の数、そのあと conn(右 ID, 左 ID)
        let n = *conn.first().context("つながりのコストが空です")? as usize;
        if n != n_ids {
            bail!("つながりのコストの大きさ（{n}）が品詞の数（{n_ids}）と合いません");
        }
        conn.remove(0);
        if conn.len() != n * n {
            bail!("つながりのコストの数が合いません（{} / {}）", conn.len(), n * n);
        }
        conn[0] = 0; // 文頭と文末をつなぐコスト

        let noun_id =
            pos_names.iter().position(|p| p == "名詞,一般,*,*,*,*,*").context("id.def に「名詞,一般」がありません")?
                as u16;
        let major = pos_names.iter().map(|p| p.split(',').next().unwrap_or("").to_string()).collect();
        let cls = pos_names.iter().map(|p| ipadic_class(p)).collect();
        let num = pos_names.iter().map(|p| p.starts_with("名詞,数,") && !p.contains("区切り文字")).collect();
        let ctr = pos_names.iter().map(|p| p.starts_with("名詞,接尾,助数詞,")).collect();

        Ok(SystemDictionary {
            pool,
            readings,
            entries,
            conn,
            n_ids,
            pos_names,
            major,
            cls,
            noun_id,
            num,
            ctr,
            max_key_len: 24,
        })
    }

    fn reading_str(&self, r: &ReadingRec) -> &str {
        &self.pool[r.off as usize..r.off as usize + r.len as usize]
    }

    fn find(&self, reading: &str) -> Option<&ReadingRec> {
        self.readings.binary_search_by(|r| self.reading_str(r).cmp(reading)).ok().map(|i| &self.readings[i])
    }

    /// 読みの語を、コストの小さい順に返す。
    pub fn lookup(&self, reading: &str) -> impl ExactSizeIterator<Item = Entry<'_>> + '_ {
        let range = match self.find(reading) {
            Some(r) => r.first as usize..(r.first + r.count) as usize,
            None => 0..0,
        };
        self.entries[range].iter().map(move |e| Entry {
            surface: &self.pool[e.off as usize..e.off as usize + e.len as usize],
            lid: e.lid,
            rid: e.rid,
            cost: e.cost as i32,
        })
    }

    fn entry_surface(&self, i: usize) -> &str {
        let e = &self.entries[i];
        &self.pool[e.off as usize..e.off as usize + e.len as usize]
    }

    /// 表記から引くための索引を作る（約 130 万語を並べ替える）。
    pub fn surface_index(&self) -> SurfaceIndex {
        let mut order: Vec<u32> = (0..self.entries.len() as u32).collect();
        order.sort_by(|&a, &b| self.entry_surface(a as usize).cmp(self.entry_surface(b as usize)).then(a.cmp(&b)));
        let longest = order.iter().map(|&i| self.entry_surface(i as usize).chars().count()).max().unwrap_or(1);
        SurfaceIndex { order, max_chars: longest.min(self.max_key_len) }
    }

    /// 表記が surface の語を、(読み, 語) で返す。同じ表記のなかは、辞書の並び（読みの順、読みごとにコストの小さい順）。
    pub fn lookup_surface<'a>(&'a self, index: &SurfaceIndex, surface: &str) -> Vec<(&'a str, Entry<'a>)> {
        let lo = index.order.partition_point(|&i| self.entry_surface(i as usize) < surface);
        index.order[lo..]
            .iter()
            .map(|&i| i as usize)
            .take_while(|&i| self.entry_surface(i) == surface)
            .map(|i| {
                let k = self.readings.partition_point(|r| r.first as usize <= i) - 1;
                let e = &self.entries[i];
                let entry = Entry { surface: self.entry_surface(i), lid: e.lid, rid: e.rid, cost: e.cost as i32 };
                (self.reading_str(&self.readings[k]), entry)
            })
            .collect()
    }

    pub fn has(&self, reading: &str, surface: &str) -> bool {
        self.lookup(reading).any(|e| e.surface == surface)
    }

    /// つながりのコスト（左の語の右 ID、右の語の左 ID）。
    #[inline]
    pub fn conn(&self, rid: u16, lid: u16) -> i32 {
        self.conn[rid as usize * self.n_ids + lid as usize] as i32
    }

    /// prefix で始まる読みを返す（予測変換用）。長さは prefix より max_extra 文字長いものまで。
    pub fn readings_with_prefix<'a>(&'a self, prefix: &'a str, max_extra: usize) -> impl Iterator<Item = &'a str> + 'a {
        let start = self.readings.partition_point(|r| self.reading_str(r) < prefix);
        let limit = prefix.chars().count() + max_extra;
        self.readings[start..]
            .iter()
            .map(move |r| self.reading_str(r))
            .take_while(move |r| r.starts_with(prefix))
            .filter(move |r| r.chars().count() <= limit)
    }

    pub fn n_readings(&self) -> usize {
        self.readings.len()
    }

    pub fn n_entries(&self) -> usize {
        self.entries.len()
    }
}
