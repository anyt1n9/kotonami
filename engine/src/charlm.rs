//! 文字の並びの言語モデル（文字 n-gram）。変換の最後に、区切りごとの候補の組み合わせから文全体を選び直すのに使う。
//!
//! 作り方（build）：一般の文章を文に分け（。！？ で切る）、文の頭に <s>、終わりに </s> を置いて、文字の n-gram を数える。
//! 確率は、補間した修正 Kneser-Ney（Chen と Goodman）。いちばん長い次数は回数、それより短い次数は「左に何種類の文字が
//! 来たか」（ただし <s> で始まる並びは回数）を数に使い、数ごとの差し引き（1・2・3 以上）を数の数から決める。
//! 回数が prune 以下の並びは捨てる（3 文字以上。ほかの並びの前半になっている並びは残す）。捨てた並びの確率は、
//! 短い並びへの戻り（backoff）の重みに回し、どの文脈でも確率の和が 1 になるようにする。
//!
//! ファイルの形（すべてリトルエンディアン）：
//! - 先頭の印 `KNLM1\n`、次数 u32、文字の数 V u32
//! - 文字：V 個の u32（id 0 は <unk>、1 は <s>、2 は </s> で、値は 0・1・2。ほかは文字のコードポイント）
//! - 1 文字：V 個の f32（log10 の確率）と、V 個の f32（log10 の戻りの重み）
//! - 2 文字以上の次数ごと：並びの数 u64、鍵（前の差を可変長の数で）、確率の印 1 バイトずつ、確率の表 256 個の f32、
//!   いちばん長い次数でなければ、戻りの重みの印 1 バイトずつと、その表 256 個の f32
//!
//! 鍵は (文脈の並びの、1 つ短い次数の表の中の位置) × V + 次の文字。表は鍵の順（＝文字の並びの辞書順）に並ぶ。
//! 引き方（logp）：いちばん長い文脈から、その文脈のあとにその文字の並びがあればその確率、なければ文脈の戻りの重みを
//! 足して、1 つ短い文脈で引き直す（文脈そのものが表になければ、重みを足さずに短くする）。Python の ime/charlm.py も同じ。

use std::collections::HashMap;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

use anyhow::{bail, Context as _, Result};

pub const UNK: u32 = 0;
pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
const MAGIC: &[u8] = b"KNLM1\n";
/// 1 文字の id に使うビット数（4 文字までなら 56 ビットで u64 に入る）
const BITS: u32 = 14;
const MAX_V: usize = 1 << BITS;
const MAX_ORDER: usize = 4;

/// 文字の並びを数えるときの、空白の代わり（空白は 1 文字の ▁ として数える）。
pub fn norm_char(c: char) -> char {
    if c.is_whitespace() {
        '▁'
    } else {
        c
    }
}

/// 段落を文に分ける（。！？!? の続きまでを 1 文に。前後の空白を除き、2 文字より短い文は捨てる）。
pub fn sentences(line: &str) -> Vec<&str> {
    let end = |c: char| matches!(c, '。' | '！' | '？' | '!' | '?');
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = line.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if end(c) && !it.peek().is_some_and(|&(_, d)| end(d)) {
            let j = i + c.len_utf8();
            out.push(&line[start..j]);
            start = j;
        }
    }
    if start < line.len() {
        out.push(&line[start..]);
    }
    out.into_iter().map(str::trim).filter(|s| s.chars().count() >= 2).collect()
}

/// 数えるときの、速い鍵の混ぜ方（u64 の鍵だけに使う）。
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxMap = HashMap<u64, u32, BuildHasherDefault<Fx>>;

/// 作るときの決まり。
#[derive(Clone, Debug)]
pub struct LmOpts {
    /// 何文字までの並びを数えるか（2〜4）
    pub order: usize,
    /// 次数ごとに、この回数以下の並びを捨てる（1 文字・2 文字は捨てない。足りない次数は最後の値）
    pub prune: Vec<u32>,
}

impl Default for LmOpts {
    fn default() -> Self {
        LmOpts { order: 4, prune: vec![0, 0, 3, 8] }
    }
}

/// 文字の並びを数えるもの。文字の id は、はじめに文字を数えて決める（多い順。同じ数なら文字の順）。
pub struct Counter {
    order: usize,
    ids: HashMap<char, u32>,
    chars: Vec<u32>,
    /// 次数ごとの回数（鍵は id を 14 ビットずつ詰めたもの）
    counts: Vec<FxMap>,
}

impl Counter {
    /// 文字の回数から id を決める。V が 2^14 を超えるときは、少ない文字を <unk> にする。
    pub fn new(char_counts: &HashMap<char, u64>, order: usize) -> Counter {
        assert!((2..=MAX_ORDER).contains(&order), "次数は 2〜{MAX_ORDER}");
        let mut cs: Vec<(char, u64)> = char_counts.iter().map(|(c, n)| (*c, *n)).collect();
        cs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        cs.truncate(MAX_V - 3);
        let mut ids = HashMap::new();
        let mut chars = vec![0u32, 1, 2];
        for (c, _) in cs {
            ids.insert(c, chars.len() as u32);
            chars.push(c as u32);
        }
        Counter { order, ids, chars, counts: (0..order).map(|_| FxMap::default()).collect() }
    }

    /// 1 文を times 回数える。
    pub fn add(&mut self, sent: &str, times: u32) {
        let mut t = vec![BOS];
        t.extend(sent.chars().map(|c| *self.ids.get(&norm_char(c)).unwrap_or(&UNK)));
        t.push(EOS);
        for n in 1..=self.order {
            let m = &mut self.counts[n - 1];
            for w in t.windows(n) {
                // <s> だけの 1 文字は数えない（予測しない）
                if n == 1 && w[0] == BOS {
                    continue;
                }
                let key = w.iter().fold(0u64, |k, &x| (k << BITS) | x as u64);
                *m.entry(key).or_insert(0) += times;
            }
        }
    }

    /// 確率を出して、引ける形にする。
    pub fn finish(self, opt: &LmOpts) -> CharLm {
        let order = self.order;
        let v = self.chars.len();
        let prune = |n: usize| -> u32 {
            if n <= 2 {
                0
            } else {
                *opt.prune.get(n - 1).or(opt.prune.last()).unwrap_or(&0)
            }
        };
        // 次数ごとに、鍵の順に並べた (鍵, 回数)
        let mut raw: Vec<Vec<(u64, u32)>> = self
            .counts
            .into_iter()
            .map(|m| {
                let mut v: Vec<(u64, u32)> = m.into_iter().collect();
                v.sort_unstable();
                v
            })
            .collect();
        // 使う数：いちばん長い次数は回数。それより短い次数は、左に来た文字の種類（<s> で始まる並びは回数）
        let mask = |n: usize| -> u64 { (1u64 << (BITS as usize * n)) - 1 };
        let first = |key: u64, n: usize| -> u32 { (key >> (BITS as usize * (n - 1))) as u32 };
        // 残す並び（keep）は、元の回数が prune より多いもの（KenLM の lmplz と同じく、短い次数も元の回数で決める）
        let mut adj: Vec<Vec<(u64, u32)>> = Vec::with_capacity(order);
        let mut keep: Vec<Vec<bool>> = Vec::with_capacity(order);
        for n in 1..=order {
            let t = prune(n);
            if n == order {
                keep.push(raw[n - 1].iter().map(|x| x.1 > t).collect());
                adj.push(std::mem::take(&mut raw[n - 1]));
                continue;
            }
            let mut cont = FxMap::default();
            for &(k, _) in &raw[n] {
                *cont.entry(k & mask(n)).or_insert(0) += 1;
            }
            let (a, kp): (Vec<(u64, u32)>, Vec<bool>) = raw[n - 1]
                .iter()
                .map(|&(k, c)| ((k, if first(k, n) == BOS { c } else { *cont.get(&k).unwrap_or(&0) }), c > t))
                .filter(|x| x.0 .1 > 0)
                .unzip();
            raw[n - 1] = Vec::new();
            adj.push(a);
            keep.push(kp);
        }
        drop(raw);
        // 差し引き（数が 1・2・3 以上のとき）
        let discounts: Vec<[f64; 3]> = adj
            .iter()
            .map(|a| {
                let mut nn = [0f64; 5];
                for &(_, c) in a {
                    if (1..=4).contains(&c) {
                        nn[c as usize] += 1.0;
                    }
                }
                if nn[1] == 0.0 || nn[2] == 0.0 || nn[3] == 0.0 || nn[4] == 0.0 {
                    return [0.5, 1.0, 1.5];
                }
                let y = nn[1] / (nn[1] + 2.0 * nn[2]);
                [
                    (1.0 - 2.0 * y * nn[2] / nn[1]).max(0.0),
                    (2.0 - 3.0 * y * nn[3] / nn[2]).max(0.0),
                    (3.0 - 4.0 * y * nn[4] / nn[3]).max(0.0),
                ]
            })
            .collect();
        let disc = |n: usize, c: u32| -> f64 { discounts[n - 1][(c.min(3) - 1) as usize] };
        // 長い次数から、残した並びの前半も残す
        for n in (2..=order).rev() {
            let (lo, hi) = keep.split_at_mut(n - 1);
            for (j, &(k, _)) in adj[n - 1].iter().enumerate() {
                if hi[0][j] {
                    if let Ok(i) = adj[n - 2].binary_search_by_key(&(k >> BITS), |x| x.0) {
                        lo[n - 2][i] = true;
                    }
                }
            }
        }
        // 残した並びの、残した表の中での位置
        let rank: Vec<Vec<u32>> = keep
            .iter()
            .map(|k| {
                let mut r = 0u32;
                k.iter()
                    .map(|&x| {
                        let here = r;
                        r += u32::from(x);
                        here
                    })
                    .collect()
            })
            .collect();
        // 1 文字
        let mut lm = CharLm {
            order,
            v,
            ids: self.ids,
            chars: self.chars,
            uni_p: vec![f32::NEG_INFINITY; v],
            uni_b: vec![0.0; v],
            w: vec![Vec::new(); order + 1],
            start: vec![Vec::new(); order + 1],
            p: vec![Vec::new(); order + 1],
            b: vec![Vec::new(); order + 1],
            pq: vec![Vec::new(); order + 1],
            bq: vec![Vec::new(); order + 1],
        };
        let mut uni = vec![0f64; v]; // 確率（log でない）
        {
            let a = &adj[0];
            let total: f64 = a.iter().map(|x| x.1 as f64).sum();
            let (mut g1, mut g2, mut g3) = (0f64, 0f64, 0f64);
            for &(_, c) in a {
                match c {
                    1 => g1 += 1.0,
                    2 => g2 += 1.0,
                    _ => g3 += 1.0,
                }
            }
            let d = discounts[0];
            let gamma = (d[0] * g1 + d[1] * g2 + d[2] * g3) / total;
            let unif = gamma / (v - 1) as f64; // <s> は予測しないので、ほかの文字に分ける
            for (id, u) in uni.iter_mut().enumerate() {
                if id as u32 != BOS {
                    *u = unif;
                }
            }
            for &(k, c) in a {
                uni[k as usize] += (c as f64 - disc(1, c)) / total;
            }
        }
        // 作る途中の値（log10、まだ印にしない）
        let mut fp: Vec<Vec<f64>> = vec![Vec::new(); order + 1];
        let mut fb: Vec<Vec<f64>> = vec![Vec::new(); order + 1];
        fp[1] = uni.iter().map(|&x| if x > 0.0 { x.log10() } else { -99.0 }).collect();
        fb[1] = vec![0.0; v];
        for n in 2..=order {
            let a = &adj[n - 1];
            // 1 つ短い次数の表の位置（文脈の鍵 → 位置）
            let ctx_pos = |h: u64| -> Option<usize> {
                if n == 2 {
                    Some(h as usize)
                } else {
                    let i = adj[n - 2].binary_search_by_key(&h, |x| x.0).ok()?;
                    keep[n - 2][i].then(|| rank[n - 2][i] as usize)
                }
            };
            let mut keys = Vec::new();
            let mut probs = Vec::new();
            let mut i = 0;
            while i < a.len() {
                let h = a[i].0 >> BITS;
                let mut j = i;
                while j < a.len() && a[j].0 >> BITS == h {
                    j += 1;
                }
                let group = &a[i..j];
                let kept: Vec<usize> = (i..j).filter(|&x| keep[n - 1][x]).collect();
                if !kept.is_empty() {
                    let total: f64 = group.iter().map(|x| x.1 as f64).sum();
                    let (mut g1, mut g2, mut g3) = (0f64, 0f64, 0f64);
                    for &(_, c) in group {
                        match c {
                            1 => g1 += 1.0,
                            2 => g2 += 1.0,
                            _ => g3 += 1.0,
                        }
                    }
                    let d = discounts[n - 1];
                    let gamma = (d[0] * g1 + d[1] * g2 + d[2] * g3) / total;
                    // 文脈の、1 文字目を除いた残り（短い文脈）
                    let hist: Vec<u32> =
                        (0..n - 1).rev().map(|s| ((h >> (BITS as usize * s)) & (MAX_V as u64 - 1)) as u32).collect();
                    let ci = ctx_pos(h).expect("残した並びの前半は残っている");
                    let (mut sum_p, mut sum_q) = (0f64, 0f64);
                    for &x in &kept {
                        let (k, c) = a[x];
                        let w = (k & (MAX_V as u64 - 1)) as u32;
                        let q = 10f64.powf(lm.logp_build(&fp, &fb, &hist[1..], w));
                        let p = (c as f64 - disc(n, c)) / total + gamma * q;
                        sum_p += p;
                        sum_q += q;
                        keys.push(ci as u64 * v as u64 + w as u64);
                        probs.push(p.log10());
                    }
                    let bo = (1.0 - sum_p).max(1e-12) / (1.0 - sum_q).max(1e-12);
                    fb[n - 1][ci] = bo.log10();
                }
                i = j;
            }
            fp[n] = probs;
            fb[n] = vec![0.0; keys.len()];
            lm.set_keys(n, &keys);
        }
        // 印にする（2 文字以上）。1 文字はそのまま f32
        lm.uni_p = fp[1].iter().map(|&x| x as f32).collect();
        lm.uni_b = fb[1].iter().map(|&x| x as f32).collect();
        for n in 2..=order {
            let (q, t) = quantize(&fp[n]);
            lm.p[n] = q;
            lm.pq[n] = t;
            if n < order {
                let (q, t) = quantize(&fb[n]);
                lm.b[n] = q;
                lm.bq[n] = t;
            }
        }
        lm
    }
}

/// 値を、数が同じになる 256 の組に分けて、組の平均で表す。
fn quantize(xs: &[f64]) -> (Vec<u8>, Vec<f32>) {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap().then(a.cmp(&b)));
    let mut q = vec![0u8; n];
    let mut table = vec![0f32; 256];
    for bin in 0..256usize {
        let (s, e) = (bin * n / 256, (bin + 1) * n / 256);
        if s == e {
            table[bin] = if s > 0 { table[bin - 1] } else { 0.0 };
            continue;
        }
        let mean = order[s..e].iter().map(|&i| xs[i]).sum::<f64>() / (e - s) as f64;
        table[bin] = mean as f32;
        for &i in &order[s..e] {
            q[i] = bin as u8;
        }
    }
    (q, table)
}

/// 引ける形の言語モデル。
#[derive(Clone, Debug, Default)]
pub struct CharLm {
    pub order: usize,
    v: usize,
    ids: HashMap<char, u32>,
    chars: Vec<u32>,
    uni_p: Vec<f32>,
    uni_b: Vec<f32>,
    /// 次数 n ごとの、次の文字（0・1 は使わない）。文脈の位置の順、同じ文脈の中は文字の順
    w: Vec<Vec<u16>>,
    /// 次数 n ごとの、1 つ短い次数の表の i 番目の並びを文脈にした並びが w[n] の start[n][i]..start[n][i + 1] にある
    start: Vec<Vec<u32>>,
    p: Vec<Vec<u8>>,
    b: Vec<Vec<u8>>,
    pq: Vec<Vec<f32>>,
    bq: Vec<Vec<f32>>,
}

impl CharLm {
    /// 文字の id（知らない文字は <unk>）。
    pub fn id(&self, c: char) -> u32 {
        *self.ids.get(&norm_char(c)).unwrap_or(&UNK)
    }

    /// 文字の数（<unk>・<s>・</s> を含む）。
    pub fn vocab(&self) -> usize {
        self.v
    }

    /// 次数ごとの並びの数（1 文字は文字の数）。
    pub fn sizes(&self) -> Vec<usize> {
        (1..=self.order).map(|n| if n == 1 { self.v } else { self.w[n].len() }).collect()
    }

    /// 次数 n の鍵（並べたもの）から、文脈ごとの表を作る。
    fn set_keys(&mut self, n: usize, keys: &[u64]) {
        let parents = if n == 2 { self.v } else { self.w[n - 1].len() };
        let mut start = vec![0u32; parents + 1];
        let mut w = Vec::with_capacity(keys.len());
        for &k in keys {
            start[(k / self.v as u64) as usize + 1] += 1;
            w.push((k % self.v as u64) as u16);
        }
        for i in 0..parents {
            start[i + 1] += start[i];
        }
        self.w[n] = w;
        self.start[n] = start;
    }

    /// 次数 n の表で、文脈が ci 番目の並び、次の文字が x の並びの位置。
    fn find(&self, n: usize, ci: usize, x: u32) -> Option<usize> {
        let (a, b) = (self.start[n][ci] as usize, self.start[n][ci + 1] as usize);
        self.w[n][a..b].binary_search(&(x as u16)).ok().map(|j| a + j)
    }

    /// 次数 len(h) の表で、並び h の位置。
    fn ctx_index(&self, h: &[u32]) -> Option<usize> {
        let mut idx = h[0] as usize;
        for (i, &w) in h.iter().enumerate().skip(1) {
            idx = self.find(i + 1, idx, w)?;
        }
        Some(idx)
    }

    /// log10 P(w | hist)。hist は直前の文字の id（長さは order − 1 まで。長いときは後ろだけを使う）。
    pub fn logp(&self, hist: &[u32], w: u32) -> f64 {
        let hist = &hist[hist.len().saturating_sub(self.order - 1)..];
        let mut bo = 0f64;
        for s in 0..=hist.len() {
            let h = &hist[s..];
            if h.is_empty() {
                return bo + self.uni_p[w as usize] as f64;
            }
            let Some(ci) = self.ctx_index(h) else {
                continue;
            };
            let n = h.len() + 1;
            if let Some(j) = self.find(n, ci, w) {
                return bo + self.pq[n][self.p[n][j] as usize] as f64;
            }
            bo += if h.len() == 1 {
                self.uni_b[ci] as f64
            } else {
                self.bq[h.len()][self.b[h.len()][ci] as usize] as f64
            };
        }
        unreachable!()
    }

    /// 作る途中の値で引く（logp と同じ引き方。値は印にする前の f64）。
    fn logp_build(&self, fp: &[Vec<f64>], fb: &[Vec<f64>], hist: &[u32], w: u32) -> f64 {
        let mut bo = 0f64;
        for s in 0..=hist.len() {
            let h = &hist[s..];
            if h.is_empty() {
                return bo + fp[1][w as usize];
            }
            let Some(ci) = self.ctx_index(h) else {
                continue;
            };
            let n = h.len() + 1;
            if let Some(j) = self.find(n, ci, w) {
                return bo + fp[n][j];
            }
            bo += fb[h.len()][ci];
        }
        unreachable!()
    }

    /// 文字列を続けて読んだときの log10 確率の和と、読んだあとの直前の文字（order − 1 まで）。
    pub fn extend(&self, hist: &[u32], text: &str) -> (Vec<u32>, f64) {
        let mut h = hist.to_vec();
        let mut lp = 0f64;
        for c in text.chars() {
            let w = self.id(c);
            lp += self.logp(&h, w);
            h.push(w);
            if h.len() > self.order - 1 {
                h.remove(0);
            }
        }
        (h, lp)
    }

    /// ファイルに書く。
    pub fn write(&self, path: &Path) -> Result<()> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.order as u32).to_le_bytes());
        out.extend_from_slice(&(self.v as u32).to_le_bytes());
        for &c in &self.chars {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for &x in &self.uni_p {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for &x in &self.uni_b {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for n in 2..=self.order {
            out.extend_from_slice(&(self.w[n].len() as u64).to_le_bytes());
            let mut last = 0u64;
            let keys = (0..self.start[n].len() - 1).flat_map(|ci| {
                let (a, b) = (self.start[n][ci] as usize, self.start[n][ci + 1] as usize);
                self.w[n][a..b].iter().map(move |&x| ci as u64 * self.v as u64 + x as u64)
            });
            for k in keys {
                let mut d = k - last;
                last = k;
                loop {
                    let b = (d & 0x7f) as u8;
                    d >>= 7;
                    if d == 0 {
                        out.push(b);
                        break;
                    }
                    out.push(b | 0x80);
                }
            }
            out.extend_from_slice(&self.p[n]);
            for &x in &self.pq[n] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            if n < self.order {
                out.extend_from_slice(&self.b[n]);
                for &x in &self.bq[n] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, out).with_context(|| format!("{} に書けません", path.display()))
    }

    /// ファイルから読む。
    pub fn open(path: &Path) -> Result<CharLm> {
        let b = fs::read(path).with_context(|| format!("{} を読めません", path.display()))?;
        Self::parse(&b).with_context(|| format!("{} を読めません", path.display()))
    }

    /// ファイルの中身から読む。
    pub fn parse(b: &[u8]) -> Result<CharLm> {
        if !b.starts_with(MAGIC) {
            bail!("文字の言語モデルの形ではありません");
        }
        let mut i = MAGIC.len();
        let mut take = |n: usize| -> Result<&[u8]> {
            let s = b.get(i..i + n).context("ファイルが途中で切れています")?;
            i += n;
            Ok(s)
        };
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let order = u32_(take(4)?) as usize;
        let v = u32_(take(4)?) as usize;
        if !(2..=MAX_ORDER).contains(&order) || !(3..=MAX_V).contains(&v) {
            bail!("次数か文字の数がおかしい（{order}・{v}）");
        }
        let chars: Vec<u32> = take(4 * v)?.chunks(4).map(u32_).collect();
        let mut ids = HashMap::new();
        for (id, &c) in chars.iter().enumerate().skip(3) {
            let ch = char::from_u32(c).context("文字がおかしい")?;
            ids.insert(ch, id as u32);
        }
        let f32s = |s: &[u8]| -> Vec<f32> { s.chunks(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect() };
        let uni_p = f32s(take(4 * v)?);
        let uni_b = f32s(take(4 * v)?);
        let mut lm = CharLm {
            order,
            v,
            ids,
            chars,
            uni_p,
            uni_b,
            w: vec![Vec::new(); order + 1],
            start: vec![Vec::new(); order + 1],
            p: vec![Vec::new(); order + 1],
            b: vec![Vec::new(); order + 1],
            pq: vec![Vec::new(); order + 1],
            bq: vec![Vec::new(); order + 1],
        };
        for n in 2..=order {
            let cnt = u64::from_le_bytes(take(8)?.try_into().unwrap()) as usize;
            // 鍵を読みながら、文脈ごとの表にする（鍵をすべて並べた表は作らない）
            let parents = if n == 2 { v } else { lm.w[n - 1].len() };
            let mut start = vec![0u32; parents + 1];
            let mut w = Vec::with_capacity(cnt);
            let mut last = 0u64;
            for i in 0..cnt {
                let (mut d, mut shift) = (0u64, 0);
                loop {
                    let x = take(1)?[0];
                    d |= ((x & 0x7f) as u64) << shift;
                    if x & 0x80 == 0 {
                        break;
                    }
                    shift += 7;
                    if shift > 63 {
                        bail!("鍵がおかしい");
                    }
                }
                if i > 0 && d == 0 {
                    bail!("鍵の順がおかしい");
                }
                last = last.checked_add(d).context("鍵がおかしい")?;
                let ctx = (last / v as u64) as usize;
                if ctx >= parents {
                    bail!("鍵がおかしい");
                }
                start[ctx + 1] += 1;
                w.push((last % v as u64) as u16);
            }
            for i in 0..parents {
                start[i + 1] += start[i];
            }
            lm.w[n] = w;
            lm.start[n] = start;
            lm.p[n] = take(cnt)?.to_vec();
            lm.pq[n] = f32s(take(4 * 256)?);
            if n < order {
                lm.b[n] = take(cnt)?.to_vec();
                lm.bq[n] = f32s(take(4 * 256)?);
            }
        }
        if i != b.len() {
            bail!("ファイルの終わりに余りがあります");
        }
        Ok(lm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(text: &[&str], opt: &LmOpts) -> CharLm {
        let mut cc: HashMap<char, u64> = HashMap::new();
        for s in text {
            for c in s.chars() {
                *cc.entry(norm_char(c)).or_insert(0) += 1;
            }
        }
        let mut c = Counter::new(&cc, opt.order);
        for s in text {
            c.add(s, 1);
        }
        c.finish(opt)
    }

    #[test]
    fn splits_sentences() {
        assert_eq!(sentences("雨が降る。風も強い！！ほんと？a"), vec!["雨が降る。", "風も強い！！", "ほんと？"]);
        assert_eq!(sentences("  見出し  "), vec!["見出し"]);
    }

    #[test]
    fn sums_to_one_and_prefers_seen() {
        let text = ["写真を撮る。", "写真を撮った。", "写真を見る。", "記事を書く。", "雨が降る。", "雨が止む。"];
        for prune in [vec![0, 0, 0, 0], vec![0, 0, 1, 1]] {
            let lm = build(&text, &LmOpts { order: 4, prune });
            // どの文脈でも、次の文字の確率の和は 1
            for hist in [vec![], vec![BOS], vec![lm.id('写'), lm.id('真'), lm.id('を')], vec![lm.id('雨'), lm.id('が')]]
            {
                let s: f64 = (0..lm.vocab() as u32).filter(|&w| w != BOS).map(|w| 10f64.powf(lm.logp(&hist, w))).sum();
                assert!((s - 1.0).abs() < 0.02, "{hist:?} {s}");
            }
            // 間引かなければ、見た並びのほうが高い（間引くと、この小さな文章では「真を」のあとの並びが残らない）
            if lm.sizes()[2] > 4 {
                let h = vec![lm.id('真'), lm.id('を')];
                assert!(lm.logp(&h, lm.id('撮')) > lm.logp(&h, lm.id('書')));
            }
        }
    }

    #[test]
    fn file_round_trip() {
        let text = ["写真を撮る。", "写真を撮った。", "記事を書く。", "雨が降る　午後。"];
        let lm = build(&text, &LmOpts::default());
        let dir = std::env::temp_dir().join(format!("kotonami-charlm-test-{}", std::process::id()));
        let path = dir.join("charlm.bin");
        lm.write(&path).unwrap();
        let back = CharLm::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        for t in ["写真を撮る。", "雨が降る　午後。", "知らない字"] {
            assert_eq!(lm.extend(&[BOS], t), back.extend(&[BOS], t));
        }
        assert_eq!(back.sizes(), lm.sizes());
    }
}
