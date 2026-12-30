//! zenz（かな漢字変換用に学習された小さな GPT-2）で、文の候補に点をつける。
//!
//! zenz は Keita Miwa さんが CC BY-SA 4.0 で配っているモデル（<https://huggingface.co/Miwa-Keita>）。
//! kotonami は重みを配られた形のまま読み、変換の最後に、残った文の候補のどれが読みに合うかを比べる
//! のに使う（engine.rs の choose_zenz）。重みは scripts/get_zenz.sh で取ってくる（リポジトリには入れない）。
//!
//! ここにあるもの：
//! - [`Tokenizer`]：GPT-2 のバイト単位 BPE（vocab.json・merges.txt）
//! - [`Gpt2`]：前向きの計算（重みは safetensors の BF16/F32 を f32 にして持つ）。候補どうしで前が同じ
//!   トークンは木にまとめ、1 回の計算で全部の候補の点を出す
//! - [`Zenz`]：読み・左の文脈・候補から、log P(候補 + </s> | 読み, 文脈) を出す

use anyhow::{bail, Context as _, Result};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

// ---------------- トークナイザ（GPT-2 のバイト単位 BPE） ----------------

/// GPT-2 の「バイト → 見える文字」の表。
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap_or('\0');
    }
    out
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    b2u: [char; 256],
    /// 番号 → トークン（見える文字のまま）。特別なトークン（[UNK]・[PAD]・<s>・</s>）は空
    inv: Vec<String>,
    eos: u32,
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Letter,
    Number,
    Space,
    Other,
}

/// 前処理の区切りに使う文字の種類（正規表現の \p{L}・\p{N}・\s の近似）。
fn kind(c: char) -> Kind {
    if c.is_whitespace() {
        Kind::Space
    } else if c.is_numeric() {
        Kind::Number
    } else if c.is_alphabetic() {
        Kind::Letter
    } else {
        Kind::Other
    }
}

impl Tokenizer {
    pub fn parse(vocab_json: &str, merges: &str) -> Result<Tokenizer> {
        let vocab: HashMap<String, u32> = serde_json::from_str(vocab_json).context("vocab.json が読めません")?;
        let mut ranks = HashMap::new();
        for (i, line) in merges.lines().filter(|l| !l.starts_with("#version")).enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), i);
            }
        }
        let eos = *vocab.get("</s>").context("語彙に </s> がありません")?;
        let mut inv = vec![String::new(); vocab.values().map(|&i| i as usize + 1).max().unwrap_or(0)];
        for (k, &i) in &vocab {
            if !matches!(k.as_str(), "[UNK]" | "[PAD]" | "<s>" | "</s>") {
                inv[i as usize] = k.clone();
            }
        }
        Ok(Tokenizer { vocab, ranks, b2u: bytes_to_unicode(), inv, eos })
    }

    /// トークン列を文字列に戻す（特別なトークンは落とす。UTF-8 にならないバイトは U+FFFD になる）。
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut u2b: HashMap<char, u8> = HashMap::with_capacity(256);
        for (b, &c) in self.b2u.iter().enumerate() {
            u2b.insert(c, b as u8);
        }
        let mut bytes = Vec::new();
        for &i in ids {
            if let Some(t) = self.inv.get(i as usize) {
                bytes.extend(t.chars().filter_map(|c| u2b.get(&c).copied()));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// GPT-2 の前処理の区切り（' ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+'。英語の 's などの
    /// 決まりは使わない。zenz の入力はかなと漢字なので、この区切りで HF のトークナイザと同じになる）。
    fn pre(text: &str) -> Vec<&str> {
        let cs: Vec<(usize, char)> = text.char_indices().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < cs.len() {
            let st = cs[i].0;
            let k0 = kind(cs[i].1);
            let mut j = i;
            if k0 == Kind::Space {
                while j < cs.len() && kind(cs[j].1) == Kind::Space {
                    j += 1;
                }
                if j < cs.len() && j - i > 1 && cs[j - 1].1 == ' ' {
                    // 空白の連なりのあとに文字が続くなら、最後の 1 つは次の語に付ける
                    j -= 1;
                } else if j < cs.len() && j - i == 1 && cs[i].1 == ' ' {
                    // 1 つの空白は ' ?X+' として次の語と一緒にする
                    let k1 = kind(cs[j].1);
                    j += 1;
                    while j < cs.len() && kind(cs[j].1) == k1 {
                        j += 1;
                    }
                }
            } else {
                while j < cs.len() && kind(cs[j].1) == k0 {
                    j += 1;
                }
            }
            let en = if j < cs.len() { cs[j].0 } else { text.len() };
            out.push(&text[st..en]);
            i = j;
        }
        out
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        let mut parts: Vec<String> = word.bytes().map(|b| self.b2u[b as usize].to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.is_none_or(|b| r < b.0) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let (a, b) = (parts[i].clone(), parts[i + 1].clone());
            let mut np = Vec::with_capacity(parts.len());
            let mut k = 0;
            while k < parts.len() {
                if k + 1 < parts.len() && parts[k] == a && parts[k + 1] == b {
                    np.push(format!("{a}{b}"));
                    k += 2;
                } else {
                    np.push(parts[k].clone());
                    k += 1;
                }
            }
            parts = np;
        }
        // 語彙にないバイト（空白など）は落とす（HF のトークナイザと同じ）
        parts.iter().filter_map(|p| self.vocab.get(p).copied()).collect()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        Self::pre(text).into_iter().flat_map(|w| self.bpe(w)).collect()
    }
}

// ---------------- 行列の掛け算 ----------------

const NB: usize = 16;

/// 重みの 1 つ。f32 か bf16（上の 16 ビットだけの f32。配布元の重みはこの形で、f32 に戻すと値は同じ）。
/// bf16 のまま持つと、メモリと、掛け算で読む量が半分になる（数トークンの計算はメモリを読む速さで決まる）。
trait Wt: Copy + Default + Send + Sync {
    fn f32(self) -> f32;
}

impl Wt for f32 {
    #[inline(always)]
    fn f32(self) -> f32 {
        self
    }
}

impl Wt for u16 {
    #[inline(always)]
    fn f32(self) -> f32 {
        f32::from_bits((self as u32) << 16)
    }
}

/// 16 列ずつ詰め直した重み（[列の塊][行][16]。端は 0 で埋める）。掛け算の内側が連続した読みになる。
struct Pack<T> {
    m: usize,
    n: usize,
    data: Vec<T>,
}

impl<T: Wt> Pack<T> {
    /// w[i * n + j] の m × n の重みから（tr なら w[j * m + i]、つまり転置したもの）。
    fn new(w: &[T], m: usize, n: usize, tr: bool) -> Pack<T> {
        let tiles = n.div_ceil(NB);
        let mut data = vec![T::default(); tiles * m * NB];
        for tc in 0..tiles {
            for i in 0..m {
                for k in 0..NB.min(n - tc * NB) {
                    let j = tc * NB + k;
                    data[(tc * m + i) * NB + k] = if tr { w[j * m + i] } else { w[i * n + j] };
                }
            }
        }
        Pack { m, n, data }
    }
}

enum Packed {
    F32(Pack<f32>),
    Bf16(Pack<u16>),
}

impl Packed {
    #[cfg(test)]
    fn new(w: &[f32], m: usize, n: usize) -> Packed {
        Packed::F32(Pack::new(w, m, n, false))
    }

    /// safetensors の重みから（型はファイルのまま）。
    fn from_raw(raw: &Raw<'_>, m: usize, n: usize, tr: bool) -> Packed {
        if raw.bf16 {
            Packed::Bf16(Pack::new(&raw.to_bf16(), m, n, tr))
        } else {
            Packed::F32(Pack::new(&raw.to_f32(), m, n, tr))
        }
    }
}

#[inline(always)]
fn kernel<const R: usize, const FMA: bool, T: Wt>(x: &[f32], m: usize, r0: usize, wt: &[T], acc: &mut [[f32; NB]; R]) {
    let xs: [&[f32]; R] = std::array::from_fn(|r| &x[(r0 + r) * m..(r0 + r + 1) * m]);
    for (i, w) in wt.chunks_exact(NB).enumerate() {
        let w: [f32; NB] = std::array::from_fn(|k| w[k].f32());
        for r in 0..R {
            let a = xs[r][i];
            for k in 0..NB {
                acc[r][k] = if FMA { a.mul_add(w[k], acc[r][k]) } else { a * w[k] + acc[r][k] };
            }
        }
    }
}

/// 列の塊 tc0..tc1 について y = b + x·w。
#[inline(always)]
fn tiles<const FMA: bool, T: Wt>(
    x: &[f32],
    t: usize,
    w: &Pack<T>,
    b: Option<&[f32]>,
    y: &mut [f32],
    tc0: usize,
    tc1: usize,
) {
    let (m, n) = (w.m, w.n);
    for tc in tc0..tc1 {
        let wt = &w.data[tc * m * NB..(tc + 1) * m * NB];
        let c0 = tc * NB;
        let cw = NB.min(n - c0);
        let mut r0 = 0;
        while r0 < t {
            macro_rules! run {
                ($R:expr) => {{
                    let mut acc = [[0.0f32; NB]; $R];
                    kernel::<$R, FMA, T>(x, m, r0, wt, &mut acc);
                    for (r, a) in acc.iter().enumerate() {
                        let yr = &mut y[(r0 + r) * n + c0..(r0 + r) * n + c0 + cw];
                        for k in 0..cw {
                            yr[k] = a[k] + b.map_or(0.0, |b| b[c0 + k]);
                        }
                    }
                    r0 += $R;
                }};
            }
            match t - r0 {
                6.. => run!(6),
                5 => run!(5),
                4 => run!(4),
                3 => run!(3),
                2 => run!(2),
                _ => run!(1),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tiles_avx2<T: Wt>(
    x: &[f32],
    t: usize,
    w: &Pack<T>,
    b: Option<&[f32]>,
    y: &mut [f32],
    tc0: usize,
    tc1: usize,
) {
    tiles::<true, T>(x, t, w, b, y, tc0, tc1)
}

fn tiles_best<T: Wt>(x: &[f32], t: usize, w: &Pack<T>, b: Option<&[f32]>, y: &mut [f32], tc0: usize, tc1: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: 上で CPU が AVX2 と FMA を持つことを確かめた
            return unsafe { tiles_avx2(x, t, w, b, y, tc0, tc1) };
        }
    }
    tiles::<false, T>(x, t, w, b, y, tc0, tc1)
}

/// y[t×n] = b + x[t×m] · w[m×n]。大きいときは列の塊を threads 個に分けて並べる（ブラウザ版は 1 つ）。
fn matmul(x: &[f32], t: usize, w: &Packed, b: Option<&[f32]>, y: &mut [f32], threads: usize) {
    match w {
        Packed::F32(p) => matmul_t(x, t, p, b, y, threads),
        Packed::Bf16(p) => matmul_t(x, t, p, b, y, threads),
    }
}

fn matmul_t<T: Wt>(x: &[f32], t: usize, w: &Pack<T>, b: Option<&[f32]>, y: &mut [f32], threads: usize) {
    debug_assert_eq!(x.len(), t * w.m);
    debug_assert_eq!(y.len(), t * w.n);
    let n_tiles = w.n.div_ceil(NB);
    let th = if t * w.m * w.n < 2_000_000 { 1 } else { threads.clamp(1, n_tiles) };
    if th == 1 || cfg!(target_arch = "wasm32") {
        tiles_best(x, t, w, b, y, 0, n_tiles);
        return;
    }
    // 行ごとに、自分の列の塊だけを書く。y を列の塊で分けられないので、行の切れ目ごとに分けた写しを使わず、
    // スレッドごとの出力を作ってからまとめる
    let per = n_tiles.div_ceil(th);
    let parts: Vec<(usize, usize)> =
        (0..th).map(|k| (k * per, ((k + 1) * per).min(n_tiles))).filter(|(a, e)| a < e).collect();
    let mut outs: Vec<Vec<f32>> = parts.iter().map(|_| vec![0.0; t * w.n]).collect();
    std::thread::scope(|s| {
        for (&(a, e), o) in parts.iter().zip(outs.iter_mut()) {
            s.spawn(move || tiles_best(x, t, w, b, o, a, e));
        }
    });
    for (&(a, e), o) in parts.iter().zip(&outs) {
        let (c0, c1) = (a * NB, (e * NB).min(w.n));
        for r in 0..t {
            y[r * w.n + c0..r * w.n + c1].copy_from_slice(&o[r * w.n + c0..r * w.n + c1]);
        }
    }
}

fn layer_norm(x: &mut [f32], d: usize, g: &[f32], b: &[f32]) {
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * inv * g[i] + b[i];
        }
    }
}

/// GPT-2 の gelu_new（tanh で近似したもの）。
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// 内積（8 つずつ足して、順番に足すより速くする）。
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

// ---------------- モデル ----------------

struct Layer {
    ln1: (Vec<f32>, Vec<f32>),
    attn_w: Packed,
    attn_b: Vec<f32>,
    proj_w: Packed,
    proj_b: Vec<f32>,
    ln2: (Vec<f32>, Vec<f32>),
    fc_w: Packed,
    fc_b: Vec<f32>,
    fc2_w: Packed,
    fc2_b: Vec<f32>,
}

pub struct Gpt2 {
    d: usize,
    nh: usize,
    vocab: usize,
    max_pos: usize,
    wte: Vec<f32>,
    /// 出力の層（入力の埋め込みの転置）
    head: Packed,
    wpe: Vec<f32>,
    layers: Vec<Layer>,
    lnf: (Vec<f32>, Vec<f32>),
    /// 並べるスレッドの数（ブラウザ版では使わない）
    pub threads: usize,
}

/// 層ごとのキーと値（トークンの数 × d）。
struct Kv {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl Kv {
    /// 先頭の n トークンの分だけを残す（d は幅）。
    fn truncate(&mut self, n: usize, d: usize) {
        for x in self.k.iter_mut().chain(self.v.iter_mut()) {
            x.truncate(n * d);
        }
        self.len = n;
    }
}

/// safetensors の中の重みの 1 つ（値はファイルの中のまま。使うときに f32 にする。メモリを 2 重に使わないように）。
struct Raw<'a> {
    bf16: bool,
    bytes: &'a [u8],
}

impl Raw<'_> {
    /// bf16 の重みの値（ビットのまま）。
    fn to_bf16(&self) -> Vec<u16> {
        self.bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }

    fn to_f32(&self) -> Vec<f32> {
        if self.bf16 {
            self.bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()
        } else {
            self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        }
    }
}

/// safetensors を読む（BF16 と F32）。名前 → 値。
fn parse_safetensors(b: &[u8]) -> Result<HashMap<String, Raw<'_>>> {
    if b.len() < 8 {
        bail!("safetensors が短すぎます");
    }
    let n = u64::from_le_bytes(b[..8].try_into()?) as usize;
    let head = b.get(8..8 + n).context("safetensors の頭が壊れています")?;
    let h: serde_json::Value = serde_json::from_slice(head)?;
    let data = &b[8 + n..];
    let mut out = HashMap::new();
    for (k, v) in h.as_object().context("safetensors の頭が壊れています")? {
        if k == "__metadata__" {
            continue;
        }
        let dt = v["dtype"].as_str().unwrap_or("");
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .context("shape がありません")?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).context("shape は数です"))
            .collect::<Result<_>>()?;
        let off = v["data_offsets"].as_array().context("data_offsets がありません")?;
        let s = off.first().and_then(|x| x.as_u64()).context("data_offsets")? as usize;
        let e = off.get(1).and_then(|x| x.as_u64()).context("data_offsets")? as usize;
        let bytes = data.get(s..e).context("safetensors の値が範囲の外です")?;
        let size = match dt {
            "BF16" => 2,
            "F32" => 4,
            // 注意の向きを決める表（attn.bias・attn.masked_bias）は、計算の中で作るので読まない
            "BOOL" | "U8" if k.ends_with(".attn.bias") || k.ends_with(".attn.masked_bias") => continue,
            _ => bail!("{k} の型 {dt} は読めません"),
        };
        if bytes.len() != size * shape.iter().product::<usize>() {
            bail!("{k} の大きさが形と合いません");
        }
        out.insert(k.clone(), Raw { bf16: size == 2, bytes });
    }
    Ok(out)
}

impl Gpt2 {
    pub fn parse(safetensors: &[u8], config_json: &str) -> Result<Gpt2> {
        let mut t = parse_safetensors(safetensors)?;
        let cfg: serde_json::Value = serde_json::from_str(config_json).context("config.json が読めません")?;
        let num =
            |k: &str| cfg[k].as_u64().map(|x| x as usize).with_context(|| format!("config.json に {k} がありません"));
        let (d, nh, nl, max_pos) = (num("n_embd")?, num("n_head")?, num("n_layer")?, num("n_positions")?);
        if cfg["activation_function"].as_str().unwrap_or("gelu_new") != "gelu_new" {
            bail!("gelu_new 以外の活性化関数は読めません");
        }
        let wte_raw = t.remove("transformer.wte.weight").context("重みに wte がありません")?;
        let wte = wte_raw.to_f32();
        let vocab = wte.len() / d;
        // 出力の層は入力の埋め込みの転置
        let head = Packed::from_raw(&wte_raw, d, vocab, true);
        let mut get = |k: &str, len: usize| -> Result<Raw<'_>> {
            let v = t.remove(k).with_context(|| format!("重みに {k} がありません"))?;
            if v.bytes.len() != len * if v.bf16 { 2 } else { 4 } {
                bail!("{k} の大きさが違います");
            }
            Ok(v)
        };
        let wpe = get("transformer.wpe.weight", max_pos * d)?.to_f32();
        let mut layers = Vec::new();
        for l in 0..nl {
            let p = format!("transformer.h.{l}.");
            let mut g = |name: &str, len: usize| get(&format!("{p}{name}"), len);
            let attn_w = Packed::from_raw(&g("attn.c_attn.weight", d * 3 * d)?, d, 3 * d, false);
            let proj_w = Packed::from_raw(&g("attn.c_proj.weight", d * d)?, d, d, false);
            let fc_w = Packed::from_raw(&g("mlp.c_fc.weight", d * 4 * d)?, d, 4 * d, false);
            let fc2_w = Packed::from_raw(&g("mlp.c_proj.weight", 4 * d * d)?, 4 * d, d, false);
            layers.push(Layer {
                ln1: (g("ln_1.weight", d)?.to_f32(), g("ln_1.bias", d)?.to_f32()),
                attn_w,
                attn_b: g("attn.c_attn.bias", 3 * d)?.to_f32(),
                proj_w,
                proj_b: g("attn.c_proj.bias", d)?.to_f32(),
                ln2: (g("ln_2.weight", d)?.to_f32(), g("ln_2.bias", d)?.to_f32()),
                fc_w,
                fc_b: g("mlp.c_fc.bias", 4 * d)?.to_f32(),
                fc2_w,
                fc2_b: g("mlp.c_proj.bias", d)?.to_f32(),
            });
        }
        let lnf = (get("transformer.ln_f.weight", d)?.to_f32(), get("transformer.ln_f.bias", d)?.to_f32());
        let threads = if cfg!(target_arch = "wasm32") {
            1
        } else {
            std::thread::available_parallelism().map(|n| n.get().min(4)).unwrap_or(1)
        };
        Ok(Gpt2 { d, nh, vocab, max_pos, wte, head, wpe, layers, lnf, threads })
    }

    fn empty_kv(&self) -> Kv {
        Kv { k: vec![Vec::new(); self.layers.len()], v: vec![Vec::new(); self.layers.len()], len: 0 }
    }

    /// 木の形の前向き計算。トークン r は past の前の shared 個と、shared から数えて vis[r] 番目（past の残りと
    /// 新しいトークンのうちの、自分と先祖。新しいトークン r は past.len − shared + r 番目）を見る。
    /// 位置は shared + depth[r]。past に新しいキーと値を足し、rows で選んだトークンの次のトークンの
    /// 対数確率（行 × 語彙）を返す。
    fn forward(
        &self,
        ids: &[u32],
        depth: &[usize],
        vis: &[Vec<usize>],
        shared: usize,
        past: &mut Kv,
        rows: &[usize],
    ) -> Vec<Vec<f32>> {
        let d = self.d;
        let t = ids.len();
        let mut h = vec![0.0f32; t * d];
        for (r, &id) in ids.iter().enumerate() {
            let e = &self.wte[id as usize * d..(id as usize + 1) * d];
            let pos = (shared + depth[r]).min(self.max_pos - 1);
            let pe = &self.wpe[pos * d..(pos + 1) * d];
            for i in 0..d {
                h[r * d + i] = e[i] + pe[i];
            }
        }
        let nh = self.nh;
        let dh = d / nh;
        let scale = 1.0 / (dh as f32).sqrt();
        let mut x = vec![0.0f32; t * d];
        let mut qkv = vec![0.0f32; t * 3 * d];
        let mut att = vec![0.0f32; t * d];
        let mut o = vec![0.0f32; t * d];
        let mut f = vec![0.0f32; t * 4 * d];
        let mut sc: Vec<f32> = Vec::new();
        let mut idx: Vec<usize> = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            x.copy_from_slice(&h);
            layer_norm(&mut x, d, &ly.ln1.0, &ly.ln1.1);
            matmul(&x, t, &ly.attn_w, Some(&ly.attn_b), &mut qkv, self.threads);
            let (kk, vv) = (&mut past.k[l], &mut past.v[l]);
            for r in 0..t {
                kk.extend_from_slice(&qkv[r * 3 * d + d..r * 3 * d + 2 * d]);
                vv.extend_from_slice(&qkv[r * 3 * d + 2 * d..r * 3 * d + 3 * d]);
            }
            for r in 0..t {
                idx.clear();
                idx.extend(0..shared);
                idx.extend(vis[r].iter().map(|j| shared + j));
                sc.resize(idx.len(), 0.0);
                for hh in 0..nh {
                    let q = &qkv[r * 3 * d + hh * dh..r * 3 * d + (hh + 1) * dh];
                    let mut mx = f32::NEG_INFINITY;
                    for (n, &j) in idx.iter().enumerate() {
                        let s = dot(q, &kk[j * d + hh * dh..j * d + (hh + 1) * dh]) * scale;
                        sc[n] = s;
                        mx = mx.max(s);
                    }
                    let mut sum = 0.0;
                    for s in sc.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let out = &mut att[r * d + hh * dh..r * d + (hh + 1) * dh];
                    out.fill(0.0);
                    for (n, &j) in idx.iter().enumerate() {
                        let w = sc[n] / sum;
                        for (a, b) in out.iter_mut().zip(&vv[j * d + hh * dh..j * d + (hh + 1) * dh]) {
                            *a += w * b;
                        }
                    }
                }
            }
            matmul(&att, t, &ly.proj_w, Some(&ly.proj_b), &mut o, self.threads);
            for (a, b) in h.iter_mut().zip(&o) {
                *a += b;
            }
            x.copy_from_slice(&h);
            layer_norm(&mut x, d, &ly.ln2.0, &ly.ln2.1);
            matmul(&x, t, &ly.fc_w, Some(&ly.fc_b), &mut f, self.threads);
            for v in f.iter_mut() {
                *v = gelu(*v);
            }
            matmul(&f, t, &ly.fc2_w, Some(&ly.fc2_b), &mut o, self.threads);
            for (a, b) in h.iter_mut().zip(&o) {
                *a += b;
            }
        }
        past.len += t;
        if rows.is_empty() {
            return Vec::new();
        }
        let mut sel = Vec::with_capacity(rows.len() * d);
        for &r in rows {
            sel.extend_from_slice(&h[r * d..(r + 1) * d]);
        }
        layer_norm(&mut sel, d, &self.lnf.0, &self.lnf.1);
        let v = self.vocab;
        let mut lg = vec![0.0f32; rows.len() * v];
        matmul(&sel, rows.len(), &self.head, None, &mut lg, self.threads);
        lg.chunks_exact(v)
            .map(|row| {
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
                row.iter().map(|x| x - lse).collect()
            })
            .collect()
    }

    /// prompt のあとに続く候補ごとの log P(候補のトークン列 | prompt)。seqs は prompt を含めた全体のトークン列
    /// （最後は </s>）。前の n トークン（全部の候補で同じ）は 1 回だけ計算し、残りは木にまとめて 1 回で計算する。
    fn score_seqs(&self, seqs: &[Vec<u32>], n: usize) -> Vec<f64> {
        let (mut kv, first) = self.prefix(&seqs[0][..n]);
        self.score_after(&mut kv, &first, seqs, n)
    }

    /// 前の部分だけを計算する（キーと値、次のトークンの対数確率）。
    fn prefix(&self, pre: &[u32]) -> (Kv, Vec<f32>) {
        let mut kv = self.empty_kv();
        let n = pre.len();
        let depth: Vec<usize> = (0..n).collect();
        let vis: Vec<Vec<usize>> = (0..n).map(|r| (0..=r).collect()).collect();
        let first = self.forward(pre, &depth, &vis, 0, &mut kv, &[n - 1]).pop().unwrap_or_default();
        (kv, first)
    }

    /// prefix(pre) の kv に、続くトークン add を足し、最後のトークンの次のトークンの対数確率を返す
    /// （prefix(pre + add) と同じ）。
    fn extend(&self, kv: &mut Kv, add: &[u32]) -> Vec<f32> {
        let m = add.len();
        let depth: Vec<usize> = (0..m).collect();
        let vis: Vec<Vec<usize>> = (0..m).map(|r| (0..=r).collect()).collect();
        let shared = kv.len;
        self.forward(add, &depth, &vis, shared, kv, &[m - 1]).pop().unwrap_or_default()
    }

    /// prefix のあとに続く候補の点（score_seqs の残りの部分）。kv と first は prefix(seqs[0][..n]) のもの。
    fn score_after(&self, kv: &mut Kv, first: &[f32], seqs: &[Vec<u32>], n: usize) -> Vec<f64> {
        // 候補の残り（最後の </s> は入力にしない）を木にまとめる
        let mut ids: Vec<u32> = Vec::new();
        let mut depth: Vec<usize> = Vec::new();
        let mut parent: Vec<usize> = Vec::new();
        let mut child: HashMap<(usize, u32), usize> = HashMap::new();
        let mut paths: Vec<Vec<usize>> = Vec::new();
        for s in seqs {
            let mut cur = usize::MAX;
            let mut path = Vec::new();
            for (j, &tk) in s[n..s.len() - 1].iter().enumerate() {
                let node = *child.entry((cur, tk)).or_insert_with(|| {
                    ids.push(tk);
                    depth.push(j);
                    parent.push(cur);
                    ids.len() - 1
                });
                path.push(node);
                cur = node;
            }
            paths.push(path);
        }
        let vis: Vec<Vec<usize>> = (0..ids.len())
            .map(|r| {
                let mut v = vec![r];
                let mut p = parent[r];
                while p != usize::MAX {
                    v.push(p);
                    p = parent[p];
                }
                v.reverse();
                v
            })
            .collect();
        let rows: Vec<usize> = (0..ids.len()).collect();
        let lps = if ids.is_empty() { Vec::new() } else { self.forward(&ids, &depth, &vis, n, kv, &rows) };
        seqs.iter()
            .zip(&paths)
            .map(|(s, path)| {
                let mut v = first[s[n] as usize] as f64;
                for (j, &node) in path.iter().enumerate() {
                    v += lps[node][s[n + 1 + j] as usize] as f64;
                }
                v
            })
            .collect()
    }

    /// prompt に続けてビーム探索で書く（HF の generate の num_beams・length_penalty 0・early_stopping と同じ
    /// 決まり）。毎回、ビームごとの次のトークンの上位から、全体で上位 2 × beams 個を値（log P の和）の高い順に見て、
    /// </s> は上位 beams 位以内なら書き終わりに入れ、ほかは beams 個まで次のビームにする。書き終わりが beams 個に
    /// なるか、max_new トークン書いたら止める。上位 need 個だけ要るなら、書き終わったものの need 番目の値が、
    /// 書きかけのどのビームの値以上になったところでも止める（log P は書き足すほど下がるので、上位 need 個は
    /// 最後まで書いたときと同じ）。返すのは、書き終わったもの（トークン列（</s> は含まない）,
    /// log P（</s> まで））の値の高い順。前の prompt は 1 回だけ計算し、ビームのトークンは先祖だけを見る。
    fn beam(&self, prompt: &[u32], beams: usize, need: usize, max_new: usize, eos: u32) -> Vec<(Vec<u32>, f64)> {
        let n = prompt.len();
        if n == 0 || beams == 0 {
            return Vec::new();
        }
        let mut kv = self.empty_kv();
        let depth: Vec<usize> = (0..n).collect();
        let vis: Vec<Vec<usize>> = (0..n).map(|r| (0..=r).collect()).collect();
        let first = self.forward(prompt, &depth, &vis, 0, &mut kv, &[n - 1]).pop().unwrap_or_default();
        // 書きかけのビーム：(トークン列, kv の中の位置（n から数える）, 値)
        let mut live: Vec<(Vec<u32>, Vec<usize>, f64)> = vec![(Vec::new(), Vec::new(), 0.0)];
        let mut rows: Vec<Vec<f32>> = vec![first];
        let mut done: Vec<(Vec<u32>, f64)> = Vec::new();
        let k = 2 * beams;
        for _ in 0..max_new {
            // (値, ビーム, トークン)
            let mut cand: Vec<(f64, usize, u32)> = Vec::new();
            for (b, ((_, _, v), row)) in live.iter().zip(&rows).enumerate() {
                for (lp, t) in top_k(row, k) {
                    cand.push((v + lp as f64, b, t));
                }
            }
            // 値の高い順（同じ値ならビームの順、トークンの順）
            cand.sort_by(|a, b| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then((a.1, a.2).cmp(&(b.1, b.2)))
            });
            let mut next: Vec<(Vec<u32>, Vec<usize>, f64)> = Vec::new();
            for (rank, &(v, b, t)) in cand.iter().take(k).enumerate() {
                if t == eos {
                    if rank < beams {
                        done.push((live[b].0.clone(), v));
                    }
                } else if next.len() < beams {
                    let mut toks = live[b].0.clone();
                    toks.push(t);
                    next.push((toks, live[b].1.clone(), v));
                }
            }
            if done.len() >= beams || next.is_empty() {
                break;
            }
            if need > 0 && done.len() >= need {
                done.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let best_live = next.iter().map(|x| x.2).fold(f64::NEG_INFINITY, f64::max);
                if done[need - 1].1 >= best_live {
                    break;
                }
            }
            // 新しいトークンを木にして 1 回で計算する
            let base = kv.len - n;
            let ids: Vec<u32> = next.iter().map(|x| *x.0.last().unwrap_or(&eos)).collect();
            let depth: Vec<usize> = next.iter().map(|x| x.0.len() - 1).collect();
            let vis: Vec<Vec<usize>> = next
                .iter_mut()
                .enumerate()
                .map(|(r, x)| {
                    x.1.push(base + r);
                    x.1.clone()
                })
                .collect();
            let rs: Vec<usize> = (0..ids.len()).collect();
            rows = self.forward(&ids, &depth, &vis, n, &mut kv, &rs);
            live = next;
        }
        // 値の高い順（同じ値なら先に書き終わったほう）
        done.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        done.truncate(if need > 0 { need.min(beams) } else { beams });
        done
    }
}

/// 対数確率の上位 k 個（値, トークン）。値の高い順（同じならトークンの番号の小さい順）。
fn top_k(row: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, &x) in row.iter().enumerate() {
        if top.len() < k || x > top[top.len() - 1].0 {
            let at = top.iter().position(|&(y, _)| x > y).unwrap_or(top.len());
            top.insert(at, (x, i as u32));
            top.truncate(k);
        }
    }
    top
}

// ---------------- zenz ----------------

/// 入力の書き方（zenz-v2 系は 読み→文脈、v3 系は 文脈→読み）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    V2,
    V3,
}

/// 文字単位の GPT-2（京都大学の ku-nlp/gpt2-medium-japanese-char など、CC BY-SA 4.0）。次の語の予測で、
/// 左の文章のあとに候補の表記が続く確率を出す（engine/predict.rs）。zenz と同じ形のモデルなので、同じ計算で読む。
/// 長さ len のトークン列を lim 以下にするために、頭から切る数。step が 0 なら 1 つずつずらし、
/// そうでなければ step の倍数で切る（残るのは lim − step + 1 から lim）。
fn window_cut(len: usize, lim: usize, step: usize) -> usize {
    if len <= lim {
        return 0;
    }
    let over = len - lim;
    if step == 0 {
        over
    } else {
        over.div_ceil(step) * step
    }
}

/// 計算した左の文章：トークン・キーと値・次のトークンの対数確率。
type Prompt = (Vec<u32>, Kv, Vec<f32>);

pub struct CharGpt {
    tok: Tokenizer,
    model: Gpt2,
    bos: u32,
    /// 前に計算した左の文章（トークン）と、そのキーと値・次のトークンの対数確率。1 語を打つあいだ左の文章は
    /// 変わらないので、同じなら計算し直さない
    cache: Mutex<Option<Prompt>>,
}

impl CharGpt {
    pub fn parse(safetensors: &[u8], config_json: &str, vocab_json: &str, merges: &str) -> Result<CharGpt> {
        let tok = Tokenizer::parse(vocab_json, merges)?;
        let bos = *tok.vocab.get("<s>").context("語彙に <s> がありません")?;
        Ok(CharGpt { tok, model: Gpt2::parse(safetensors, config_json)?, bos, cache: Mutex::new(None) })
    }

    /// 置き場所（scripts/get_chargpt.sh が作る）から読む。
    pub fn open(dir: &Path) -> Result<CharGpt> {
        let read = |f: &str| {
            std::fs::read_to_string(dir.join(f)).with_context(|| format!("{} が読めません", dir.join(f).display()))
        };
        let st = std::fs::read(dir.join("model.safetensors"))
            .with_context(|| format!("{} に model.safetensors がありません", dir.display()))?;
        CharGpt::parse(&st, &read("config.json")?, &read("vocab.json")?, &read("merges.txt")?)
    }

    pub fn set_threads(&mut self, n: usize) {
        self.model.threads = n.max(1);
    }

    /// <s> 左の文章 のトークン列（左の文章は、位置の数の半分のトークンまで、後ろから）。
    /// step が 0 でなければ、長すぎるときは頭を step トークンずつまとめて切る（残るのは lim − step から lim トークン）。
    /// 左の文章に字が足されていくあいだ切る所が変わらないので、前の計算を使い回せる。
    fn prompt_ids(&self, left: &str, step: usize) -> Vec<u32> {
        let mut ids = self.tok.encode(&left.replace(' ', "\u{3000}"));
        let lim = self.model.max_pos / 2;
        ids.drain(..window_cut(ids.len(), lim, step));
        let mut pid = vec![self.bos];
        pid.extend(ids);
        pid
    }

    /// 左の文章の次のトークンの対数確率（語彙の数だけ）を choose に渡して点をつける候補を選ばせ、
    /// その候補ごとの log P(候補 | <s> 左の文章) を返す（左の文章の計算は 1 回だけ）。空の候補は 0。
    /// step は左の文章が長すぎるときの切り方（prompt_ids）。
    pub fn score_chosen(
        &self,
        left: &str,
        step: usize,
        choose: impl FnOnce(&[f32]) -> Vec<String>,
    ) -> (Vec<String>, Vec<f64>) {
        let pid = self.prompt_ids(left, step);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        match cache.as_mut() {
            Some(c) if c.0 == pid => {}
            // 前の左の文章に字が足されただけなら、足された分だけ計算する（左の文章を打ち足していくとき）
            Some(c) if pid.len() > c.0.len() && pid.starts_with(&c.0) => {
                let add = &pid[c.0.len()..];
                c.2 = self.model.extend(&mut c.1, add);
                c.0 = pid.clone();
            }
            _ => {
                let (kv, first) = self.model.prefix(&pid);
                *cache = Some((pid.clone(), kv, first));
            }
        }
        let (_, kv, first) = cache.as_mut().unwrap();
        let first: &[f32] = first;
        let cands = choose(first);
        let keep: Vec<usize> = (0..cands.len()).filter(|&i| !cands[i].is_empty()).collect();
        let seqs: Vec<Vec<u32>> = keep
            .iter()
            .map(|&i| {
                let mut v = pid.clone();
                v.extend(self.tok.encode(&cands[i].replace(' ', "\u{3000}")));
                v
            })
            .collect();
        let lps = if seqs.is_empty() { Vec::new() } else { self.model.score_after(kv, first, &seqs, pid.len()) };
        kv.truncate(pid.len(), self.model.d);
        let mut out = vec![0.0; cands.len()];
        for (i, v) in keep.into_iter().zip(lps) {
            out[i] = v;
        }
        (cands, out)
    }

    /// 表記の最初のトークン（空なら None）。
    pub fn first_token(&self, s: &str) -> Option<u32> {
        self.tok.encode(&s.replace(' ', "\u{3000}")).first().copied()
    }

    /// 候補ごとの log P(候補 | <s> 左の文章)（自然対数）。空白は全角の空白にする（モデルの学習に半角の空白がないので）。
    /// 空の候補は 0。
    pub fn score(&self, left: &str, cands: &[String]) -> Vec<f64> {
        let fix = |s: &str| s.replace(' ', "\u{3000}");
        let pid = self.prompt_ids(left, 0);
        let keep: Vec<usize> = (0..cands.len()).filter(|&i| !cands[i].is_empty()).collect();
        if keep.is_empty() {
            return vec![0.0; cands.len()];
        }
        let seqs: Vec<Vec<u32>> = keep
            .iter()
            .map(|&i| {
                let mut v = pid.clone();
                v.extend(self.tok.encode(&fix(&cands[i])));
                v
            })
            .collect();
        let lps = self.model.score_seqs(&seqs, pid.len());
        let mut out = vec![0.0; cands.len()];
        for (i, v) in keep.into_iter().zip(lps) {
            out[i] = v;
        }
        out
    }
}

pub struct Zenz {
    tok: Tokenizer,
    model: Gpt2,
    pub format: Format,
}

/// ひらがなをカタカナに（zenz の入力はカタカナ）。
fn katakana(s: &str) -> String {
    s.chars()
        .map(|c| if ('ぁ'..='ゖ').contains(&c) { char::from_u32(c as u32 + 0x60).unwrap_or(c) } else { c })
        .collect()
}

impl Zenz {
    /// model.safetensors・config.json・vocab.json・merges.txt から作る。format は zenz.json の "format"（"v2" か "v3"）。
    pub fn parse(
        safetensors: &[u8],
        config_json: &str,
        vocab_json: &str,
        merges: &str,
        format: Format,
    ) -> Result<Zenz> {
        Ok(Zenz { tok: Tokenizer::parse(vocab_json, merges)?, model: Gpt2::parse(safetensors, config_json)?, format })
    }

    /// 置き場所（scripts/get_zenz.sh が作る）から読む。
    pub fn open(dir: &Path) -> Result<Zenz> {
        let read = |f: &str| {
            std::fs::read_to_string(dir.join(f)).with_context(|| format!("{} が読めません", dir.join(f).display()))
        };
        let format = match std::fs::read_to_string(dir.join("zenz.json")) {
            Ok(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).context("zenz.json が読めません")?;
                parse_format(v["format"].as_str().unwrap_or("v2"))?
            }
            Err(_) => Format::V2,
        };
        let st = std::fs::read(dir.join("model.safetensors"))
            .with_context(|| format!("{} に model.safetensors がありません", dir.display()))?;
        Zenz::parse(&st, &read("config.json")?, &read("vocab.json")?, &read("merges.txt")?, format)
    }

    pub fn set_threads(&mut self, n: usize) {
        self.model.threads = n.max(1);
    }

    fn prompt(&self, reading: &str, left: &str) -> String {
        let k = katakana(reading);
        match (self.format, left.is_empty()) {
            (_, true) => format!("\u{EE00}{k}\u{EE01}"),
            (Format::V2, false) => format!("\u{EE00}{k}\u{EE02}{left}\u{EE01}"),
            (Format::V3, false) => format!("\u{EE02}{left}\u{EE00}{k}\u{EE01}"),
        }
    }

    /// 候補ごとの log P(候補 + </s> | 読み, 左の文脈)。left は使う分だけ切ったもの（空なら文脈なし）。
    pub fn score(&self, reading: &str, left: &str, cands: &[String]) -> Vec<f64> {
        if cands.is_empty() {
            return Vec::new();
        }
        let p = self.prompt(reading, left);
        let pid = self.tok.encode(&p);
        let seqs: Vec<Vec<u32>> = cands
            .iter()
            .map(|c| {
                let mut v = self.tok.encode(&format!("{p}{c}"));
                v.push(self.tok.eos);
                v
            })
            .collect();
        // 全部の候補で同じ前の部分（ふつうは読みと文脈のトークン。境目でまとまったトークンは候補の側に入れる）
        let mut n = pid.len();
        for s in &seqs {
            n = n.min(s.iter().zip(&pid).take_while(|(a, b)| a == b).count());
        }
        let n = n.max(1).min(seqs.iter().map(|s| s.len() - 1).min().unwrap_or(1));
        self.model.score_seqs(&seqs, n)
    }

    /// zenz に読みから文を書かせる（ビーム探索で beams 個のビーム。値の高い順に need 個まで（0 なら beams 個）。
    /// 同じ文は 1 つにする）。長さは読みの字数 + 8 トークンまで。
    pub fn generate(&self, reading: &str, left: &str, beams: usize, need: usize) -> Vec<String> {
        let pid = self.tok.encode(&self.prompt(reading, left));
        let max_new = reading.chars().count() + 8;
        let mut out: Vec<String> = Vec::new();
        for (ids, _) in self.model.beam(&pid, beams, need, max_new, self.tok.eos) {
            let t = self.tok.decode(&ids);
            if !t.is_empty() && !out.contains(&t) {
                out.push(t);
            }
        }
        out
    }
}

pub fn parse_format(s: &str) -> Result<Format> {
    match s {
        "v2" => Ok(Format::V2),
        "v3" => Ok(Format::V3),
        _ => bail!("zenz の書き方 {s} は知りません（v2 か v3）"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 乱数で作った小さな GPT-2（d=8、2 層、語彙 12）。
    fn tiny() -> Gpt2 {
        let mut seed = 1u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.8
                })
                .collect()
        };
        let (d, v, p) = (8, 12, 64);
        let mut st: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("transformer.wte.weight".into(), vec![v, d], rnd(v * d)),
            ("transformer.wpe.weight".into(), vec![p, d], rnd(p * d)),
            ("transformer.ln_f.weight".into(), vec![d], vec![1.0; d]),
            ("transformer.ln_f.bias".into(), vec![d], rnd(d)),
        ];
        for l in 0..2 {
            let q = format!("transformer.h.{l}.");
            for (name, shape) in [
                ("ln_1.weight", vec![d]),
                ("ln_1.bias", vec![d]),
                ("attn.c_attn.weight", vec![d, 3 * d]),
                ("attn.c_attn.bias", vec![3 * d]),
                ("attn.c_proj.weight", vec![d, d]),
                ("attn.c_proj.bias", vec![d]),
                ("ln_2.weight", vec![d]),
                ("ln_2.bias", vec![d]),
                ("mlp.c_fc.weight", vec![d, 4 * d]),
                ("mlp.c_fc.bias", vec![4 * d]),
                ("mlp.c_proj.weight", vec![4 * d, d]),
                ("mlp.c_proj.bias", vec![d]),
            ] {
                let n = shape.iter().product();
                st.push((format!("{q}{name}"), shape, rnd(n)));
            }
        }
        // safetensors（F32）に書く
        let mut head = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (k, shape, v) in &st {
            let s = data.len();
            for x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            head.insert(
                k.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [s, data.len()]}),
            );
        }
        let h = serde_json::to_vec(&head).unwrap();
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(&h);
        b.extend_from_slice(&data);
        let cfg = r#"{"n_embd": 8, "n_head": 2, "n_layer": 2, "n_positions": 64, "activation_function": "gelu_new"}"#;
        let mut m = Gpt2::parse(&b, cfg).unwrap();
        m.threads = 1;
        m
    }

    /// 1 つずつ順に計算した log P。
    fn plain(m: &Gpt2, s: &[u32], n: usize) -> f64 {
        let mut kv = m.empty_kv();
        let depth: Vec<usize> = (0..s.len() - 1).collect();
        let vis: Vec<Vec<usize>> = (0..s.len() - 1).map(|r| (0..=r).collect()).collect();
        let rows: Vec<usize> = (0..s.len() - 1).collect();
        let lp = m.forward(&s[..s.len() - 1], &depth, &vis, 0, &mut kv, &rows);
        (n..s.len()).map(|j| lp[j - 1][s[j] as usize] as f64).sum()
    }

    #[test]
    fn extend_matches_prefix() {
        let m = tiny();
        let all = [1u32, 4, 7, 2, 9, 3];
        let (_, f_all) = m.prefix(&all);
        let (mut kv, _) = m.prefix(&all[..3]);
        let f_ext = m.extend(&mut kv, &all[3..]);
        assert_eq!(kv.len, all.len());
        for (a, b) in f_all.iter().zip(&f_ext) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
        // 候補に点をつけたあと切り戻せば、もう一度同じ点がつく
        let seqs = vec![[&all[..], &[5, 2]].concat(), [&all[..], &[8, 6, 2]].concat()];
        let a = m.score_after(&mut kv, &f_ext, &seqs, all.len());
        kv.truncate(all.len(), m.d);
        let b = m.score_after(&mut kv, &f_ext, &seqs, all.len());
        assert_eq!(a, b);
        for (s, v) in seqs.iter().zip(&a) {
            let p = plain(&m, s, all.len());
            assert!((p - v).abs() < 1e-4, "{p} {v}");
        }
    }

    #[test]
    fn window_cut_is_stable() {
        assert_eq!(window_cut(512, 512, 128), 0);
        assert_eq!(window_cut(513, 512, 128), 128);
        assert_eq!(window_cut(640, 512, 128), 128);
        assert_eq!(window_cut(641, 512, 128), 256);
        assert_eq!(window_cut(600, 512, 0), 88);
        let mut prev = 0;
        for len in 513..2000 {
            let c = window_cut(len, 512, 128);
            let kept = len - c;
            assert!((385..=512).contains(&kept), "{len} {kept}");
            assert!(c >= prev && c.is_multiple_of(128));
            prev = c;
        }
    }

    #[test]
    fn tree_matches_plain() {
        let m = tiny();
        let seqs =
            vec![vec![1, 2, 3, 4, 5, 2], vec![1, 2, 3, 4, 6, 7, 2], vec![1, 2, 3, 8, 2], vec![1, 2, 3, 4, 5, 9, 2]];
        let t = m.score_seqs(&seqs, 3);
        for (s, v) in seqs.iter().zip(&t) {
            let p = plain(&m, s, 3);
            assert!((p - v).abs() < 1e-4, "{p} {v}");
        }
    }

    #[test]
    fn beam_scores_match_plain() {
        let m = tiny();
        let prompt = [1u32, 4, 7];
        // 乱数のモデルなので、どのトークンを </s> にしても確かめる（書き終わるものが出る組で、中身も確かめる）
        let mut finished = 0;
        for eos in 0..12u32 {
            let out = m.beam(&prompt, 3, 0, 20, eos);
            assert!(out.len() <= 3);
            assert!(out.windows(2).all(|w| w[0].1 >= w[1].1));
            for (toks, v) in &out {
                assert!(!toks.contains(&eos));
                let mut s = prompt.to_vec();
                s.extend(toks);
                s.push(eos);
                let p = plain(&m, &s, prompt.len());
                assert!((p - v).abs() < 1e-4, "{p} {v}");
                finished += !toks.is_empty() as usize;
            }
            // 上位 1 つ・2 つだけ要るときに早く止めても、上位は同じ
            for need in [1, 2] {
                let early = m.beam(&prompt, 3, need, 20, eos);
                assert_eq!(early.len(), out.len().min(need));
                for (e, o) in early.iter().zip(&out) {
                    assert_eq!(e.0, o.0);
                }
            }
            // ビーム 1 つなら、毎回いちばん確率の高いトークン（</s> が出たら終わり）
            if let Some((toks, _)) = m.beam(&prompt, 1, 0, 20, eos).first() {
                let mut s = prompt.to_vec();
                for &t in toks.iter().chain([&eos]) {
                    let mut kv = m.empty_kv();
                    let depth: Vec<usize> = (0..s.len()).collect();
                    let vis: Vec<Vec<usize>> = (0..s.len()).map(|r| (0..=r).collect()).collect();
                    let lp = m.forward(&s, &depth, &vis, 0, &mut kv, &[s.len() - 1]).pop().unwrap();
                    assert_eq!(top_k(&lp, 1)[0].1, t);
                    s.push(t);
                }
            }
        }
        assert!(finished > 0);
    }

    #[test]
    fn decode_inverts_encode() {
        // 256 バイトすべてのトークンと、「あ」の 3 バイトをまとめたトークン
        let b2u = bytes_to_unicode();
        let mut vocab = serde_json::Map::new();
        for (k, name) in ["[UNK]", "[PAD]", "<s>", "</s>"].iter().enumerate() {
            vocab.insert(name.to_string(), k.into());
        }
        for (b, c) in b2u.iter().enumerate() {
            vocab.insert(c.to_string(), (4 + b).into());
        }
        let a: Vec<String> = "あ".bytes().map(|b| b2u[b as usize].to_string()).collect();
        vocab.insert(format!("{}{}", a[0], a[1]), 260.into());
        vocab.insert(a.concat(), 261.into());
        let merges = format!("#version: 0.2\n{} {}\n{}{} {}\n", a[0], a[1], a[0], a[1], a[2]);
        let tk = Tokenizer::parse(&serde_json::Value::Object(vocab).to_string(), &merges).unwrap();
        let ids = tk.encode("あい、漢字");
        assert_eq!(ids[0], 261);
        assert_eq!(tk.decode(&ids), "あい、漢字");
        // 特別なトークンは落とす
        let mut with_eos = ids.clone();
        with_eos.push(tk.eos);
        assert_eq!(tk.decode(&with_eos), "あい、漢字");
    }

    #[test]
    fn bf16_matches_f32() {
        // bf16 のまま持った重みの掛け算は、f32 に広げた重みの掛け算とビットまで同じ
        let (t, mm, n) = (5, 21, 35);
        let x: Vec<f32> = (0..t * mm).map(|i| (i as f32 * 0.37).sin()).collect();
        let wb: Vec<u16> = (0..mm * n).map(|i| ((i as f32 * 0.11).cos().to_bits() >> 16) as u16).collect();
        let wf: Vec<f32> = wb.iter().map(|&v| v.f32()).collect();
        for (tr, th) in [(false, 1), (true, 3)] {
            let (mut y1, mut y2) = (vec![0.0; t * n], vec![0.0; t * n]);
            matmul(&x, t, &Packed::F32(Pack::new(&wf, mm, n, tr)), None, &mut y1, th);
            matmul(&x, t, &Packed::Bf16(Pack::new(&wb, mm, n, tr)), None, &mut y2, th);
            assert!(y1.iter().zip(&y2).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn matmul_matches_naive() {
        let (t, mm, n) = (7, 13, 37);
        let x: Vec<f32> = (0..t * mm).map(|i| (i as f32 * 0.37).sin()).collect();
        let w: Vec<f32> = (0..mm * n).map(|i| (i as f32 * 0.11).cos()).collect();
        let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let mut y = vec![0.0; t * n];
        for th in [1, 3] {
            matmul(&x, t, &Packed::new(&w, mm, n), Some(&b), &mut y, th);
            for r in 0..t {
                for c in 0..n {
                    let e: f32 = b[c] + (0..mm).map(|i| x[r * mm + i] * w[i * n + c]).sum::<f32>();
                    assert!((e - y[r * n + c]).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn katakana_and_pretokens() {
        assert_eq!(katakana("きしゃ、ー1"), "キシャ、ー1");
        assert_eq!(
            Tokenizer::pre("\u{EE00}キシャ\u{EE01}記者 です。"),
            vec!["\u{EE00}", "キシャ", "\u{EE01}", "記者", " です", "。"]
        );
    }
}
