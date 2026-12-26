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
        Ok(Tokenizer { vocab, ranks, b2u: bytes_to_unicode(), eos })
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

/// 16 列ずつ詰め直した重み（[列の塊][行][16]。端は 0 で埋める）。掛け算の内側が連続した読みになる。
struct Packed {
    m: usize,
    n: usize,
    data: Vec<f32>,
}

impl Packed {
    fn new(w: &[f32], m: usize, n: usize) -> Packed {
        let tiles = n.div_ceil(NB);
        let mut data = vec![0.0; tiles * m * NB];
        for tc in 0..tiles {
            for i in 0..m {
                for k in 0..NB.min(n - tc * NB) {
                    data[(tc * m + i) * NB + k] = w[i * n + tc * NB + k];
                }
            }
        }
        Packed { m, n, data }
    }
}

#[inline(always)]
fn kernel<const R: usize, const FMA: bool>(x: &[f32], m: usize, r0: usize, wt: &[f32], acc: &mut [[f32; NB]; R]) {
    let xs: [&[f32]; R] = std::array::from_fn(|r| &x[(r0 + r) * m..(r0 + r + 1) * m]);
    for (i, w) in wt.chunks_exact(NB).enumerate() {
        let w: &[f32; NB] = w.try_into().unwrap();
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
fn tiles<const FMA: bool>(x: &[f32], t: usize, w: &Packed, b: Option<&[f32]>, y: &mut [f32], tc0: usize, tc1: usize) {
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
                    kernel::<$R, FMA>(x, m, r0, wt, &mut acc);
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
unsafe fn tiles_avx2(x: &[f32], t: usize, w: &Packed, b: Option<&[f32]>, y: &mut [f32], tc0: usize, tc1: usize) {
    tiles::<true>(x, t, w, b, y, tc0, tc1)
}

fn tiles_best(x: &[f32], t: usize, w: &Packed, b: Option<&[f32]>, y: &mut [f32], tc0: usize, tc1: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: 上で CPU が AVX2 と FMA を持つことを確かめた
            return unsafe { tiles_avx2(x, t, w, b, y, tc0, tc1) };
        }
    }
    tiles::<false>(x, t, w, b, y, tc0, tc1)
}

/// y[t×n] = b + x[t×m] · w[m×n]。大きいときは列の塊を threads 個に分けて並べる（ブラウザ版は 1 つ）。
fn matmul(x: &[f32], t: usize, w: &Packed, b: Option<&[f32]>, y: &mut [f32], threads: usize) {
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

/// safetensors の中の重みの 1 つ（値はファイルの中のまま。使うときに f32 にする。メモリを 2 重に使わないように）。
struct Raw<'a> {
    bf16: bool,
    bytes: &'a [u8],
}

impl Raw<'_> {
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
        let wte = t.remove("transformer.wte.weight").context("重みに wte がありません")?.to_f32();
        let mut take = |k: &str, len: usize| -> Result<Vec<f32>> {
            let v = t.remove(k).with_context(|| format!("重みに {k} がありません"))?.to_f32();
            if v.len() != len {
                bail!("{k} の大きさが違います");
            }
            Ok(v)
        };
        let vocab = wte.len() / d;
        let mut wt = vec![0.0; wte.len()];
        for v in 0..vocab {
            for i in 0..d {
                wt[i * vocab + v] = wte[v * d + i];
            }
        }
        let head = Packed::new(&wt, d, vocab);
        let wpe = take("transformer.wpe.weight", max_pos * d)?;
        let mut layers = Vec::new();
        for l in 0..nl {
            let p = format!("transformer.h.{l}.");
            let mut w = |name: &str, m: usize, n: usize| -> Result<Packed> {
                Ok(Packed::new(&take(&format!("{p}{name}"), m * n)?, m, n))
            };
            let attn_w = w("attn.c_attn.weight", d, 3 * d)?;
            let proj_w = w("attn.c_proj.weight", d, d)?;
            let fc_w = w("mlp.c_fc.weight", d, 4 * d)?;
            let fc2_w = w("mlp.c_proj.weight", 4 * d, d)?;
            layers.push(Layer {
                ln1: (take(&format!("{p}ln_1.weight"), d)?, take(&format!("{p}ln_1.bias"), d)?),
                attn_w,
                attn_b: take(&format!("{p}attn.c_attn.bias"), 3 * d)?,
                proj_w,
                proj_b: take(&format!("{p}attn.c_proj.bias"), d)?,
                ln2: (take(&format!("{p}ln_2.weight"), d)?, take(&format!("{p}ln_2.bias"), d)?),
                fc_w,
                fc_b: take(&format!("{p}mlp.c_fc.bias"), 4 * d)?,
                fc2_w,
                fc2_b: take(&format!("{p}mlp.c_proj.bias"), d)?,
            });
        }
        let lnf = (take("transformer.ln_f.weight", d)?, take("transformer.ln_f.bias", d)?);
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

    /// 木の形の前向き計算。トークン r は past のすべてと、新しいトークンのうち vis[r]（自分と先祖）を見る。
    /// 位置は past.len + depth[r]。past に新しいキーと値を足し、rows で選んだトークンの次のトークンの
    /// 対数確率（行 × 語彙）を返す。
    fn forward(
        &self,
        ids: &[u32],
        depth: &[usize],
        vis: &[Vec<usize>],
        past: &mut Kv,
        rows: &[usize],
    ) -> Vec<Vec<f32>> {
        let d = self.d;
        let t = ids.len();
        let p0 = past.len;
        let mut h = vec![0.0f32; t * d];
        for (r, &id) in ids.iter().enumerate() {
            let e = &self.wte[id as usize * d..(id as usize + 1) * d];
            let pos = (p0 + depth[r]).min(self.max_pos - 1);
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
                idx.extend(0..p0);
                idx.extend(vis[r].iter().map(|j| p0 + j));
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
        let mut kv = self.empty_kv();
        let pre = &seqs[0][..n];
        let depth: Vec<usize> = (0..n).collect();
        let vis: Vec<Vec<usize>> = (0..n).map(|r| (0..=r).collect()).collect();
        let first = self.forward(pre, &depth, &vis, &mut kv, &[n - 1]).pop().unwrap_or_default();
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
        let lps = if ids.is_empty() { Vec::new() } else { self.forward(&ids, &depth, &vis, &mut kv, &rows) };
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
}

// ---------------- zenz ----------------

/// 入力の書き方（zenz-v2 系は 読み→文脈、v3 系は 文脈→読み）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    V2,
    V3,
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
        let lp = m.forward(&s[..s.len() - 1], &depth, &vis, &mut kv, &rows);
        (n..s.len()).map(|j| lp[j - 1][s[j] as usize] as f64).sum()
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
