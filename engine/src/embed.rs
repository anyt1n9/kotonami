//! 語のベクトル：同じ段落によく一緒に出る語どうしを近くに置いた、語の芯ごとの短いベクトル。
//!
//! 話題の組（base.rs の n・k・c）は、2 つの語が同じ段落に出た回数そのものなので、
//! まれな語（歯石）と、一緒に出たことのない語（歯医者）の組は測れない。
//! ベクトルにすると、歯石が歯・歯肉と、歯医者が歯・歯科と近いので、歯石と歯医者も近くなる。
//!
//! 作り方（基礎を作るときに 1 度だけ。kotonami-base）：
//! 1. 話題と同じ段落ごとの語の芯から、min_df 以上の段落に出た語どうしが同じ段落に出た数を数える（min_pair 回以上を残す）
//! 2. 正の PMI（log( 両方の段落の数 × 段落の数 / (語の段落の数 × 相手の段落の数^0.75 を和で揃えたもの) ) の正の分）の表にする
//! 3. 表を乱択 SVD で dim 次元に縮め、U √Σ を語のベクトルにする（長さ 1 に揃える）
//! 4. out_df 以上の段落に出た語だけを、1 次元 1 バイト（−127〜127）にして残す
//!
//! 使うとき（engine.rs）は、整数の内積を長さの積で割って近さ（cos）にする。Python の試作（ime/）と同じ数になるように。

use std::collections::HashMap;

/// 語のベクトルの作り方。
#[derive(Clone, Copy, Debug)]
pub struct EmbOpts {
    /// ベクトルの次元（0 なら作らない）
    pub dim: usize,
    /// 表に入れる語：これ以上の段落に出た語
    pub min_df: u32,
    /// 表に入れる組：これ以上の段落で一緒に出た組
    pub min_pair: u32,
    /// 残す語：これ以上の段落に出た語
    pub out_df: u32,
}

impl Default for EmbOpts {
    fn default() -> EmbOpts {
        EmbOpts { dim: 32, min_df: 10, min_pair: 3, out_df: 30 }
    }
}

/// 作った語のベクトル（語の芯の順）。
#[derive(Default)]
pub struct EmbTable {
    pub dim: usize,
    pub rows: Vec<(String, Vec<i8>)>,
}

/// 決まった種から出す乱数（xorshift64*）。結果がいつも同じになるように。
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// 疎な表（行ごとに (列, 値)）。
struct Csr {
    n: usize,
    ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
}

impl Csr {
    /// self × d（d は n 行 l 列、行の順に並べたもの）
    fn mul(&self, d: &[f64], l: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.n * l];
        for i in 0..self.n {
            let o = &mut out[i * l..(i + 1) * l];
            for k in self.ptr[i]..self.ptr[i + 1] {
                let (j, v) = (self.col[k] as usize, self.val[k]);
                for (x, y) in o.iter_mut().zip(&d[j * l..(j + 1) * l]) {
                    *x += v * y;
                }
            }
        }
        out
    }

    /// self の転置 × d
    fn mul_t(&self, d: &[f64], l: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.n * l];
        for i in 0..self.n {
            let di = &d[i * l..(i + 1) * l];
            for k in self.ptr[i]..self.ptr[i + 1] {
                let (j, v) = (self.col[k] as usize, self.val[k]);
                for (x, y) in out[j * l..(j + 1) * l].iter_mut().zip(di) {
                    *x += v * y;
                }
            }
        }
        out
    }
}

/// n 行 l 列の列を、修正グラム・シュミット法で互いに直交する長さ 1 の列にする。
fn orth(a: &mut [f64], n: usize, l: usize) {
    for c in 0..l {
        for p in 0..c {
            let dot: f64 = (0..n).map(|i| a[i * l + c] * a[i * l + p]).sum();
            for i in 0..n {
                a[i * l + c] -= dot * a[i * l + p];
            }
        }
        let norm = (0..n).map(|i| a[i * l + c] * a[i * l + c]).sum::<f64>().sqrt();
        if norm > 1e-300 {
            for i in 0..n {
                a[i * l + c] /= norm;
            }
        }
    }
}

/// 対称な l × l の行列の固有値と固有ベクトル（ヤコビ法）。固有ベクトルは v の列。
fn jacobi(mut a: Vec<f64>, l: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; l * l];
    for i in 0..l {
        v[i * l + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..l)
            .flat_map(|i| (0..l).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * l + j].powi(2))
            .sum();
        let diag: f64 = (0..l).map(|i| a[i * l + i].powi(2)).sum();
        if off <= 1e-24 * diag.max(1e-300) {
            break;
        }
        for p in 0..l {
            for q in p + 1..l {
                let apq = a[p * l + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * l + q] - a[p * l + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..l {
                    let (akp, akq) = (a[k * l + p], a[k * l + q]);
                    a[k * l + p] = c * akp - s * akq;
                    a[k * l + q] = s * akp + c * akq;
                }
                for k in 0..l {
                    let (apk, aqk) = (a[p * l + k], a[q * l + k]);
                    a[p * l + k] = c * apk - s * aqk;
                    a[q * l + k] = s * apk + c * aqk;
                }
                for k in 0..l {
                    let (vkp, vkq) = (v[k * l + p], v[k * l + q]);
                    v[k * l + p] = c * vkp - s * vkq;
                    v[k * l + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..l).map(|i| a[i * l + i]).collect(), v)
}

/// 段落ごとの語の芯の番号の並び（strs[番号] が語の芯）から、語のベクトルを作る。
pub fn build(strs: &[&str], paras: &[&[u32]], opt: EmbOpts) -> EmbTable {
    if opt.dim == 0 || paras.is_empty() {
        return EmbTable::default();
    }
    let n_units = paras.len() as f64;
    let mut df = vec![0u32; strs.len()];
    for p in paras {
        for &i in p.iter() {
            df[i as usize] += 1;
        }
    }
    // 表に入れる語：段落の数の多い順（同じなら文字の順）に番号をふり直す
    let mut order: Vec<u32> = (0..strs.len() as u32).filter(|&i| df[i as usize] >= opt.min_df).collect();
    order.sort_by(|&x, &y| df[y as usize].cmp(&df[x as usize]).then_with(|| strs[x as usize].cmp(strs[y as usize])));
    let n = order.len();
    if n <= opt.dim {
        return EmbTable::default();
    }
    let mut new = vec![u32::MAX; strs.len()];
    for (k, &i) in order.iter().enumerate() {
        new[i as usize] = k as u32;
    }
    let paras: Vec<Vec<u32>> = paras
        .iter()
        .map(|p| {
            let mut q: Vec<u32> = p.iter().map(|&i| new[i as usize]).filter(|&i| i != u32::MAX).collect();
            q.sort_unstable();
            q.dedup();
            q
        })
        .collect();
    // 組を数える（i < j）。表が大きくならないように、i を batches 組に分けて数える
    let batches = 16u32;
    let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
    for b in 0..batches {
        let mut cnt: HashMap<u64, u32> = HashMap::new();
        for p in &paras {
            for (x, &i) in p.iter().enumerate() {
                if i % batches == b {
                    for &j in &p[x + 1..] {
                        *cnt.entry(((i as u64) << 32) | j as u64).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut kept: Vec<(u32, u32, u32)> =
            cnt.into_iter().filter(|x| x.1 >= opt.min_pair).map(|(k, c)| ((k >> 32) as u32, k as u32, c)).collect();
        kept.sort_unstable();
        pairs.extend(kept);
    }
    drop(paras);
    // 正の PMI の表（相手の語の段落の数は 0.75 乗して、和が同じになるように揃える）
    let dfn: Vec<f64> = order.iter().map(|&i| df[i as usize] as f64).collect();
    let sum_df: f64 = dfn.iter().sum();
    let ctx: Vec<f64> = dfn.iter().map(|d| d.powf(0.75)).collect();
    let sum_ctx: f64 = ctx.iter().sum();
    let ctx: Vec<f64> = ctx.iter().map(|c| c / sum_ctx * sum_df).collect();
    let mut entries: Vec<(u32, u32, f64)> = Vec::with_capacity(pairs.len() * 2);
    for &(i, j, c) in &pairs {
        let (iu, ju, c) = (i as usize, j as usize, c as f64);
        let a = (c * n_units / (dfn[iu] * ctx[ju])).ln();
        let b = (c * n_units / (dfn[ju] * ctx[iu])).ln();
        if a > 0.0 {
            entries.push((i, j, a));
        }
        if b > 0.0 {
            entries.push((j, i, b));
        }
    }
    drop(pairs);
    entries.sort_unstable_by_key(|x| (x.0, x.1));
    let mut m =
        Csr { n, ptr: vec![0; n + 1], col: Vec::with_capacity(entries.len()), val: Vec::with_capacity(entries.len()) };
    for &(i, j, v) in &entries {
        m.ptr[i as usize + 1] += 1;
        m.col.push(j);
        m.val.push(v);
    }
    for i in 0..n {
        m.ptr[i + 1] += m.ptr[i];
    }
    drop(entries);
    // 乱択 SVD（Halko ほか 2011）：Y = (A Aᵀ)^q A Ω の列を直交させた Q で B = Qᵀ A を作り、B Bᵀ の固有値から特異値を出す
    let (k, l, q) = (opt.dim, (opt.dim + 16).min(n), 4);
    let mut rng = Rng(0x6b6f_746f_6e61_6d69);
    let omega: Vec<f64> = (0..n * l).map(|_| rng.next()).collect();
    let mut y = m.mul(&omega, l);
    orth(&mut y, n, l);
    for _ in 0..q {
        let mut z = m.mul_t(&y, l);
        orth(&mut z, n, l);
        y = m.mul(&z, l);
        orth(&mut y, n, l);
    }
    // Bᵀ = Aᵀ Q（n × l）。C = B Bᵀ（l × l）
    let bt = m.mul_t(&y, l);
    let mut c = vec![0.0; l * l];
    for r in 0..n {
        let row = &bt[r * l..(r + 1) * l];
        for a in 0..l {
            for b in 0..l {
                c[a * l + b] += row[a] * row[b];
            }
        }
    }
    let (eig, w) = jacobi(c, l);
    let mut idx: Vec<usize> = (0..l).collect();
    idx.sort_by(|&a, &b| eig[b].partial_cmp(&eig[a]).unwrap());
    // U = Q W。語のベクトルは U √σ（σ = √固有値）
    let scale: Vec<f64> = idx[..k].iter().map(|&i| eig[i].max(0.0).sqrt().sqrt()).collect();
    let mut rows = Vec::new();
    for r in 0..n {
        let qr = &y[r * l..(r + 1) * l];
        let v: Vec<f64> =
            idx[..k].iter().zip(&scale).map(|(&e, s)| (0..l).map(|a| qr[a] * w[a * l + e]).sum::<f64>() * s).collect();
        let mx = v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        if dfn[r] < opt.out_df as f64 || mx <= 1e-12 {
            continue;
        }
        let qv: Vec<i8> = v.iter().map(|x| (x / mx * 127.0).round().clamp(-127.0, 127.0) as i8).collect();
        rows.push((strs[order[r] as usize].to_string(), qv));
    }
    rows.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    EmbTable { dim: k, rows }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// バイトの並びを base64（標準の文字、= で埋める）にする。
pub fn b64_encode(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for ch in b.chunks(3) {
        let x = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= ch.len() {
                s.push(B64[(x >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// base64 を読む（形が違えば None）。
pub fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let s = s.as_bytes();
    if !s.len().is_multiple_of(4) {
        return None;
    }
    let val = |c: u8| B64.iter().position(|&x| x == c).map(|v| v as u32);
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    for ch in s.chunks(4) {
        let pad = ch.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 {
            return None;
        }
        let mut x = 0u32;
        for &c in &ch[..4 - pad] {
            x = x << 6 | val(c)?;
        }
        x <<= 6 * pad as u32;
        let bytes = [(x >> 16) as u8, (x >> 8) as u8, x as u8];
        out.extend_from_slice(&bytes[..3 - pad]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        for n in 0..10 {
            let b: Vec<u8> = (0..n).map(|i| (i * 37 + 5) as u8).collect();
            assert_eq!(b64_decode(&b64_encode(&b)).unwrap(), b);
        }
        assert_eq!(b64_encode(b"ab"), "YWI=");
        assert!(b64_decode("YW=").is_none());
    }

    #[test]
    fn words_in_the_same_paragraphs_are_close() {
        // 2 つの話題（海の語と山の語）の段落。同じ話題の語は近く、違う話題の語は遠い
        let strs = ["海", "波", "砂浜", "山", "峠", "登山", "船", "雪"];
        let mut paras: Vec<Vec<u32>> = Vec::new();
        for i in 0..200u32 {
            let sea = [0u32, 1, 2, 6];
            let mountain = [3u32, 4, 5, 7];
            let t = if i % 2 == 0 { sea } else { mountain };
            // それぞれの段落に、その話題の語を 3 つ
            let skip = (i / 2 % 4) as usize;
            paras.push(t.iter().enumerate().filter(|&(k, _)| k != skip).map(|(_, &x)| x).collect());
        }
        let refs: Vec<&[u32]> = paras.iter().map(|p| p.as_slice()).collect();
        let t = build(&strs, &refs, EmbOpts { dim: 2, min_df: 1, min_pair: 1, out_df: 1 });
        assert_eq!(t.dim, 2);
        let get = |w: &str| t.rows.iter().find(|r| r.0 == w).map(|r| r.1.iter().map(|&x| x as f64).collect::<Vec<_>>());
        let cos = |a: &str, b: &str| {
            let (x, y) = (get(a).unwrap(), get(b).unwrap());
            let d: f64 = x.iter().zip(&y).map(|(p, q)| p * q).sum();
            d / (x.iter().map(|p| p * p).sum::<f64>().sqrt() * y.iter().map(|p| p * p).sum::<f64>().sqrt())
        };
        assert!(cos("海", "船") > cos("海", "峠"));
        assert!(cos("登山", "雪") > cos("登山", "波"));
    }
}
