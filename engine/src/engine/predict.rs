//! 次の語の予測：左の文章を見て、打ちかけの読み（h のようなローマ字 1 字からでも）で始まる語を出す。
//!
//! 候補は、打った読み（と、打ちかけのローマ字のあとに来うるかな：h なら は・ひ・ふ・へ・ほ）で始まる辞書の語。
//! 並べる値（自然対数の単位）：
//!   pred_lm_w × log P(表記 | 左の文章)          文字の言語モデル（今の文の頭から）
//! − pred_cost_w × 辞書のコスト / temp            その読みでその表記がどれだけ出やすいか（晴 より 晴れ）
//! − pred_conn_w × 直前の語とのつながりのコスト / temp
//! + pred_freq_w × log(1 + 基礎の記録でのその表記の回数)
//! + pred_len_w × 打った読みより長い字数
//! + pred_user_w × 話題の近さ × log(1 + あなたがその読みでその表記を選んだ回数)
//! + 話題・文書内の繰り返し（変換と同じ強さ）
//!
//! 文字の GPT-2 があれば（ku-nlp/gpt2-medium-japanese-char）、文字の言語モデルの代わりに
//! pred_gpt_w × log P_GPT(表記 | 左の文章) を使う（文字の言語モデルは pred_gpt_lm の強さで残す）。
//! 全部の候補には点をつけられないので、まず左の文章の次の 1 字の確率（1 回の計算で全部の字の分が出る）と、
//! 2 字目からの文字の言語モデルの確率で GPT-2 の点を見積もり、上位 pred_gpt_cands 個にだけ点をつける。

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::LN_10;
use std::rc::Rc;

use super::{Candidate, Context, Converter, Scorer, Segment};
use crate::analyze::Cls;
use crate::charlm::{self, CharLm};
use crate::romaji::pending_starts;
use crate::text::{last_chars, word_key};

/// 予測の候補 1 つと、並べるのに使う値。
#[derive(Clone, Debug)]
pub struct NextCand {
    pub surface: String,
    pub reading: String,
    pub lid: u16,
    pub rid: u16,
    pub cls: Cls,
    /// log10 P(表記 | 左の文章)
    pub lp: f64,
    /// 辞書のコスト
    pub cost: f64,
    /// 直前の語とのつながりのコスト（直前の語がわからなければ 0）
    pub conn: f64,
    /// 基礎の記録でのその表記の回数
    pub freq: u32,
    /// 打った読みより長い字数
    pub extra: usize,
    /// あなたがその読みでその表記を選んだ回数
    pub user: u32,
    /// 話題と文書内の繰り返しの分（変換と同じ強さを掛けたもの）
    pub ctx: f64,
    /// GPT-2 の、表記の最初のトークンの log P（自然対数。GPT-2 がなければ None）
    pub g1: Option<f64>,
    /// GPT-2 の log P(表記 | 左の文章)（自然対数。点をつけなかった候補は None）
    pub gpt: Option<f64>,
    /// 並べる値（大きいほど上）
    pub value: f64,
}

/// 打っている字全体からの予測 1 つ（predict_input）。
#[derive(Clone, Debug)]
pub struct InputPred {
    /// 前の部分の変換 + 語
    pub surface: String,
    /// 打った読みに、語の読みの残りを足したもの
    pub reading: String,
    /// 前の部分の区切り（それぞれ 1 位の候補がその表記。前の部分がなければ空）
    pub head: Vec<Segment>,
    /// 語（surface は語だけ）と、その読み
    pub word: Candidate,
    pub word_reading: String,
    /// 並べる値（大きいほど上）
    pub value: f64,
}

/// 左の文章の、今の文の頭からの字を言語モデルに読ませた、直前の文字。
fn lm_hist(lm: &CharLm, left: &str) -> Vec<u32> {
    let sent = left.rsplit(['。', '！', '？', '!', '?', '\n']).next().unwrap_or("");
    lm.extend(&[charlm::BOS], sent.trim_start_matches([' ', '\u{3000}'])).0
}

impl<'a> Converter<'a> {
    /// 次の語の予測。left は左の文章（確定した文と、変換した打ちかけの前の部分）、kana は打った読み、
    /// pending は最後の打ちかけのローマ字（なければ ""）、prev_rid は直前の語の右の品詞 ID（わからなければ None）。
    /// 文字の言語モデルがなければ、ふつうの予測（predict_full）にする。
    pub fn predict_next(
        &self,
        left: &str,
        kana: &str,
        pending: &str,
        prev_rid: Option<u16>,
        ctx: Option<&Context>,
        n: usize,
    ) -> Vec<(Candidate, String)> {
        let mut cands = self.next_cands(left, kana, pending, prev_rid, ctx, n);
        if cands.is_empty() && self.lm.is_none() && pending.is_empty() {
            return self.predict_full(kana, ctx, n, super::MID);
        }
        cands.truncate(n);
        cands
            .into_iter()
            .map(|c| {
                let why = format!("予測 {:.1}", c.value);
                (Candidate { surface: c.surface, score: -c.value, rid: c.rid, cls: c.cls, why }, c.reading)
            })
            .collect()
    }

    /// 打っている字全体からの予測。kana は変換前の読み、pending は最後の打ちかけのローマ字。
    /// 予測する語が読みのどこから始まるかは決まらないので、いくつかの分け方を比べる：
    /// - 打ちかけのローマ字があれば、語はそこから始まる（きょうのてんきは + h）か、読みの頭から始まる（かん + j）
    /// - なければ、読み全体が語の頭（かんしょ）か、最後の 1 字・2 字から始まる（きょうのてんきは + は）
    ///
    /// 語の前の部分は（zenz を使わずに）変換して左の文章につなげ、その部分の言語モデルの確率と、分けたことの分
    /// （pred_split）を、語の値に足して比べる。返す表記は「前の部分の変換 + 語」、読みは打った読みに語の残りを足したもの。
    pub fn predict_input(
        &self,
        left: &str,
        kana: &str,
        pending: &str,
        prev_rid: Option<u16>,
        ctx: Option<&Context>,
        n: usize,
    ) -> Vec<InputPred> {
        let Some(lm) = self.lm else {
            return self
                .predict_next(left, kana, pending, prev_rid, ctx, n)
                .into_iter()
                .map(|(c, r)| InputPred {
                    surface: c.surface.clone(),
                    reading: r.clone(),
                    head: Vec::new(),
                    value: -c.score,
                    word: c,
                    word_reading: r,
                })
                .collect();
        };
        let p = &self.params;
        let chars: Vec<char> = kana.chars().collect();
        let len = chars.len();
        // 語の読みの字数（読みの後ろから）
        let mut tails: Vec<usize> = if pending.is_empty() { vec![len, 1, 2] } else { vec![0, len] };
        tails.retain(|&t| t <= len && (t == 0 || t == len || !"ゃゅょぁぃぅぇぉゎっんー".contains(chars[len - t])));
        tails.dedup();
        let mut fast = self.params.clone();
        fast.use_zenz = false;
        let quick = Converter { params: fast, ..*self };
        let mut all: Vec<InputPred> = Vec::new();
        for &t in &tails {
            let head: String = chars[..len - t].iter().collect();
            let word: String = chars[len - t..].iter().collect();
            if word.is_empty() && pending.is_empty() {
                continue;
            }
            let (head_segs, head_text, rid, head_v) = if head.is_empty() {
                (Vec::new(), String::new(), prev_rid, 0.0)
            } else {
                let segs = quick.convert(&head, ctx, 1, crate::user_model::prev_marker(left));
                let text: String = segs.iter().map(|s| s.surface.as_str()).collect();
                let rid = segs.last().and_then(|s| s.candidates.first()).map(|c| c.rid);
                // 前の部分の確率（語の値と同じ言語モデルで）と、分けたことの分
                let v = match self.gpt.filter(|_| p.pred_gpt_w != 0.0 && p.pred_gpt_cands > 0) {
                    Some(g) => p.pred_gpt_w * g.score(left, std::slice::from_ref(&text))[0],
                    None => p.pred_lm_w * LN_10 * lm.extend(&lm_hist(lm, left), &text).1,
                };
                (segs, text, rid, v - p.pred_split)
            };
            let left2 = format!("{left}{head_text}");
            for c in self.next_cands(&left2, &word, pending, rid, ctx, n).into_iter().take(n) {
                let value = c.value + head_v;
                let why = format!("予測 {value:.1}");
                all.push(InputPred {
                    surface: format!("{head_text}{}", c.surface),
                    reading: format!("{head}{}", c.reading),
                    head: head_segs.clone(),
                    word: Candidate { surface: c.surface, score: -value, rid: c.rid, cls: c.cls, why },
                    word_reading: c.reading,
                    value,
                });
            }
        }
        all.sort_by(|a, b| b.value.partial_cmp(&a.value).unwrap().then_with(|| a.surface.cmp(&b.surface)));
        let mut seen = std::collections::HashSet::new();
        all.into_iter().filter(|x| seen.insert(x.surface.clone())).take(n).collect()
    }

    /// 予測の候補を、値の大きい順に返す（表記ごとに 1 つ）。上から need 個（GPT-2 を使うときは、
    /// GPT-2 で点をつけた pred_gpt_cands 個と合わせて need 個）は、すべての候補を見たときと同じ。
    ///
    /// 候補は多い（h だけなら 10 万ほど）ので、表記の確率はその最初の字の確率を超えないことを使って、上限の高い順に
    /// 見ていき、残りの上限が上から need 番目の値より下になったところで止める。
    pub fn next_cands(
        &self,
        left: &str,
        kana: &str,
        pending: &str,
        prev_rid: Option<u16>,
        ctx: Option<&Context>,
        need: usize,
    ) -> Vec<NextCand> {
        let Some(lm) = self.lm else {
            return Vec::new();
        };
        let p = &self.params;
        let mut sc = Scorer::new(self, ctx);
        let starts: Vec<String> = if pending.is_empty() {
            vec![String::new()]
        } else {
            pending_starts(pending)
        };
        let typed = kana.chars().count();
        let mut readings: BTreeSet<String> = BTreeSet::new();
        for s in &starts {
            let prefix = format!("{kana}{s}");
            if prefix.is_empty() {
                continue;
            }
            let extra = p.pred_max_extra.saturating_sub(s.chars().count());
            readings.extend(self.sys.readings_with_prefix(&prefix, extra).map(str::to_string));
            if let Some(user) = sc.user {
                let lim = prefix.chars().count() + extra;
                readings.extend(
                    user.uni
                        .keys()
                        .chain(user.words.keys())
                        .filter(|r| r.starts_with(&prefix) && r.chars().count() <= lim)
                        .cloned(),
                );
            }
        }
        let hist = lm_hist(lm, left);
        let gpt = self.gpt.filter(|_| p.pred_gpt_w != 0.0 && p.pred_gpt_cands > 0);
        // 1 回目：言語モデル以外の分（cheap）と、最初の字の確率を、すべての候補で（表記はまだ作らない）
        struct Pre {
            r: u32,
            e: u32,
            conn: f64,
            freq: u32,
            user: u32,
            cx: f64,
            cheap: f64,
            lp1: f64,
            t1: Option<u32>,
        }
        let mut ents_of: Vec<(&str, Rc<Vec<super::Ent<'_>>>)> = Vec::new();
        let mut pres: Vec<Pre> = Vec::new();
        let mut c1_cache: HashMap<char, (f64, Option<u32>)> = HashMap::new();
        for r in &readings {
            let ents = sc.all_entries(r);
            if ents.is_empty() {
                continue;
            }
            let used = sc.user.map(|u| u.surfaces(r)).unwrap_or_default();
            let extra = r.chars().count().saturating_sub(typed);
            for (ei, e) in ents.iter().enumerate() {
                let s = e.surface.as_ref();
                if s == r.as_str() || matches!(self.sys.major[e.lid as usize].as_str(), "助詞" | "助動詞") {
                    continue;
                }
                let Some(c1) = s.chars().next() else { continue };
                let conn = prev_rid.map_or(0.0, |rid| self.link(rid, e.lid) as f64);
                let freq = if p.pred_freq_w != 0.0 { self.base.map_or(0, |b| b.surface_count(s)) } else { 0 };
                let user = if used.is_empty() { 0 } else { used.get(s).copied().unwrap_or(0) };
                // 話題の近さと回数（文書を分けていれば、文書ごとの近さで重みづけたもの）
                let (gate, un) = if user == 0 { (0.0, 0.0) } else { sc.surface_gate(r, s).unwrap_or((0.0, 0.0)) };
                let mut cx = 0.0;
                if let (Some(c), Some(k)) = (sc.ctx, word_key(s)) {
                    cx = p.w_topic * sc.topic(k)
                        + p.w_base_topic * sc.base_topic(k)
                        + p.w_cache * c.weights.get(k).copied().unwrap_or(0.0) / p.temp;
                }
                let cheap = -p.pred_cost_w * e.cost / p.temp - p.pred_conn_w * conn / p.temp
                    + p.pred_freq_w * (freq as f64).ln_1p()
                    + p.pred_len_w * extra as f64
                    + p.pred_user_w * gate * un.ln_1p()
                    + cx;
                let (lp1, t1) = *c1_cache.entry(c1).or_insert_with(|| {
                    let mut b = [0u8; 4];
                    let cs: &str = c1.encode_utf8(&mut b);
                    (lm.extend(&hist, cs).1, gpt.and_then(|g| g.first_token(cs)))
                });
                pres.push(Pre { r: ents_of.len() as u32, e: ei as u32, conn, freq, user, cx, cheap, lp1, t1 });
            }
            ents_of.push((r.as_str(), ents));
        }
        let make = |x: &Pre, lp: f64, g1: Option<f64>, value: f64| -> NextCand {
            let (r, ents) = &ents_of[x.r as usize];
            let e = &ents[x.e as usize];
            NextCand {
                surface: e.surface.to_string(),
                reading: r.to_string(),
                lid: e.lid,
                rid: e.rid,
                cls: self.sys.cls[e.lid as usize],
                lp,
                cost: e.cost,
                conn: x.conn,
                freq: x.freq,
                extra: r.chars().count().saturating_sub(typed),
                user: x.user,
                ctx: x.cx,
                g1,
                gpt: None,
                value,
            }
        };
        let surface_of = |x: &Pre| -> &str { ents_of[x.r as usize].1[x.e as usize].surface.as_ref() };
        // 2 回目：上限の高い順に、表記の確率を計算する。first は GPT-2 の、左の文章の次のトークンの対数確率
        let order = |first: Option<&[f32]>, need: usize| -> Vec<NextCand> {
            let g1_of = |x: &Pre| first.map(|f| x.t1.map_or(-30.0, |t| f.get(t as usize).copied().unwrap_or(-30.0) as f64));
            let mut bound: Vec<(f64, usize)> = pres
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let b = match g1_of(x) {
                        Some(g1) => x.cheap + p.pred_gpt_lm * LN_10 * x.lp1 + p.pred_gpt_w * g1,
                        None => x.cheap + p.pred_lm_w * LN_10 * x.lp1,
                    };
                    (b, i)
                })
                .collect();
            bound.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            let mut best: HashMap<&str, (f64, usize, f64)> = HashMap::new();
            let mut lp_cache: HashMap<&str, f64> = HashMap::new();
            for (k, &(b, i)) in bound.iter().enumerate() {
                if k % 64 == 0 && best.len() >= need {
                    let mut vs: Vec<f64> = best.values().map(|v| v.0).collect();
                    let nth = vs.len() - need;
                    let (_, kth, _) = vs.select_nth_unstable_by(nth, |a, b| a.partial_cmp(b).unwrap());
                    if b < *kth {
                        break;
                    }
                }
                let x = &pres[i];
                let s = surface_of(x);
                let lp = *lp_cache.entry(s).or_insert_with(|| lm.extend(&hist, s).1);
                let value = x.cheap
                    + match g1_of(x) {
                        Some(g1) => p.pred_gpt_lm * LN_10 * lp + p.pred_gpt_w * (g1 + LN_10 * (lp - x.lp1)),
                        None => p.pred_lm_w * LN_10 * lp,
                    };
                // 同じ表記は値の大きいほう（同じ値なら先に見たほう）
                if best.get(s).is_some_and(|v| v.0 >= value) {
                    continue;
                }
                best.insert(s, (value, i, lp));
            }
            let mut out: Vec<NextCand> =
                best.into_values().map(|(v, i, lp)| make(&pres[i], lp, g1_of(&pres[i]), v)).collect();
            out.sort_by(|a, b| b.value.partial_cmp(&a.value).unwrap().then_with(|| a.surface.cmp(&b.surface)));
            out
        };
        let Some(g) = gpt else {
            let mut out = order(None, need);
            out.truncate(need);
            return out;
        };
        // GPT-2：最初のトークンは GPT-2、2 字目からは文字の言語モデルで見積もり、上位 pred_gpt_cands 個に点をつける
        let k = p.pred_gpt_cands;
        let mut out: Vec<NextCand> = Vec::new();
        let gleft = if p.pred_gpt_ctx > 0 { last_chars(left, p.pred_gpt_ctx) } else { left };
        let (_, lps) = g.score_chosen(gleft, p.pred_gpt_step, |first| {
            out = order(Some(first), need.max(k));
            out.iter().take(k).map(|c| c.surface.clone()).collect()
        });
        for (c, lpg) in out.iter_mut().zip(lps) {
            let lp1 = c1s_first(lm, &hist, &c.surface);
            // 見積もりを本当の点に替える
            c.value += p.pred_gpt_w * (lpg - c.g1.unwrap() - LN_10 * (c.lp - lp1));
            c.gpt = Some(lpg);
        }
        // 点をつけたものを上に（見積もりだけのものは、その下に見積もりの順で）
        out.sort_by(|a, b| {
            b.gpt
                .is_some()
                .cmp(&a.gpt.is_some())
                .then(b.value.partial_cmp(&a.value).unwrap())
                .then_with(|| a.surface.cmp(&b.surface))
        });
        out.truncate(need.max(k));
        out
    }
}

/// 表記の最初の字の、文字の言語モデルの確率（log10）。
fn c1s_first(lm: &CharLm, hist: &[u32], s: &str) -> f64 {
    s.chars().next().map_or(0.0, |c| lm.extend(hist, &c.to_string()).1)
}
