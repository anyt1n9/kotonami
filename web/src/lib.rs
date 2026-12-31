//! kotonami のブラウザ版：エンジンを WebAssembly にして、ページ（www/app.js）から JSON の命令で使う。
//!
//! 形態素解析（Sudachi）は大きすぎるので入れない。学ぶのは、確定した変換の結果（区切り・表記・品詞）と、
//! 貼り付けた・選んだ自分の文章（辞書を表記から引いて語と読みに分ける。reverse.rs）から。
//! 文脈（話題・文書に既出）は、この段落で確定した語から作る。打った文章も学習も、ブラウザの外には出ない。
//!
//! ページとのやりとり（wasm32 の関数。文字は UTF-8）：
//! - `kn_alloc(len) -> ptr`：len バイトの置き場を作る（中身は 0）。ページが書き込んで、次の関数に渡す
//! - `kn_put(kind, ptr, len) -> len`：データを渡す（0 = id.def、1 = 辞書、2 = つながりのコスト（i16 の並び）、3 = 基礎の記録、
//!   4 = 文字の言語モデル、5〜8 = zenz の重み（safetensors）・config.json・vocab.json・merges.txt）。
//!   辞書の 3 つ、zenz の 4 つがそろったところで組み立てる。置き場はここで引き取る。答え（JSON）の長さを返す
//! - `kn_call(ptr, len) -> len`：JSON の命令 {"cmd": …} を実行し、答え（JSON）の長さを返す。命令の置き場は引き取る
//! - `kn_result() -> ptr`：直前の答えの置き場

use std::cell::RefCell;
use std::collections::HashSet;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::base::BaseModel;
use kotonami_engine::charlm::CharLm;
use kotonami_engine::dictionary::{SurfaceIndex, SystemDictionary};
use kotonami_engine::engine::{Candidate, Context, Converter, InputPred, Params, Segment};
use kotonami_engine::reverse::Reader;
use kotonami_engine::romaji::{leftover, split_pending, to_kana};
use kotonami_engine::text::has_kanji;
use kotonami_engine::user_model::{prev_marker, tokens_of, Confirmed, Typed, UserModel, BOS, NUM};
use kotonami_engine::zenz::{Format, Zenz};
use serde_json::{json, Value};

/// 変換で返す候補の数（ページは 9 つずつ見せる）。
const N_CANDS: usize = 27;
/// 予測変換で返す数。
const N_PRED: usize = 6;
/// 一度に学ばせる文章の大きさの上限（バイト。ページが行の切れ目で分けて渡す）。
const MAX_TEXT: usize = 4 << 20;

/// 確定した 1 区切り（候補から選んだもの）。
#[derive(Clone)]
struct Seg {
    reading: String,
    surface: String,
    cls: kotonami_engine::analyze::Cls,
    kanji: Option<String>,
    /// 右の品詞 ID（次の語の予測で、つながりを見る）
    rid: u16,
}

/// この段落で確定した 1 回分（変換して確定した文字列）。
struct Chunk {
    text: String,
    /// 取り消したときに入力に戻す読み
    reading: String,
    segs: Vec<Seg>,
    /// 話題の手がかり（語の芯）
    keys: Vec<String>,
    learned: bool,
    /// 学んだ「打った文章」（取り消して学び直すときに、同じものに入れる）
    route: Option<Typed>,
}

#[derive(Default)]
struct State {
    id_def: Option<String>,
    dict: Option<String>,
    conn: Option<Vec<i16>>,
    sys: Option<SystemDictionary>,
    base: Option<BaseModel>,
    /// 文字の言語モデル（文全体を選び直す。基礎の記録を使う設定のときだけ使う）
    lm: Option<CharLm>,
    /// zenz（文の候補に点をつける。基礎の記録を使う設定で、use_zenz のときだけ使う）
    zenz: Option<Zenz>,
    /// zenz を組み立てる前の 4 つ（重み・config.json・vocab.json・merges.txt）
    zenz_parts: (Option<Vec<u8>>, Option<String>, Option<String>, Option<String>),
    user: UserModel,
    /// この段落で学ぶ前の学習（段落の中の確定を取り消すときに、ここから学び直す）
    snap: Option<UserModel>,
    params: Params,
    learn: bool,
    use_base: bool,
    use_zenz: bool,
    para: Vec<Chunk>,
    /// 直前の変換の結果（確定するときに番号で選ぶ）
    last: Vec<Segment>,
    /// 直前の予測の結果
    last_pred: Vec<InputPred>,
    /// 前回の保存から学習が変わったか
    dirty: bool,
    /// 辞書を表記から引く索引（はじめて文章から学ぶときに作る）
    index: Option<SurfaceIndex>,
    /// 最後に文章から学ぶ前の学習（その読み込みを取り消すときに戻す）
    text_snap: Option<UserModel>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State { learn: true, use_base: true, use_zenz: true, ..Default::default() });
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn kn_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()) as *mut u8
}

/// kn_alloc で作った置き場を引き取る。
///
/// # Safety
/// ptr・len は kn_alloc が返したもの・渡した長さで、まだ引き取っていないこと。
unsafe fn take(ptr: *mut u8, len: usize) -> Vec<u8> {
    Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)).into_vec()
}

/// # Safety
/// ptr・len は kn_alloc が返したもの・渡した長さ。
#[no_mangle]
pub unsafe extern "C" fn kn_put(kind: u32, ptr: *mut u8, len: usize) -> usize {
    let bytes = take(ptr, len);
    let out = STATE.with_borrow_mut(|st| st.put(kind, bytes)).unwrap_or_else(|e| json!({"error": format!("{e:#}")}));
    set_result(&out)
}

/// # Safety
/// ptr・len は kn_alloc が返したもの・渡した長さ。
#[no_mangle]
pub unsafe extern "C" fn kn_call(ptr: *mut u8, len: usize) -> usize {
    let bytes = take(ptr, len);
    let out = match serde_json::from_slice::<Value>(&bytes) {
        Ok(cmd) => STATE.with_borrow_mut(|st| st.call(&cmd)).unwrap_or_else(|e| json!({"error": format!("{e:#}")})),
        Err(e) => json!({"error": format!("命令が JSON ではありません：{e}")}),
    };
    set_result(&out)
}

#[no_mangle]
pub extern "C" fn kn_result() -> *const u8 {
    RESULT.with_borrow(|r| r.as_ptr())
}

fn set_result(v: &Value) -> usize {
    RESULT.with_borrow_mut(|r| {
        *r = serde_json::to_vec(v).unwrap_or_default();
        r.len()
    })
}

/// 打っている途中の見せ方：最後の n は、まだ「な行」になるかもしれないので n のまま見せる（kan → かn）。
pub fn display_kana(raw: &str) -> String {
    let full = to_kana(raw);
    if let Some(head) = raw.strip_suffix(['n', 'ｎ']) {
        let h = to_kana(head);
        if format!("{h}ん") == full {
            return format!("{h}n");
        }
    }
    full
}

/// 区切りの候補から、ひらがなを選んだときの「漢字で書いた形」（一番上の漢字の候補）。
fn kanji_of(seg: &Segment) -> Option<String> {
    seg.candidates.iter().find(|c| has_kanji(&c.surface)).map(|c| c.surface.clone())
}

/// 理由を、ページに出す言葉にする（文の頭・数字の印を言葉に）。
fn why_text(why: &str) -> String {
    why.replace(&format!("「{BOS}」のあと"), "文の頭").replace(&format!("「{NUM}」のあと"), "数のあと")
}

fn cand_json(c: &Candidate) -> Value {
    json!({"s": c.surface, "why": why_text(&c.why)})
}

impl State {
    fn put(&mut self, kind: u32, bytes: Vec<u8>) -> Result<Value> {
        let text = |b: Vec<u8>| String::from_utf8(b).context("UTF-8 ではありません");
        match kind {
            0 => self.id_def = Some(text(bytes)?),
            1 => self.dict = Some(text(bytes)?),
            2 => {
                if !bytes.len().is_multiple_of(2) {
                    bail!("つながりのコストの大きさが奇数です");
                }
                self.conn = Some(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect());
            }
            3 => {
                let t = text(bytes)?;
                self.base = Some(BaseModel::parse(&t)?);
                let s = self.base.as_ref().unwrap().sizes();
                return Ok(json!({"base": {
                    "readings": s.readings, "pairs": s.pairs, "triples": s.triples,
                    "topic_keys": s.topic_keys, "topic_pairs": s.topic_pairs, "emb_words": s.emb_words
                }}));
            }
            4 => {
                let lm = CharLm::parse(&bytes)?;
                let sizes = lm.sizes();
                self.lm = Some(lm);
                return Ok(json!({"lm": {"sizes": sizes}}));
            }
            5 => self.zenz_parts.0 = Some(bytes),
            6 => self.zenz_parts.1 = Some(text(bytes)?),
            7 => self.zenz_parts.2 = Some(text(bytes)?),
            8 => self.zenz_parts.3 = Some(text(bytes)?),
            _ => bail!("知らないデータの種類です：{kind}"),
        }
        if let (Some(_), Some(_), Some(_), Some(_)) = &self.zenz_parts {
            let (st, cfg, vocab, merges) = std::mem::take(&mut self.zenz_parts);
            let (st, cfg, vocab, merges) = (st.unwrap(), cfg.unwrap(), vocab.unwrap(), merges.unwrap());
            self.zenz = Some(Zenz::parse(&st, &cfg, &vocab, &merges, Format::V2)?);
            return Ok(json!({"zenz": true}));
        }
        if self.id_def.is_some() && self.dict.is_some() && self.conn.is_some() {
            let (id_def, dict, conn) =
                (self.id_def.take().unwrap(), self.dict.take().unwrap(), self.conn.take().unwrap());
            self.sys = Some(SystemDictionary::from_parts(&id_def, &[dict], conn)?);
            return Ok(json!({"dict": true}));
        }
        Ok(json!({}))
    }

    fn sys(&self) -> Result<&SystemDictionary> {
        self.sys.as_ref().context("辞書がまだ読み込まれていません")
    }

    fn para_text(&self) -> String {
        self.para.iter().map(|c| c.text.as_str()).collect()
    }

    /// この段落で確定した語から、文脈（話題の手がかりと、その位置）を作る。
    fn context(&self) -> Context {
        self.context_with(None)
    }

    /// context に、まだ段落に足していない確定（表記と語の芯）を足したもの。
    fn context_with(&self, extra: Option<(&str, &[String])>) -> Context {
        let chunks = self.para.iter().map(|c| (c.text.as_str(), c.keys.as_slice())).chain(extra);
        let n: i64 = chunks.clone().map(|(t, _)| t.chars().count() as i64).sum();
        let from = n - self.params.context_chars as i64;
        let mut keys = Vec::new();
        let mut pos = 0i64;
        let mut text = String::new();
        for (t, ks) in chunks {
            pos += t.chars().count() as i64;
            text.push_str(t);
            if pos > from {
                keys.extend(ks.iter().map(|k| (k.clone(), pos)));
            }
        }
        Context::from_keys(&keys, n).with_text(&text, self.params.context_chars)
    }

    fn converter(&self) -> Result<Converter<'_>> {
        // 学ばない設定でも、覚えたものは変換に使う
        let (base, lm) = if self.use_base { (self.base.as_ref(), self.lm.as_ref()) } else { (None, None) };
        let zenz = self.zenz.as_ref().filter(|_| self.use_base && self.use_zenz);
        Ok(Converter::new(self.sys()?, Some(&self.user), self.params.clone())
            .with_base(base)
            .with_lm(lm)
            .with_zenz(zenz))
    }

    /// 確定した区切りを、この段落に足す（学ぶ設定なら学ぶ）。
    fn push(&mut self, text: String, reading: String, segs: Vec<Seg>) -> Result<()> {
        let conf: Vec<Confirmed> = segs
            .iter()
            .map(|s| Confirmed { reading: &s.reading, surface: &s.surface, cls: s.cls, kanji: s.kanji.as_deref() })
            .collect();
        let keys: Vec<String> = {
            let mut seen = HashSet::new();
            tokens_of(&conf)
                .into_iter()
                .filter(|t| t.content)
                .filter_map(|t| t.key)
                .filter(|k| seen.insert(k.clone()))
                .collect()
        };
        let learned = self.learn && !segs.is_empty();
        let mut route = None;
        if learned {
            if self.snap.is_none() {
                self.snap = Some(self.user.clone());
            }
            // 入れる「打った文章」を、この確定までの段落の文脈で選ぶ
            route = {
                let ctx = self.context_with(Some((&text, &keys)));
                self.converter()?.route_typed(Some(&ctx))
            };
            if let Some(r) = route {
                self.user.route_typed(r);
            }
            let sys = self.sys.as_ref().context("辞書がまだ読み込まれていません")?;
            self.user.learn_segments(&conf, sys);
            self.dirty = true;
        }
        drop(conf);
        self.para.push(Chunk { text, reading, segs, keys, learned, route });
        Ok(())
    }

    /// 段落を閉じる：この段落の話題の手がかりを、話題の記録に入れる。
    fn close_para(&mut self) {
        let keys: Vec<String> = self.para.iter().filter(|c| c.learned).flat_map(|c| c.keys.iter().cloned()).collect();
        if !keys.is_empty() {
            self.user.learn_keys(keys);
            self.dirty = true;
        }
        self.para.clear();
        self.snap = None;
    }

    /// 段落の最後の確定を取り消す（学んでいたら、学ぶ前に戻す）。
    fn undo(&mut self) -> Result<Value> {
        let Some(c) = self.para.pop() else {
            return Ok(json!({"none": true}));
        };
        if c.learned {
            let snap = self.snap.as_ref().context("段落の始めの学習がありません")?;
            self.user = snap.clone();
            let sys = self.sys.as_ref().context("辞書がまだ読み込まれていません")?;
            for p in self.para.iter().filter(|p| p.learned) {
                if let Some(r) = p.route {
                    self.user.route_typed(r);
                }
                let conf: Vec<Confirmed> = p
                    .segs
                    .iter()
                    .map(|s| Confirmed {
                        reading: &s.reading,
                        surface: &s.surface,
                        cls: s.cls,
                        kanji: s.kanji.as_deref(),
                    })
                    .collect();
                self.user.learn_segments(&conf, sys);
            }
            self.dirty = true;
        }
        Ok(json!({"text": c.text, "reading": c.reading}))
    }

    /// 学習を差し替えたあと：この段落の確定は、もう取り消しても学習を戻さない。
    fn forget_para_learning(&mut self) {
        for c in self.para.iter_mut() {
            c.learned = false;
        }
        self.snap = None;
        self.dirty = true;
    }

    fn call(&mut self, cmd: &Value) -> Result<Value> {
        let name = cmd["cmd"].as_str().context("cmd がありません")?;
        let s = |k: &str| cmd[k].as_str().unwrap_or("");
        Ok(match name {
            "kana" => {
                let raw = s("raw");
                let kana = to_kana(raw);
                json!({"show": display_kana(raw), "kana": kana, "bad": leftover(&kana)})
            }
            "convert" => {
                let reading = to_kana(s("raw"));
                if let Some(bad) = leftover(&reading) {
                    return Ok(json!({"bad": bad, "kana": reading}));
                }
                let ctx = self.context();
                let prev = prev_marker(&self.para_text());
                let segs = self.converter()?.convert(&reading, Some(&ctx), N_CANDS, prev);
                let out: Vec<Value> = segs
                    .iter()
                    .map(|g| json!({"r": g.reading, "cands": g.candidates.iter().map(cand_json).collect::<Vec<_>>()}))
                    .collect();
                self.last = segs;
                json!({"segs": out})
            }
            "predict" => {
                // 打った字（最後の打ちかけのローマ字もそのまま：kyounotenkiwah）から、この段落の文章に続く語を出す
                let Some((kana, pend)) = split_pending(s("raw")) else {
                    self.last_pred.clear();
                    return Ok(json!({"preds": []}));
                };
                if kana.is_empty() && pend.is_empty() {
                    self.last_pred.clear();
                    return Ok(json!({"preds": []}));
                }
                let ctx = self.context();
                let left = self.para_text();
                let rid = match self.para.last() {
                    None => Some(0),
                    Some(c) => c.segs.last().map(|g| g.rid),
                };
                self.last_pred = self.converter()?.predict_input(&left, &kana, &pend, rid, Some(&ctx), N_PRED);
                let out: Vec<Value> = self
                    .last_pred
                    .iter()
                    .map(|p| json!({"s": p.surface, "r": p.reading, "why": why_text(&p.word.why)}))
                    .collect();
                json!({"preds": out})
            }
            "confirm" => {
                // picks：区切りごとに選んだ候補の番号（直前の convert の結果）
                let picks: Vec<usize> = cmd["picks"]
                    .as_array()
                    .context("picks がありません")?
                    .iter()
                    .map(|v| v.as_u64().map(|x| x as usize).context("picks は数の並びです"))
                    .collect::<Result<_>>()?;
                if picks.len() != self.last.len() {
                    bail!("区切りの数が合いません（{} / {}）", picks.len(), self.last.len());
                }
                let mut segs = Vec::new();
                for (g, &k) in self.last.iter().zip(&picks) {
                    let c = g.candidates.get(k).context("候補の番号が範囲の外です")?;
                    segs.push(Seg {
                        reading: g.reading.clone(),
                        surface: c.surface.clone(),
                        cls: c.cls,
                        kanji: kanji_of(g),
                        rid: c.rid,
                    });
                }
                let text: String = segs.iter().map(|g| g.surface.as_str()).collect();
                let reading: String = segs.iter().map(|g| g.reading.as_str()).collect();
                self.last.clear();
                self.push(text.clone(), reading, segs)?;
                json!({"text": text})
            }
            "confirm_pred" => {
                let i = cmd["i"].as_u64().context("i がありません")? as usize;
                let p = self.last_pred.get(i).cloned().context("予測の番号が範囲の外です")?;
                // 前の部分の区切り（変換の 1 位）と、予測した語
                let mut segs: Vec<Seg> = p
                    .head
                    .iter()
                    .filter_map(|g| {
                        let c = g.candidates.first()?;
                        Some(Seg {
                            reading: g.reading.clone(),
                            surface: c.surface.clone(),
                            cls: c.cls,
                            kanji: kanji_of(g),
                            rid: c.rid,
                        })
                    })
                    .collect();
                let w = &p.word;
                segs.push(Seg { reading: p.word_reading.clone(), surface: w.surface.clone(), cls: w.cls, kanji: None, rid: w.rid });
                self.last_pred.clear();
                self.push(p.surface.clone(), p.reading.clone(), segs)?;
                json!({"text": p.surface})
            }
            "confirm_text" => {
                // 変換しないで確定する文字（ひらがなのまま・空白など）。学ばない
                let text = s("text").to_string();
                self.push(text.clone(), text.clone(), Vec::new())?;
                json!({"text": text})
            }
            "learn_text" => {
                // 自分の文章から学ぶ。begin：1 回の読み込みの始め（取り消すときは、ここまで戻す）。
                // doc：1 つの文書（ファイル・貼り付けた文章）の始め。その名前。learn_end までに学んだものを、この文書の記録にする
                let text = s("text");
                if text.len() > MAX_TEXT {
                    bail!("一度に渡す文章が大きすぎます");
                }
                if cmd["begin"].as_bool().unwrap_or(false) {
                    self.user.end_doc();
                    self.forget_para_learning();
                    self.text_snap = Some(self.user.clone());
                }
                if let Some(doc) = cmd["doc"].as_str() {
                    self.user.end_doc();
                    self.user.start_doc(doc);
                }
                let sys = self.sys.as_ref().context("辞書がまだ読み込まれていません")?;
                let index = self.index.get_or_insert_with(|| sys.surface_index());
                let n = Reader::new(sys, index, self.base.as_ref()).learn_text(&mut self.user, text);
                self.dirty = true;
                json!({"sentences": n})
            }
            "learn_end" => {
                // 読み込みの終わり。このあと打って学ぶものは「打った文章」に入る
                self.user.end_doc();
                json!({"stats": self.user.stats()})
            }
            "unlearn_text" => {
                self.user = self.text_snap.take().context("取り消せる読み込みがありません")?;
                self.user.end_doc();
                self.forget_para_learning();
                json!({"stats": self.user.stats()})
            }
            "undo" => self.undo()?,
            "newpara" => {
                self.close_para();
                json!({})
            }
            "set" => {
                if let Some(b) = cmd["learn"].as_bool() {
                    self.learn = b;
                }
                if let Some(b) = cmd["base"].as_bool() {
                    self.use_base = b;
                }
                if let Some(b) = cmd["zenz"].as_bool() {
                    self.use_zenz = b;
                }
                json!({"learn": self.learn, "base": self.use_base, "has_base": self.base.is_some(),
                       "zenz": self.use_zenz, "has_zenz": self.zenz.is_some()})
            }
            "export" => {
                self.dirty = false;
                let bytes = self.user.to_json()?;
                json!({"model": String::from_utf8(bytes)?})
            }
            "import" => {
                let m = UserModel::from_json(s("model").as_bytes()).context("学習のファイルとして読めません")?;
                self.user = m;
                self.text_snap = None;
                self.forget_para_learning();
                self.dirty = false;
                json!({"stats": self.user.stats()})
            }
            "forget" => {
                let w = s("surface").trim();
                if w.is_empty() {
                    bail!("消す語がありません");
                }
                let n = self.user.forget(w);
                for m in [self.snap.as_mut(), self.text_snap.as_mut()].into_iter().flatten() {
                    m.forget(w);
                }
                self.dirty = true;
                json!({"removed": n})
            }
            "reset" => {
                self.user = UserModel::new();
                self.text_snap = None;
                self.forget_para_learning();
                json!({"stats": self.user.stats()})
            }
            "words" => {
                let limit = cmd["limit"].as_u64().unwrap_or(100) as usize;
                json!({"words": self.user.learned_words(s("query"), limit)})
            }
            "stats" => json!({
                "stats": self.user.stats(), "dirty": self.dirty, "para": self.para.len(),
                "text_undo": self.text_snap.is_some()
            }),
            _ => bail!("知らない命令です：{name}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display() {
        assert_eq!(display_kana("kan"), "かn");
        assert_eq!(display_kana("kann"), "かん");
        assert_eq!(display_kana("kannn"), "かんn");
        assert_eq!(display_kana("kana"), "かな");
        assert_eq!(display_kana("n"), "n");
        assert_eq!(display_kana("kasaq"), "かさq");
        assert_eq!(why_text("頻度 1・「<BOS>」のあと 2"), "頻度 1・文の頭 2");
    }
}
