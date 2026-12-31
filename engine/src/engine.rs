//! かな漢字変換のエンジン。2 段階で変換し、最後に文全体を選び直す。
//!
//! 1 段目：区切り方を決める
//!   読みのすべての区切り方と表記を並べた網（ラティス）を作り、語のコスト（辞書）＋つながりのコスト
//!   （品詞どうし）が最小の道を選ぶ（ビタビ法）。ここではあなたの記録は「辞書にない語」と
//!   「あなたがひらがなで書く語」を足すことと、よく使う内容語を少し上げることにだけ使う。
//!   基礎の記録からは、一般の文章でよく続く語の組（内容語どうし・内容語＋助詞＋内容語）を少し上げる
//!   （辞書の 1 語「古そう」より「雨が 降る｜そう」。SegLm）。
//! 2 段目：区切った語ごとに候補を並べ直す
//!   前後の語とのつながりを含めたコストから、その位置での候補の確率 P0 を出し、
//!   基礎の記録（一般の文章から学んだもの。base.rs）で少し直してから、あなたの記録で順に更新する。
//!   - 基礎（base）      : 多くの人の書き方。読みごとの頻度と、直前の語のあとの頻度。あなたの記録がない所だけ
//!   - 表記（notation）  : 同じ語をかなと漢字のどちらで書いてきたか（語の芯ごと。活用形・複合語をまたいで効く）
//!   - 個人の頻度（uni） : 読みごとに、あなたが選んできた表記（ベイズの更新。記録が少ないうちは辞書寄り）
//!   - 直前の語（bi）    : 「傘を」のあとの「さす」は「差す」、のように並びで選ぶ
//!   - 話題（topic）     : 文脈の語が、あなたの過去の文章でその候補と同じ段落に「偶然より出やすいか」
//!   - 文脈（基礎の話題）: 同じことを一般の文章で（熱帯魚の話なら 観賞、映画の話なら 鑑賞）。はじめて書く話題でも効く
//!   - 次の語（基礎）    : 候補のあとに次の区切りの語が一般の文章で出やすいか（奥 場所 より 置く 場所、医師 を より 意思 を 伝える）
//!   - 文書内の繰り返し（cache）: いま書いている文書にもう出た語を上げる
//!
//! 最後に：区切りごとの上位の候補の組み合わせから、文字の言語モデル（charlm.rs）で文として自然なものを選び、
//!   各区切りの 1 位にする（choose_sentence。1 位から変えるほど引く）。1 段目のいちばんの道の近くの別の区切り方でも
//!   同じように選び、辞書のコストの差を引いて比べる（区切り方の選び直し。resel_alts）。
//!   zenz（zenz.rs。かな漢字変換用に学習された小さな GPT-2）があれば、残った組み合わせの上位に
//!   log P(文 | 読み, 左の文脈) を足して選び直す（choose_zenz。Rust 版とブラウザ版だけ）。
//!   文字の GPT-2（with_gpt）もあれば、左の文章に続く文としての log P も足す（Rust 版だけ）。
//!
//! Python の試作（ime/engine.py）と同じ計算を同じ順で行うので、結果も同じになる
//! （予測変換で点が同じ候補の順だけは違うことがある。Python は読みの集合の順が実行ごとに変わる）。

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::f64::consts::LN_10;
use std::rc::Rc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::analyze::Cls;
#[cfg(feature = "sudachi")]
use crate::analyze::{Analyzer, Unit};
use crate::base::{BaseModel, Counts};
use crate::charlm::{self, CharLm};
use crate::dictionary::SystemDictionary;
#[cfg(feature = "sudachi")]
use crate::text::sentences;
use crate::text::{has_kanji, is_kanji_or_kata, last_chars, skeleton, stem, to_kata, word_key};
use crate::user_model::{
    Counts as UserCounts, DocPart, PairRef, SurfCls, SurfClsRef, Typed, UserModel, BOS, CMA, MID, NUM,
};
use crate::zenz::{CharGpt, Zenz};

pub mod predict;
pub use predict::{InputPred, NextCand};

/// 小数の合計。Python 3.12 からの sum() と同じ、誤差を補う足し方（Neumaier の方法）。
/// Python の試作と点数が最後の桁まで同じになるように、合計はすべてこれで足す。
fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = xs.into_iter();
    let Some(mut f) = it.next() else {
        return 0.0;
    };
    let mut c = 0.0;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// 既定の値は、自分の技術文書の一部で学習し、残りで確かめて 1 つずつ合わせたもの（tune・DESIGN.md）。
/// 基礎の記録と文脈にかかわる強さは、基礎を数えるのに使っていない一般の文章で合わせ直した（kotonami-tune --base-params。2026-12-25）。
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    /// コストと確率の換算（コスト = -temp × log 確率）
    pub temp: f64,
    /// 個人の頻度：辞書をどれだけ信じるか（大きいほど辞書寄り）
    pub alpha: f64,
    /// 直前の語：同上
    pub beta: f64,
    /// 表記（かなか漢字か）：同上
    pub gamma: f64,
    /// 表記：その読みでひらがなの語を書いた記録が少ないとき、ひらがなの候補を「漢字の語をかなで書いたもの」と見る強さ
    pub kana_eps: f64,
    /// 話題の強さ（文脈との関連の対数比に掛ける）
    pub w_topic: f64,
    /// 話題：記録の少ない候補を中立に寄せる強さ
    pub mu: f64,
    /// 文書内の繰り返しの強さ
    pub w_cache: f64,
    /// 1 つの読みで網に入れる候補の数（あなたが使った表記は必ず入れる）
    pub lattice_limit: usize,
    /// 自分の辞書に足した語のコスト
    pub user_word_cost: i32,
    /// 文脈として読む、カーソルの前の文字数
    pub context_chars: usize,
    /// 1 段目：よく使う内容語を上げる強さ（× log(1+回数)）
    pub seg_w: f64,
    /// 1 段目：上げる幅の上限
    pub seg_cap: f64,
    /// 1 段目：よく使う読みの内容語の候補を、表記によらず同じだけ上げる（回数はその読みで使った内容語の合計）
    pub seg_span: bool,
    /// 1 段目：一般の文章でよく続く語の組（内容語どうし・内容語＋助詞＋内容語）の対数比を、区切り方に効かせる強さ。
    /// 0 なら使わない
    pub seg_base: f64,
    /// 1 段目の組：助詞をはさんだ組（その前の語・助詞・今の語）に掛ける重み
    pub seg_tri: f64,
    /// 1 段目の組：回数の少ない語を中立に寄せる強さ
    pub seg_kappa: f64,
    /// 1 段目の組：組の回数から引く数（少ない回数の組を効かせすぎないように。引いて残らなければ使わない）
    pub seg_disc: f64,
    /// 1 段目の組：対数比の上限（下限はその負）
    pub seg_base_cap: f64,
    /// 1 段目：文の頭（直前の語の印が <BOS>）で、最初の語が助詞・助動詞の道に足すコスト（の｜どの痛み → 喉の痛み）
    pub seg_start: f64,
    /// 2 段目：文の頭の 1 つ目の区切りでは、接尾語の項目の候補を名詞として数える（さ が大きい → 差が大きい）
    pub start_suf_noun: bool,
    /// start_suf_noun を、読点のあと（直前の語の印が <CMA>）でも使う
    pub comma_suf_noun: bool,
    /// 数（一・二…）のすぐあとに助数詞（匹・頭・台…）が続くつながりのコストから引く数（一｜匹 を 位置｜引き・似｜匹 より
    /// 選びやすく）。1 段目にも 2 段目の候補のコストにも効く。0 なら使わない
    pub num_ctr: i32,
    /// 2 段目：次の区切りが助数詞になれるとき、数の候補の値から引く数（あなたがよく使う「位置」が、いち｜ひき の「一」を
    /// 押しのけないように。lift_numbers）。0 なら使わない
    pub num_pin: f64,
    /// 話題の近さ：いまの文脈があなたの記録に近いほど、学習を強く効かせる（近さの対数比 F の、ロジスティック関数の傾き）。
    /// 0 なら使わない（いつも強さ 1）
    pub gate_w: f64,
    /// 話題の近さ：強さが半分になる F
    pub gate_mid: f64,
    /// 話題の近さ：あなたの記録で語の出やすさを数えるとき、一般の文章の出やすさに寄せる強さ
    pub gate_mu: f64,
    /// 話題の近さ：強さがこれより小さければ、あなたの記録がある所でも基礎（一般の文章）の記録を使う
    pub gate_base: f64,
    /// 話題の近さを、表記（かなで書くか漢字で書くか）の記録にも掛ける
    pub gate_style: bool,
    /// 文書ごとの記録（2 つ以上の文書から学んだとき）を、文書ごとの話題の近さで重みづけて使う。
    /// false なら、学んだもの全体で 1 つの近さを使う
    pub docs: bool,
    /// 文書ごとの話題の近さ：文書の P(語) を、一般の文章（gate_doc_base でなければ学んだもの全体）の P(語) にどれだけ寄せるか（段落の数で）
    pub gate_doc_mu: f64,
    /// 文書ごとの話題の近さ：文書の P(語) を、全体ではなく一般の文章の P(語) に寄せる（寄せる強さは gate_doc_mu）
    pub gate_doc_base: bool,
    /// 打ちながら学ぶものを、話題ごとの「打った文章」に振り分ける（route_typed）。false なら 1 つの「打った文章」に入れる
    pub typed_split: bool,
    /// 振り分け：いちばん近い「打った文章」の近さがこれより小さければ、新しい「打った文章」を作る
    pub typed_new: f64,
    /// 振り分け：「打った文章」をいくつまで作るか（それより多くはしないで、いちばん近いものに入れる）
    pub typed_max: usize,
    /// 振り分け：「打った文章」の P(語) を一般の文章の P(語) に寄せる強さ（段落の数で。小さいほど、小さい文書でも話題を見分ける）
    pub typed_mu: f64,
    /// 2 段目で学習を効かせる候補：その位置のコストが最良から margin 以内のものだけ
    pub margin: f64,
    /// 基礎（一般の文章から学んだ記録）：頻度をどれだけ信じないか（大きいほど辞書寄り）
    pub base_alpha: f64,
    /// 基礎：直前の語のあとの頻度について、同上
    pub base_beta: f64,
    /// 基礎：頻度で数える回数の上限（よく出た語でも、辞書の分を残す）
    pub base_cap: f64,
    /// 基礎：直前の語のあとの頻度で数える回数の上限
    pub base_cap_bi: f64,
    /// 基礎：システム辞書にない名詞のコスト（よく出た語ほど base_word_w × log(回数) だけ下げる）
    pub base_word_cost: f64,
    pub base_word_w: f64,
    /// 基礎：直前の語が助詞のとき、その前の内容語と助詞のあとの頻度について、base_beta と同じ
    pub base_tri: f64,
    /// 基礎：その前の内容語と助詞のあとの頻度で数える回数の上限
    pub base_cap_tri: f64,
    /// 基礎の話題（一般の文章で、文脈の語が候補と同じ段落に偶然より出やすいか）の強さ。0 なら使わない
    pub w_base_topic: f64,
    /// 基礎の話題：1 語の対数比の上限（まれな語どうしの組が強く効きすぎないように）
    pub base_topic_cap: f64,
    /// 語のベクトルの近さ（文脈の語と、同じ段落によく一緒に出る語に近い候補を上げる。base.rs の e の行）の強さ。0 なら使わない。
    /// 使うのは、漢字を含む 2 字以上の語の芯の候補が 2 つ以上ベクトルを持ち、いちばん確かな候補もベクトルを持つときだけ
    pub w_emb: f64,
    /// 次の語：一般の文章で、候補のあとに次の区切りの語が出やすいか（対数比）の強さ。0 なら使わない
    pub w_next: f64,
    /// 次の語：回数の少ない候補を中立に寄せる強さ
    pub next_kappa: f64,
    /// 次の語：対数比の上限（下限はその負）
    pub next_cap: f64,
    /// 次の語が助詞・助動詞などの機能語のとき、その語との組に掛ける重み（その次の語との組には掛けない）
    pub next_func: f64,
    /// 芯の組：直前の語が「を」のとき、その前の内容語と「を」のあとに、候補の語の芯が一般の文章で出やすいか
    /// （「を」だけのあとと比べた対数比。写真 を → 撮る）の強さ。0 なら使わない
    pub w_key: f64,
    /// 芯の組：回数の少ない組を中立に寄せる強さ
    pub key_kappa: f64,
    /// 芯の組：対数比の上限（下限はその負）
    pub key_cap: f64,
    /// 次の語の芯の組：次の区切りが「を」とその次の内容語のとき、候補のあとの「を」のあとに、その語の芯が出やすいか
    /// （「を」だけのあとと比べた対数比。かんそう を 書く → 感想）の強さ。0 なら使わない
    pub w_key_next: f64,
    /// 文全体の選び直し：文字の言語モデル（charlm.rs）の確率（自然対数）に掛ける強さ。0 なら選び直さない
    pub lm_w: f64,
    /// 文全体の選び直し：1 文字ごとに足す分（正なら長い表記、負なら短い表記を好む）
    pub lm_char: f64,
    /// 文全体の選び直し：区切りの 1 位から変えるごとに引く分（言語モデルが、分野の語を一般の語に変えすぎないように）
    pub lm_change: f64,
    /// 文全体の選び直し：区切りの 1 位があなたの記録にある書き方で、変える先が記録にない書き方なら、さらに引く分
    /// （学んだ書き分けを、一般の文章の書き方に戻さないように）
    pub lm_user: f64,
    /// 文全体の選び直し：区切りごとに見る候補の数
    pub lm_cands: usize,
    /// 文全体の選び直し：区切りを 1 つ進めるごとに残す組み合わせの数
    pub lm_beam: usize,
    /// zenz（zenz.rs）：文の候補の log P(候補 | 読み, 文脈) に掛ける強さ。0 なら使わない
    pub zenz_w: f64,
    /// zenz：文全体の選び直しで残った組み合わせのうち、点をつける数（値の高い順）
    pub zenz_cands: usize,
    /// zenz：読みがこの字数より短ければ使わない（手がかりが少なく、数字のあとの「秒」などを崩しやすい）
    pub zenz_min: usize,
    /// zenz：左の文脈として渡す字数
    pub zenz_ctx: usize,
    /// zenz に読みから文を書かせるビームの数（区切り方の誤りなど、候補にない文を拾う）。0 なら書かせない
    pub zenz_gen: usize,
    /// zenz：書かせた文のうち、候補に足す数（値の高い順）
    pub zenz_gen_take: usize,
    /// zenz：書かせた文の値（文字の言語モデルの差）から、いちばんの候補と違うところ 1 つごとに引く分
    pub zenz_gen_change: f64,
    /// zenz：いちばんの候補の、あなたの記録にある書き方の区切りを、書かせた文が変えるなら、1 つごとにさらに引く分
    pub zenz_gen_user: f64,
    /// 区切り方の選び直し：1 段目のいちばんの道の区切りを 1 つずつ使えなくした別の道（別の区切り方）のうち、
    /// コストの差が resel_margin までのものを、差の小さい順にいくつ見るか。それぞれで候補を並べて文全体を選び
    /// （choose_sentence）、その値から、コストの差 / temp × resel_w と、いちばんの文のあなたの記録にある書き方の
    /// 区切りを失うごとに resel_user（話題の近さを掛ける）を引いて、いちばんの区切り方の文と比べる。0 なら選び直さない
    pub resel_alts: usize,
    pub resel_margin: f64,
    pub resel_w: f64,
    pub resel_user: f64,
    /// zenz で選ぶとき、文字の GPT-2（with_gpt。あれば）の log P(文 | <s> 左の文章の最後の conv_gpt_ctx 字) に
    /// 掛けて足す強さ。0 なら使わない
    pub conv_gpt_w: f64,
    pub conv_gpt_ctx: usize,
    /// 次の語の予測（predict.rs）：文字の言語モデルの確率（自然対数）に掛ける強さ
    pub pred_lm_w: f64,
    /// 次の語の予測：辞書のコスト / temp に掛ける強さ
    pub pred_cost_w: f64,
    /// 次の語の予測：直前の語とのつながりのコスト / temp に掛ける強さ
    pub pred_conn_w: f64,
    /// 次の語の予測：log(1 + 基礎の記録でのその表記の回数) に掛ける強さ
    pub pred_freq_w: f64,
    /// 次の語の予測：打った読みより長い 1 字ごとに足す分
    pub pred_len_w: f64,
    /// 次の語の予測：log(1 + あなたがその読みでその表記を選んだ回数) に掛ける強さ
    pub pred_user_w: f64,
    /// 次の語の予測：打った読みより何字長い語まで出すか
    pub pred_max_extra: usize,
    /// 次の語の予測：文字の GPT-2 の確率（自然対数）に掛ける強さ。0 なら GPT-2 を使わない
    pub pred_gpt_w: f64,
    /// 次の語の予測：GPT-2 を使うときに残す、文字の言語モデルの強さ
    pub pred_gpt_lm: f64,
    /// 次の語の予測：GPT-2 で点をつける候補の数
    pub pred_gpt_cands: usize,
    /// 次の語の予測：文字の GPT-2 に渡す左の文章の字数（0 なら、モデルが読める長さの半分まで）。短いほど速い
    pub pred_gpt_ctx: usize,
    /// 次の語の予測：左の文章が GPT-2 の読める長さ（512 トークン）を超えたとき、頭を何トークンずつまとめて切るか。
    /// 0 なら 1 字ずつずらす（前の計算を使い回せないので、語の打ち始めごとに計算し直す）
    pub pred_gpt_step: usize,
    /// 打っている字全体からの予測：読みの前の部分を変換して、語をそのあとから始めるときに引く分
    pub pred_split: f64,
    pub use_user: bool,
    pub use_context: bool,
    pub use_base: bool,
    pub use_lm: bool,
    pub use_zenz: bool,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            temp: 500.0,
            alpha: 8.0,
            beta: 0.5,
            gamma: 8.0,
            kana_eps: 1.0,
            w_topic: 1.0,
            mu: 1.0,
            w_cache: 1500.0,
            lattice_limit: 60,
            user_word_cost: 5000,
            context_chars: 300,
            seg_w: 300.0,
            seg_cap: 1500.0,
            seg_span: true,
            seg_base: 1.4,
            seg_tri: 1.0,
            seg_kappa: 50.0,
            seg_disc: 7.0,
            seg_base_cap: 3.0,
            seg_start: 2000.0,
            start_suf_noun: true,
            comma_suf_noun: true,
            num_ctr: 1000,
            num_pin: 10000.0,
            gate_w: 4.0,
            gate_mid: -0.5,
            gate_mu: 50.0,
            gate_base: 0.5,
            gate_style: false,
            docs: true,
            gate_doc_mu: 15.0,
            gate_doc_base: true,
            typed_split: true,
            typed_new: 0.5,
            typed_max: 8,
            typed_mu: 20.0,
            margin: 4200.0,
            base_alpha: 200.0,
            base_beta: 50.0,
            base_cap: 28.0,
            base_cap_bi: 40.0,
            base_word_cost: 9000.0,
            base_word_w: 350.0,
            base_tri: 50.0,
            base_cap_tri: 40.0,
            w_base_topic: 1.0,
            base_topic_cap: 5.0,
            w_emb: 5.0,
            w_next: 0.7,
            next_kappa: 50.0,
            next_cap: 3.0,
            next_func: 0.2,
            w_key: 0.5,
            key_kappa: 50.0,
            key_cap: 3.0,
            w_key_next: 0.3,
            lm_w: 0.8,
            lm_char: 0.0,
            lm_change: 3.0,
            lm_user: 4.0,
            lm_cands: 5,
            lm_beam: 12,
            zenz_w: 2.0,
            zenz_cands: 5,
            zenz_min: 8,
            zenz_ctx: 20,
            zenz_gen: 4,
            zenz_gen_take: 1,
            zenz_gen_change: 5.0,
            zenz_gen_user: 4.0,
            resel_alts: 4,
            resel_margin: 3000.0,
            resel_w: 1.0,
            resel_user: 2.0,
            conv_gpt_w: 1.0,
            conv_gpt_ctx: 100,
            pred_lm_w: 1.0,
            pred_cost_w: 0.25,
            pred_conn_w: 0.5,
            pred_freq_w: 0.0,
            pred_len_w: 0.5,
            pred_user_w: 1.0,
            pred_max_extra: 8,
            pred_gpt_w: 1.0,
            pred_gpt_lm: 0.0,
            pred_gpt_cands: 20,
            pred_gpt_ctx: 0,
            pred_gpt_step: 128,
            pred_split: 1.0,
            use_user: true,
            use_context: true,
            use_base: true,
            use_lm: true,
            use_zenz: true,
        }
    }
}

/// カーソルの前の文章から取り出した、話題の手がかり（語の芯 → 近さの重み）。
#[derive(Clone, Debug, Default)]
pub struct Context {
    pub weights: IndexMap<String, f64>,
    /// カーソルの前の文章（context_chars 字まで）。zenz に左の文脈として渡す
    pub text: String,
}

impl Context {
    /// 話題の手がかり（語の芯, その語までの字数）と文脈の字数から作る。重みは from_text と同じ（近いほど重い）。
    /// 形態素解析を使わないブラウザ版が、確定した変換の結果から作る。
    pub fn from_keys(keys: &[(String, i64)], n: i64) -> Context {
        let mut weights: IndexMap<String, f64> = IndexMap::new();
        for (k, pos) in keys {
            let w = 1.0 / (1.0 + (n - pos).max(0) as f64 / 100.0);
            let e = weights.entry(k.clone()).or_insert(0.0);
            *e = e.max(w);
        }
        Context { weights, text: String::new() }
    }

    /// zenz に渡す左の文脈を付ける（ブラウザ版は確定した文章を渡す）。
    pub fn with_text(mut self, text: &str, max_chars: usize) -> Context {
        self.text = last_chars(text, max_chars).to_string();
        self
    }

    #[cfg(feature = "sudachi")]
    pub fn from_text(text: &str, analyzer: &mut Analyzer, max_chars: usize) -> Context {
        let text = last_chars(text, max_chars);
        let n = text.chars().count() as i64;
        let mut weights: IndexMap<String, f64> = IndexMap::new();
        let mut pos_byte = 0usize; // 文を探し始める位置
        let mut pos = 0i64; // その位置までの文字数
        for sent in sentences(text) {
            if let Some(i) = text[pos_byte..].find(sent.as_str()) {
                let start = pos_byte + i;
                pos += text[pos_byte..start].chars().count() as i64 + sent.chars().count() as i64;
                pos_byte = start + sent.len();
            }
            let mut toks = analyzer.tokens(&sent, Unit::A);
            toks.extend(analyzer.tokens(&sent, Unit::C));
            for t in toks {
                if let (true, Some(k)) = (t.content, t.key) {
                    let w = 1.0 / (1.0 + (n - pos).max(0) as f64 / 100.0);
                    let e = weights.entry(k).or_insert(0.0);
                    *e = e.max(w);
                }
            }
        }
        Context { weights, text: text.to_string() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub surface: String,
    pub score: f64,
    pub rid: u16,
    /// 品詞の粗い分類（辞書の左 ID から。学習の回数はこの分類ごと）
    pub cls: Cls,
    /// 何で上がったか（「頻度」「直前の語」「話題」「繰り返し」）
    pub why: String,
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub reading: String,
    pub surface: String,
    pub candidates: Vec<Candidate>,
}

/// 網・候補に入れる 1 語。システム辞書の語は辞書の文字をそのまま指す。
#[derive(Clone, Debug)]
struct Ent<'a> {
    surface: Cow<'a, str>,
    lid: u16,
    rid: u16,
    cost: f64,
}

/// 2 段目で並べ直す候補：表記 → (その位置での辞書のコスト, 右 ID, 品詞の分類)。
type Scored = IndexMap<String, (f64, u16, Cls)>;

/// 1 回の変換のあいだの、読みごとの候補と話題の計算を覚えておく。
struct Scorer<'a> {
    sys: &'a SystemDictionary,
    p: &'a Params,
    /// 個人の頻度などに使う記録（use_user が false なら None）
    user: Option<&'a UserModel>,
    /// 基礎の記録（use_base が false なら None）
    base: Option<&'a BaseModel>,
    /// 話題に使う記録（文脈があるときの、変換器の記録）
    model: Option<&'a UserModel>,
    ctx: Option<&'a Context>,
    /// 同じ読みの中のほかの区切りの語の芯（1 回目に選んだ表記から。話題だけに使い、文書内の繰り返しには使わない）
    local: Vec<String>,
    /// 次の区切り（1 回目に選んだ表記）：(読み, 表記, 分類)。その次の区切りも（次が助詞のときに使う）
    next: Option<(String, String, Cls)>,
    next2: Option<(String, String)>,
    topic_cache: HashMap<String, f64>,
    base_topic_cache: HashMap<String, f64>,
    emb_cache: HashMap<String, Option<f64>>,
    ents_cache: HashMap<String, Rc<Vec<Ent<'a>>>>,
    /// 話題の近さから決めた、学習の強さ（はじめて使うときに計算する）
    gate: Option<f64>,
    /// 文書ごとの話題の近さ（あなたの記録が 2 つ以上の文書に分かれているとき。はじめて使うときに計算する）
    gates: Option<Rc<Vec<f64>>>,
    /// 文書ごとの近さで重みづけた頻度・直前の語の記録（読み、(直前の語, 読み) ごと）
    uni_w_cache: HashMap<String, Option<Rc<Weighted>>>,
    bi_w_cache: HashMap<(String, String), Option<Rc<Weighted>>>,
    /// rel_gates（はじめて使うときに計算する）
    rel: Option<Rc<Vec<f64>>>,
    /// 接尾語が来ない所から変換しているか（文の頭・読点のあと。1 つ目の区切りの接尾語の項目を、名詞として数える）
    no_suf: bool,
}

/// あなたの記録の回数を、文書ごとの話題の近さ g で重みづけたもの：
/// (表記, 分類) → (Σ g × その文書での回数, Σ g² × その文書での回数, 回数)。
type Weighted = IndexMap<SurfCls, (f64, f64, u32)>;

/// 重みづけた記録をまとめて、(近さ h, 回数 n) にする。h は重みづけた回数で重みづけた近さの平均
/// （Σ g² 回数 / Σ g 回数）、n = Σ g 回数 / h。文書が 1 つ（近さ g）なら h = g、n = 回数。
/// 遠い文書（g = 0）の記録は、足しも薄めもしない。重みづけた回数が 0 なら (0, 0)。
fn weighted_gate<'w>(it: impl Iterator<Item = &'w (f64, f64, u32)>) -> (f64, f64) {
    let (mut e1, mut e2) = (Vec::new(), Vec::new());
    for &(a, b, _) in it {
        e1.push(a);
        e2.push(b);
    }
    let (s1, s2) = (py_sum(e1), py_sum(e2));
    if s1 <= 0.0 {
        (0.0, 0.0)
    } else {
        let h = s2 / s1;
        (h, s1 / h)
    }
}

impl<'a> Scorer<'a> {
    fn new(conv: &'a Converter, ctx: Option<&'a Context>) -> Scorer<'a> {
        let p = &conv.params;
        let user = if p.use_user { conv.user } else { None };
        let base = if p.use_base { conv.base } else { None };
        // 文脈は、あなたの記録か基礎の話題があるときに使う
        let base_topic = p.w_base_topic != 0.0 && base.is_some_and(|b| b.topic_units() > 0);
        let ctx = if p.use_context && (conv.user.is_some() || base_topic) { ctx } else { None };
        Scorer {
            sys: conv.sys,
            p,
            user,
            base,
            model: conv.user,
            ctx,
            local: Vec::new(),
            next: None,
            next2: None,
            topic_cache: HashMap::new(),
            base_topic_cache: HashMap::new(),
            emb_cache: HashMap::new(),
            ents_cache: HashMap::new(),
            gate: None,
            gates: None,
            uni_w_cache: HashMap::new(),
            bi_w_cache: HashMap::new(),
            rel: None,
            no_suf: false,
        }
    }

    /// あなたの記録が 2 つ以上の文書に分かれているか（分かれていれば、文書ごとの話題の近さで記録の重みを変える）。
    fn multi(&self) -> bool {
        self.p.docs && self.user.is_some_and(|u| u.docs.len() >= 2)
    }

    /// 文書ごとの話題の近さ（gate と同じ計算を、文書ごとの語の芯の段落の数で）。
    fn doc_gates(&mut self) -> Rc<Vec<f64>> {
        if let Some(g) = &self.gates {
            return g.clone();
        }
        // 文書の P(語) は、一般の文章の P(語) に寄せる（gate_doc_base でなければ、学んだもの全体の P(語) に。
        // そのときは段落の少ない文書が全体と同じ近さになり、全体に入っている話題の違う文書まで近く見える）
        let g: Vec<f64> = match self.model {
            Some(u) => u
                .docs
                .iter()
                .map(|d| {
                    if self.p.gate_doc_base {
                        self.gate_with(&d.m.key_count, d.m.n_units, None, self.p.gate_doc_mu)
                    } else {
                        self.gate_of(&d.m.key_count, d.m.n_units, Some((&u.key_count, u.n_units)))
                    }
                })
                .collect(),
            None => Vec::new(),
        };
        if std::env::var_os("KOTONAMI_GATE_LOG").is_some() {
            eprintln!("gates {}", g.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" "));
        }
        let g = Rc::new(g);
        self.gates = Some(g.clone());
        g
    }

    /// 文書ごとの、いちばん近い文書と比べた近さ：1 − (いちばん大きい g − その文書の g)。
    /// 表記と話題の記録に使う。近い文書があれば（いちばん大きい g が 1 に近い）その文書の記録が効き、どの文書も
    /// 遠いか、同じくらい近ければ、どの文書も 1（文書を分けないときと同じ）。文書を分けていなければ None。
    fn rel_gates(&mut self) -> Option<Rc<Vec<f64>>> {
        if !(self.p.docs && self.model.is_some_and(|m| m.docs.len() >= 2)) {
            return None;
        }
        if let Some(r) = &self.rel {
            return Some(r.clone());
        }
        let g = self.doc_gates();
        let top = g.iter().copied().fold(0.0, f64::max);
        let r: Rc<Vec<f64>> = Rc::new(g.iter().map(|x| 1.0 - (top - x)).collect());
        self.rel = Some(r.clone());
        Some(r)
    }

    /// 文書ごとの近さで重みづけた記録（文書を分けていなければ None）。pick は文書の記録から同じものを引く。
    fn weigh(&mut self, total: &UserCounts, pick: impl Fn(&DocPart) -> Option<&UserCounts>) -> Option<Rc<Weighted>> {
        let u = self.user.filter(|_| self.multi())?;
        let gates = self.doc_gates();
        let mut w: Weighted = total.iter().map(|(k, &n)| (k.clone(), (0.0, 0.0, n))).collect();
        for (d, &g) in u.docs.iter().zip(gates.iter()) {
            if g == 0.0 {
                continue;
            }
            if let Some(c) = pick(d) {
                for (k, &n) in c {
                    if let Some(e) = w.get_mut(k) {
                        e.0 += g * n as f64;
                        e.1 += g * g * n as f64;
                    }
                }
            }
        }
        Some(Rc::new(w))
    }

    /// 読み r の頻度の記録を、文書ごとの近さで重みづけたもの。
    fn uni_w(&mut self, r: &str) -> Option<Rc<Weighted>> {
        if let Some(w) = self.uni_w_cache.get(r) {
            return w.clone();
        }
        let w = match self.user.and_then(|u| u.uni.get(r)) {
            Some(total) => self.weigh(total, |d| d.m.uni.get(r)),
            None => None,
        };
        self.uni_w_cache.insert(r.to_string(), w.clone());
        w
    }

    /// 直前の語 prev のあとの読み r の記録を、文書ごとの近さで重みづけたもの。
    fn bi_w(&mut self, prev: &str, r: &str) -> Option<Rc<Weighted>> {
        let key = (prev.to_string(), r.to_string());
        if let Some(w) = self.bi_w_cache.get(&key) {
            return w.clone();
        }
        let w = match self.user.and_then(|u| u.bi.get(&PairRef(prev, r))) {
            Some(total) => self.weigh(total, |d| d.m.bi.get(&PairRef(prev, r))),
            None => None,
        };
        self.bi_w_cache.insert(key, w.clone());
        w
    }

    /// あなたがこの読みでこの表記を選んだ記録があれば、その記録の (話題の近さ, 回数)（文書を分けていなければ (gate, 回数)、
    /// 分けていれば weighted_gate）。記録がなければ None。
    fn surface_gate(&mut self, r: &str, surface: &str) -> Option<(f64, f64)> {
        let u = self.user?;
        let raw = u.surfaces(r).get(surface).copied().unwrap_or(0);
        if raw == 0 {
            return None;
        }
        if !self.multi() {
            return Some((self.gate(), raw as f64));
        }
        let w = self.uni_w(r)?;
        Some(weighted_gate(w.iter().filter(|(k, _)| k.0 == surface).map(|(_, v)| v)))
    }

    /// 区切りごとの 1 位の候補が、あなたの記録にある書き方なら、その記録の話題の近さ（3 段目で、変えるときに引く分に掛ける）。
    fn known_tops(&mut self, segs: &[Segment]) -> Vec<Option<f64>> {
        segs.iter()
            .map(|s| s.candidates.first().and_then(|c| self.surface_gate(&s.reading, &c.surface)).map(|x| x.0))
            .collect()
    }

    /// 話題の近さ：いまの文脈が、あなたの記録（学んだ文章）にどれだけ近いかから決める、学習の強さ（0〜1）。
    ///
    /// 文脈の語の芯ごとの log( P_あなた(語) / P_一般(語) ) を、近さの重みで平均したもの F を
    /// 1 / (1 + exp(-gate_w (F - gate_mid))) にする。P_あなた(語) = (語が出た段落の数 + gate_mu P_一般(語)) / (段落の数 + gate_mu)、
    /// P_一般(語) = (基礎の記録で語が出た段落の数 + 0.5) / (段落の数 + 1)。技術の文書ばかり学んだあとに動物の写真の説明を
    /// 打つと、文脈の語（草原・シマウマ）があなたの記録にほとんどなく、F が負になって学習が弱まる。
    /// gate_w が 0 か、文脈・あなたの記録・基礎の話題がなければ 1。
    fn gate(&mut self) -> f64 {
        if let Some(g) = self.gate {
            return g;
        }
        let g = self.compute_gate();
        self.gate = Some(g);
        g
    }

    fn compute_gate(&self) -> f64 {
        match self.user {
            Some(u) => self.gate_of(&u.key_count, u.n_units, None),
            None => 1.0,
        }
    }

    /// 語の芯ごとの段落の数 key_count（段落の数 n_units）の記録に、いまの文脈がどれだけ近いか（gate の計算）。
    /// parent があれば、P(語) を基礎ではなく parent の P(語)（それ自身は基礎に寄せたもの）に寄せる。
    fn gate_of(&self, key_count: &IndexMap<String, u32>, n_units: u32, parent: Option<(&IndexMap<String, u32>, u32)>) -> f64 {
        let mu = if parent.is_some() { self.p.gate_doc_mu } else { self.p.gate_mu };
        self.gate_with(key_count, n_units, parent, mu)
    }

    /// gate_of の本体。mu は、記録の P(語) を寄せる強さ。
    fn gate_with(
        &self,
        key_count: &IndexMap<String, u32>,
        n_units: u32,
        parent: Option<(&IndexMap<String, u32>, u32)>,
        mu: f64,
    ) -> f64 {
        let p = self.p;
        let (Some(ctx), Some(b)) = (self.ctx, self.base) else {
            return 1.0;
        };
        let n_top = parent.map_or(n_units, |x| x.1);
        if p.gate_w == 0.0 || n_top == 0 || b.topic_units() == 0 || ctx.weights.is_empty() {
            return 1.0;
        }
        let (nu, nb) = (n_units as f64, b.topic_units() as f64);
        let (mut sw, mut sl) = (0.0, 0.0);
        for (k, &w) in &ctx.weights {
            let pb = (b.key_units(k) as f64 + 0.5) / (nb + 1.0);
            let prior = match parent {
                Some((kc, n)) => (kc.get(k.as_str()).copied().unwrap_or(0) as f64 + p.gate_mu * pb) / (n as f64 + p.gate_mu),
                None => pb,
            };
            let cu = key_count.get(k.as_str()).copied().unwrap_or(0) as f64;
            let pu = (cu + mu * prior) / (nu + mu);
            sl += w * (pu / pb).ln();
            sw += w;
        }
        let f = sl / sw;
        if parent.is_none() && std::env::var_os("KOTONAMI_GATE_LOG").is_some() {
            eprintln!("gate F {f:.4}");
        }
        1.0 / (1.0 + (-p.gate_w * (f - p.gate_mid)).exp())
    }

    fn all_entries(&mut self, r: &str) -> Rc<Vec<Ent<'a>>> {
        if let Some(e) = self.ents_cache.get(r) {
            return e.clone();
        }
        let sys = self.sys;
        let mut ents: Vec<Ent<'a>> = sys
            .lookup(r)
            .map(|e| Ent { surface: Cow::Borrowed(e.surface), lid: e.lid, rid: e.rid, cost: e.cost as f64 })
            .collect();
        if let Some(words) = self.base.and_then(|b| b.words(r)) {
            // 一般の文章によく出る、システム辞書にない名詞（省電力など）。よく出た語ほどコストを下げる
            let mut have: HashSet<&str> = ents.iter().map(|e| e.surface.as_ref()).collect();
            let mut add = Vec::new();
            for (s, n) in words.iter() {
                if have.insert(s) {
                    let cost = self.p.base_word_cost - self.p.base_word_w * (n as f64).ln();
                    add.push(Ent { surface: Cow::Borrowed(s), lid: sys.noun_id, rid: sys.noun_id, cost });
                }
            }
            ents.extend(add);
        }
        if let Some(user) = self.user {
            let mut have: HashSet<String> = ents.iter().map(|e| e.surface.to_string()).collect();
            // あなたがこの読みで選んできた表記で、辞書にないもの（ひらがな書きの「すべて」など）。
            // 品詞は同じ分類の項目に、なければいちばん出やすい語に合わせ、コストは少し高めにする（2 段目で上がる）
            if !ents.is_empty() {
                if let Some(u) = user.uni.get(r) {
                    for k in u.keys() {
                        if !have.contains(&k.0) {
                            let e0 = ents.iter().find(|e| sys.cls[e.lid as usize] == k.1).unwrap_or(&ents[0]);
                            let (lid, rid, cost) = (e0.lid, e0.rid, e0.cost + 1000.0);
                            ents.push(Ent { surface: Cow::Owned(k.0.clone()), lid, rid, cost });
                            have.insert(k.0.clone());
                        }
                    }
                }
            }
            let nid = sys.noun_id;
            if let Some(words) = user.user_words(r) {
                for s in words.keys() {
                    if !have.contains(s) {
                        ents.push(Ent {
                            surface: Cow::Owned(s.clone()),
                            lid: nid,
                            rid: nid,
                            cost: self.p.user_word_cost as f64,
                        });
                        have.insert(s.clone());
                    }
                }
            }
        }
        let ents = Rc::new(ents);
        self.ents_cache.insert(r.to_string(), ents.clone());
        ents
    }

    fn lattice_entries(&mut self, r: &str) -> Vec<Ent<'a>> {
        let all = self.all_entries(r);
        let limit = self.p.lattice_limit;
        let Some(user) = self.user else {
            return all.iter().take(limit).cloned().collect();
        };
        let mut ents: Vec<Ent<'a>> = if all.len() > limit {
            let used = user.surfaces(r);
            let mine = user.user_words(r);
            all[..limit]
                .iter()
                .chain(all[limit..].iter().filter(|e| {
                    used.contains_key(e.surface.as_ref()) || mine.is_some_and(|m| m.contains_key(e.surface.as_ref()))
                }))
                .cloned()
                .collect()
        } else {
            all.as_ref().clone()
        };
        // よく使う内容語（2 文字以上の読み）だけ、区切り方にも少し効かせる（上限つき。話題の近さを掛ける：
        // 文書を分けていなければ g、分けていれば、その記録の文書ごとの近さを回数で重みづけた平均）
        let g = self.gate();
        let wu = self.uni_w(r);
        if let Some(u) = user.uni.get(r) {
            if !u.is_empty() && r.chars().count() >= 2 && self.p.seg_w != 0.0 {
                // seg_span なら、この読みで使った内容語の回数の合計で、内容語の候補をみな同じだけ上げる（区切り方だけに効かせ、
                // どの表記を選ぶかは 2 段目に任せる。いち｜ひき で、よく使う「位置」だけが上がって「一」が負けないように）
                // (近さ, 回数)
                let span = if self.p.seg_span {
                    match &wu {
                        Some(w) => weighted_gate(w.iter().filter(|(k, _)| k.1.is_content()).map(|(_, v)| v)),
                        None => (g, u.iter().filter(|(k, _)| k.1.is_content()).map(|(_, &n)| n).sum::<u32>() as f64),
                    }
                } else {
                    (0.0, 0.0)
                };
                for e in ents.iter_mut() {
                    let cls = self.sys.cls[e.lid as usize];
                    let (h, n) = match (cls.is_content(), self.p.seg_span) {
                        (false, _) => (0.0, 0.0),
                        (true, true) => span,
                        (true, false) => {
                            let k = SurfClsRef(&e.surface, cls);
                            match &wu {
                                Some(w) => weighted_gate(w.get(&k).into_iter()),
                                None => (g, u.get(&k).copied().unwrap_or(0) as f64),
                            }
                        }
                    };
                    if n != 0.0 && h > 0.0 {
                        e.cost -= h * self.p.seg_cap.min(self.p.seg_w * n.ln_1p());
                    }
                }
            }
        }
        ents
    }

    /// 同じ読みの中のほかの区切りの語の芯を変える（話題の計算を覚え直す）。
    fn set_local(&mut self, keys: Vec<String>) {
        if keys != self.local {
            self.local = keys;
            self.topic_cache.clear();
            self.base_topic_cache.clear();
            self.emb_cache.clear();
        }
    }

    /// 次の語を見るか（基礎の記録があって、強さが 0 でないとき）。
    fn uses_next(&self) -> bool {
        self.p.w_next != 0.0 && self.base.is_some_and(|b| b.total_count() > 0)
    }

    /// 次の語：候補 c のあとに次の区切りの語が出やすいかの対数比（一般の文章で数えた組から）。
    ///
    /// log( P(次の語 | c) / P(次の語) )。P(次の語 | c) = (c のあとに出た回数 + κ P(次の語)) / (c の回数 + κ)。
    /// 次の語が助詞なら、さらにその次の語について log( P(その次 | c 助詞) / P(その次 | 助詞) ) を足す。
    /// 組の記録がなければ（数えた回数が少なくて残していない）中立の 0。それぞれ ±next_cap まで。
    fn next_lr(&self, c: &str) -> f64 {
        let (Some(b), Some((r1, s1, cls1))) = (self.base, self.next.as_ref()) else {
            return 0.0;
        };
        let (k, cap) = (self.p.next_kappa, self.p.next_cap);
        let total = b.total_count() as f64;
        let (nc, n1) = (b.surface_count(c), b.surface_count(s1));
        if nc == 0 || n1 == 0 || total <= 0.0 {
            return 0.0;
        }
        let p1 = n1 as f64 / total;
        let c1 = b.bi(c, r1).map_or(0, |x| x.get_any(s1));
        if c1 == 0 {
            return 0.0;
        }
        let wf = if cls1.is_content() { 1.0 } else { self.p.next_func };
        let mut v = wf * ((c1 as f64 + k * p1) / (nc as f64 + k) / p1).ln().clamp(-cap, cap);
        if let (Cls::P, Some((r2, s2))) = (cls1, self.next2.as_ref()) {
            let c12 = b.tri(c, s1, r2).map_or(0, |x| x.get_any(s2));
            let n2 = b.surface_count(s2);
            if c12 != 0 && n2 != 0 {
                let p2 = n2 as f64 / total;
                let p21 = (b.bi(s1, r2).map_or(0, |x| x.get_any(s2)) as f64 + k * p2) / (n1 as f64 + k);
                v += ((c12 as f64 + k * p21) / (c1 as f64 + k) / p21).ln().clamp(-cap, cap);
            }
        }
        v
    }

    /// 次の語の芯の組：次の区切りが「を」でその次が語の芯のある語のとき、
    /// log( P(その次の語の芯 | c を) / P(その次の語の芯 | を) )（芯の組の表を逆向きに読む）。
    /// c が「を」の前に出た記録がない・その語の芯が「を」のあとに出た記録がないときは中立の 0。±key_cap まで。
    fn next_key_lr(&self, c: &str) -> f64 {
        let (Some(b), Some((_, s1, _)), Some((_, s2))) = (self.base, self.next.as_ref(), self.next2.as_ref()) else {
            return 0.0;
        };
        let Some(k2) = word_key(s2).filter(|_| s1 == "を") else {
            return 0.0;
        };
        let (Some(ab), Some(bb)) = (b.keys(c, s1), b.keys("", s1)) else {
            return 0.0;
        };
        let (n_ab, n_b) = (ab.get_any("") as f64, bb.get_any("") as f64);
        let q = if n_b > 0.0 { bb.get_any(k2) as f64 / n_b } else { 0.0 };
        if n_ab == 0.0 || q == 0.0 {
            return 0.0;
        }
        let (k, cap) = (self.p.key_kappa, self.p.key_cap);
        ((ab.get_any(k2) as f64 + k * q) / (n_ab + k) / q).ln().clamp(-cap, cap)
    }

    /// 話題の手がかり：(語の芯, 近さの重み)。カーソルの前の文章の語と、同じ読みの中のほかの区切りの語（重み 1。前の文章にもあれば重いほう）。
    fn context_words(&self) -> Vec<(&str, f64)> {
        let ctx = self.ctx.expect("文脈があるときだけ呼ぶ");
        let mut out: Vec<(&str, f64)> = ctx.weights.iter().map(|(k, &w)| (k.as_str(), w)).collect();
        for k in &self.local {
            match ctx.weights.get_index_of(k.as_str()) {
                Some(i) => out[i].1 = 1.0,
                None => {
                    if !out[ctx.weights.len()..].iter().any(|x| x.0 == k) {
                        out.push((k.as_str(), 1.0));
                    }
                }
            }
        }
        out
    }

    /// 文脈が key（候補の語の芯）をどれだけ支持するか：近さ × log( P(文脈の語 | key) / P(文脈の語) ) の、正の上位 3 つの平均。
    ///
    /// P(w | key) = (同じ段落に出た回数 + mu × P(w)) / (key が出た段落の数 + mu)。
    /// key の記録が少なければ P(w) に寄る（対数が 0 ＝ 中立）。
    fn topic(&mut self, key: &str) -> f64 {
        if let Some(&v) = self.topic_cache.get(key) {
            return v;
        }
        // 文書を分けていれば、段落の数と一緒に出た数を、文書ごとのいちばん近い文書と比べた近さで重みづけて数える
        let rel = self.rel_gates();
        let words = self.context_words();
        let Some(u) = self.model else {
            return 0.0; // 基礎の話題だけで文脈を使うとき
        };
        let sum = |get: &dyn Fn(&UserModel) -> u32| -> f64 {
            match &rel {
                None => get(u) as f64,
                Some(rel) => py_sum(u.docs.iter().zip(rel.iter()).map(|(d, &x)| x * get(&d.m) as f64)),
            }
        };
        let n = match &rel {
            None => u.n_units.max(1) as f64,
            Some(_) => sum(&|m| m.n_units),
        };
        let ks = if u.key_count.contains_key(key) { sum(&|m| m.key_count.get(key).copied().unwrap_or(0)) } else { 0.0 };
        let mut vals: Vec<f64> = Vec::new();
        if ks > 0.0 && n > 0.0 {
            for &(ck, w) in &words {
                let has = u.key_count.contains_key(ck) && u.cooc.get(ck).is_some_and(|m| m.contains_key(key));
                if ck == key || !has {
                    continue;
                }
                let kw = sum(&|m| m.key_count.get(ck).copied().unwrap_or(0));
                let c = sum(&|m| m.cooc.get(ck).and_then(|x| x.get(key)).copied().unwrap_or(0));
                if kw <= 0.0 || c <= 0.0 {
                    continue;
                }
                let pw = kw / n;
                let lr = ((c + self.p.mu * pw) / (ks + self.p.mu) / pw).ln();
                if lr > 0.0 {
                    // 「偶然より一緒に出やすい」方向だけを数える
                    vals.push(w * lr);
                }
            }
        }
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
        // 強い上位 3 語の平均（多い文脈ほど得をしないように）
        let v = py_sum(vals.iter().take(3).copied()) / 3.0;
        self.topic_cache.insert(key.to_string(), v);
        v
    }

    /// 基礎の話題：topic と同じ計算を、一般の文章で数えた段落の組で行う（1 語の対数比は base_topic_cap まで）。
    /// 基礎に残してあるのは、同じ読みにほかの語がある候補と、偶然より多く一緒に出る文脈の語の組だけ。
    fn base_topic(&mut self, key: &str) -> f64 {
        if let Some(&v) = self.base_topic_cache.get(key) {
            return v;
        }
        let words = self.context_words();
        let mut vals: Vec<f64> = Vec::new();
        if let Some(b) = self.base.filter(|_| self.p.w_base_topic != 0.0) {
            let n = b.topic_units() as f64;
            let ks = b.key_units(key);
            if n > 0.0 && ks != 0 {
                for &(ck, w) in &words {
                    if ck == key {
                        continue;
                    }
                    let c = b.cooc(key, ck);
                    let kw = if c == 0 { 0 } else { b.key_units(ck) };
                    if kw == 0 {
                        continue;
                    }
                    let pw = kw as f64 / n;
                    let lr = ((c as f64 + self.p.mu * pw) / (ks as f64 + self.p.mu) / pw).ln();
                    if lr > 0.0 {
                        vals.push(w * lr.min(self.p.base_topic_cap));
                    }
                }
            }
        }
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let v = py_sum(vals.iter().take(3).copied()) / 3.0;
        self.base_topic_cache.insert(key.to_string(), v);
        v
    }

    /// 語のベクトル：近さの重み × cos(key, 文脈の語) の、上位 3 つの平均（基礎の記録に key のベクトルがなければ None）。
    /// 話題の組と違って、一緒に出たことのない語どうしも、似た語と一緒に出ていれば近い（歯石 と 歯医者）。
    fn emb(&mut self, key: &str) -> Option<f64> {
        if let Some(&v) = self.emb_cache.get(key) {
            return v;
        }
        let words = self.context_words();
        let v = self.base.and_then(|b| {
            let t = b.emb_row(key)?;
            let mut vals: Vec<f64> = words
                .iter()
                .filter(|x| x.0 != key)
                .filter_map(|&(ck, w)| Some(w * b.emb_cos(t, b.emb_row(ck)?)))
                .collect();
            vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
            Some(py_sum(vals.iter().take(3).copied()) / 3.0)
        });
        self.emb_cache.insert(key.to_string(), v);
        v
    }

    /// 表記：ひらがなの候補と漢字の候補のあいだで確率を移す。
    ///
    /// 漢字の候補ごとに、その語の芯（付い → 付・つ、その時 → 時・とき）をあなたがかなと漢字のどちらで書いてきたかで分ける。
    /// ひらがなの候補の確率は、まず「漢字の語をかなで書いたもの」の分（その読みでの記録から。助詞の「か」や
    /// 「について」の「つい」のような、漢字のない語の分は除く）を、漢字の候補の確率に比例して、それぞれの語のかな書きと見る。
    /// scale は記録の回数に掛ける数（話題の近さ。1 ならそのまま）。rel があれば（文書を分けていれば）、
    /// 回数は文書ごとの、いちばん近い文書と比べた近さで重みづけて数える（理由の欄には、重みづける前の回数を出す）。
    #[allow(clippy::too_many_arguments)]
    fn notation(
        &self,
        user: &UserModel,
        r: &str,
        scored: &Scored,
        elig: &[usize],
        p: &mut [f64],
        why: &mut [Vec<String>],
        scale: f64,
        rel: Option<&[f64]>,
    ) {
        // (重みづけた 2 つの回数, 重みづける前の 2 つの回数)
        let weigh = |get: &dyn Fn(&UserModel) -> Option<(u32, u32)>| -> Option<((f64, f64), (u32, u32))> {
            let (a, b) = get(user)?;
            Some(match rel {
                None => ((a as f64, b as f64), (a, b)),
                Some(rel) => {
                    let (mut x, mut y) = (Vec::new(), Vec::new());
                    for (d, &w) in user.docs.iter().zip(rel) {
                        if let Some((da, db)) = get(&d.m) {
                            x.push(w * da as f64);
                            y.push(w * db as f64);
                        }
                    }
                    ((py_sum(x), py_sum(y)), (a, b))
                }
            })
        };
        let Some(k0) = scored.get_index_of(r) else {
            return;
        };
        let kanji: Vec<usize> =
            elig.iter().copied().filter(|&i| i != k0 && has_kanji(scored.get_index(i).unwrap().0)).collect();
        let s = py_sum(kanji.iter().map(|&i| p[i]));
        if s <= 0.0 {
            return;
        }
        let ((only, kl), _) = weigh(&|m| m.kana.get(r).copied()).unwrap_or(((0.0, 0.0), (0, 0)));
        let eps = self.p.kana_eps / scale;
        let tr = (kl + eps) / ((only + kl) + eps);
        let (pk, g, pk_before) = (p[k0] * tr, self.p.gamma / scale, p[k0]);
        let (mut gain, mut moved) = (Vec::new(), Vec::new());
        for &i in &kanji {
            let Some((k, rk)) = stem(scored.get_index(i).unwrap().0, r) else {
                continue;
            };
            let Some(((af, bf), (a, b))) = weigh(&|m| m.notation.get(&PairRef(k, rk)).copied()) else {
                continue;
            };
            let share = pk * p[i] / s; // この語をかなで書いたものと見る、ひらがなの候補の確率
            let m = p[i] + share;
            let new = m * (bf + g * p[i] / m) / ((af + bf) + g);
            gain.push(m - new - share);
            moved.push((i, a, b, p[i]));
            p[i] = new;
        }
        p[k0] += py_sum(gain);
        // 理由は、ひらがなの候補との順が入れ替わったときだけ出す
        let mut kana_n = 0;
        for (i, a, b, before) in moved {
            if before <= pk_before && p[i] > p[k0] {
                why[i].push(format!("漢字書き {b}"));
            } else if before > pk_before && p[i] < p[k0] {
                kana_n = kana_n.max(a);
            }
        }
        if kana_n != 0 {
            why[k0].push(format!("かな書き {kana_n}"));
        }
    }

    /// 確率を順に更新して並べ直す。
    ///
    /// 学習を効かせるのは、その位置で辞書のコストが最良から margin 以内の候補（elig）だけ。
    /// 品詞が合わない候補（「来たら」の位置の名詞「黄」など）は、何度使った語でも上げない。
    /// prev2 は、直前の語が助詞のときだけ、その前の語（ほかは空）。
    fn rerank(&mut self, r: &str, scored: &Scored, prev_surface: &str, prev2: &str) -> Vec<Candidate> {
        let t = self.p.temp;
        // 話題の近さから決めた学習の強さ（回数に掛ける＝強さの数を割る）。文書を分けていれば、文書ごとの近さで
        // 重みづけた回数を使い、強さの数はそのまま（あなたの記録を使うかどうかは、その記録の近さ wg で決める）
        let g = self.gate();
        let wu = self.uni_w(r);
        let wb = if prev_surface.is_empty() { None } else { self.bi_w(prev_surface, r) };
        let gu = wu.as_ref().map_or(g, |w| weighted_gate(w.values()).0);
        let gb = wb.as_ref().map_or(g, |w| weighted_gate(w.values()).0);
        let m = scored.values().map(|v| v.0).fold(f64::INFINITY, f64::min);
        let w: Vec<f64> = scored.values().map(|v| (-(v.0 - m) / t).exp()).collect();
        let z = py_sum(w.iter().copied());
        let mut p: Vec<f64> = w.iter().map(|x| x / z).collect();
        let elig: Vec<usize> =
            scored.values().enumerate().filter(|(_, v)| v.0 - m <= self.p.margin).map(|(i, _)| i).collect();
        let mut why: Vec<Vec<String>> = vec![Vec::new(); scored.len()];

        // 回数 counts（表記と分類 → (数える回数, 理由に出す回数)）で確率を更新する。回数の合計が cap を超えたら
        // cap に縮めて数える。label が空なら理由に出さない
        let update = |p: &mut Vec<f64>,
                      why: &mut Vec<Vec<String>>,
                      counts: &dyn Fn(&str, Cls) -> (f64, u32),
                      strength: f64,
                      cap: f64,
                      label: &str| {
            let count = |i: usize| {
                let (s, v) = scored.get_index(i).unwrap();
                counts(s, v.2)
            };
            let ct = py_sum(elig.iter().map(|&i| count(i).0));
            if ct <= 0.0 {
                return;
            }
            let over = ct > cap;
            let (k, ctf) = if over { (cap / ct, cap) } else { (1.0, ct) };
            let mass = py_sum(elig.iter().map(|&i| p[i]));
            let q: Vec<f64> = elig.iter().map(|&i| p[i] / mass).collect();
            for (j, &i) in elig.iter().enumerate() {
                let (nf, n) = count(i);
                let nf = if over { nf * k } else { nf };
                p[i] = mass * (nf + strength * q[j]) / (ctf + strength);
                if nf > 0.0 && !label.is_empty() {
                    why[i].push(if label == "話題" { label.to_string() } else { format!("{label} {n}") });
                }
            }
        };
        let raw = |c: u32| (c as f64, c);

        // 芯の組：(その前の語・「を」のあと, 「を」だけのあと) の語の芯ごとの回数（基礎の記録にあるのは「を」だけ）
        let mut keys = None;
        if let Some(base) = self.base {
            // 基礎（一般の文章）：辞書の確率を、多くの人の書き方で少しだけ直す。理由の欄には出さない。
            // あなたの記録がある所（この読みの頻度・この直前の語のあと）では使わない（あなたの書き方を一般の書き方で薄めない）。
            // 文の頭のあとの記録も使わない（百科事典の文の頭に多い語は、ふつうの文の頭に多い語と違う）。
            // 直前の語が助詞なら、その前の内容語と助詞のあとの記録を重ねる（「を」のあとだけでは とる は「取る」が多いが、
            // 「写真を」のあとなら「撮る」、のように。直前の語の記録の代わりにすると、回数の少ない記録で強い記録を薄めてしまう）
            // 話題が遠くて学習が弱いとき（近さ < gate_base）は、あなたの記録がある所でも使う
            let gb_ = self.p.gate_base;
            let has_uni = gu >= gb_ && self.user.is_some_and(|m| m.uni.get(r).is_some_and(|u| !u.is_empty()));
            if !has_uni {
                if let Some(c) = base.uni(r) {
                    update(&mut p, &mut why, &|s, cls| raw(c.get(s, cls)), self.p.base_alpha, self.p.base_cap, "");
                }
            }
            let has_bi = gb >= gb_
                && self.user.is_some_and(|m| m.bi.get(&PairRef(prev_surface, r)).is_some_and(|b| !b.is_empty()));
            if !prev_surface.is_empty() && prev_surface != BOS && !has_bi {
                if let Some(c) = base.bi(prev_surface, r) {
                    update(&mut p, &mut why, &|s, cls| raw(c.get(s, cls)), self.p.base_beta, self.p.base_cap_bi, "");
                }
                if let Some(c) = if prev2.is_empty() { None } else { tri_backoff(base, prev2, prev_surface, r) } {
                    update(&mut p, &mut why, &|s, cls| raw(c.get(s, cls)), self.p.base_tri, self.p.base_cap_tri, "");
                }
                if !prev2.is_empty() && self.p.w_key != 0.0 {
                    keys = base.keys(prev2, prev_surface).zip(base.keys("", prev_surface));
                }
            }
        }
        if let Some(user) = self.user {
            // 語の芯ごとの表記（活用形・複合語をまたぐ、広い記録）→ この読みでの頻度 → 直前の語（狭い記録）の順
            let gs = if self.p.gate_style { g } else { 1.0 };
            if gs > 0.0 {
                let rel = if self.multi() { self.rel_gates() } else { None };
                self.notation(user, r, scored, &elig, &mut p, &mut why, gs, rel.as_deref().map(|v| v.as_slice()));
            }
            let inf = f64::INFINITY;
            match &wu {
                Some(w) => {
                    let c = |s: &str, cls| w.get(&SurfClsRef(s, cls)).map_or((0.0, 0), |v| (v.0, v.2));
                    update(&mut p, &mut why, &c, self.p.alpha, inf, "頻度");
                }
                None => {
                    if let (Some(u), true) = (user.uni.get(r), g > 0.0) {
                        if !u.is_empty() {
                            let c = |s: &str, cls| raw(u.get(&SurfClsRef(s, cls)).copied().unwrap_or(0));
                            update(&mut p, &mut why, &c, self.p.alpha / g, inf, "頻度");
                        }
                    }
                }
            }
            let after = format!("「{prev_surface}」のあと");
            match &wb {
                Some(w) => {
                    let c = |s: &str, cls| w.get(&SurfClsRef(s, cls)).map_or((0.0, 0), |v| (v.0, v.2));
                    update(&mut p, &mut why, &c, self.p.beta, inf, &after);
                }
                None => {
                    if !prev_surface.is_empty() && g > 0.0 {
                        if let Some(b) = user.bi.get(&PairRef(prev_surface, r)) {
                            if !b.is_empty() {
                                let c = |s: &str, cls| raw(b.get(&SurfClsRef(s, cls)).copied().unwrap_or(0));
                                update(&mut p, &mut why, &c, self.p.beta / g, inf, &after);
                            }
                        }
                    }
                }
            }
        }
        let keyed: Vec<(usize, String)> = match self.ctx {
            Some(_) => elig
                .iter()
                .filter_map(|&i| word_key(scored.get_index(i).unwrap().0).map(|k| (i, k.to_string())))
                .collect(),
            None => Vec::new(),
        };
        let mut fin: Vec<f64> = p.iter().map(|&x| -t * x.max(1e-300).ln()).collect();
        if let Some((ab, b)) = &keys {
            // 芯の組：log( P(語の芯 | その前の語 を) / P(語の芯 | を) )。活用形をまたいで数えた、何をどうするかの語の選び方
            // （写真 を のあとの とっ は 撮っ、上着 を のあとの き は 着）。送りがなだけが違う候補は、次の語と同じく確率の重みで平均する
            let kk: Vec<(usize, String)> = elig
                .iter()
                .filter_map(|&i| word_key(scored.get_index(i).unwrap().0).map(|k| (i, k.to_string())))
                .collect();
            let (n_ab, n_b) = (ab.get_any("") as f64, b.get_any("") as f64);
            if kk.len() >= 2 && n_ab > 0.0 && n_b > 0.0 {
                let (w, k, cap) = (self.p.w_key, self.p.key_kappa, self.p.key_cap);
                let raw: Vec<f64> = kk
                    .iter()
                    .map(|(_, key)| {
                        let q = b.get_any(key) as f64 / n_b;
                        // 助詞のあとにも出ない芯は、その前の語のあとにも出ない（どちらも回数 0）。比は q によらない
                        let lr = if q > 0.0 {
                            ((ab.get_any(key) as f64 + k * q) / (n_ab + k) / q).ln()
                        } else {
                            (k / (n_ab + k)).ln()
                        };
                        w * lr.clamp(-cap, cap)
                    })
                    .collect();
                let kv = skeleton_avg(&kk, &raw, &p);
                let kmax = kv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let label = format!("「{prev2}{prev_surface}」のあと");
                for (j, (i, _)) in kk.iter().enumerate() {
                    fin[*i] -= t * kv[j];
                    if kv[j] > 0.0 && kv[j] == kmax {
                        why[*i].push(label.clone());
                    }
                }
                // ひらがなの候補は、いちばん合う語をかなで書いたものと見る（かなで書くか漢字で書くかは、この組では決めない）
                if let Some(k0) = scored.get_index_of(r) {
                    fin[k0] -= t * kmax;
                }
            }
        }
        if let (Some(nx), true) = (self.next.as_ref(), self.uses_next()) {
            // 次の語：候補のあとに次の区切りの語が一般の文章で出やすいか（奥 場所 より 置く 場所）。
            // 送りがなだけが違う候補・ひらがなの候補は、話題と同じく確率の重みで平均する（書き方は次の語では決めない）
            let nk: Vec<(usize, String)> = elig
                .iter()
                .filter_map(|&i| word_key(scored.get_index(i).unwrap().0).map(|k| (i, k.to_string())))
                .collect();
            if nk.len() >= 2 {
                let (w, wk) = (self.p.w_next, self.p.w_key_next);
                let raw: Vec<f64> = nk
                    .iter()
                    .map(|(i, _)| {
                        let c = scored.get_index(*i).unwrap().0;
                        w * self.next_lr(c) + wk * self.next_key_lr(c)
                    })
                    .collect();
                let nv = skeleton_avg(&nk, &raw, &p);
                let nmax = nv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // 理由の欄：次の語（次が助詞なら、助詞とその次の語）の前
                let label = match (nx.2, self.next2.as_ref()) {
                    (Cls::P, Some((_, s2))) => format!("「{}{s2}」の前", nx.1),
                    _ => format!("「{}」の前", nx.1),
                };
                for (j, (i, _)) in nk.iter().enumerate() {
                    fin[*i] -= t * nv[j];
                    if nv[j] > 0.0 && nv[j] == nmax {
                        why[*i].push(label.clone());
                    }
                }
                if let Some(k0) = scored.get_index_of(r) {
                    let pw = py_sum(nk.iter().map(|(i, _)| p[*i]));
                    if pw > 0.0 {
                        fin[k0] -= t * py_sum(nk.iter().zip(&nv).map(|((i, _), v)| p[*i] * v)) / pw;
                    }
                }
            }
        }
        if keyed.len() >= 2 {
            let ctx = self.ctx.unwrap();
            let (wt, wb) = (self.p.w_topic, self.p.w_base_topic);
            // 話題は、あなたの記録の分と基礎の分を重みをつけて足したもの
            let tv: Vec<f64> = keyed.iter().map(|(_, k)| wt * self.topic(k)).collect();
            let mut raw: Vec<f64> = keyed.iter().map(|(_, k)| wb * self.base_topic(k)).collect();
            if self.p.w_emb != 0.0 {
                // 語のベクトル：ベクトルのある候補の近さの平均からの差を足す（ベクトルのない候補は平均と同じ、つまり 0）。
                // かな・カタカナの候補（熊 と クマ）は同じ語の書き方の違いなので、近さでは比べない。
                // 1 字の語の芯（取・撮）はいろいろな語の一部なのでベクトルがぼやける。これも比べない。
                // いちばん確かな候補にベクトルがなければ使わない（測れない答えを、測れる候補どうしの差でひっくり返さない）
                let ev: Vec<Option<f64>> = keyed
                    .iter()
                    .map(|(i, k)| {
                        let s = scored.get_index(*i).unwrap().0;
                        if k.chars().count() >= 2 && has_kanji(s) {
                            self.emb(k)
                        } else {
                            None
                        }
                    })
                    .collect();
                let have: Vec<f64> = ev.iter().flatten().copied().collect();
                let mut top = 0;
                for i in 1..p.len() {
                    if p[i] > p[top] {
                        top = i;
                    }
                }
                if have.len() >= 2 && keyed.iter().zip(&ev).any(|((i, _), e)| *i == top && e.is_some()) {
                    let mean = py_sum(have.iter().copied()) / have.len() as f64;
                    for (x, e) in raw.iter_mut().zip(&ev) {
                        *x += self.p.w_emb * (e.unwrap_or(mean) - mean);
                    }
                }
            }
            // 送りがなだけが違う候補（受け付け・受付）は同じ語の書き方の違いなので、どちらで書くかは基礎の話題では決めない。
            // 骨組みが同じ候補どうしは、基礎の話題を確率の重みで平均したものにする
            let bv = skeleton_avg(&keyed, &raw, &p);
            let cv: Vec<f64> = keyed.iter().map(|(_, k)| ctx.weights.get(k.as_str()).copied().unwrap_or(0.0)).collect();
            let tmax = tv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let bmax = bv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let cmax = cv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (j, (i, _)) in keyed.iter().enumerate() {
                // 文脈に合う候補・いま書いている文書にもう出た語を上げる（区切り方は変えない）
                fin[*i] -= t * (tv[j] + bv[j]) + self.p.w_cache * cv[j];
                if tv[j] > 0.0 && tv[j] == tmax {
                    why[*i].push("話題".to_string());
                }
                if bv[j] > 0.0 && bv[j] == bmax {
                    why[*i].push("文脈".to_string());
                }
                if cv[j] > 0.0 && cv[j] == cmax {
                    why[*i].push("文書に既出".to_string());
                }
            }
            // ひらがなの候補（語の芯がないので話題を測れない）は、漢字の候補の話題・繰り返しを確率の重みで平均したもの。
            // かなと漢字は同じ語の書き方の違いなので、どちらで書くかは話題では決めない
            if let Some(k0) = scored.get_index_of(r) {
                let pw = py_sum(keyed.iter().map(|(i, _)| p[*i]));
                if pw > 0.0 {
                    let at = py_sum(keyed.iter().zip(&tv).map(|((i, _), v)| p[*i] * v)) / pw;
                    let ab = py_sum(keyed.iter().zip(&bv).map(|((i, _), v)| p[*i] * v)) / pw;
                    let ac = py_sum(keyed.iter().zip(&cv).map(|((i, _), v)| p[*i] * v)) / pw;
                    fin[k0] -= t * (at + ab) + self.p.w_cache * ac;
                }
            }
        }
        let mut order: Vec<usize> = (0..scored.len()).collect();
        order.sort_by(|&a, &b| fin[a].partial_cmp(&fin[b]).unwrap()); // 安定な並べ替え（同点は先に入れた順）
        order
            .into_iter()
            .map(|i| {
                let (s, v) = scored.get_index(i).unwrap();
                Candidate { surface: s.clone(), score: fin[i], rid: v.1, cls: v.2, why: why[i].join("・") }
            })
            .collect()
    }
}

/// 直前の語の印から、記録を引くときの印と「文の頭か」「接尾語が来ないか（文の頭・読点のあと）」を出す
/// （<MID>・<CMA> は記録では <BOS> と同じに扱う。直前の語がわからないことは同じなので。ただし文の頭ではない）。
fn split_prev(prev: &str) -> (&str, bool, bool) {
    match prev {
        MID => (BOS, false, false),
        CMA => (BOS, false, true),
        _ => (prev, prev == BOS, prev == BOS),
    }
}

/// 1 段目の語の組：一般の文章でよく続く語の組を、道のコストから引く（区切り方を直す。例：朝から雨が降る の 降る｜そう）。
///
/// 今の節の語 c が内容語のときだけ見る（どちらも内容語の組と、前の語 p が助詞の組）。機能語どうしの組（上に・して）は
/// 辞書の品詞のつながりがもう見ているので、足すと短い語に細かく割る道が上がりすぎる。
/// - p が内容語：log( P(c | p) / P(c) )。P(c | p) = (p のあとに c が出た回数 − d + κ P(c)) / (p の回数 + κ)
/// - p が助詞：その前の節の語 p2（p に着くいちばん良い道の 1 つ前）とで、log( P(c | p2 p) / P(c | p) ) × seg_tri。
///   P(c | p2 p) = (p2 p のあとに c が出た回数 − d + κ P(c | p)) / (p2 のあとに p が出た回数 + κ)
///
/// d は seg_disc。回数から d を引いて残らない組と、記録のない組は中立の 0。それぞれ ±seg_base_cap まで。
/// 内容語・助詞かは、一般の文章でその読み・表記がいちばん多く使われた品詞で決める（辞書には名詞の「の」もあるので）。
/// あなたの記録にその読みの語がある節は、今の語として見ない（そこはあなたの使い方の分＝seg_w に任せる。
/// 一般の文章の組で、あなたがいつも書く区切り方を崩さないように）。
struct SegLm<'b> {
    base: &'b BaseModel,
    /// 強さ（× temp）
    w: f64,
    w_tri: f64,
    kappa: f64,
    disc: f64,
    cap: f64,
    total: f64,
    /// 節ごと：読み・前の語としての回数（表記の回数）・今の語としての回数（その読みでの回数）・品詞の分類
    reads: Vec<String>,
    n_prev: Vec<u32>,
    n_cur: Vec<u32>,
    cls: Vec<Cls>,
}

impl<'b> SegLm<'b> {
    /// sys_cls：辞書の ID ごとの品詞の分類。
    fn new(
        base: Option<&'b BaseModel>,
        user: Option<&UserModel>,
        p: &Params,
        sys_cls: &[Cls],
        reading: &str,
        chars: &[usize],
        nodes: &[Node],
    ) -> Option<SegLm<'b>> {
        let base = base.filter(|b| p.seg_base != 0.0 && b.total_count() > 0)?;
        let n = nodes.len();
        let (mut reads, mut n_prev, mut n_cur, mut cls) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        // 同じ読みの節は続いて並ぶので、読みの記録は読みが変わったときだけ引く
        let mut span = (usize::MAX, usize::MAX);
        let mut uni: Option<Counts<'b>> = None;
        let mut read = String::new();
        let mut mine = false;
        for nd in nodes {
            if (nd.start, nd.end) != span {
                span = (nd.start, nd.end);
                read = reading[chars[nd.start]..chars[nd.end]].to_string();
                uni = base.uni(&read);
                mine = user.is_some_and(|u| u.uni.get(read.as_str()).is_some_and(|x| !x.is_empty()));
            }
            // 記録がなければ辞書の品詞（左 ID から）
            let c = uni.as_ref().and_then(|u| u.top_cls(&nd.surface)).unwrap_or(sys_cls[nd.lid as usize]);
            let content = c.is_content();
            n_prev.push(if content || c == Cls::P { base.surface_count(&nd.surface) } else { 0 });
            n_cur.push(if content && !mine { uni.as_ref().map_or(0, |u| u.get_any(&nd.surface)) } else { 0 });
            reads.push(read.clone());
            cls.push(c);
        }
        Some(SegLm {
            base,
            w: p.seg_base * p.temp,
            w_tri: p.seg_tri,
            kappa: p.seg_kappa,
            disc: p.seg_disc,
            cap: p.seg_base_cap,
            total: base.total_count() as f64,
            reads,
            n_prev,
            n_cur,
            cls,
        })
    }

    /// 位置 i で始まる節（starts）ごとに、i で終わる節（ends の何番目か）からの道のコストの足し分。0 のものは入れない。
    fn adds(&self, ends: &[usize], starts: &[usize], nodes: &[Node], back: &[usize]) -> Vec<Vec<(usize, f64)>> {
        let (k, d, cap) = (self.kappa, self.disc, self.cap);
        // 前の節を表記ごとにまとめる（出てきた順。数えた回数がない語・内容語でも助詞でもない語は除く）
        let mut groups: IndexMap<&str, Vec<usize>> = IndexMap::new();
        for (pi, &p) in ends.iter().enumerate() {
            if self.n_prev[p] != 0 {
                groups.entry(nodes[p].surface.as_str()).or_default().push(pi);
            }
        }
        let mut out = vec![Vec::new(); starts.len()];
        if groups.is_empty() {
            return out;
        }
        // 今の節は読みごとに続いて並ぶ。読みごとに、今の語が内容語の節だけ
        let mut ci0 = 0;
        while ci0 < starts.len() {
            let end = nodes[starts[ci0]].end;
            let ci1 = ci0 + starts[ci0..].iter().take_while(|&&c| nodes[c].end == end).count();
            let cur: Vec<usize> = (ci0..ci1).filter(|&ci| self.n_cur[starts[ci]] != 0).collect();
            ci0 = ci1;
            if cur.is_empty() {
                continue;
            }
            let rc = self.reads[starts[cur[0]]].as_str();
            for (sp, pis) in &groups {
                let Some(counts) = self.base.bi(sp, rc) else { continue };
                let np = self.n_prev[ends[pis[0]]] as f64;
                for &ci in &cur {
                    let c = starts[ci];
                    let scur = nodes[c].surface.as_str();
                    let npc = counts.get_any(scur) as f64;
                    if npc <= d {
                        continue;
                    }
                    let pc = self.n_cur[c] as f64 / self.total;
                    let pcp = (npc - d + k * pc) / (np + k);
                    for &pi in pis {
                        let p = ends[pi];
                        let lr = if self.cls[p].is_content() {
                            (pcp / pc).ln().clamp(-cap, cap)
                        } else {
                            let p2 = back[p];
                            if p2 == 0 || self.w_tri == 0.0 {
                                continue;
                            }
                            let Some((s2, t)) = tri_backoff_at(self.base, &nodes[p2].surface, sp, rc) else { continue };
                            let n3 = t.get_any(scur) as f64;
                            if n3 <= d {
                                continue;
                            }
                            let n2p = self.base.bi(s2, &self.reads[p]).map_or(0, |x| x.get_any(sp)) as f64;
                            self.w_tri * ((n3 - d + k * pcp) / (n2p + k) / pcp).ln().clamp(-cap, cap)
                        };
                        if lr != 0.0 {
                            out[ci].push((pi, -self.w * lr));
                        }
                    }
                }
            }
        }
        out
    }
}

/// 助詞の前の内容語と助詞のあとの記録を探す。辞書の 1 語（お土産・朝から雨）は、基礎の記録（形態素解析の短い単位で
/// 数えた）にないことがあるので、なければ漢字かカタカナで始まる後ろの部分（土産・雨）で、長いほうから探す。
fn tri_backoff<'b>(base: &'b BaseModel, prev2: &str, prev: &str, r: &str) -> Option<Counts<'b>> {
    tri_backoff_at(base, prev2, prev, r).map(|x| x.1)
}

/// tri_backoff と同じ。見つかった、その前の語（後ろの部分のこともある）も返す。
fn tri_backoff_at<'b, 's>(base: &'b BaseModel, prev2: &'s str, prev: &str, r: &str) -> Option<(&'s str, Counts<'b>)> {
    base.tri(prev2, prev, r).map(|t| (prev2, t)).or_else(|| {
        prev2.char_indices().skip(1).find_map(|(i, c)| {
            if is_kanji_or_kata(c) {
                base.tri(&prev2[i..], prev, r).map(|t| (&prev2[i..], t))
            } else {
                None
            }
        })
    })
}

/// 送りがなだけが違う候補（骨組みが同じ候補。受け付け・受付）どうしは、値 raw を確率 p の重みで平均したものにする。
/// keyed：(候補の番号, 語の芯)。
fn skeleton_avg(keyed: &[(usize, String)], raw: &[f64], p: &[f64]) -> Vec<f64> {
    let sk: Vec<String> = keyed.iter().map(|(_, k)| skeleton(k)).collect();
    (0..keyed.len())
        .map(|j| {
            let g: Vec<usize> = (0..keyed.len()).filter(|&i| sk[i] == sk[j]).collect();
            let pw = py_sum(g.iter().map(|&i| p[keyed[i].0]));
            if g.len() == 1 || pw <= 0.0 {
                raw[j]
            } else {
                py_sum(g.iter().map(|&i| p[keyed[i].0] * raw[i])) / pw
            }
        })
        .collect()
}

/// 網の節（読みの i 文字目から end 文字目までの 1 語）。
/// 1 段目を前から進めた途中の値（viterbi）：節ごとのいちばん小さいコストとその前の節、字ごとにそこで終わる節。
struct Forward {
    total: Vec<f64>,
    back: Vec<usize>,
    ends: Vec<Vec<usize>>,
}

struct Node {
    start: usize,
    end: usize,
    lid: u16,
    rid: u16,
    cost: f64,
    surface: String,
}

pub struct Converter<'a> {
    pub sys: &'a SystemDictionary,
    pub user: Option<&'a UserModel>,
    /// 基礎の記録（一般の文章から学んだもの）
    pub base: Option<&'a BaseModel>,
    /// 文字の言語モデル（文全体を選び直すのに使う）
    pub lm: Option<&'a CharLm>,
    /// zenz（文全体の選び直しで残った候補に点をつける）
    pub zenz: Option<&'a Zenz>,
    /// 文字の GPT-2（次の語の予測で、上位の候補に点をつける）
    pub gpt: Option<&'a CharGpt>,
    pub params: Params,
}

/// 選んだ組み合わせ（区切りごとの候補の番号）の候補を、各区切りの 1 位にする（ほかの候補の順はそのまま）。
fn put_first(segs: &mut [Segment], picks: &[usize]) {
    for (s, &j) in segs.iter_mut().zip(picks) {
        if j > 0 {
            let c = s.candidates.remove(j);
            s.surface = c.surface.clone();
            s.candidates.insert(0, c);
        }
    }
}

/// 区切り 1 つ：読みの（始めの字, 終わりの字, 左 ID）。
type Span = (usize, usize, u16);

/// 書かせた文を当てはめる道の 1 歩：(コスト, 右 ID, 前の場所, 左 ID, 表記)。
type Step = (f64, u16, usize, u16, String);

/// zenz で選んだもの：組み合わせの番号か、書かせた文に当てはめて作り直した区切り。
enum Pick {
    Hyp(usize),
    Gen(Vec<Segment>),
}

/// 変換している読みのこと（choose_zenz に渡す）。
struct Sent<'s> {
    reading: &'s str,
    chars: &'s [usize],
    prev: &'s str,
    bos: bool,
    eos: bool,
    n_keep: usize,
}

/// 2 つの文の違うところの数：字の最長共通部分列で合わせ、合わない字の続き（どちらかの側だけでも）を 1 つと数える。
fn n_changes(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    let w = m + 1;
    // l[i * w + j] = a[i..] と b[j..] の最長共通部分列の長さ
    let mut l = vec![0u32; (n + 1) * w];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            l[i * w + j] =
                if a[i] == b[j] { l[(i + 1) * w + j + 1] + 1 } else { l[(i + 1) * w + j].max(l[i * w + j + 1]) };
        }
    }
    let (mut i, mut j, mut k, mut open) = (0, 0, 0, false);
    while i < n || j < m {
        if i < n && j < m && a[i] == b[j] && l[i * w + j] == l[(i + 1) * w + j + 1] + 1 {
            i += 1;
            j += 1;
            open = false;
            continue;
        }
        if !open {
            k += 1;
            open = true;
        }
        if j >= m || (i < n && l[(i + 1) * w + j] >= l[i * w + j + 1]) {
            i += 1;
        } else {
            j += 1;
        }
    }
    k
}

impl<'a> Converter<'a> {
    pub fn new(sys: &'a SystemDictionary, user: Option<&'a UserModel>, params: Params) -> Converter<'a> {
        Converter { sys, user, base: None, lm: None, zenz: None, gpt: None, params }
    }

    /// 基礎の記録（一般の文章から学んだもの）を使う。
    pub fn with_base(mut self, base: Option<&'a BaseModel>) -> Converter<'a> {
        self.base = base;
        self
    }

    /// 文字の GPT-2（次の語の予測に使う）を使う。
    pub fn with_gpt(mut self, gpt: Option<&'a CharGpt>) -> Converter<'a> {
        self.gpt = gpt;
        self
    }

    /// 文字の言語モデル（文全体を選び直すのに使う）を使う。
    pub fn with_lm(mut self, lm: Option<&'a CharLm>) -> Converter<'a> {
        self.lm = lm;
        self
    }

    /// zenz（文全体の選び直しで残った候補に点をつける。文字の言語モデルがあるときだけ効く）を使う。
    pub fn with_zenz(mut self, zenz: Option<&'a Zenz>) -> Converter<'a> {
        self.zenz = zenz;
        self
    }

    /// 文全体の選び直しに使う言語モデル（使わないなら None）。
    fn active_lm(&self) -> Option<&'a CharLm> {
        let p = &self.params;
        self.lm.filter(|_| p.use_lm && p.lm_w != 0.0 && p.lm_cands >= 2 && p.lm_beam >= 1)
    }

    /// zenz（使わないなら None）。
    fn active_zenz(&self) -> Option<&'a Zenz> {
        let p = &self.params;
        self.zenz.filter(|_| p.use_zenz && p.zenz_w != 0.0 && p.zenz_cands >= 2)
    }

    // ---- 変換 ---------------------------------------------------------

    /// 読みを変換する。prev：直前の語の印（user_model::prev_marker。文の頭なら <BOS>、数字のあとなら <NUM>、
    /// 文の途中なら <MID>）。
    /// 語どうしのつながりのコスト（左の語の右 ID、右の語の左 ID）。数のすぐあとに助数詞が続くなら num_ctr を引く。
    #[inline]
    pub(crate) fn link(&self, rid: u16, lid: u16) -> i32 {
        let c = self.sys.conn(rid, lid);
        if self.params.num_ctr != 0 && self.sys.num[rid as usize] && self.sys.ctr[lid as usize] {
            c - self.params.num_ctr
        } else {
            c
        }
    }

    pub fn convert(&self, reading: &str, ctx: Option<&Context>, n_candidates: usize, prev: &str) -> Vec<Segment> {
        let mut sc = Scorer::new(self, ctx);
        let chars: Vec<usize> = reading.char_indices().map(|(b, _)| b).chain([reading.len()]).collect();
        let at_bos = prev == BOS;
        let (prev, start, no_suf) = split_prev(prev);
        sc.no_suf = no_suf && (start || self.params.comma_suf_noun);
        let (nodes, starts) = self.lattice(&mut sc, reading, &chars, prev);
        let seg_lm = SegLm::new(sc.base, sc.user, &self.params, &self.sys.cls, reading, &chars, &nodes);
        let (path, cost, fwd) = match self.viterbi(&nodes, &starts, seg_lm.as_ref(), start, None, None) {
            Some((p, c, f)) => (p, c, Some(f)),
            None => (Vec::new(), 0.0, None),
        };
        let lm = self.active_lm();
        // 選び直すときは、見る数だけ候補を出しておき、あとで n_candidates に切る
        let n_keep = if lm.is_some() { n_candidates.max(self.params.lm_cands) } else { n_candidates };
        let spans_of = |path: &[usize]| -> Vec<Span> {
            path.iter().map(|&nd| (nodes[nd].start, nodes[nd].end, nodes[nd].lid)).collect()
        };
        let mut segs = self.build(&mut sc, reading, &chars, &spans_of(&path), None, prev, n_keep).unwrap_or_default();
        if let Some(lm) = lm {
            let eos = reading.ends_with(['。', '！', '？', '!', '?']);
            let known = sc.known_tops(&segs);
            let hyps = self.choose_sentence(lm, &known, &segs, at_bos, eos);
            let p = &self.params;
            // 別の区切り方で選んだ文（値, 文, 区切り。選んだ候補を 1 位にしてある）
            let mut alts: Vec<(f64, String, Vec<Segment>)> = Vec::new();
            if p.resel_alts > 0 && !hyps.is_empty() {
                let mut paths: Vec<(Vec<usize>, f64)> = Vec::new();
                for &nd in &path {
                    let ban = (nodes[nd].start, nodes[nd].end);
                    if let Some((q, c, _)) = self.viterbi(&nodes, &starts, seg_lm.as_ref(), start, Some(ban), fwd.as_ref()) {
                        let same = |a: &[usize]| {
                            a.len() == q.len()
                                && a.iter().zip(&q).all(|(&x, &y)| (nodes[x].start, nodes[x].end) == (nodes[y].start, nodes[y].end))
                        };
                        if c - cost <= p.resel_margin && !paths.iter().any(|(a, _)| same(a)) {
                            paths.push((q, c));
                        }
                    }
                }
                paths.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                paths.truncate(p.resel_alts);
                let text_of = |segs: &[Segment], picks: &[usize]| -> String {
                    segs.iter().zip(picks).map(|(s, &j)| s.candidates[j].surface.as_str()).collect()
                };
                let top = text_of(&segs, &hyps[0].1);
                let mine = self.known_spans(&mut sc, &segs, &hyps[0].1);
                let multi = sc.multi();
                let gate = sc.gate();
                for (q, c) in paths {
                    let Some(mut sg) = self.build(&mut sc, reading, &chars, &spans_of(&q), None, prev, n_keep) else {
                        continue;
                    };
                    let kn = sc.known_tops(&sg);
                    let Some((v, picks)) = self.choose_sentence(lm, &kn, &sg, at_bos, eos).into_iter().next() else {
                        continue;
                    };
                    let t = text_of(&sg, &picks);
                    if t == top {
                        continue;
                    }
                    let theirs = self.known_spans(&mut sc, &sg, &picks);
                    let lost: Vec<f64> = mine.iter().filter(|k| !theirs.iter().any(|x| x.0 == k.0)).map(|k| k.1).collect();
                    let lost = if multi { py_sum(lost) } else { gate * lost.len() as f64 };
                    let v = v - p.resel_w * (c - cost) / p.temp - p.resel_user * lost;
                    put_first(&mut sg, &picks);
                    alts.push((v, t, sg));
                }
            }
            let mut pick = Pick::Hyp(0);
            let mut zenz_done = false;
            if let Some(z) = self.active_zenz() {
                if (hyps.len() >= 2 || (p.zenz_gen > 0 && !hyps.is_empty()) || !alts.is_empty())
                    && reading.chars().count() >= p.zenz_min
                {
                    let sent = Sent { reading, chars: &chars, prev, bos: at_bos, eos, n_keep };
                    pick = self.choose_zenz(z, &mut sc, lm, ctx, &sent, &segs, &hyps, std::mem::take(&mut alts));
                    zenz_done = true;
                }
            }
            if !zenz_done {
                // zenz なし：いちばんの区切り方の文と、別の区切り方の文のうち、値がいちばん高いもの（同じなら先のもの）
                let mut bv = hyps.first().map_or(f64::NEG_INFINITY, |h| h.0);
                let mut bi = None;
                for (i, a) in alts.iter().enumerate() {
                    if a.0 > bv {
                        bv = a.0;
                        bi = Some(i);
                    }
                }
                if let Some(i) = bi {
                    pick = Pick::Gen(alts.swap_remove(i).2);
                }
            }
            match pick {
                Pick::Hyp(i) => {
                    if let Some((_, picks)) = hyps.get(i) {
                        put_first(&mut segs, picks);
                    }
                }
                Pick::Gen(g) => segs = g,
            }
            for s in &mut segs {
                s.candidates.truncate(n_candidates);
            }
        }
        segs
    }

    /// 区切り方 spans で、区切りごとの候補を並べる。文脈があれば 2 回並べ直す。2 回目は、1 回目に選んだほかの
    /// 区切りの語（熱帯魚を かんしょう する の 熱帯魚）も話題の手がかりにする（その区切り自身の語は入れない。
    /// 1 回目の答えを自分で強めないように）。次の語を見るときも 2 回（2 回目に、1 回目に選んだ次の区切りの語を見る）。
    /// force があれば、区切りごとにその表記を 1 位にする（候補になければ None）。
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        sc: &mut Scorer<'_>,
        reading: &str,
        chars: &[usize],
        spans: &[Span],
        force: Option<&[String]>,
        prev: &str,
        n_keep: usize,
    ) -> Option<Vec<Segment>> {
        let slice = |s: usize, e: usize| &reading[chars[s]..chars[e]];
        sc.set_local(Vec::new());
        sc.next = None;
        sc.next2 = None;
        let mut segs = Vec::with_capacity(spans.len());
        let passes = if (sc.ctx.is_some() || sc.uses_next()) && spans.len() >= 2 { 2 } else { 1 };
        let mut keys: Vec<Option<String>> = Vec::new();
        let mut first: Vec<(String, String, Cls)> = Vec::new();
        for pass in 0..passes {
            segs.clear();
            // 直前の語と、その前の語（はじめは無い）
            let (mut prev_rid, mut prev_surface, mut prev2) = (0u16, prev.to_string(), String::new());
            for (k, &(st, en, _)) in spans.iter().enumerate() {
                if pass == 1 && sc.uses_next() {
                    sc.next = first.get(k + 1).cloned();
                    sc.next2 = first.get(k + 2).map(|x| (x.0.clone(), x.1.clone()));
                }
                if pass == 1 && sc.ctx.is_some() {
                    let others = keys.iter().enumerate().filter(|&(j, _)| j != k).filter_map(|(_, x)| x.clone());
                    let mut local: Vec<String> = Vec::new();
                    for x in others {
                        if !local.contains(&x) {
                            local.push(x);
                        }
                    }
                    sc.set_local(local);
                }
                let next_lid = spans.get(k + 1).map(|x| x.2).unwrap_or(0);
                let r = slice(st, en);
                let mut cands = self.candidates(sc, r, prev_rid, &prev_surface, &prev2, next_lid);
                if let Some(&(ns, ne, _)) = spans.get(k + 1) {
                    self.lift_numbers(sc, &mut cands, r, spans[k].2, slice(ns, ne), next_lid);
                }
                if let Some(f) = force {
                    let i = cands.iter().position(|c| c.surface == f[k])?;
                    let c = cands.remove(i);
                    cands.insert(0, c);
                }
                prev_rid = cands[0].rid;
                prev2 = std::mem::replace(&mut prev_surface, cands[0].surface.clone());
                segs.push(Segment {
                    reading: r.to_string(),
                    surface: cands[0].surface.clone(),
                    candidates: cands.into_iter().take(n_keep).collect(),
                });
            }
            if pass == 0 && passes == 2 {
                first = segs.iter().map(|s| (s.reading.clone(), s.surface.clone(), s.candidates[0].cls)).collect();
                keys = segs
                    .iter()
                    .map(|s| {
                        let c = &s.candidates[0];
                        if c.cls.is_content() {
                            word_key(&c.surface).map(str::to_string)
                        } else {
                            None
                        }
                    })
                    .collect();
            }
        }
        Some(segs)
    }

    /// zenz で選ぶ：文全体の選び直しで残った組み合わせの上位 zenz_cands 個と、zenz に読みから書かせた文
    /// （zenz_gen 個のビームの上位 zenz_gen_take 個。読みの区切りと候補に当てはまるものだけ）に、zenz の
    /// log P(文 | 読み, 左の文脈) × zenz_w を足し、いちばん高いもの（同じなら先のもの）を選ぶ。
    /// 書かせた文の値は、いちばんの組み合わせの値に、文字の言語モデルの差（lm_w × ln P の差）を足し、
    /// 違うところ（n_changes）1 つごとに zenz_gen_change を引き、いちばんの組み合わせの、あなたの記録にある
    /// 書き方の区切りを変えるなら 1 つごとに zenz_gen_user を引いたもの（書かせた文が組み合わせの下のほうに
    /// あれば、その組み合わせの値を使う）。文脈がなければ（ctx が None）、左の文脈なしで聞く。
    /// 文字の GPT-2（with_gpt）があれば、さらに log P(文 | <s> 左の文章 conv_gpt_ctx 字) × conv_gpt_w も足す
    /// （zenz は読みに合うか、文字の GPT-2 は左の文章に続く文として自然か。同音の語の意味の取り違えに効く）。
    #[allow(clippy::too_many_arguments)]
    fn choose_zenz(
        &self,
        z: &Zenz,
        sc: &mut Scorer<'_>,
        lm: &CharLm,
        ctx: Option<&Context>,
        sent: &Sent<'_>,
        segs: &[Segment],
        hyps: &[(f64, Vec<usize>)],
        alts: Vec<(f64, String, Vec<Segment>)>,
    ) -> Pick {
        let p = &self.params;
        let multi = sc.multi();
        let gate = sc.gate();
        let text_of = |picks: &[usize]| -> String {
            segs.iter().zip(picks).map(|(s, &j)| s.candidates[j].surface.as_str()).collect()
        };
        let all: Vec<String> = hyps.iter().map(|(_, picks)| text_of(picks)).collect();
        let nk = hyps.len().min(p.zenz_cands);
        // (値, 組み合わせの番号（書かせた文なら None）, 文)
        let mut opts: Vec<(f64, Option<usize>, String)> =
            (0..nk).map(|i| (hyps[i].0, Some(i), all[i].clone())).collect();
        let left = ctx.map(|c| last_chars(&c.text, p.zenz_ctx)).unwrap_or("");
        let mut gens: Vec<Vec<Segment>> = Vec::new();
        if p.zenz_gen > 0 && p.zenz_gen_take > 0 {
            let hist = if sent.bos { vec![charlm::BOS] } else { Vec::new() };
            let lp = |t: &str| {
                let (h, v) = lm.extend(&hist, t);
                if sent.eos {
                    v + lm.logp(&h, charlm::EOS)
                } else {
                    v
                }
            };
            let lp0 = lp(&all[0]);
            // いちばんの組み合わせで、あなたの記録にある書き方の区切り（始めの字, 終わりの字, 表記, その記録の話題の近さ）
            let mut known: Vec<(usize, usize, &str, f64)> = Vec::new();
            let mut at = 0;
            for (sg, &j) in segs.iter().zip(&hyps[0].1) {
                let n = sg.reading.chars().count();
                let sf = sg.candidates[j].surface.as_str();
                if let Some((g, _)) = sc.surface_gate(&sg.reading, sf) {
                    known.push((at, at + n, sf, g));
                }
                at += n;
            }
            for t in z.generate(sent.reading, left, p.zenz_gen, p.zenz_gen_take) {
                if opts.iter().any(|o| o.2 == t) {
                    continue;
                }
                if let Some(i) = all.iter().position(|a| *a == t) {
                    opts.push((hyps[i].0, Some(i), t));
                    continue;
                }
                let Some((spans, surfs)) = self.align(sc, sent.reading, sent.chars, &t) else { continue };
                let Some(g) = self.build(sc, sent.reading, sent.chars, &spans, Some(&surfs), sent.prev, sent.n_keep)
                else {
                    continue;
                };
                let lost: Vec<f64> = known
                    .iter()
                    .filter(|&&(a, b, sf, _)| !spans.iter().zip(&surfs).any(|(x, y)| x.0 == a && x.1 == b && y == sf))
                    .map(|k| k.3)
                    .collect();
                // 文書を分けていなければ 近さ × 失った数、分けていれば、失った記録の近さの和
                let lost = if multi { py_sum(lost) } else { gate * lost.len() as f64 };
                let v = hyps[0].0 + p.lm_w * LN_10 * (lp(&t) - lp0)
                    - p.zenz_gen_change * n_changes(&all[0], &t) as f64
                    - p.zenz_gen_user * lost;
                opts.push((v, None, t));
                gens.push(g);
            }
        }
        // 別の区切り方で選んだ文（書かせた文と同じなら、書かせた文の値のまま）
        for (v, t, g) in alts {
            if !opts.iter().any(|o| o.2 == t) {
                opts.push((v, None, t));
                gens.push(g);
            }
        }
        let texts: Vec<String> = opts.iter().map(|o| o.2.clone()).collect();
        let zs = z.score(sent.reading, left, &texts);
        let gs = match self.gpt {
            Some(g) if p.conv_gpt_w != 0.0 => {
                g.score(ctx.map(|c| last_chars(&c.text, p.conv_gpt_ctx)).unwrap_or(""), &texts)
            }
            _ => vec![0.0; texts.len()],
        };
        let mut best = 0;
        let mut bv = f64::NEG_INFINITY;
        for (i, ((o, zv), gv)) in opts.iter().zip(&zs).zip(&gs).enumerate() {
            let x = o.0 + p.zenz_w * zv + p.conv_gpt_w * gv;
            if x > bv {
                bv = x;
                best = i;
            }
        }
        match opts[best].1 {
            Some(i) => Pick::Hyp(i),
            None => {
                let k = opts[..best].iter().filter(|o| o.1.is_none()).count();
                Pick::Gen(gens.swap_remove(k))
            }
        }
    }

    /// 選んだ候補 picks のうち、あなたの記録にある書き方の区切り：((始めの字, 終わりの字, 表記), その記録の話題の近さ)。
    fn known_spans(
        &self,
        sc: &mut Scorer<'_>,
        segs: &[Segment],
        picks: &[usize],
    ) -> Vec<((usize, usize, String), f64)> {
        let mut out = Vec::new();
        let mut at = 0;
        for (sg, &j) in segs.iter().zip(picks) {
            let n = sg.reading.chars().count();
            let sf = &sg.candidates[j].surface;
            if let Some((g, _)) = sc.surface_gate(&sg.reading, sf) {
                out.push(((at, at + n, sf.clone()), g));
            }
            at += n;
        }
        out
    }

    /// zenz が書いた文 text を、読みの区切り方と、区切りごとの候補（辞書の語・ひらがな・カタカナ）に当てはめる。
    /// 当てはまる区切り方のうち、辞書のコストとつながりのコストの和（ビタビ法。かなのままの書き方は 10000）が
    /// いちばん小さいものの区切りと表記を返す。当てはまらなければ None（読みと合わない文）。
    fn align(
        &self,
        sc: &mut Scorer<'_>,
        reading: &str,
        chars: &[usize],
        text: &str,
    ) -> Option<(Vec<Span>, Vec<String>)> {
        let n = chars.len() - 1;
        let tb: Vec<usize> = text.char_indices().map(|(b, _)| b).chain([text.len()]).collect();
        let m = tb.len() - 1;
        let at = |i: usize, j: usize| i * (m + 1) + j;
        // 読みの i 字目・文の j 字目まで来たいちばん小さい道
        let mut best: Vec<Option<Step>> = vec![None; (n + 1) * (m + 1)];
        best[0] = Some((0.0, 0, usize::MAX, 0, String::new()));
        let nid = self.sys.noun_id;
        for i in 0..n {
            let js: Vec<usize> = (0..=m).filter(|&j| best[at(i, j)].is_some()).collect();
            if js.is_empty() {
                continue;
            }
            for k in i + 1..=n.min(i + self.sys.max_key_len) {
                let r = &reading[chars[i]..chars[k]];
                let ents = sc.all_entries(r);
                let kata = to_kata(r);
                let mut ways: Vec<(&str, u16, u16, f64)> =
                    ents.iter().map(|e| (e.surface.as_ref(), e.lid, e.rid, e.cost)).collect();
                ways.push((r, nid, nid, 10000.0));
                ways.push((&kata, nid, nid, 10000.0));
                for &j in &js {
                    let (c0, rid0) = best[at(i, j)].as_ref().map(|x| (x.0, x.1))?;
                    let rest = &text[tb[j]..];
                    for &(sf, lid, rid, cost) in &ways {
                        if sf.is_empty() || !rest.starts_with(sf) {
                            continue;
                        }
                        let Ok(jj) = tb.binary_search(&(tb[j] + sf.len())) else { continue };
                        let v = c0 + cost + self.link(rid0, lid) as f64;
                        let slot = &mut best[at(k, jj)];
                        if slot.as_ref().is_none_or(|x| v < x.0) {
                            *slot = Some((v, rid, at(i, j), lid, sf.to_string()));
                        }
                    }
                }
            }
        }
        let mut spans = Vec::new();
        let mut surfs = Vec::new();
        let mut cur = at(n, m);
        best[cur].as_ref()?;
        while cur != 0 {
            let (_, _, back, lid, sf) = best[cur].clone()?;
            spans.push((back / (m + 1), cur / (m + 1), lid));
            surfs.push(sf);
            cur = back;
        }
        spans.reverse();
        surfs.reverse();
        Some((spans, surfs))
    }

    /// 文全体の選び直し：区切りごとの上位の候補の組み合わせを、文字の言語モデルで文全体を見て値をつけ、
    /// 値の高い順に返す（組み合わせ = 区切りごとに選んだ候補の番号）。convert が 1 番目（zenz があれば
    /// choose_zenz が選んだもの）を各区切りの 1 位にする（ほかの候補の順はそのまま）。区切り方は segs のまま
    /// （別の区切り方とは convert が比べる）。
    ///
    /// 組み合わせの値は、区切りごとの（1 位との点の差 ÷ temp。候補の確率の対数に当たる）の和に、
    /// lm_w × ln P(文の文字の並び) と lm_char × 字数を足し、1 位から変えた区切りごとに lm_change を引いたもの
    /// （1 位があなたの記録にある書き方なら、さらに lm_user × gate を引く。gate は話題の近さから決めた学習の強さ）。
    ///
    /// 区切りを前から 1 つずつ進め、値の高い順に lm_beam 個を残す（同じ値なら先に作ったほう）。
    /// 文の頭（bos）なら <s> から読み、読みが 。！？ で終わる（eos）なら最後に </s> の確率も足す。
    fn choose_sentence(
        &self,
        lm: &CharLm,
        known: &[Option<f64>],
        segs: &[Segment],
        bos: bool,
        eos: bool,
    ) -> Vec<(f64, Vec<usize>)> {
        let p = &self.params;
        // (値, 選んだ候補の番号, 直前の文字)
        let mut hyps: Vec<(f64, Vec<usize>, Vec<u32>)> =
            vec![(0.0, Vec::new(), if bos { vec![charlm::BOS] } else { Vec::new() })];
        for (k, seg) in segs.iter().enumerate() {
            let cands = &seg.candidates[..seg.candidates.len().min(p.lm_cands)];
            let m = cands.iter().map(|c| c.score).fold(f64::INFINITY, f64::min);
            let mut next = Vec::with_capacity(hyps.len() * cands.len());
            for (v, picks, hist) in &hyps {
                for (j, c) in cands.iter().enumerate() {
                    let (h, lp) = lm.extend(hist, &c.surface);
                    let chg = match (j, known[k]) {
                        (0, _) => 0.0,
                        (_, Some(g)) => p.lm_change + p.lm_user * g,
                        _ => p.lm_change,
                    };
                    let x = v - (c.score - m) / p.temp
                        + p.lm_w * (lp * LN_10)
                        + p.lm_char * c.surface.chars().count() as f64
                        - chg;
                    let mut pk = picks.clone();
                    pk.push(j);
                    next.push((x, pk, h));
                }
            }
            next.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            next.truncate(p.lm_beam);
            hyps = next;
        }
        let mut fin: Vec<(f64, Vec<usize>)> = hyps
            .into_iter()
            .map(|(v, picks, hist)| (if eos { v + p.lm_w * (lm.logp(&hist, charlm::EOS) * LN_10) } else { v }, picks))
            .collect();
        // 値の高い順（同じ値なら先に作ったほう。1 番目が、値がいちばん高いうちで最初のもの）
        fin.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        fin
    }

    /// 1 段目の網：節（0 番は文頭）と、字ごとにそこから始まる節の番号。
    fn lattice(&self, sc: &mut Scorer<'_>, reading: &str, chars: &[usize], prev: &str) -> (Vec<Node>, Vec<Vec<usize>>) {
        let n = chars.len() - 1;
        let mut nodes = vec![Node { start: 0, end: 0, lid: 0, rid: 0, cost: 0.0, surface: prev.to_string() }]; // 0 番は文頭
        let mut starts: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            let mut has1 = false;
            for j in i + 1..=n.min(i + self.sys.max_key_len) {
                let r = &reading[chars[i]..chars[j]];
                for e in sc.lattice_entries(r) {
                    starts[i].push(nodes.len());
                    nodes.push(Node {
                        start: i,
                        end: j,
                        lid: e.lid,
                        rid: e.rid,
                        cost: e.cost,
                        surface: e.surface.to_string(),
                    });
                    has1 = has1 || j == i + 1;
                }
            }
            if !has1 {
                // 辞書にない 1 文字は、そのまま残す道を用意する
                let nid = self.sys.noun_id;
                starts[i].push(nodes.len());
                let surface = reading[chars[i]..chars[i + 1]].to_string();
                nodes.push(Node { start: i, end: i + 1, lid: nid, rid: nid, cost: 10000.0, surface });
            }
        }
        (nodes, starts)
    }

    /// 1 段目：辞書のコストで区切り方を決める（ビタビ法）。返すのは文頭の次からの節の番号と、その道のコストと、
    /// 前から進めた途中の値。start：読みが文の頭から始まるか（split_prev）。ban：使わない区切り（始めの字, 終わりの字）。
    /// その区切りの節をどれも使わない道のうちでいちばん良いもの（別の区切り方。どの道もなければ None）。
    /// from：使わない区切りなしで進めた途中の値。あれば、使わない区切りの始めの字より前はそれを使う（同じ値になる）。
    fn viterbi(
        &self,
        nodes: &[Node],
        starts: &[Vec<usize>],
        lm: Option<&SegLm<'_>>,
        start: bool,
        ban: Option<(usize, usize)>,
        from: Option<&Forward>,
    ) -> Option<(Vec<usize>, f64, Forward)> {
        let n = starts.len();
        let banned = |c: usize| ban == Some((nodes[c].start, nodes[c].end));
        let (mut total, mut back, mut ends, i0) = match (from, ban) {
            (Some(f), Some((s, _))) => {
                // s より前から始まる節の値は、使わない区切りがあっても変わらない
                let mut total = f.total.clone();
                for (c, nd) in nodes.iter().enumerate().skip(1) {
                    if nd.start >= s {
                        total[c] = f64::INFINITY;
                    }
                }
                let ends: Vec<Vec<usize>> = f
                    .ends
                    .iter()
                    .map(|e| e.iter().copied().filter(|&c| c == 0 || nodes[c].start < s).collect())
                    .collect();
                (total, f.back.clone(), ends, s)
            }
            _ => {
                let mut total = vec![f64::INFINITY; nodes.len()];
                total[0] = 0.0;
                let mut ends: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
                ends[0].push(0);
                (total, vec![0usize; nodes.len()], ends, 0)
            }
        };
        let mut extra: Vec<f64> = Vec::new();
        for i in i0..n {
            if ends[i].is_empty() || starts[i].is_empty() {
                continue;
            }
            let adds = lm.map(|lm| lm.adds(&ends[i], &starts[i], nodes, &back));
            extra.clear();
            extra.resize(ends[i].len(), 0.0);
            for (ci, &c) in starts[i].iter().enumerate() {
                if banned(c) {
                    continue;
                }
                let lid = nodes[c].lid;
                if let Some(a) = &adds {
                    for &(pi, v) in &a[ci] {
                        extra[pi] = v;
                    }
                }
                // いちばん小さい道（同点なら先の節。numpy の argmin と同じ）
                let mut best_p = ends[i][0];
                let mut best = total[best_p] + self.link(nodes[best_p].rid, lid) as f64 + extra[0];
                for (pi, &p) in ends[i].iter().enumerate().skip(1) {
                    let v = total[p] + self.link(nodes[p].rid, lid) as f64 + extra[pi];
                    if v < best {
                        best = v;
                        best_p = p;
                    }
                }
                total[c] = best + nodes[c].cost;
                // 文の頭の助詞・助動詞（文の頭から始まる節は、前が文頭の 0 番だけ）
                if i == 0 && start && matches!(self.sys.cls[lid as usize], Cls::P | Cls::AUX) {
                    total[c] += self.params.seg_start;
                }
                back[c] = best_p;
                if let Some(a) = &adds {
                    for &(pi, _) in &a[ci] {
                        extra[pi] = 0.0;
                    }
                }
            }
            for &c in &starts[i] {
                if !banned(c) {
                    ends[nodes[c].end].push(c);
                }
            }
        }
        let last = &ends[n];
        let mut node = *last.first()?;
        let mut best = total[node] + self.sys.conn(nodes[node].rid, 0) as f64;
        for &c in &last[1..] {
            let v = total[c] + self.sys.conn(nodes[c].rid, 0) as f64;
            if v < best {
                best = v;
                node = c;
            }
        }
        let mut path = Vec::new();
        while node != 0 {
            path.push(node);
            node = back[node];
        }
        path.reverse();
        Some((path, best, Forward { total, back, ends }))
    }

    /// 2 段目：この位置（前後の語とのつながり込み）での候補を、あなたの記録で並べ直す。
    fn candidates(
        &self,
        sc: &mut Scorer<'_>,
        r: &str,
        prev_rid: u16,
        prev_surface: &str,
        prev2: &str,
        next_lid: u16,
    ) -> Vec<Candidate> {
        let mut scored: Scored = IndexMap::new();
        // 文の頭の 1 つ目の区切り（直前が文頭の 0 番）では、接尾語の項目の候補を名詞として数える（start_suf_noun）。
        // 文の頭には接尾語は来ないが、差・町・箱 などは文頭のつながりでも接尾語の項目のほうが安く、その項目が選ばれる。
        // 接尾語のまま数えると、名詞として学んだ回数（差）が効かず、かなの さ に、長さ の さ として学んだ回数が効いてしまう。
        // 項目のコストはそのまま使う（名詞の項目にすると、町 が 街 に負けるように、辞書の安さがなくなる）
        let suf_noun = sc.no_suf && prev_rid == 0 && self.params.start_suf_noun;
        for e in sc.all_entries(r).iter() {
            let cls = match self.sys.cls[e.lid as usize] {
                Cls::SUF if suf_noun => Cls::N,
                c => c,
            };
            let v = e.cost + (self.link(prev_rid, e.lid) + self.link(e.rid, next_lid)) as f64;
            match scored.get_mut(e.surface.as_ref()) {
                Some(old) if v < old.0 => *old = (v, e.rid, cls),
                Some(_) => {}
                None => {
                    scored.insert(e.surface.to_string(), (v, e.rid, cls));
                }
            }
        }
        let nid = self.sys.noun_id;
        if scored.is_empty() {
            scored.insert(r.to_string(), (10000.0, nid, Cls::N));
        }
        let worst = scored.values().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max);
        for s in [r.to_string(), to_kata(r)] {
            // ひらがな・カタカナはいつも候補に
            scored.entry(s).or_insert((worst + 1000.0, nid, Cls::N));
        }
        // 直前の語が助詞なら、その前の語も見る（基礎の記録）。文の頭・数字の印は語ではないので見ない
        let p_word = self.sys.cls[prev_rid as usize] == Cls::P && prev2 != BOS && prev2 != NUM;
        sc.rerank(r, &scored, prev_surface, if p_word { prev2 } else { "" })
    }

    /// 2 段目：次の区切りが助数詞になれるとき、数の候補の値から num_pin を引いて並べ直す
    /// （いち｜ひき の いち は、あなたがよく使う「位置」より「一」）。
    ///
    /// 見るのは、1 段目でこの区切りが助詞・助動詞でなく（庭 に｜木 の「に」は数にしない）、次の区切りが名詞か接尾語で、
    /// その読みに漢字の助数詞がある（ひき → 匹、とう → 頭）ときだけ。1 段目が次の区切りに助数詞を選んでいなくてもよい
    /// （似｜等 の 等 は接尾語の「など」）。
    fn lift_numbers(&self, sc: &mut Scorer<'_>, cands: &mut [Candidate], r: &str, lid: u16, next_r: &str, next_lid: u16) {
        let p = &self.params;
        if p.num_pin == 0.0
            || matches!(self.sys.cls[lid as usize], Cls::P | Cls::AUX)
            || !matches!(self.sys.cls[next_lid as usize], Cls::N | Cls::SUF)
            || !sc.all_entries(next_r).iter().any(|e| self.sys.ctr[e.lid as usize] && has_kanji(&e.surface))
        {
            return;
        }
        // 数の項目がある表記（一 には人名の項目もあるので、いちばん安い項目の品詞では見ない）。右 ID を数のものにする
        // （次の区切りで、数のあとの助数詞のつながりを見るように）
        let ents = sc.all_entries(r);
        let mut hit = false;
        for c in cands.iter_mut() {
            if let Some(e) = ents.iter().find(|e| e.surface == c.surface && self.sys.num[e.lid as usize]) {
                c.score -= p.num_pin;
                c.rid = e.rid;
                c.cls = self.sys.cls[e.lid as usize];
                c.why = if c.why.is_empty() { "助数詞の前".to_string() } else { format!("{}・助数詞の前", c.why) };
                hit = true;
            }
        }
        if hit {
            cands.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap()); // 安定な並べ替え
        }
    }

    pub fn convert_text(&self, reading: &str, ctx: Option<&Context>, prev: &str) -> String {
        self.convert(reading, ctx, 1, prev).into_iter().map(|s| s.surface).collect()
    }

    /// 文書ごとの話題の近さ（いまの文脈が、それぞれの文書にどれだけ近いか。0〜1）。文書を分けていなければ空。
    pub fn doc_closeness(&self, ctx: Option<&Context>) -> Vec<f64> {
        let mut sc = Scorer::new(self, ctx);
        if sc.model.is_some_and(|m| m.docs.len() >= 2) {
            sc.doc_gates().to_vec()
        } else {
            Vec::new()
        }
    }

    /// 打ちながら学ぶ文章を入れる「打った文章」を、話題の近さで選ぶ（ctx は、その文章を含む、いま打っている段落の文脈）。
    /// 「打った文章」ごとに、その記録だけで（一般の文章に寄せて）近さを出し、いちばん近いものの近さが typed_new 以上なら
    /// それに、小さければ新しい「打った文章」に入れる（typed_max まで）。振り分けないなら None（1 つの「打った文章」に入れる）。
    pub fn route_typed(&self, ctx: Option<&Context>) -> Option<Typed> {
        let u = self.user?;
        if !self.params.typed_split {
            return None;
        }
        let sc = Scorer::new(self, ctx);
        let typed = u.typed_docs();
        let mut best: Option<(usize, f64)> = None;
        for &i in &typed {
            let d = &u.docs[i].m;
            let g = sc.gate_with(&d.key_count, d.n_units, None, self.params.typed_mu);
            if best.is_none_or(|(_, b)| g > b) {
                best = Some((i, g));
            }
        }
        let r = match best {
            Some((i, g)) if g >= self.params.typed_new || typed.len() >= self.params.typed_max => Typed::To(i),
            _ => Typed::New,
        };
        Some(r)
    }

    // ---- 予測変換（打ちかけの読みから語を出す） ------------------------

    /// 打ちかけの読み prefix で始まる語を出す。
    ///
    /// 同じ読みの中の順番は変換と同じ並べ直し（頻度・直前の語・話題・繰り返し）。
    /// 読みをまたいで比べるときは、辞書のコストに、よく打つ語・文脈に合う語の分をそのまま足す。
    pub fn predict(&self, prefix: &str, ctx: Option<&Context>, n: usize, prev: &str) -> Vec<Candidate> {
        self.predict_full(prefix, ctx, n, prev).into_iter().map(|(c, _)| Candidate { rid: 0, ..c }).collect()
    }

    /// predict と同じ並びで、候補と、その語の読みを返す（rid も入れる。選んだ語から学ぶのに使う）。
    pub fn predict_full(&self, prefix: &str, ctx: Option<&Context>, n: usize, prev: &str) -> Vec<(Candidate, String)> {
        let (prev, _, _) = split_prev(prev);
        let mut sc = Scorer::new(self, ctx);
        let plen = prefix.chars().count();
        let mut readings: BTreeSet<String> = BTreeSet::new();
        if plen >= 2 {
            readings.extend(self.sys.readings_with_prefix(prefix, 5).map(str::to_string));
        }
        if let Some(user) = sc.user {
            readings
                .extend(user.uni.keys().filter(|r| r.starts_with(prefix) && r.chars().count() <= plen + 8).cloned());
            readings.extend(user.words.keys().filter(|r| r.starts_with(prefix)).cloned());
        }
        let t = self.params.temp;
        // 表記 → (値, 理由, 右 ID, 分類, 読み)
        type Score = (f64, String, u16, Cls, String);
        let mut scores: IndexMap<String, Score> = IndexMap::new();
        for r in &readings {
            let mut scored: Scored = IndexMap::new();
            for e in sc.all_entries(r).iter().take(30) {
                if e.surface == r.as_str() || matches!(self.sys.major[e.lid as usize].as_str(), "助詞" | "助動詞")
                {
                    continue;
                }
                let cls = self.sys.cls[e.lid as usize];
                match scored.get_mut(e.surface.as_ref()) {
                    Some(old) if e.cost < old.0 => *old = (e.cost, e.rid, cls),
                    Some(_) => {}
                    None => {
                        scored.insert(e.surface.to_string(), (e.cost, e.rid, cls));
                    }
                }
            }
            if scored.is_empty() {
                continue;
            }
            let base = scored.values().map(|v| v.0).fold(f64::INFINITY, f64::min);
            let used = sc.user.map(|u| u.surfaces(r)).unwrap_or_default();
            for c in sc.rerank(r, &scored, prev, "").into_iter().take(5) {
                // 長い読みほど打つ手間が省けるので少しだけ上げる
                let extra = 150 * (r.chars().count() as i64 - plen as i64);
                let mut v = base + c.score
                    - extra as f64
                    - t * (used.get(c.surface.as_str()).copied().unwrap_or(0) as f64).ln_1p();
                if let (Some(ctx), Some(k)) = (sc.ctx, word_key(&c.surface)) {
                    v -= t * (self.params.w_topic * sc.topic(k) + self.params.w_base_topic * sc.base_topic(k))
                        + self.params.w_cache * ctx.weights.get(k).copied().unwrap_or(0.0);
                }
                match scores.get_mut(&c.surface) {
                    Some(old) if v < old.0 => *old = (v, c.why, c.rid, c.cls, r.clone()),
                    Some(_) => {}
                    None => {
                        scores.insert(c.surface, (v, c.why, c.rid, c.cls, r.clone()));
                    }
                }
            }
        }
        let mut ranked: Vec<(String, Score)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| a.1 .0.partial_cmp(&b.1 .0).unwrap());
        ranked
            .into_iter()
            .take(n)
            .map(|(s, (v, why, rid, cls, r))| (Candidate { surface: s, score: v, rid, cls, why }, r))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{py_sum, tri_backoff, Converter, Node, Params, Scored, Scorer, SegLm};
    use crate::analyze::Cls;
    use crate::base::{BaseModel, TopicCounts, TopicOpts, TriCounts};
    use crate::dictionary::SystemDictionary;
    use crate::user_model::{DocPart, Pair, SurfCls, Typed, UserModel};

    #[test]
    fn particle_pair_backoff() {
        let mut tri = TriCounts::new();
        tri.add("土産", "を", "かい", "買い", Cls::V, 14);
        tri.add("雨", "が", "ふる", "降る", Cls::V, 8);
        tri.add("お土産", "を", "もらう", "貰う", Cls::V, 6);
        let opt = TopicOpts { min_pair: 1, min_lr: 0.0, min_g2: 0.0, top: 1 };
        let topic = TopicCounts::new().finish(|_| false, opt, 1);
        let dir = std::env::temp_dir().join(format!("kotonami-backoff-test-{}", std::process::id()));
        let p = dir.join("base.tsv");
        BaseModel::write(&UserModel::new(), &tri, &topic, &crate::embed::EmbTable::default(), &p).unwrap();
        let b = BaseModel::open(&p).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        // 辞書の 1 語（お土産・朝から雨）は、漢字かカタカナで始まる後ろの部分で探す
        assert_eq!(tri_backoff(&b, "お土産", "を", "かい").unwrap().get("買い", Cls::V), 14);
        assert_eq!(tri_backoff(&b, "朝から雨", "が", "ふる").unwrap().get("降る", Cls::V), 8);
        // そのままで見つかれば、そのまま
        assert_eq!(tri_backoff(&b, "お土産", "を", "もらう").unwrap().get("貰う", Cls::V), 6);
        assert!(tri_backoff(&b, "おみやげ", "を", "かい").is_none());
        assert!(tri_backoff(&b, "土産", "が", "かい").is_none());
    }

    #[test]
    fn sentence_lm_rescoring() {
        use super::{Candidate, Segment};
        use crate::charlm::{norm_char, Counter, LmOpts};
        // 小さな文章の言語モデル：汽車 が 走る
        let text = ["汽車が走る。", "汽車が走った。", "汽車が着く。", "記者が書く。", "雨が降る。"];
        let mut cc = std::collections::HashMap::new();
        for t in text {
            for c in t.chars() {
                *cc.entry(norm_char(c)).or_insert(0u64) += 1;
            }
        }
        let mut counter = Counter::new(&cc, 4);
        for t in text {
            counter.add(t, 3);
        }
        let lm = counter.finish(&LmOpts { order: 4, prune: vec![0] });
        let cand =
            |s: &str, score: f64| Candidate { surface: s.into(), score, rid: 0, cls: Cls::N, why: String::new() };
        let segs = || {
            vec![
                Segment {
                    reading: "きしゃ".into(),
                    surface: "記者".into(),
                    candidates: vec![cand("記者", 0.0), cand("汽車", 300.0)],
                },
                Segment { reading: "が".into(), surface: "が".into(), candidates: vec![cand("が", 0.0)] },
                Segment {
                    reading: "はしる".into(), surface: "走る".into(), candidates: vec![cand("走る", 0.0)]
                },
            ]
        };
        let sys = SystemDictionary::empty();
        let pick = |p: Params, user: Option<&UserModel>| {
            let conv = Converter::new(&sys, None, p);
            let mut s = segs();
            let known: Vec<Option<f64>> = s
                .iter()
                .map(|sg| {
                    let top = sg.candidates[0].surface.as_str();
                    user.and_then(|u| u.surfaces(&sg.reading).contains_key(top).then_some(1.0))
                })
                .collect();
            let hyps = conv.choose_sentence(&lm, &known, &s, true, false);
            assert!(hyps.windows(2).all(|w| w[0].0 >= w[1].0));
            super::put_first(&mut s, &hyps[0].1);
            assert_eq!(s[0].surface, s[0].candidates[0].surface);
            (s[0].surface.clone(), s[0].candidates.len())
        };
        // 文全体では 汽車 が 走る が自然なので、1 位を変える（ほかの候補は残す）
        assert_eq!(pick(Params { lm_change: 0.5, ..Params::default() }, None), ("汽車".to_string(), 2));
        // 変える分を大きく引けば、変えない
        assert_eq!(pick(Params { lm_change: 50.0, ..Params::default() }, None).0, "記者");
        // 1 位があなたの記録にある書き方なら、さらに引く
        let mut u = UserModel::new();
        u.uni.entry("きしゃ".into()).or_default().insert(SurfCls("記者".into(), Cls::N), 3);
        assert_eq!(pick(Params { lm_change: 0.5, lm_user: 50.0, ..Params::default() }, Some(&u)).0, "記者");
    }

    #[test]
    fn segment_word_pairs() {
        // 一般の文章：雨 が のあとの ふる は 降る（振る は助詞のあとだけなら同じ回数）
        let mut m = UserModel::new();
        let mut put = |r: &str, s: &str, cls: Cls, n: u32| {
            m.uni.entry(r.to_string()).or_default().insert(SurfCls(s.to_string(), cls), n);
        };
        put("あめ", "雨", Cls::N, 1000);
        put("が", "が", Cls::P, 100000);
        put("ふる", "降る", Cls::V, 500);
        put("ふる", "振る", Cls::V, 500);
        let mut pair = |a: &str, r: &str, s: &str, cls: Cls, n: u32| {
            m.bi.entry(Pair(a.to_string(), r.to_string())).or_default().insert(SurfCls(s.to_string(), cls), n);
        };
        pair("雨", "が", "が", Cls::P, 800);
        pair("が", "ふる", "降る", Cls::V, 300);
        pair("が", "ふる", "振る", Cls::V, 300);
        let mut tri = TriCounts::new();
        tri.add("雨", "が", "ふる", "降る", Cls::V, 200);
        tri.add("雨", "が", "ふる", "振る", Cls::V, 8); // 引く数（10）より少ない組は使わない
        let opt = TopicOpts { min_pair: 1, min_lr: 0.0, min_g2: 0.0, top: 1 };
        let topic = TopicCounts::new().finish(|_| false, opt, 1);
        let dir = std::env::temp_dir().join(format!("kotonami-seglm-test-{}", std::process::id()));
        let path = dir.join("base.tsv");
        BaseModel::write(&m, &tri, &topic, &crate::embed::EmbTable::default(), &path).unwrap();
        let b = BaseModel::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let reading = "あめがふる";
        let chars: Vec<usize> = reading.char_indices().map(|(i, _)| i).chain([reading.len()]).collect();
        let node = |start, end, s: &str| Node { start, end, lid: 0, rid: 0, cost: 0.0, surface: s.to_string() };
        let nodes =
            vec![node(0, 0, "<BOS>"), node(0, 2, "雨"), node(2, 3, "が"), node(3, 5, "降る"), node(3, 5, "振る")];
        let back = vec![0, 0, 1, 0, 0];
        // 下の計算は、強さ 0.7・引く数 10 で書いてある（既定の値が変わっても同じことを確かめる）
        let p = Params { seg_base: 0.7, seg_disc: 10.0, ..Params::default() };
        let lm = SegLm::new(Some(&b), None, &p, &[Cls::OTHER], reading, &chars, &nodes).unwrap();
        assert_eq!(lm.cls, vec![Cls::OTHER, Cls::N, Cls::P, Cls::V, Cls::V]);
        let adds = lm.adds(&[2], &[3, 4], &nodes, &back);
        // 降る：雨 が のあとに多い（対数比 ln((200 − 10 + κ P(降る|が)) / (800 + κ) / P(降る|が)) を上限 3 で）
        let total: f64 = 102000.0;
        let pcp = (300.0 - 10.0 + 50.0 * (500.0 / total)) / (100000.0 + 50.0);
        let lr = ((200.0 - 10.0 + 50.0 * pcp) / (800.0 + 50.0) / pcp).ln().clamp(-3.0, 3.0);
        assert_eq!(adds[0], vec![(0, -0.7 * 500.0 * lr)]);
        assert!(adds[0][0].1 < 0.0);
        // 振る：雨 が のあとの回数が少ないので中立
        assert!(adds[1].is_empty());
        // あなたの記録に ふる の語があれば、そこは一般の文章の組を使わない
        let mut user = UserModel::new();
        user.uni.entry("ふる".to_string()).or_default().insert(SurfCls("振る".to_string(), Cls::V), 1);
        let lm = SegLm::new(Some(&b), Some(&user), &p, &[Cls::OTHER], reading, &chars, &nodes).unwrap();
        assert!(lm.adds(&[2], &[3, 4], &nodes, &back).iter().all(Vec::is_empty));
        // 強さ 0 なら使わない
        let off = Params { seg_base: 0.0, ..Params::default() };
        assert!(SegLm::new(Some(&b), None, &off, &[Cls::OTHER], reading, &chars, &nodes).is_none());
    }

    #[test]
    fn key_pairs_after_object() {
        // 一般の文章：写真 を のあとは 撮（活用形をまとめて 40 回）。を のあとだけなら 取 がずっと多い
        let mut tri = TriCounts::new();
        tri.add_key("写真", "を", "撮", 40);
        tri.add_key("写真", "を", "取", 5);
        tri.add_key("連絡", "を", "取", 2000);
        tri.add_key("本", "を", "読", 5000);
        let opt = TopicOpts { min_pair: 1, min_lr: 0.0, min_g2: 0.0, top: 1 };
        let topic = TopicCounts::new().finish(|_| false, opt, 1);
        let dir = std::env::temp_dir().join(format!("kotonami-keys-test-{}", std::process::id()));
        let path = dir.join("base.tsv");
        BaseModel::write(&UserModel::new(), &tri, &topic, &crate::embed::EmbTable::default(), &path).unwrap();
        let b = BaseModel::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let sys = SystemDictionary::empty();
        let mut scored = Scored::new();
        scored.insert("取っ".to_string(), (0.0, 0, Cls::V));
        scored.insert("撮っ".to_string(), (600.0, 0, Cls::V));
        scored.insert("とっ".to_string(), (1200.0, 0, Cls::V));
        let order = |p: Params, prev2: &str| {
            let conv = Converter::new(&sys, None, p).with_base(Some(&b));
            let mut sc = Scorer::new(&conv, None);
            sc.rerank("とっ", &scored, "を", prev2).into_iter().map(|c| (c.surface, c.why, c.score)).collect::<Vec<_>>()
        };
        let got = order(Params::default(), "写真");
        let names: Vec<&str> = got.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(names, ["撮っ", "取っ", "とっ"]);
        assert_eq!(got[0].1, "「写真を」のあと");
        // 撮：対数比 ln((40 + κq) / (45 + κ) / q) は上限 3 で止まる。強さ 0.5、温度 500 で、コストから 750 を引く。
        // ひらがなの候補も、いちばん合う語をかなで書いたものと見て、同じだけ引く
        let s = |n: &str| got.iter().find(|c| c.0 == n).unwrap().2;
        assert!((s("撮っ") - s("とっ") - (600.0 - 1200.0)).abs() < 1e-6);
        let q: f64 = 2005.0 / 7045.0;
        let lr_take = ((5.0 + 50.0 * q) / (45.0 + 50.0) / q).ln();
        assert!((s("取っ") - s("撮っ") - (0.0 - 600.0 + 500.0 * 0.5 * (3.0 - lr_take))).abs() < 1e-6);
        // その前の語がない・強さ 0 なら使わない
        for (p, prev2) in [(Params::default(), ""), (Params { w_key: 0.0, ..Params::default() }, "写真")] {
            let names: Vec<String> = order(p, prev2).into_iter().map(|c| c.0).collect();
            assert_eq!(names, ["取っ", "撮っ", "とっ"]);
        }
    }

    #[test]
    fn key_pairs_before_object() {
        // 一般の文章：感想 を のあとは 書（30 回のうち 30）、乾燥 を のあとは 防。を のあと全体では 書 と 飲 が半分ずつ
        let mut tri = TriCounts::new();
        tri.add_key("感想", "を", "書", 30);
        tri.add_key("乾燥", "を", "防", 20);
        tri.add_key("本", "を", "書", 5000);
        tri.add_key("薬", "を", "飲", 5000);
        let opt = TopicOpts { min_pair: 1, min_lr: 0.0, min_g2: 0.0, top: 1 };
        let topic = TopicCounts::new().finish(|_| false, opt, 1);
        let dir = std::env::temp_dir().join(format!("kotonami-keys-next-test-{}", std::process::id()));
        let path = dir.join("base.tsv");
        BaseModel::write(&UserModel::new(), &tri, &topic, &crate::embed::EmbTable::default(), &path).unwrap();
        let b = BaseModel::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let sys = SystemDictionary::empty();
        let conv = Converter::new(&sys, None, Params::default()).with_base(Some(&b));
        let mut sc = Scorer::new(&conv, None);
        // かんそう を かく：次の区切りが を、その次が 書く
        sc.next = Some(("を".to_string(), "を".to_string(), Cls::P));
        sc.next2 = Some(("かく".to_string(), "書く".to_string()));
        let q: f64 = 5030.0 / 10050.0;
        assert_eq!(sc.next_key_lr("感想"), ((30.0 + 50.0 * q) / (30.0 + 50.0) / q).ln());
        assert!(sc.next_key_lr("感想") > 0.0 && sc.next_key_lr("乾燥") < 0.0);
        // を の前に出た記録のない候補は中立
        assert_eq!(sc.next_key_lr("観葉"), 0.0);
        // その次の語の芯が を のあとに出た記録がない・次が を でない・その次の語に芯がない：使わない
        sc.next2 = Some(("みる".to_string(), "見る".to_string()));
        assert_eq!(sc.next_key_lr("感想"), 0.0);
        sc.next2 = Some(("かく".to_string(), "かく".to_string()));
        assert_eq!(sc.next_key_lr("感想"), 0.0);
        sc.next = Some(("が".to_string(), "が".to_string(), Cls::P));
        sc.next2 = Some(("かく".to_string(), "書く".to_string()));
        assert_eq!(sc.next_key_lr("感想"), 0.0);
    }

    #[test]
    fn compensated_sum() {
        // Python 3.12 以降：sum([0.1] * 10) == 1.0、sum([1e16, 1.0, -1e16]) == 1.0
        assert_eq!(py_sum([0.1; 10]), 1.0);
        assert_eq!(py_sum([1e16, 1.0, -1e16]), 1.0);
        assert_eq!(py_sum([]), 0.0);
    }

    #[test]
    fn change_count() {
        use super::n_changes;
        assert_eq!(n_changes("写真を撮った", "写真を撮った"), 0);
        assert_eq!(n_changes("写真を撮った", "写真を取った"), 1);
        // 文の頭と終わりの 2 か所
        assert_eq!(n_changes("今日は雨です", "京は雨でした"), 2);
        // 片方だけにある字も 1 か所
        assert_eq!(n_changes("赤い花", "赤い花火"), 1);
        assert_eq!(n_changes("", "あ"), 1);
    }

    /// 小さな辞書：品詞 0〜4 と語。つながりのコストはすべて 0。
    fn small_dict() -> SystemDictionary {
        let id_def = "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n2 助詞,格助詞,一般,*,*,*,を\n\
                      3 動詞,自立,*,*,五段・ラ行,連用タ接続,撮る\n4 助動詞,*,*,*,特殊・タ,基本形,た\n";
        let words = [
            "しゃしん\t1\t1\t3000\t写真",
            "を\t2\t2\t1000\tを",
            "とっ\t3\t3\t4000\t撮っ",
            "とっ\t3\t3\t3500\t取っ",
            "た\t4\t4\t1000\tた",
            "とった\t3\t4\t9000\t撮った",
        ];
        let mut conn = vec![5i16];
        conn.extend(std::iter::repeat_n(0i16, 25));
        SystemDictionary::from_parts(id_def, &[words.join("\n")], conn).unwrap()
    }

    #[test]
    fn viterbi_with_a_banned_span() {
        // 区切り方の選び直しに使う、区切りを 1 つ使えなくした道
        let sys = small_dict();
        let conv = Converter::new(&sys, None, Params::default());
        let mut sc = Scorer::new(&conv, None);
        let r = "しゃしんをとった";
        let chars: Vec<usize> = r.char_indices().map(|(b, _)| b).chain([r.len()]).collect();
        let (nodes, starts) = conv.lattice(&mut sc, r, &chars, "<BOS>");
        let spans = |p: &[usize]| p.iter().map(|&n| (nodes[n].start, nodes[n].end)).collect::<Vec<_>>();
        let (best, c0, fwd) = conv.viterbi(&nodes, &starts, None, true, None, None).unwrap();
        assert_eq!(spans(&best), [(0, 4), (4, 5), (5, 7), (7, 8)]);
        assert_eq!(c0, 8500.0);
        // とっ｜た を使えなければ、とった（コストの差 4500）
        for from in [None, Some(&fwd)] {
            let (alt, c1, _) = conv.viterbi(&nodes, &starts, None, true, Some((5, 7)), from).unwrap();
            assert_eq!(spans(&alt), [(0, 4), (4, 5), (5, 8)]);
            assert_eq!(c1, 13000.0);
            // を を使えなければ、どの道もない
            assert!(conv.viterbi(&nodes, &starts, None, true, Some((4, 5)), from).is_none());
        }
        // 頭の区切りを使えなくしても、途中の値を使ったときと同じ
        let a = conv.viterbi(&nodes, &starts, None, true, Some((0, 4)), None).unwrap();
        let b = conv.viterbi(&nodes, &starts, None, true, Some((0, 4)), Some(&fwd)).unwrap();
        assert_eq!((a.0, a.1), (b.0, b.1));
    }

    /// 数と助数詞の試験用の辞書：いち（一・位置・人名の一）、ひき（匹・接尾語の引き）、の。
    /// 数のあとに接尾語（助数詞でない）が続くつながりだけ高くする（ほかは 0）。
    fn number_dict() -> SystemDictionary {
        let id_def = "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,数,漢数字,*,*,*,*\n2 名詞,接尾,助数詞,*,*,*,*\n\
                      3 名詞,接尾,一般,*,*,*,*\n4 名詞,サ変接続,*,*,*,*,*\n5 名詞,固有名詞,人名,姓,*,*,*\n\
                      6 助詞,連体化,*,*,*,*,の\n7 名詞,一般,*,*,*,*,*\n";
        let words = [
            "いち\t1\t1\t2793\t一",
            "いち\t4\t4\t3225\t位置",
            "いち\t5\t5\t5185\t一",
            "ひき\t2\t2\t3429\t匹",
            "ひき\t3\t3\t275\t引き",
            "の\t6\t6\t0\tの",
        ];
        let mut conn = vec![8i16];
        let mut m = vec![0i16; 64];
        m[8 + 3] = 5000; // 数 → 接尾語
        conn.extend(m);
        SystemDictionary::from_parts(id_def, &[words.join("\n")], conn).unwrap()
    }

    #[test]
    fn numbers_before_counters() {
        let sys = number_dict();
        assert!(sys.num[1] && !sys.num[5] && sys.ctr[2] && !sys.ctr[3]);
        // あなたは いち を「位置」と 17 回、「一」と 1 回書いた
        let mut user = UserModel::new();
        let u = user.uni.entry("いち".to_string()).or_default();
        u.insert(SurfCls("位置".to_string(), Cls::N), 17);
        u.insert(SurfCls("一".to_string(), Cls::N), 1);
        let text = |p: Params| {
            let conv = Converter::new(&sys, Some(&user), p);
            conv.convert("いちひきの", None, 3, "<BOS>").iter().map(|s| s.surface.clone()).collect::<Vec<_>>().join("/")
        };
        // 前のやり方：1 段目は 位置｜引き、2 段目も「位置」
        let old = Params { num_ctr: 0, num_pin: 0.0, seg_span: false, use_lm: false, ..Params::default() };
        assert_eq!(text(old), "位置/引き/の");
        // いま：ひき は助数詞になれるので、数の項目がある「一」を上げ、次の区切りは数のあとの「匹」
        let conv = Converter::new(&sys, Some(&user), Params { use_lm: false, ..Params::default() });
        let segs = conv.convert("いちひきの", None, 3, "<BOS>");
        assert_eq!(segs.iter().map(|s| s.surface.as_str()).collect::<Vec<_>>(), vec!["一", "匹", "の"]);
        assert_eq!(segs[0].candidates[0].rid, 1); // 人名の「一」ではなく数の項目
        assert!(segs[0].candidates[0].why.contains("助数詞の前"));
    }

    /// 文の頭の接尾語の試験用の辞書：さ（接尾語の さ・接尾語の 差・名詞の 差）、の。つながりのコストはどれも 0
    /// （接尾語の 差 のほうが名詞の 差 より安い。Mozc の 差・町・箱 と同じ）。
    fn suffix_dict() -> SystemDictionary {
        let id_def = "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,接尾,特殊,*,*,*,さ\n2 名詞,接尾,一般,*,*,*,*\n\
                      3 名詞,一般,*,*,*,*,*\n4 助詞,連体化,*,*,*,*,の\n";
        let words = ["さ\t1\t1\t0\tさ", "さ\t2\t2\t100\t差", "さ\t3\t3\t3000\t差", "の\t4\t4\t0\tの"];
        let mut conn = vec![5i16];
        conn.extend(std::iter::repeat_n(0i16, 25));
        SystemDictionary::from_parts(id_def, &[words.join("\n")], conn).unwrap()
    }

    #[test]
    fn suffix_at_start_counts_as_noun() {
        let sys = suffix_dict();
        // あなたは さ を、長さ の さ（接尾語）として 46 回、名詞の 差 として 6 回書いた
        let mut user = UserModel::new();
        let u = user.uni.entry("さ".to_string()).or_default();
        u.insert(SurfCls("さ".to_string(), Cls::SUF), 46);
        u.insert(SurfCls("差".to_string(), Cls::N), 6);
        let first = |p: Params, prev: &str| {
            let conv = Converter::new(&sys, Some(&user), Params { use_lm: false, ..p });
            conv.convert("さの", None, 3, prev)[0].candidates[0].clone()
        };
        // 前のやり方：文の頭でも 差 は接尾語の項目になり、名詞として学んだ 6 回が効かない。かなの さ に 46 回が効く
        assert_eq!(first(Params { start_suf_noun: false, ..Params::default() }, "<BOS>").surface, "さ");
        // いま：文の頭では接尾語の項目を名詞として数える。項目（右 ID）は安い接尾語のまま
        let c = first(Params::default(), "<BOS>");
        assert_eq!((c.surface.as_str(), c.cls, c.rid), ("差", Cls::N, 2));
        // 読点のあとも、接尾語は来ないので名詞として数える
        assert_eq!(first(Params::default(), "<CMA>").surface, "差");
        assert_eq!(first(Params { comma_suf_noun: false, ..Params::default() }, "<CMA>").surface, "さ");
        // 文の途中（直前に語・英字がある）では、接尾語のまま
        assert_eq!(first(Params::default(), "<MID>").surface, "さ");
    }

    /// 話題の近さの試験用の基礎の記録：写真 と 撮影、猫 と 庭 は 2 段落ずつ、空 と 雲 が 200 段落。
    fn topic_base() -> BaseModel {
        let mut tc = TopicCounts::new();
        for _ in 0..2 {
            tc.add(&["写真".to_string(), "撮影".to_string()]);
            tc.add(&["猫".to_string(), "庭".to_string()]);
        }
        for _ in 0..200 {
            tc.add(&["空".to_string(), "雲".to_string()]);
        }
        let opt = TopicOpts { min_pair: 1, min_lr: -1e9, min_g2: -1e9, top: 10 };
        let topic = tc.finish(|_| true, opt, 1);
        let dir = std::env::temp_dir().join(format!("kotonami-gate-test-{}-{:?}", std::process::id(), std::thread::current().id()));
        let path = dir.join("base.tsv");
        BaseModel::write(&UserModel::new(), &TriCounts::new(), &topic, &crate::embed::EmbTable::default(), &path)
            .unwrap();
        let b = BaseModel::open(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        b
    }

    #[test]
    fn topic_gate() {
        let sys = small_dict();
        let b = topic_base();
        assert_eq!(b.topic_units(), 204);
        // あなたの記録：1000 段落のうち 300 段落に 写真、200 段落に 撮影（猫・庭 は書いたことがない）
        let mut user = UserModel::new();
        user.n_units = 1000;
        user.key_count.insert("写真".to_string(), 300);
        user.key_count.insert("撮影".to_string(), 200);
        let mut conv = Converter::new(&sys, Some(&user), Params::default());
        conv.base = Some(&b);
        let gate = |conv: &Converter, keys: &[&str]| {
            let ks: Vec<(String, i64)> = keys.iter().map(|k| (k.to_string(), 0)).collect();
            let ctx = super::Context::from_keys(&ks, 0);
            Scorer::new(conv, Some(&ctx)).gate()
        };
        // あなたがよく書く話題なら強さはほぼ 1、書いたことのない話題ならほぼ 0
        let (near, far) = (gate(&conv, &["写真", "撮影"]), gate(&conv, &["猫", "庭"]));
        assert!(near > 0.99 && far < 0.01, "{near} {far}");
        // 文脈がなければ 1。強さの傾きが 0 なら使わない
        assert_eq!(Scorer::new(&conv, None).gate(), 1.0);
        conv.params.gate_w = 0.0;
        assert_eq!(gate(&conv, &["猫", "庭"]), 1.0);
    }

    #[test]
    fn docs_by_topic() {
        let sys = small_dict();
        let b = topic_base();
        // 2 つの文書（5000 段落ずつ）：写真の話の文書では とっ を「撮っ」と、猫の話の文書では「取っ」と書いた（回数は同じ）
        let doc = |keys: [&str; 2], s: &str| {
            let mut m = UserModel::new();
            m.n_units = 5000;
            for k in keys {
                m.key_count.insert(k.to_string(), 300);
            }
            m.uni.entry("とっ".to_string()).or_default().insert(SurfCls(s.to_string(), Cls::V), 5);
            m
        };
        let (photo, cat) = (doc(["写真", "撮影"], "撮っ"), doc(["猫", "庭"], "取っ"));
        let mut user = photo.clone();
        user.merge(cat.clone());
        user.docs = vec![DocPart { name: "写真".into(), m: photo }, DocPart { name: "猫".into(), m: cat }];
        let mut conv = Converter::new(&sys, Some(&user), Params::default());
        conv.base = Some(&b);
        let top = |conv: &Converter, keys: &[&str]| {
            let ks: Vec<(String, i64)> = keys.iter().map(|k| (k.to_string(), 0)).collect();
            let ctx = super::Context::from_keys(&ks, 0);
            let mut sc = Scorer::new(conv, Some(&ctx));
            let g = sc.doc_gates().to_vec();
            let segs = conv.convert("とった", Some(&ctx), 3, "");
            (g, segs[0].surface.clone())
        };
        // 文脈が写真の話なら写真の文書の記録が、猫の話なら猫の文書の記録が効く
        let (g, s) = top(&conv, &["写真", "撮影"]);
        assert!(g[0] > 0.9 && g[1] < 0.1, "{g:?}");
        assert_eq!(s, "撮っ");
        let (g, s) = top(&conv, &["猫", "庭"]);
        assert!(g[0] < 0.1 && g[1] > 0.9, "{g:?}");
        assert_eq!(s, "取っ");
        // 文書を分けて使わなければ、2 つの記録は同じ回数なので辞書の順（取っ が安い）
        conv.params.docs = false;
        assert_eq!(top(&conv, &["写真", "撮影"]).1, "取っ");
    }

    #[test]
    fn route_typed_by_topic() {
        let sys = small_dict();
        let b = topic_base();
        let route = |user: &UserModel, keys: &[&str], split: bool| {
            let ks: Vec<(String, i64)> = keys.iter().map(|k| (k.to_string(), 0)).collect();
            let ctx = super::Context::from_keys(&ks, 0);
            let mut conv = Converter::new(&sys, Some(user), Params { typed_split: split, ..Params::default() });
            conv.base = Some(&b);
            conv.route_typed(Some(&ctx))
        };
        let mut user = UserModel::new();
        // まだ「打った文章」がなければ、新しく作る
        assert_eq!(route(&user, &["写真", "撮影"], true), Some(Typed::New));
        user.route_typed(Typed::New);
        for _ in 0..100 {
            user.learn_keys(vec!["写真".into(), "撮影".into()]);
        }
        // 同じ話題なら同じ「打った文章」に、書いたことのない話題なら新しい「打った文章」に
        assert_eq!(route(&user, &["写真", "撮影"], true), Some(Typed::To(0)));
        assert_eq!(route(&user, &["猫", "庭"], true), Some(Typed::New));
        user.route_typed(Typed::New);
        user.learn_keys(vec!["猫".into(), "庭".into()]);
        assert_eq!(user.docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["打った文章", "打った文章 2"]);
        assert_eq!((user.docs[0].m.n_units, user.docs[1].m.n_units, user.n_units), (100, 1, 101));
        assert_eq!(route(&user, &["猫", "庭"], true), Some(Typed::To(1)));
        assert_eq!(route(&user, &["写真", "撮影"], true), Some(Typed::To(0)));
        // 振り分けないなら None（1 つの「打った文章」に入れる）
        assert_eq!(route(&user, &["猫", "庭"], false), None);
    }

    #[test]
    fn align_written_sentence() {
        let sys = small_dict();
        let conv = Converter::new(&sys, None, Params::default());
        let mut sc = Scorer::new(&conv, None);
        let reading = "しゃしんをとった";
        let chars: Vec<usize> = reading.char_indices().map(|(i, _)| i).chain([reading.len()]).collect();
        let surfs = |t: &str, sc: &mut Scorer| conv.align(sc, reading, &chars, t).map(|(sp, s)| (sp, s.join("/")));
        // 区切り方はコストの和の小さいほう（撮っ た は 4000 + 1000、撮った は 9000）
        let (spans, s) = surfs("写真を撮った", &mut sc).unwrap();
        assert_eq!(s, "写真/を/撮っ/た");
        assert_eq!(spans.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(), vec![(0, 4), (4, 5), (5, 7), (7, 8)]);
        assert_eq!(surfs("写真を取った", &mut sc).unwrap().1, "写真/を/取っ/た");
        // 辞書にない書き方は、かなのままなら当てはまる
        assert_eq!(surfs("写真をトッた", &mut sc).unwrap().1, "写真/を/トッ/た");
        // 読みと合わない文・辞書にない書き方は当てはまらない
        assert!(surfs("写真を盗った", &mut sc).is_none());
        assert!(surfs("写真を撮る", &mut sc).is_none());
        // 当てはめた区切りで候補を並べ、書いた表記を 1 位にする
        let (spans, s) = conv.align(&mut sc, reading, &chars, "写真を取った").unwrap();
        let segs = conv.build(&mut sc, reading, &chars, &spans, Some(&s), "<BOS>", 5).unwrap();
        let got: Vec<&str> = segs.iter().map(|x| x.surface.as_str()).collect();
        assert_eq!(got, vec!["写真", "を", "取っ", "た"]);
        assert!(segs.iter().all(|x| x.surface == x.candidates[0].surface));
        assert!(segs[2].candidates.iter().any(|c| c.surface == "撮っ"));
    }
}
