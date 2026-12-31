//! kotonami の変換エンジン：自分の文章と、いま書いている文脈から、合う漢字を変換の一番上に出す。
//!
//! - [`dictionary`]：システム辞書（Mozc のオープンソース版）と、品詞どうしのつながりのコスト
//! - [`base`]：基礎の記録（一般の文章から学んだ、多くの人の書き方）
//! - [`analyze`]：文章を読みと表記に分ける（Sudachi）
//! - [`reverse`]：辞書を表記から引いて、文章に読みをつける（形態素解析の代わり。ブラウザ版が自分の文章から学ぶ）
//! - [`user_model`]：あなたの書き方を覚える（頻度・直前の語・話題・自分の辞書）。保存・消す
//! - [`engine`]：変換（1 段目：区切り方、2 段目：候補の並べ直し、最後に文全体の選び直し）と予測変換
//! - [`charlm`]：文字の言語モデル（文全体を選び直すのに使う）
//! - [`zenz`]：zenz（かな漢字変換用の小さな GPT-2）で文の候補に点をつける
//! - [`eval`]：精度を測る
//! - [`romaji`]：ローマ字をひらがなに直す
//!
//! Python の試作（ime/）を、同じ計算のまま移したもの。設計は DESIGN.md。
//!
//! feature `sudachi`（既定で入る）を外すと、形態素解析なしで組み立てられる（ブラウザ版の web/ が使う）。
//! そのときは [`analyze::Analyzer`]・[`eval`]・文章から学ぶ・文章から文脈を作る関数が抜ける。

pub mod analyze;
pub mod base;
pub mod charlm;
pub mod corpus;
pub mod dictionary;
pub mod embed;
pub mod engine;
#[cfg(feature = "sudachi")]
pub mod eval;
mod pytables;
pub mod reverse;
pub mod romaji;
pub mod text;
pub mod user_model;
pub mod zenz;

use std::path::{Path, PathBuf};

/// 辞書の置き場所（data/）。KOTONAMI_DATA で変えられる。
pub fn data_dir() -> PathBuf {
    std::env::var_os("KOTONAMI_DATA").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("data"))
}

/// Mozc の辞書の置き場所。
pub fn mozc_dir(data: &Path) -> PathBuf {
    data.join("mozc")
}

/// 基礎の記録（scripts/build_base.sh が作る）。
pub fn base_file(data: &Path) -> PathBuf {
    data.join("base").join("base.tsv")
}

/// 文字の言語モデル（kotonami-lm が作る。文全体を選び直すのに使う）。
pub fn charlm_file(data: &Path) -> PathBuf {
    data.join("base").join("charlm.bin")
}

/// zenz の置き場所（scripts/get_zenz.sh が重みなどを置く）。
pub fn zenz_dir(data: &Path) -> PathBuf {
    data.join("zenz")
}

/// zenz を、あれば読む（--no-zenz なら use を false に）。読んだらかかった時間を stderr に出す。
pub fn open_zenz(dir: &Path, use_zenz: bool) -> anyhow::Result<Option<zenz::Zenz>> {
    if !use_zenz || !dir.join("model.safetensors").exists() {
        return Ok(None);
    }
    let t = std::time::Instant::now();
    let z = zenz::Zenz::open(dir)?;
    eprintln!("（zenz：{} を {:.1} 秒で読み込み）", dir.display(), t.elapsed().as_secs_f64());
    Ok(Some(z))
}

/// 次の語の予測と、zenz で選ぶときの文の点に使う文字の GPT-2 の置き場所（scripts/get_chargpt.sh が置く）。
pub fn chargpt_dir(data: &Path) -> PathBuf {
    data.join("chargpt")
}

/// 文字の GPT-2 を、あれば読む（use が false なら読まない）。読んだらかかった時間を stderr に出す。
pub fn open_chargpt(dir: &Path, use_gpt: bool) -> anyhow::Result<Option<zenz::CharGpt>> {
    if !use_gpt || !dir.join("model.safetensors").exists() {
        return Ok(None);
    }
    let t = std::time::Instant::now();
    let g = zenz::CharGpt::open(dir)?;
    eprintln!("（文字の GPT-2：{} を {:.1} 秒で読み込み）", dir.display(), t.elapsed().as_secs_f64());
    Ok(Some(g))
}

/// 文字の言語モデルを、あれば読む（--no-lm なら use を false に）。読んだら大きさを stderr に出す。
pub fn open_charlm(path: &Path, use_lm: bool) -> anyhow::Result<Option<charlm::CharLm>> {
    if !use_lm || !path.exists() {
        return Ok(None);
    }
    let t = std::time::Instant::now();
    let lm = charlm::CharLm::open(path)?;
    eprintln!("（文字の言語モデル：並びの数 {:?} を {:.1} 秒で読み込み）", lm.sizes(), t.elapsed().as_secs_f64());
    Ok(Some(lm))
}

/// SudachiDict core の辞書。
pub fn sudachi_dic(data: &Path) -> PathBuf {
    data.join("sudachi").join("system.dic")
}
