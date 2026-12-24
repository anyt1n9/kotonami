//! kotonami の変換エンジン：自分の文章と、いま書いている文脈から、合う漢字を変換の一番上に出す。
//!
//! - [`dictionary`]：システム辞書（Mozc のオープンソース版）と、品詞どうしのつながりのコスト
//! - [`base`]：基礎の記録（一般の文章から学んだ、多くの人の書き方）
//! - [`analyze`]：文章を読みと表記に分ける（Sudachi）
//! - [`reverse`]：辞書を表記から引いて、文章に読みをつける（形態素解析の代わり。ブラウザ版が自分の文章から学ぶ）
//! - [`user_model`]：あなたの書き方を覚える（頻度・直前の語・話題・自分の辞書）。保存・消す
//! - [`engine`]：変換（1 段目：区切り方、2 段目：候補の並べ直し）と予測変換
//! - [`eval`]：精度を測る
//! - [`romaji`]：ローマ字をひらがなに直す
//!
//! Python の試作（ime/）を、同じ計算のまま移したもの。設計は DESIGN.md。
//!
//! feature `sudachi`（既定で入る）を外すと、形態素解析なしで組み立てられる（ブラウザ版の web/ が使う）。
//! そのときは [`analyze::Analyzer`]・[`eval`]・文章から学ぶ・文章から文脈を作る関数が抜ける。

pub mod analyze;
pub mod base;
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

/// SudachiDict core の辞書。
pub fn sudachi_dic(data: &Path) -> PathBuf {
    data.join("sudachi").join("system.dic")
}
