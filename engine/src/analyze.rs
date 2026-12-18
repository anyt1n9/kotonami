//! 文章を、読み（打つときのひらがな）と表記の並びに分ける。
//!
//! あなたが書いた文章から学習するときと、カーソルの前の文脈を読むときに使う。
//! 形態素解析は Sudachi（sudachi.rs 0.7.0。SudachiPy 0.7.0 の中身と同じ。Apache-2.0）と
//! SudachiDict core（Apache-2.0）。設定は SudachiPy の既定と同じもの（sudachi.rs に組み込みの sudachi.json）。

#[cfg(feature = "sudachi")]
use std::path::Path;
#[cfg(feature = "sudachi")]
use std::sync::Arc;

#[cfg(feature = "sudachi")]
use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
#[cfg(feature = "sudachi")]
use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
#[cfg(feature = "sudachi")]
use sudachi::config::Config;
#[cfg(feature = "sudachi")]
use sudachi::dic::dictionary::JapaneseDictionary;
#[cfg(feature = "sudachi")]
use sudachi::prelude::{Mode, MorphemeList};

#[cfg(feature = "sudachi")]
use crate::text::{typing_reading, word_key};

/// 品詞の粗い分類。SudachiDict（UniDic の品詞）と Mozc の辞書（IPAdic の品詞）で同じ名前にそろえる。
/// 学習した回数はこの分類ごとに覚える（助詞の「て」を何度打っても、名詞の「手」には効かないように）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Cls {
    N,
    V,
    ADJ,
    ADV,
    P,
    AUX,
    SUF,
    PRE,
    ADN,
    CONJ,
    INTJ,
    OTHER,
}

impl Cls {
    pub fn as_str(self) -> &'static str {
        match self {
            Cls::N => "N",
            Cls::V => "V",
            Cls::ADJ => "ADJ",
            Cls::ADV => "ADV",
            Cls::P => "P",
            Cls::AUX => "AUX",
            Cls::SUF => "SUF",
            Cls::PRE => "PRE",
            Cls::ADN => "ADN",
            Cls::CONJ => "CONJ",
            Cls::INTJ => "INTJ",
            Cls::OTHER => "OTHER",
        }
    }

    pub fn parse(s: &str) -> Option<Cls> {
        Some(match s {
            "N" => Cls::N,
            "V" => Cls::V,
            "ADJ" => Cls::ADJ,
            "ADV" => Cls::ADV,
            "P" => Cls::P,
            "AUX" => Cls::AUX,
            "SUF" => Cls::SUF,
            "PRE" => Cls::PRE,
            "ADN" => Cls::ADN,
            "CONJ" => Cls::CONJ,
            "INTJ" => Cls::INTJ,
            "OTHER" => Cls::OTHER,
            _ => return None,
        })
    }

    /// 内容語（名詞・動詞・形容詞・副詞）。区切り方に学習を少し効かせるのはこれだけ。
    pub fn is_content(self) -> bool {
        matches!(self, Cls::N | Cls::V | Cls::ADJ | Cls::ADV)
    }
}

/// SudachiDict の品詞（大分類）から粗い分類へ。
pub fn sudachi_class(major: &str) -> Cls {
    match major {
        "名詞" | "代名詞" | "形状詞" => Cls::N,
        "動詞" => Cls::V,
        "形容詞" => Cls::ADJ,
        "副詞" => Cls::ADV,
        "助詞" => Cls::P,
        "助動詞" => Cls::AUX,
        "接尾辞" => Cls::SUF,
        "接頭辞" => Cls::PRE,
        "連体詞" => Cls::ADN,
        "接続詞" => Cls::CONJ,
        "感動詞" => Cls::INTJ,
        _ => Cls::OTHER,
    }
}

/// Mozc の辞書の品詞の名前（id.def の「名詞,一般,*,…」）から粗い分類へ。
pub fn ipadic_class(pos_name: &str) -> Cls {
    let f: Vec<&str> = pos_name.split(',').collect();
    if matches!(f[0], "名詞" | "動詞" | "形容詞") && f.len() > 1 && f[1] == "接尾" {
        return Cls::SUF;
    }
    match f[0] {
        "名詞" => Cls::N,
        "動詞" => Cls::V,
        "形容詞" => Cls::ADJ,
        "副詞" => Cls::ADV,
        "助詞" => Cls::P,
        "助動詞" => Cls::AUX,
        "接頭詞" => Cls::PRE,
        "連体詞" => Cls::ADN,
        "接続詞" => Cls::CONJ,
        "感動詞" => Cls::INTJ,
        _ => Cls::OTHER,
    }
}

/// 話題の手がかりにする品詞（内容語）。
pub const CONTENT_POS: [&str; 5] = ["名詞", "動詞", "形容詞", "形状詞", "副詞"];

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub surface: String,
    /// 打つときのひらがな。日本語でない（英数字・記号）なら None
    pub reading: Option<String>,
    /// 品詞の大分類（Sudachi の名前）
    pub pos: String,
    pub content: bool,
    pub key: Option<String>,
    pub cls: Cls,
    /// 正規化した形（つなが → 繋ぐ、とき → 時、について の つい → つく）。かなで書いた語の漢字を知るのに使う
    pub lemma: String,
    /// 辞書の形（書いたままの字で。つなが → つなぐ）
    pub base: String,
}

/// 区切りの単位。A は短い単位、C は長い単位（使用量・利用規約など）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    A,
    C,
}

#[cfg(feature = "sudachi")]
type Dic = Arc<JapaneseDictionary>;

#[cfg(feature = "sudachi")]
pub struct Analyzer {
    a: StatefulTokenizer<Dic>,
    c: StatefulTokenizer<Dic>,
    out: MorphemeList<Dic>,
}

#[cfg(feature = "sudachi")]
impl Analyzer {
    /// SudachiDict の system.dic を開く（約 200MB。中身は必要な所だけ読む）。
    pub fn open(system_dic: &Path) -> Result<Analyzer> {
        let cfg = Config::new(None, None, Some(system_dic.to_path_buf()))
            .with_context(|| format!("Sudachi の設定を作れません（{}）", system_dic.display()))?;
        let dict = Arc::new(
            JapaneseDictionary::from_cfg(&cfg)
                .with_context(|| format!("Sudachi の辞書を開けません（{}）", system_dic.display()))?,
        );
        Ok(Analyzer {
            a: StatefulTokenizer::new(dict.clone(), Mode::A),
            c: StatefulTokenizer::new(dict.clone(), Mode::C),
            out: MorphemeList::empty(dict),
        })
    }

    /// 1 文を語に分ける。文は text::sentences で分けたもの（Sudachi の上限より短い）。
    pub fn tokens(&mut self, sentence: &str, unit: Unit) -> Vec<Token> {
        let tk = match unit {
            Unit::A => &mut self.a,
            Unit::C => &mut self.c,
        };
        tk.reset().push_str(sentence);
        tk.do_tokenize().expect("Sudachi の解析に失敗しました");
        self.out.collect_results(tk).expect("Sudachi の結果を取り出せません");
        let mut out = Vec::with_capacity(self.out.len());
        for m in self.out.iter() {
            let surface = m.surface().to_string();
            let pos_full = m.part_of_speech();
            let pos = pos_full[0].clone();
            let reading = typing_reading(&surface, m.reading_form());
            let content = CONTENT_POS.contains(&pos.as_str()) && reading.is_some();
            let key = word_key(&surface).map(str::to_string);
            let cls = sudachi_class(&pos);
            let (lemma, base) = (m.normalized_form().to_string(), m.dictionary_form().to_string());
            out.push(Token { surface, reading, pos, content, key, cls, lemma, base });
        }
        out
    }
}
