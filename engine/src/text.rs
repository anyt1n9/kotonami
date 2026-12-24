//! 文字の種類の判定と、文・行への分け方。
//!
//! Python の試作（ime/analyze.py）と結果が同じになるように作っている。
//! Python の str.isdigit()・str.isspace()・str.splitlines() は Rust の標準と範囲が違うので、
//! Python から作った表（pytables.rs）と、同じ区切りの一覧を使う。

use crate::pytables::{PY_DIGIT, PY_SPACE};

fn in_table(c: char, table: &[(u32, u32)]) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(a, b)| {
            if b < c {
                std::cmp::Ordering::Less
            } else if a > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Python の str.isdigit() と同じ（全角の数字・上付きの数字なども含む）。
pub fn is_digit(c: char) -> bool {
    in_table(c, PY_DIGIT)
}

/// Python の str.isspace() と同じ（全角の空白も含む）。
pub fn is_space(c: char) -> bool {
    in_table(c, PY_SPACE)
}

/// Python の str.strip() と同じ。
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

pub(crate) fn is_hira(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}' | '\u{309D}' | '\u{309E}' | '\u{30FC}')
}

pub(crate) fn is_kata(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FA}' | '\u{30FC}'..='\u{30FE}')
}

pub(crate) fn is_ja(c: char) -> bool {
    matches!(c,
        '\u{3041}'..='\u{3096}' | '\u{309D}' | '\u{309E}' | '\u{30A1}'..='\u{30FA}' | '\u{30FC}'..='\u{30FE}'
        | '\u{3005}' | '\u{3006}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}')
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{3005}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}')
}

/// 漢字かカタカナか（語の芯に入る字）。
pub fn is_kanji_or_kata(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FA}') || is_kanji(c)
}

fn full(s: &str, f: fn(char) -> bool) -> bool {
    !s.is_empty() && s.chars().all(f)
}

/// ひらがなだけでできているか（長音の「ー」とゝゞも含む）。
pub fn is_hiragana(s: &str) -> bool {
    full(s, is_hira)
}

/// カタカナをひらがなに（ァ〜ヶ）。
pub fn to_hira(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap(),
            _ => c,
        })
        .collect()
}

/// ひらがなをカタカナに（ぁ〜ゖ）。候補にいつもカタカナを入れるときに使う。
pub fn to_kata(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'ぁ'..='ゖ' => char::from_u32(c as u32 + 0x60).unwrap(),
            _ => c,
        })
        .collect()
}

/// 漢字が入っているか。
pub fn has_kanji(s: &str) -> bool {
    s.chars().any(is_kanji)
}

/// 表記の学習に使う「語の芯」とその読み。表記と読みに共通する前後のひらがなを外したもの。
///
/// 付け/つけ → (付, つ)、分からない/わからない → (分, わ)、その時/そのとき → (時, とき)、
/// やり取り/やりとり → (取, と)。活用形や複合語が違っても、同じ漢字の部分は同じ芯になる。漢字がなければ None。
pub fn stem<'a>(surface: &'a str, reading: &'a str) -> Option<(&'a str, &'a str)> {
    let okuri = |c: char| matches!(c, '\u{3041}'..='\u{3096}');
    let (mut s, mut r) = (surface, reading);
    while let (Some(a), Some(b)) = (s.chars().next(), r.chars().next()) {
        if a != b || !okuri(a) {
            break;
        }
        s = &s[a.len_utf8()..];
        r = &r[b.len_utf8()..];
    }
    while let (Some(a), Some(b)) = (s.chars().next_back(), r.chars().next_back()) {
        if a != b || !okuri(a) {
            break;
        }
        s = &s[..s.len() - a.len_utf8()];
        r = &r[..r.len() - b.len_utf8()];
    }
    (has_kanji(s) && !r.is_empty()).then_some((s, r))
}

/// 話題の手がかりにする「語の芯」。送りがなを外した漢字・カタカナの部分。
///
/// 書い・書く → 書、鑑賞 → 鑑賞、すりガラス → すりガラス。ひらがなだけの語は None。
pub fn word_key(surface: &str) -> Option<&str> {
    let k = surface.trim_end_matches(|c| matches!(c, '\u{3041}'..='\u{3096}'));
    if !k.is_empty() && k.chars().any(is_kanji_or_kata) {
        Some(k)
    } else {
        None
    }
}

/// 語の芯から送りがな（ひらがな）を除いた骨組み。受け付 → 受付、見積も → 見積（送りがなだけが違う書き方をそろえる）。
pub fn skeleton(key: &str) -> String {
    key.chars().filter(|c| !matches!(c, '\u{3041}'..='\u{3096}')).collect()
}

/// 打つときの読み（ひらがな）。日本語でない（英数字・記号）なら None。
pub fn typing_reading(surface: &str, reading_form: &str) -> Option<String> {
    if full(surface, is_hira) {
        return Some(surface.to_string());
    }
    if full(surface, is_kata) {
        return Some(to_hira(surface));
    }
    if full(surface, is_ja) {
        let mut r = to_hira(reading_form);
        // Sudachi は「言う」を発音どおり「ユウ」と読む。打つときは「いう」。
        if surface.starts_with('言') && r.starts_with('ゆ') {
            r = format!("い{}", &r['ゆ'.len_utf8()..]);
        }
        return if full(&r, is_hira) { Some(r) } else { None };
    }
    None
}

/// 文に分ける（。！？!? と改行のあと）。Sudachi の上限より長い文は「、」で切る。
pub fn sentences(text: &str) -> Vec<String> {
    let mut parts: Vec<&str> = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if matches!(c, '。' | '！' | '？' | '!' | '?' | '\n') {
            let end = i + c.len_utf8();
            parts.push(&text[start..end]);
            start = end;
        }
    }
    parts.push(&text[start..]);

    let mut out = Vec::new();
    for p in parts {
        let mut s = strip(p);
        while s.len() > 40000 {
            // Sudachi の上限（49149 バイト）より短く
            let head: String = s.chars().take(10000).collect();
            let cut = match head.rfind('、') {
                Some(b) if b > 0 => head[..b].chars().count() + 1,
                _ => 10000,
            };
            let byte = s.char_indices().nth(cut).map(|(b, _)| b).unwrap_or(s.len());
            out.push(s[..byte].to_string());
            s = &s[byte..];
        }
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
    out
}

/// Python の str.splitlines() と同じ区切りで行に分ける（\r\n は 1 つ。最後の改行のあとに空の行は作らない）。
pub fn splitlines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = text.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let boundary = matches!(
            c,
            '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{1C}' | '\u{1D}' | '\u{1E}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if boundary {
            out.push(&text[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(j, '\n')) = it.peek() {
                    it.next();
                    end = j + 1;
                }
            }
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// 最後の n 文字（Python の text[-n:]）。
pub fn last_chars(text: &str, n: usize) -> &str {
    let count = text.chars().count();
    if count <= n {
        return text;
    }
    let byte = text.char_indices().nth(count - n).map(|(b, _)| b).unwrap();
    &text[byte..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kana() {
        assert_eq!(to_hira("カタカナヴヵヶー"), "かたかなゔゕゖー");
        assert_eq!(to_kata("かんしょう"), "カンショウ");
        assert!(is_hiragana("すべて"));
        assert!(!is_hiragana("すべテ"));
    }

    #[test]
    fn keys() {
        assert_eq!(word_key("書いた"), Some("書"));
        assert_eq!(word_key("鑑賞"), Some("鑑賞"));
        assert_eq!(word_key("すりガラス"), Some("すりガラス"));
        assert_eq!(word_key("すべて"), None);
        assert_eq!(stem("付け", "つけ"), Some(("付", "つ")));
        assert_eq!(stem("分からない", "わからない"), Some(("分", "わ")));
        assert_eq!(stem("その時", "そのとき"), Some(("時", "とき")));
        assert_eq!(stem("やり取り", "やりとり"), Some(("取", "と")));
        assert_eq!(stem("繋ぐ", "つなぐ"), Some(("繋", "つな")));
        assert_eq!(stem("すべて", "すべて"), None);
    }

    #[test]
    fn readings() {
        assert_eq!(typing_reading("鑑賞", "カンショウ").as_deref(), Some("かんしょう"));
        assert_eq!(typing_reading("言う", "ユウ").as_deref(), Some("いう"));
        assert_eq!(typing_reading("テスト", "テスト").as_deref(), Some("てすと"));
        assert_eq!(typing_reading("ABC", "エービーシー"), None);
    }

    #[test]
    fn split() {
        assert_eq!(sentences("今日は晴れ。明日は？ 雨\nです"), vec!["今日は晴れ。", "明日は？", "雨", "です"]);
        assert_eq!(splitlines("a\r\nb\rc\n\nd\n"), vec!["a", "b", "c", "", "d"]);
        assert_eq!(splitlines(""), Vec::<&str>::new());
        assert_eq!(strip("\u{3000} あ \t"), "あ");
        assert_eq!(last_chars("あいうえお", 3), "うえお");
        assert!(is_digit('０') && is_digit('²') && !is_digit('½'));
    }
}
