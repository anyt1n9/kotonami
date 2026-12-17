//! ローマ字をひらがなに直す（ふつうの日本語入力と同じ打ち方）。
//!
//! - 子音を重ねると「っ」（kka → っか、tch → っち）。n は、あとが母音・y でなければ「ん」（nn・n' も「ん」）。
//! - 小さい字は x か l を前に（xa → ぁ、ltu → っ）。- → ー、, → 、、. → 。、[ ] → 「」。
//! - かな（カタカナはひらがなに）・数字はそのまま。全角の英数字は半角と同じに扱い、空白は捨てる。
//! - 読めない英字は、そのまま残す（呼ぶ側で確かめる）。

use crate::text::to_hira;

/// ローマ字の表（長いものから順に探す）。
const TABLE: &[(&str, &str)] = &[
    // 4 字
    ("xtsu", "っ"),
    ("ltsu", "っ"),
    // 3 字
    ("kya", "きゃ"),
    ("kyi", "きぃ"),
    ("kyu", "きゅ"),
    ("kye", "きぇ"),
    ("kyo", "きょ"),
    ("gya", "ぎゃ"),
    ("gyi", "ぎぃ"),
    ("gyu", "ぎゅ"),
    ("gye", "ぎぇ"),
    ("gyo", "ぎょ"),
    ("gwa", "ぐゎ"),
    ("sya", "しゃ"),
    ("syi", "しぃ"),
    ("syu", "しゅ"),
    ("sye", "しぇ"),
    ("syo", "しょ"),
    ("sha", "しゃ"),
    ("shi", "し"),
    ("shu", "しゅ"),
    ("she", "しぇ"),
    ("sho", "しょ"),
    ("zya", "じゃ"),
    ("zyi", "じぃ"),
    ("zyu", "じゅ"),
    ("zye", "じぇ"),
    ("zyo", "じょ"),
    ("jya", "じゃ"),
    ("jyi", "じぃ"),
    ("jyu", "じゅ"),
    ("jye", "じぇ"),
    ("jyo", "じょ"),
    ("tya", "ちゃ"),
    ("tyi", "ちぃ"),
    ("tyu", "ちゅ"),
    ("tye", "ちぇ"),
    ("tyo", "ちょ"),
    ("cya", "ちゃ"),
    ("cyi", "ちぃ"),
    ("cyu", "ちゅ"),
    ("cye", "ちぇ"),
    ("cyo", "ちょ"),
    ("cha", "ちゃ"),
    ("chi", "ち"),
    ("chu", "ちゅ"),
    ("che", "ちぇ"),
    ("cho", "ちょ"),
    ("tsa", "つぁ"),
    ("tsi", "つぃ"),
    ("tsu", "つ"),
    ("tse", "つぇ"),
    ("tso", "つぉ"),
    ("tha", "てゃ"),
    ("thi", "てぃ"),
    ("thu", "てゅ"),
    ("the", "てぇ"),
    ("tho", "てょ"),
    ("twu", "とぅ"),
    ("dya", "ぢゃ"),
    ("dyi", "ぢぃ"),
    ("dyu", "ぢゅ"),
    ("dye", "ぢぇ"),
    ("dyo", "ぢょ"),
    ("dha", "でゃ"),
    ("dhi", "でぃ"),
    ("dhu", "でゅ"),
    ("dhe", "でぇ"),
    ("dho", "でょ"),
    ("dwu", "どぅ"),
    ("nya", "にゃ"),
    ("nyi", "にぃ"),
    ("nyu", "にゅ"),
    ("nye", "にぇ"),
    ("nyo", "にょ"),
    ("hya", "ひゃ"),
    ("hyi", "ひぃ"),
    ("hyu", "ひゅ"),
    ("hye", "ひぇ"),
    ("hyo", "ひょ"),
    ("fya", "ふゃ"),
    ("fyu", "ふゅ"),
    ("fyo", "ふょ"),
    ("bya", "びゃ"),
    ("byi", "びぃ"),
    ("byu", "びゅ"),
    ("bye", "びぇ"),
    ("byo", "びょ"),
    ("pya", "ぴゃ"),
    ("pyi", "ぴぃ"),
    ("pyu", "ぴゅ"),
    ("pye", "ぴぇ"),
    ("pyo", "ぴょ"),
    ("mya", "みゃ"),
    ("myi", "みぃ"),
    ("myu", "みゅ"),
    ("mye", "みぇ"),
    ("myo", "みょ"),
    ("rya", "りゃ"),
    ("ryi", "りぃ"),
    ("ryu", "りゅ"),
    ("rye", "りぇ"),
    ("ryo", "りょ"),
    ("vya", "ゔゃ"),
    ("vyu", "ゔゅ"),
    ("vyo", "ゔょ"),
    ("wha", "うぁ"),
    ("whi", "うぃ"),
    ("whe", "うぇ"),
    ("who", "うぉ"),
    ("xya", "ゃ"),
    ("xyu", "ゅ"),
    ("xyo", "ょ"),
    ("lya", "ゃ"),
    ("lyu", "ゅ"),
    ("lyo", "ょ"),
    ("xtu", "っ"),
    ("ltu", "っ"),
    ("xwa", "ゎ"),
    ("lwa", "ゎ"),
    ("xka", "ゕ"),
    ("xke", "ゖ"),
    // 2 字
    ("ka", "か"),
    ("ki", "き"),
    ("ku", "く"),
    ("ke", "け"),
    ("ko", "こ"),
    ("ca", "か"),
    ("ci", "し"),
    ("cu", "く"),
    ("ce", "せ"),
    ("co", "こ"),
    ("qa", "くぁ"),
    ("qi", "くぃ"),
    ("qu", "く"),
    ("qe", "くぇ"),
    ("qo", "くぉ"),
    ("ga", "が"),
    ("gi", "ぎ"),
    ("gu", "ぐ"),
    ("ge", "げ"),
    ("go", "ご"),
    ("sa", "さ"),
    ("si", "し"),
    ("su", "す"),
    ("se", "せ"),
    ("so", "そ"),
    ("za", "ざ"),
    ("zi", "じ"),
    ("zu", "ず"),
    ("ze", "ぜ"),
    ("zo", "ぞ"),
    ("ja", "じゃ"),
    ("ji", "じ"),
    ("ju", "じゅ"),
    ("je", "じぇ"),
    ("jo", "じょ"),
    ("ta", "た"),
    ("ti", "ち"),
    ("tu", "つ"),
    ("te", "て"),
    ("to", "と"),
    ("da", "だ"),
    ("di", "ぢ"),
    ("du", "づ"),
    ("de", "で"),
    ("do", "ど"),
    ("na", "な"),
    ("ni", "に"),
    ("nu", "ぬ"),
    ("ne", "ね"),
    ("no", "の"),
    ("ha", "は"),
    ("hi", "ひ"),
    ("hu", "ふ"),
    ("he", "へ"),
    ("ho", "ほ"),
    ("fa", "ふぁ"),
    ("fi", "ふぃ"),
    ("fu", "ふ"),
    ("fe", "ふぇ"),
    ("fo", "ふぉ"),
    ("ba", "ば"),
    ("bi", "び"),
    ("bu", "ぶ"),
    ("be", "べ"),
    ("bo", "ぼ"),
    ("pa", "ぱ"),
    ("pi", "ぴ"),
    ("pu", "ぷ"),
    ("pe", "ぺ"),
    ("po", "ぽ"),
    ("ma", "ま"),
    ("mi", "み"),
    ("mu", "む"),
    ("me", "め"),
    ("mo", "も"),
    ("ya", "や"),
    ("yi", "い"),
    ("yu", "ゆ"),
    ("ye", "いぇ"),
    ("yo", "よ"),
    ("ra", "ら"),
    ("ri", "り"),
    ("ru", "る"),
    ("re", "れ"),
    ("ro", "ろ"),
    ("wa", "わ"),
    ("wi", "うぃ"),
    ("wu", "う"),
    ("we", "うぇ"),
    ("wo", "を"),
    ("va", "ゔぁ"),
    ("vi", "ゔぃ"),
    ("vu", "ゔ"),
    ("ve", "ゔぇ"),
    ("vo", "ゔぉ"),
    ("xa", "ぁ"),
    ("xi", "ぃ"),
    ("xu", "ぅ"),
    ("xe", "ぇ"),
    ("xo", "ぉ"),
    ("la", "ぁ"),
    ("li", "ぃ"),
    ("lu", "ぅ"),
    ("le", "ぇ"),
    ("lo", "ぉ"),
    ("xn", "ん"),
    // 1 字
    ("a", "あ"),
    ("i", "い"),
    ("u", "う"),
    ("e", "え"),
    ("o", "お"),
    ("-", "ー"),
    (",", "、"),
    (".", "。"),
    ("[", "「"),
    ("]", "」"),
    ("~", "〜"),
    ("!", "！"),
    ("?", "？"),
];

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'i' | 'u' | 'e' | 'o')
}

/// 全角の英数字・記号（！〜～）を半角に、英大文字を小文字にする。
fn narrow(c: char) -> char {
    let c = match c {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
        '\u{3000}' => ' ',
        _ => c,
    };
    c.to_ascii_lowercase()
}

/// ローマ字（とかなの混じったもの）を、ひらがなの読みにする。
pub fn to_kana(input: &str) -> String {
    let s: Vec<char> = input.chars().map(narrow).filter(|c| !c.is_whitespace()).collect();
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        let next = s.get(i + 1).copied();
        if !c.is_ascii() {
            out.push_str(&to_hira(&c.to_string()));
            i += 1;
            continue;
        }
        // n：あとが母音・y なら な行（下の表で）。nn は、そのあとが母音・y なら「ん」＋な行（konnichiha）、でなければ「ん」
        if c == 'n' {
            match next {
                Some(v) if is_vowel(v) || v == 'y' => {}
                Some('n') => {
                    let after = s.get(i + 2).copied();
                    out.push('ん');
                    i += if after.is_some_and(|v| is_vowel(v) || v == 'y') { 1 } else { 2 };
                    continue;
                }
                Some('\'') => {
                    out.push('ん');
                    i += 2;
                    continue;
                }
                _ => {
                    out.push('ん');
                    i += 1;
                    continue;
                }
            }
        }
        // 子音を重ねると「っ」（tch・cch も）
        let doubled = next == Some(c) || (c == 't' && next == Some('c') && s.get(i + 2) == Some(&'h'));
        if c.is_ascii_lowercase() && !is_vowel(c) && c != 'n' && doubled {
            out.push('っ');
            i += 1;
            continue;
        }
        let rest: String = s[i..s.len().min(i + 4)].iter().collect();
        match TABLE.iter().find(|(r, _)| rest.starts_with(r)) {
            Some((r, k)) => {
                out.push_str(k);
                i += r.chars().count();
            }
            None => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

/// 読めない英字が残っていれば、それを返す。
pub fn leftover(kana: &str) -> Option<String> {
    let bad: String = kana.chars().filter(|c| c.is_ascii_alphabetic() || *c == '\'').collect();
    (!bad.is_empty()).then_some(bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn romaji() {
        for (r, k) in [
            ("kasawosasiteaeruku", "かさをさしてあえるく"),
            ("konnichiha", "こんにちは"),
            ("konnnichiha", "こんにちは"),
            ("sannin", "さんにん"),
            ("kin'en", "きんえん"),
            ("hon", "ほん"),
            ("kanji", "かんじ"),
            ("gakkou", "がっこう"),
            ("matcha", "まっちゃ"),
            ("shashin", "しゃしん"),
            ("tsukue", "つくえ"),
            ("fairu", "ふぁいる"),
            ("ti-mu", "ちーむ"),
            ("onna", "おんな"),
            ("kyou", "きょう"),
            ("xtu", "っ"),
            ("Ｓｕｓｈｉ", "すし"),
            ("ほんwoyomu", "ほんをよむ"),
            ("カサ", "かさ"),
            ("tenki ga ii", "てんきがいい"),
            ("2kai", "2かい"),
            ("ne.", "ね。"),
        ] {
            assert_eq!(to_kana(r), k, "{r}");
        }
        assert_eq!(leftover(&to_kana("kasa")), None);
        assert_eq!(leftover(&to_kana("kasak")), Some("k".to_string()));
    }
}
