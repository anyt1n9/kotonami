//! 見本：同じ読みでも、あなたの過去の文章と、いま書いている文脈で、いちばん上の候補が変わる。
//!
//! cargo run --release --bin kotonami-demo

use std::time::Instant;

use anyhow::Result;
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::base::BaseModel;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::{Context, Converter, Params};
use kotonami_engine::user_model::{prev_marker, UserModel};
use kotonami_engine::{base_file, charlm_file, data_dir, mozc_dir, open_charlm, sudachi_dic};

/// 「あなたが前に書いた文章」の見本（この試作のために書いた短い文。demo.py と同じ）
const PAST_WRITING: &str = "\
週末はホールでオーケストラの演奏を鑑賞した。指揮者の解釈が新鮮だった。
美術館で印象派の絵画を鑑賞した。ゆっくり作品を見られる平日の午前がいい。
映画を鑑賞したあと、感想をノートにまとめた。
水槽で熱帯魚を飼っている。ネオンテトラの群れを観賞するのが毎晩の楽しみだ。
水草も観賞用に育てている。水槽の照明を替えたら熱帯魚の色がきれいに見えた。
庭のバラが咲いたので、家族で花を観賞した。
アンテナの近くで電波が干渉して、ラジオに雑音が入った。
無線の干渉を減らすために周波数を変えた。電波の強さも測ってみた。
二つの波が重なると干渉して模様ができる。
今日は駅まで歩いた。帰りにパン屋に寄った。
仕事の資料をまとめて、会議の準備をした。
明日は朝から雨らしい。傘を忘れないようにする。
";

/// 基礎（一般の文章から学んだ記録）で変わる読みの見本（この試作のために書いた文。demo.py と同じ）。
/// 「写真を」「服を」は、助詞の前の語まで見て直るもの。最後の一つは悪くなる例：百科事典の文章では「で」のあとは
/// 「乾燥」が多く、「読んで」のあとの「感想」は少なすぎて数えていない。
const BASE_CASES: [&str; 7] = [
    "がらすのさらにさらだをもる",
    "しょうでんりょくのせっけい",
    "あめがふってきた",
    "しゃしんをとる",
    "ふくをきる",
    "かさをさしてあるく",
    "ほんをよんでかんそうをかく",
];

const CASES: [(&str, &str); 3] = [
    ("昨日はホールでピアノの演奏を", "かんしょうした"),
    ("水槽の熱帯魚を", "かんしょうした"),
    ("隣の無線の電波が", "かんしょうした"),
];

fn show(conv: &Converter, before: &str, reading: &str, analyzer: &mut Analyzer) {
    let ctx = Context::from_text(before, analyzer, 300);
    let t = Instant::now();
    let segs = conv.convert(reading, Some(&ctx), 8, prev_marker(before));
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let out: String = segs.iter().map(|s| s.surface.as_str()).collect();
    println!("  {before}［{reading}］ → {before}{out}   ({ms:.1} ms)");
    for s in &segs {
        if s.candidates.len() > 3 && s.candidates[0].surface != s.reading {
            let list: Vec<String> = s
                .candidates
                .iter()
                .take(4)
                .enumerate()
                .map(|(i, c)| {
                    let why = if c.why.is_empty() { String::new() } else { format!("（{}）", c.why) };
                    format!("{}.{}{}", i + 1, c.surface, why)
                })
                .collect();
            println!("      候補：{}", list.join("  "));
        }
    }
}

fn main() -> Result<()> {
    let data = data_dir();
    let t = Instant::now();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    println!(
        "（辞書 {} 読み・{} 語と Sudachi を {:.2} 秒で読み込み）\n",
        sysdict.n_readings(),
        sysdict.n_entries(),
        t.elapsed().as_secs_f64()
    );

    let path = base_file(&data);
    let t = Instant::now();
    let base = if path.exists() { Some(BaseModel::open(&path)?) } else { None };
    let lm = open_charlm(&charlm_file(&data), true)?;
    if let Some(b) = &base {
        let z = b.sizes();
        println!(
            "（基礎の記録 {} 読み・直前の語との組 {}・助詞の前の語との組 {}・辞書にない名詞 {} を {:.2} 秒で読み込み）\n",
            z.readings,
            z.pairs,
            z.triples,
            z.words,
            t.elapsed().as_secs_f64()
        );
        let dict_only = Converter::new(&sysdict, None, Params::default());
        let with_base = Converter::new(&sysdict, None, Params::default()).with_base(base.as_ref()).with_lm(lm.as_ref());
        println!("■ 基礎（一般の文章から学んだ記録）の効き目：辞書だけ → 辞書＋基礎");
        for reading in BASE_CASES {
            let a = dict_only.convert_text(reading, None, "<BOS>");
            let b = with_base.convert_text(reading, None, "<BOS>");
            println!("  {reading} → {a} → {b}");
        }
        println!("  （基礎は一般の文章の傾向なので、最後のように悪くなる読みもある。あなたの文章で学んだ読みでは、あなたの書き方が先に効く）");
        println!();
    } else {
        println!("（基礎の記録がないので、辞書だけで変換します。作るときは scripts/build_base.sh）\n");
    }

    println!("{}", if base.is_some() { "■ 学習なし（辞書＋基礎）" } else { "■ 学習なし（辞書だけ）" });
    let plain = Converter::new(&sysdict, None, Params::default()).with_base(base.as_ref()).with_lm(lm.as_ref());
    for (before, reading) in CASES {
        show(&plain, before, reading, &mut analyzer);
    }

    let mut user = UserModel::new();
    user.learn_text(PAST_WRITING, &mut analyzer, &sysdict);
    let conv = Converter::new(&sysdict, Some(&user), Params::default()).with_base(base.as_ref()).with_lm(lm.as_ref());
    println!("\n■ あなたの過去の文章を学習したあと（文脈で選ぶ）");
    for (before, reading) in CASES {
        show(&conv, before, reading, &mut analyzer);
    }

    println!("\n■ 予測変換（「かんしょ」まで打ったところ）");
    for (before, _) in CASES {
        let ctx = Context::from_text(before, &mut analyzer, 300);
        let t = Instant::now();
        let list: Vec<String> =
            conv.predict("かんしょ", Some(&ctx), 5, prev_marker(before)).into_iter().map(|c| c.surface).collect();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        println!("  {before}… → {}   ({ms:.1} ms)", list.join("  "));
    }
    Ok(())
}
