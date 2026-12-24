//! 強さを 1 つずつ動かして、調整用の文章で C（学習＋文脈）の完全一致を比べる。
//!
//! kotonami-tune --train 学習用1.md 学習用2.md --dev 調整用.md
//!
//! 試験に使う文章は、ここに渡さない（最後の試験の数字が、合わせ込みで良く見えないように）。
//! 基礎の記録は data/base/base.tsv があれば使う（--no-base で使わない）。

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::base::BaseModel;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::Params;
use kotonami_engine::eval::{lines, run};
use kotonami_engine::user_model::UserModel;
use kotonami_engine::{base_file, data_dir, mozc_dir, sudachi_dic};

const GRID: [(&str, &[f64]); 7] = [
    ("alpha", &[2.0, 4.0, 8.0, 16.0]),
    ("beta", &[0.5, 1.0, 2.0]),
    ("gamma", &[2.0, 4.0, 8.0, 16.0]),
    ("seg_w", &[0.0, 150.0, 300.0, 450.0]),
    ("margin", &[2000.0, 3000.0, 4500.0]),
    ("w_topic", &[0.0, 0.3, 1.0, 2.0]),
    ("w_cache", &[0.0, 500.0, 1500.0, 3000.0]),
];

fn main() -> Result<()> {
    let (mut train, mut dev, mut no_base) = (Vec::new(), None, false);
    let mut it = std::env::args().skip(1).peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--train" => {
                while let Some(v) = it.next_if(|v| !v.starts_with("--")) {
                    train.push(PathBuf::from(v));
                }
            }
            "--dev" => dev = Some(PathBuf::from(it.next().context("--dev のあとにファイルがありません")?)),
            "--no-base" => no_base = true,
            other => bail!("知らない引数です：{other}"),
        }
    }
    let dev = dev.context("--dev が要ります")?;
    if train.is_empty() {
        bail!("--train が要ります");
    }

    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    let path = base_file(&data);
    let base = if !no_base && path.exists() { Some(BaseModel::open(&path)?) } else { None };
    let mut user = UserModel::new();
    for p in &train {
        user.learn_text(&fs::read_to_string(p)?, &mut analyzer, &sysdict);
    }
    let dev = lines(&fs::read_to_string(&dev)?, &mut analyzer, false, false, false);
    let mut best = serde_json::Map::new();
    for (k, vals) in GRID {
        let mut res = Vec::new();
        for &v in vals {
            let mut m = best.clone();
            m.insert(k.into(), serde_json::json!(v));
            let p: Params = serde_json::from_value(serde_json::Value::Object(m))?;
            let r = run(&sysdict, &mut analyzer, None, base.as_ref(), Some(&user), &dev, &p, false, false, "C", None);
            res.push((r.exact_pct, r.char_pct, v));
        }
        // 完全一致、文字の正解率、値の大きい順（tune.py と同じ）
        res.sort_by(|a, b| b.partial_cmp(a).unwrap());
        best.insert(k.into(), serde_json::json!(res[0].2));
        let shown: Vec<String> = res.iter().map(|(e, c, v)| format!("({v}, {e:?}, {c:?})")).collect();
        println!("{k} [{}]", shown.join(", "));
    }
    println!("best {}", serde_json::Value::Object(best));
    Ok(())
}
