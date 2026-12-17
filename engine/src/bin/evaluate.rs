//! あなたの文章で、変換の精度を測る。
//!
//! 条件
//!   A 辞書だけ
//!   B あなたの過去の文章から学習（頻度・直前の語・自分の辞書）
//!   C B ＋ 文脈（話題・文書内の繰り返し）
//!   D C ＋ 打ちながら学ぶ（1 行打ち終わるたびに、その行を覚える。実際の IME と同じ）
//!
//! 使い方：kotonami-eval --train a.md b.md --test c.md [--examples 句ごとの結果.jsonl] [--params '{"alpha": 4}']
//! 学習した記録を保存して見るときは --save-model 学習.json（Python の試作と同じ形）。

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::Params;
use kotonami_engine::eval::{lines, run, Collect};
use kotonami_engine::user_model::UserModel;
use kotonami_engine::{data_dir, mozc_dir, sudachi_dic};

struct Args {
    train: Vec<PathBuf>,
    test: PathBuf,
    examples: Option<PathBuf>,
    params: String,
    save_model: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut train = Vec::new();
    let (mut test, mut examples, mut params, mut save_model) = (None, None, "{}".to_string(), None);
    let mut it = std::env::args().skip(1).peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--train" => {
                while let Some(v) = it.next_if(|v| !v.starts_with("--")) {
                    train.push(PathBuf::from(v));
                }
            }
            "--test" => test = Some(PathBuf::from(it.next().context("--test のあとにファイルがありません")?)),
            "--examples" => {
                examples = Some(PathBuf::from(it.next().context("--examples のあとにファイルがありません")?))
            }
            "--params" => params = it.next().context("--params のあとに JSON がありません")?,
            "--save-model" => {
                save_model = Some(PathBuf::from(it.next().context("--save-model のあとにファイルがありません")?))
            }
            other => bail!("知らない引数です：{other}"),
        }
    }
    Ok(Args { train, test: test.context("--test が要ります")?, examples, params, save_model })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    let mut user = UserModel::new();
    for p in &args.train {
        let text = fs::read_to_string(p).with_context(|| format!("{} を読めません", p.display()))?;
        user.learn_text(&text, &mut analyzer, &sysdict);
    }
    if let Some(p) = &args.save_model {
        user.save(p)?;
    }
    let test_text = fs::read_to_string(&args.test).with_context(|| format!("{} を読めません", args.test.display()))?;
    eprintln!("学習した量: {}", serde_json::to_string(&user.stats())?);

    let extra: serde_json::Value = serde_json::from_str(&args.params).context("--params の JSON が読めません")?;
    let with = |kv: serde_json::Value| -> Result<Params> {
        let mut m = extra.as_object().cloned().unwrap_or_default();
        for (k, v) in kv.as_object().unwrap() {
            m.insert(k.clone(), v.clone());
        }
        Ok(serde_json::from_value(serde_json::Value::Object(m))?)
    };
    let test = lines(&test_text, &mut analyzer);
    let mut collect = Collect::new();
    let c = &mut collect;
    let rows = [
        run(
            &sysdict,
            &mut analyzer,
            None,
            &test,
            &with(serde_json::json!({"use_user": false, "use_context": false}))?,
            false,
            "A 辞書だけ",
            Some(c),
        ),
        run(
            &sysdict,
            &mut analyzer,
            Some(&user),
            &test,
            &with(serde_json::json!({"use_context": false}))?,
            false,
            "B 過去の文章から学習",
            Some(c),
        ),
        run(&sysdict, &mut analyzer, Some(&user), &test, &with(serde_json::json!({}))?, false, "C B＋文脈", Some(c)),
        run(
            &sysdict,
            &mut analyzer,
            Some(&user),
            &test,
            &with(serde_json::json!({}))?,
            true,
            "D C＋打ちながら学ぶ",
            Some(c),
        ),
    ];
    for row in &rows {
        println!("{}", serde_json::to_string(row)?);
    }
    if let Some(p) = &args.examples {
        let mut f = std::io::BufWriter::new(fs::File::create(p)?);
        for ((r, s), outs) in &collect {
            let mut obj = serde_json::Map::new();
            obj.insert("読み".into(), r.clone().into());
            obj.insert("正解".into(), s.clone().into());
            for (k, v) in outs {
                obj.insert(k.clone(), v.clone().into());
            }
            writeln!(f, "{}", serde_json::Value::Object(obj))?;
        }
    }
    Ok(())
}
