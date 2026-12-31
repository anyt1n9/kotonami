//! あなたの文章で、変換の精度を測る。
//!
//! 条件
//!   A 辞書だけ（基礎の記録があれば「辞書＋基礎」）
//!   B あなたの過去の文章から学習（頻度・直前の語・自分の辞書）
//!   C B ＋ 文脈（話題・文書内の繰り返し）
//!   D C ＋ 打ちながら学ぶ（1 行打ち終わるたびに、その行を覚える。実際の IME と同じ）
//!   E 辞書（＋基礎）＋文脈。あなたの記録はまだ空（はじめて使うとき。基礎の話題と文書内の繰り返しだけが効く）
//!
//! 使い方：kotonami-eval --train a.md b.md --test c.md [--examples 句ごとの結果.jsonl] [--params '{"alpha": 4}']
//! 学習した記録を保存して見るときは --save-model 学習.json（Python の試作と同じ形）。
//! 基礎の記録は data/base/base.tsv があれば使う（--base で別のファイル、--no-base で使わない）。
//! 文字の言語モデル（文全体を選び直す）は data/base/charlm.bin があれば使う（--lm で別のファイル、--no-lm で使わない）。
//! zenz（文の候補に点をつける）は data/zenz/ にあれば使う（--zenz で別の置き場所、--no-zenz で使わない。
//! --zenz-threads で計算に使うスレッドの数。取ってくるのは scripts/get_zenz.sh）。
//! zenz を使うときは、文字の GPT-2（文の候補に、左の文章からの続きやすさで点を足す）も data/chargpt/ にあれば使う
//! （--gpt で別の置き場所、--no-gpt で使わない。取ってくるのは scripts/get_chargpt.sh）。
//! 一部の条件だけ測るときは --conds AC など（既定は ABCD）。
//! --docs：テストの文章を空の行で別の文書に分ける（前の文書の文章を文脈にしない）。
//! --whole：句読点で分けず、1 文ずつ変換して確かめる（文を打ち終えてから変換するとき）。
//! --alts：テストの文章の「{聞|聴}いて」のような印を読み、どの書き方でも正解にする。
//! --reverse：学ぶとき（--train・打ちながら学ぶ）と文脈を作るときに、形態素解析の代わりに辞書を表記から引いて読みをつける
//! （ブラウザ版と同じ。テストの文章の読みは、いつも形態素解析で作る）。
//! --variants：正解と同じ語の書き分けだけが違う結果（分かる・わかる、子供・子ども）も正解にした割合を「書き分けを許す」に出す。--examples もつけると、書き分けだけ違った句に「（条件）：書き分けだけ」をつける。
//! --typed：--train のファイルを、読ませる（ファイルごとに 1 つの文書）のではなく、打ちながら学んだものとして学ぶ
//! （1 行ずつ、その行までの空の行で区切った段落の文脈で「打った文章」に振り分ける。試し打ち・ブラウザ版で打ったときと同じ）。

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::base::BaseModel;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::{Context, Converter, Params};
use kotonami_engine::eval::{lines, run, Collect};
use kotonami_engine::reverse::Reader;
use kotonami_engine::text::{last_chars, splitlines, strip};
use kotonami_engine::user_model::{doc_name, UserModel};
use kotonami_engine::{
    base_file, chargpt_dir, charlm_file, data_dir, mozc_dir, open_chargpt, open_charlm, open_zenz, sudachi_dic,
    zenz_dir,
};

struct Args {
    train: Vec<PathBuf>,
    test: PathBuf,
    examples: Option<PathBuf>,
    params: String,
    save_model: Option<PathBuf>,
    base: Option<PathBuf>,
    no_base: bool,
    lm: Option<PathBuf>,
    no_lm: bool,
    zenz: Option<PathBuf>,
    no_zenz: bool,
    zenz_threads: Option<usize>,
    gpt: Option<PathBuf>,
    no_gpt: bool,
    conds: String,
    docs: bool,
    whole: bool,
    alts: bool,
    reverse: bool,
    variants: bool,
    typed: bool,
}

fn parse_args() -> Result<Args> {
    let mut train = Vec::new();
    let (mut test, mut examples, mut params, mut save_model, mut base) = (None, None, "{}".to_string(), None, None);
    let (mut no_base, mut conds, mut docs, mut whole, mut alts) = (false, "ABCD".to_string(), false, false, false);
    let (mut reverse, mut variants, mut lm, mut no_lm) = (false, false, None, false);
    let (mut zenz, mut no_zenz, mut zenz_threads, mut typed) = (None, false, None, false);
    let (mut gpt, mut no_gpt) = (None, false);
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
            "--base" => base = Some(PathBuf::from(it.next().context("--base のあとにファイルがありません")?)),
            "--no-base" => no_base = true,
            "--lm" => lm = Some(PathBuf::from(it.next().context("--lm のあとにファイルがありません")?)),
            "--no-lm" => no_lm = true,
            "--zenz" => zenz = Some(PathBuf::from(it.next().context("--zenz のあとに置き場所がありません")?)),
            "--no-zenz" => no_zenz = true,
            "--gpt" => gpt = Some(PathBuf::from(it.next().context("--gpt のあとに置き場所がありません")?)),
            "--no-gpt" => no_gpt = true,
            "--zenz-threads" => {
                zenz_threads = Some(
                    it.next()
                        .context("--zenz-threads のあとに数がありません")?
                        .parse()
                        .context("--zenz-threads は数です")?,
                )
            }
            "--conds" => conds = it.next().context("--conds のあとに条件（ABCDE）がありません")?,
            "--docs" => docs = true,
            "--whole" => whole = true,
            "--alts" => alts = true,
            "--reverse" => reverse = true,
            "--variants" => variants = true,
            "--typed" => typed = true,
            other => bail!("知らない引数です：{other}"),
        }
    }
    Ok(Args {
        train,
        test: test.context("--test が要ります")?,
        examples,
        params,
        save_model,
        base,
        no_base,
        lm,
        no_lm,
        zenz,
        no_zenz,
        zenz_threads,
        gpt,
        no_gpt,
        conds,
        docs,
        whole,
        alts,
        reverse,
        variants,
        typed,
    })
}

/// 文章を、打ちながら学んだものとして学ぶ（--typed）。空の行で段落に分け、1 行ずつ、段落のその行までを文脈にして
/// 「打った文章」に振り分けてから学ぶ。
fn learn_typed(
    user: &mut UserModel,
    text: &str,
    sysdict: &SystemDictionary,
    analyzer: &mut Analyzer,
    reader: Option<&Reader>,
    base: Option<&BaseModel>,
    params: &Params,
) {
    let mut para = String::new();
    for line in splitlines(text) {
        if strip(line).is_empty() {
            para.clear();
            continue;
        }
        para.push_str(line);
        let ctx_text = last_chars(&para, params.context_chars);
        let route = {
            let conv = Converter::new(sysdict, Some(&*user), params.clone()).with_base(base);
            let ctx = match reader {
                Some(r) => r.context(ctx_text, params.context_chars),
                None => Context::from_text(ctx_text, analyzer, params.context_chars),
            };
            conv.route_typed(Some(&ctx))
        };
        if let Some(r) = route {
            user.route_typed(r);
        }
        match reader {
            Some(r) => {
                r.learn_text(user, line);
            }
            None => user.learn_text(line, analyzer, sysdict),
        }
        para.push('\n');
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let data = data_dir();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    let base = match (&args.base, args.no_base) {
        (_, true) => None,
        (Some(p), _) => Some(BaseModel::open(p)?),
        (None, _) => {
            let p = base_file(&data);
            if p.exists() {
                Some(BaseModel::open(&p)?)
            } else {
                None
            }
        }
    };
    match &base {
        Some(b) => {
            let z = b.sizes();
            eprintln!(
                "基礎の記録：読み {}・直前の語との組 {}・助詞の前の語との組 {}・辞書にない名詞 {}",
                z.readings, z.pairs, z.triples, z.words
            )
        }
        None => eprintln!("基礎の記録：使わない"),
    }
    let lm_path = args.lm.clone().unwrap_or_else(|| charlm_file(&data));
    if args.lm.is_some() && !lm_path.exists() {
        bail!("{} がありません", lm_path.display());
    }
    let lm = open_charlm(&lm_path, !args.no_lm)?;
    if lm.is_none() {
        eprintln!("文字の言語モデル：使わない");
    }
    let zenz_path = args.zenz.clone().unwrap_or_else(|| zenz_dir(&data));
    if args.zenz.is_some() && !zenz_path.join("model.safetensors").exists() {
        bail!("{} に zenz の重みがありません", zenz_path.display());
    }
    let mut zenz = open_zenz(&zenz_path, !args.no_zenz)?;
    match (&mut zenz, args.zenz_threads) {
        (None, _) => eprintln!("zenz：使わない"),
        (Some(z), Some(n)) => z.set_threads(n),
        _ => {}
    }
    // 文字の GPT-2 は zenz で選ぶときだけ使う（zenz がなければ読まない）
    let gpt_path = args.gpt.clone().unwrap_or_else(|| chargpt_dir(&data));
    if args.gpt.is_some() && !gpt_path.join("model.safetensors").exists() {
        bail!("{} に文字の GPT-2 の重みがありません", gpt_path.display());
    }
    let mut gpt = open_chargpt(&gpt_path, zenz.is_some() && !args.no_gpt)?;
    match (&mut gpt, args.zenz_threads) {
        (None, _) if zenz.is_some() => eprintln!("文字の GPT-2：使わない"),
        (Some(g), Some(n)) => g.set_threads(n),
        _ => {}
    }
    let index = args.reverse.then(|| sysdict.surface_index());
    let reader = index.as_ref().map(|i| Reader::new(&sysdict, i, base.as_ref()));
    let extra: serde_json::Value = serde_json::from_str(&args.params).context("--params の JSON が読めません")?;
    let with = |kv: serde_json::Value| -> Result<Params> {
        let mut m = extra.as_object().cloned().unwrap_or_default();
        for (k, v) in kv.as_object().unwrap() {
            m.insert(k.clone(), v.clone());
        }
        Ok(serde_json::from_value(serde_json::Value::Object(m))?)
    };
    let mut user = UserModel::new();
    for p in &args.train {
        let text = fs::read_to_string(p).with_context(|| format!("{} を読めません", p.display()))?;
        if args.typed {
            let params = with(serde_json::json!({}))?;
            learn_typed(&mut user, &text, &sysdict, &mut analyzer, reader.as_ref(), base.as_ref(), &params);
            continue;
        }
        user.start_doc(&doc_name(p));
        match &reader {
            Some(r) => {
                r.learn_text(&mut user, &text);
            }
            None => user.learn_text(&text, &mut analyzer, &sysdict),
        }
        user.end_doc();
    }
    if let Some(p) = &args.save_model {
        user.save(p)?;
    }
    let test_text = fs::read_to_string(&args.test).with_context(|| format!("{} を読めません", args.test.display()))?;
    eprintln!("学習した量: {}", serde_json::to_string(&user.stats())?);
    let test = lines(&test_text, &mut analyzer, args.docs, args.whole, args.alts);
    let mut collect = Collect::new();
    let c = &mut collect;
    // 条件：(印, 名前, あなたの記録（None は使わない・Some(false) は空の記録・Some(true) は学習した記録）, 変える値, 打ちながら学ぶ)
    let conds = [
        (
            'A',
            if base.is_some() { "A 辞書＋基礎" } else { "A 辞書だけ" },
            None,
            serde_json::json!({"use_user": false, "use_context": false}),
            false,
        ),
        ('B', "B 過去の文章から学習", Some(true), serde_json::json!({"use_context": false}), false),
        ('C', "C B＋文脈", Some(true), serde_json::json!({}), false),
        ('D', "D C＋打ちながら学ぶ", Some(true), serde_json::json!({}), true),
        ('E', "E A＋文脈（記録は空）", Some(false), serde_json::json!({}), false),
    ];
    let empty = UserModel::new();
    let mut rows = Vec::new();
    for (k, label, mine, kv, online) in conds {
        if !args.conds.contains(k) {
            continue;
        }
        let u = mine.map(|m| if m { &user } else { &empty });
        rows.push(run(
            &sysdict,
            &mut analyzer,
            reader.as_ref(),
            base.as_ref(),
            lm.as_ref(),
            zenz.as_ref(),
            gpt.as_ref(),
            u,
            &test,
            &with(kv)?,
            online,
            args.variants,
            label,
            Some(c),
        ));
    }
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
