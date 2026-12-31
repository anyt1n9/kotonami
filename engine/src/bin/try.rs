//! 試し打ち：読み（ローマ字かひらがな）を打つと、変換の結果と候補を出す。確定した結果から、打ちながら学ぶ。
//!
//! 使い方：kotonami-try [--learn 文章かフォルダ …] [--model 学習.json] [--no-base] [--no-zenz] [--no-learn]
//!   --learn    自分の文章（.txt・.md。フォルダなら中を順に）から先に学ぶ
//!   --model    学習をこのファイルから読み、終わるときに保存する（つけなければ、どこにも保存しない）
//!   --no-base  基礎の記録（data/base/base.tsv）・文字の言語モデル（data/base/charlm.bin）・zenz を使わない
//!   --no-zenz  zenz（data/zenz/。scripts/get_zenz.sh で取ってくる）を使わない
//!   --no-gpt   次の語の予測と、zenz で選ぶときの文の点に、文字の GPT-2（data/chargpt/。scripts/get_chargpt.sh で取ってくる）を使わない
//!   --no-learn 確定した結果から学ばない

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context as _, Result};
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::base::BaseModel;
use kotonami_engine::charlm::CharLm;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::{Context, Converter, Params, Segment};
use kotonami_engine::romaji::{leftover, split_pending, to_kana};
use kotonami_engine::user_model::{doc_name, prev_marker, UserModel};
use kotonami_engine::zenz::{CharGpt, Zenz};
use kotonami_engine::{
    base_file, chargpt_dir, charlm_file, data_dir, mozc_dir, open_chargpt, open_charlm, open_zenz, sudachi_dic, zenz_dir,
};
use kotonami_engine::engine::InputPred;

const HELP: &str = "\
  読みをローマ字（kasawosasu）かひらがなで打って Enter → 変換の結果と候補を出す
  Enter だけ     いまの結果で確定する（続けて次の読みを打っても確定する）
  2-3            2 つ目の区切りを 3 番目の候補にする（2-3 4-1 のように並べてもよい）
  読みのあとに ? 予測を見る。この段落で確定した文章に続く語を出す（kansho?・h?・kyounotenkiwah?）
  =2             2 番目の予測で確定する
  :段落          新しい段落にする（文脈を消す）
  :文            この段落で確定した文章を見る
  :覚えた語      覚えた語を、使った回数の多い順に 30 個（:覚えた語 かんしょう のように、表記か読みで探せる）
  :忘れる 表記   覚えたその語の記録を消す（例 :忘れる 観賞）
  :文書          学んだ文書（ファイルごと・打った文章は話題ごと）と、いまの段落の文脈がそれぞれにどれだけ近いか
  :保存          学習を保存する（--model をつけたときだけ）
  :終わり        終わる（--model をつけたときは保存する）
  :help          この説明";

/// 候補をいくつ出すか（番号は 1 桁）。
const N_CANDS: usize = 6;

/// 自分の文章として読むファイル。
fn is_text(p: &Path) -> bool {
    matches!(p.extension().and_then(|e| e.to_str()), Some("txt" | "md" | "markdown" | "text"))
}

/// ファイル・フォルダから、読む文章のファイルを順に集める（隠しフォルダ・リンクのフォルダは見ない）。
fn collect(p: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let meta = fs::metadata(p).with_context(|| format!("{} がありません", p.display()))?;
    if meta.is_file() {
        out.push(p.to_path_buf());
        return Ok(());
    }
    let mut entries: Vec<_> =
        fs::read_dir(p).with_context(|| format!("{} を開けません", p.display()))?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let (path, ft) = (e.path(), e.file_type()?);
        if e.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if ft.is_dir() {
            collect(&path, out)?;
        } else if ft.is_file() && is_text(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// 変換したまま、まだ確定していない結果。
struct Pending {
    segs: Vec<Segment>,
    pick: Vec<usize>,
}

impl Pending {
    fn text(&self) -> String {
        self.segs.iter().zip(&self.pick).map(|(s, &k)| s.candidates[k].surface.as_str()).collect()
    }

    fn show(&self) {
        println!("  → {}", self.text());
        let width = self.segs.iter().map(|s| s.reading.chars().count()).max().unwrap_or(0);
        for (i, (s, &k)) in self.segs.iter().zip(&self.pick).enumerate() {
            let pad = "　".repeat(width - s.reading.chars().count());
            let list: Vec<String> = s
                .candidates
                .iter()
                .enumerate()
                .map(|(j, c)| {
                    let why = if c.why.is_empty() { String::new() } else { format!("（{}）", c.why) };
                    let item = format!("{}.{}{}", j + 1, c.surface, why);
                    if j == k {
                        format!("【{item}】")
                    } else {
                        item
                    }
                })
                .collect();
            println!("    {} {}{pad}  {}", i + 1, s.reading, list.join(" "));
        }
    }

    /// 「2-3 4-1」を当てはめる。番号が合わなければ、何も変えずに理由を返す。
    fn apply(&mut self, picks: &[(usize, usize)]) -> Result<(), String> {
        for &(i, j) in picks {
            let Some(s) = self.segs.get(i.wrapping_sub(1)) else {
                return Err(format!("区切りは 1〜{} です", self.segs.len()));
            };
            if j == 0 || j > s.candidates.len() {
                return Err(format!("{} つ目の区切りの候補は 1〜{} です", i, s.candidates.len()));
            }
        }
        for &(i, j) in picks {
            self.pick[i - 1] = j - 1;
        }
        Ok(())
    }
}

/// 「2-3 4-1」（全角でも）を読む。その形でなければ None。
fn parse_picks(t: &str) -> Option<Vec<(usize, usize)>> {
    let norm: String = t
        .chars()
        .map(|c| match c {
            '０'..='９' => char::from_u32(c as u32 - '０' as u32 + '0' as u32).unwrap(),
            '－' | 'ー' | '‐' | '−' => '-',
            '　' => ' ',
            _ => c,
        })
        .collect();
    norm.split_whitespace()
        .map(|w| {
            let (a, b) = w.split_once('-')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect()
}

struct Session<'a> {
    sysdict: &'a SystemDictionary,
    base: Option<&'a BaseModel>,
    lm: Option<&'a CharLm>,
    zenz: Option<&'a Zenz>,
    gpt: Option<&'a CharGpt>,
    analyzer: Analyzer,
    user: UserModel,
    params: Params,
    learn: bool,
    /// この段落で確定した文章（文脈になる）
    para: String,
    pending: Option<Pending>,
    /// 最後に出した予測（表記と読み）
    preds: Vec<InputPred>,
    /// 確定した最後の語の右の品詞 ID（段落の頭は 0、わからなければ None）。予測で次の語とのつながりを見る
    last_rid: Option<u16>,
}

impl Session<'_> {
    fn confirm(&mut self) {
        if let Some(p) = self.pending.take() {
            let text = p.text();
            if self.learn {
                // 入れる「打った文章」を、この確定までの段落の文脈で選ぶ
                let ctx = Context::from_text(&format!("{}{text}", self.para), &mut self.analyzer, self.params.context_chars);
                let route = Converter::new(self.sysdict, Some(&self.user), self.params.clone())
                    .with_base(self.base)
                    .route_typed(Some(&ctx));
                if let Some(r) = route {
                    self.user.route_typed(r);
                }
                self.user.learn_text(&text, &mut self.analyzer, self.sysdict);
            }
            println!("  確定：{text}");
            self.para.push_str(&text);
            self.last_rid = p.segs.last().map(|s| s.candidates[*p.pick.last().unwrap()].rid);
        }
    }

    /// 学んだ文書の一覧と、いまの段落の文脈がそれぞれにどれだけ近いか。
    fn show_docs(&mut self) {
        if self.user.docs.is_empty() {
            println!("  まだ文書がありません（--learn で学ぶとファイルごとに、打って学ぶと話題ごとに文書ができます）");
            return;
        }
        let ctx = Context::from_text(&self.para, &mut self.analyzer, self.params.context_chars);
        let conv = Converter::new(self.sysdict, Some(&self.user), self.params.clone()).with_base(self.base);
        let near = conv.doc_closeness(Some(&ctx));
        for (i, d) in self.user.docs.iter().enumerate() {
            let words: u64 = d.m.uni.values().flat_map(|c| c.values()).map(|&n| n as u64).sum();
            let g = near.get(i).map(|g| format!("  近さ {g:.2}")).unwrap_or_default();
            println!("  {}  段落 {}・語 {words}{g}", d.name, d.m.n_units);
        }
        if self.para.is_empty() {
            println!("  （この段落でまだ何も確定していないので、近さはどれも 1 です）");
        }
    }

    /// 予測の n 番目（1 から）で確定する。
    fn confirm_pred(&mut self, n: usize) {
        self.confirm();
        let Some(c) = n.checked_sub(1).and_then(|i| self.preds.get(i)).cloned() else {
            println!("  予測の番号は 1〜{} です", self.preds.len());
            return;
        };
        if self.learn {
            self.user.learn_text(&c.surface, &mut self.analyzer, self.sysdict);
        }
        println!("  確定：{}", c.surface);
        self.para.push_str(&c.surface);
        self.last_rid = Some(c.word.rid);
        self.preds.clear();
    }

    fn convert(&mut self, input: &str) {
        let (input, predict) = match input.strip_suffix(['?', '？']) {
            Some(s) => (s, true),
            None => (input, false),
        };
        if predict {
            self.predict(input);
            return;
        }
        let reading = to_kana(input);
        if reading.is_empty() {
            return;
        }
        if let Some(bad) = leftover(&reading) {
            println!("  ローマ字として読めない所があります（{bad}）：{reading}");
            return;
        }
        let ctx = Context::from_text(&self.para, &mut self.analyzer, self.params.context_chars);
        let conv = Converter::new(self.sysdict, Some(&self.user), self.params.clone())
            .with_base(self.base)
            .with_lm(self.lm)
            .with_zenz(self.zenz);
        let prev = prev_marker(&self.para);
        let t = Instant::now();
        let segs = conv.convert(&reading, Some(&ctx), N_CANDS, prev);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let pending = Pending { pick: vec![0; segs.len()], segs };
        pending.show();
        println!("    （{reading}・{ms:.1} ms。Enter で確定、候補を変えるときは 2-3 のように）");
        self.pending = Some(pending);
    }

    /// 打った字（打ちかけのローマ字があってもよい）から、この段落の文章に続く語を予測する。
    fn predict(&mut self, input: &str) {
        let Some((kana, pend)) = split_pending(input) else {
            println!("  ローマ字として読めない所があります：{input}");
            return;
        };
        if kana.is_empty() && pend.is_empty() {
            return;
        }
        let ctx = Context::from_text(&self.para, &mut self.analyzer, self.params.context_chars);
        let conv = Converter::new(self.sysdict, Some(&self.user), self.params.clone())
            .with_base(self.base)
            .with_lm(self.lm)
            .with_zenz(self.zenz)
            .with_gpt(self.gpt);
        let rid = if self.para.is_empty() { Some(0) } else { self.last_rid };
        let t = Instant::now();
        self.preds = conv.predict_input(&self.para, &kana, &pend, rid, Some(&ctx), N_CANDS);
        let list: Vec<String> =
            self.preds.iter().enumerate().map(|(i, c)| format!("{}.{}", i + 1, c.surface)).collect();
        println!("  予測（{kana}{pend}…）：{}   ({:.1} ms。=1 のように選ぶ)", list.join(" "), t.elapsed().as_secs_f64() * 1000.0);
    }

    fn save(&self, model: Option<&Path>) -> Result<()> {
        match model {
            Some(p) => {
                self.user.save(p)?;
                println!("  学習を {} に保存しました", p.display());
            }
            None => {
                println!("  保存するときは、--model 学習.json をつけて起動してください（いまの学習は終わると消えます）")
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let (mut learn_paths, mut model, mut use_base, mut learn) = (Vec::new(), None, true, true);
    let (mut no_zenz, mut no_gpt) = (false, false);
    let mut params = Params::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--learn" => {
                learn_paths.push(PathBuf::from(it.next().context("--learn のあとに文章かフォルダがありません")?))
            }
            "--model" => model = Some(PathBuf::from(it.next().context("--model のあとにファイルがありません")?)),
            "--no-base" => use_base = false,
            "--no-zenz" => no_zenz = true,
            "--no-gpt" => no_gpt = true,
            "--no-learn" => learn = false,
            "--params" => {
                // 設定の一部を JSON で変える（試すとき用。例：--params '{"num_pin": 3000}'）
                let j = it.next().context("--params のあとに JSON がありません")?;
                params = serde_json::from_str(&j).context("--params の JSON が読めません")?;
            }
            "-h" | "--help" => {
                println!("使い方：kotonami-try [--learn 文章かフォルダ …] [--model 学習.json] [--no-base] [--no-zenz] [--no-gpt] [--no-learn] [--params JSON]\n{HELP}");
                return Ok(());
            }
            s => bail!("知らない引数です：{s}（--help で使い方）"),
        }
    }

    let data = data_dir();
    let t = Instant::now();
    let sysdict = SystemDictionary::open(&mozc_dir(&data))
        .context("辞書がありません。先に scripts/fetch_data.sh を動かしてください")?;
    let mut analyzer = Analyzer::open(&sudachi_dic(&data))?;
    println!("（辞書と Sudachi を {:.1} 秒で読み込み）", t.elapsed().as_secs_f64());
    let path = base_file(&data);
    let base = if use_base && path.exists() {
        let t = Instant::now();
        let b = BaseModel::open(&path)?;
        println!("（基礎の記録を {:.1} 秒で読み込み）", t.elapsed().as_secs_f64());
        Some(b)
    } else {
        if use_base {
            println!("（基礎の記録がないので、辞書だけで変換します。作るときは scripts/build_base.sh）");
        }
        None
    };
    let lm = open_charlm(&charlm_file(&data), use_base)?;
    let zenz = open_zenz(&zenz_dir(&data), use_base && !no_zenz)?;
    let gpt = open_chargpt(&chargpt_dir(&data), use_base && !no_gpt)?;

    let mut user = match &model {
        Some(p) if p.exists() => {
            let u = UserModel::load(p)?;
            println!("（学習 {} を読み込み：読み {}）", p.display(), u.stats().readings);
            u
        }
        _ => UserModel::new(),
    };
    if !learn_paths.is_empty() {
        let mut files = Vec::new();
        for p in &learn_paths {
            collect(p, &mut files)?;
        }
        let (t, mut chars, mut skipped) = (Instant::now(), 0usize, 0usize);
        for f in &files {
            match fs::read_to_string(f) {
                Ok(text) => {
                    chars += text.chars().count();
                    user.start_doc(&doc_name(f));
                    user.learn_text(&text, &mut analyzer, &sysdict);
                    user.end_doc();
                }
                Err(_) => skipped += 1,
            }
        }
        let skip = if skipped > 0 {
            format!("・UTF-8 でない {skipped} ファイルは飛ばした")
        } else {
            String::new()
        };
        println!(
            "（自分の文章 {} ファイル・{chars} 字から {:.1} 秒で学習：読み {}{skip}）",
            files.len() - skipped,
            t.elapsed().as_secs_f64(),
            user.stats().readings
        );
    }
    println!("\n{HELP}\n");

    let mut s = Session {
        sysdict: &sysdict,
        base: base.as_ref(),
        lm: lm.as_ref(),
        zenz: zenz.as_ref(),
        gpt: gpt.as_ref(),
        analyzer,
        user,
        params,
        learn,
        para: String::new(),
        pending: None,
        preds: Vec::new(),
        last_rid: Some(0),
    };
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("読み> ");
        io::stdout().flush()?;
        let Some(line) = lines.next() else {
            println!();
            break;
        };
        let line = line?;
        let t = line.trim_matches(|c: char| c.is_whitespace());
        if t.is_empty() {
            s.confirm();
            continue;
        }
        if let Some(picks) = parse_picks(t) {
            match s.pending.as_mut() {
                Some(p) => match p.apply(&picks) {
                    Ok(()) => p.show(),
                    Err(e) => println!("  {e}"),
                },
                None => println!("  まだ変換していません"),
            }
            continue;
        }
        if let Some(cmd) = t.strip_prefix([':', '：']) {
            let (name, arg) = cmd.split_once([' ', '　']).map_or((cmd, ""), |(a, b)| (a, b.trim()));
            match name {
                "help" | "?" | "？" | "使い方" => println!("{HELP}"),
                "文" | "text" => {
                    let pend = s.pending.as_ref().map(|p| format!("［{}］", p.text())).unwrap_or_default();
                    println!("  {}{pend}", s.para);
                }
                "段落" | "new" => {
                    s.confirm();
                    s.para.clear();
                    s.last_rid = Some(0);
                    println!("  （新しい段落）");
                }
                "文書" | "docs" => s.show_docs(),
                "覚えた語" | "words" => {
                    let ws = s.user.learned_words(arg, 30);
                    if ws.is_empty() {
                        println!("  覚えた語はありません");
                    }
                    for w in ws {
                        println!("  {}（{}）  {} 回", w.surface, w.readings.join("・"), w.count);
                    }
                }
                "忘れる" | "forget" if !arg.is_empty() => {
                    let n = s.user.forget(arg);
                    println!("  「{arg}」の記録を {n} 回分消しました");
                }
                "保存" | "save" => {
                    s.confirm();
                    s.save(model.as_deref())?;
                }
                "終わり" | "q" | "quit" | "exit" => break,
                _ => println!("  知らないコマンドです（:help で一覧）"),
            }
            continue;
        }
        if let Some(n) = t.strip_prefix(['=', '＝']) {
            let n: String = n
                .chars()
                .map(|c| match c {
                    '０'..='９' => char::from_u32(c as u32 - '０' as u32 + '0' as u32).unwrap(),
                    _ => c,
                })
                .collect();
            match n.trim().parse::<usize>() {
                Ok(k) => s.confirm_pred(k),
                Err(_) => println!("  =1 のように番号を"),
            }
            continue;
        }
        s.confirm();
        s.convert(t);
    }
    s.confirm();
    if model.is_some() {
        s.save(model.as_deref())?;
    }
    Ok(())
}
