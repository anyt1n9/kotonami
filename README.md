# kotonami — 日本語入力の変換エンジン

自分の文章と、いま書いている文脈から、合う漢字を変換の一番上に出す。設計と結果は [DESIGN.md](DESIGN.md)。

変換の本体は Rust（`engine/`）。最初に Python で作った試作（`ime/` など）は、同じ計算を確かめる見本と、
やり方を試す道具として残している。2 つは同じ文章から同じ結果を出す（下の「Rust 版と Python 版の確かめ」）。

## ファイル

| ファイル | 中身 |
|---|---|
| `engine/src/dictionary.rs` | システム辞書（Mozc のオープンソース版、約 128 万語）と、品詞どうしのつながりのコスト |
| `engine/src/analyze.rs` | 文章を読み（打つときのひらがな）と表記に分ける（Sudachi） |
| `engine/src/user_model.rs` | あなたの書き方を覚える（頻度・直前の語・かなと漢字の書き分け・話題・自分の辞書）。保存・消す |
| `engine/src/base.rs` | 基礎の記録（一般の文章から学んだ、多くの人の書き方と、同じ段落に一緒に出やすい語）を読む・書く |
| `engine/src/charlm.rs` | 文字の言語モデル（4 文字までの並びの確率。一般の文章から作り、変換の最後に文全体を選び直すのに使う）を作る・読む |
| `engine/src/zenz.rs` | zenz（かな漢字変換用に公開されている小さな GPT-2。読みと前の文章から、文の候補がどれだけ合うかに点をつけ、読みから文を書く）と、文字の GPT-2（ku-nlp/gpt2-medium-japanese-char。次の語の予測で、左の文章に続く語に点をつけ、zenz で選ぶときは、文の候補が左の文章に続く文として自然かに点をつける）を読んで計算する。Rust 版とブラウザ版だけ（文字の GPT-2 は Rust 版だけ） |
| `engine/src/corpus.rs` | 基礎の記録と文字の言語モデルを作る元の文章（テキストか Wiki-40B の TFRecord）を読む |
| `engine/src/embed.rs` | 語のベクトル（同じ段落によく一緒に出る語どうしを近くに置いた、語ごとの短いベクトル）を、基礎を作るときに計算する |
| `engine/src/engine.rs` | 変換（1 段目：区切り方、2 段目：候補の並べ直し、3 段目：文全体の選び直し（文字の言語モデル、そのあと zenz と文字の GPT-2。近くの別の区切り方とも比べる））と、前からの予測変換（2 字から。Python 版と同じ） |
| `engine/src/engine/predict.rs` | 次の語の予測：左の文章と、打ちかけの読み（最後のローマ字 1 字でもよい：`h`）から、続く語を出す。文字の言語モデルと、あれば文字の GPT-2 で選ぶ。Rust 版とブラウザ版だけ |
| `engine/src/reverse.rs` | 辞書を表記から引いて、文章を語・読み・品詞に分ける（形態素解析の代わり。ブラウザ版が自分の文章から学ぶときに使う） |
| `engine/src/eval.rs` | 精度を測る |
| `engine/src/romaji.rs` | ローマ字をひらがなに直す |
| `engine/src/bin/` | `kotonami-try`（試し打ち）・`kotonami-demo`（見本）・`kotonami-eval`（精度を測る）・`kotonami-predict`（次の語の予測を測る）・`kotonami-tune`（強さを合わせる）・`kotonami-base`（基礎の記録を作る）・`kotonami-lm`（文字の言語モデルを作る） |
| `ime/`・`demo.py`・`evaluate.py`・`tune.py` | Python の試作（同じ中身。基礎の記録と文字の言語モデルは読むだけ） |
| `scripts/fetch_data.sh` | 辞書を `data/` に取ってくる |
| `scripts/get_zenz.sh` | zenz の重み（作者が Hugging Face で CC BY-SA 4.0 で配っているもの）を版を決めて `data/zenz/` に取ってくる |
| `scripts/get_chargpt.sh` | 文字の GPT-2（ku-nlp/gpt2-medium-japanese-char。CC BY-SA 4.0）を版と sha256 を決めて `data/chargpt/` に取ってくる |
| `scripts/build_base.sh` | 一般の文章（Wiki-40B の日本語と、青空文庫の著作権の切れた作品と、Tatoeba・Common Voice の日本語の文）を取ってきて、基礎の記録 `data/base/base.tsv` と文字の言語モデル `data/base/charlm.bin` を作る |
| `scripts/aozora.py` | 青空文庫のテキストから本文を取り出す（`build_base.sh` が使う） |
| `scripts/prepare_tests.py` | AI に作ってもらった確かめの文を点検し、1 つにまとめて調べる用と測る用に分ける（下の「AI に作ってもらった文で確かめる」） |
| `scripts/tatoeba.py` | Tatoeba の書き出しから、漢字を含む日本語の文と、投稿者ごとの文の数を取り出す（`build_base.sh` が使う） |
| `scripts/commonvoice.py` | Mozilla Common Voice の日本語の読み上げ用の文から、漢字を含む文を取り出す（`build_base.sh` が使う） |
| `web/src/lib.rs` | ブラウザ版のエンジンの口（WebAssembly。ページから JSON の命令で使う。形態素解析なし） |
| `web/www/` | ブラウザ版のページ（`index.html`・`app.js`） |
| `scripts/build_web.sh` | ブラウザ版を `web/dist/` に組み立てる（エンジン・ページ・辞書と基礎の記録と文字の言語モデルと zenz の zip・ライセンスの表示） |
| `scripts/check_windows.ps1` | Windows で組み立てる道具（Rust・MSVC・Windows SDK・Git Bash など）がそろっているかを調べる。読むだけで、何も入れず設定も変えない（`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_windows.ps1`） |

## 動かし方（Rust 版）

```bash
scripts/fetch_data.sh                 # 辞書を data/ に取ってくる（Mozc 約 60MB・SudachiDict 約 200MB）
scripts/build_base.sh                 # 基礎の記録と文字の言語モデルを作る（なくても動く。約 1.4GB を取ってきて約 16 分・メモリ約 8GB。作ったら元の文章は消す）
scripts/get_zenz.sh                   # zenz を data/zenz/ に取ってくる（なくても動く。medium、約 620MB。small をつけると約 180MB で速い）
scripts/get_chargpt.sh                # 次の語の予測と変換の選び直しに使う文字の GPT-2 を data/chargpt/ に取ってくる（なくても動く。約 1.3GB）
cargo build --release
./target/release/kotonami-try --learn 自分の文章のフォルダ   # 試し打ち（下）
./target/release/kotonami-demo
./target/release/kotonami-eval --train 自分の文章1.md 自分の文章2.txt --test 学習に使っていない文章.md
./target/release/kotonami-tune --train 自分の文章1.md --dev 調整用の文章.md   # 試験の文章は渡さない
./target/release/kotonami-predict --test 文章.txt --conds AE   # 次の語の予測を測る（語の頭を 1 字・かな 1 字・かな 2 字打ったところで何位に出るか）
./target/release/kotonami-tune --base-params --test 文章1.txt --test-docs 文章2.txt --keep 調整用の文章.md --whole   # 基礎の強さを合わせる
cargo test --release                  # 文字の扱い・学習・合計の計算などの小さな試験
```

辞書の置き場所は `data/`（変えるときは環境変数 `KOTONAMI_DATA`）。
文字の言語モデル `data/base/charlm.bin` があれば、どの道具も、変換の最後に文全体を選び直すのに使う（`kotonami-eval`・`kotonami-tune` は `--no-lm`、
`kotonami-try` は `--no-base` で使わない。`kotonami-eval --lm ファイル` で別のモデル。作るのは `scripts/build_base.sh`、
または `kotonami-lm --out charlm.bin 文章 … --weight 3 日常の短い文.txt`。DESIGN.md の「文字の言語モデルで、文全体を選び直す」）。
zenz `data/zenz/` があれば、`kotonami-try`・`kotonami-eval` は文全体の選び直しの最後に使う（文字の言語モデルで選んだ上位 5 つと、
zenz に読みから書かせた文（区切り方が違ってもよい）に、読みと前の文章から点をつけて選び直す。8 字より短い読みでは使わない。
`--no-zenz` で使わない。`--params '{"zenz_gen": 0}'` で文を書かせない。`kotonami-eval --zenz 置き場所` で別のもの、
`--zenz-threads 数` で計算に使うスレッドの数（既定は 4 まで）。`kotonami-tune` と、Python 版と同じ出力の `kotonami-demo` は使わない。
文字の GPT-2 `data/chargpt/` もあれば、zenz で選ぶときに、候補の文が左の文章（最後の 100 字）に続く文として自然かの点も足す
（意味で決まる同音の語に効く。機会・機械、期間・機関。調整用の組で完全一致が 0.4〜3.4 ポイント上がり、変換は 1.35〜1.4 倍かかる。
`kotonami-try` は `--no-gpt`、`kotonami-eval` は `--no-gpt` で使わない、`--gpt 置き場所` で別のもの。`--params '{"conv_gpt_w": 0}'` でも使わない。
DESIGN.md の「大きい公開の言語モデルで、文の候補に点をつける」。もっと大きい公開のモデル（18 億パラメータまで）も試したが、精度はほとんど変わらなかった）。
medium では 1 文に 2.5 秒ほど余計にかかり（説明文で測った平均。長い文ほどかかる。small なら 0.85 秒）、メモリはいちばん多いときで約 1.6GB（small は約 700MB）。Python の試作にはない。DESIGN.md の「zenz で、文全体の候補を選び直す」
「zenz に文を書かせて、候補にない文も拾う」「PC 版の zenz を medium にする」）。
基礎の記録 `data/base/base.tsv` があれば、どの道具も使う（`kotonami-eval`・`kotonami-tune` は `--no-base` で使わない。
`kotonami-eval` は `--base ファイル` で別の記録、`--conds AC` で一部の条件だけ測る。条件 `E` は記録が空で文脈がある、
はじめて使うとき。`--docs` でテストの文章を空の行で別の文書に分ける。`--whole` で句読点で分けずに 1 文ずつ変換して確かめる。`--alts` で「{聞|聴}いて」のような印を読み、どの書き方でも正解にする。`--variants` で、正解と同じ語の書き分けだけが違う結果（分かる・わかる、子供・子ども）も数えた「書き分けを許す」割合も出す。`--reverse` で、学ぶときと文脈を作るときに、
Sudachi の代わりに辞書を表記から引いて語を分ける（ブラウザ版と同じ学び方））。`--typed` で、`--train` のファイルを読ませるのではなく、
1 行ずつ打って学んだものとして学ぶ（話題ごとの「打った文章」に振り分ける）。
`kotonami-tune --base-params` は、記録が空で文脈がある条件（E）で、基礎の記録と文脈にかかわる強さを 1 つずつ動かし、
渡した文章ごとの完全一致の平均が上がり、どの文章も下がらない値を探す（`--keep` の文章は平均に入れず、A・E で下がらないことだけを確かめる。
渡す文章は、基礎の記録を数えるのに使っていない文章にする。`--keys lm_w,lm_change` のように、動かす強さを選べる。DESIGN.md の「基礎の強さを、数えていない文章で合わせ直す」）。メモリが足りないときは `THREADS=2 scripts/build_base.sh`（結果は同じ）。
`kotonami-eval` には、句ごとの結果を書き出す `--examples 結果.jsonl`、強さを変える `--params '{"alpha": 4}'`、
学習した記録を保存する `--save-model 学習.json` がある（保存の形は Python 版と同じで、どちらでも読める）。
次の語の予測（`Converter::predict_input`）は、左の文章（同じ段落で確定した文章）と打ちかけの読みから、続く語を出す。
最後のローマ字は打ちかけでよい（「今日の天気は」のあと `h` で 晴れ）。候補は、読みがそこから始まる辞書とあなたの記録の語
（打った読みより 8 字長いものまで。助詞・助動詞と、読みのかなのままの語は出さない）で、いまの文の左の文章に続く確率（文字の言語モデル）・
辞書のコスト・直前の語とのつながり・長さ・あなたの記録の回数・文脈で選ぶ。文字の GPT-2 `data/chargpt/`（`scripts/get_chargpt.sh`）があれば、
上位 20 に左の文章（直前の 385〜512 字。512 字を超えたら頭を 128 字ずつまとめて切り、前の計算を使い回す）から点をつけて選び直す（`kotonami-try`・`kotonami-predict` は `--no-gpt` で使わない。
1 字打つごとに 0.25〜0.5 秒ほどかかり、メモリはいちばん多いとき約 2.8GB）。
打った読みの頭を変換して、残りから予測する組み合わせも出す（`ashitahaamegah` → 明日は雨が降る）。
Python の試作にはない（Python 版と同じ、前からの予測変換は `Converter::predict`）。DESIGN.md の「打ちかけの 1 字から、次の語を予測する」。

### 試し打ち（kotonami-try）

まだ Windows の日本語入力としては使えないので、ターミナルで読みを打って変換を試す。

```
$ ./target/release/kotonami-try --learn ~/文章 --model 学習.json
読み> kasawosasitearuku
  → 傘をさして歩く
    1 かさ　  【1.傘】 2.かさ 3.笠 4.カサ 5.嵩 6.毬
    2 を　　  【1.を】 2.ヲ
    3 さし　  【1.さし】 2.指し 3.差し 4.刺し 5.挿し 6.射し
    4 て　　  【1.て】 2.手 3.照 4.輝 5.テ
    5 あるく  【1.歩く】 2.あるく 3.アルク
読み> 3-3          ← 3 つ目の区切りを 3 番目の候補（差し）にする
読み>              ← Enter で確定（続けて次の読みを打っても確定する）
```

- 読みはローマ字（ふつうの日本語入力と同じ打ち方。`nn`・`n'` は ん、`xa`・`la` は小さい字、`-` は ー）かひらがなで打つ。
  読みのあとに `?` をつけると、次の語の予測を見る（この段落で確定した文章に続く語。最後のローマ字は打ちかけでよい：`h?`・`ashitahaamegah?`）。
  `=2` で 2 番目の予測で確定する。
- 候補のあとの（　）は、何で上がったか（頻度・直前の語・話題・文脈・文書に既出など。基礎の記録の頻度で上がったものは書かない。
  「文脈」は、前の文章と同じ文の語が、一般の文章でその候補と一緒に出やすいこと。「「場所」の前」は、次の語がその候補のあとに出やすいこと。
  「助数詞の前」は、次の区切りが 匹・頭・台 などになれるので数を上げたこと）。
- あなたの記録（頻度・直前の語）は、いまの文脈があなたの学んだ文章の話題に近いほど強く効く（書いたことのない話題では弱くなる。
  かなと漢字の書き分けはそのまま効く。DESIGN.md の「数と助数詞、話題で学習の効き方を変える」）。
- `--learn` のファイルごとに記録を分けて持ち、いまの文脈に近いファイルの記録ほど強く効かせる（仕事の文書と日記を学んでも、
  日記を打つときは日記の選び方が効く。DESIGN.md の「記録を文書ごとに分ける」）。打ちながら学んだものは、話題ごとに
  「打った文章」「打った文章 2」…に振り分ける（DESIGN.md の「打った文章を話題ごとに分ける」）。
  `:文書` で、学んだ文書と、いまの段落の文脈がそれぞれにどれだけ近いかを出す。
- 確定した文章は、同じ段落の文脈になり、そこから打ちながら学ぶ（`--no-learn` で学ばない）。`:段落` で文脈を消す。
- `--learn` に渡したファイル（フォルダなら中の .txt・.md）から先に学ぶ。`--model 学習.json` をつけると、その学習を読んで、
  終わるとき（`:終わり`）と `:保存` で保存する。つけなければ、学習はどこにも保存しない。覚えた語は `:覚えた語` で
  使った回数の多い順に見られ（`:覚えた語 かんしょう` のように表記か読みで探せる）、`:忘れる 表記` で消せる。
- `--params '{"gate_w": 0}'` のように、変換の設定の一部を JSON で変えて試せる（名前は `engine/src/engine.rs` の `Params`）。
- コマンドの一覧は `:help`。Python 版にはない（変換の中身は同じ）。

使い方（コードから）：

```rust
use kotonami_engine::analyze::Analyzer;
use kotonami_engine::base::BaseModel;
use kotonami_engine::dictionary::SystemDictionary;
use kotonami_engine::engine::{Context, Converter, Params};
use kotonami_engine::user_model::{prev_marker, UserModel};

let sys = SystemDictionary::open("data/mozc".as_ref())?;
let mut an = Analyzer::open("data/sudachi/system.dic".as_ref())?;
let mut user = UserModel::new();
user.start_doc("自分の文章.txt");                                               // 1 つの文書として学ぶ（なくてもよい）
user.learn_text(&std::fs::read_to_string("自分の文章.txt")?, &mut an, &sys); // 自分の文章から学ぶ
user.end_doc();
let base = BaseModel::open("data/base/base.tsv".as_ref()).ok();                // 基礎の記録（なければ None）
let conv = Converter::new(&sys, Some(&user), Params::default()).with_base(base.as_ref());
let before = "水槽の熱帯魚を";                                                  // カーソルの前の文章
let ctx = Context::from_text(before, &mut an, 300);
let segs = conv.convert("かんしょうした", Some(&ctx), 8, prev_marker(before));
println!("{}", segs.iter().map(|s| s.surface.as_str()).collect::<String>());   // 熱帯魚の話をよく書いていれば「観賞した」
user.save("学習.json".as_ref())?;                                              // PC の中に保存（本番では暗号化する）
```

### AI に作ってもらった文で確かめる

日常の文で、1 文を打ち終えてから変換したときの精度を測る。1 つの AI の文だと書き方がその AI に偏るので、
いくつかの AI に同じ頼み方で作ってもらい、1 つにまとめて測る（AI ごとには比べない）。

1. 下の頼み方を、それぞれの AI に貼る。
2. 返ってきた文を、AI ごとに `data/tests/src/名前.txt` に保存する（1 行目に `# 作った AI・日付` と書く。この行は読まない）。
3. まとめて点検し、分ける（形の違う文・重なった文・`--exclude` の文章と同じ文を除く）：
   `python3 -I scripts/prepare_tests.py --out data/tests data/tests/src/*.txt`
4. 測る：`./target/release/kotonami-eval --test data/tests/test.txt --docs --whole --alts --conds AE`

- `dev.txt`（調べる用）は、間違いを見て原因を探すのに使う。`test.txt`（測る用）は、直したあとに点数だけを見る
  （中身に合わせて直すと、点数が実際より良く見えるため）。どちらに入るかは文ごとに決まり、文を足しても変わらない。
- 作ってもらった文は、確かめるためだけに使う。基礎の記録にも、強さの調整（`kotonami-tune`）にも使わない
  （AI の多くは、出力を競合するモデルの開発に使うことを規約で禁じているため。使う AI の今の規約を確かめること）。
  `data/tests/` はリポジトリに入れない。

```
日本語入力（かな漢字変換）の精度を確かめる試験の文を作ってください。

- 日常の場面で、人が実際に書きそうな自然な文を、1 行に 1 文、100 文。
- 分野：料理・天気・買い物・仕事のメール・学校・病院・趣味・旅行・家事・スマホやパソコン・お金・人づきあい（それぞれ 8〜9 文）。
- 半分ほどの文には、同じ読みで漢字の違う語（例：かんしょう＝鑑賞／観賞、はかる＝測る／計る／図る）を自然に入れる。残りは普通の文。
- 1 文は 15〜50 字。句読点（、。）を使う。数字・英字・記号・顔文字は使わない。
- どちらの書き方も正しい語は、{聞|聴}いて のように両方を書く（ふさわしいほうを先に）。漢字でもかなでもよい語（{のぞ|覗}く・{ほう|方}）や、
  送りがなが 2 通りある語（{見積もり|見積り}）も同じように書く。
- 既存の文章・歌詞・有名な例文を写さず、新しく作った文にする。人名・会社名は架空のものだけ。
- 文だけを出し、番号や説明はつけない。
```

## ブラウザ版（インストールなしで試す）

エンジンを WebAssembly にして、ブラウザの中だけで変換する。打った文章も学習もブラウザの外には出ない。

```bash
scripts/fetch_data.sh && scripts/build_base.sh   # 辞書と基礎の記録（上と同じ。基礎の記録はなくても動く）
scripts/get_zenz.sh small data/zenz-web          # ブラウザ版に入れる zenz（small。なくても動く）
scripts/build_web.sh                             # web/dist/ に組み立てる（wasm32-unknown-unknown を rustup で足す）
python3 -m http.server -d web/dist               # http://localhost:8000/ を開く（静的なファイルを置ける所なら、どこでも動く）
```

- 紙の上を押して、ローマ字で読みを打つ。Space で変換・次の候補、1〜9 で候補を選ぶ、← → で区切りを移る、Enter で確定、
  何も打っていないときの Enter で改行（段落が変わる）、Backspace で直前の確定を取り消す（学習も戻す）。
  パソコンでは、パソコンの日本語入力がオンのままでもローマ字がそのまま届く。スマホは画面のボタンでも操作できる。
- 候補の横に、上がった理由（頻度・漢字書き・かな書き・「…」のあと・「…」の前・話題・文脈・文書に既出・助数詞の前）が出る。
- 確定した変換から学ぶ。「自分の文章から学ぶ」に前に書いた文章を貼り付けるか、ファイル（.txt・.md。UTF-8 か Shift_JIS）を選ぶと、
  その文章からも学ぶ（形態素解析の代わりに、辞書を表記から引いて語と読みに分ける。Sudachi で学ぶより、調整用で 0.5 ポイントほど低い。
  文章そのものは保存しない）。ファイルごと・貼り付けた文章ごとに記録を分けて、いま打っている話題に近いものほど強く効かせる
  （打って学んだものも、話題ごとに分ける）。
  最後の読み込みは取り消せる。
  学習はブラウザの中（IndexedDB）に保存し、書き出し・読み込みもできる。形は `kotonami-try --model` と同じ。
  「覚えた語を見る」で、覚えた語を使った回数の多い順に（表記か読みで探すこともできる）見て、行ごとに忘れさせられる。
- 打っているあいだ、確定した文章に続く語を予測して出す（最後のローマ字 1 字からでも。Tab で選んで Enter）。
  文字の GPT-2 は入れていない（文字の言語モデルだけで選ぶので、PC 版より当たりにくい。DESIGN.md）。
- 区切りの長さはまだ変えられない。
- 読み込むのは約 53MB（エンジン 0.6MB・辞書と基礎の記録と文字の言語モデルの zip 3 つ）。読み込みと組み立てに約 5 秒、メモリは約 270MB
  （メモリは 2026-12-18 に測ったもの。そのあと基礎の記録に芯の組の行と語のベクトルを、2026-12-25 に文字の言語モデル（広げて約 41MB）を足した）。
  1 回の変換は、画面に出すまで 5〜25 ミリ秒（Chromium で測った。zenz なし。2026-12-31 に区切り方も文全体で選び直すようにして、
  変換そのものは約 3 倍かかるようになった。DESIGN.md の「区切り方も文全体で選び直す」）。
- 文字の言語モデルは、基礎の記録を使う設定のときだけ使う（設定で基礎の記録を切ると、どちらも使わない）。
- zenz（`data/zenz-web/` に置いた small。精度は PC 版で small を使うときと同じ）は、別の zip 8 つ（約 146MB）にして、変換が使えるように
  なってから、うしろで読み込む（読み終わるまでは zenz なしで変換する）。基礎の記録を使う設定で、設定の「zenz で文全体を選び直す」が
  オンのときだけ使う。zenz に読みから文を書かせるので、8 字以上の読みの変換に 1.5〜3.3 秒ほどかかり、そのあいだページは止まる
  （Node で測った。スマホではもっとかかる）。WebAssembly のメモリは約 580MB。
  軽くするなら、`scripts/get_zenz.sh xsmall data/zenz-web` で小さい xsmall（約 45MB）を置いて組み立てる
  （変換は 0.4〜1.2 秒・メモリは約 330MB になるが、精度は下がる。DESIGN.md）。
- 基礎の記録は、回数が 10 より少ない行を捨てた軽いもの（`MIN=5 scripts/build_web.sh` で変えられる。話題の行は捨てない）。
  精度はほぼ同じ（DESIGN.md）。

## 動かし方（Python の試作）

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/fetch_data.sh          # 初回の読み込みで data/mozc に写し（entries.pkl・conn.npy）を作る
.venv/bin/python demo.py
.venv/bin/python evaluate.py --train 自分の文章1.md 自分の文章2.txt --test 学習に使っていない文章.md
.venv/bin/python tune.py --train 自分の文章1.md --dev 調整用の文章.md
```

基礎の記録と文字の言語モデルは、Rust 版の `scripts/build_base.sh` で作った `data/base/base.tsv`・`charlm.bin` があれば読む（Python 版では作らない。
`evaluate.py`・`tune.py` は `--no-lm` で言語モデルを使わない）。
前の形の基礎の記録（1 行目が `# kotonami-base 1`〜`3`。助詞の前の語との組・話題の組・「を」の前の語と語の芯の組がない）も読める。
`scripts/build_base.sh` をもう一度動かすと、新しい形で作り直す。

## Rust 版と Python 版の確かめ（2026-12-17）

同じ辞書の版（Mozc・SudachiDict を `fetch_data.sh` と `requirements.txt` で固定）で、自分の技術文書を使って比べた。

| 比べたもの | 結果 |
|---|---|
| 学習した中身（読み 1,794・延べ 28,456 語・直前の語との組 7,912・書き分けを覚えた語の芯 1,039 など） | 項目も並び順もすべて同じ |
| 変換の結果（試験 484 句・調整用 786 句 × 4 条件） | すべて同じ |
| 変換の候補（上位 5 つ・上がった理由・点数）と予測変換（573 句） | 点数の最後の桁まで同じ |
| 強さの調整（tune） | 同じ（基礎の強さを合わせる `--base-params` は Rust 版だけ） |
| 基礎の記録つきの変換の結果（調整用 849 句・試験 573 句 × 4 条件、一般の文章 8,955 句。助詞の前の語との組を足したあとも。青空文庫を足したあとも、調整用と説明文 3,455 句） | すべて同じ |
| 基礎の記録つきの候補・理由・点数と予測変換（調整用 849 句。学習ありとなしの両方。青空文庫を足したあとも） | 点数の最後の桁まで同じ |
| 一般の文章の話題（文脈）を足したあと（2026-12-18）：変換の結果（調整用 849 句 × 5 条件、Wiki-40B 8,955 句 × 2 条件）、候補・理由・点数と予測変換（調整用 849 句。学習あり・なし・空の記録の 3 通り）、見本 | すべて同じ（点数は最後の桁まで） |
| 次の語を見るようにしたあと（2026-12-18）：変換の結果（調整用 849 句 × 5 条件、Wiki-40B 8,955 句・6,837 文 × 2 条件）、候補・理由・点数と予測変換（調整用 849 句。3 通り） | すべて同じ（点数は最後の桁まで） |
| Tatoeba を基礎に足したあと（2026-12-18）：同じもの | すべて同じ（点数は最後の桁まで） |
| 「{聞|聴}いて」の印を読むようにしたあと（2026-12-18）：同じもの（印なし）と、AI に作ってもらった 100 文（句ごと・1 文ごと、2 条件。印あり） | すべて同じ（点数は最後の桁まで） |
| 助詞の前の語を後ろの部分でも探すようにしたあと（2026-12-19）：同じものと、AI に作ってもらった 200 文（1 文ごと、2 条件） | すべて同じ（点数は最後の桁まで） |
| 1 段目（区切り方）で基礎の語の組を見るようにしたあと（2026-12-19）：変換の結果（調整用 849 句 × 5 条件、Wiki-40B 8,955 句・6,837 文 × 2 条件）、候補・理由・点数と予測変換（調整用 849 句。3 通り） | すべて同じ（点数は最後の桁まで） |
| 文の頭の助詞を下げる・文の途中の印 <MID> を足したあと（2026-12-20）：同じもの | すべて同じ（点数は最後の桁まで） |
| 「を」の前の語と語の芯の組を足したあと（2026-12-23）：同じもの | すべて同じ（点数は最後の桁まで） |
| 「を」のあとの語から前の語を選ぶ組を足したあと（2026-12-23）：同じもの | すべて同じ（点数は最後の桁まで） |
| 辞書を表記から引く部品を足したあと（2026-12-24）：同じもの | すべて同じ（点数は最後の桁まで） |
| 語のベクトルを足したあと（2026-12-24）：同じもの | すべて同じ（点数は最後の桁まで） |
| 基礎の強さを合わせ直したあと（2026-12-25）：同じもの | すべて同じ（点数は最後の桁まで） |
| 文字の言語モデルで文全体を選び直すようにしたあと（2026-12-25）：同じもの | すべて同じ（点数は最後の桁まで） |
| 記録を文書ごとに分けたあと（2026-12-31）：文書が 1 つのときは前の版と同じ出力。2 つ・5 つの文書から学んだ記録で、変換の結果・候補・理由・点数（調整用 786 句・説明文 373 句 × 2〜3 条件、打ちながら学ぶ 373 句） | すべて同じ（点数は最後の桁まで） |
| 打った文章を話題ごとに振り分けたあと（2026-12-31）：打って学んだ記録（`--typed`。5 つの「打った文章」）での変換の結果・候補・理由・点数（調整用 786 句 × 2 条件）と、話題が入れ替わる流れを空の記録から打ちながら学ぶ（1,570 句） | すべて同じ（点数は最後の桁まで） |
| 文書ごとの近さを一般の文章に寄せるようにしたあと（2026-12-31）：5 つの文書を読ませた記録で、変換の結果・候補・理由・点数（説明文 373 句 × 2 条件）と、話題が入れ替わる流れを空の記録から打ちながら学ぶ（1,570 句）、打って学んだ記録（調整用 786 句） | すべて同じ（点数は最後の桁まで） |
| 区切り方も文全体で選び直すようにしたあと（2026-12-31）：5 つの文書を読ませた記録で説明文 373 句 × 2 条件、話題が入れ替わる流れを空の記録から打ちながら学ぶ（1,570 句）、あなたの文章で C・E（786 句 × 2 条件） | すべて同じ（点数は最後の桁まで） |
| 文の頭・読点のあとの接尾語の項目を名詞として数えるようにしたあと（2026-12-31）：5 つの文書を読ませた記録で説明文 373 句 × 2 条件、話題が入れ替わる流れを空の記録から打ちながら学ぶ（1,570 句）、あなたの文章で C・E（786 句 × 2 条件）。読点の前の版では、打って学んだ記録（786 句）と記録なしの A・E（786 句 × 2 条件）も | すべて同じ（点数は最後の桁まで） |

辞書を表記から引いて語を分ける部品（`engine/src/reverse.rs`・`kotonami-eval --reverse`）はブラウザ版のためのもので、Python の試作には写していない。

同じになるように合わせた所：

- 合計は Python 3.12 からの `sum()` と同じ、誤差を補う足し方（Neumaier の方法）。
- 文字の判定（`isdigit`・`isspace`）と行の分け方（`splitlines`）は、Python と同じ範囲の表を使う（`engine/src/pytables.rs`）。
- 候補の並びは覚えた順のまま持ち、同点のときは先に入れた順（Python の辞書と同じ）。

違いは 1 つ：予測変換で点数がまったく同じ候補の順は、Python 版では実行ごとに変わることがある
（読みの集合の順が実行ごとに変わるため）。Rust 版はいつも同じ順。

| | Rust 版 | Python 版 |
|---|---|---|
| 辞書を読んで見本を動かす | 0.8 秒・最大 183MB | 1.7 秒・最大 653MB（2 回目から。初回は写しを作る） |
| 1 句の変換 | 0.1〜0.3 ミリ秒 | 1〜3 ミリ秒 |
| 1 文の変換（基礎の記録あり。Wikipedia の文。1 段目で語の組を見るようにしたあと） | 2.6 ミリ秒（前は 1.1） | 8.4 ミリ秒（前は 3.2） |
| 強さの調整（26 通り） | 24 秒 | 72 秒 |
| 基礎の記録を読む（94MB。Tatoeba を足したあと） | +1.7 秒・+234MB（見本全体で 2.5 秒・最大 417MB） | +約 10 秒・+801MB（見本全体で 11 秒・最大 1,454MB） |
| 基礎の記録を読む（103MB。「を」の前の語と語の芯の組を足したあと。2026-12-23） | 見本全体で 2.1 秒・最大 425MB（前の記録は同じ機械で 2.1 秒・417MB） | 見本全体で 9.6 秒・最大 1,483MB（前の記録は 9.9 秒・1,454MB） |

## ライセンス

| 使うもの | ライセンス |
|---|---|
| Mozc のオープンソース版の辞書・つながりのコスト（`scripts/fetch_data.sh` で取ってくる。リポジトリには入れない） | Mozc：BSD-3-Clause、辞書：IPAdic のライセンス・沖縄辞書（パブリックドメイン）。全文は取ってきた `data/mozc/LICENSE`・`README.txt` |
| SudachiDict core（同じく取ってくる） | Apache-2.0。全文は `data/sudachi/LICENSE-2.0.txt` |
| Wiki-40B の日本語（基礎の記録と文字の言語モデルを作る元。`scripts/build_base.sh` で取ってきて、作ったら消す） | CC BY-SA 3.0（元は Wikipedia の記事）。作った `data/base/base.tsv`・`charlm.bin` もリポジトリには入れない。人に渡すなら、出典 `data/base/SOURCE.txt`・`SOURCE-charlm.txt` とライセンスの全文 `LICENSE-wiki40b`・使った青空文庫の作品の一覧 `AOZORA-WORKS.tsv`・Tatoeba の投稿者の一覧 `TATOEBA-CONTRIBUTORS.tsv` を添えて CC BY-SA 3.0 で |
| 青空文庫の、著作権の切れた新字新仮名の作品（基礎の記録の、助詞の前の語との組を作る元。GitHub の写しのテキスト版 `aozorahack/aozorabunko_text` を版を決めて取ってきて、作ったら消す） | 著作権の切れた作品は自由に使える（[青空文庫収録ファイルの取り扱い規準](https://www.aozora.gr.jp/guide/kijyunn.html)）。作品と、かかわった人がみな著作権フラグ「なし」のものだけを使う。使った作品の作品名・著者・底本・入力者・校正者を `data/base/AOZORA-WORKS.tsv` に残す |
| 青空文庫の書架情報（作家別作品一覧拡充版。どの作品を使うかを決める） | CC BY 4.0（青空文庫）。出典は `data/base/SOURCE.txt` |
| Tatoeba の日本語の文（基礎の記録と文字の言語モデルの元。公式の書き出し `jpn_sentences_detailed.tsv.bz2` を `scripts/build_base.sh` で取ってきて、作ったら消す） | CC BY 2.0 FR（作者は各文の投稿者）。投稿者と使った文の数を `data/base/TATOEBA-CONTRIBUTORS.tsv` に、取った日と sha256 を `SOURCE.txt` に残す。作者の表示を残せば、CC BY-SA 3.0 の基礎の記録に入れられる |
| Mozilla Common Voice の日本語の読み上げ用の文（基礎の記録と文字の言語モデルの元。GitHub の `common-voice/common-voice` の `server/data/ja/` を版と sha256 を決めて取ってきて、作ったら消す） | CC0 1.0（パブリックドメイン）。出典と版を `SOURCE.txt` に残す |
| zenz-v2.5-medium・small・xsmall（作者 Keita Miwa さん。`scripts/get_zenz.sh` で Hugging Face から版を決めて取ってくる。リポジトリには入れない） | CC BY-SA 4.0。medium は ku-nlp/gpt2-medium-japanese-char、small は ku-nlp/gpt2-small-japanese-char（どちらも CC BY-SA 4.0）をもとにしたもの。学習に使われた文章は Wikipedia 日本語版（CC BY-SA 4.0）と llm-jp-corpus v3 の Common Crawl に由来する部分（ODC-BY と Common Crawl の利用規約）。kotonami は重みを変えずに使う。出典を `data/zenz/SOURCE.txt` に残す。人に渡すなら、出典とともに CC BY-SA 4.0 で |
| 文字の GPT-2：ku-nlp/gpt2-medium-japanese-char（作者 京都大学 言語メディア研究室。次の語の予測と、zenz で選ぶときの文の点に使う。`scripts/get_chargpt.sh` で Hugging Face から版と sha256 を決めて取ってくる。リポジトリにもブラウザ版にも入れない） | CC BY-SA 4.0。学習に使われた文章は Wikipedia 日本語版・CC-100 と OSCAR の日本語の部分（配布元の説明より）。kotonami は重みを変えずに使う（F32 のまま読む）。出典と配布元の説明を `data/chargpt/SOURCE.txt`・`README.md` に残す。人に渡すなら、出典とともに CC BY-SA 4.0 で |
| sudachi.rs（Rust 版の形態素解析）・SudachiPy（Python 版） | Apache-2.0 |
| ブラウザ版（`scripts/build_web.sh` が作る `web/dist/`。辞書と基礎の記録と文字の言語モデルと zenz を含む） | 上の辞書・基礎の記録・zenz のライセンスに従う。出典とライセンスの全文・エンジンに入った部品のライセンス（`licenses/`）を同じ所に置き、zip の中にも入れてある。人に渡すときは `web/dist/` をそのまま渡す |
| Rust の部品（44 個。anyhow・indexmap・serde・serde_json と、その下の部品） | MIT・Apache-2.0・ISC・Zlib・Unicode-3.0 など（どれも自由に使える。配布するときは著作権の表示とライセンスの全文を添える） |

このリポジトリ自体のライセンスはまだ決めていない（決めるまでは、ほかの人が使う・配ることは許していない状態）。
決めるときは、上のものと合うものを選び、配布するものにはそれぞれの全文を同梱する。
