#!/usr/bin/env bash
# 基礎の記録（一般の文章から学んだ、多くの人の書き方）を data/base/base.tsv に、
# 文字の言語モデル（文全体を選び直すのに使う、文字の並びの確率）を data/base/charlm.bin に作る。
#   元の文章 : (1) Wiki-40B の日本語（版 1.3.0）の学習用 16 分割のうち最初の 4 つ（約 1.7 億字）。
#                  Google が TensorFlow Datasets のために公開しているファイルを、版と sha256 を決めて取る。
#              (2) 青空文庫の、著作権の切れた新字新仮名の作品（約 1 万作品・約 1.7 億字）。表記が古いので、
#                  助詞の前の内容語との組（「傘を」のあとの「さす」）だけに数える。本文は、青空文庫がまとめて取るときに
#                  勧める GitHub の写しのテキスト版（aozorahack/aozorabunko_text）を版を決めて取る。どの作品を使うかは、
#                  青空文庫の書架情報（作家別作品一覧拡充版、CC BY 4.0）の著作権フラグで決める（scripts/aozora.py）。
#              (3) Tatoeba の日本語の文（約 24 万文・約 440 万字。漢字のない文を除く。scripts/tatoeba.py）。日常の短い文なので、
#                  Wikipedia と青空文庫に少ない言い回し（感想を話す）を補う。少ないので、語と組の回数を
#                  tatoeba_x 倍にして数える（話題の段落としては 1 文を 1 回）。Tatoeba の書き出しは毎週新しくなるので、
#                  取り直すと結果が少し変わる（同じものから作り直すときは KEEP_SOURCE=1 で残しておく）。
#              (4) Mozilla Common Voice の日本語の読み上げ用の文（約 1.1 万文・約 30 万字。漢字のない文を除く。
#                  scripts/commonvoice.py）。日常の話し言葉の短い文。Tatoeba と同じく tatoeba_x 倍にして数える。
#                  GitHub のリポジトリ common-voice/common-voice の server/data/ja/ を、版と sha256 を決めて取る。
#   ライセンス : Wiki-40B は CC BY-SA 3.0（元は Wikipedia の記事。作った base.tsv も、人に渡すならこのライセンスで、
#              出典を書いて渡す。リポジトリには入れない）。青空文庫の著作権の切れた作品は自由に使える（青空文庫収録ファイルの
#              取り扱い規準）。Tatoeba の文は CC BY 2.0 FR（作者は各文の投稿者）。Common Voice の文は CC0 1.0
#              （パブリックドメイン）。data/base/LICENSE-wiki40b・SOURCE.txt・
#              AOZORA-WORKS.tsv（使った作品と底本・入力者・校正者）・TATOEBA-CONTRIBUTORS.tsv（投稿者と使った文の数）を消さずに残す。
#   話題     : Wiki-40B の段落ごとに、同じ読みにほかの語がある語（観賞・鑑賞・干渉）と、同じ段落に出た語の芯の組を数え、
#              偶然より多く一緒に出る組（観賞 と 熱帯魚）を候補ごとに 50 語まで残す（はじめて書く話題でも文脈で選べるように）。
#   文字の言語モデル : Wiki-40B（1）と Tatoeba（3）と Common Voice（4）の文（青空文庫は使わない。表記が古いので）の、
#              4 文字までの並びの確率（修正 Kneser-Ney。engine/src/charlm.rs）。Tatoeba と Common Voice は lm_x 倍にして数え、
#              回数の少ない 3 文字・4 文字の並びは捨てる（lm_prune）。ライセンスは base.tsv と同じく CC BY-SA 3.0 で渡す
#              （data/base/SOURCE-charlm.txt）。作るのに 約 5 分・メモリ 約 2.5GB（並列なし）。できる charlm.bin は約 20MB。
#   語のベクトル : 同じ段落の語の芯の組から、語ごとに 32 次元のベクトルを作る（同じ段落によく一緒に出る語どうしが近い。
#              正の PMI の表を乱択 SVD で縮める。engine/src/embed.rs）。30 段落以上に出た語の分を残す。
#   かかるもの : 取ってくる 約 540MB と 約 900MB と 約 5MB と 約 1MB（作ったら消す。KEEP_SOURCE=1 で残す）、作る 約 11 分（ほかに言語モデルが約 5 分）・
#              メモリ 約 8GB（4 並列）。メモリが足りないときは THREADS=2 などで並列を減らす（結果は同じ）。できる base.tsv は約 104MB。
# 先に scripts/fetch_data.sh で辞書を取っておくこと。git・curl・unzip・bunzip2・python3 を使う。
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
out="$repo/data/base"
src="$out/src"
threads="${THREADS:-4}"
min=5
key_min=2
tatoeba_x=4
# 形式や数え方を変えたら、ここの印を変える（前に作ったものを作り直させる）
aozora=0984f7dc18a2270bdfd2ff99bf14fd1b3ebb4f65
commonvoice=01974e7488cc8059b63c321e38210b165cfbe892
emb_dim=32
emb_min=30
version="kotonami-base 5: wiki40b-ja-1.3.0 train 0-3 + aozorabunko_text ${aozora:0:7} (tri) + tatoeba-jpn x$tatoeba_x + commonvoice-ja ${commonvoice:0:7} x$tatoeba_x min $min + topic g2 + keys min $key_min + emb $emb_dim min $emb_min"
lm_x=3
lm_order=4
lm_prune=0,0,3,8
lm_version="kotonami-charlm 1: wiki40b-ja-1.3.0 train 0-3 + tatoeba-jpn x$lm_x + commonvoice-ja ${commonvoice:0:7} x$lm_x order $lm_order prune $lm_prune"
url=https://storage.googleapis.com/tfds-data/datasets/wiki40b/ja/1.3.0
aozora_git=https://github.com/aozorahack/aozorabunko_text
aozora_csv=https://www.aozora.gr.jp/index_pages/list_person_all_extended_utf8.zip
tatoeba_url=https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences_detailed.tsv.bz2
commonvoice_url=https://raw.githubusercontent.com/common-voice/common-voice/$commonvoice/server/data/ja

need_base=1
need_lm=1
if [ "$(cat "$out/VERSION" 2>/dev/null)" = "$version" ] && [ -s "$out/base.tsv" ]; then need_base=0; fi
if [ "$(cat "$out/CHARLM-VERSION" 2>/dev/null)" = "$lm_version" ] && [ -s "$out/charlm.bin" ]; then need_lm=0; fi
if [ "$need_base" = 0 ] && [ "$need_lm" = 0 ]; then
  echo "done: $out/base.tsv ($version。作り直すときは data/base/VERSION を消す)"
  echo "done: $out/charlm.bin ($lm_version。作り直すときは data/base/CHARLM-VERSION を消す)"
  exit 0
fi

mkdir -p "$src"
cd "$src"
# ファイル名と sha256（中身が変わっていたら止まる）
while read -r sha name; do
  if ! echo "$sha  $name" | sha256sum -c --quiet >/dev/null 2>&1; then
    curl -fsSL -o "$name.part" "$url/$name"
    mv "$name.part" "$name"
    echo "$sha  $name" | sha256sum -c --quiet
  fi
done <<'EOF'
333ef527eda25aa79ac3ef15479ef18e5852d7a23c65d18920f00a1d9777b28b  LICENSE
ba0b9a81aea0ce54792ee9893073ba2611028fb404157bc1650e22d1e8d31f74  dataset_info.json
030f367dd3ce842ef58e587e455b163b8cfa649db3526674bb5882de7b48e9b0  wiki40b-train.tfrecord-00000-of-00016
cf7ac21ce559c06548b0bee57f5864149a3b334953e81cccfaa46cc0fae999ed  wiki40b-train.tfrecord-00001-of-00016
6847496ada0ccf77d9d03632301a99abec2ae67643e7f7fab425f8eac399f241  wiki40b-train.tfrecord-00002-of-00016
d231de210292142b9ffcd3d52b3399a491f1dd1868c05905f5d36e267c614076  wiki40b-train.tfrecord-00003-of-00016
EOF

# 青空文庫：テキストの写し（版を決めて、その版だけを取る）と書架情報（いまの版を 1 回だけ取る）。基礎の記録にだけ使う
if [ "$need_base" = 1 ]; then
  if [ "$(git -C aozorabunko_text rev-parse HEAD 2>/dev/null)" != "$aozora" ]; then
    rm -rf aozorabunko_text
    git init -q aozorabunko_text
    git -C aozorabunko_text fetch -q --depth 1 "$aozora_git" "$aozora"
    git -C aozorabunko_text checkout -q FETCH_HEAD
  fi
  curl -fsSL -o list.zip "$aozora_csv"
  csv_sha="$(sha256sum list.zip | cut -d' ' -f1)"
  unzip -o -q list.zip list_person_all_extended_utf8.csv
  python3 -I "$repo/scripts/aozora.py" list_person_all_extended_utf8.csv aozorabunko_text aozora.txt "$out/AOZORA-WORKS.tsv"
  works=$(($(wc -l < "$out/AOZORA-WORKS.tsv") - 1))
fi

# Tatoeba：日本語の文の書き出し（KEEP_SOURCE=1 で残したものがあれば、それを使う）
if [ ! -s tatoeba.tsv.bz2 ]; then
  curl -fsSL -o tatoeba.tsv.bz2.part "$tatoeba_url"
  mv tatoeba.tsv.bz2.part tatoeba.tsv.bz2
  date -u +%Y-%m-%d > tatoeba.date
fi
tatoeba_sha="$(sha256sum tatoeba.tsv.bz2 | cut -d' ' -f1)"
tatoeba_date="$(cat tatoeba.date 2>/dev/null || echo 日付不明)"
bunzip2 -kfc tatoeba.tsv.bz2 > tatoeba.tsv
# 投稿者の一覧：基礎の記録を作り直さないとき（言語モデルだけを作るとき）は、基礎の記録の一覧を書きかえず、別のファイルにする
tat_users=TATOEBA-CONTRIBUTORS.tsv
if [ "$need_base" = 0 ]; then tat_users=TATOEBA-CONTRIBUTORS-charlm.tsv; fi
python3 -I "$repo/scripts/tatoeba.py" tatoeba.tsv tatoeba.txt "$out/$tat_users"
sents=$(wc -l < tatoeba.txt)

# Common Voice：日本語の読み上げ用の文（版を決めて取る。中身が変わっていたら止まる）
mkdir -p commonvoice
while read -r sha name; do
  if ! echo "$sha  commonvoice/$name" | sha256sum -c --quiet >/dev/null 2>&1; then
    curl -fsSL -o "commonvoice/$name.part" "$commonvoice_url/$name"
    mv "commonvoice/$name.part" "commonvoice/$name"
    echo "$sha  commonvoice/$name" | sha256sum -c --quiet
  fi
done <<'EOF'
964acfaa4c6ed0f968fbeb152300ab800bb30fce5b2e4c234201ffb3a971598b  sentence-collector.txt
97e4f3214c4477c3b6402cd719b784b73c8b7c29968b0f37b2bd8290d68f97ae  yumie-text-1.txt
EOF
python3 -I "$repo/scripts/commonvoice.py" commonvoice.txt commonvoice/sentence-collector.txt commonvoice/yumie-text-1.txt
cv_sents=$(wc -l < commonvoice.txt)

cd "$repo"
cp "$src/LICENSE" "$out/LICENSE-wiki40b"
if [ "$need_base" = 1 ]; then
cargo run --release --quiet --bin kotonami-base -- --out "$out/base.tsv" --min "$min" --key-min "$key_min" --threads "$threads" \
  --emb-dim "$emb_dim" --emb-min "$emb_min" \
  "$src"/wiki40b-train.tfrecord-0000{0,1,2,3}-of-00016 --tri "$src/aozora.txt" --weight "$tatoeba_x" "$src/tatoeba.txt" \
  --weight "$tatoeba_x" "$src/commonvoice.txt"
cat > "$out/SOURCE.txt" <<EOF
base.tsv は、次の文章から kotonami の scripts/build_base.sh で作った、読みと表記の回数の表です。
  Wiki-40B（日本語、版 1.3.0）の学習用ファイル 00000〜00003（16 分割のうち 4 つ）
  Mandy Guo, Zihang Dai, Denny Vrandecic, Rami Al-Rfou. "Wiki-40B: Multilingual Language Model Dataset". LREC 2020.
  取得元：$url/
  元の文章は Wikipedia の記事（著作者は Wikipedia の執筆者）。ライセンスは CC BY-SA 3.0（LICENSE-wiki40b）。
  青空文庫（https://www.aozora.gr.jp/）の、著作権の切れた作品のうち新字新仮名のもの $works 作品
  テキストは $aozora_git の $aozora から取った。
  青空文庫の作品は、入力・校正にあたったボランティアの皆さんの手で作られた。作品ごとの作品名・著者・底本・
  入力者・校正者・図書カードは AOZORA-WORKS.tsv にある。
  どの作品を使うかと AOZORA-WORKS.tsv の中身は、青空文庫の書架情報「作家別作品一覧拡充版」（$aozora_csv、
  $(date -u +%Y-%m-%d) に取ったもの、sha256 $csv_sha）による。書架情報のライセンスは CC BY 4.0（青空文庫）。
  AOZORA-WORKS.tsv は、その欄の一部を抜き出したもの。
  Tatoeba（https://tatoeba.org/）の日本語の文のうち、漢字を含む $sents 文
  書き出し $tatoeba_url（$tatoeba_date に取ったもの、sha256 $tatoeba_sha）から。
  ライセンスは CC BY 2.0 FR（https://creativecommons.org/licenses/by/2.0/fr/）。作者は Tatoeba の投稿者で、
  投稿者と使った文の数は TATOEBA-CONTRIBUTORS.tsv にある（「（持ち主なし）」は、いま投稿者のいない文）。
  Mozilla Common Voice（https://commonvoice.mozilla.org/）の日本語の読み上げ用の文のうち、漢字を含む $cv_sents 文
  https://github.com/common-voice/common-voice の $commonvoice の server/data/ja/ の
  sentence-collector.txt・yumie-text-1.txt から。文は Common Voice の参加者が寄せたもので、CC0 1.0
  （https://creativecommons.org/publicdomain/zero/1.0/、パブリックドメイン）。
変更：Wiki-40B は、文章を形態素解析して、読みごとの表記・直前の語ごとの表記・助詞の前の内容語ごとの表記・
「を」の前の内容語ごとの、あとの語の芯（送りがなを除いた漢字の部分）・辞書にない名詞と、段落ごとに一緒に出た語の芯の組（同じ読みにほかの語がある語について、偶然より多く一緒に出るもの）を数えた。
段落ごとに一緒に出た語の芯の組からは、語の芯ごとの $emb_dim 次元のベクトル（同じ段落によく一緒に出る語どうしが近いもの）も作った（$emb_min 段落以上に出た語）。
Tatoeba と Common Voice は、文を形態素解析して、Wiki-40B と同じものを、回数を $tatoeba_x 倍にして数えた（話題の組は 1 文を 1 段落として 1 回）。
青空文庫は、題名・記号の説明・底本からあとを除き、ルビと入力者注を消した本文を形態素解析して、
助詞の前の内容語ごとの表記と、「を」の前の内容語ごとの語の芯だけを数えた。合わせて $min 回より少ないもの
（語の芯は $key_min 回より少ないもの）を捨てた。
人に渡すときは、このファイルと LICENSE-wiki40b・AOZORA-WORKS.tsv・TATOEBA-CONTRIBUTORS.tsv を一緒に渡し、CC BY-SA 3.0 で渡してください
（Tatoeba の文は CC BY 2.0 FR で、作者の表示を残せば CC BY-SA 3.0 の中に入れられる。Common Voice の文はパブリックドメイン）。
EOF
echo "$version" > "$out/VERSION"
fi

if [ "$need_lm" = 1 ]; then
cargo run --release --quiet --bin kotonami-lm -- --out "$out/charlm.bin" --order "$lm_order" --prune "$lm_prune" \
  "$src"/wiki40b-train.tfrecord-0000{0,1,2,3}-of-00016 --weight "$lm_x" "$src/tatoeba.txt" --weight "$lm_x" "$src/commonvoice.txt"
cat > "$out/SOURCE-charlm.txt" <<EOF
charlm.bin は、次の文章から kotonami の scripts/build_base.sh（kotonami-lm）で作った、文字の並びの確率の表です。
  Wiki-40B（日本語、版 1.3.0）の学習用ファイル 00000〜00003（16 分割のうち 4 つ）
  Mandy Guo, Zihang Dai, Denny Vrandecic, Rami Al-Rfou. "Wiki-40B: Multilingual Language Model Dataset". LREC 2020.
  取得元：$url/
  元の文章は Wikipedia の記事（著作者は Wikipedia の執筆者）。ライセンスは CC BY-SA 3.0（LICENSE-wiki40b）。
  Tatoeba（https://tatoeba.org/）の日本語の文のうち、漢字を含む $sents 文
  書き出し $tatoeba_url（$tatoeba_date に取ったもの、sha256 $tatoeba_sha）から。
  ライセンスは CC BY 2.0 FR（https://creativecommons.org/licenses/by/2.0/fr/）。作者は Tatoeba の投稿者で、
  投稿者と使った文の数は $tat_users にある（「（持ち主なし）」は、いま投稿者のいない文）。
  Mozilla Common Voice（https://commonvoice.mozilla.org/）の日本語の読み上げ用の文のうち、漢字を含む $cv_sents 文
  https://github.com/common-voice/common-voice の $commonvoice の server/data/ja/ の
  sentence-collector.txt・yumie-text-1.txt から。CC0 1.0（https://creativecommons.org/publicdomain/zero/1.0/、パブリックドメイン）。
変更：段落を文に分け（。！？ で切る）、文の頭と終わりの印をつけて、$lm_order 文字までの文字の並びを数え、
次の文字の確率（補間した修正 Kneser-Ney）にした。Tatoeba と Common Voice の文は、回数を $lm_x 倍にして数えた。
回数が少ない 3 文字・4 文字の並び（$lm_prune）を捨て、確率を 256 段の値に丸めた。文章そのものは入っていない。
人に渡すときは、このファイルと LICENSE-wiki40b・$tat_users を一緒に渡し、CC BY-SA 3.0 で渡してください
（Tatoeba の文は CC BY 2.0 FR で、作者の表示を残せば CC BY-SA 3.0 の中に入れられる。Common Voice の文はパブリックドメイン）。
EOF
echo "$lm_version" > "$out/CHARLM-VERSION"
fi
if [ "${KEEP_SOURCE:-0}" != 1 ]; then rm -rf "$src"; fi
echo "done: $out/base.tsv ($version)"
echo "done: $out/charlm.bin ($lm_version)"
