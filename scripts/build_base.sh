#!/usr/bin/env bash
# 基礎の記録（一般の文章から学んだ、多くの人の書き方）を data/base/base.tsv に作る。
#   元の文章 : Wiki-40B の日本語（版 1.3.0）の学習用 16 分割のうち最初の 4 つ（約 1.7 億字）。
#              Google が TensorFlow Datasets のために公開しているファイルを、版と sha256 を決めて取る。
#   ライセンス : CC BY-SA 3.0（元は Wikipedia の記事。作った base.tsv も、人に渡すならこのライセンスで、
#              出典を書いて渡す。リポジトリには入れない。data/base/LICENSE-wiki40b と SOURCE.txt を消さずに残す）
#   かかるもの : 取ってくる 約 540MB（作ったら消す。KEEP_SOURCE=1 で残す）、作る 約 5 分・メモリ 約 7GB（4 並列）。
#              メモリが足りないときは THREADS=2 などで並列を減らす（結果は同じ）。できる base.tsv は約 54MB。
# 先に scripts/fetch_data.sh で辞書を取っておくこと。
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
out="$repo/data/base"
src="$out/src"
threads="${THREADS:-4}"
min=5
# 形式や数え方を変えたら、ここの印を変える（前に作ったものを作り直させる）
version="kotonami-base 2: wiki40b-ja-1.3.0 train 0-3 min $min"
url=https://storage.googleapis.com/tfds-data/datasets/wiki40b/ja/1.3.0

if [ "$(cat "$out/VERSION" 2>/dev/null)" = "$version" ] && [ -s "$out/base.tsv" ]; then
  echo "done: $out/base.tsv ($version。作り直すときは data/base/VERSION を消す)"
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

cd "$repo"
cargo run --release --quiet --bin kotonami-base -- --out "$out/base.tsv" --min "$min" --threads "$threads" \
  "$src"/wiki40b-train.tfrecord-0000{0,1,2,3}-of-00016
cp "$src/LICENSE" "$out/LICENSE-wiki40b"
cat > "$out/SOURCE.txt" <<EOF
base.tsv は、次の文章から kotonami の scripts/build_base.sh で作った、読みと表記の回数の表です。
  Wiki-40B（日本語、版 1.3.0）の学習用ファイル 00000〜00003（16 分割のうち 4 つ）
  Mandy Guo, Zihang Dai, Denny Vrandecic, Rami Al-Rfou. "Wiki-40B: Multilingual Language Model Dataset". LREC 2020.
  取得元：$url/
  元の文章は Wikipedia の記事（著作者は Wikipedia の執筆者）。ライセンスは CC BY-SA 3.0（LICENSE-wiki40b）。
変更：文章を形態素解析して、読みごとの表記・直前の語ごとの表記・助詞の前の内容語ごとの表記・辞書にない名詞を数え、
$min 回より少ないものを捨てた。
人に渡すときは、このファイルと LICENSE-wiki40b を一緒に渡し、CC BY-SA 3.0 で渡してください。
EOF
echo "$version" > "$out/VERSION"
if [ "${KEEP_SOURCE:-0}" != 1 ]; then rm -rf "$src"; fi
echo "done: $out/base.tsv ($version)"
