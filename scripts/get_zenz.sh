#!/usr/bin/env bash
# zenz（かな漢字変換用に学習された小さな GPT-2）を data/zenz/ に取ってくる。
# 変換の最後に、文の候補のどれが読みに合うかを比べるのに使う（engine/src/zenz.rs。Rust 版とブラウザ版だけ）。
#
#   使い方：scripts/get_zenz.sh [medium|small|xsmall] [置き場所]   （既定は medium と data/zenz）
#     medium：zenz-v2.5-medium（3 億パラメータ。重み 約 620MB。精度がいちばん高いが、遅い。PC 版が使う）
#     small ：zenz-v2.5-small（9 千万パラメータ。重み 約 180MB。ブラウザ版が使う：
#             scripts/get_zenz.sh small data/zenz-web として、scripts/build_web.sh の前に置く。
#             PC 版を速くするなら、scripts/get_zenz.sh small として data/zenz/ に置く）
#     xsmall：zenz-v2.5-xsmall（2 千万パラメータ。重み 約 45MB。速いが精度は下がる。ブラウザ版をもっと軽くするなら、
#             scripts/get_zenz.sh xsmall data/zenz-web）
#
# zenz は Keita Miwa さんが Hugging Face で CC BY-SA 4.0 で配っているモデル。重みは変えずに使う
# （BF16 のまま読み、計算のときに f32 に広げるだけ）。出典とライセンスは data/zenz/SOURCE.txt に書いて残す。
# 取り直すと data/zenz/ の中身を入れ替える。
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)/data"
size=${1:-medium}
out="${2:-$root/zenz}"
# 版を決めて取る（評価の結果がいつも同じになるように）
case $size in
  small)
    repo=Miwa-Keita/zenz-v2.5-small
    rev=1e408d69a7e284efa4e4d63e456f50e363a82953
    sha256=cbd383ceb19c2ed8563c0a0df0d3d3633aab236deaa9a058b6cc108d26e113e3
    based="元のモデル：ku-nlp/gpt2-small-japanese-char（https://huggingface.co/ku-nlp/gpt2-small-japanese-char 。CC BY-SA 4.0）"
    ;;
  xsmall)
    repo=Miwa-Keita/zenz-v2.5-xsmall
    rev=9bfb00e795f89284fe9164f0fbde171d046fc546
    sha256=eab9705e53bf61805d168644ec8f2a63945ce934f5bc2b224068f68796f855bf
    based="トークナイザ：ku-nlp/gpt2-small-japanese-char のもの（https://huggingface.co/ku-nlp/gpt2-small-japanese-char 。CC BY-SA 4.0）"
    ;;
  medium)
    repo=Miwa-Keita/zenz-v2.5-medium
    rev=623bc8edf5417129b8269b628223d08245e9c68e
    sha256=0c6168ed97ceab703e77116f137f331e356924d02810cebb8e18bfac51d82397
    based="元のモデル：ku-nlp/gpt2-medium-japanese-char（https://huggingface.co/ku-nlp/gpt2-medium-japanese-char 。CC BY-SA 4.0）"
    ;;
  *)
    echo "medium か small か xsmall を指定してください" >&2
    exit 1
    ;;
esac
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
base=https://huggingface.co/$repo/resolve/$rev
for f in model.safetensors config.json vocab.json merges.txt README.md; do
  curl -fsSL --retry 3 -o "$tmp/$f" "$base/$f"
done
echo "$sha256  $tmp/model.safetensors" | sha256sum -c --quiet
cat > "$tmp/zenz.json" <<EOF
{"model": "$repo", "revision": "$rev", "format": "v2"}
EOF
cat > "$tmp/SOURCE.txt" <<EOF
zenz-v2.5-$size
  作者：Keita Miwa（https://huggingface.co/Miwa-Keita）
  配布元：https://huggingface.co/$repo （版 $rev）
  ライセンス：CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/）
  $based
  学習に使われた文章：zenz-v2.5-dataset（https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset）
    Wikipedia 日本語版をもとにした部分（CC BY-SA 4.0）と、llm-jp-corpus v3 の Common Crawl に由来する部分
    （ODC-BY と Common Crawl の利用規約）
kotonami は重みを変えずに使う（BF16 のまま読み、計算のときに f32 に広げるだけ）。モデルの説明は README.md（配布元のもの）。
EOF
rm -rf "$out"
mkdir -p "$out"
mv "$tmp"/* "$out/"
echo "done: $out ($repo $rev)"
