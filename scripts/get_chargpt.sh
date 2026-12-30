#!/usr/bin/env bash
# 文字単位の GPT-2（京都大学 言語メディア研究室の ku-nlp/gpt2-medium-japanese-char）を data/chargpt/ に取ってくる。
# 次の語の予測（打ちかけの読みから、左の文章に続く語を出す）で、上位の候補に点をつけるのに使う
# （engine/src/engine/predict.rs。Rust 版だけ。重み 約 1.3GB、動かすと 約 1.4GB のメモリを使う）。
#
#   使い方：scripts/get_chargpt.sh [置き場所]   （既定は data/chargpt）
#
# モデルは CC BY-SA 4.0 で配られている。重みは変えずに使う（F32 のまま読む）。出典とライセンスは
# data/chargpt/SOURCE.txt に書いて残す。取り直すと置き場所の中身を入れ替える。
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)/data"
out="${1:-$root/chargpt}"
# 版を決めて取る（評価の結果がいつも同じになるように）
repo=ku-nlp/gpt2-medium-japanese-char
rev=8a49a328d9726f4505ae2e5a8b65cc94cace5fc9
sha256=f79dac2eb0ae10f609d81926b827cb7324474169bb27e36ccd18487edefb1512
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
base=https://huggingface.co/$repo/resolve/$rev
for f in model.safetensors config.json vocab.json merges.txt README.md; do
  curl -fsSL --retry 3 -o "$tmp/$f" "$base/$f"
done
echo "$sha256  $tmp/model.safetensors" | sha256sum -c --quiet
cat > "$tmp/SOURCE.txt" <<EOF
Japanese character-level GPT-2 Medium（ku-nlp/gpt2-medium-japanese-char）
  作者：京都大学 言語メディア研究室（ku-nlp。https://huggingface.co/ku-nlp）
  配布元：https://huggingface.co/$repo （版 $rev）
  ライセンス：CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/）
  学習に使われた文章（配布元の説明より）：Wikipedia 日本語版（2022-10-20 の版）、CC-100 の日本語の部分、OSCAR の日本語の部分
kotonami は重みを変えずに使う（F32 のまま読む）。モデルの説明は README.md（配布元のもの）。
EOF
rm -rf "$out"
mkdir -p "$out"
mv "$tmp"/* "$out/"
echo "done: $out ($repo $rev)"
