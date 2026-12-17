#!/usr/bin/env bash
# Mozc のオープンソース版の辞書と、品詞どうしのつながりのコストを data/mozc に取ってくる（約 60MB）。
# ライセンス：Mozc は BSD-3-Clause、辞書は IPAdic のライセンスと沖縄辞書（パブリックドメイン）。
# 一緒に取ってくる LICENSE と README.txt（辞書のライセンスの全文）は消さずに残す。
set -euo pipefail
dir="$(cd "$(dirname "$0")/.." && pwd)/data/mozc"
mkdir -p "$dir"
cd "$dir"
base=https://raw.githubusercontent.com/google/mozc/master/src/data/dictionary_oss
for i in 00 01 02 03 04 05 06 07 08 09; do curl -fsSLO "$base/dictionary$i.txt"; done
for f in connection_single_column.txt id.def README.txt; do curl -fsSLO "$base/$f"; done
curl -fsSL -o LICENSE https://raw.githubusercontent.com/google/mozc/master/LICENSE
echo "done: $dir"
