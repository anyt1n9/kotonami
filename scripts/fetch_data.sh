#!/usr/bin/env bash
# 辞書を data/ に取ってくる。
#   data/mozc    : Mozc のオープンソース版の辞書と、品詞どうしのつながりのコスト（約 60MB）
#                  ライセンス：Mozc は BSD-3-Clause、辞書は IPAdic のライセンスと沖縄辞書（パブリックドメイン）。
#   data/sudachi : 形態素解析の辞書 SudachiDict core（約 200MB。Rust 版が使う。Python 版は pip で入る同じもの）
#                  ライセンス：Apache-2.0。Works Applications が PyPI に公開しているものを、版を決めて取る。
# 一緒に取ってくるライセンスの全文（mozc/LICENSE・mozc/README.txt・sudachi/LICENSE-2.0.txt）は消さずに残す。
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)/data"

# ---- Mozc ----
mkdir -p "$root/mozc"
cd "$root/mozc"
# 版を決めて取る（評価の結果がいつも同じになるように。新しい版にするときは、ここを変えて評価をやり直す）
mozc=a8e9db8d507b46a852ae043b49594e2d2b12a259
base=https://raw.githubusercontent.com/google/mozc/$mozc/src/data/dictionary_oss
for i in 00 01 02 03 04 05 06 07 08 09; do curl -fsSLO "$base/dictionary$i.txt"; done
for f in connection_single_column.txt id.def README.txt; do curl -fsSLO "$base/$f"; done
curl -fsSL -o LICENSE "https://raw.githubusercontent.com/google/mozc/$mozc/LICENSE"
# Python の試作が作る写し（entries.pkl・conn.npy）は、辞書を取り直したら作り直させる
rm -f entries.pkl conn.npy
echo "done: $root/mozc (Mozc $mozc)"

# ---- SudachiDict core ----
version=20261015
url=https://files.pythonhosted.org/packages/3d/6a/9dddc36e33ff7f86e394315a77b90d0f41bfd161e011d77a8397662d53e0/sudachidict_core-$version-py3-none-any.whl
sha256=6d7774b518e64c88a0578975d569590b3dae3b3c834f166486aa611879ee9d98
mkdir -p "$root/sudachi"
if [ "$(cat "$root/sudachi/VERSION" 2>/dev/null)" != "$version" ]; then
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/dict.whl" "$url"
  echo "$sha256  $tmp/dict.whl" | sha256sum -c --quiet
  mkdir "$tmp/x"
  unzip -q -d "$tmp/x" "$tmp/dict.whl" sudachidict_core/resources/system.dic \
    "sudachidict_core-$version.dist-info/licenses/LICENSE-2.0.txt"
  mv "$tmp/x/sudachidict_core/resources/system.dic" "$root/sudachi/system.dic"
  mv "$tmp/x/sudachidict_core-$version.dist-info/licenses/LICENSE-2.0.txt" "$root/sudachi/LICENSE-2.0.txt"
  echo "$version" > "$root/sudachi/VERSION"
fi
echo "done: $root/sudachi (SudachiDict core $version)"
