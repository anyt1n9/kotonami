#!/usr/bin/env bash
# ブラウザ版を web/dist/ に組み立てる：ページ（web/www）・エンジン（WebAssembly）・辞書・基礎の記録・文字の言語モデル・ライセンスの表示。
#   web/dist/ をそのまま静的なファイルとして置けば動く（試すなら python3 -m http.server -d web/dist）。
#   辞書・つながりのコスト・基礎の記録・文字の言語モデルは zip（data/kotonami-data-1.zip〜-3.zip。あわせて約 53MB。1 つ 30MiB まで）にまとめ、
#   ページが読み込むときに広げる。どの zip にもライセンスの表示（licenses/）を一緒に入れる。
#   基礎の記録は、ブラウザで軽く読めるように、回数が MIN（既定 10）より少ない行を捨てる（精度はほぼ同じ。DESIGN.md）。
#   基礎の記録がなければ、辞書だけで動くページになる（文字の言語モデル data/base/charlm.bin も、なければ使わない）。
#   zenz（読みから文を書き、文の候補に点をつける小さな言語モデル）は、data/zenz/ に置いてあれば入れる（scripts/get_zenz.sh。
#   PC 版と同じ small、約 180MB。ZENZ=data/zenz-web として、scripts/get_zenz.sh xsmall data/zenz-web で取った xsmall（約 45MB）を
#   入れれば、軽く速くなるが精度は下がる）。重みは 20MiB ずつに切って、別の zip（data/kotonami-zenz-*.zip）にまとめる。
#   ページは辞書を読み終えて使えるようになってから、うしろで読み込む。基礎の記録がなければ入れない。
# 先に scripts/fetch_data.sh（辞書）と、使うなら scripts/build_base.sh（基礎の記録）を動かしておく。
# rustup・cargo・python3 を使う。
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
min="${MIN:-10}"
out=web/dist
mozc=data/mozc
base=data/base
zenz="${ZENZ:-data/zenz}"

[ -s "$mozc/dictionary00.txt" ] || { echo "辞書がありません。先に scripts/fetch_data.sh を動かしてください" >&2; exit 1; }

rustup target add wasm32-unknown-unknown >/dev/null
# SIMD（128 ビット）を使う（zenz の計算が数倍速くなる。Chrome・Edge 91・Firefox 89・Safari 16.4 以降で使える）
RUSTFLAGS="-C target-feature=+simd128" cargo build -p kotonami-web --target wasm32-unknown-unknown --profile web

rm -rf "$out"
mkdir -p "$out/data" "$out/licenses"
cp web/www/* "$out/"
cp target/wasm32-unknown-unknown/web/kotonami_web.wasm "$out/kotonami.wasm"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# 辞書：10 個のファイルを 1 つにつなぐ（awk 1 で、どのファイルも行の終わりで終わるようにする）
for i in 0 1 2 3 4 5 6 7 8 9; do awk 1 "$mozc/dictionary0$i.txt"; done > "$tmp/dict.txt"
cp "$mozc/id.def" "$tmp/id.def"
cp "$mozc/LICENSE" "$out/licenses/mozc-LICENSE.txt"
cp "$mozc/README.txt" "$out/licenses/mozc-README.txt"

# つながりのコスト：数の並び（1 つ目が品詞の数）を i16（リトルエンディアン）の並びにする
python3 - "$mozc/connection_single_column.txt" "$tmp/conn.bin" <<'PY'
import array, sys
a = array.array('h', (int(v) for v in open(sys.argv[1], encoding='ascii').read().split()))
if sys.byteorder != 'little':
    a.byteswap()
open(sys.argv[2], 'wb').write(a.tobytes())
PY

if [ -s "$base/base.tsv" ]; then
  # 1 行目（形式の印）と、回数（最後の欄）が min 以上の行だけを残す。話題の行（n・k・c）はそのまま残す
  # （まれな語の、回数は少ないが強い組を選んで残してあるため）。芯の組の行（g）も残す（床を拭く のような日常の組は回数が少ない）
  awk -F'\t' -v m="$min" 'NR == 1 || $1 == "n" || $1 == "k" || $1 == "c" || $1 == "g" || $1 == "e" || $NF >= m' "$base/base.tsv" > "$tmp/base.tsv"
  cp "$base/LICENSE-wiki40b" "$out/licenses/base-LICENSE-wiki40b.txt"
  cp "$base/AOZORA-WORKS.tsv" "$out/licenses/base-AOZORA-WORKS.txt"
  if [ -s "$base/TATOEBA-CONTRIBUTORS.tsv" ]; then
    cp "$base/TATOEBA-CONTRIBUTORS.tsv" "$out/licenses/base-TATOEBA-CONTRIBUTORS.txt"
  fi
  {
    cat "$base/SOURCE.txt"
    echo
    echo "ブラウザ版（data/kotonami-data-*.zip の base.tsv）は、この base.tsv から、さらに回数が $min より少ない行（話題の行・芯の組の行・語のベクトルの行を除く）を捨てたもの（kotonami の scripts/build_web.sh）。"
    echo "版：$(cat "$base/VERSION")"
  } > "$out/licenses/base-SOURCE.txt"
else
  echo "（基礎の記録 $base/base.tsv がないので、辞書だけで動くページにします）" >&2
fi
if [ -s "$base/base.tsv" ] && [ -s "$base/charlm.bin" ]; then
  # 文字の言語モデルは、そのまま入れる（文全体を選び直すのに使う。基礎の記録を使う設定のときだけ効く）
  cp "$base/charlm.bin" "$tmp/charlm.bin"
  cp "$base/LICENSE-wiki40b" "$out/licenses/base-LICENSE-wiki40b.txt"
  {
    cat "$base/SOURCE-charlm.txt"
    echo
    echo "ブラウザ版（data/kotonami-data-*.zip の charlm.bin）は、この charlm.bin をそのまま入れたもの。"
    echo "版：$(cat "$base/CHARLM-VERSION")"
  } > "$out/licenses/base-SOURCE-charlm.txt"
  if [ -s "$base/TATOEBA-CONTRIBUTORS-charlm.tsv" ]; then
    cp "$base/TATOEBA-CONTRIBUTORS-charlm.tsv" "$out/licenses/base-TATOEBA-CONTRIBUTORS-charlm.txt"
  fi
fi

if [ -s "$base/base.tsv" ] && [ -s "$zenz/model.safetensors" ]; then
  # zenz は重みを変えずに入れる。1 つの zip に入るように、重みのファイルを 20MiB ずつに切る（ページがつないで戻す）
  split -b 20M -d -a 1 "$zenz/model.safetensors" "$tmp/zenz.safetensors."
  cp "$zenz/config.json" "$tmp/zenz-config.json"
  cp "$zenz/vocab.json" "$tmp/zenz-vocab.json"
  cp "$zenz/merges.txt" "$tmp/zenz-merges.txt"
  cp "$zenz/README.md" "$out/licenses/zenz-README.md"
  {
    cat "$zenz/SOURCE.txt"
    echo
    echo "ブラウザ版（data/kotonami-zenz-*.zip）は、model.safetensors を 20MiB ずつに切ったもの（zenz.safetensors.0 から順につなぐと元に戻る）と、"
    echo "config.json・vocab.json・merges.txt（zenz-config.json などと名前を変えただけ）。配布元の説明 README.md は licenses/zenz-README.md。"
  } > "$out/licenses/zenz-SOURCE.txt"
fi

# エンジン（WebAssembly）に入っている部品（kotonami 自身を除く）。ライセンスの全文を 1 つのファイルにまとめる
python3 - "$out" <<'PY'
import json, os, subprocess, sys
out = sys.argv[1]
tree = subprocess.run(['cargo', 'tree', '-p', 'kotonami-web', '--target', 'wasm32-unknown-unknown', '-e', 'normal',
                       '--prefix', 'none', '-f', '{p}'], capture_output=True, text=True, check=True).stdout
want = set()
for line in tree.splitlines():
    f = line.split()
    if len(f) >= 2 and not f[0].startswith('kotonami'):
        want.add((f[0], f[1].lstrip('v')))
meta = json.loads(subprocess.run(['cargo', 'metadata', '--format-version', '1'], capture_output=True, text=True,
                                 check=True).stdout)
parts = ['kotonami のブラウザ版のエンジン（kotonami.wasm）に入っている、ほかの人が作った部品と、そのライセンス。\n']
for p in sorted(meta['packages'], key=lambda p: p['name']):
    if (p['name'], p['version']) not in want:
        continue
    d = os.path.dirname(p['manifest_path'])
    names = sorted(os.listdir(d))
    pick = [n for n in ('LICENSE-MIT', 'LICENSE-MIT.md', 'LICENSE', 'LICENSE.md', 'LICENSE-ZLIB.md', 'LICENSE-APACHE')
            if n in names][:1]
    extra = [n for n in names if n in ('LICENSE-UNICODE', 'COPYRIGHT', 'NOTICE')]
    if not pick:
        sys.exit(f"{p['name']} のライセンスのファイルが見つかりません")
    parts.append('=' * 72 + f"\n{p['name']} {p['version']}（{p['license']}）{p.get('repository') or ''}\n" + '=' * 72)
    for n in pick + extra:
        parts.append(open(os.path.join(d, n), encoding='utf-8').read().strip() + '\n')
with open(os.path.join(out, 'licenses', 'engine-THIRD-PARTY.txt'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(parts))
PY

# zip にまとめる（ページが読み込む順に。ライセンスの表示も入れる）と、ページが読む目録（manifest.json）。
# 置き場によっては 1 つのファイルの大きさに上限があるので、1 つ 30MiB までの zip に分ける（zenz の重みのほかは、ファイルは切らない。
# どの zip にもライセンスの表示を入れる）。ページはすべての zip を読んで、中身の一覧をあわせる。zenz は別の zip にする
python3 - "$tmp" "$out" <<'PY'
import json, os, sys, zipfile, zlib
tmp, out = sys.argv[1:]
limit = 30 << 20
names = [n for n in ('id.def', 'conn.bin', 'dict.txt', 'base.tsv', 'charlm.bin') if os.path.exists(os.path.join(tmp, n))]
znames = sorted(n for n in os.listdir(tmp) if n.startswith('zenz.safetensors.'))
if znames:
    znames += ['zenz-config.json', 'zenz-vocab.json', 'zenz-merges.txt']
lic = os.path.join(out, 'licenses')
lics = [('licenses/' + n, os.path.join(lic, n)) for n in sorted(os.listdir(lic))]


def packed(path):
    """zip の中での大きさ（deflate、圧縮の強さ 9）の見積もり"""
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    with open(path, 'rb') as fh:
        return len(c.compress(fh.read()) + c.flush()) + 200


def pack(names, stem):
    """names を 1 つ limit までの zip（data/STEM-1.zip …）に分けて書く。zip の名前の並びと、大きさの合計を返す"""
    groups, size = [], limit
    for n in names:
        s = packed(os.path.join(tmp, n))
        if s + lic_size > limit:
            sys.exit(f'{n} が zip で {s} バイトになり、1 つの zip の上限 {limit} を超えます')
        if size + s > limit:
            groups.append([])
            size = lic_size
        groups[-1].append(n)
        size += s
    parts, total = [], 0
    for i, g in enumerate(groups):
        name = f'data/{stem}-{i + 1}.zip'
        with zipfile.ZipFile(os.path.join(out, name), 'w') as zf:
            for n, p in [(n, os.path.join(tmp, n)) for n in g] + lics:
                info = zipfile.ZipInfo(n, date_time=(2026, 1, 1, 0, 0, 0))  # 中身が同じなら同じ zip になるように
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(p, 'rb') as fh:
                    zf.writestr(info, fh.read(), compresslevel=9)
        parts.append(name)
        total += os.path.getsize(os.path.join(out, name))
    return parts, total


lic_size = sum(packed(p) for _, p in lics)
for old in os.listdir(os.path.join(out, 'data')):
    if old.startswith('kotonami-') and old.endswith(('.zip', '.bin')):
        os.remove(os.path.join(out, 'data', old))
parts, total = pack(names, 'kotonami-data')
man = {'parts': parts, 'bytes': total, 'files': names}
if znames:
    zparts, ztotal = pack(znames, 'kotonami-zenz')
    with open(os.path.join(lic, 'zenz-SOURCE.txt'), encoding='utf-8') as fh:
        zname = fh.readline().strip()  # モデルの名前（zenz-v2.5-small など。ページに出す）
    man['zenz'] = {'parts': zparts, 'bytes': ztotal, 'files': znames, 'name': zname}
with open(os.path.join(out, 'data', 'manifest.json'), 'w', encoding='utf-8') as fh:
    json.dump(man, fh, ensure_ascii=False)
PY

ls -l "$out/data" "$out/kotonami.wasm"
echo "done: $out（試すなら python3 -m http.server -d $out）"
