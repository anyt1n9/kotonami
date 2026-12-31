"""あなたの文章で、変換の精度を測る。

学習に使っていない文章の各句（句読点・英数字で区切った日本語のまとまり）を、読みに戻してから変換し、
元の表記と一致するかを数える。カーソルの前の文脈は、その文書の中で前にある文章（最大 300 字）。

条件（基礎の記録 data/base/base.tsv があれば、どの条件でも使う）
  A 辞書だけ（基礎があれば 辞書＋基礎）
  B あなたの過去の文章から学習（頻度・直前の語・自分の辞書）
  C B ＋ 文脈（話題・文書内の繰り返し）
  D C ＋ 打ちながら学ぶ（1 行打ち終わるたびに、その行を覚える。実際の IME と同じ）
  E 辞書（＋基礎）＋文脈。あなたの記録はまだ空（はじめて使うとき。基礎の話題と文書内の繰り返しだけが効く）

文字の言語モデル（文全体を選び直す）は data/base/charlm.bin があれば使う（--lm で別のファイル、--no-lm で使わない）。

使い方：python evaluate.py --train a.md b.md --test c.md [--base 基礎.tsv | --no-base] [--lm 言語モデル.bin | --no-lm]
                           [--conds AB] [--docs] [--whole] [--alts] [--typed]
  --docs：テストの文章を空の行で別の文書に分ける（前の文書の文章を文脈にしない）
  --typed：--train のファイルを、打ちながら学んだものとして学ぶ（1 行ずつ「打った文章」に振り分ける）
  --whole：句読点で分けず、1 文ずつ変換して確かめる（文を打ち終えてから変換するとき）
  --alts：テストの文章の「{聞|聴}いて」のような印を読み、どの書き方でも正解にする
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

from ime.analyze import Analyzer, has_kanji, sentences
from ime.base import BaseModel
from ime.charlm import CharLm
from ime.dictionary import SystemDictionary
from ime.engine import Context, Converter, Params
from ime.user_model import UserModel, prev_marker

BREAK_POS = {'補助記号', '空白', '記号'}
PUNCT = {'、', '。'}  # whole のとき、句を分けずに読みに入れる


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def parse_alts(line: str):
    """「{聞|聴}いて」のような、どれも正しい書き方の印を読み、(最初の書き方にした行, [(始め, 終わり, 書き方)]) を返す。
    始めと終わりは、最初の書き方にした行の中の文字の位置。| のない {…}・空の書き方・閉じていない { は、そのまま残す。"""
    out, groups, rest = '', [], line
    while (i := rest.find('{')) >= 0:
        out += rest[:i]
        after = rest[i + 1:]
        js = [k for k in (after.find('{'), after.find('}')) if k >= 0]
        if js and after[min(js)] == '}':
            parts = after[:min(js)].split('|')
            if len(parts) >= 2 and all(parts):
                start = len(out)
                out += parts[0]
                groups.append((start, len(out), parts))
                rest = after[min(js) + 1:]
                continue
        out += '{'
        rest = after
    return out + rest, groups


def variants(s: str, a: int, groups) -> list[str]:
    """行の a 文字目から始まる s の中にある書き方の組から、s のほかの書き方を作る（最大 64 通り）。"""
    b = a + len(s)
    outs, pos = [''], 0
    for gs, ge, parts in groups:
        if gs >= a and ge <= b:
            mid = s[pos:gs - a]
            outs = [o + mid + p for o in outs for p in parts][:64]
            pos = ge - a
    v = []
    for o in outs:
        o += s[pos:]
        if o != s and o not in v:
            v.append(o)
    return v


def reading_of(analyzer: Analyzer, s: str) -> str:
    """句の読み（whole のときの句読点は、そのまま）。書き方の読みが同じかを確かめるのに使う。"""
    return ''.join(t.surface if t.surface in PUNCT else (t.reading if t.reading is not None else t.surface)
                   for t in analyzer.tokens(s, 'A'))


def iter_lines(text: str, analyzer: Analyzer, docs: bool = False, whole: bool = False, alts: bool = False):
    """行ごとに、(その行の句の一覧, 行) を返す。句 = (読み, 表記, 文脈の文字列, 直前の語の印, ほかの書き方)。
    docs なら空の行で文書を分ける。whole なら、句読点で分けずに 1 文（ほかの記号・英数字までのまとまり）を
    1 つとして確かめる。alts なら「{聞|聴}いて」の印を読む（行は最初の書き方にして返す）。"""
    so_far = ''
    for raw in text.splitlines():
        line, groups = parse_alts(raw) if alts else (raw, [])
        if docs and not line.strip():
            so_far = ''
        items = []
        cursor = 0
        for sent in sentences(line):
            off = line.find(sent, cursor)  # この文が行の何文字目から始まるか
            if off >= 0:
                cursor = off + len(sent)
            consumed = ''
            cur = []

            def flush():
                if cur:
                    r = ''.join(t.reading for t in cur)
                    s = ''.join(t.surface for t in cur)
                    if len(r) >= 3 and has_kanji(s):
                        before = consumed_before[0]
                        a = off + len(before) if off >= 0 else -1
                        vs = variants(s, a, groups) if groups and a >= 0 and line[a:a + len(s)] == s else []
                        items.append((r, s, (so_far + before)[-300:], prev_marker(before), vs))
                cur.clear()

            consumed_before = ['']
            for t in analyzer.tokens(sent, 'A'):
                if whole and cur and t.surface in PUNCT:
                    t = t._replace(reading=t.surface)
                elif t.reading is None or t.pos in BREAK_POS:
                    flush()
                    consumed += t.surface
                    consumed_before[0] = consumed
                    continue
                if not cur:
                    consumed_before[0] = consumed
                cur.append(t)
                consumed += t.surface
            flush()
            so_far += sent
        for r, s, _, _, vs in items:
            for v in vs:
                rv = reading_of(analyzer, v)
                if rv != r:
                    print(f'読みが違う書き方：{v}（{rv}）／{s}（{r}）', file=sys.stderr)
        so_far += '\n'
        yield items, line


BASE_FILE = 'data/base/base.tsv'


def load_base(path: str = '', no_base: bool = False):
    """--base があればそれ、なければ data/base/base.tsv があれば読む。"""
    if no_base:
        return None
    if path or os.path.exists(BASE_FILE):
        return BaseModel.load(path or BASE_FILE)
    return None


LM_FILE = 'data/base/charlm.bin'


def load_lm(path: str = '', no_lm: bool = False):
    """--lm があればそれ、なければ data/base/charlm.bin があれば読む。"""
    if no_lm:
        return None
    if path or os.path.exists(LM_FILE):
        t = time.time()
        lm = CharLm.load(path or LM_FILE)
        print(f'（文字の言語モデル：並びの数 {lm.sizes()} を {time.time() - t:.1f} 秒で読み込み）', file=sys.stderr)
        return lm
    return None


def learn_typed(user, text, sysdict, analyzer, base, params, lm=None) -> None:
    """文章を、打ちながら学んだものとして学ぶ（--typed）。空の行で段落に分け、1 行ずつ、段落のその行までを文脈にして
    「打った文章」に振り分けてから学ぶ（evaluate.rs の learn_typed と同じ）。"""
    conv = Converter(sysdict, user, params, base, lm)
    para = ''
    for line in text.splitlines():
        if not line.strip():
            para = ''
            continue
        para += line
        route = conv.route_typed(Context.from_text(para[-params.context_chars:], analyzer, params.context_chars))
        if route is not None:
            user.route_typed(route)
        user.learn_text(line, analyzer, sysdict)
        para += '\n'


def run(sysdict, analyzer, base, start, test_text, params, online, label, collect=None, docs=False, whole=False,
        alts=False, lm=None):
    """start：学習を始める時点のあなたの記録（D では写しに書き足していく）。"""
    user = copy.deepcopy(start) if start is not None else None
    conv = Converter(sysdict, user, params, base, lm)
    n = exact = chars = errs = 0
    t0 = time.time()
    for items, line in iter_lines(test_text, analyzer, docs, whole, alts):
        for r, s, ctx_text, prev, vs in items:
            ctx = (Context.from_text(ctx_text, analyzer, params.context_chars)
                   if params.use_context and user is not None else None)
            out = conv.convert_text(r, ctx, prev)
            n += 1
            exact += out == s or out in vs
            errs += min(lev(out, x) for x in (s, *vs))
            chars += len(s)
            if collect is not None:
                d = collect.setdefault((r, s), {})
                if vs and '許す' not in d:
                    d['許す'] = '／'.join(vs)
                d[label] = out
        if online and user is not None:
            # この行を入れる「打った文章」を、この行までの文脈で選ぶ
            if items:
                route = conv.route_typed(Context.from_text(items[0][2] + line, analyzer, params.context_chars))
                if route is not None:
                    user.route_typed(route)
            user.learn_text(line, analyzer, sysdict)
    dt = time.time() - t0
    return {'条件': label, '句の数': n, '完全一致': round(100 * exact / n, 1),
            '文字の正解率': round(100 * (1 - errs / chars), 2), '秒': round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='*', default=[])
    ap.add_argument('--test', required=True)
    ap.add_argument('--examples', default='')
    ap.add_argument('--params', default='{}')
    ap.add_argument('--base', default='', help='基礎の記録（既定：data/base/base.tsv があればそれ）')
    ap.add_argument('--no-base', action='store_true', help='基礎の記録を使わない')
    ap.add_argument('--lm', default='', help='文字の言語モデル（既定：data/base/charlm.bin があればそれ）')
    ap.add_argument('--no-lm', action='store_true', help='文字の言語モデルを使わない')
    ap.add_argument('--conds', default='ABCD', help='測る条件（たとえば AC。E もある）')
    ap.add_argument('--docs', action='store_true', help='テストの文章を空の行で別の文書に分ける')
    ap.add_argument('--whole', action='store_true', help='句読点で分けず、1 文ずつ変換して確かめる')
    ap.add_argument('--alts', action='store_true', help='「{聞|聴}いて」のような印を読み、どの書き方でも正解にする')
    ap.add_argument('--typed', action='store_true', help='--train のファイルを、打ちながら学んだものとして学ぶ')
    args = ap.parse_args()

    analyzer = Analyzer()
    sysdict = SystemDictionary('data/mozc')
    base = load_base(args.base, args.no_base)
    if base:
        print(f'基礎の記録：読み {len(base.uni)}・直前の語との組 {len(base.bi)}・助詞の前の語との組 {len(base.tri)}・辞書にない名詞 '
              f'{sum(len(v) for v in base.words.values())}', file=sys.stderr)
    else:
        print('基礎の記録：使わない', file=sys.stderr)
    lm = load_lm(args.lm, args.no_lm)
    if lm is None:
        print('文字の言語モデル：使わない', file=sys.stderr)
    extra = json.loads(args.params)
    P = lambda **kw: Params(**{**extra, **kw})
    user = UserModel()
    for path in args.train:
        with open(path, encoding='utf-8') as f:
            if args.typed:
                learn_typed(user, f.read(), sysdict, analyzer, base, P(), lm)
                continue
            user.start_doc(os.path.basename(path))  # ファイルごとに 1 つの文書
            user.learn_text(f.read(), analyzer, sysdict)
            user.end_doc()
    with open(args.test, encoding='utf-8') as f:
        test_text = f.read()
    print('学習した量:', json.dumps(user.stats(), ensure_ascii=False), file=sys.stderr)

    collect: dict = {}
    # 条件：(印, 名前, あなたの記録（None は使わない・False は空の記録・True は学習した記録）, 変える値, 打ちながら学ぶ)
    conds = [
        ('A', 'A 辞書＋基礎' if base else 'A 辞書だけ', None, {'use_user': False, 'use_context': False}, False),
        ('B', 'B 過去の文章から学習', True, {'use_context': False}, False),
        ('C', 'C B＋文脈', True, {}, False),
        ('D', 'D C＋打ちながら学ぶ', True, {}, True),
        ('E', 'E A＋文脈（記録は空）', False, {}, False),
    ]
    start = {None: None, False: UserModel(), True: user}
    rows = [run(sysdict, analyzer, base, start[mine], test_text, P(**kv), online, label, collect, args.docs, args.whole,
                args.alts, lm)
            for k, label, mine, kv, online in conds if k in args.conds]
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    if args.examples:
        with open(args.examples, 'w', encoding='utf-8') as f:
            for (r, s), outs in collect.items():
                f.write(json.dumps({'読み': r, '正解': s, **outs}, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
