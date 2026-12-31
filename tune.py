"""強さを 1 つずつ動かして、調整用の文章で C（学習＋文脈）の完全一致を比べる。

python tune.py --train 学習用1.md 学習用2.md --dev 調整用.md

試験に使う文章は、ここに渡さない（最後の試験の数字が、合わせ込みで良く見えないように）。
基礎の記録は data/base/base.tsv、文字の言語モデルは data/base/charlm.bin があれば使う（--no-base・--no-lm で使わない）。
2026-12-17 の既定の値は、自分の技術文書の約 7 割で学習し、残りで確かめて決めた（DESIGN.md）。
"""
import argparse
import json
import os

from evaluate import load_base, load_lm, run
from ime.analyze import Analyzer
from ime.dictionary import SystemDictionary
from ime.engine import Params
from ime.user_model import UserModel

GRID = {
    'alpha': [2, 4, 8, 16],
    'beta': [0.5, 1, 2],
    'gamma': [2, 4, 8, 16],
    'seg_w': [0, 150, 300, 450],
    'margin': [2000, 3000, 4500],
    'w_topic': [0, 0.3, 1.0, 2.0],
    'w_cache': [0, 500, 1500, 3000],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='+', required=True)
    ap.add_argument('--dev', required=True)
    ap.add_argument('--no-base', action='store_true')
    ap.add_argument('--no-lm', action='store_true')
    args = ap.parse_args()

    a, d, u = Analyzer(), SystemDictionary('data/mozc'), UserModel()
    base = load_base(no_base=args.no_base)
    lm = load_lm(no_lm=args.no_lm)
    for p in args.train:
        with open(p, encoding='utf-8') as f:
            u.start_doc(os.path.basename(p))  # ファイルごとに 1 つの文書
            u.learn_text(f.read(), a, d)
            u.end_doc()
    with open(args.dev, encoding='utf-8') as f:
        dev = f.read()
    best = {}
    for k, vals in GRID.items():
        res = []
        for v in vals:
            r = run(d, a, base, u, dev, Params(**{**best, k: v}), False, 'C', lm=lm)
            res.append((r['完全一致'], r['文字の正解率'], v))
        res.sort(reverse=True)
        best[k] = res[0][2]
        print(k, [(v, e, c) for e, c, v in res], flush=True)
    print('best', json.dumps(best))


if __name__ == '__main__':
    main()
