"""AI に作ってもらった確かめの文を点検し、1 つにまとめて「調べる用」と「測る用」に分ける。

使い方：python3 -I scripts/prepare_tests.py --out data/tests [--exclude 除く文章.txt] 作ってもらった文.txt …
  作ってもらった文 : 1 行 1 文（README の頼み方で作ったもの）。# で始まる行（作った AI・日付のメモ）と空の行は読まない。
                    行の頭の番号（1. ・ など）は外す。「{聞|聴}いて」はどの書き方も正しい印（kotonami-eval --alts で読む）。
  --exclude       : この文章の行と同じ文を除く（基礎の記録の元の Tatoeba の文など。同じ文があると点数が甘くなる。何回でも）
  出すもの        : 出す先の dev.txt（調べる用：間違いの原因を見る）と test.txt（測る用：直したあとに点数だけを見る）。
                    文ごとの sha256 で分けるので、文を足しても、前からある文の行き先は変わらない。
                    元のファイルごとに空の行で分ける（kotonami-eval --docs で、ほかのファイルの文を文脈にしない）。
確かめるとき：kotonami-eval --test data/tests/test.txt --docs --whole --alts --conds AE
ここで作った文は、確かめるためだけに使う（基礎の記録にも、強さの調整にも使わない。各 AI の規約に合わせるため）。
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ALT = re.compile(r'\{([^{}|]+(?:\|[^{}|]+)+)\}')
NUMBER = re.compile(r'^\s*(?:[0-9０-９]+\s*[.．、:：)）]|[・\-*•])\s*')
KANJI = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆]')
LATIN_DIGIT = re.compile(r'[A-Za-z0-9Ａ-Ｚａ-ｚ０-９]')


def base_text(line: str) -> str:
    """印を最初の書き方にした文。"""
    return ALT.sub(lambda m: m.group(1).split('|')[0], line)


def check(line: str) -> str:
    """文の形がよければ ''、だめならその理由。"""
    if '{' in ALT.sub('', line) or '}' in ALT.sub('', line):
        return '{ } の形が違う'
    b = base_text(line)
    if not KANJI.search(b):
        return '漢字がない'
    if LATIN_DIGIT.search(b):
        return '英数字がある'
    if not 10 <= len(b) <= 80:
        return f'長さ {len(b)} 字（10〜80 字にする）'
    return ''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', action='append', default=[])
    ap.add_argument('files', nargs='+')
    args = ap.parse_args()

    exclude: set[str] = set()
    for p in args.exclude:
        exclude.update(x.strip() for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip())
    seen: set[str] = set()
    dev: list[list[str]] = []
    test: list[list[str]] = []
    bad = dup = excluded = 0
    for p in args.files:
        d: list[str] = []
        t: list[str] = []
        for no, raw in enumerate(Path(p).read_text(encoding='utf-8').splitlines(), start=1):
            line = NUMBER.sub('', raw).strip()
            if not line or line.startswith('#'):
                continue
            why = check(line)
            if why:
                bad += 1
                print(f'{p}:{no}: {why}：{line}', file=sys.stderr)
                continue
            b = base_text(line)
            if b in seen:
                dup += 1
                continue
            seen.add(b)
            if b in exclude:
                excluded += 1
                continue
            (d if hashlib.sha256(b.encode('utf-8')).digest()[0] % 2 == 0 else t).append(line)
        dev.append(d)
        test.append(t)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, groups in (('dev.txt', dev), ('test.txt', test)):
        text = '\n\n'.join('\n'.join(g) for g in groups if g)
        (out / name).write_text(text + '\n' if text else '', encoding='utf-8')
    n_dev, n_test = sum(map(len, dev)), sum(map(len, test))
    print(f'調べる用 {n_dev} 文・測る用 {n_test} 文（形が違う {bad}・重なり {dup}・除いた文章と同じ {excluded} 文は使わない）',
          file=sys.stderr)


if __name__ == '__main__':
    main()
