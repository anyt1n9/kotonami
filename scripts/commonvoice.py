"""Mozilla Common Voice の日本語の読み上げ用の文から、基礎の記録に数える文を作る（scripts/build_base.sh から使う）。

使い方：python3 -I scripts/commonvoice.py 文.txt 元の文 …
  元の文 : Common Voice のリポジトリの server/data/ja/ のファイル（1 行 1 文。CC0 1.0）
  文.txt : 1 行 1 文。漢字のない文は使わない（Tatoeba と同じ）
"""
import re
import sys

KANJI = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆]')


def main() -> None:
    out_text, *srcs = sys.argv[1:]
    kept = skipped = 0
    with open(out_text, 'w', encoding='utf-8') as out:
        for src in srcs:
            with open(src, encoding='utf-8') as f:
                for line in f:
                    text = line.strip()
                    if not text:
                        continue
                    if not KANJI.search(text):
                        skipped += 1
                        continue
                    out.write(text + '\n')
                    kept += 1
    print(f'Common Voice：{kept} 文を使う（漢字のない {skipped} 文は使わない）', file=sys.stderr)


if __name__ == '__main__':
    main()
