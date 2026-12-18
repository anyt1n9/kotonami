"""Tatoeba の日本語の文から、基礎の記録に数える文と、投稿者の一覧を作る（scripts/build_base.sh から使う）。

使い方：python3 -I scripts/tatoeba.py jpn_sentences_detailed.tsv 文.txt TATOEBA-CONTRIBUTORS.tsv
  jpn_sentences_detailed.tsv : Tatoeba の書き出し（文の番号・言語・文・投稿者・足した日・直した日。タブ区切り）
  文.txt                     : 1 行 1 文。漢字のない文（学ぶ人向けのかな書きが多い）は使わない
  TATOEBA-CONTRIBUTORS.tsv   : 使った文の投稿者と文の数（ライセンスの表示に使う。持ち主のいない文は「（持ち主なし）」）
"""
import re
import sys

KANJI = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆]')


def main() -> None:
    src, out_text, out_users = sys.argv[1:4]
    users: dict[str, int] = {}
    kept = skipped = 0
    with open(src, encoding='utf-8') as f, open(out_text, 'w', encoding='utf-8') as out:
        for no, line in enumerate(f, start=1):
            cols = line.rstrip('\n').split('\t')
            if len(cols) != 6 or cols[1] != 'jpn':
                raise SystemExit(f'{src} の {no} 行目の形が違います')
            text = cols[2].strip()
            if not text or not KANJI.search(text):
                skipped += 1
                continue
            out.write(text + '\n')
            kept += 1
            user = '（持ち主なし）' if cols[3] == '\\N' else cols[3]
            users[user] = users.get(user, 0) + 1
    with open(out_users, 'w', encoding='utf-8') as out:
        out.write('投稿者\t文の数\n')
        for user, n in sorted(users.items(), key=lambda x: (-x[1], x[0])):
            out.write(f'{user}\t{n}\n')
    print(f'Tatoeba：{kept} 文を使う（漢字のない {skipped} 文は使わない）・投稿者 {len(users)}', file=sys.stderr)


if __name__ == '__main__':
    main()
