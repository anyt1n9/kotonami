"""青空文庫のテキストから、基礎の記録に足す本文を取り出す（scripts/build_base.sh が使う）。

使い方：python3 -I scripts/aozora.py 書架情報.csv テキストの写し 本文.txt 作品一覧.tsv

  書架情報.csv   : 青空文庫の「作家別作品一覧拡充版（全て、UTF-8）」の CSV（CC BY 4.0）
  テキストの写し : aozorahack/aozorabunko_text を取ってきたところ（cards/ の下に Shift_JIS のテキストがある）
  本文.txt       : 1 行 1 段落の本文を書く
  作品一覧.tsv   : 使った作品の作品名・著者・底本・入力者・校正者・図書カードを書く（出典として残す）

選ぶ作品：作品の著作権が切れていて（作品著作権フラグ「なし」）、かかわった人（著者・翻訳者・編者など）が
みな著作権の切れた人（人物著作権フラグ「なし」）で、文字遣いが新字新仮名のもの。
本文の取り出し方：題名・著者と記号の説明・底本からあとを除き、ルビ（《》と｜）と入力者注（［＃…］）を消す。
外字（※［＃…］）・くの字点（／＼）・アクセントの分解（〔…〕）のところでは段落を切る（前後の語を、続いた語として数えない）。
"""

import csv
import os
import re
import sys
from collections import defaultdict

GAIJI = re.compile(r"※［＃[^］]*］|※")
NOTE = re.compile(r"［＃[^］]*］")
RUBY = re.compile(r"《[^》]*》|｜")
BREAK = re.compile(r"／″?＼|〔[^〕]*〕")


def select(path):
    """選んだ作品の（作品ID, その作品の行）を、作品 ID の順に返す。"""
    works = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            works[r["作品ID"]].append(r)
    out = []
    for wid in sorted(works):
        rs = works[wid]
        r = rs[0]
        if r["文字遣い種別"] != "新字新仮名" or r["作品著作権フラグ"] != "なし":
            continue
        if any(x["人物著作権フラグ"] != "なし" for x in rs):
            continue
        if not r["テキストファイルURL"].endswith(".zip"):
            continue
        out.append((wid, rs))
    return out


def text_path(root, url):
    """テキストの zip の URL を、写しの中のテキストの場所に直す。"""
    rel = url.split("/cards/", 1)[1][: -len(".zip")]
    return os.path.join(root, "cards", rel, os.path.basename(rel) + ".txt")


def body(raw):
    """青空文庫形式のテキストから、本文の段落を返す。"""
    lines = raw.split("\n")
    # 題名と著者（最初の空行まで）を除く
    i = next((k for k, l in enumerate(lines) if not l.strip()), len(lines))
    # 記号の説明（----- で囲まれたところ）を除く
    j = i
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j < len(lines) and lines[j].startswith("-----"):
        end = next((k for k in range(j + 1, min(j + 80, len(lines))) if lines[k].startswith("-----")), None)
        if end is not None:
            i = end + 1
    out = []
    for l in lines[i:]:
        if l.startswith("底本："):
            break
        l = GAIJI.sub("\n", l)
        l = NOTE.sub("", l)
        l = RUBY.sub("", l)
        l = BREAK.sub("\n", l)
        for p in l.split("\n"):
            p = p.strip(" \t\u3000")
            if p:
                out.append(p)
    return out


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__.split("\n\n")[1])
    csv_path, root, out_text, out_list = sys.argv[1:]
    works = select(csv_path)
    used = skipped = chars = 0
    with open(out_text, "w", encoding="utf-8") as ft, open(out_list, "w", encoding="utf-8") as fl:
        fl.write("作品ID\t作品名\t副題\t著者など\t底本\t底本出版社\t入力者\t校正者\t図書カード\n")
        for wid, rs in works:
            r = rs[0]
            p = text_path(root, r["テキストファイルURL"])
            try:
                with open(p, "rb") as f:
                    raw = f.read().decode("cp932")
            except (FileNotFoundError, UnicodeDecodeError):
                skipped += 1
                continue
            paras = body(raw.replace("\r\n", "\n"))
            if not paras:
                skipped += 1
                continue
            for p in paras:
                ft.write(p)
                ft.write("\n")
                chars += len(p)
            people = "・".join(f"{x['姓']} {x['名']}".strip() + f"（{x['役割フラグ']}）" for x in rs)
            fl.write(
                "\t".join(
                    [wid, r["作品名"], r["副題"], people, r["底本名1"], r["底本出版社名1"], r["入力者"], r["校正者"], r["図書カードURL"]]
                )
                + "\n"
            )
            used += 1
    print(f"青空文庫：選んだ作品 {len(works)}・使った {used}・写しにない／読めない {skipped}・{chars} 字", file=sys.stderr)


if __name__ == "__main__":
    main()
