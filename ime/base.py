"""基礎の記録：一般の文章（Wiki-40B の日本語）から学んだ、多くの人の書き方。

あなたの記録と同じ形（読みごとの表記の回数・直前の語ごとの回数・辞書にない名詞）だが、
2 段目では弱く・回数に上限をつけて使い、あなたの記録がある所では使わない（engine.py）。

作るのは Rust の kotonami-base（scripts/build_base.sh）。ここでは読むだけ。
形式（UTF-8、タブ区切り。1 行目は "# kotonami-base 5"。1〜4 のファイルも読める）：
  u  読み  表記  分類  回数
  b  直前の語  読み  表記  分類  回数
  t  その前の内容語  直前の語（助詞）  読み  表記  分類  回数
  g  その前の内容語（空なら合計）  直前の語（助詞）  語の芯（空なら合計）  回数   （芯の組：活用形をまとめた、助詞のあとの語）
  w  読み  表記  回数        （システム辞書にない名詞）
  n  段落の数                （以下は話題：同じ読みの語ごとに、同じ段落に偶然より多く出る語の芯）
  k  語の芯  その語が出た段落の数
  c  語の芯（候補）  文脈の語の芯  両方が出た段落の数
  e  語の芯  ベクトル     （1 次元 1 バイトの符号つき整数の並びを base64 にしたもの。どの行も同じ次元）
読むときに、表記ごとの回数（読み・分類をまたいだ u の合計）と、すべての回数の合計も数える（次の語を見るときに使う）。
"""
from __future__ import annotations

import base64
import binascii
import math
import sys
from pathlib import Path

HEADER = '# kotonami-base 5'
HEADERS = (HEADER, '# kotonami-base 4', '# kotonami-base 3', '# kotonami-base 2', '# kotonami-base 1')


class BaseModel:
    """uni[読み]・bi[(直前の語, 読み)]・tri[(その前の内容語, 助詞, 読み)] は ((表記, 分類, 回数), …)、
    words[読み] は ((表記, 回数), …)。どれもファイルの順。
    keys[(その前の内容語, 助詞)] は {語の芯: 回数}（芯の組。その前の語が空なら助詞だけのあと、芯が空なら合計）。
    話題：units は段落の数、key_units[語の芯] は出た段落の数、cooc[候補][文脈の語] は両方が出た段落の数。
    freq[表記] は読み・分類をまたいだ回数、total はすべての回数の合計。
    emb[語の芯] は語のベクトル (整数の並び, 長さ)。"""

    def __init__(self) -> None:
        self.uni: dict[str, tuple] = {}
        self.bi: dict[tuple[str, str], tuple] = {}
        self.tri: dict[tuple[str, str, str], tuple] = {}
        self.words: dict[str, tuple] = {}
        self.keys: dict[tuple[str, str], dict[str, int]] = {}
        self.units = 0
        self.key_units: dict[str, int] = {}
        self.cooc: dict[str, dict[str, int]] = {}
        self.freq: dict[str, int] = {}
        self.total = 0
        self.emb: dict[str, tuple] = {}

    @staticmethod
    def count(recs: tuple, surface: str, cls: str) -> int:
        for s, c, n in recs:
            if s == surface and c == cls:
                return n
        return 0

    @staticmethod
    def count_any(recs: tuple, surface: str) -> int:
        """表記の回数（分類をまたいだ合計）。"""
        return sum(n for s, _, n in recs if s == surface)

    @staticmethod
    def emb_cos(a: tuple, b: tuple) -> float:
        """語のベクトルの近さ（cos。整数の内積を長さの積で割る）。"""
        return sum(x * y for x, y in zip(a[0], b[0])) / (a[1] * b[1])

    @classmethod
    def load(cls, path: str | Path) -> 'BaseModel':
        m = cls()
        uni: dict[str, list] = {}
        bi: dict[tuple[str, str], list] = {}
        tri: dict[tuple[str, str, str], list] = {}
        words: dict[str, list] = {}
        it = sys.intern
        with open(path, encoding='utf-8') as f:
            if f.readline().rstrip('\n') not in HEADERS:
                raise ValueError(f'{path} は基礎の記録の形式ではありません（1 行目が {HEADER} でない）')
            for no, line in enumerate(f, start=2):
                t = line.rstrip('\n').split('\t')
                if t[0] == 'u' and len(t) == 5:
                    uni.setdefault(it(t[1]), []).append((it(t[2]), it(t[3]), int(t[4])))
                elif t[0] == 'b' and len(t) == 6:
                    bi.setdefault((it(t[1]), it(t[2])), []).append((it(t[3]), it(t[4]), int(t[5])))
                elif t[0] == 't' and len(t) == 7:
                    tri.setdefault((it(t[1]), it(t[2]), it(t[3])), []).append((it(t[4]), it(t[5]), int(t[6])))
                elif t[0] == 'g' and len(t) == 5:
                    m.keys.setdefault((it(t[1]), it(t[2])), {})[it(t[3])] = int(t[4])
                elif t[0] == 'w' and len(t) == 4:
                    words.setdefault(it(t[1]), []).append((it(t[2]), int(t[3])))
                elif t[0] == 'n' and len(t) == 2:
                    m.units = int(t[1])
                elif t[0] == 'k' and len(t) == 3:
                    m.key_units[it(t[1])] = int(t[2])
                elif t[0] == 'c' and len(t) == 4:
                    m.cooc.setdefault(it(t[1]), {})[it(t[2])] = int(t[3])
                elif t[0] == 'e' and len(t) == 3:
                    try:
                        v = tuple(x - 256 if x > 127 else x for x in base64.b64decode(t[2], validate=True))
                    except binascii.Error:
                        raise ValueError(f'{path} の {no} 行目の語のベクトルが読めません') from None
                    sq = sum(x * x for x in v)
                    if not v or not sq or (m.emb and len(v) != len(next(iter(m.emb.values()))[0])):
                        raise ValueError(f'{path} の {no} 行目の語のベクトルの次元が違うか 0 です')
                    m.emb[it(t[1])] = (v, math.sqrt(sq))
                else:
                    raise ValueError(f'{path} の {no} 行目が読めません')
        m.uni = {k: tuple(v) for k, v in uni.items()}
        m.bi = {k: tuple(v) for k, v in bi.items()}
        m.tri = {k: tuple(v) for k, v in tri.items()}
        m.words = {k: tuple(v) for k, v in words.items()}
        for recs in m.uni.values():
            for s, _, n in recs:
                m.freq[s] = m.freq.get(s, 0) + n
                m.total += n
        return m
