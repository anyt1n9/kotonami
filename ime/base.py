"""基礎の記録：一般の文章（Wiki-40B の日本語）から学んだ、多くの人の書き方。

あなたの記録と同じ形（読みごとの表記の回数・直前の語ごとの回数・辞書にない名詞）だが、
2 段目では弱く・回数に上限をつけて使い、あなたの記録がある所では使わない（engine.py）。

作るのは Rust の kotonami-base（scripts/build_base.sh）。ここでは読むだけ。
形式（UTF-8、タブ区切り。1 行目は "# kotonami-base 1"）：
  u  読み  表記  分類  回数
  b  直前の語  読み  表記  分類  回数
  w  読み  表記  回数        （システム辞書にない名詞）
"""
from __future__ import annotations

import sys
from pathlib import Path

HEADER = '# kotonami-base 1'


class BaseModel:
    """uni[読み]・bi[(直前の語, 読み)] は ((表記, 分類, 回数), …)、words[読み] は ((表記, 回数), …)。どれもファイルの順。"""

    def __init__(self) -> None:
        self.uni: dict[str, tuple] = {}
        self.bi: dict[tuple[str, str], tuple] = {}
        self.words: dict[str, tuple] = {}

    @staticmethod
    def count(recs: tuple, surface: str, cls: str) -> int:
        for s, c, n in recs:
            if s == surface and c == cls:
                return n
        return 0

    @classmethod
    def load(cls, path: str | Path) -> 'BaseModel':
        m = cls()
        uni: dict[str, list] = {}
        bi: dict[tuple[str, str], list] = {}
        words: dict[str, list] = {}
        it = sys.intern
        with open(path, encoding='utf-8') as f:
            if f.readline().rstrip('\n') != HEADER:
                raise ValueError(f'{path} は基礎の記録の形式ではありません（1 行目が {HEADER} でない）')
            for no, line in enumerate(f, start=2):
                t = line.rstrip('\n').split('\t')
                if t[0] == 'u' and len(t) == 5:
                    uni.setdefault(it(t[1]), []).append((it(t[2]), it(t[3]), int(t[4])))
                elif t[0] == 'b' and len(t) == 6:
                    bi.setdefault((it(t[1]), it(t[2])), []).append((it(t[3]), it(t[4]), int(t[5])))
                elif t[0] == 'w' and len(t) == 4:
                    words.setdefault(it(t[1]), []).append((it(t[2]), int(t[3])))
                else:
                    raise ValueError(f'{path} の {no} 行目が読めません')
        m.uni = {k: tuple(v) for k, v in uni.items()}
        m.bi = {k: tuple(v) for k, v in bi.items()}
        m.words = {k: tuple(v) for k, v in words.items()}
        return m
