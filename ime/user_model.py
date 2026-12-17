"""あなたの書き方を覚えるモデル。中身はすべて PC の中だけに置く。

覚えるもの
- uni   : 読みごとに、どの表記を選んだか（例：しよう → 仕様 12 回・使用 30 回）。品詞の粗い分類ごとに分ける
          （キーは (表記, 分類)。助詞の「て」を何度打っても、名詞の「手」には効かないように）
- bi    : 直前の語のあとで、その読みにどの表記を選んだか（例：「の」のあとの しよう）
- cooc  : 同じ段落に一緒に出た語の芯（話題の手がかり。例：熱帯魚 と 観賞）
- words : システム辞書にない語（固有名詞・専門用語）。自動で自分の辞書に足す
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from .analyze import Analyzer, has_kanji, sentences, word_key

BOS = '<BOS>'
NUM = '<NUM>'


def is_number(s: str) -> bool:
    return bool(s) and all(ch.isdigit() or ch in ',.，．' for ch in s)


def prev_marker(text_before: str) -> str:
    """カーソルの直前の文字から、直前の語の印を決める（数字なら <NUM>、それ以外は <BOS>）。"""
    t = text_before.rstrip(' 　')
    return NUM if t and t[-1].isdigit() else BOS


class UserModel:
    MAX_KEYS_PER_UNIT = 60

    def __init__(self) -> None:
        self.uni: dict[str, Counter] = defaultdict(Counter)
        self.bi: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.key_count: Counter = Counter()
        self.cooc: dict[str, Counter] = defaultdict(Counter)
        self.n_units = 0
        self.words: dict[str, Counter] = defaultdict(Counter)

    # ---- 学ぶ ---------------------------------------------------------
    def learn_tokens(self, toks_a, toks_c, sysdict) -> list[str]:
        """1 文ぶんの語の並びから覚える。話題の手がかり（語の芯）を返す。"""
        prev = BOS  # 文の頭・記号のあとは <BOS>、数字のあとは <NUM> を直前の語として覚える
        for t in toks_a:
            if t.reading is None:
                prev = NUM if is_number(t.surface) else BOS
                continue
            self.uni[t.reading][(t.surface, t.cls)] += 1
            self.bi[(prev, t.reading)][(t.surface, t.cls)] += 1
            prev = t.surface
        a_set = {(t.reading, t.surface) for t in toks_a}
        for t in toks_c:  # 長い単位（使用量・利用規約など）
            if t.reading and (t.reading, t.surface) not in a_set:
                self.uni[t.reading][(t.surface, t.cls)] += 1
        for t in list(toks_a) + list(toks_c):
            if (t.pos == '名詞' and t.reading and len(t.reading) >= 2 and t.key
                    and not sysdict.has(t.reading, t.surface)):
                self.words[t.reading][t.surface] += 1
        # 話題の手がかり（語の芯）を、出てきた順に重なりなく返す（集合の順は実行ごとに変わるので使わない）
        return list(dict.fromkeys(t.key for t in list(toks_a) + list(toks_c) if t.content and t.key))

    def learn_keys(self, keys) -> None:
        keys = list(dict.fromkeys(keys))[: self.MAX_KEYS_PER_UNIT]  # 段落の前から MAX_KEYS_PER_UNIT 語まで
        if not keys:
            return
        self.n_units += 1
        for a in keys:
            self.key_count[a] += 1
            ca = self.cooc[a]
            for b in keys:
                if a != b:
                    ca[b] += 1

    def learn_text(self, text: str, analyzer: Analyzer, sysdict) -> None:
        """自分の文章を読ませて覚える。段落（行）ごとに話題をまとめる。"""
        for line in text.splitlines():
            keys: list[str] = []
            for sent in sentences(line):
                keys += self.learn_tokens(analyzer.tokens(sent, 'A'),
                                          analyzer.tokens(sent, 'C'), sysdict)
            self.learn_keys(keys)

    # ---- 使う ---------------------------------------------------------
    def ppmi(self, a: str, b: str) -> float:
        """a と b が同じ段落に出やすいほど大きい（正の自己相互情報量）。1 回だけの組は割り引く。"""
        c = self.cooc.get(a, {}).get(b, 0)
        if not c:
            return 0.0
        v = math.log(c * self.n_units / (self.key_count[a] * self.key_count[b]))
        return max(0.0, v) * c / (c + 1.0)

    def user_words(self, reading: str) -> Counter:
        return self.words.get(reading, Counter())

    def surfaces(self, reading: str) -> Counter:
        """読みごとに選んだ表記の回数（品詞の分類をまとめて）。"""
        c: Counter = Counter()
        for (s, _), n in self.uni.get(reading, {}).items():
            c[s] += n
        return c

    # ---- 消す（本人がいつでも消せるように） ---------------------------
    def forget(self, surface: str) -> int:
        n = 0
        for r in list(self.words):
            n += self.words[r].pop(surface, 0)
        for table in (self.uni, self.bi):
            for k in list(table):
                if isinstance(k, tuple) and k[0] == surface:
                    del table[k]
                    continue
                for sk in [sk for sk in table[k] if sk[0] == surface]:
                    n += table[k].pop(sk)
        key = word_key(surface)  # 話題の記録（一緒に出た語）からも消す
        if key and key in self.key_count:
            del self.key_count[key]
            for other in self.cooc.pop(key, {}):
                self.cooc.get(other, {}).pop(key, None)
        return n

    # ---- 保存 ---------------------------------------------------------
    def stats(self) -> dict:
        return {
            '読みの数': len(self.uni),
            '覚えた語の延べ数': sum(sum(c.values()) for c in self.uni.values()),
            '直前の語との組': len(self.bi),
            '話題の語': len(self.key_count),
            '自分の辞書に足した語': sum(len(c) for c in self.words.values()),
        }

    def save(self, path: str) -> None:
        enc = lambda c: {f'{s}\t{cls}': n for (s, cls), n in c.items()}
        data = {
            'uni': {r: enc(c) for r, c in self.uni.items()}, 'words': self.words,
            'bi': [[k[0], k[1], enc(v)] for k, v in self.bi.items()],
            'key_count': self.key_count, 'cooc': self.cooc, 'n_units': self.n_units,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'UserModel':
        m = cls()
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        dec = lambda c: Counter({tuple(k.split('\t', 1)): n for k, n in c.items()})
        m.uni = defaultdict(Counter, {k: dec(v) for k, v in d['uni'].items()})
        m.words = defaultdict(Counter, {k: Counter(v) for k, v in d['words'].items()})
        m.bi = defaultdict(Counter, {(a, b): dec(v) for a, b, v in d['bi']})
        m.key_count = Counter(d['key_count'])
        m.cooc = defaultdict(Counter, {k: Counter(v) for k, v in d['cooc'].items()})
        m.n_units = d['n_units']
        return m


__all__ = ['UserModel', 'has_kanji']
