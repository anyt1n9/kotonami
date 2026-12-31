"""あなたの書き方を覚えるモデル。中身はすべて PC の中だけに置く。

覚えるもの
- uni   : 読みごとに、どの表記を選んだか（例：しよう → 仕様 12 回・使用 30 回）。品詞の粗い分類ごとに分ける
          （キーは (表記, 分類)。助詞の「て」を何度打っても、名詞の「手」には効かないように）
- bi    : 直前の語のあとで、その読みにどの表記を選んだか（例：「の」のあとの しよう）
- cooc  : 同じ段落に一緒に出た語の芯（話題の手がかり。例：熱帯魚 と 観賞）
- words : システム辞書にない語（固有名詞・専門用語）。自動で自分の辞書に足す
- notation : 語の芯（漢字の部分とその読み）ごとに、かなと漢字のどちらで書いたか（例：繋（つな）→ かな 6 回）。
          活用形・複合語をまたいで効く（「つなぐ」「つないで」と書いていれば「つながない」もかなに）。
          かなで書いた語の漢字は、形態素解析の正規化した形から知る（「について」の「つい」は「つく」で、付く とは分ける）
- kana  : 読みごとに、ひらがなで書いた語が「漢字のない語」（助詞の「か」・について の「つい」）だったか、
          「漢字のある語をかなで書いたもの」だったか（表記の学習で、ひらがなの候補のどれだけを漢字の語の分と見るかに使う）
- docs  : 文書ごとの記録（上と同じものを文書ごとに。上の記録は、その合計）。文書に分けて学んだときだけ持つ。
          変換のときは、いまの文脈がそれぞれの文書の話題にどれだけ近いかで、文書ごとの記録の重みを変える。
          打ちながら学んだものは「打った文章」という 1 つの文書に入れる
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from .analyze import Analyzer, has_kanji, is_hiragana, sentences, stem, word_key

BOS = '<BOS>'
NUM = '<NUM>'
# 文の途中（直前が語・閉じ括弧・英字など）。記録を引くときは <BOS> と同じに扱い、文の頭でだけ効かせることには使わない
MID = '<MID>'
# 読点のあと。<MID> と同じに扱うが、接尾語が来ないことだけは文の頭と同じ（英字のあとには Python製 のように接尾語が来られる）
CMA = '<CMA>'
COMMAS = '、，,'  # 読点（このあとの印が <CMA>）
TYPED_DOC = '打った文章'  # 打ちながら学んだものを入れる文書の名前（2 つ目からは「打った文章 2」のように番号をつける）
TYPED_NEW = 'new'  # route_typed：新しい「打った文章」を作る
EARLIER_DOC = '前の記録'  # 文書を分ける前に学んでいたものを入れる文書の名前
def is_typed_doc(name: str) -> bool:
    """打ちながら学んだものを入れる文書の名前か（user_model.rs の is_typed_doc と同じ）。"""
    if name == TYPED_DOC:
        return True
    n = name[len(TYPED_DOC) + 1:] if name.startswith(TYPED_DOC + ' ') else ''
    return n.isascii() and n.isdigit()


# このあとが文の頭になる文字（改行・文の終わり・開き括弧）
STARTS_AFTER = '。．.！？!?「『（(【［[〈《〔｛{“‘'


def is_number(s: str) -> bool:
    return bool(s) and all(ch.isdigit() or ch in ',.，．' for ch in s)


def prev_marker(text_before: str) -> str:
    """カーソルの直前の文字から、直前の語の印を決める
    （何もない・改行・文の終わり・開き括弧なら <BOS>、数字なら <NUM>、読点なら <CMA>、それ以外は <MID>）。"""
    t = text_before.rstrip(' 　')
    if not t:
        return BOS
    if t[-1].isdigit():
        return NUM
    if t[-1].isspace() or t[-1] in STARTS_AFTER:
        return BOS
    return CMA if t[-1] in COMMAS else MID


def notation_of(t):
    """表記の記録に使う、(語の芯, その読み, かなで書いたか)。
    漢字で書いた語は表記から（付け → 付・つ）、かなで書いた語は正規化した形から（つなが → 繋ぐ・つなぐ → 繋・つな）。"""
    r = t.reading
    if r is None:
        return None
    if has_kanji(t.surface):
        k = stem(t.surface, r)
        return (k[0], k[1], False) if k else None
    if is_hiragana(t.surface) and has_kanji(t.lemma) and is_hiragana(t.base):
        k = stem(t.lemma, t.base)
        return (k[0], k[1], True) if k else None
    return None


class UserModel:
    MAX_KEYS_PER_UNIT = 60

    def __init__(self) -> None:
        self.uni: dict[str, Counter] = defaultdict(Counter)
        self.bi: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.key_count: Counter = Counter()
        self.cooc: dict[str, Counter] = defaultdict(Counter)
        self.n_units = 0
        self.words: dict[str, Counter] = defaultdict(Counter)
        self.notation: dict[tuple[str, str], list] = {}  # (語の芯, 読み) → [かなで書いた回数, 漢字で書いた回数]
        self.kana: dict[str, list] = {}  # 読み → [漢字のない語の回数, 漢字のある語をかなで書いた回数]
        self.docs: list[tuple[str, UserModel]] = []  # (文書の名前, その文書の記録)。空なら文書を分けない
        self._cur: int | None = None  # いま学んでいる文書（start_doc から end_doc まで。なければ「打った文章」）
        self._typed: int | None = None  # 打ちながら学ぶものを入れる「打った文章」（route_typed で選んだもの）

    # ---- 学ぶ ---------------------------------------------------------
    def learn_tokens(self, toks_a, toks_c, sysdict) -> list[str]:
        """1 文ぶんの語の並びから覚える（文書に分けていれば、いま学んでいる文書の記録にも）。話題の手がかり（語の芯）を返す。"""
        d = self._doc_index()
        if d is not None:
            self.docs[d][1]._learn_tokens_here(toks_a, toks_c, sysdict)
        return self._learn_tokens_here(toks_a, toks_c, sysdict)

    def _learn_tokens_here(self, toks_a, toks_c, sysdict) -> list[str]:
        prev = BOS  # 文の頭・記号のあとは <BOS>、数字のあとは <NUM> を直前の語として覚える
        for t in toks_a:
            if t.reading is None:
                prev = NUM if is_number(t.surface) else BOS
                continue
            self.uni[t.reading][(t.surface, t.cls)] += 1
            nt = notation_of(t)
            if is_hiragana(t.surface):
                self.kana.setdefault(t.reading, [0, 0])[1 if nt and nt[2] else 0] += 1
            if nt:
                self.notation.setdefault((nt[0], nt[1]), [0, 0])[0 if nt[2] else 1] += 1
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
        """1 段落の話題の手がかり（語の芯）を覚える（文書に分けていれば、いま学んでいる文書の記録にも）。"""
        d = self._doc_index()
        if d is not None:
            self.docs[d][1]._learn_keys_here(keys)
        self._learn_keys_here(keys)

    def _learn_keys_here(self, keys) -> None:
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

    def start_doc(self, name: str) -> None:
        """新しい文書を学び始める（end_doc までに学んだものを、この文書の記録にする）。
        まだ文書を分けていなくて、学んだものがあれば、それを先に「前の記録」という文書にする。"""
        if not self.docs and not self._is_blank():
            self.docs.append((EARLIER_DOC, self._as_part()))
        self.docs.append((name, UserModel()))
        self._cur = len(self.docs) - 1

    def end_doc(self) -> None:
        """文書を学び終える。何も学ばなかった文書は捨てる。このあと学ぶものは「打った文章」に入る。"""
        d, self._cur = self._cur, None
        if d is not None and self.docs[d][1]._is_blank():
            del self.docs[d]
            t = self._typed
            if t is not None:
                self._typed = None if t == d else (t - 1 if t > d else t)

    def typed_docs(self) -> list[int]:
        """「打った文章」の番号（docs の中の位置）。"""
        return [i for i, (name, _) in enumerate(self.docs) if is_typed_doc(name)]

    def route_typed(self, to) -> None:
        """このあと打ちながら学ぶものを入れる「打った文章」を決める（Converter.route_typed で選ぶ）。
        TYPED_NEW なら新しい「打った文章」を作る（まだ文書を分けていなくて、学んだものがあれば、それは「前の記録」にする）。"""
        if to != TYPED_NEW:
            self._typed = to
            return
        if not self.docs and not self._is_blank():
            self.docs.append((EARLIER_DOC, self._as_part()))
        k = len(self.typed_docs())
        self.docs.append((TYPED_DOC if k == 0 else f'{TYPED_DOC} {k + 1}', UserModel()))
        self._typed = len(self.docs) - 1

    def _is_blank(self) -> bool:
        return self.n_units == 0 and not self.uni and not self.bi and not self.words and not self.notation

    def _as_part(self) -> 'UserModel':
        m = UserModel.from_dict(self.to_dict(docs=False))
        return m

    def _doc_index(self) -> int | None:
        if not self.docs:
            return None
        if self._cur is not None:
            return self._cur
        t = self._typed
        if t is not None and t < len(self.docs) and is_typed_doc(self.docs[t][0]):
            return t
        for i, (name, _) in enumerate(self.docs):
            if name == TYPED_DOC:
                return i
        self.docs.append((TYPED_DOC, UserModel()))
        return len(self.docs) - 1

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
        """表記を忘れる。消した回数を返す。

        表記の記録（語の芯）は、芯がその表記の中にあるものを丸ごと消す（付け を忘れると 付（つ）の記録も消える）。
        """
        n = 0
        for k in [k for k in self.notation if k[0] in surface]:
            n += sum(self.notation.pop(k))
        if is_hiragana(surface):
            self.kana.pop(surface, None)
        for r in list(self.words):
            n += self.words[r].pop(surface, 0)
        for table in (self.uni, self.bi):
            for k in list(table):
                if isinstance(k, tuple) and k[0] == surface:
                    del table[k]
                    continue
                for sk in [sk for sk in table[k] if sk[0] == surface]:
                    n += table[k].pop(sk)
        for _, part in self.docs:
            part.forget(surface)
        key = word_key(surface)  # 話題の記録（一緒に出た語）からも消す
        if key and key in self.key_count:
            del self.key_count[key]
            for other in self.cooc.pop(key, {}):
                self.cooc.get(other, {}).pop(key, None)
        return n

    # ---- 保存 ---------------------------------------------------------
    def stats(self) -> dict:
        st = {
            '読みの数': len(self.uni),
            '覚えた語の延べ数': sum(sum(c.values()) for c in self.uni.values()),
            '直前の語との組': len(self.bi),
            '話題の語': len(self.key_count),
            '自分の辞書に足した語': sum(len(c) for c in self.words.values()),
            '表記を覚えた語の芯': len(self.notation),
        }
        if self.docs:
            st['文書の数'] = len(self.docs)
        return st

    def to_dict(self, docs: bool = True) -> dict:
        enc = lambda c: {f'{s}\t{cls}': n for (s, cls), n in c.items()}
        data = {
            'uni': {r: enc(c) for r, c in self.uni.items()}, 'words': self.words,
            'bi': [[k[0], k[1], enc(v)] for k, v in self.bi.items()],
            'key_count': self.key_count, 'cooc': self.cooc, 'n_units': self.n_units,
            'notation': [[k[0], k[1], v[0], v[1]] for k, v in self.notation.items()],
            'kana': [[r, v[0], v[1]] for r, v in self.kana.items()],
        }
        if docs and self.docs:  # 文書ごとの記録（文書を分けていなければ書かない）
            data['docs'] = [{'name': name, 'model': m.to_dict()} for name, m in self.docs]
        return data

    def save(self, path: str) -> None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'UserModel':
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, d: dict) -> 'UserModel':
        m = cls()
        dec = lambda c: Counter({tuple(k.split('\t', 1)): n for k, n in c.items()})
        m.uni = defaultdict(Counter, {k: dec(v) for k, v in d['uni'].items()})
        m.words = defaultdict(Counter, {k: Counter(v) for k, v in d['words'].items()})
        m.bi = defaultdict(Counter, {(a, b): dec(v) for a, b, v in d['bi']})
        m.key_count = Counter(d['key_count'])
        m.cooc = defaultdict(Counter, {k: Counter(v) for k, v in d['cooc'].items()})
        m.n_units = d['n_units']
        m.notation = {(k, r): [a, b] for k, r, a, b in d.get('notation', [])}  # 前の版の記録にはない
        m.kana = {r: [a, b] for r, a, b in d.get('kana', [])}
        m.docs = [(x['name'], cls.from_dict(x['model'])) for x in d.get('docs', [])]  # 前の版の記録にはない
        return m


__all__ = ['UserModel', 'has_kanji']
