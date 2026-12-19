"""文章を、読み（打つときのひらがな）と表記の並びに分ける。

あなたが書いた文章から学習するときと、カーソルの前の文脈を読むときに使う。
形態素解析は SudachiPy（Apache-2.0）と SudachiDict core（Apache-2.0）。
"""
from __future__ import annotations

import re
from typing import NamedTuple, Optional

from sudachipy import Dictionary as _SudachiDictionary
from sudachipy import SplitMode

_K2H = {c: c - 0x60 for c in range(0x30A1, 0x30F7)}


def to_hira(s: str) -> str:
    return s.translate(_K2H)


_HIRA = re.compile(r'[\u3041-\u3096\u309D\u309E\u30FC]+')
_KATA = re.compile(r'[\u30A1-\u30FA\u30FC-\u30FE]+')
_JA = re.compile(r'[\u3041-\u3096\u309D\u309E\u30A1-\u30FA\u30FC-\u30FE'
                 r'\u3005\u3006\u4E00-\u9FFF\uF900-\uFAFF]+')
_HAS_KANJI_KATA = re.compile(r'[\u30A1-\u30FA\u3005\u4E00-\u9FFF\uF900-\uFAFF]')
_HAS_KANJI = re.compile(r'[\u3005\u4E00-\u9FFF\uF900-\uFAFF]')
_TRAIL_HIRA = re.compile(r'[\u3041-\u3096]+$')
_SENT_END = re.compile(r'(?<=[。！？!?\n])')

CONTENT_POS = {'名詞', '動詞', '形容詞', '形状詞', '副詞'}

# 品詞の粗い分類。SudachiDict（UniDic の品詞）と Mozc の辞書（IPAdic の品詞）で同じ名前にそろえる。
# 学習した回数はこの分類ごとに覚える（助詞の「て」を何度打っても、名詞の「手」には効かないように）
_SUDACHI_CLASS = {
    '名詞': 'N', '代名詞': 'N', '形状詞': 'N', '動詞': 'V', '形容詞': 'ADJ', '副詞': 'ADV',
    '助詞': 'P', '助動詞': 'AUX', '接尾辞': 'SUF', '接頭辞': 'PRE', '連体詞': 'ADN',
    '接続詞': 'CONJ', '感動詞': 'INTJ',
}


def sudachi_class(pos: tuple) -> str:
    return _SUDACHI_CLASS.get(pos[0], 'OTHER')


def ipadic_class(pos_name: str) -> str:
    f = pos_name.split(',')
    if f[0] in ('名詞', '動詞', '形容詞') and len(f) > 1 and f[1] == '接尾':
        return 'SUF'
    return {
        '名詞': 'N', '動詞': 'V', '形容詞': 'ADJ', '副詞': 'ADV', '助詞': 'P', '助動詞': 'AUX',
        '接頭詞': 'PRE', '連体詞': 'ADN', '接続詞': 'CONJ', '感動詞': 'INTJ',
    }.get(f[0], 'OTHER')


def word_key(surface: str) -> Optional[str]:
    """話題の手がかりにする「語の芯」。送りがなを外した漢字・カタカナの部分。

    書い・書く → 書、鑑賞 → 鑑賞、すりガラス → すりガラス。ひらがなだけの語は None。
    """
    k = _TRAIL_HIRA.sub('', surface)
    return k if k and _HAS_KANJI_KATA.search(k) else None


def skeleton(key: str) -> str:
    """語の芯から送りがな（ひらがな）を除いた骨組み。受け付 → 受付、見積も → 見積（送りがなだけが違う書き方をそろえる）。"""
    return ''.join(ch for ch in key if not _okuri(ch))


def is_kanji_or_kata(c: str) -> bool:
    """漢字かカタカナか（語の芯に入る字）。"""
    return bool(_HAS_KANJI_KATA.match(c))


def has_kanji(s: str) -> bool:
    return bool(_HAS_KANJI.search(s))


def is_hiragana(s: str) -> bool:
    return bool(_HIRA.fullmatch(s))


def _okuri(ch: str) -> bool:
    return '\u3041' <= ch <= '\u3096'


def stem(surface: str, reading: str) -> Optional[tuple[str, str]]:
    """表記の学習に使う「語の芯」とその読み。表記と読みに共通する前後のひらがなを外したもの。

    付け/つけ → (付, つ)、分からない/わからない → (分, わ)、その時/そのとき → (時, とき)、
    やり取り/やりとり → (取, と)。活用形や複合語が違っても、同じ漢字の部分は同じ芯になる。漢字がなければ None。
    """
    i = 0
    while i < len(surface) and i < len(reading) and surface[i] == reading[i] and _okuri(surface[i]):
        i += 1
    s, r = surface[i:], reading[i:]
    j = 0
    while j < len(s) and j < len(r) and s[-1 - j] == r[-1 - j] and _okuri(s[-1 - j]):
        j += 1
    s, r = s[:len(s) - j], r[:len(r) - j]
    return (s, r) if has_kanji(s) and r else None


class Token(NamedTuple):
    surface: str
    reading: Optional[str]  # 打つときのひらがな。日本語でない（英数字・記号）なら None
    pos: str
    content: bool
    key: Optional[str]
    cls: str = 'OTHER'      # 品詞の粗い分類（N・V・P…）
    lemma: str = ''         # 正規化した形（つなが → 繋ぐ、とき → 時、について の つい → つく）
    base: str = ''          # 辞書の形（書いたままの字で。つなが → つなぐ）


def typing_reading(surface: str, reading_form: str) -> Optional[str]:
    if _HIRA.fullmatch(surface):
        return surface
    if _KATA.fullmatch(surface):
        return to_hira(surface)
    if _JA.fullmatch(surface):
        r = to_hira(reading_form)
        # Sudachi は「言う」を発音どおり「ユウ」と読む。打つときは「いう」。
        if surface.startswith('言') and r.startswith('ゆ'):
            r = 'い' + r[1:]
        return r if _HIRA.fullmatch(r) else None
    return None


def sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_END.split(text):
        s = s.strip()
        while len(s.encode('utf-8')) > 40000:  # Sudachi の上限（49149 バイト）より短く
            cut = s.rfind('、', 0, 10000)
            cut = cut + 1 if cut > 0 else 10000
            out.append(s[:cut])
            s = s[cut:]
        if s:
            out.append(s)
    return out


class Analyzer:
    def __init__(self) -> None:
        d = _SudachiDictionary(dict='core')
        self._a = d.tokenizer(mode=SplitMode.A)
        self._c = d.tokenizer(mode=SplitMode.C)

    def tokens(self, sentence: str, mode: str = 'A') -> list[Token]:
        tk = self._a if mode == 'A' else self._c
        out = []
        for m in tk.tokenize(sentence):
            s = m.surface()
            pos_full = m.part_of_speech()
            pos = pos_full[0]
            r = typing_reading(s, m.reading_form())
            out.append(Token(s, r, pos, pos in CONTENT_POS and r is not None, word_key(s),
                             sudachi_class(pos_full), m.normalized_form(), m.dictionary_form()))
        return out
