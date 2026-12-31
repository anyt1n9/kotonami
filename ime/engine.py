"""かな漢字変換のエンジン（試作）。2 段階で変換し、最後に文全体を選び直す。

1 段目：区切り方を決める
  読みのすべての区切り方と表記を並べた網（ラティス）を作り、語のコスト（辞書）＋つながりのコスト
  （品詞どうし）が最小の道を選ぶ（ビタビ法）。ここではあなたの記録は「辞書にない語」と
  「あなたがひらがなで書く語」を足すことと、よく使う内容語を少し上げることにだけ使う。
  基礎の記録からは、一般の文章でよく続く語の組（内容語どうし・内容語＋助詞＋内容語）を少し上げる
  （辞書の 1 語「古そう」より「雨が 降る｜そう」。_SegLm）。
2 段目：区切った語ごとに候補を並べ直す
  前後の語とのつながりを含めたコストから、その位置での候補の確率 P0 を出し、
  基礎の記録（一般の文章から学んだもの。弱く・回数に上限をつけて）、あなたの記録の順に更新する。
  - 基礎（base）      : 読みごとの表記・直前の語ごとの表記（直前が助詞なら、その前の内容語との組も）を、
                        多くの人の書き方で少しだけ直す。あなたの記録がある所では使わない。辞書にない名詞（省電力など）も足す
  - 表記（notation）  : 同じ語をかなと漢字のどちらで書いてきたか（語の芯ごと。活用形・複合語をまたいで効く）
  - 個人の頻度（uni） : 読みごとに、あなたが選んできた表記（ベイズの更新。記録が少ないうちは辞書寄り）
  - 直前の語（bi）    : 「傘を」のあとの「さす」は「差す」、のように並びで選ぶ
  - 話題（topic）     : 文脈の語 1 つ 1 つについて、あなたの過去の文章でその候補と同じ段落に
                        「偶然より出やすいか・出にくいか」を足し合わせる（単純ベイズ。記録の少ない候補は中立に）
  - 文脈（基礎の話題）: 同じことを一般の文章で（熱帯魚の話なら 観賞、映画の話なら 鑑賞）。はじめて書く話題でも効く
  - 次の語（基礎）    : 候補のあとに次の区切りの語が一般の文章で出やすいか（奥 場所 より 置く 場所、医師 を より 意思 を 伝える）
  - 文書内の繰り返し（cache）: いま書いている文書にもう出た語を上げる
最後に：区切りごとの上位の候補の組み合わせから、文字の言語モデル（charlm.py）で文として自然なものを選び、
  各区切りの 1 位にする（_choose_sentence。1 位から変えるほど引く）。1 段目のいちばんの道の近くの別の区切り方でも
  同じように選び、辞書のコストの差を引いて比べる（区切り方の選び直し。resel_alts）。

区切り方まで学習で動かすと、辞書のコストは品詞ごとに基準が違う（助詞・接尾語はコスト 0 など）ため、
1 回使っただけの短い語が区切り方ごと変えてしまう（試作の 1 回目で「配置」→「は位置」・「起動」→「黄同」）。
Mozc も、学習で区切りではなく候補の順番を変える作りにしている。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .analyze import Analyzer, has_kanji, is_kanji_or_kata, sentences, skeleton, stem, word_key
from .base import BaseModel
from .charlm import BOS as LM_BOS, EOS as LM_EOS, CharLm
from .dictionary import SystemDictionary
from .user_model import BOS, CMA, MID, NUM, TYPED_NEW, UserModel

CONTENT_CLASSES = {'N', 'V', 'ADJ', 'ADV'}
LN_10 = math.log(10)


@dataclass
class Params:
    """既定の値は、自分の技術文書の一部で学習し、残りで確かめて 1 つずつ合わせたもの（tune.py・DESIGN.md）。
    基礎の記録と文脈にかかわる強さは、基礎を数えるのに使っていない一般の文章で合わせ直した（kotonami-tune --base-params。2026-12-25）。"""
    temp: float = 500.0        # コストと確率の換算（コスト = -temp × log 確率）
    alpha: float = 8.0         # 個人の頻度：辞書をどれだけ信じるか（大きいほど辞書寄り）
    beta: float = 0.5          # 直前の語：同上
    gamma: float = 8.0         # 表記（かなか漢字か）：同上
    kana_eps: float = 1.0      # 表記：その読みでひらがなの語を書いた記録が少ないとき、ひらがなの候補を「漢字の語をかなで書いたもの」と見る強さ
    w_topic: float = 1.0       # 話題の強さ（文脈との関連の対数比に掛ける）
    mu: float = 1.0            # 話題：記録の少ない候補を中立に寄せる強さ
    w_cache: float = 1500.0    # 文書内の繰り返しの強さ
    lattice_limit: int = 60    # 1 つの読みで網に入れる候補の数（あなたが使った表記は必ず入れる）
    user_word_cost: int = 5000  # 自分の辞書に足した語のコスト
    context_chars: int = 300   # 文脈として読む、カーソルの前の文字数
    seg_w: float = 300.0       # 1 段目：よく使う内容語を上げる強さ（× log(1+回数)）
    seg_cap: float = 1500.0    # 1 段目：上げる幅の上限
    seg_span: bool = True      # 1 段目：よく使う読みの内容語の候補を、表記によらず同じだけ上げる（回数はその読みの内容語の合計）
    seg_base: float = 1.4      # 1 段目：一般の文章でよく続く語の組の対数比を、区切り方に効かせる強さ。0 なら使わない
    seg_tri: float = 1.0       # 1 段目の組：助詞をはさんだ組（その前の語・助詞・今の語）に掛ける重み
    seg_kappa: float = 50.0    # 1 段目の組：回数の少ない語を中立に寄せる強さ
    seg_disc: float = 7.0      # 1 段目の組：組の回数から引く数（引いて残らなければ使わない）
    seg_base_cap: float = 3.0  # 1 段目の組：対数比の上限（下限はその負）
    seg_start: float = 2000.0  # 1 段目：文の頭で、最初の語が助詞・助動詞の道に足すコスト（の｜どの痛み → 喉の痛み）
    start_suf_noun: bool = True  # 2 段目：文の頭の 1 つ目の区切りでは、接尾語の項目の候補を名詞として数える（さ が大きい → 差が大きい）
    comma_suf_noun: bool = True  # start_suf_noun を、読点のあと（直前の語の印が <CMA>）でも使う
    num_ctr: int = 1000        # 数のすぐあとに助数詞が続くつながりのコストから引く数（1 段目と 2 段目の候補のコスト）。0 なら使わない
    num_pin: float = 10000.0   # 2 段目：次の区切りが助数詞になれるとき、数の候補の値から引く数（_lift_numbers）。0 なら使わない
    gate_w: float = 4.0        # 話題の近さ：文脈があなたの記録に近いほど学習を強く効かせる（ロジスティック関数の傾き）。0 なら使わない
    gate_mid: float = -0.5     # 話題の近さ：強さが半分になる近さ
    gate_mu: float = 50.0      # 話題の近さ：あなたの記録での語の出やすさを、一般の文章の出やすさに寄せる強さ
    gate_base: float = 0.5     # 話題の近さ：強さがこれより小さければ、あなたの記録がある所でも基礎の記録を使う
    gate_style: bool = False   # 話題の近さを、表記（かなか漢字か）の記録にも掛ける
    docs: bool = True          # 文書ごとの記録（2 つ以上の文書から学んだとき）を、文書ごとの話題の近さで重みづけて使う
    gate_doc_mu: float = 15.0  # 文書ごとの話題の近さ：文書の P(語) を、一般の文章（か学んだもの全体）の P(語) にどれだけ寄せるか
    gate_doc_base: bool = True  # 文書ごとの話題の近さ：文書の P(語) を、学んだもの全体ではなく一般の文章の P(語) に寄せる
    typed_split: bool = True   # 打ちながら学ぶものを、話題ごとの「打った文章」に振り分ける（Converter.route_typed）
    typed_new: float = 0.5     # 振り分け：いちばん近い「打った文章」の近さがこれより小さければ、新しい「打った文章」を作る
    typed_max: int = 8         # 振り分け：「打った文章」をいくつまで作るか
    typed_mu: float = 20.0     # 振り分け：「打った文章」の P(語) を一般の文章の P(語) に寄せる強さ
    margin: float = 4200.0     # 2 段目で学習を効かせる候補：その位置のコストが最良から margin 以内のものだけ
    base_alpha: float = 200.0  # 基礎の頻度：辞書をどれだけ信じるか（あなたの記録より大きく＝弱く）
    base_beta: float = 50.0    # 基礎の直前の語：同上
    base_cap: float = 28.0     # 基礎の頻度：回数の合計をここまでに縮めて数える（何万回出た語でも効き目に上限）
    base_cap_bi: float = 40.0  # 基礎の直前の語：同上
    base_word_cost: float = 9000.0  # 基礎の辞書にない名詞のコスト（から base_word_w × log 回数 を引く）
    base_word_w: float = 350.0
    base_tri: float = 50.0     # 基礎：直前の語が助詞のとき、その前の内容語と助詞のあとの頻度について、base_beta と同じ
    base_cap_tri: float = 40.0  # 同上の回数の上限
    w_base_topic: float = 1.0  # 基礎の話題（一般の文章で、文脈の語が候補と同じ段落に偶然より出やすいか）の強さ。0 なら使わない
    base_topic_cap: float = 5.0  # 基礎の話題：1 語の対数比の上限（まれな語どうしの組が強く効きすぎないように）
    # 語のベクトルの近さ（文脈の語と、同じ段落によく一緒に出る語に近い候補を上げる。基礎の記録の e の行）の強さ。0 なら使わない。
    # 使うのは、漢字を含む 2 字以上の語の芯の候補が 2 つ以上ベクトルを持ち、いちばん確かな候補もベクトルを持つときだけ
    w_emb: float = 5.0
    w_next: float = 0.7        # 次の語：一般の文章で、候補のあとに次の区切りの語が出やすいか（対数比）の強さ。0 なら使わない
    next_kappa: float = 50.0   # 次の語：回数の少ない候補を中立に寄せる強さ
    next_cap: float = 3.0      # 次の語：対数比の上限（下限はその負）
    next_func: float = 0.2     # 次の語が助詞・助動詞などの機能語のとき、その語との組に掛ける重み（その次の語との組には掛けない）
    w_key: float = 0.5         # 芯の組：その前の内容語と「を」のあとに、候補の語の芯が出やすいか（「を」だけのあとと比べた対数比）の強さ
    key_kappa: float = 50.0    # 芯の組：回数の少ない組を中立に寄せる強さ
    key_cap: float = 3.0       # 芯の組：対数比の上限（下限はその負）
    w_key_next: float = 0.3    # 次の語の芯の組：次の区切りが「を」とその次の内容語のとき、候補のあとの「を」のあとにその語の芯が出やすいか（かんそう を 書く → 感想）
    lm_w: float = 0.8          # 文全体の選び直し：文字の言語モデル（charlm）の確率（自然対数）に掛ける強さ。0 なら選び直さない
    lm_char: float = 0.0       # 文全体の選び直し：1 文字ごとに足す分（正なら長い表記、負なら短い表記を好む）
    lm_change: float = 3.0     # 文全体の選び直し：区切りの 1 位から変えるごとに引く分（分野の語を一般の語に変えすぎないように）
    lm_user: float = 4.0       # 文全体の選び直し：区切りの 1 位があなたの記録にある書き方なら、変えるときにさらに引く分
    lm_cands: int = 5          # 文全体の選び直し：区切りごとに見る候補の数
    lm_beam: int = 12          # 文全体の選び直し：区切りを 1 つ進めるごとに残す組み合わせの数
    # 区切り方の選び直し：1 段目のいちばんの道の区切りを 1 つずつ使えなくした別の道（別の区切り方）のうち、コストの差が
    # resel_margin までのものを、差の小さい順に resel_alts 個見る。それぞれで候補を並べて文全体を選び、その値から
    # コストの差 / temp × resel_w と、いちばんの文のあなたの記録にある書き方の区切りを失うごとに resel_user（話題の近さを掛ける）を
    # 引いて、いちばんの区切り方の文と比べる（engine.rs の convert）。resel_alts が 0 なら選び直さない
    resel_alts: int = 4
    resel_margin: float = 3000.0
    resel_w: float = 1.0
    resel_user: float = 2.0
    # zenz（文全体の候補の上位に、小さな言語モデルで点をつける）は Rust 版とブラウザ版だけ（engine/src/zenz.rs）。
    # 同じ強さの JSON を読めるように名前だけ置く。Python の試作では使わない（Rust 版の --no-zenz と同じ結果になる）
    zenz_w: float = 2.0
    zenz_cands: int = 5
    zenz_min: int = 8
    zenz_ctx: int = 20
    zenz_gen: int = 4
    zenz_gen_take: int = 1
    zenz_gen_change: float = 5.0
    zenz_gen_user: float = 4.0
    conv_gpt_w: float = 1.0
    conv_gpt_ctx: int = 100
    # 次の語の予測（左の文章と、h のような打ちかけのローマ字からも出す。engine/src/engine/predict.rs）も Rust 版と
    # ブラウザ版だけ。同じく名前だけ置く（Python の試作の predict は、Rust 版の predict と同じ、前からの予測変換）
    pred_lm_w: float = 1.0
    pred_cost_w: float = 0.25
    pred_conn_w: float = 0.5
    pred_freq_w: float = 0.0
    pred_len_w: float = 0.5
    pred_user_w: float = 1.0
    pred_max_extra: int = 8
    pred_gpt_w: float = 1.0
    pred_gpt_lm: float = 0.0
    pred_gpt_cands: int = 20
    pred_gpt_ctx: int = 0
    pred_gpt_step: int = 128
    pred_split: float = 1.0
    use_user: bool = True
    use_context: bool = True
    use_base: bool = True
    use_lm: bool = True
    use_zenz: bool = True


@dataclass
class Context:
    """カーソルの前の文章から取り出した、話題の手がかり（語の芯 → 近さの重み）。"""
    weights: dict = field(default_factory=dict)

    @classmethod
    def from_text(cls, text: str, analyzer: Analyzer, max_chars: int = 300) -> 'Context':
        text = text[-max_chars:]
        weights: dict[str, float] = {}
        pos = 0
        n = len(text)
        for sent in sentences(text):
            idx = text.find(sent, pos)
            pos = idx + len(sent) if idx >= 0 else pos
            for t in analyzer.tokens(sent, 'A') + analyzer.tokens(sent, 'C'):
                if t.content and t.key:
                    w = 1.0 / (1.0 + max(0, n - pos) / 100.0)
                    weights[t.key] = max(weights.get(t.key, 0.0), w)
        return cls(weights)


@dataclass
class Candidate:
    surface: str
    score: float
    rid: int = 0
    why: str = ''   # 何で上がったか（「頻度」「直前の語」「話題」「繰り返し」）
    cls: str = ''   # 品詞の粗い分類（辞書の左 ID から）


@dataclass
class Segment:
    reading: str
    surface: str
    candidates: list = field(default_factory=list)


def weighted_gate(items) -> tuple[float, float]:
    """重みづけた記録 [Σ g 回数, Σ g² 回数, 回数] をまとめて (近さ h, 回数 n) にする（engine.rs の weighted_gate）。
    h = Σ g² 回数 / Σ g 回数、n = Σ g 回数 / h。文書が 1 つ（近さ g）なら h = g、n = 回数。"""
    e1, e2 = [], []
    for v in items:
        e1.append(v[0])
        e2.append(v[1])
    s1, s2 = sum(e1), sum(e2)
    if s1 <= 0:
        return (0.0, 0.0)
    h = s2 / s1
    return (h, s1 / h)


class _Scorer:
    """1 回の変換のあいだの、読みごとの候補と話題の計算を覚えておく。"""

    def __init__(self, conv: 'Converter', ctx: Optional[Context]) -> None:
        self.c = conv
        self.p = conv.params
        self.user = conv.user if self.p.use_user else None
        self.base = conv.base if self.p.use_base else None
        # 文脈は、あなたの記録か基礎の話題があるときに使う
        base_topic = bool(self.p.w_base_topic) and self.base is not None and self.base.units > 0
        self.ctx = ctx if (ctx and self.p.use_context and (conv.user or base_topic)) else None
        self.local: list[str] = []  # 同じ読みの中のほかの区切りの語の芯（話題だけに使う）
        self.no_suf = False  # 接尾語が来ない所（文の頭・読点のあと）から変換しているか（1 つ目の区切りの接尾語の項目を、名詞として数える）
        # 次の区切り（1 回目に選んだ表記）：(読み, 表記, 分類)。その次の区切りの (読み, 表記) も（次が助詞のときに使う）
        self.next: Optional[tuple] = None
        self.next2: Optional[tuple] = None
        self._topic: dict[str, float] = {}
        self._base_topic: dict[str, float] = {}
        self._emb: dict[str, Optional[float]] = {}
        self._ents: dict[str, list] = {}
        self._gate: Optional[float] = None
        self._gates: Optional[list[float]] = None   # 文書ごとの話題の近さ
        self._rel: Optional[list[float]] = None     # 文書ごとの、いちばん近い文書と比べた近さ
        self._uni_w: dict = {}
        self._bi_w: dict = {}

    def gate(self) -> float:
        """話題の近さから決める学習の強さ（0〜1。engine.rs の gate）。文脈の語の芯ごとの log( P_あなた(語) / P_一般(語) ) を
        近さの重みで平均したもの F を、1 / (1 + exp(-gate_w (F - gate_mid))) にする。"""
        if self._gate is None:
            self._gate = self._compute_gate()
        return self._gate

    def _compute_gate(self) -> float:
        u = self.user
        return 1.0 if u is None else self._gate_of(u.key_count, u.n_units, None)

    def _gate_of(self, key_count, n_units: int, parent) -> float:
        """語の芯ごとの段落の数 key_count（段落の数 n_units）の記録に、いまの文脈がどれだけ近いか。
        parent (key_count, n_units) があれば、P(語) を基礎ではなく parent の P(語)（それ自身は基礎に寄せたもの）に寄せる。"""
        return self._gate_with(key_count, n_units, parent, self.p.gate_doc_mu if parent else self.p.gate_mu)

    def _gate_with(self, key_count, n_units: int, parent, mu: float) -> float:
        """_gate_of の本体。mu は、記録の P(語) を寄せる強さ。"""
        p, ctx, b = self.p, self.ctx, self.base
        if ctx is None or b is None:
            return 1.0
        n_top = parent[1] if parent else n_units
        if not p.gate_w or not n_top or not b.units or not ctx.weights:
            return 1.0
        nu, nb = float(n_units), float(b.units)
        sw = sl = 0.0
        for k, w in ctx.weights.items():
            pb = (b.key_units.get(k, 0) + 0.5) / (nb + 1.0)
            prior = (parent[0].get(k, 0) + p.gate_mu * pb) / (parent[1] + p.gate_mu) if parent else pb
            cu = float(key_count.get(k, 0))
            pu = (cu + mu * prior) / (nu + mu)
            sl += w * math.log(pu / pb)
            sw += w
        f = sl / sw
        return 1.0 / (1.0 + math.exp(-p.gate_w * (f - p.gate_mid)))

    # ---- 文書ごとの記録（engine.rs の Scorer と同じ） ------------------
    def multi(self) -> bool:
        """あなたの記録が 2 つ以上の文書に分かれているか。"""
        return self.p.docs and self.user is not None and len(self.user.docs) >= 2

    def doc_gates(self) -> list[float]:
        """文書ごとの話題の近さ（文書の P(語) は、一般の文章の P(語) に寄せる。gate_doc_base でなければ、学んだもの全体の
        P(語) に寄せる）。"""
        if self._gates is None:
            u = self.c.user
            if u is None:
                self._gates = []
            elif self.p.gate_doc_base:
                self._gates = [self._gate_with(m.key_count, m.n_units, None, self.p.gate_doc_mu) for _, m in u.docs]
            else:
                self._gates = [self._gate_of(m.key_count, m.n_units, (u.key_count, u.n_units)) for _, m in u.docs]
        return self._gates

    def rel_gates(self) -> Optional[list[float]]:
        """文書ごとの、いちばん近い文書と比べた近さ：1 − (いちばん大きい g − その文書の g)。表記と話題の記録に使う。"""
        u = self.c.user
        if not (self.p.docs and u is not None and len(u.docs) >= 2):
            return None
        if self._rel is None:
            g = self.doc_gates()
            top = 0.0
            for x in g:
                top = max(top, x)
            self._rel = [1.0 - (top - x) for x in g]
        return self._rel

    def _weigh(self, total, pick) -> Optional[dict]:
        """文書ごとの近さ g で重みづけた記録：(表記, 分類) → [Σ g 回数, Σ g² 回数, 回数]（文書を分けていなければ None）。"""
        if not self.multi():
            return None
        gates = self.doc_gates()
        w = {k: [0.0, 0.0, n] for k, n in total.items()}
        for (_, d), g in zip(self.user.docs, gates):
            if g == 0.0:
                continue
            c = pick(d)
            if c:
                for k, n in c.items():
                    e = w.get(k)
                    if e is not None:
                        e[0] += g * n
                        e[1] += g * g * n
        return w

    def uni_w(self, r: str) -> Optional[dict]:
        if r not in self._uni_w:
            total = self.user.uni.get(r) if self.user else None
            self._uni_w[r] = self._weigh(total, lambda d: d.uni.get(r)) if total is not None else None
        return self._uni_w[r]

    def bi_w(self, prev: str, r: str) -> Optional[dict]:
        key = (prev, r)
        if key not in self._bi_w:
            total = self.user.bi.get(key) if self.user else None
            self._bi_w[key] = self._weigh(total, lambda d: d.bi.get(key)) if total is not None else None
        return self._bi_w[key]

    def surface_gate(self, r: str, surface: str):
        """あなたがこの読みでこの表記を選んだ記録があれば (近さ, 回数)。なければ None。"""
        if self.user is None:
            return None
        raw = self.user.surfaces(r).get(surface, 0)
        if not raw:
            return None
        if not self.multi():
            return (self.gate(), float(raw))
        w = self.uni_w(r)
        if w is None:
            return None
        return weighted_gate(v for k, v in w.items() if k[0] == surface)

    def known_tops(self, segs) -> list:
        """区切りごとの 1 位の候補が、あなたの記録にある書き方なら、その記録の話題の近さ。"""
        out = []
        for sg in segs:
            x = self.surface_gate(sg.reading, sg.candidates[0].surface) if sg.candidates else None
            out.append(x[0] if x else None)
        return out

    def all_entries(self, r: str) -> list:
        if r in self._ents:
            return self._ents[r]
        ents = list(self.c.sys.lookup(r))
        words = self.base.words.get(r) if self.base else None
        if words:
            # 一般の文章によく出る、システム辞書にない名詞（省電力など）。よく出た語ほどコストを下げる
            have = {e[0] for e in ents}
            nid = self.c.sys.noun_id
            for s, n in words:
                if s not in have:
                    ents.append((s, nid, nid, self.p.base_word_cost - self.p.base_word_w * math.log(n)))
                    have.add(s)
        if self.user:
            have = {e[0] for e in ents}
            # あなたがこの読みで選んできた表記で、辞書にないもの（ひらがな書きの「すべて」など）。
            # 品詞は辞書のいちばん出やすい語に合わせ、コストは少し高めにする（2 段目で上がる）
            if ents:
                for s, cls in self.user.uni.get(r, ()):
                    if s not in have:
                        # 同じ品詞の分類の項目があればそれに、なければいちばん出やすい語に合わせる
                        e0 = next((e for e in ents if self.c.sys.cls[e[1]] == cls), ents[0])
                        ents.append((s, e0[1], e0[2], e0[3] + 1000))
                        have.add(s)
            nid = self.c.sys.noun_id
            for s in self.user.user_words(r):
                if s not in have:
                    ents.append((s, nid, nid, self.p.user_word_cost))
                    have.add(s)
        self._ents[r] = ents
        return ents

    def lattice_entries(self, r: str) -> list:
        ents = self.all_entries(r)
        if self.user:
            used = self.user.surfaces(r)
            mine = self.user.user_words(r)
            if len(ents) > self.p.lattice_limit:
                ents = ents[: self.p.lattice_limit] + [e for e in ents[self.p.lattice_limit:]
                                                       if e[0] in used or e[0] in mine]
            # よく使う内容語（2 文字以上の読み）だけ、区切り方にも少し効かせる（上限つき）
            u = self.user.uni.get(r)
            g = self.gate()   # 話題の近さから決めた学習の強さを掛ける（文書を分けていれば、その記録の近さ）
            wu = self.uni_w(r)
            if u and len(r) >= 2 and self.p.seg_w:
                # seg_span なら、この読みで使った内容語の回数の合計で、内容語の候補をみな同じだけ上げる（区切り方だけに効かせる）
                # (近さ, 回数)
                if not self.p.seg_span:
                    span = (0.0, 0.0)
                elif wu is not None:
                    span = weighted_gate(v for (_, c), v in wu.items() if c in CONTENT_CLASSES)
                else:
                    span = (g, float(sum(n for (_, c), n in u.items() if c in CONTENT_CLASSES)))
                out = []
                for s, l_, r_, c_ in ents:
                    cls = self.c.sys.cls[l_]
                    if cls not in CONTENT_CLASSES:
                        h, n = 0.0, 0.0
                    elif self.p.seg_span:
                        h, n = span
                    elif wu is not None:
                        h, n = weighted_gate([wu[(s, cls)]] if (s, cls) in wu else [])
                    else:
                        h, n = g, float(u.get((s, cls), 0))
                    if n != 0.0 and h > 0.0:
                        c_ = c_ - h * min(self.p.seg_cap, self.p.seg_w * math.log1p(n))
                    out.append((s, l_, r_, c_))
                ents = out
        elif len(ents) > self.p.lattice_limit:
            ents = ents[: self.p.lattice_limit]
        return ents

    def uses_next(self) -> bool:
        """次の語を見るか（基礎の記録があって、強さが 0 でないとき）。"""
        return bool(self.p.w_next) and self.base is not None and self.base.total > 0

    def next_key_lr(self, c: str) -> float:
        """次の語の芯の組：次の区切りが「を」でその次が語の芯のある語のとき、
        log( P(その次の語の芯 | c を) / P(その次の語の芯 | を) )（芯の組の表を逆向きに読む）。
        c が「を」の前に出た記録がない・その語の芯が「を」のあとに出た記録がないときは中立の 0。±key_cap まで。
        """
        b = self.base
        if b is None or self.next is None or self.next2 is None:
            return 0.0
        s1 = self.next[1]
        k2 = word_key(self.next2[1]) if s1 == 'を' else None
        if not k2:
            return 0.0
        ab, bb = b.keys.get((c, s1)), b.keys.get(('', s1))
        if ab is None or bb is None:
            return 0.0
        n_ab, n_b = float(ab.get('', 0)), float(bb.get('', 0))
        q = bb.get(k2, 0) / n_b if n_b > 0 else 0.0
        if n_ab == 0 or q == 0:
            return 0.0
        k, cap = self.p.key_kappa, self.p.key_cap
        return max(-cap, min(cap, math.log((ab.get(k2, 0) + k * q) / (n_ab + k) / q)))

    def next_lr(self, c: str) -> float:
        """次の語：候補 c のあとに次の区切りの語が出やすいかの対数比（一般の文章で数えた組から）。

        log( P(次の語 | c) / P(次の語) )。P(次の語 | c) = (c のあとに出た回数 + κ P(次の語)) / (c の回数 + κ)。
        次の語が助詞なら、さらにその次の語について log( P(その次 | c 助詞) / P(その次 | 助詞) ) を足す。
        組の記録がなければ（数えた回数が少なくて残していない）中立の 0。それぞれ ±next_cap まで。
        """
        b = self.base
        if b is None or self.next is None:
            return 0.0
        r1, s1, cls1 = self.next
        k, cap = self.p.next_kappa, self.p.next_cap
        total = b.total
        nc, n1 = b.freq.get(c, 0), b.freq.get(s1, 0)
        if not nc or not n1 or total <= 0:
            return 0.0
        p1 = n1 / total
        recs = b.bi.get((c, r1))
        c1 = BaseModel.count_any(recs, s1) if recs else 0
        if not c1:
            return 0.0
        wf = 1.0 if cls1 in CONTENT_CLASSES else self.p.next_func
        v = wf * max(-cap, min(cap, math.log((c1 + k * p1) / (nc + k) / p1)))
        if cls1 == 'P' and self.next2 is not None:
            r2, s2 = self.next2
            recs = b.tri.get((c, s1, r2))
            c12 = BaseModel.count_any(recs, s2) if recs else 0
            n2 = b.freq.get(s2, 0)
            if c12 and n2:
                p2 = n2 / total
                recs = b.bi.get((s1, r2))
                p21 = ((BaseModel.count_any(recs, s2) if recs else 0) + k * p2) / (n1 + k)
                v += max(-cap, min(cap, math.log((c12 + k * p21) / (c1 + k) / p21)))
        return v

    def set_local(self, keys: list[str]) -> None:
        """同じ読みの中のほかの区切りの語の芯を変える（話題の計算を覚え直す）。"""
        if keys != self.local:
            self.local = keys
            self._topic.clear()
            self._base_topic.clear()
            self._emb.clear()

    def context_words(self) -> list:
        """話題の手がかり：(語の芯, 近さの重み)。カーソルの前の文章の語と、同じ読みの中のほかの区切りの語（重み 1）。"""
        out = list(self.ctx.weights.items())
        idx = {k: i for i, (k, _) in enumerate(out)}
        for k in self.local:
            if k in idx:
                out[idx[k]] = (k, 1.0)
            else:
                idx[k] = len(out)
                out.append((k, 1.0))
        return out

    def topic(self, key: str) -> float:
        """文脈が key（候補の語の芯）をどれだけ支持するか：近さ × log( P(文脈の語 | key) / P(文脈の語) ) の、正の上位 3 つの平均。

        P(w | key) = (同じ段落に出た回数 + mu × P(w)) / (key が出た段落の数 + mu)。
        key の記録が少なければ P(w) に寄る（対数が 0 ＝ 中立）。
        """
        if key not in self._topic:
            u = self.c.user
            if u is None:  # 基礎の話題だけで文脈を使うとき
                return 0.0
            # 文書を分けていれば、段落の数と一緒に出た数を、文書ごとのいちばん近い文書と比べた近さで重みづけて数える
            rel = self.rel_gates()

            def tot(get) -> float:
                if rel is None:
                    return float(get(u))
                return sum(x * get(m) for (_, m), x in zip(u.docs, rel))

            n = float(max(u.n_units, 1)) if rel is None else tot(lambda m: m.n_units)
            ks = tot(lambda m: m.key_count.get(key, 0)) if key in u.key_count else 0.0
            vals = []
            if ks > 0 and n > 0:
                for ck, w in self.context_words():
                    if ck == key or not (ck in u.key_count and ck in u.cooc and key in u.cooc[ck]):
                        continue
                    kw = tot(lambda m: m.key_count.get(ck, 0))
                    c = tot(lambda m: m.cooc[ck].get(key, 0) if ck in m.cooc else 0)
                    if kw <= 0 or c <= 0:
                        continue
                    pw = kw / n
                    lr = math.log((c + self.p.mu * pw) / (ks + self.p.mu) / pw)
                    if lr > 0:  # 「偶然より一緒に出やすい」方向だけを数える
                        vals.append(w * lr)
            vals.sort(reverse=True)
            self._topic[key] = sum(vals[:3]) / 3.0  # 強い上位 3 語の平均（多い文脈ほど得をしないように）
        return self._topic[key]

    def base_topic(self, key: str) -> float:
        """基礎の話題：topic と同じ計算を、一般の文章で数えた段落の組で行う（1 語の対数比は base_topic_cap まで）。"""
        if key not in self._base_topic:
            b = self.base if self.p.w_base_topic else None
            vals = []
            ks = b.key_units.get(key, 0) if b else 0
            if b and b.units > 0 and ks:
                n = b.units
                row = b.cooc.get(key, {})
                for ck, w in self.context_words():
                    if ck == key:
                        continue
                    c = row.get(ck, 0)
                    kw = b.key_units.get(ck, 0) if c else 0
                    if not kw:
                        continue
                    pw = kw / n
                    lr = math.log((c + self.p.mu * pw) / (ks + self.p.mu) / pw)
                    if lr > 0:
                        vals.append(w * min(lr, self.p.base_topic_cap))
            vals.sort(reverse=True)
            self._base_topic[key] = sum(vals[:3]) / 3.0
        return self._base_topic[key]

    def emb(self, key: str) -> Optional[float]:
        """語のベクトル：近さの重み × cos(key, 文脈の語) の、上位 3 つの平均（基礎の記録に key のベクトルがなければ None）。
        話題の組と違って、一緒に出たことのない語どうしも、似た語と一緒に出ていれば近い（歯石 と 歯医者）。"""
        if key not in self._emb:
            b = self.base
            t = b.emb.get(key) if b else None
            v = None
            if t is not None:
                vals = []
                for ck, w in self.context_words():
                    c = b.emb.get(ck) if ck != key else None
                    if c is not None:
                        vals.append(w * BaseModel.emb_cos(t, c))
                vals.sort(reverse=True)
                v = sum(vals[:3]) / 3.0
            self._emb[key] = v
        return self._emb[key]

    def notation(self, r: str, scored: dict, elig: list, p: dict, why: dict, scale: float = 1.0,
                 rel: Optional[list[float]] = None) -> None:
        """表記：ひらがなの候補と漢字の候補のあいだで確率を移す（scale は記録の回数に掛ける数。話題の近さ）。

        漢字の候補ごとに、その語の芯（付い → 付・つ、その時 → 時・とき）をあなたがかなと漢字のどちらで書いてきたかで分ける。
        ひらがなの候補の確率は、まず「漢字の語をかなで書いたもの」の分（その読みでの記録から。助詞の「か」や
        「について」の「つい」のような、漢字のない語の分は除く）を、漢字の候補の確率に比例して、それぞれの語のかな書きと見る。
        """
        if r not in scored:
            return
        kanji = [s for s in elig if s != r and has_kanji(s)]
        tot = sum(p[s] for s in kanji)
        if tot <= 0:
            return
        user = self.user

        def weigh(get):
            """(重みづけた 2 つの回数, 重みづける前の 2 つの回数)。rel があれば文書ごとの近さで重みづける。"""
            ev = get(user)
            if not ev:
                return None
            if rel is None:
                return (float(ev[0]), float(ev[1])), (ev[0], ev[1])
            x, y = [], []
            for (_, m), wt in zip(user.docs, rel):
                dv = get(m)
                if dv:
                    x.append(wt * dv[0])
                    y.append(wt * dv[1])
            return (sum(x), sum(y)), (ev[0], ev[1])

        only, kl = (weigh(lambda m: m.kana.get(r)) or ((0.0, 0.0), (0, 0)))[0]
        eps = self.p.kana_eps / scale
        tr = (kl + eps) / (only + kl + eps)
        pk, g, pk_before = p[r] * tr, self.p.gamma / scale, p[r]
        gain, moved = [], []
        for s in kanji:
            k = stem(s, r)
            ev = weigh(lambda m: m.notation.get(k)) if k else None
            if not ev:
                continue
            (af, bf), (a, b) = ev
            share = pk * p[s] / tot  # この語をかなで書いたものと見る、ひらがなの候補の確率
            m = p[s] + share
            new = m * (bf + g * p[s] / m) / (af + bf + g)
            gain.append(m - new - share)
            moved.append((s, a, b, p[s]))
            p[s] = new
        p[r] += sum(gain)
        # 理由は、ひらがなの候補との順が入れ替わったときだけ出す
        kana_n = 0
        for s, a, b, before in moved:
            if before <= pk_before and p[s] > p[r]:
                why[s].append(f'漢字書き {b}')
            elif before > pk_before and p[s] < p[r]:
                kana_n = max(kana_n, a)
        if kana_n:
            why[r].append(f'かな書き {kana_n}')

    def rerank(self, r: str, scored: dict, prev_surface: str, prev2: str = '') -> list[Candidate]:
        """scored：表記 → (その位置での辞書のコスト, 右 ID, 品詞の分類)。確率を順に更新して並べ直す。
        prev2 は、直前の語が助詞のときだけ、その前の語（ほかは空）。

        学習を効かせるのは、その位置で辞書のコストが最良から margin 以内の候補（elig）だけ。
        品詞が合わない候補（「来たら」の位置の名詞「黄」など）は、何度使った語でも上げない。
        """
        T = self.p.temp
        # 話題の近さから決めた学習の強さ（回数に掛ける＝強さの数を割る）。文書を分けていれば、文書ごとの近さで
        # 重みづけた回数を使い、強さの数はそのまま（あなたの記録を使うかどうかは、その記録の近さで決める）
        g = self.gate()
        wu = self.uni_w(r)
        wb = self.bi_w(prev_surface, r) if prev_surface else None
        gu = weighted_gate(wu.values())[0] if wu is not None else g
        gb = weighted_gate(wb.values())[0] if wb is not None else g
        m = min(v[0] for v in scored.values())
        w = {s: math.exp(-(v[0] - m) / T) for s, v in scored.items()}
        z = sum(w.values())
        p = {s: w[s] / z for s in scored}
        elig = [s for s, v in scored.items() if v[0] - m <= self.p.margin]
        why = {s: [] for s in scored}

        def update(count, strength, cap, label):
            """count(表記, 分類) → (数える回数, 理由に出す回数) で確率を更新する。回数の合計が cap を超えたら cap に縮めて数える。
            label が空なら理由に出さない。"""
            ct = sum(count(s, scored[s][2])[0] for s in elig)
            if ct <= 0:
                return
            over = ct > cap
            k, ctf = (cap / ct, cap) if over else (1.0, ct)
            mass = sum(p[s] for s in elig)
            q = {s: p[s] / mass for s in elig}
            for s in elig:
                nf, n = count(s, scored[s][2])
                nf = nf * k if over else nf
                p[s] = mass * (nf + strength * q[s]) / (ctf + strength)
                if nf > 0 and label:
                    why[s].append(label if label == '話題' else f'{label} {n}')

        def raw(n):
            return (float(n), n)

        keys = None   # 芯の組：(その前の語・「を」のあと, 「を」だけのあと) の語の芯ごとの回数（基礎の記録にあるのは「を」だけ）
        if self.base:
            # 基礎（一般の文章）：辞書の確率を、多くの人の書き方で少しだけ直す。理由の欄には出さない。
            # あなたの記録がある所（この読みの頻度・この直前の語のあと）では使わない（あなたの書き方を一般の書き方で薄めない）。
            # 文の頭のあとの記録も使わない（百科事典の文の頭に多い語は、ふつうの文の頭に多い語と違う）。
            # 直前の語が助詞なら、その前の内容語と助詞のあとの記録を重ねる（「を」のあとだけでは とる は「取る」が多いが、
            # 「写真を」のあとなら「撮る」、のように。直前の語の記録の代わりにすると、回数の少ない記録で強い記録を薄めてしまう）
            cnt = BaseModel.count
            # 話題が遠くて学習が弱いとき（近さ < gate_base）は、あなたの記録がある所でも使う
            has_uni = gu >= self.p.gate_base and bool(self.user and self.user.uni.get(r))
            if not has_uni:
                c = self.base.uni.get(r)
                if c:
                    update(lambda s, cls: raw(cnt(c, s, cls)), self.p.base_alpha, self.p.base_cap, '')
            has_bi = gb >= self.p.gate_base and bool(self.user and self.user.bi.get((prev_surface, r)))
            if prev_surface and prev_surface != BOS and not has_bi:
                c = self.base.bi.get((prev_surface, r))
                if c:
                    update(lambda s, cls: raw(cnt(c, s, cls)), self.p.base_beta, self.p.base_cap_bi, '')
                c = tri_backoff(self.base.tri, prev2, prev_surface, r) if prev2 else None
                if c:
                    update(lambda s, cls: raw(cnt(c, s, cls)), self.p.base_tri, self.p.base_cap_tri, '')
                if prev2 and self.p.w_key:
                    ab, b = self.base.keys.get((prev2, prev_surface)), self.base.keys.get(('', prev_surface))
                    if ab is not None and b is not None:
                        keys = (ab, b)
        if self.user:
            # 語の芯ごとの表記（活用形・複合語をまたぐ、広い記録）→ この読みでの頻度 → 直前の語（狭い記録）の順
            gs = g if self.p.gate_style else 1.0
            if gs > 0.0:
                self.notation(r, scored, elig, p, why, gs, self.rel_gates() if self.multi() else None)
            wcount = lambda w: (lambda s, cls: (w[(s, cls)][0], w[(s, cls)][2]) if (s, cls) in w else (0.0, 0))
            if wu is not None:
                update(wcount(wu), self.p.alpha, math.inf, '頻度')
            else:
                u = self.user.uni.get(r)
                if u and g > 0.0:
                    update(lambda s, cls: raw(u.get((s, cls), 0)), self.p.alpha / g, math.inf, '頻度')
            if wb is not None:
                update(wcount(wb), self.p.beta, math.inf, f'「{prev_surface}」のあと')
            else:
                b = self.user.bi.get((prev_surface, r)) if prev_surface and g > 0.0 else None
                if b:
                    update(lambda s, cls: raw(b.get((s, cls), 0)), self.p.beta / g, math.inf, f'「{prev_surface}」のあと')
        keyed = {}
        if self.ctx:
            keyed = {s: word_key(s) for s in elig}
            keyed = {s: k for s, k in keyed.items() if k}
        final = {s: -T * math.log(max(p[s], 1e-300)) for s in scored}
        if keys is not None:
            # 芯の組：log( P(語の芯 | その前の語 を) / P(語の芯 | を) )。活用形をまたいで数えた、何をどうするかの語の選び方
            # （写真 を のあとの とっ は 撮っ、上着 を のあとの き は 着）。送りがなだけが違う候補は、次の語と同じく確率の重みで平均する
            ab, b = keys
            kk = {s: word_key(s) for s in elig}
            kk = {s: k for s, k in kk.items() if k}
            n_ab, n_b = float(ab.get('', 0)), float(b.get('', 0))
            if len(kk) >= 2 and n_ab > 0 and n_b > 0:
                w, kap, cap = self.p.w_key, self.p.key_kappa, self.p.key_cap
                raw = {}
                for s, k in kk.items():
                    q = b.get(k, 0) / n_b
                    # 助詞のあとにも出ない芯は、その前の語のあとにも出ない（どちらも回数 0）。比は q によらない
                    lr = math.log((ab.get(k, 0) + kap * q) / (n_ab + kap) / q) if q > 0 else math.log(kap / (n_ab + kap))
                    raw[s] = w * max(-cap, min(cap, lr))
                kv = skeleton_avg(kk, raw, p)
                kmax = max(kv.values())
                label = f'「{prev2}{prev_surface}」のあと'
                for s in kk:
                    final[s] -= T * kv[s]
                    if kv[s] > 0 and kv[s] == kmax:
                        why[s].append(label)
                # ひらがなの候補は、いちばん合う語をかなで書いたものと見る（かなで書くか漢字で書くかは、この組では決めない）
                if r in scored:
                    final[r] -= T * kmax
        if self.next is not None and self.uses_next():
            # 次の語：候補のあとに次の区切りの語が一般の文章で出やすいか（奥 場所 より 置く 場所）。
            # 送りがなだけが違う候補・ひらがなの候補は、話題と同じく確率の重みで平均する（書き方は次の語では決めない）
            nk = {s: word_key(s) for s in elig}
            nk = {s: k for s, k in nk.items() if k}
            if len(nk) >= 2:
                raw = {s: self.p.w_next * self.next_lr(s) + self.p.w_key_next * self.next_key_lr(s) for s in nk}
                nv = skeleton_avg(nk, raw, p)
                nmax = max(nv.values())
                # 理由の欄：次の語（次が助詞なら、助詞とその次の語）の前
                if self.next[2] == 'P' and self.next2 is not None:
                    label = f'「{self.next[1]}{self.next2[1]}」の前'
                else:
                    label = f'「{self.next[1]}」の前'
                for s in nk:
                    final[s] -= T * nv[s]
                    if nv[s] > 0 and nv[s] == nmax:
                        why[s].append(label)
                if r in scored:
                    pw = sum(p[s] for s in nk)
                    if pw > 0:
                        final[r] -= T * sum(p[s] * nv[s] for s in nk) / pw
        if len(keyed) >= 2:
            # 話題は、あなたの記録の分と基礎の分を重みをつけて足したもの
            t = {s: self.p.w_topic * self.topic(k) for s, k in keyed.items()}
            raw = {s: self.p.w_base_topic * self.base_topic(k) for s, k in keyed.items()}
            if self.p.w_emb:
                # 語のベクトル：ベクトルのある候補の近さの平均からの差を足す（ベクトルのない候補は平均と同じ、つまり 0）。
                # かな・カタカナの候補（熊 と クマ）は同じ語の書き方の違いなので、近さでは比べない。
                # 1 字の語の芯（取・撮）はいろいろな語の一部なのでベクトルがぼやける。これも比べない。
                # いちばん確かな候補にベクトルがなければ使わない（測れない答えを、測れる候補どうしの差でひっくり返さない）
                ev = {s: (self.emb(k) if len(k) >= 2 and has_kanji(s) else None) for s, k in keyed.items()}
                have = [e for e in ev.values() if e is not None]
                top = max(p, key=p.get)
                if len(have) >= 2 and ev.get(top) is not None:
                    mean = sum(have) / len(have)
                    for s, e in ev.items():
                        raw[s] += self.p.w_emb * ((mean if e is None else e) - mean)
            # 送りがなだけが違う候補（受け付け・受付）は同じ語の書き方の違いなので、どちらで書くかは基礎の話題では決めない。
            # 骨組みが同じ候補どうしは、基礎の話題を確率の重みで平均したものにする
            b = skeleton_avg(keyed, raw, p)
            c = {s: self.ctx.weights.get(k, 0.0) for s, k in keyed.items()}
            tmax, bmax, cmax = max(t.values()), max(b.values()), max(c.values())
            for s in keyed:
                # 文脈に合う候補・いま書いている文書にもう出た語を上げる（区切り方は変えない）
                final[s] -= T * (t[s] + b[s]) + self.p.w_cache * c[s]
                if t[s] > 0 and t[s] == tmax:
                    why[s].append('話題')
                if b[s] > 0 and b[s] == bmax:
                    why[s].append('文脈')
                if c[s] > 0 and c[s] == cmax:
                    why[s].append('文書に既出')
            # ひらがなの候補（語の芯がないので話題を測れない）は、漢字の候補の話題・繰り返しを確率の重みで平均したもの。
            # かなと漢字は同じ語の書き方の違いなので、どちらで書くかは話題では決めない
            if r in scored:
                pw = sum(p[s] for s in keyed)
                if pw > 0:
                    at = sum(p[s] * t[s] for s in keyed) / pw
                    ab = sum(p[s] * b[s] for s in keyed) / pw
                    ac = sum(p[s] * c[s] for s in keyed) / pw
                    final[r] -= T * (at + ab) + self.p.w_cache * ac
        ranked = sorted(final.items(), key=lambda kv: kv[1])
        return [Candidate(s, v, scored[s][1], '・'.join(why[s]), scored[s][2]) for s, v in ranked]


def tri_backoff(tri, prev2: str, prev: str, r: str):
    """助詞の前の内容語と助詞のあとの記録を探す。辞書の 1 語（お土産・朝から雨）は、基礎の記録（形態素解析の短い単位で
    数えた）にないことがあるので、なければ漢字かカタカナで始まる後ろの部分（土産・雨）で、長いほうから探す。"""
    hit = tri_backoff_at(tri, prev2, prev, r)
    return hit[1] if hit else None


def tri_backoff_at(tri, prev2: str, prev: str, r: str):
    """tri_backoff と同じ。見つかった、その前の語（後ろの部分のこともある）も (語, 記録) で返す。"""
    c = tri.get((prev2, prev, r))
    if c:
        return prev2, c
    for i in range(1, len(prev2)):
        if is_kanji_or_kata(prev2[i]):
            c = tri.get((prev2[i:], prev, r))
            if c:
                return prev2[i:], c
    return None


def top_cls(recs, surface: str) -> Optional[str]:
    """記録の中で表記のいちばん多い分類（同数なら先に数えたもの。なければ None）。"""
    best = None
    for s, c, n in recs:
        if s == surface and (best is None or n > best[1]):
            best = (c, n)
    return best[0] if best else None


def split_prev(prev: str) -> tuple[str, bool, bool]:
    """直前の語の印から、記録を引くときの印と「文の頭か」「接尾語が来ないか（文の頭・読点のあと）」を出す
    （<MID>・<CMA> は記録では <BOS> と同じに扱う。engine.rs の split_prev）。"""
    if prev == MID:
        return BOS, False, False
    if prev == CMA:
        return BOS, False, True
    return prev, prev == BOS, prev == BOS


class _SegLm:
    """1 段目の語の組：一般の文章でよく続く語の組を、道のコストから引く（区切り方を直す。例：朝から雨が降る の 降る｜そう）。

    今の節の語 c が内容語のときだけ見る（どちらも内容語の組と、前の語 p が助詞の組）。機能語どうしの組（上に・して）は
    辞書の品詞のつながりがもう見ているので、足すと短い語に細かく割る道が上がりすぎる。
    - p が内容語：log( P(c | p) / P(c) )。P(c | p) = (p のあとに c が出た回数 − d + κ P(c)) / (p の回数 + κ)
    - p が助詞：その前の節の語 p2（p に着くいちばん良い道の 1 つ前）とで、log( P(c | p2 p) / P(c | p) ) × seg_tri。
      P(c | p2 p) = (p2 p のあとに c が出た回数 − d + κ P(c | p)) / (p2 のあとに p が出た回数 + κ)
    d は seg_disc。回数から d を引いて残らない組と、記録のない組は中立の 0。それぞれ ±seg_base_cap まで。
    内容語・助詞かは、一般の文章でその読み・表記がいちばん多く使われた品詞で決める（辞書には名詞の「の」もあるので）。
    あなたの記録にその読みの語がある節は、今の語として見ない（そこはあなたの使い方の分＝seg_w に任せる。
    一般の文章の組で、あなたがいつも書く区切り方を崩さないように）。
    """

    def __init__(self, base: BaseModel, user, p: Params, sys_cls, rd: list, sf: list, lid: list) -> None:
        self.base = base
        self.w = p.seg_base * p.temp
        self.w_tri, self.kappa, self.disc, self.cap = p.seg_tri, p.seg_kappa, p.seg_disc, p.seg_base_cap
        self.total = base.total
        self.rd, self.sf = rd, sf
        unis = [base.uni.get(r) for r in rd]
        self.n_prev = [base.freq.get(s, 0) for s in sf]
        self.n_cur = [BaseModel.count_any(u, s) if u and not (user and user.uni.get(r)) else 0
                      for u, s, r in zip(unis, sf, rd)]
        # 記録がなければ辞書の品詞（左 ID から）
        self.cls = []
        for u, s, l_ in zip(unis, sf, lid):
            t = top_cls(u, s) if u else None
            self.cls.append(t if t is not None else sys_cls[l_])

    def adds(self, ends: list, starts: list, back) -> list:
        """位置 i で始まる節（starts）ごとの、i で終わる節（ends の何番目か）からの道のコストの足し分 (ends の番号, starts の番号, 値)。"""
        b, k, d, cap = self.base, self.kappa, self.disc, self.cap
        sf, rd, cls = self.sf, self.rd, self.cls
        prevs = [(pi, p) for pi, p in enumerate(ends)
                 if self.n_prev[p] and (cls[p] in CONTENT_CLASSES or cls[p] == 'P')]
        out = []
        for ci, c in enumerate(starts):
            nc = self.n_cur[c]
            if not nc or cls[c] not in CONTENT_CLASSES:
                continue
            rc, scur = rd[c], sf[c]
            pc = nc / self.total
            for pi, p in prevs:
                sp = sf[p]
                recs = b.bi.get((sp, rc))
                npc = BaseModel.count_any(recs, scur) if recs else 0
                if npc <= d:
                    continue
                pcp = (npc - d + k * pc) / (self.n_prev[p] + k)
                if cls[p] in CONTENT_CLASSES:
                    lr = max(-cap, min(cap, math.log(pcp / pc)))
                else:
                    p2 = int(back[p])
                    if p2 == 0 or self.w_tri == 0.0:
                        continue
                    hit = tri_backoff_at(b.tri, sf[p2], sp, rc)
                    if not hit:
                        continue
                    s2, t = hit
                    n3 = BaseModel.count_any(t, scur)
                    if n3 <= d:
                        continue
                    recs2 = b.bi.get((s2, rd[p]))
                    n2p = BaseModel.count_any(recs2, sp) if recs2 else 0
                    lr = self.w_tri * max(-cap, min(cap, math.log((n3 - d + k * pcp) / (n2p + k) / pcp)))
                if lr != 0.0:
                    out.append((pi, ci, -self.w * lr))
        return out


def skeleton_avg(keyed: dict, raw: dict, p: dict) -> dict:
    """送りがなだけが違う候補（骨組みが同じ候補。受け付け・受付）どうしは、値 raw を確率 p の重みで平均したものにする。
    keyed：候補 → 語の芯。"""
    sk = {s: skeleton(k) for s, k in keyed.items()}
    out = {}
    for s in keyed:
        g = [x for x in keyed if sk[x] == sk[s]]
        pw = sum(p[x] for x in g)
        out[s] = raw[s] if len(g) == 1 or pw <= 0 else sum(p[x] * raw[x] for x in g) / pw
    return out


@dataclass
class _Lattice:
    """1 段目の網（Converter._lattice）。節ごとの読み・左 ID・右 ID・コスト・始めの字・終わりの字と、字ごとにそこから始まる節。"""
    rd: list
    lid: list
    lid_a: np.ndarray
    rid_a: np.ndarray
    cost_a: np.ndarray
    begin: list
    end: list
    starts: list
    lm: Optional[_SegLm]


def put_first(segs: list, picks: list) -> None:
    """区切りごとに、選んだ候補（番号 picks）を 1 位にする（engine.rs の put_first）。"""
    for sg, j in zip(segs, picks):
        if j > 0:
            c = sg.candidates.pop(j)
            sg.surface = c.surface
            sg.candidates.insert(0, c)


class Converter:
    def __init__(self, sysdict: SystemDictionary, user: Optional[UserModel] = None,
                 params: Optional[Params] = None, base: Optional[BaseModel] = None,
                 lm: Optional[CharLm] = None) -> None:
        self.sys = sysdict
        self.user = user
        self.params = params or Params()
        self.base = base
        self.lm = lm     # 文字の言語モデル（文全体を選び直すのに使う）
        self._conn_adj = None

    def _conn(self):
        """語どうしのつながりのコスト conn[右 ID, 左 ID]。数のすぐあとに助数詞が続くなら num_ctr を引く（engine.rs の link）。"""
        b = self.params.num_ctr
        if not b:
            return self.sys.conn
        if self._conn_adj is None or self._conn_adj[0] != b:
            c = self.sys.conn.copy()
            c[np.ix_(self.sys.num_ids, self.sys.ctr_ids)] -= b
            self._conn_adj = (b, c)
        return self._conn_adj[1]

    def _active_lm(self) -> Optional[CharLm]:
        p = self.params
        return self.lm if p.use_lm and p.lm_w != 0.0 and p.lm_cands >= 2 and p.lm_beam >= 1 else None

    # ---- 変換 ---------------------------------------------------------
    def convert(self, reading: str, ctx: Optional[Context] = None, n_candidates: int = 8,
                prev: str = BOS) -> list[Segment]:
        """prev：直前の語の印（user_model.prev_marker。文の頭なら <BOS>、数字のあとなら <NUM>、文の途中なら <MID>）。"""
        sc = _Scorer(self, ctx)
        at_bos = prev == BOS
        prev, start, no_suf = split_prev(prev)
        sc.no_suf = no_suf and (start or self.params.comma_suf_noun)
        lat = self._lattice(sc, reading, prev)
        path, cost = self._viterbi(lat, start)
        lm = self._active_lm()
        # 選び直すときは、見る数だけ候補を出しておき、あとで n_candidates に切る
        n_keep = max(n_candidates, self.params.lm_cands) if lm else n_candidates
        segs = self._build(sc, path, lat.rd, lat.lid, prev, n_keep)
        if lm:
            p = self.params
            eos = reading.endswith(('。', '！', '？', '!', '?'))
            best = self._choose_sentence(lm, sc.known_tops(segs), segs, at_bos, eos)
            pick = None   # 別の区切り方の区切り（選んだ候補を 1 位にしてある）
            if p.resel_alts > 0 and best is not None:
                paths = []
                for nd in path:
                    r = self._viterbi(lat, start, (lat.begin[nd], lat.end[nd]))
                    if r is None:
                        continue
                    q, c = r
                    key = [(lat.begin[x], lat.end[x]) for x in q]
                    if c - cost <= p.resel_margin and all(k != key for _, _, k in paths):
                        paths.append((q, c, key))
                paths.sort(key=lambda t: t[1])
                top = ''.join(sg.candidates[j].surface for sg, j in zip(segs, best[1]))
                mine = self._known_spans(sc, segs, best[1])
                bv = best[0]
                for q, c, _ in paths[:p.resel_alts]:
                    sg = self._build(sc, q, lat.rd, lat.lid, prev, n_keep)
                    b = self._choose_sentence(lm, sc.known_tops(sg), sg, at_bos, eos)
                    if b is None:
                        continue
                    t = ''.join(s.candidates[j].surface for s, j in zip(sg, b[1]))
                    if t == top:
                        continue
                    theirs = {k for k, _ in self._known_spans(sc, sg, b[1])}
                    lost = [g for k, g in mine if k not in theirs]
                    lost = sum(lost) if sc.multi() else sc.gate() * len(lost)
                    v = b[0] - p.resel_w * (c - cost) / p.temp - p.resel_user * lost
                    if v > bv:
                        bv = v
                        put_first(sg, b[1])
                        pick = sg
            if pick is not None:
                segs = pick
            else:
                put_first(segs, best[1] if best else [])
            for sg in segs:
                del sg.candidates[n_candidates:]
        return segs

    def _known_spans(self, sc: _Scorer, segs: list, picks: list) -> list:
        """選んだ候補 picks のうち、あなたの記録にある書き方の区切り：((始めの字, 終わりの字, 表記), その記録の話題の近さ)。"""
        out = []
        at = 0
        for sg, j in zip(segs, picks):
            n = len(sg.reading)
            sf = sg.candidates[j].surface
            x = sc.surface_gate(sg.reading, sf)
            if x is not None:
                out.append(((at, at + n, sf), x[0]))
            at += n
        return out

    def _build(self, sc: _Scorer, path: list, rd: list, lid: list, prev: str, n_keep: int) -> list[Segment]:
        """区切り方 path で、区切りごとの候補を並べる（engine.rs の build）。"""
        sc.set_local([])
        sc.next = None
        sc.next2 = None
        # 文脈があれば 2 回並べ直す。2 回目は、1 回目に選んだほかの区切りの語（熱帯魚を かんしょう する の 熱帯魚）も
        # 話題の手がかりにする（その区切り自身の語は入れない）
        # 次の語を見るときも 2 回（2 回目に、1 回目に選んだ次の区切りの語を見る）
        passes = 2 if (sc.ctx or sc.uses_next()) and len(path) >= 2 else 1
        keys: list = []
        first: list = []
        for ps in range(passes):
            segs = []
            prev_rid, prev_surface, prev2 = 0, prev, ''   # 直前の語と、その前の語（はじめは無い）
            for k, nd in enumerate(path):
                if ps == 1 and sc.uses_next():
                    sc.next = first[k + 1] if k + 1 < len(first) else None
                    sc.next2 = first[k + 2][:2] if k + 2 < len(first) else None
                if ps == 1 and sc.ctx:
                    local: list[str] = []
                    for j, x in enumerate(keys):
                        if j != k and x and x not in local:
                            local.append(x)
                    sc.set_local(local)
                next_lid = lid[path[k + 1]] if k + 1 < len(path) else 0
                cands = self._candidates(sc, rd[nd], prev_rid, prev_surface, prev2, next_lid)
                if k + 1 < len(path):
                    self._lift_numbers(sc, cands, rd[nd], lid[nd], rd[path[k + 1]], next_lid)
                segs.append(Segment(rd[nd], cands[0].surface, cands[:n_keep]))
                prev_rid, prev_surface, prev2 = cands[0].rid, cands[0].surface, prev_surface
            if ps == 0 and passes == 2:
                first = [(sg.reading, sg.surface, sg.candidates[0].cls) for sg in segs]
                keys = [word_key(sg.candidates[0].surface) if sg.candidates[0].cls in CONTENT_CLASSES else None
                        for sg in segs]
        return segs

    def _choose_sentence(self, lm: CharLm, known: list, segs: list, bos: bool, eos: bool):
        """文全体の選び直し（engine.rs の choose_sentence と同じ）。区切りごとの上位の候補の組み合わせから、
        文字の言語モデルで文全体を見ていちばん良いもの (値, 区切りごとに選んだ候補の番号) を返す（なければ None）。"""
        p = self.params
        hyps = [(0.0, [], [LM_BOS] if bos else [])]   # (値, 選んだ候補の番号, 直前の文字)
        for k, sg in enumerate(segs):
            cands = sg.candidates[:p.lm_cands]
            m = min(c.score for c in cands)
            nxt = []
            for v, picks, hist in hyps:
                for j, c in enumerate(cands):
                    h, lp = lm.extend(hist, c.surface)
                    chg = 0.0 if j == 0 else (p.lm_change + p.lm_user * known[k] if known[k] is not None else p.lm_change)
                    x = v - (c.score - m) / p.temp + p.lm_w * (lp * LN_10) + p.lm_char * len(c.surface) - chg
                    nxt.append((x, picks + [j], h))
            nxt.sort(key=lambda t: -t[0])
            hyps = nxt[:p.lm_beam]
        best = None
        for v, picks, hist in hyps:
            x = v + p.lm_w * (lm.logp(hist, LM_EOS) * LN_10) if eos else v
            if best is None or x > best[0]:
                best = (x, picks)
        return best

    def _lattice(self, sc: _Scorer, reading: str, prev_word: str = BOS) -> _Lattice:
        """1 段目の網：節（0 番は文頭）と、字ごとにそこから始まる節の番号（engine.rs の lattice）。"""
        n = len(reading)
        rd, sf, lid, rid, cost, begin, end = [''], [prev_word], [0], [0], [0.0], [0], [0]   # 0 番は文頭
        starts: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            has1 = False
            for j in range(i + 1, min(n, i + self.sys.max_key_len) + 1):
                r = reading[i:j]
                for s_, l_, r_, c_ in sc.lattice_entries(r):
                    starts[i].append(len(rd))
                    rd.append(r); sf.append(s_); lid.append(l_); rid.append(r_); cost.append(c_)
                    begin.append(i); end.append(j)
                    has1 = has1 or j == i + 1
            if not has1:  # 辞書にない 1 文字は、そのまま残す道を用意する
                nid = self.sys.noun_id
                starts[i].append(len(rd))
                rd.append(reading[i]); sf.append(reading[i]); lid.append(nid); rid.append(nid); cost.append(10000.0)
                begin.append(i); end.append(i + 1)
        lm = None
        if sc.base is not None and self.params.seg_base and sc.base.total > 0:
            lm = _SegLm(sc.base, sc.user, self.params, self.sys.cls, rd, sf, lid)
        return _Lattice(rd, lid, np.array(lid), np.array(rid), np.array(cost), begin, end, starts, lm)

    def _viterbi(self, lat: _Lattice, start: bool = True, ban: Optional[tuple] = None):
        """1 段目：辞書のコストで区切り方を決める（ビタビ法。engine.rs の viterbi）。(節の番号の道, その道のコスト)。
        start：読みが文の頭から始まるか（split_prev）。ban：使わない区切り（始めの字, 終わりの字）。その区切りの節を
        どれも使わない道のうちでいちばん良いもの（どの道もなければ None）。"""
        conn = self._conn()
        n = len(lat.starts)
        lid, lid_a, rid_a, cost_a, lm = lat.lid, lat.lid_a, lat.rid_a, lat.cost_a, lat.lm
        total = np.full(len(lat.rd), np.inf); total[0] = 0.0
        back = np.zeros(len(lat.rd), dtype=np.int64)
        ends: list[list[int]] = [[] for _ in range(n + 1)]
        ends[0] = [0]
        for i in range(n):
            prev, cur = ends[i], lat.starts[i]
            if ban is not None and ban[0] == i:
                cur = [c for c in cur if lat.end[c] != ban[1]]
            if not prev or not cur:
                continue
            pa, ca = np.array(prev), np.array(cur)
            M = total[pa][:, None] + conn[rid_a[pa]][:, lid_a[ca]]
            if lm is not None:
                adds = lm.adds(prev, cur, back)
                if adds:
                    L = np.zeros(M.shape)
                    for pi, ci, v in adds:
                        L[pi, ci] = v
                    M = M + L
            bi = M.argmin(axis=0)
            total[ca] = M[bi, np.arange(len(cur))] + cost_a[ca]
            if i == 0 and start:   # 文の頭の助詞・助動詞（文の頭から始まる節は、前が文頭の 0 番だけ）
                for c in cur:
                    if self.sys.cls[lid[c]] in ('P', 'AUX'):
                        total[c] += self.params.seg_start
            back[ca] = pa[bi]
            for c in cur:
                ends[lat.end[c]].append(c)
        if not ends[n]:
            return None
        last = np.array(ends[n])
        v = total[last] + conn[rid_a[last], 0]
        k = int(v.argmin())
        node = int(last[k])
        best = float(v[k])
        path = []
        while node != 0:
            path.append(node)
            node = int(back[node])
        path.reverse()
        return path, best

    def _candidates(self, sc: _Scorer, r: str, prev_rid: int, prev_surface: str, prev2: str,
                    next_lid: int) -> list[Candidate]:
        """2 段目：この位置（前後の語とのつながり込み）での候補を、あなたの記録で並べ直す。"""
        conn = self._conn()
        scored: dict[str, tuple] = {}
        # 文の頭の 1 つ目の区切り（直前が文頭の 0 番）では、接尾語の項目の候補を名詞として数える（start_suf_noun）。
        # 項目のコストはそのまま使う（engine.rs の candidates）
        suf_noun = sc.no_suf and prev_rid == 0 and self.params.start_suf_noun
        for s, l_, r_, c_ in sc.all_entries(r):
            k = self.sys.cls[l_]
            if suf_noun and k == 'SUF':
                k = 'N'
            v = c_ + conn[prev_rid, l_] + conn[r_, next_lid]
            if s not in scored or v < scored[s][0]:
                scored[s] = (float(v), r_, k)
        nid = self.sys.noun_id
        if not scored:
            scored[r] = (10000.0, nid, 'N')
        worst = max(v[0] for v in scored.values())
        kata = ''.join(chr(ord(ch) + 0x60) if 'ぁ' <= ch <= 'ゖ' else ch for ch in r)
        for s in (r, kata):  # ひらがな・カタカナはいつも候補に
            scored.setdefault(s, (worst + 1000.0, nid, 'N'))
        # 直前の語が助詞なら、その前の語も見る（基礎の記録）。文の頭・数字の印は語ではないので見ない
        p_word = self.sys.cls[prev_rid] == 'P' and prev2 not in (BOS, NUM)
        return sc.rerank(r, scored, prev_surface, prev2 if p_word else '')

    def _lift_numbers(self, sc: _Scorer, cands: list, r: str, lid: int, next_r: str, next_lid: int) -> None:
        """2 段目：次の区切りが助数詞になれるとき、数の候補の値から num_pin を引いて並べ直す（engine.rs の lift_numbers）。
        見るのは、1 段目でこの区切りが助詞・助動詞でなく、次の区切りが名詞か接尾語で、その読みに漢字の助数詞があるときだけ。"""
        p, sy = self.params, self.sys
        if (not p.num_pin or sy.cls[lid] in ('P', 'AUX') or sy.cls[next_lid] not in ('N', 'SUF')
                or not any(sy.ctr[e[1]] and has_kanji(e[0]) for e in sc.all_entries(next_r))):
            return
        # 数の項目がある表記（一 には人名の項目もある）。右 ID を数のものにする
        ents = sc.all_entries(r)
        hit = False
        for c in cands:
            e = next((e for e in ents if e[0] == c.surface and sy.num[e[1]]), None)
            if e is not None:
                c.score -= p.num_pin
                c.rid = e[2]
                c.cls = sy.cls[e[1]]
                c.why = c.why + '・助数詞の前' if c.why else '助数詞の前'
                hit = True
        if hit:
            cands.sort(key=lambda c: c.score)

    def route_typed(self, ctx: Optional[Context]):
        """打ちながら学ぶ文章を入れる「打った文章」を、話題の近さで選ぶ（engine.rs の route_typed と同じ）。
        番号（その「打った文章」）か TYPED_NEW（新しい「打った文章」）。振り分けないなら None。"""
        u = self.user
        if u is None or not self.params.typed_split:
            return None
        sc = _Scorer(self, ctx)
        typed = u.typed_docs()
        best = None
        for i in typed:
            d = u.docs[i][1]
            g = sc._gate_with(d.key_count, d.n_units, None, self.params.typed_mu)
            if best is None or g > best[1]:
                best = (i, g)
        if best is not None and (best[1] >= self.params.typed_new or len(typed) >= self.params.typed_max):
            return best[0]
        return TYPED_NEW

    def convert_text(self, reading: str, ctx: Optional[Context] = None, prev: str = BOS) -> str:
        return ''.join(s.surface for s in self.convert(reading, ctx, n_candidates=1, prev=prev))

    # ---- 予測変換（打ちかけの読みから語を出す） ------------------------
    def predict(self, prefix: str, ctx: Optional[Context] = None, n: int = 8,
                prev: str = BOS) -> list[Candidate]:
        """打ちかけの読み prefix で始まる語を出す。

        同じ読みの中の順番は変換と同じ並べ直し（頻度・直前の語・話題・繰り返し）。
        読みをまたいで比べるときは、辞書のコストに、よく打つ語・文脈に合う語の分をそのまま足す。
        """
        prev, _, _ = split_prev(prev)
        sc = _Scorer(self, ctx)
        readings = set()
        if len(prefix) >= 2:
            readings.update(self.sys.readings_with_prefix(prefix, max_extra=5))
        if sc.user:
            readings.update(r for r in sc.user.uni if r.startswith(prefix) and len(r) <= len(prefix) + 8)
            readings.update(r for r in sc.user.words if r.startswith(prefix))
        T = self.params.temp
        scores: dict[str, tuple] = {}
        for r in readings:
            scored: dict[str, tuple] = {}
            for s, l_, r_, c_ in sc.all_entries(r)[:30]:
                if s == r or self.sys.major[l_] in ('助詞', '助動詞'):
                    continue
                if s not in scored or c_ < scored[s][0]:
                    scored[s] = (float(c_), r_, self.sys.cls[l_])
            if not scored:
                continue
            base = min(v[0] for v in scored.values())
            used = sc.user.surfaces(r) if sc.user else {}
            for c in sc.rerank(r, scored, prev)[:5]:
                # 長い読みほど打つ手間が省けるので少しだけ上げる
                v = base + c.score - 150 * (len(r) - len(prefix)) - T * math.log1p(used.get(c.surface, 0))
                k = word_key(c.surface)
                if sc.ctx and k:
                    v -= (T * (self.params.w_topic * sc.topic(k) + self.params.w_base_topic * sc.base_topic(k))
                          + self.params.w_cache * sc.ctx.weights.get(k, 0.0))
                if c.surface not in scores or v < scores[c.surface][0]:
                    scores[c.surface] = (v, c.why)
        ranked = sorted(scores.items(), key=lambda kv: kv[1][0])[:n]
        return [Candidate(s, v, 0, why) for s, (v, why) in ranked]
