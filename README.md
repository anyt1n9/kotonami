# 日本語入力（仮）— 変換エンジンの試作

自分の文章と、いま書いている文脈から、合う漢字を変換の一番上に出す。設計と結果は [DESIGN.md](DESIGN.md)。

## ファイル

| ファイル | 中身 |
|---|---|
| `ime/dictionary.py` | システム辞書（Mozc のオープンソース版、約 128 万語）と、品詞どうしのつながりのコスト |
| `ime/analyze.py` | 文章を読み（打つときのひらがな）と表記に分ける（SudachiPy） |
| `ime/user_model.py` | あなたの書き方を覚える（頻度・直前の語・話題・自分の辞書）。保存・消す |
| `ime/engine.py` | 変換（1 段目：区切り方、2 段目：候補の並べ直し）と予測変換 |
| `demo.py` | 見本：同じ「かんしょう」が文脈で 鑑賞・観賞・干渉 に変わる |
| `evaluate.py` | 精度を測る（辞書だけ／学習／文脈／打ちながら学ぶ） |
| `tune.py` | 強さを 1 つずつ動かして合わせる（調整用の文章だけを使う） |

## 動かし方

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/fetch_data.sh          # 辞書を data/mozc に取ってくる（約 60MB。初回の読み込みで写しを作る）
.venv/bin/python demo.py
.venv/bin/python evaluate.py --train 自分の文章1.md 自分の文章2.txt --test 学習に使っていない文章.md
.venv/bin/python tune.py --train 自分の文章1.md --dev 調整用の文章.md   # 強さを合わせる（試験の文章は渡さない）
```

使い方（コードから）：

```python
from ime.analyze import Analyzer
from ime.dictionary import SystemDictionary
from ime.engine import Context, Converter
from ime.user_model import UserModel, prev_marker

a, d, u = Analyzer(), SystemDictionary('data/mozc'), UserModel()
u.learn_text(open('自分の文章.txt').read(), a, d)   # 自分の文章から学ぶ
conv = Converter(d, u)
before = '水槽の熱帯魚を'                           # カーソルの前の文章
segs = conv.convert('かんしょうした', Context.from_text(before, a), prev=prev_marker(before))
print(''.join(s.surface for s in segs))             # 観賞した
print([(c.surface, c.why) for c in segs[0].candidates[:3]])
u.save('学習.json')                                 # PC の中に保存（本番では暗号化する）
```

## ライセンス

| 使うもの | ライセンス |
|---|---|
| Mozc のオープンソース版の辞書・つながりのコスト（`scripts/fetch_data.sh` で取ってくる。リポジトリには入れない） | Mozc：BSD-3-Clause、辞書：IPAdic のライセンス・沖縄辞書（パブリックドメイン）。全文は取ってきた `data/mozc/LICENSE`・`README.txt` |
| SudachiPy・SudachiDict core | Apache-2.0 |

このリポジトリ自体のライセンスはまだ決めていない（決めるまでは、ほかの人が使う・配ることは許していない状態）。
決めるときは、上の 2 つと合うものを選び、配布するものには 2 つの全文を同梱する。
