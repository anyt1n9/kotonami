"""見本：同じ読みでも、あなたの過去の文章と、いま書いている文脈で、いちばん上の候補が変わる。

python demo.py
"""
import os
import time

from ime.analyze import Analyzer
from ime.base import BaseModel
from ime.charlm import CharLm
from ime.dictionary import SystemDictionary
from ime.engine import Context, Converter
from ime.user_model import UserModel, prev_marker

# 「あなたが前に書いた文章」の見本（この試作のために書いた短い文）
PAST_WRITING = """\
週末はホールでオーケストラの演奏を鑑賞した。指揮者の解釈が新鮮だった。
美術館で印象派の絵画を鑑賞した。ゆっくり作品を見られる平日の午前がいい。
映画を鑑賞したあと、感想をノートにまとめた。
水槽で熱帯魚を飼っている。ネオンテトラの群れを観賞するのが毎晩の楽しみだ。
水草も観賞用に育てている。水槽の照明を替えたら熱帯魚の色がきれいに見えた。
庭のバラが咲いたので、家族で花を観賞した。
アンテナの近くで電波が干渉して、ラジオに雑音が入った。
無線の干渉を減らすために周波数を変えた。電波の強さも測ってみた。
二つの波が重なると干渉して模様ができる。
今日は駅まで歩いた。帰りにパン屋に寄った。
仕事の資料をまとめて、会議の準備をした。
明日は朝から雨らしい。傘を忘れないようにする。
"""

# 基礎（一般の文章から学んだ記録）で変わる読みの見本（この試作のために書いた文。Rust の demo と同じ）。
# 「写真を」「服を」は、助詞の前の語まで見て直るもの。最後の一つは悪くなる例：百科事典の文章では「で」のあとは
# 「乾燥」が多く、「読んで」のあとの「感想」は少なすぎて数えていない。
BASE_CASES = [
    'がらすのさらにさらだをもる',
    'しょうでんりょくのせっけい',
    'あめがふってきた',
    'しゃしんをとる',
    'ふくをきる',
    'かさをさしてあるく',
    'ほんをよんでかんそうをかく',
]

CASES = [
    ('昨日はホールでピアノの演奏を', 'かんしょうした'),
    ('水槽の熱帯魚を', 'かんしょうした'),
    ('隣の無線の電波が', 'かんしょうした'),
]


def show(conv, before, reading, analyzer):
    ctx = Context.from_text(before, analyzer)
    t = time.perf_counter()
    segs = conv.convert(reading, ctx, prev=prev_marker(before))
    ms = (time.perf_counter() - t) * 1000
    print(f'  {before}［{reading}］ → {before}{"".join(s.surface for s in segs)}   ({ms:.0f} ms)')
    for s in segs:
        if len(s.candidates) > 3 and s.candidates[0].surface != s.reading:
            print('      候補：' + '  '.join(
                f'{i + 1}.{c.surface}' + (f'（{c.why}）' if c.why else '')
                for i, c in enumerate(s.candidates[:4])))


def main():
    analyzer = Analyzer()
    sysdict = SystemDictionary('data/mozc')

    lm = CharLm.load('data/base/charlm.bin') if os.path.exists('data/base/charlm.bin') else None
    base = None
    if os.path.exists('data/base/base.tsv'):
        t = time.perf_counter()
        base = BaseModel.load('data/base/base.tsv')
        print(f'（基礎の記録 {len(base.uni)} 読み・直前の語との組 {len(base.bi)}・助詞の前の語との組 {len(base.tri)}・辞書にない名詞 '
              f'{sum(len(v) for v in base.words.values())} を {time.perf_counter() - t:.2f} 秒で読み込み）\n')
        dict_only, with_base = Converter(sysdict), Converter(sysdict, base=base, lm=lm)
        print('■ 基礎（一般の文章から学んだ記録）の効き目：辞書だけ → 辞書＋基礎')
        for reading in BASE_CASES:
            print(f'  {reading} → {dict_only.convert_text(reading)} → {with_base.convert_text(reading)}')
        print('  （基礎は一般の文章の傾向なので、最後のように悪くなる読みもある。あなたの文章で学んだ読みでは、あなたの書き方が先に効く）\n')
    else:
        print('（基礎の記録がないので、辞書だけで変換します。作るときは scripts/build_base.sh）\n')

    print('■ 学習なし（辞書＋基礎）' if base else '■ 学習なし（辞書だけ）')
    plain = Converter(sysdict, base=base, lm=lm)
    for before, reading in CASES:
        show(plain, before, reading, analyzer)

    user = UserModel()
    user.learn_text(PAST_WRITING, analyzer, sysdict)
    conv = Converter(sysdict, user, base=base, lm=lm)
    print('\n■ あなたの過去の文章を学習したあと（文脈で選ぶ）')
    for before, reading in CASES:
        show(conv, before, reading, analyzer)

    print('\n■ 予測変換（「かんしょ」まで打ったところ）')
    for before, _ in CASES:
        ctx = Context.from_text(before, analyzer)
        print(f'  {before}… → ' + '  '.join(c.surface for c in conv.predict('かんしょ', ctx, 5)))


if __name__ == '__main__':
    main()
