"""見本：同じ読みでも、あなたの過去の文章と、いま書いている文脈で、いちばん上の候補が変わる。

python demo.py
"""
import time

from ime.analyze import Analyzer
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

    print('■ 学習なし（辞書だけ）')
    plain = Converter(sysdict)
    for before, reading in CASES:
        show(plain, before, reading, analyzer)

    user = UserModel()
    user.learn_text(PAST_WRITING, analyzer, sysdict)
    conv = Converter(sysdict, user)
    print('\n■ あなたの過去の文章を学習したあと（文脈で選ぶ）')
    for before, reading in CASES:
        show(conv, before, reading, analyzer)

    print('\n■ 予測変換（「かんしょ」まで打ったところ）')
    for before, _ in CASES:
        ctx = Context.from_text(before, analyzer)
        print(f'  {before}… → ' + '  '.join(c.surface for c in conv.predict('かんしょ', ctx, 5)))


if __name__ == '__main__':
    main()
