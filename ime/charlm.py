"""文字の並びの言語モデル（Rust の engine/src/charlm.rs が作ったファイルを読む。引き方も同じ）。"""
from array import array
from bisect import bisect_left
import struct

UNK, BOS, EOS = 0, 1, 2
MAGIC = b'KNLM1\n'


def norm_char(c: str) -> str:
    return '▁' if c.isspace() else c


class CharLm:
    def __init__(self, data: bytes):
        if not data.startswith(MAGIC):
            raise ValueError('文字の言語モデルの形ではありません')
        i = len(MAGIC)
        self.order, self.v = struct.unpack_from('<II', data, i)
        i += 8
        v = self.v
        chars = struct.unpack_from(f'<{v}I', data, i)
        i += 4 * v
        self.ids = {chr(c): k for k, c in enumerate(chars) if k >= 3}
        self.uni_p = struct.unpack_from(f'<{v}f', data, i)
        i += 4 * v
        self.uni_b = struct.unpack_from(f'<{v}f', data, i)
        i += 4 * v
        self.keys = [None, None]
        self.p, self.pq, self.b, self.bq = [None, None], [None, None], [None, None], [None, None]
        for n in range(2, self.order + 1):
            (cnt,) = struct.unpack_from('<Q', data, i)
            i += 8
            keys = array('Q')
            last = d = shift = 0
            k = 0
            while k < cnt:
                x = data[i]
                i += 1
                d |= (x & 0x7f) << shift
                if x & 0x80:
                    shift += 7
                    continue
                last += d
                keys.append(last)
                d = shift = 0
                k += 1
            self.keys.append(keys)
            self.p.append(data[i:i + cnt])
            i += cnt
            self.pq.append(struct.unpack_from('<256f', data, i))
            i += 1024
            if n < self.order:
                self.b.append(data[i:i + cnt])
                i += cnt
                self.bq.append(struct.unpack_from('<256f', data, i))
                i += 1024
            else:
                self.b.append(None)
                self.bq.append(None)
        if i != len(data):
            raise ValueError('ファイルの終わりに余りがあります')

    @classmethod
    def load(cls, path) -> 'CharLm':
        with open(path, 'rb') as f:
            return cls(f.read())

    def id(self, c: str) -> int:
        return self.ids.get(norm_char(c), UNK)

    def sizes(self) -> list:
        return [self.v] + [len(self.keys[n]) for n in range(2, self.order + 1)]

    def _find(self, n: int, key: int):
        a = self.keys[n]
        j = bisect_left(a, key)
        return j if j < len(a) and a[j] == key else None

    def _ctx_index(self, h):
        idx = h[0]
        for i in range(1, len(h)):
            idx = self._find(i + 1, idx * self.v + h[i])
            if idx is None:
                return None
        return idx

    def logp(self, hist, w: int) -> float:
        """log10 P(w | hist)。charlm.rs の logp と同じ引き方。"""
        hist = hist[max(0, len(hist) - (self.order - 1)):]
        bo = 0.0
        for s in range(len(hist) + 1):
            h = hist[s:]
            if not h:
                return bo + self.uni_p[w]
            ci = self._ctx_index(h)
            if ci is None:
                continue
            n = len(h) + 1
            j = self._find(n, ci * self.v + w)
            if j is not None:
                return bo + self.pq[n][self.p[n][j]]
            bo += self.uni_b[ci] if len(h) == 1 else self.bq[len(h)][self.b[len(h)][ci]]
        raise AssertionError

    def extend(self, hist, text: str):
        """文字列を続けて読んだときの log10 確率の和と、読んだあとの直前の文字（order − 1 まで）。"""
        h = list(hist)
        lp = 0.0
        for c in text:
            w = self.id(c)
            lp += self.logp(h, w)
            h.append(w)
            if len(h) > self.order - 1:
                del h[0]
        return h, lp
