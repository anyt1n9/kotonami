"""システム辞書：Mozc のオープンソース版の辞書（約 128 万語）と、品詞どうしのつながりのコスト。

辞書の 1 行は「読み \\t 左 ID \\t 右 ID \\t コスト \\t 表記」。コストは小さいほど出やすい。
つながりのコストは conn[左の語の右 ID, 右の語の左 ID]（Mozc の gen_connection_data.py と同じ並び）。
ライセンス：Mozc は BSD-3-Clause、辞書は IPAdic と沖縄辞書（data/mozc/README.txt）。
"""
from __future__ import annotations

import bisect
import os
import pickle

import numpy as np

Entry = tuple  # (surface, lid, rid, cost)


class SystemDictionary:
    def __init__(self, data_dir: str) -> None:
        cache = os.path.join(data_dir, 'entries.pkl')
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                self.entries, self.pos_names = pickle.load(f)
        else:
            self.entries = {}
            for i in range(10):
                with open(os.path.join(data_dir, f'dictionary{i:02d}.txt'), encoding='utf-8') as f:
                    for line in f:
                        r, lid, rid, cost, s = line.rstrip('\n').split('\t')[:5]
                        self.entries.setdefault(r, []).append((s, int(lid), int(rid), int(cost)))
            for v in self.entries.values():
                v.sort(key=lambda e: e[3])
            with open(os.path.join(data_dir, 'id.def'), encoding='utf-8') as f:
                self.pos_names = [line.rstrip('\n').split(' ', 1)[1] for line in f]
            with open(cache, 'wb') as f:
                pickle.dump((self.entries, self.pos_names), f, protocol=pickle.HIGHEST_PROTOCOL)

        conn_cache = os.path.join(data_dir, 'conn.npy')
        if os.path.exists(conn_cache):
            self.conn = np.load(conn_cache)
        else:
            with open(os.path.join(data_dir, 'connection_single_column.txt'), encoding='utf-8') as f:
                data = np.array(f.read().split(), dtype=np.int32)
            n = int(data[0])
            self.conn = data[1:].reshape(n, n)
            self.conn[0, 0] = 0
            np.save(conn_cache, self.conn)

        self.noun_id = self.pos_names.index('名詞,一般,*,*,*,*,*')
        # 品詞の大分類（名詞・動詞・助詞…）と、学習の回数を分ける粗い分類（analyze.ipadic_class）
        self.major = [p.split(',', 1)[0] for p in self.pos_names]
        from .analyze import ipadic_class
        self.cls = [ipadic_class(p) for p in self.pos_names]
        # 数（一・二・十・百 など）と助数詞（匹・頭・台・回 など）の品詞
        self.num = [p.startswith('名詞,数,') and '区切り文字' not in p for p in self.pos_names]
        self.ctr = [p.startswith('名詞,接尾,助数詞,') for p in self.pos_names]
        self.num_ids = [i for i, x in enumerate(self.num) if x]
        self.ctr_ids = [i for i, x in enumerate(self.ctr) if x]
        self.max_key_len = 24
        self._sorted = sorted(self.entries)

    def lookup(self, reading: str) -> list[Entry]:
        return self.entries.get(reading, [])

    def has(self, reading: str, surface: str) -> bool:
        return any(e[0] == surface for e in self.entries.get(reading, ()))

    def readings_with_prefix(self, prefix: str, max_extra: int = 8):
        """prefix で始まる読みを返す（予測変換用）。"""
        i = bisect.bisect_left(self._sorted, prefix)
        limit = len(prefix) + max_extra
        while i < len(self._sorted) and self._sorted[i].startswith(prefix):
            r = self._sorted[i]
            if len(r) <= limit:
                yield r
            i += 1
