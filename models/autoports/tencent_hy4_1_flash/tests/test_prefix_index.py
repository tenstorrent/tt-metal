# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Window snapshots kept for the next request (tt/prefix_index.py), with the server's 48 entries, blocks of 256 and a snapshot every 16,384 tokens. Host only.

  python tests/test_prefix_index.py [old]     old: without the limit for spare snapshots, as up to b65827b9127; users x tokens have to fail then"""
import sys

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.prefix_index import BlockHashes, PrefixIndex

BLOCK, EVERY, ENTRIES, CHUNK = 256, 16384, 48, 2048
OLD = "old" in sys.argv[1:]


class Host:
    """the adapter's calls for one request after the other: clip, take, saves inside, at the prompt's and the reply's end; every entry holds what was saved there"""

    def __init__(self):
        self.p, self.mem, self.read = PrefixIndex(BLOCK, ENTRIES), {}, 0
        if OLD:
            self.p.SPARE = ENTRIES

    def save(self, h, pos, inner):
        d = h.at(pos)
        if pos > 0 and not self.p.known(d, inner):
            e = self.p.reserve(d, pos, inner)
            if e is not None:
                self.mem[e] = d

    def run(self, ids, reply):
        """-> tokens taken from the cache"""
        self.p.tick()
        n = len(ids)
        hit = self.p.clip(ids.tolist(), (n - 1) // BLOCK * BLOCK)
        h = BlockHashes(BLOCK)
        h.extend(ids)
        if hit:
            e = self.p.take(h.at(hit), hit)
            assert self.mem[e] == h.at(hit), "an entry holds another text's window"
        for at in range(hit, n, CHUNK):
            end = min(at + CHUNK, n)
            if end < n and end // EVERY > at // EVERY:
                self.save(h, end // BLOCK * BLOCK, True)
        self.save(h, (n - 1) // BLOCK * BLOCK, False)
        full = np.concatenate([ids, reply])
        h.extend(full)
        self.save(h, len(full) // BLOCK * BLOCK, False)
        self.p.pair(h.at((n - 1) // BLOCK * BLOCK), h.at(len(full) // BLOCK * BLOCK))
        self.read += n - hit
        assert len(set(e for e, _ in self.p.lru.values())) == len(self.p.lru) and len(self.p.lru) + len(self.p.free) == ENTRIES and self.p.spare <= set(self.p.lru)
        return hit


def main():
    rng, bad = np.random.default_rng(5), []
    text = lambda n: rng.integers(0, 120000, n, dtype=np.int32)

    def check(name, ok, note):
        print(f"RES {name}: {'ok' if ok else 'WRONG'}, {note}", flush=True)
        if not ok:
            bad.append(name)

    for users, n, keep in [(u, n, k) for k in (False, True) for u, n in ((8, 118784), (16, 94208), (16, 32768), (12, 131072 - 8192))]:
        h = Host()
        for _ in range(60):  # a server that has been in use: no entry is free
            h.run(text(int(rng.integers(300, 40000))), text(300))
        x = [text(n) for _ in range(users)]
        for turn in range(4):
            said = [text(700) for _ in x]
            hits = [h.run(v, r) for v, r in zip(x, said)]
            if turn:
                check(f"{users} users x {n}, {'whole reply kept' if keep else 'thinking dropped'}, turn {turn + 1}", min(hits) >= len(x[0]) - 1500, f"from the cache {min(hits)} to {max(hits)} of {len(x[0])}")
            x = [np.concatenate([v, r, text(1200)] if keep else [v, text(1200)]) for v, r in zip(x, said)]  # thinking dropped: the next prompt parts from the last one's end
    h = Host()
    head = text(40000)
    for u in range(6):
        hit = h.run(np.concatenate([head, text(20000)]), text(300))
        if u:
            check(f"shared beginning of 40,000 tokens, user {u + 1}", hit == 32768, f"from the cache {hit}")
    print("RES", "FAIL" if bad else "PASS", flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
