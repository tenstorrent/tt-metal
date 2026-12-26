# SPDX-License-Identifier: Apache-2.0
"""Engram token loop on the device, values: every step's rows in L1 of every chip against rows built here from the
reference (hy_ref.engram_rows + hy_ref.fp8_round_trip on the checkpoint's own rows), for real token sequences, pad ids
at the start included; several programs in one loop, a prefill-like gap, inactive rows, a row the host overrides, a kept
row, release of a waiting kernel. The kernel sums all received words of every step, starting with the last written.
djob.sh -- python tests/test_engram_loop.py [tables dir]"""
import sys

import numpy as np
import torch

from models.autoports.tencent_hy4_1_flash.ref import hy_ref
from models.autoports.tencent_hy4_1_flash.tools.probes import common as P
from models.autoports.tencent_hy4_1_flash.tools.probes.loop_rig import E, Rig, checksum

GOLD = "/home/ttuser/bringup-hy41-opus56/work/goldens"
TEXTS = ("agentic", "code", "reason", "mixed4k")
torch.set_num_threads(4)
cfg, ck = hy_ref.load_cfg(), hy_ref.Checkpoint()
PAD = cfg.eng_pad


class Reference:
    """rows of (t2, t1, t0) triples without the code under test"""

    def __init__(self):
        self.l = (1, 11, 21, 31)
        p = [f"model.layers.{l}.engram_layer." for l in self.l]
        self.lut = [ck.raw(a + "lookup_table") for a in p]
        self.w = [torch.stack([ck.raw(a + f"lookup_per_head_norms.{h}.weight").float() for h in range(16)]) for a in p]
        self.name = [a + "multi_head_embedding.embedding.weight" for a in p]

    def vectors(self, triples):
        """[n,3] -> bf16 bits [4][n,1536] and the raw rows' bytes [4][n,16,98]"""
        t = torch.as_tensor(np.asarray(triples)).long()
        vec, raw = [], []
        for i, l in enumerate(self.l):
            ids = torch.stack([hy_ref.engram_rows(cfg, x, l, self.lut[i])[2] for x in t])
            x = ck.rows(self.name[i], ids.flatten())
            e = hy_ref.fp8_round_trip(x.float())
            a = x.abs().amax(-1)  # bf16: the scale is a function of it
            codes = (e / (a.float().clamp(min=1e-12) / 448)[:, None]).to(torch.float8_e4m3fn)
            b = torch.cat([codes.view(torch.uint8), a.view(torch.uint8).view(-1, 2)], -1)
            # the packed code of a value that rounds to zero keeps its sign, the round trip may not: compare as values
            raw.append(b.view(-1, 16, 98).numpy())
            v = hy_ref.rms(e.view(-1, 16, 96), self.w[i], torch.finfo(torch.float32).eps).flatten(1).to(torch.bfloat16)
            vec.append(v.view(torch.int16).numpy().astype(np.uint16))
        return vec, raw


def expected(tables, fmt, triples, users, active):
    """what the host must have sent for one step, [4][bytes], after checking it against the reference"""
    out = []
    for i in range(4):
        out.append(np.zeros((3072 if fmt else 1568) * users, np.uint8))
    for b in range(users):
        if b not in active:
            continue
        r = tables.tiles(triples[b], 1, 1)[:, 0].reshape(4, 96, 16) if fmt else tables.raw(triples[b], 1)[:, 0]
        for i in range(4):
            if fmt:
                out[i].view(np.uint16).reshape(96, users, 16)[:, b] = r[i]
            else:
                out[i].reshape(users, 16, 98)[b] = r[i]
    return out


def compare_with_reference(tables, ref, fmt, triples):
    """the library's rows of all triples against the reference"""
    vec, raw = ref.vectors(triples)
    n = bad = ties = 0
    for j, t in enumerate(triples):
        got = tables.tiles(t, 1, 1)[:, 0].reshape(4, 1536) if fmt else tables.raw(t, 1)[:, 0]
        for i in range(4):
            if fmt:
                d = np.abs(got[i].astype(np.int32) - vec[i][j].astype(np.int32))
                bad += int(((d > 1) & ((got[i] | vec[i][j]) & 0x7FFF != 0)).sum())
                ties += int((d == 1).sum())
            else:
                zero = ((got[i] & 0x7F) == 0) & ((raw[i][j] & 0x7F) == 0)
                bad += int(((got[i] != raw[i][j]) & ~zero).sum())
            n += got[i].size
    assert bad == 0 and ties < 1e-3 * n, (bad, ties, n)
    return n, ties


def main():
    tables = E.Tables(sys.argv[1] if len(sys.argv) > 1 else E.TABLES, ram=False, threads=8, keep_warm=0)
    ref = Reference()
    texts = [np.load(f"{GOLD}/{t}/tokens.npy").astype(np.int32) for t in TEXTS]
    S = 200  # steps per program
    with P.mesh() as m:
        for users, fmt, pull, slots in ((1, E.TILE, 0, 1), (16, E.TILE, 0, 1), (1, E.RAW, 0, 2), (16, E.RAW, 0, 1), (1, E.TILE, 1, 1), (16, E.TILE, 1, 2)):  # fmt: skip
            r = Rig(m, tables, fmt, pull, slots, checks=S, tokens=S)
            # row b follows text b % 4 from position 0 (pad ids before it) or from inside the text
            pos = [0 if b < 4 else 40 * b for b in range(users)]
            seqs = [np.concatenate([[PAD, PAD], texts[b % 4]])[pos[b] :] for b in range(users)]
            hist = [list(seqs[b][:3]) for b in range(users)]
            nxt = [3] * users
            active = set(range(users))
            seen, wrong, last = [], 0, {}
            for prog in range(3):
                mode = [int(b in active) for b in range(users)]
                if prog == 1 and users > 1:  # rows 2 and 9 idle, row 5 moved by the host, the others keep their history
                    active -= {2, 9}
                    mode = [0 if b in (2, 9) else 2 for b in range(users)]
                    mode[5], hist[5], nxt[5] = 1, list(texts[1][500:503]), 0
                    seqs[5] = texts[1][503:]
                elif prog == 1:
                    mode = [2]
                last3 = [hist[b] if mode[b] == 1 else [7, 7, 7] for b in range(users)]  # a kept row must ignore these
                toks = np.full((S, 16), 0x1FFFF, np.int32)
                for b in active:
                    toks[:, b] = seqs[b][nxt[b] : nxt[b] + S]
                r.start(S, 20, users, last3, mode, publisher=(prog + users) % 4, check=True, tokens=toks)
                res = r.result()
                want = []
                for s in range(S + 1):
                    if s:
                        for b in active:
                            hist[b] = hist[b][1:] + [int(toks[s - 1, b])]
                    seen += [tuple(hist[b]) for b in active][:: max(1, users // 2)]
                    e = expected(tables, fmt, hist, users, active)
                    if len(active) < users:  # rows not in use keep what was there: their bytes are the last ones of that slot
                        for i in range(4):
                            a, z = e[i], last[(r.first + s) % slots][i]
                            if fmt:
                                a, z = a.view(np.uint16).reshape(96, users, 16), z.view(np.uint16).reshape(96, users, 16)
                                a[:, [2, 9]] = z[:, [2, 9]]
                            else:
                                a, z = a.reshape(users, 16, 98), z.reshape(users, 16, 98)
                                a[[2, 9]] = z[[2, 9]]
                    want.append(checksum(e))
                    last[(r.first + s) % slots] = e
                for b in active:
                    nxt[b] += S
                for c, w in enumerate(res):
                    assert int(w[0]) == 1 and int(w[3]) == r.seq, w[:4]
                    bad = [s for s in range(S + 1) if int(w[4624 + s]) != want[s]]
                    wrong += len(bad)
                    if bad:
                        print(f"chip {c} program {prog}: wrong sums at steps {bad[:8]}")
                got = r.loop.tokens(r.seq)
                assert (got[:users] == toks[-1, :users]).all()
            n, ties = compare_with_reference(tables, ref, fmt, seen[:: max(1, len(seen) // 300)])
            print(f"{users} users {'tile' if fmt else 'raw'} {'pull' if pull else 'push'} slots {slots}: 3 programs x {S + 1} feeds x 4 "
                  f"chips, wrong sums {wrong}; {n} values against the reference, 0 wrong, {ties} rounding ties", flush=True)  # fmt: skip
            assert wrong == 0
            r.close()
        # a kernel that waits for rows which never come is released by abort()
        r = Rig(m, tables, E.TILE)
        r.start(10**6, 20, 1, [[1, 2, 3]])
        import time

        time.sleep(0.3)
        r.loop.abort()
        res = r.result()
        assert all(int(w[0]) == 2 for w in res)
        print("abort: all four kernels left their wait, last feeds", [int(w[3]) for w in res])
        r.close()
    print("PASSED")


main()
