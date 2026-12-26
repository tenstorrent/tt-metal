# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""One-user decode past position 2048: which stage of a sparse layer is the first that is not the same every time? The first layers only.
The same tokens are forced again and again over positions 2060-2559; where the logits differ from the first round, the L1 of the last sparse
layer's cores is read, then the same step is repeated until the logits are those of the first round, and read again. Both states are compared
region by region, and the choice of each is checked against the host's own choice from the scores in L1.

  tools/djob.sh -n choice -t 600 -- python -u tests/test_choice.py [last layer] [rounds] [text]"""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M, S
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

K, HUB = S.K, S.HUB
# in the order of the data's way: name, offset, bytes, cores
REGIONS = [("sums in", S.SUMIN, 8192, range(20)), ("sums out", S.SUMOUT, 1024, range(20)), ("latent row", S.ROW, 1152, range(K)), ("index query", S.QIDX, 4096, range(K)),
           ("head weights", S.WTILE, 1024, range(K)), ("qv", S.QV, 36864, range(K)), ("scores", S.SCORES, 256, range(K)), ("own histogram", S.HOWN, 1024, range(K)),
           ("histograms in", S.HIN, K * 1024, [HUB]), ("histogram of the chip", S.HSUM, 1024, [HUB]), ("histograms of the chips", S.HXIN, 8192, [HUB]),
           ("histogram of all", S.HTOT, 1024, [HUB]), ("cut", S.CUT, 32, range(K)), ("candidates in", S.AMBIN, K * S.AMBS, [HUB]), ("candidates of the chips", S.AXIN, 8 * S.AXS, [HUB]),
           ("lists in", S.SELIN, K * S.SELS, [HUB]), ("header", S.HDR2, 8, range(K)), ("list", S.LST, 640, range(K)), ("sums per head out", S.OOUT, 4096, range(17))]  # fmt: skip


def blocks(u):
    """-> uint32 [chip, K core, words]: the sparse layers' block"""
    ix = [u.d.ix[c] for c in u.d.r.d]
    a = S.DBLK // 4
    return np.stack([ttnn.to_torch(t).numpy().reshape(110, -1)[ix, a : a + S.SIZE // 4].copy().view(np.uint32) for t in ttnn.get_device_tensors(u.d.l1)])


def host_choice(x, pos):
    """the best 511 groups from the scores in L1 -> per chip the set of (block, group in block), and the scores around the cut"""
    own, all_ = pos >> 2, []
    for h in range(4):
        n = (own + 3 - h) >> 2
        nb = (n + 15) >> 4
        for me in range(K):
            batches = ((max(nb - me + K - 1, 0) // K if nb > me else 0) + 3) >> 2
            for i in range(batches):
                for w in range(64):
                    g = ((me + ((i << 2) + ((w & 1) << 1) + (w >> 5)) * K) << 4) + (w & 14) + (w >> 4 & 1)
                    if g < n:
                        all_.append((int(x[h, me, (S.SCORES + i * 256) // 4 + w]), -(g * 4 + h), h, g))
    all_.sort(reverse=True)
    best = [set() for _ in range(4)]
    for _, _, h, g in all_[: S.PRIOR]:
        best[h].add(g)
    y = [a[0] for a in all_]
    return best, y, len(all_)


def check(name, x, pos):
    best, y, n = host_choice(x, pos)
    f = lambda v: np.uint32(v).view(np.float32) - 96
    print(f"RES   {name}: {n} groups, scores {f(y[-1]):.3f} to {f(y[0]):.3f}, at the cut {f(y[S.PRIOR - 1]):.4f} | {f(y[S.PRIOR]) if n > S.PRIOR else 0:.4f}, equal scores {n - len(set(y))}")
    own = pos >> 2
    for h in range(4):
        m = int(x[h, HUB, S.HDR2 // 4])
        l = [int(v) for v in x[h, HUB, S.LST // 4 :][:m]]
        mine = (own & 3) == h
        got = {(v // 16 - 1) * 16 + v % 16 for v in (l[:-1] if mine else l)}  # block c of the text is block c + 1 of the pool
        cut = x[h, HUB, S.CUT // 4 :][:8]
        print(f"RES     chip {h}: {m} in the list ({len(best[h]) + mine} right), missing {sorted(best[h] - got)[:6]}, too many {sorted(got - best[h])[:6]}; cut lo {f(cut[0]) if cut[0] else 0:.4f} hi {hex(cut[1])} shift {cut[2]} candidates {cut[4]} wanted {cut[5]} tie {cut[6]}"
              + ("" if all((x[h, c, S.CUT // 4 :][:8] == cut).all() for c in range(K)) else "; CUT DIFFERS BETWEEN THE CORES"))  # fmt: skip


def main(last, rounds, text):
    ck, tab = Checkpoint(), E.Tables()
    A, Z = 2060, 2560
    with mesh("FABRIC_1D_RING", trace=100_000_000) as m:
        u = OneUser(m, Weights(m, ck), tab, range(last + 1), bail=300_000_000, pool_blocks=256, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        hist = [120002, 120002] + Golden(text).tokens[:Z].tolist()

        def step(i):
            u.force(hist[i : i + 3], i)
            u.step()

        step(0)
        if u.d.stuck_report():
            sys.exit("step 0 got stuck")
        u.capture()
        for i in range(1, A):
            step(i)
        first, seen, shown = np.zeros((Z - A, 120832), np.float32), {}, 0
        for r in range(rounds + 1):
            bad = []
            for i in range(A, Z):
                step(i)
                x = u.d.read_logits()
                if r == 0:
                    first[i - A] = x
                    continue
                if (x == first[i - A]).all():
                    continue
                bad.append(i)
                if len(bad) == 1 and shown < 6:
                    shown += 1
                    ttnn.synchronize_device(m)
                    a = blocks(u)
                    for again in range(1, 60):
                        step(i)
                        if (u.d.read_logits() == first[i - A]).all():
                            break
                    ttnn.synchronize_device(m)
                    b = blocks(u)
                    print(f"RES round {r}, position {i} differs, largest logit difference {np.abs(x - first[i - A]).max():.3f}; as in round 0 after {again} more tries", flush=True)
                    for name, off, size, cores in REGIONS:
                        d = [(h, c) for h in range(4) for c in cores if (a[h, c, off // 4 :][: size // 4] != b[h, c, off // 4 :][: size // 4]).any()]
                        print(f"RES   {name:24s} {'same' if not d else f'differs on {len(d)} of {4 * len(cores)} (chip, core): {d[:8]}'}")
                    check("differing", a, i)
                    check("as in round 0", b, i)
                    sys.stdout.flush()
            if r:
                print(f"RES round {r}: {len(bad)} of {Z - A} positions differ, first {bad[:12]}", flush=True)
        if u.d.stuck_report():
            sys.exit("got stuck")
    print("RES done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 1, int(a[1]) if len(a) > 1 else 20, a[2] if len(a) > 2 else "mixed4k")
