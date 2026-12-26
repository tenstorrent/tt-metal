# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the early start of a chunk gives (tt/prefill/chain.py: two traces, the later engram layers' rows sent between them), ways in turns on one opening.

  python -u tests/test_p_late.py [size] [rounds]      (tools/djob.sh)

Every round runs each way once, on the same 2048 tokens of long32k at start 0 (other tokens in the next round), the boards idle before it. ms from there until
they are idle again, and until the host is through:
  one    one trace, all rows sent before it (as in 6ccbcdf5d03, with the present layout of the rows)
  two    two traces, all rows sent before the first
  late   two traces, the later rows behind the first (what the server does)
  boards, boards2   one trace or two with everything in DRAM already: the boards alone"""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE = 0x15A400
WAYS = ("one", "two", "late", "boards", "boards2")


def main(T, rounds):
    ck, tab = Checkpoint(), E.Tables()
    text = np.r_[[120002, 120002], np.asarray(Golden("long32k").tokens)].astype(np.int32)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=64, arena=arena)
        u.d.write_table(0, 0, np.arange(1, 49))
        p = Prefill(m, ck, W, tab, u.d, arena, (T,))
        p.capture()
        c = p.chains[T]
        two, cut = c.tids, c.cut
        c.cut = 0
        c.trace()
        one, c.cut = c.tids, cut
        assert len(one) == 1 and len(two) == 2
        p._load()
        ms, host = {w: [] for w in WAYS}, {w: [] for w in WAYS}
        for r in range(rounds + 1):
            at = r * 997 % (len(text) - T - 2)
            for w in np.roll(WAYS, r):
                c.tids = one if w in ("one", "boards") else two
                put = lambda: c.inputs(text[at : at + T + 2], 0, T, 0, tab, late=w == "late")
                if w.startswith("boards"):
                    put()
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                if not w.startswith("boards"):
                    put()
                c.go()
                t1 = time.perf_counter()
                ttnn.synchronize_device(m)
                if r:  # the first round warms up
                    ms[w].append((time.perf_counter() - t0) * 1e3), host[w].append((t1 - t0) * 1e3)
        q = lambda v: f"median {np.median(v):.1f}, {min(v):.1f} to {max(v):.1f}"
        for w in WAYS:
            print(f"RES SUMMARY {T} tokens, {w}: {q(ms[w])} ms; host through: {q(host[w])}", flush=True)
        for a, b in (("one", "late"), ("two", "late"), ("one", "two"), ("boards", "boards2")):
            d = np.array(ms[a]) - np.array(ms[b])
            print(f"RES {T} tokens, {a} - {b} in the same round: median {np.median(d):.1f}, mean {d.mean():.2f} +- {d.std(ddof=1) / len(d) ** 0.5:.2f} ms, positive in {(d > 0).sum()} of {len(d)}", flush=True)
        u.close()
    print("RES PASS")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(a[0] if a else 2048, a[1] if len(a) > 1 else 40)
