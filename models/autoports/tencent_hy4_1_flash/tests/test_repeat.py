# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does the one-user decode program give the same bits every time? All layers. The same tokens are forced over the same positions again
and again, and every logit of every position is compared with the first round. Two ranges: before the sparse layers choose among token
groups (control) and behind it (from position 2048 on). A round rewrites the keys and latents it reads later with the same values.

  tools/djob.sh -n repeat -t 900 -- python -u tests/test_repeat.py [text] [rounds]"""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

RANGES = [(1000, 1500), (2060, 2560), (3000, 3500)]  # at most 512 long: the window layers' ring holds 1024 positions


def main(text, rounds):
    ck, tab, total = Checkpoint(), E.Tables(), {}
    with mesh("FABRIC_1D_RING", trace=100_000_000) as m:
        u = OneUser(m, Weights(m, ck), tab, range(42), bail=300_000_000, pool_blocks=256, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        g = Golden(text)
        hist = [120002, 120002] + g.tokens[: RANGES[-1][1]].tolist()

        def step(i):
            u.force(hist[i : i + 3], i)
            u.step()

        step(0)
        if u.d.stuck_report():
            sys.exit("step 0 got stuck")
        u.capture()
        at = 1
        for a, b in RANGES:
            for i in range(at, a):
                step(i)
            first, bad, t0 = None, [], time.time()
            for r in range(rounds + 1):
                x = np.zeros((b - a, 120832), np.float32)
                for i in range(a, b):
                    step(i)
                    x[i - a] = u.d.read_logits()
                if first is None:
                    first = x
                    continue
                d = np.flatnonzero((x != first).any(1))
                bad.append(len(d))
                if len(d):
                    e = np.abs(x[d] - first[d]).max(1)
                    top = (x[d].argmax(1) != first[d].argmax(1)).sum()
                    print(f"RES positions {a}-{b - 1}, round {r}: {len(d)} of {b - a} differ, first at {a + d[0]}, largest logit difference {e.max():.3f}, other top token {top}", flush=True)
            total[a] = bad
            print(f"RES {text} positions {a}-{b - 1}: {sum(n > 0 for n in bad)} of {rounds} rounds differ from the first, {sum(bad)} of {rounds * (b - a)} positions, {time.time() - t0:.0f} s", flush=True)
            at = b
            if u.d.stuck_report():
                sys.exit("got stuck")
    print("RES PASS" if not any(map(sum, total.values())) else "RES FAIL", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mixed4k", int(sys.argv[2]) if len(sys.argv) > 2 else 20)
