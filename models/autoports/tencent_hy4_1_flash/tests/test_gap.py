# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""One user: where a step's time goes, item by item, at the contexts of the run spec (DESIGN.md, "The gap to the floor, one user").

  python tests/test_gap.py OUT.npz [contexts, default 4096,32768,131072,1048576]     (tools/djob.sh)

131,072 tokens of the 1M text are read by prefill. Up to there the contexts are real; 1,048,576 repeats the blocks 8 times in the page table, so there the cut among the groups is always a tie.
`tie`: 131,072 made of the first 16,384 tokens, 8 times: what ties cost. At every context: 3 times 200 free steps (host's clock); the step from the token chosen to the next step's
first input (two traces back to back, root's clock); then the same step cut behind every layer, and of each run the time stamps of all cores (a core keeps those of its last four items; a sparse
layer's cores and lanes those of the last eight). OUT: per context c: ms_c [3], between_c [repeats, 3] (HEAD's token, START begins, START's input sent: ticks), stamps_c [cuts, 4 chips, 110 cores,
256], cuts_c, dsa_c [cuts, 4, 24, 48], lane_c [cuts, 4, 2, 4]: of each cut's last sparse layer; items [n, 2]."""
import os
import sys
import time

import numpy as np
import ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode.program import DSA, HEAD, START, M, S

LONG, P, SLOT = "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz", 131072, 2


def main(out, todo):
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ.setdefault("HY41_PREFILL", "2048")
    os.environ["HY41_POOL_TOKENS"], os.environ["HY41_SPEC"] = str(P + 2048), "0"
    ids, bad, res = np.r_[[PAD_ID, PAD_ID], np.load(LONG)["body"][: P + 8]].astype(np.int32), 0, {}
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        u, d, t0 = b.u, b.u.d, time.time()
        own = np.arange(1, 1 + P // 256)
        b.write_pages(SLOT, 0, np.r_[own, P // 256 + 1])
        for at in range(0, P, 2048):
            b.prefill(SLOT, ids[at : at + 2050], at, at + 2048, "none", None)
        ttnn.synchronize_device(m)
        items = [(int(k), int(l)) for k, l in d.items]
        n = len(items)
        assert items[0][0] == START and items[-1][0] == HEAD
        cuts = [i + 1 for i in range(2, n) if i + 1 == n or items[i + 1][1] != items[i][1]]
        print(f"RES {P} tokens read, {time.time() - t0:.0f} s; {n} items, {len(cuts)} cuts, the first behind {cuts[0]}", flush=True)
        short = None

        def words(chips=(0, 1, 2, 3)):
            ttnn.synchronize_device(m)
            return np.stack([ttnn.to_torch(ttnn.get_device_tensors(d.l1)[c]).numpy().reshape(110, -1).view(np.uint32) for c in chips])

        for name, ctx, table in [(str(c), c, np.resize(own, 4096)) for c in todo] + [("tie", P, np.resize(own[:64], 4096))]:
            d.write_table(SLOT, 0, table)
            ms = []
            for _ in range(3):  # they write behind ctx - 256: blocks that the next context does not need intact
                u.force(ids[ctx % P + 100 : ctx % P + 103] if ctx < P else [11, 12, 13], ctx - 250, SLOT)
                for _ in range(8):
                    u.step()
                ttnn.synchronize_device(m)
                t = time.perf_counter()
                for _ in range(200):
                    u.step()
                ttnn.synchronize_device(m)
                ms.append((time.perf_counter() - t) / 200 * 1e3)
            print(f"RES context {name}: {' '.join(f'{x:.3f}' for x in ms)} ms per step", flush=True)
            force = lambda: u.force([11, 12, 13], ctx - 5, SLOT)
            between = []
            for _ in range(5):
                b.arena.now = None
                force()
                if short is None:  # a step's first items as a trace of their own: they do not overwrite the stamps of the step before
                    d.run(cuts[0])
                    ttnn.synchronize_device(m)
                    short = ttnn.begin_trace_capture(m, cq_id=0)
                    d.run(cuts[0])
                    ttnn.end_trace_capture(m, short, cq_id=0)
                    b.arena.now = None
                    force()
                u.step()
                u.step()
                ttnn.execute_trace(m, short, cq_id=0, blocking=False)
                w = words((0,))[0, d.ix[d.r.root]]
                it = int(w[(M.STATE + 28) // 4]) - cuts[0]  # START of the short one; the head is the item before it. It has no head and publishes no feed
                at = lambda i, k: int(w[(M.STAMPS + (i % 4) * 64) // 4 + k])
                between.append([at(it - 1, 0), at(it, 8), at(it, 9)])
            x = np.array(between, np.int64)
            print(f"RES   token chosen -> next step begins, us: {np.round((x[:, 1] - x[:, 0] & 0xFFFFFFFF) / 1350, 1).tolist()}; -> its input sent: {np.round((x[:, 2] - x[:, 1] & 0xFFFFFFFF) / 1350, 1).tolist()}", flush=True)
            st, ds, ln = [], [], []
            dc, lc = [d.ix[c] for c in d.r.d], [d.ix[c] for c in d.r.lanes]
            for k in cuts:
                b.arena.now = None  # the image again: all counts from zero
                force()
                d.run(k)
                u.feed += k == n  # the head has published the next feed
                w = words()
                if g := d.stuck(w):
                    bad += 1
                    print("RES WRONG waits gave up", g[:3], flush=True)
                q = sum(x[0] == DSA for x in items[:k]) - 1 & 7
                st.append(w[:, :, M.STAMPS // 4 :][:, :, :256].copy())
                ds.append(w[:, dc, (S.DBLK + S.STAMPS) // 4 + q * 48 :][:, :, :48].copy())
                ln.append(w[:, lc, (S.LBLK + S.L_STAMPS) // 4 + q * 4 :][:, :, :4].copy())
            b.arena.now = None
            r = lambda k, i, j: int(st[k][0, d.ix[d.r.root], (i % 4) * 16 + j])
            took = np.zeros(n)
            for k, c in enumerate(cuts):
                f = [r(k, i, 0 if items[i][0] == HEAD else 7) if i else r(k, 0, 9) for i in range(max(0, c - 4), c)]
                for j in range(1, len(f)):
                    took[max(0, c - 4) + j] = (f[j] - f[j - 1] & 0xFFFFFFFF) / 1350
            gap = np.median((x[:, 2] - x[:, 0] & 0xFFFFFFFF) / 1350)
            total = took.sum() + gap
            res |= {f"ms_{name}": np.array(ms), f"between_{name}": x, f"stamps_{name}": np.stack(st), f"dsa_{name}": np.stack(ds), f"lane_{name}": np.stack(ln), f"took_{name}": took}
            np.savez(out, items=np.array(items), cuts=np.array(cuts), **res)
            print(f"RES   sum of the items {took.sum():.0f} us + {gap:.0f} between = {total / 1e3:.3f} ms, measured {np.median(ms):.3f}: {100 * (total / 1e3 / np.median(ms) - 1):+.2f} %", flush=True)
            for kind, what in enumerate(("window attention", "sparse attention", "experts", "dense", "start", "engram", "head")):
                v = [took[i] for i in range(1, n) if items[i][0] == kind]
                if v:
                    print(f"RES   {what:17s} {len(v):2d} items, {sum(v):7.1f} us, {min(v):.1f} to {max(v):.1f}", flush=True)
        if short is not None:
            ttnn.release_trace(m, short)
        b.close()
    print("RES", "FAIL" if bad else "done", flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "4096,32768,131072,1048576").split(",")])
