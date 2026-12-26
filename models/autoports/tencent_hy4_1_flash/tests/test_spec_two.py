"""What a second program over the same L1 image costs per pass (SPECULATIVE.md, "Two programs, one L1 image"): the pass alone, and followed in one trace by the
same kernels built with another define and given no items. So: sending both programs' kernels, starting and ending 110 cores, opening the fabric connections.

  python tests/test_spec_two.py [layers, 0-1]"""
import sys
import time

import numpy as np

import ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.spec.program import Verify
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

OTHER = [("SECOND", "1")]


def main(layers):
    ck, tok = Checkpoint(), np.r_[120002, 120002, np.asarray(Golden("mixed4k").tokens)].astype(int)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        one = OneUser(m, Weights(m, ck), E.Tables(ram=False, populate=False, keep_warm=0), layers, slots=4, bail=300_000_000, pool_blocks=13, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        v = Verify(one, bail=300_000_000)
        one.d.write_table(0, 0, np.array([1, 2, 3]))
        n = 4

        def two(k):
            v.d.run()
            for _ in range(k):
                v.d.run(0, OTHER)

        def logits():
            """12 passes of 4 rows with given tokens, by the trace that is set"""
            out = []
            for i in range(12):
                v.block(tok[i * n : i * n + n + 2], i * n, 0)
                v.step()
                ttnn.synchronize_device(m)
                out.append(v.read_logits()[:n].copy())
            return np.stack(out)

        v.block(tok[: n + 2], 0, 0)
        two(1)  # untraced: builds both
        one.feed += 1
        ttnn.synchronize_device(m)
        traces = {}
        for k in (0, 1, 2):
            t = ttnn.begin_trace_capture(m, cq_id=0)
            two(k)
            ttnn.end_trace_capture(m, t, cq_id=0)
            traces[k] = t
        ref, best = None, {}
        for r in range(3):
            for k, t in traces.items():
                v.trace = t
                x = logits()
                ref = x if ref is None else ref
                same = np.array_equal(x, ref)
                v.block(tok[: n + 2], 0, 0)
                v.step()
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                for _ in range(200):
                    v.step()
                ttnn.synchronize_device(m)
                ms = (time.perf_counter() - t0) / 200 * 1e3
                best.setdefault(k, []).append(ms)
                print(f"RES pass followed by {k} empty programs: {ms:.4f} ms, logits {'the same bits' if same else 'DIFFER'}", flush=True)
        a = [float(np.median(best[k])) for k in (0, 1, 2)]
        print(f"RES a second program costs {1e3 * (a[1] - a[0]):.0f} us a pass, a third one {1e3 * (a[2] - a[1]):.0f} us more; waits that gave up: {v.d.stuck(v.d.read())[:4]}", flush=True)
        for t in traces.values():
            ttnn.release_trace(m, t)
        v.trace = None
        one.close()


if __name__ == "__main__":
    a, _, b = (sys.argv[1:] or ["0-1"])[0].partition("-")
    main(range(int(a), int(b or a) + 1))
