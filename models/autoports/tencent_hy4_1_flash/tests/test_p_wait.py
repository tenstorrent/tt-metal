"""What it costs that all chips finish prefill's L1 load before its trace starts (tt/prefill/prefill.py, Prefill._load): one sliding-window
layer as a trace behind the load, with and without the wait, in turns. The layer's input is zeros; only times are looked at.
  python -m ...tests.test_p_wait [T]      (tools/djob.sh)"""
import sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tt.engram.engram import Tables

SIZE, N = 0x15C000, 200


def main(T, l=2):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
    from models.autoports.tencent_hy4_1_flash.tt.prefill import chain as C
    from models.autoports.tencent_hy4_1_flash.tt.prefill.device import dram
    from models.autoports.tencent_hy4_1_flash.tt.prefill.swa import Swa
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    ck = Checkpoint()
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        a = Arena(m, SIZE)
        W = Weights(m, ck).layers([l])
        page = dram(m, np.zeros((4, 16384), np.uint8), 16384)
        rings = dram(m, np.zeros((4, 32 * 40960), np.uint8), 40960)
        c = C.Chain(m, C.Fixed(m, ck, W, [l]), W, T, a.l1, a.size, {"swa": Swa(m, ck, T, a.l1, 0x1000, [l], (rings, 1, [l]), page)}, page)
        a.put("prefill", np.zeros((4, 110, 4096), np.uint32), 16384)
        a.put("decode", np.zeros((4, 110, 0x60000 // 4), np.uint32), 0x60000)
        c.inputs(np.full(T + 2, 120002, np.int32), 0, T, 0, Tables(ram=False))
        a.load("prefill")
        c.run()
        ttnn.synchronize_device(m)
        c.trace()
        t = {k: [] for k in ("wait", "no wait", "trace alone", "load alone")}
        for i in range(N + 10):  # the first 10 warm up
            for k in t:
                if k != "trace alone":
                    a.load("decode")
                else:
                    a.now = None
                    a.load("prefill")
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                if k != "trace alone":
                    a.load("prefill")
                if k == "wait":
                    ttnn.synchronize_device(m)
                if k != "load alone":
                    c.go()
                ttnn.synchronize_device(m)
                if i >= 10:
                    t[k].append((time.perf_counter() - t0) * 1e6)
    q = {k: np.percentile(v, [10, 50, 90]).round(1) for k, v in t.items()}
    print(f"RES layer {l} at {T} tokens, {N} times each, us, 10/50/90 %: " + "; ".join(f"{k} {v.tolist()}" for k, v in q.items()))
    print(f"RES SUMMARY waiting for all chips costs {q['wait'][1] - q['no wait'][1]:.1f} us per switch (medians)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 128)
