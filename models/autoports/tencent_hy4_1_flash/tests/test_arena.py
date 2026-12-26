"""L1 images: python tests/test_arena.py. The embedding-to-head step before and after another program has used all of L1."""
import sys, time
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

with mesh("FABRIC_1D_RING") as m:
    ck = Checkpoint()
    A = Arena(m, M.PM_TOP + 4 * M.PM_GEN)
    d = D.Decode(m, ck, [(D.START, 0), (D.HEAD, 42)], weights=Weights(m, ck), bail=60_000_000, arena=A)
    d.upload()
    junk = np.random.default_rng(1).integers(0, 2**32, (4, 110, A.size // 4), np.uint32)
    A.put("junk", junk, A.size)

    def run(n):
        d.reload(791, 1000, 1)
        for _ in range(n):
            d.run()
        return d.last(M.HIST, 1024)[1 : n + 1].tolist()

    a = run(4)
    A.load("junk")
    same = bool((d.read() == junk).all())
    A.load("one")
    b = run(4)
    A.load("junk")
    A.load("one")
    ttnn.synchronize_device(m)
    t0 = time.perf_counter()
    for _ in range(20):
        A.load("junk")
        A.load("one")
    ttnn.synchronize_device(m)
    print(f"RES junk image exact: {same}; tokens {a} {b}; {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms for a full image and the decode image ({A.images['one'][1] * 16} KB per core)")
    ok = same and a == b
print("RES", "PASS" if ok else "FAIL")
sys.exit(not ok)
