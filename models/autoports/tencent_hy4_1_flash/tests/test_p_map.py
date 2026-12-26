"""Prefill's L1 maps on the host: builds every stage of the chain for a chunk size with a stand-in for ttnn (no boards are opened), so
that the region checks of frame.py run.  python -m ...tests.test_p_map [T ...]"""
import sys, traceback
from unittest.mock import MagicMock

import numpy as np

fake = MagicMock()
fake.Tile = lambda s: MagicMock(get_tile_size=lambda f: 1088)
sys.modules["ttnn"] = fake
from models.autoports.tencent_hy4_1_flash.tools.probes import common

common.noc = lambda m, c: (c[0] + 1, c[1] + 2)
from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D
from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

D.noc = F.noc = common.noc
F.dram = lambda m, a, page: MagicMock(shape=np.shape(a))


def stage(name, make, parked=False):
    f = F.Frame(MagicMock(), T, l1=MagicMock(), parked=parked)
    try:
        r = make(f)
        top = max(a + s for n, a, s, *_ in f.regions if a + s <= f.yh)
        print(f"RES T {T} {name}: fits, {top >> 10} of {f.top >> 10} KB below the kept regions ({(f.st.size - f.top) >> 10} KB)")
        return r, f
    except AssertionError as e:
        where = [x.lineno for x in traceback.extract_tb(e.__traceback__) if x.filename.endswith("frame.py")]
        print(f"RES T {T} {name}: DOES NOT FIT {str(e)[:230]} (frame.py lines {where})")
        return None, f


for T in [int(a) for a in sys.argv[1:]] or [128, 512, 2048]:
    o1, o2 = I.offsets(1), I.offsets(2)
    M, _ = stage("MLP half, experts", lambda f: F.Mlp(f, 2, o2), True)
    if M:
        for n, l in (("sliding", 2), ("sparse", 5)):
            A, _ = stage(f"first matmul of the {n} attention", lambda f: F.AttnIn(f, l, I.offsets(l), np.zeros((110, 1024), np.uint32), 2))
            loads = [(A.BASE, F.PAGE), (A.tables, F.MIMG)]
            stage(f"edge from the experts to the {n} attention", lambda f: F.Edge(f, M.out_at, M.end, A.home, 60, loads))
            O, _ = stage(f"o_proj of the {n} attention", lambda f: F.Oproj(f, l, I.offsets(l), 5))
            stage(f"edge from the {n} attention to the experts", lambda f: F.Edge(f, O.out_at, O.end, M.m1.home, 60, [(F.IMG, F.MIMG), (M.bias, F.PAGE)]))
    d, _ = stage("dense MLP", lambda f: F.Dense(f, I.offsets(0), 50), True)
    stage("engram", lambda f: F.Engram(f, 1, o1, 11), True)
