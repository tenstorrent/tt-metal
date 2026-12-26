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


def stage(name, make):
    f = F.Frame(MagicMock(), T, cap=CAP.get(T, 64), l1=MagicMock())
    try:
        r = make(f)
        top = max(a + s for n, a, s, *_ in f.regions if a + s <= f.yh)
        print(f"RES T {T} {name}: fits, {top >> 10} of {f.top >> 10} KB below the kept regions ({(f.st.size - f.top) >> 10} KB)")
        return r, f
    except AssertionError as e:
        where = [x.lineno for x in traceback.extract_tb(e.__traceback__) if x.filename.endswith("frame.py")]
        print(f"RES T {T} {name}: DOES NOT FIT {str(e)[:230]} (frame.py lines {where})")
        return None, f


CAP = {128: 64, 512: 64, 1024: 96, 2048: 96}
for T in [int(a) for a in sys.argv[1:]] or [128, 512, 2048]:
    o1, o2 = I.offsets(1), I.offsets(2)
    M, _ = stage("MLP half, experts", lambda f: F.Mlp(f, 2, o2))
    if M:
        stage("edge behind it", lambda f: F.Edge(f, M.out_at, M.end, F.IMG + F.MIMG, 60))
    d, _ = stage("dense MLP", lambda f: F.Dense(f, I.offsets(0), 50))
    for n, l, o in (("sliding", 2, o2), ("sparse", 5, I.offsets(5))):
        stage(f"first matmul of the {n} attention", lambda f: F.AttnIn(f, l, o, np.zeros((110, 1024), np.uint32), 2))
        stage(f"o_proj of the {n} attention", lambda f: F.Oproj(f, l, o, 5))
    stage("engram", lambda f: F.Engram(f, 1, o1, 11))
