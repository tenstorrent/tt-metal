"""Host-only: old vs new block_width_tiles for every Qwen-large / FLUX cell (110 cores)."""
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from chunk_plan import choose_width

L = [
    ((16, 4096), 1280, "q192"),
    ((8, 4096), 1280, "q194"),
    ((1, 3844), 1280, "q196"),
    ((16, 1024), 1280, "q198"),
    ((1, 16), 1280, "q200"),
    ((16, 128), 1280, "q202"),
    ((2, 128), 1280, "q204"),
    ((1, 64), 1280, "q206"),
    ((1, 31), 1280, "q208"),
    ((1, 33), 1280, "q210"),
    ((1, 256), 1280, "q212"),
    ((1, 77), 1280, "q214"),
    ((1, 1000), 1280, "q216"),
    ((1, 129), 1280, "q218"),
    ((8, 1024), 1280, "q220"),
    ((1, 8), 1280, "q222"),
    ((8, 128), 1280, "q224"),
    ((1, 4096), 1280, "q226"),
    ((1, 100), 1280, "q228"),
    ((1, 1024), 1280, "q230"),
    ((1, 1), 1280, "q232"),
    ((1, 128), 1280, "q234"),
    ((1, 512), 2560, "f41"),
    ((1, 256), 2560, "f42"),
    ((1, 1), 5120, "f43"),
    ((1,), 2560, "f45"),
]
C = 110
for shp, D, cid in L:
    B, S = (1, shp[0]) if len(shp) == 1 else shp
    T = B * -(-S // 32)
    W = D // 32
    cands = [w for w in range(1, W + 1) if W % w == 0 and w * 64 >= min(512, 2 * D)]
    crit = {w: -(-T * (W // w) // C) * w for w in cands}
    best = min(crit.values())
    old = max(w for w in cands if crit[w] <= best * (1 + 1 / 16))
    new = choose_width(T, W, C, cands)
    u = lambda w: T * W // w
    print(
        f"{cid:5s} T={T:5d} old w{old}({u(old)}u,{min(u(old),C)}c) -> new w{new}({u(new)}u,{min(u(new),C)}c) {'CHANGED' if old != new else ''}"
    )
