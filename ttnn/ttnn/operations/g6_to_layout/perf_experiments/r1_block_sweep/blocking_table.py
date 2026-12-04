"""Host-only blocking table (pure Python, no ttnn): R1 block per cell for a set of schedules."""
import math, sys

G = 110
CELLS = {
    304: (1, 1024, 2048, 128),
    1978: (16, 4096, 2560),
    300: (1, 256, 256, 256),
    1987: (16, 1024, 2560),
    2020: (8, 1024, 2560),
    1981: (8, 4096, 2560),
    1984: (1, 3872, 2560),
    2031: (1, 4096, 2560),
    303: (1, 512, 1024, 256),
    305: (1, 1024, 2048, 64),
    283: (1, 512, 1024, 64),
    282: (1, 512, 1024, 128),
    280: (1, 256, 512, 256),
    281: (1, 256, 512, 128),
    279: (1, 128, 256, 256),
    2028: (8, 128, 2560),
    1995: (16, 128, 2560),
    2036: (1, 1024, 2560),
    2017: (1, 160, 2560),
    1998: (2, 128, 2560),
    276: (1, 128, 128, 256),
    274: (1, 64, 128, 256),
    295: (1, 8192, 128),
}


def blk(shape, pb, depth=4, max_cols=None):
    n = math.prod(shape[:-2])
    H, W = shape[-2:]
    irt, cols = -(-H // 32), -(-W // 32)
    T = n * irt * cols
    cores = min(G, T)
    ctm = -(-T // cores)
    mbt = 1347776 // (depth * 2048)
    bc = min(cols, ctm, mbt, max_cols or cols)
    if bc < cols:
        return ctm, 1, bc
    full = ctm // cols
    rows = max(1, min(-(-full // pb), mbt // bc))
    return ctm, rows, bc


pbs = [16, 32, 64, 128, 256]
print("cell shape tiles/core | " + " ".join(f"pb{p}" for p in pbs))
for c, s in CELLS.items():
    out = []
    for p in pbs:
        ctm, r, b = blk(s, p)
        out.append(f"{r}x{b}({-(-ctm//(r*b))})")
    print(c, s, ctm, "|", " ".join(out))
