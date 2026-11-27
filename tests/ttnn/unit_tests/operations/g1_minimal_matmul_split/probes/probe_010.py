# Refinement 5: which plans the fold changes (host-only: plan() with FOLD_SPLIT on / off).
import itertools, torch, ttnn
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
try:
    shapes = [
        ((1, 1, 64, 256), (256, 768), 3),
        ((15, 15), (15, 288), 3),
        ((256, 256), (256, 192), 6),
        ((1, 1, 1024), (1024, 1088), 17),
        ((1, 384, 1536), (1536, 3072), 3),
        ((2, 100, 512), (512, 1024), 2),
        ((1, 32, 4096), (4096, 512), 1),
        ((1, 1, 512, 256), (256, 8192), 4),
        ((3, 64, 100), (100, 640), 5),
        ((1, 2304, 6144), (6144, 9216), 3),
        ((1, 256, 6144), (6144, 9216), 3),
        ((1, 2048, 6144), (6144, 9216), 3),
        ((1, 1, 6144), (6144, 52224), 17),
        ((1, 1, 16384, 512), (512, 768), 3),
        ((1, 64, 256), (256, 768), 3),
        ((1, 4096, 1536), (1536, 5120), 1),
        ((1, 512, 5120), (5120, 3072), 3),
        ((1, 512, 1024), (1024, 1536), 3),
        ((1, 4096, 256), (256, 384), 3),
        ((1, 4096, 6144), (6144, 128), 1),
        ((1, 128, 4096), (4096, 6144), 3),
    ]
    n = d = 0
    for (sa, sb, ch), dt, wdt, (epi, bias), fid in itertools.product(
        shapes,
        [ttnn.bfloat16, ttnn.float32],
        [ttnn.bfloat16, ttnn.bfloat8_b],
        [("none", False), ("none", True), ("swiglu", False)],
        [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4],
    ):
        n_out = sb[-1] // (2 if epi == "swiglu" else 1)
        if n_out % ch or (epi == "swiglu" and sb[-1] % 64):
            continue
        a = ttnn.from_torch(torch.zeros(sa), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.zeros(sb), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev)
        row = ttnn.from_torch(torch.zeros(1, sb[-1]), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=dev) if bias else None
        oshape = list(sa[:-1]) + [n_out // ch]
        outs = [ttnn.from_torch(torch.zeros(oshape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(ch)]
        res = []
        for f in (False, True):
            pd.FOLD_SPLIT = f
            try:
                g, gr, blk, _ = pd.plan(a, b, outs, True, dev, epilogue=epi, row=row, math_fidelity=fid)
                res.append(
                    (pd.regime(g, gr, blk), gr.grid_m, gr.grid_n, gr.core_m_tiles, gr.core_n_tiles, gr.placement)
                )
            except Exception as e:
                res.append(("ERR", str(e)[:60]))
        n += 1
        if res[0] != res[1]:
            d += 1
            print("DIFF", sa, sb, ch, dt, wdt, epi, bias, fid, res[0], "->", res[1])
        for t in [a, b, row, *outs]:
            if t is not None:
                ttnn.deallocate(t)
    print("TOTAL", n, "configs,", d, "changed")
finally:
    pd.FOLD_SPLIT = True
    ttnn.close_device(dev)
