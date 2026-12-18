# Chunked paged SDPA sweep on the model's attention shapes: q/k chunk sizes, fidelity, exp approx.
# full: 16 q heads x 1 kv head x 512 (block 128), sliding: 16 x 8 x 256 (block 32, window 1024).
# A 4096-row Q chunk at chunk_start in STARTS, cache filled with random bfp8 values. FPU floor at HiFi2.
import os
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0)
grid = dev.compute_with_storage_grid_size()
AICLK = 1350.0
S = int(os.environ.get("S", "4096"))
STARTS = [int(x) for x in os.environ.get("STARTS", "0,28672").split(",")]
D = ttnn.DRAM_MEMORY_CONFIG


def fid(name):
    return {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[name]


for kind in os.environ.get("KINDS", "sliding,full").split(","):
    nkv, hd, bs = (8, 256, 32) if kind == "sliding" else (1, 512, 128)
    win = 1024 if kind == "sliding" else None
    maxlen = max(STARTS) + S
    nb = maxlen // bs
    K = ttnn.from_torch(
        torch.randn(nb, nkv, bs, hd), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D
    )
    V = ttnn.from_torch(
        torch.randn(nb, nkv, bs, hd), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D
    )
    pt = ttnn.from_torch(
        torch.arange(nb, dtype=torch.int32)[None],
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=D,
    )
    q = ttnn.from_torch(
        torch.randn(1, 16, S, hd), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D
    )
    for c0 in STARTS:
        if win:
            keys = sum(min(p + 1, win) for p in range(c0, c0 + S))
        else:
            keys = sum(p + 1 for p in range(c0, c0 + S))
        tiles = 2 * 16 * keys * hd / 32768
        floor = tiles * 32 / (110 * AICLK * 1e6)
        base = 0
        if win and os.environ.get("SHIFT", "1") == "1":
            base = max(0, (c0 - win) // 256 * 256)
        need = -(-(c0 + S - base) // bs)
        width = 1 << (need - 1).bit_length()
        ids = torch.arange(base // bs, base // bs + width).clamp(max=nb - 1)
        pts = ttnn.from_torch(
            ids.to(torch.int32)[None], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=D
        )
        ref = {}
        res = []
        combos = [tuple(int(v) for v in c.split("x")) for c in os.environ.get("COMBOS", "128x128,256x256").split(",")]
        for qc, kc in combos:
            if (c0 - base) % qc or (c0 - base) % kc:
                continue
            fids = [
                (f.split(":")[0], f.endswith(":approx"))
                for f in os.environ.get("FIDS", "hifi2,lofi,hifi2:approx").split(",")
            ]
            for fname, approx in fids:
                cfg = ttnn.init_device_compute_kernel_config(
                    dev.arch(),
                    math_fidelity=fid(fname),
                    math_approx_mode=False,
                    fp32_dest_acc_en=os.environ.get("ACC", "0") == "1",
                    packer_l1_acc=False,
                )
                pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=approx
                )
                run = lambda: ttnn.transformer.chunked_scaled_dot_product_attention(
                    q,
                    K,
                    V,
                    pts,
                    c0 - base,
                    scale=1.0,
                    sliding_window_size=win,
                    program_config=pc,
                    compute_kernel_config=cfg,
                    memory_config=D,
                )
                try:
                    o = run()
                    ttnn.synchronize_device(dev)
                    o.deallocate()
                    t = time.perf_counter()
                    for _ in range(3):
                        o = run()
                        o.deallocate()
                    ttnn.synchronize_device(dev)
                    dt = (time.perf_counter() - t) / 3
                    o = run()
                    out = ttnn.to_torch(o).float()
                    o.deallocate()
                    key = (kc, fname, approx)
                    same = (
                        "" if key not in ref else f" max|d| vs q{ref[key][0]} {float((out - ref[key][1]).abs().max())}"
                    )
                    ref.setdefault(key, (qc, out))
                    res.append((dt, f"q{qc} k{kc} {fname} approx={approx}{same}"))
                except Exception as e:
                    print(f"  {kind} c0={c0} q{qc} k{kc} {fname}: FAIL {str(e).splitlines()[0][:150]}", flush=True)
        res.sort()
        print(f"{kind} S={S} c0={c0}: floor(HiFi2) {floor * 1e3:.2f} ms", flush=True)
        for dt, name in res:
            print(f"   {dt * 1e3:8.2f} ms util {floor / dt:.3f}  {name}", flush=True)
        pts.deallocate()
    for t in (K, V, pt, q):
        t.deallocate()
ttnn.close_device(dev)
