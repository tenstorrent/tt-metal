# Chunked paged SDPA on the full-attention shape (16 q heads, 1 KV head, head dim 512, block 128, bf16 cache,
# fp32 accumulation, HiFi2, k chunk 128, q chunk by prefill's rule) at several (rows @ chunk start) cases, with a
# shuffled page table. Saves every output to OUT/<tag>.pt and, when OUT/<ref>.pt exists, prints max|d| against it.
# K/V chains for chunked calls are switched by TTNN_SDPA_CHUNKED_KV_CHAINS (read when a program is built, so run the
# chained and unchained variants in separate processes).
#   TAG=ref python sdpa_chain_probe.py ; TTNN_SDPA_CHUNKED_KV_CHAINS=1 TAG=chain REF=ref python sdpa_chain_probe.py
# FID=hifi2|hifi3|hifi4 sets the math fidelity. The host check reports, over rows 0, rows/2, rows-1 of every head, the
# max |d|, the relative L2 error and the gain <o, o_ref>/|o_ref|^2 against fp32 (the online-softmax state precision,
# TTNN_NANBEIGE_PRECISION=1 for fp32 state, shows as a gain below 1 that grows with the number of K chunks).
import os
import time

import torch

import ttnn

CASES = os.environ.get(
    "CASES", "256@1024,512@0,512@4096,512@32768,768@512,2048@32768,4096@0,4096@4096,4096@28672,32768@0"
).split(",")
OUT = os.environ.get("OUT", "/home/ttuser/bringup-gemma4-12b-p150/work/prefill/chains")
TAG = os.environ.get("TAG", "ref")
REF = os.environ.get("REF", "")
REPS = int(os.environ.get("REPS", "5"))
FLEX = os.environ.get("FLEX", "0") == "1"  # chunk start as a [1] device tensor
NQ, NKV, HD, BS = int(os.environ.get("NQ", "16")), 1, 512, 128
KC, QMAX = int(os.environ.get("KC", "128")), int(os.environ.get("QMAX", "128"))
EXP_APPROX = os.environ.get("EXP_APPROX", "0") == "1"  # diagnostic: share of the exp in a K step
QC = int(os.environ.get("QC", "0"))  # fixed q chunk (0: prefill's rule)
D = ttnn.DRAM_MEMORY_CONFIG
os.makedirs(OUT, exist_ok=True)

dev = ttnn.open_device(device_id=0)
grid = dev.compute_with_storage_grid_size()
cfg = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity={
        "hifi2": ttnn.MathFidelity.HiFi2,
        "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4,
    }[os.environ.get("FID", "hifi2")],
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def qchunk(rows):  # tt/prefill.py _sdpa_prog
    qc = QMAX
    while qc > 64 and (rows % qc or (rows // qc) * NQ < grid.x * grid.y):
        qc //= 2
    return 32 if rows % qc else qc


cases = [tuple(int(v) for v in c.split("@")) for c in CASES]
# fixed cache size, so every CASES subset sees the same K/V (the default list needs 34816)
maxlen = int(os.environ.get("MAXLEN", "34816"))
assert all(r + s <= maxlen for r, s in cases)
nb = -(-maxlen // BS) + 8
g = torch.Generator().manual_seed(1234)
perm = torch.randperm(nb, generator=g)  # logical block i lives in physical block perm[i]
Kt = torch.randn(nb, NKV, BS, HD, generator=g)
Vt = torch.randn(nb, NKV, BS, HD, generator=g)
K = ttnn.from_torch(Kt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
V = ttnn.from_torch(Vt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
ref = torch.load(f"{OUT}/{REF}.pt") if REF and os.path.exists(f"{OUT}/{REF}.pt") else {}
res = {}
print(
    f"tag={TAG} chains_env={os.environ.get('TTNN_SDPA_CHUNKED_KV_CHAINS', '')} "
    f"fp32_state_env={os.environ.get('TTNN_NANBEIGE_PRECISION', '')} fid={os.environ.get('FID', 'hifi2')} "
    f"ref={REF or '-'}",
    flush=True,
)
for rows, c0 in cases:
    qc = QC or qchunk(rows)
    need = -(-(c0 + rows) // BS)
    width = 1 << (need - 1).bit_length()
    if FLEX:  # the flexible mode needs page table rows of at least 32 bytes
        width = max(width, 8)
    ids = perm[torch.arange(width).clamp(max=need - 1)]
    pt = ttnn.from_torch(
        ids.to(torch.int32)[None], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=D
    )
    qt = 0.05 * torch.randn(1, NQ, rows, HD, generator=torch.Generator().manual_seed(rows * 7919 + c0))
    q = ttnn.from_torch(qt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=KC, exp_approx_mode=EXP_APPROX
    )
    if FLEX:  # start read on the device (traced prefill passes)
        st = ttnn.from_torch(
            torch.tensor([c0], dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=D,
        )
        run = lambda: ttnn.transformer.chunked_scaled_dot_product_attention(
            q,
            K,
            V,
            pt,
            None,
            chunk_start_idx_tensor=st,
            scale=1.0,
            program_config=pc,
            compute_kernel_config=cfg,
            memory_config=D,
        )
    else:
        run = lambda: ttnn.transformer.chunked_scaled_dot_product_attention(
            q, K, V, pt, c0, scale=1.0, program_config=pc, compute_kernel_config=cfg, memory_config=D
        )
    o = run()
    ttnn.synchronize_device(dev)
    out = ttnn.to_torch(o).to(torch.bfloat16)
    o.deallocate()
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        o = run()
        ttnn.synchronize_device(dev)
        ts.append(time.perf_counter() - t)
        o.deallocate()
    o = run()
    again = ttnn.to_torch(o).to(torch.bfloat16)
    o.deallocate()
    key = f"{rows}@{c0}"
    res[key] = out
    rep = float((again.float() - out.float()).abs().max())
    line = f"{key:>12} q{qc} k{KC}: {sorted(ts)[len(ts) // 2] * 1e3:8.3f} ms (min {min(ts) * 1e3:.3f})  repeat max|d| {rep}"
    if key in ref:
        line += f"  vs {REF} max|d| {float((out.float() - ref[key].float()).abs().max())}"
    # host fp32 check of a few rows of every head (catches a wrong K/V block, which a self-comparison would not)
    kk = Kt[perm[:need]].reshape(-1, HD)[: c0 + rows].double()
    vv = Vt[perm[:need]].reshape(-1, HD)[: c0 + rows].double()
    rr = torch.tensor([0, rows // 2, rows - 1])
    s = qt[0, :, rr].bfloat16().double() @ kk.bfloat16().double().T
    s = s.masked_fill(torch.arange(c0 + rows)[None, None, :] > (c0 + rr)[None, :, None], float("-inf"))
    gold = (torch.softmax(s, -1) @ vv.bfloat16().double()).flatten()
    got = out[0, :, rr].double().flatten()
    gain = float(got @ gold / (gold @ gold))
    rel = float((got - gold).norm() / gold.norm())
    line += f"  vs host max|d| {float((got - gold).abs().max()):.4f} relL2 {rel:.2e} gain {gain:.5f}"
    print(line, flush=True)
    q.deallocate()
    pt.deallocate()
torch.save(res, f"{OUT}/{TAG}.pt")
ttnn.close_device(dev)
