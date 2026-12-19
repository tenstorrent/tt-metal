# Chunked paged SDPA on the sliding-attention shape (16 q heads, 8 KV heads, head dim 256, block 32, window 1024, bf16
# cache, fp32 accumulation, HiFi2, k chunk 256) for one prefill segment of `rows` rows at chunk start c0, with a
# shuffled page table and the start as a [1] device tensor (as tt/prefill.py does).
#   MODE=parts: tt/prefill.py today: 1024-row q parts, each with its table starting one window back.
#   MODE=whole: one call for the whole segment, table one window before c0 (needs K-loop narrowing to pay:
#               TTNN_SDPA_LEGACY_SLIDING_NARROW=1, read when a program is built, so one setting per process).
# Saves outputs to OUT/<TAG>.pt; with REF, prints max|d| against OUT/<REF>.pt. Checks a few rows against a host fp32
# sliding-window reference.
#   TAG=parts MODE=parts python sdpa_sliding_probe.py
#   TTNN_SDPA_LEGACY_SLIDING_NARROW=1 TAG=whole MODE=whole REF=parts python sdpa_sliding_probe.py
import os
import time

import torch

import ttnn

CASES = os.environ.get("CASES", "128@0,1024@0,512@32768,4096@0,4096@4096,4096@28672").split(",")
OUT = os.environ.get("OUT", "/home/ttuser/bringup-gemma4-12b-p150/work/prefill/sliding")
TAG = os.environ.get("TAG", "parts")
REF = os.environ.get("REF", "")
MODE = os.environ.get("MODE", "parts")
REPS = int(os.environ.get("REPS", "5"))
QMAX = int(os.environ.get("QMAX", "256"))  # q chunk upper bound (prefill's rule lowers it to fill the grid)
QSPLIT = int(os.environ.get("QSPLIT", "1024"))
NQ, NKV, HD, BS, KC, WIN, ALIGN = 16, 8, 256, 32, 256, 1024, 256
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
maxlen = int(os.environ.get("MAXLEN", "36864"))
assert all(r + s <= maxlen for r, s in cases)
nb = -(-maxlen // BS) + 8
g = torch.Generator().manual_seed(4321)
perm = torch.randperm(nb, generator=g)  # logical block i lives in physical block perm[i]
Kt = torch.randn(nb, NKV, BS, HD, generator=g)
Vt = torch.randn(nb, NKV, BS, HD, generator=g)
K = ttnn.from_torch(Kt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
V = ttnn.from_torch(Vt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
ref = torch.load(f"{OUT}/{REF}.pt") if REF and os.path.exists(f"{OUT}/{REF}.pt") else {}
res = {}
i32 = lambda t: ttnn.from_torch(
    t.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=D
)
print(
    f"tag={TAG} mode={MODE} narrow_env={os.environ.get('TTNN_SDPA_LEGACY_SLIDING_NARROW', '')} qmax={QMAX} "
    f"qsplit={QSPLIT} ref={REF or '-'}",
    flush=True,
)
for rows, c0 in cases:
    qt = 0.05 * torch.randn(1, NQ, rows, HD, generator=torch.Generator().manual_seed(rows * 7919 + c0))
    q = ttnn.from_torch(qt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
    parts = [(0, rows)] if MODE == "whole" else [(q0, min(rows, q0 + QSPLIT)) for q0 in range(0, rows, QSPLIT)]
    calls = []
    for q0, q1 in parts:
        base = max(0, (c0 + q0 - WIN) // ALIGN * ALIGN)
        need = -(-(c0 + q1) // BS) - base // BS
        width = max(8, 1 << (need - 1).bit_length())
        ids = perm[(base // BS + torch.arange(width)).clamp(max=base // BS + need - 1)]
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid, q_chunk_size=qchunk(q1 - q0), k_chunk_size=KC, exp_approx_mode=False
        )
        qs = q if len(parts) == 1 else ttnn.slice(q, (0, 0, q0, 0), (1, NQ, q1, HD), memory_config=D)
        calls.append((qs, i32(ids[None]), i32(torch.tensor([c0 + q0 - base])), pc))

    def run():
        outs = [
            ttnn.transformer.chunked_scaled_dot_product_attention(
                qs,
                K,
                V,
                pt,
                None,
                chunk_start_idx_tensor=st,
                scale=1.0,
                sliding_window_size=WIN,
                program_config=pc,
                compute_kernel_config=cfg,
                memory_config=D,
            )
            for qs, pt, st, pc in calls
        ]
        if len(outs) == 1:
            return outs[0]
        o = ttnn.concat(outs, dim=2, memory_config=D)
        for a in outs:
            a.deallocate()
        return o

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
    qcs = sorted({c[3].q_chunk_size for c in calls})
    line = (
        f"{key:>12} {len(calls)} call(s) q{qcs} k{KC}: {sorted(ts)[len(ts) // 2] * 1e3:8.3f} ms "
        f"(min {min(ts) * 1e3:.3f})  repeat max|d| {float((again.float() - out.float()).abs().max())}"
    )
    if key in ref:
        line += f"  vs {REF} max|d| {float((out.float() - ref[key].float()).abs().max())}"
    # host fp32 check: rows of q heads 0 and 15 (KV heads 0 and 7), keys [p - WIN + 1, p]
    n = -(-(c0 + rows) // BS)
    err = 0.0
    for h in (0, NQ - 1):
        kv = h // (NQ // NKV)
        kk = Kt[perm[:n], kv].reshape(-1, HD)[: c0 + rows].float().bfloat16().float()
        vv = Vt[perm[:n], kv].reshape(-1, HD)[: c0 + rows].float().bfloat16().float()
        rr = torch.tensor(sorted({0, rows // 2, rows - 1, min(rows - 1, 1100)}))
        pos = c0 + rr
        s = qt[0, h, rr].bfloat16().float() @ kk.T
        kp = torch.arange(c0 + rows)[None, :]
        s = s.masked_fill((kp > pos[:, None]) | (kp <= pos[:, None] - WIN), float("-inf"))
        gold = torch.softmax(s, -1) @ vv
        err = max(err, float((out[0, h, rr].float() - gold).abs().max()))
    line += f"  vs host {err:.4f}"
    print(line, flush=True)
    for qs, pt, st, _ in calls:
        if qs is not q:
            qs.deallocate()
        pt.deallocate()
        st.deallocate()
    q.deallocate()
torch.save(res, f"{OUT}/{TAG}.pt")
ttnn.close_device(dev)
