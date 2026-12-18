# SPDX-License-Identifier: Apache-2.0
# Row-local prefill norm (tt/pf_norm.py) against ttnn's sequence: accuracy vs fp64 torch, row-locality (a row's bits
# do not depend on M or on its position in the pass), and device time per call (trace replay of REPS calls).
import os
import sys
import time

import torch

import ttnn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
from models.autoports.google_gemma_4_12b_it.tt.pf_norm import PrefillNorm  # noqa: E402

dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
D = ttnn.DRAM_MEMORY_CONFIG
H = 3840
EPS = 1e-6
REPS = int(os.environ.get("REPS", "20"))
MS = [int(m) for m in os.environ.get("MS", "128,512,4096").split(",")]
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
pn = PrefillNorm(dev, EPS, H)


def tt(x, dt):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)


def host(t):
    return ttnn.to_torch(t).float()


def dev_time(fn):
    """Device time per call: trace of REPS calls (outputs freed inside), replayed."""
    outs = fn()
    for o in outs:
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(REPS):
        for o in fn():
            ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / REPS * 1e6
    ttnn.release_trace(dev, tid)
    return dt


def ref_norm(v):
    v = v.double()
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + EPS)


def rel(a, b):
    return float(((a.double() - b.double()).abs().max() / b.double().abs().max()))


torch.manual_seed(0)
w_pa = torch.rand(H) * 2 + 0.1
g_rm = ttnn.from_torch(
    w_pa.reshape(1, 1, -1, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=D
)
g_tile = pn.gamma_tile(w_pa)
w_b = w_pa.bfloat16().double()
scalar = 0.7071
ok = True
big = {}
for M in MS:
    xt = torch.randn(1, 1, M, H) * 3.0
    xt[..., : M // 2, :] *= 40.0  # large-magnitude rows (the residual stream grows with depth)
    at = (torch.randn(1, 1, M, H) * 2.0).bfloat16().float()
    x32 = tt(xt, ttnn.float32)
    a16 = tt(at, ttnn.bfloat16)

    # --- plain fp32 -> bf16 (norm_in)
    out_pf = host(pn.plain(x32))
    out_tt = host(
        ttnn.typecast(ttnn.rms_norm(x32, epsilon=EPS, memory_config=D, compute_kernel_config=ck), ttnn.bfloat16)
    )
    refp = ref_norm(xt)
    # --- residual (post-attn norm of a + residual, next norm)
    r_pf, n_pf = pn.residual(a16, x32, g_tile, scalar=scalar)
    r_pf, n_pf = host(r_pf), host(n_pf)
    o2 = ttnn.rms_norm(a16, epsilon=EPS, weight=g_rm, memory_config=D, compute_kernel_config=ck)
    x3 = ttnn.multiply(ttnn.add(x32, o2, dtype=ttnn.float32, memory_config=D), scalar, memory_config=D)
    n_tt = host(ttnn.typecast(ttnn.rms_norm(x3, epsilon=EPS, memory_config=D, compute_kernel_config=ck), ttnn.bfloat16))
    r_tt = host(x3)
    refr = (xt.double() + ref_norm(at) * w_b) * scalar
    refn = ref_norm(refr)
    print(
        f"M={M}: plain rel err pf {rel(out_pf, refp):.2e} tt {rel(out_tt, refp):.2e} | residual r pf "
        f"{rel(r_pf, refr):.2e} tt {rel(r_tt, refr):.2e} | n pf {rel(n_pf, refn):.2e} tt {rel(n_tt, refn):.2e}",
        flush=True,
    )
    for name, e in [("plain", rel(out_pf, refp)), ("r", rel(r_pf, refr)), ("n", rel(n_pf, refn))]:
        if e > 2e-2:
            print(f"   FAIL {name} rel err {e:.2e}")
            ok = False
    big[M] = (xt, at, out_pf, r_pf, n_pf)

    t_pf_plain = dev_time(lambda: [pn.plain(x32)])
    t_tt_plain = dev_time(
        lambda: [
            ttnn.typecast(ttnn.rms_norm(x32, epsilon=EPS, memory_config=D, compute_kernel_config=ck), ttnn.bfloat16)
        ]
    )
    t_pf_res = dev_time(lambda: list(pn.residual(a16, x32, g_tile, scalar=scalar)))

    def tt_res():
        o2 = ttnn.rms_norm(a16, epsilon=EPS, weight=g_rm, memory_config=D, compute_kernel_config=ck)
        x2 = ttnn.add(x32, o2, dtype=ttnn.float32, memory_config=D)
        ttnn.deallocate(o2)
        x3 = ttnn.multiply(x2, scalar, memory_config=D)
        ttnn.deallocate(x2)
        hn = ttnn.rms_norm(x3, epsilon=EPS, memory_config=D, compute_kernel_config=ck)
        h16 = ttnn.typecast(hn, ttnn.bfloat16)
        ttnn.deallocate(hn)
        return [x3, h16]

    t_tt_res = dev_time(tt_res)
    print(
        f"   us/call: plain pf {t_pf_plain:.1f} vs tt norm+typecast {t_tt_plain:.1f} | residual pf {t_pf_res:.1f} "
        f"vs tt norm+add+mul+norm+typecast {t_tt_res:.1f}",
        flush=True,
    )
    for t in (x32, a16):
        ttnn.deallocate(t)

# row-locality: rows of the largest pass == the same rows run as a 128-row pass
Mb = max(MS)
xt, at, out_b, r_b, n_b = big[Mb]
for off in sorted({0, Mb // 2, Mb - 128}):
    xs = tt(xt[..., off : off + 128, :].contiguous(), ttnn.float32)
    as_ = tt(at[..., off : off + 128, :].contiguous(), ttnn.bfloat16)
    o = host(pn.plain(xs))
    r, n = pn.residual(as_, xs, g_tile, scalar=scalar)
    d = [
        float((o - out_b[..., off : off + 128, :]).abs().max()),
        float((host(r) - r_b[..., off : off + 128, :]).abs().max()),
        float((host(n) - n_b[..., off : off + 128, :]).abs().max()),
    ]
    print(f"row-locality rows {off}..{off + 127} of M={Mb} vs a 128-row pass: max|d| plain/r/n {d}", flush=True)
    if any(v != 0.0 for v in d):
        ok = False
print("PF_NORM PASS" if ok else "PF_NORM FAIL", flush=True)
ttnn.close_device(dev)
