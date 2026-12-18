# SPDX-License-Identifier: Apache-2.0
# 128-token prefill matmuls: device time (trace replay) of the current program (tt/prefill.py mm_program) against
# other ttnn program configs with the same K blocking (in0_block_w = 8, so a row's sums keep their order), and
# whether each is bit-identical to the current one. Floor = weight bytes / 512 GB/s.
import os
import sys
import time

import torch

import ttnn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
from models.autoports.google_gemma_4_12b_it.tt.prefill import mm_program  # noqa: E402

dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
g = dev.compute_with_storage_grid_size()
D = ttnn.DRAM_MEMORY_CONFIG
REPS = int(os.environ.get("REPS", "20"))
M = int(os.environ.get("M", "128"))
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
SHAPES = [(3840, 15360), (15360, 3840), (3840, 4096), (4096, 3840), (3840, 2048)]
BW = 8


def dev_time(fn):
    ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(REPS):
        ttnn.deallocate(fn())
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / REPS * 1e6
    ttnn.release_trace(dev, tid)
    return dt


def cfg1d(pn, gx, gy, mcast_in0=True):
    mt = M // 32
    sw = max(d for d in range(1, 5) if pn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=BW,
        out_subblock_h=1,
        out_subblock_w=sw,
        out_block_h=mt,
        out_block_w=pn,
        per_core_M=mt,
        per_core_N=pn,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=mcast_in0,
    )


def cfg2d(gx, gy, nt):
    mt = M // 32
    pm, pn = -(-mt // gy), -(-nt // gx)
    sw = max(d for d in range(1, 5) if pn % d == 0)
    sh = max(d for d in range(1, 5) if pm % d == 0 and d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=BW,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=pm,
        out_block_w=pn,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


for K, N in SHAPES:
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D
    )
    w = ttnn.from_torch(
        torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D
    )
    floor = K * N * 1088 / 1024 / 512e9 * 1e6
    nt = N // 32
    cur = mm_program(M, K, N, g.x, g.y)

    def run(pc):
        return ttnn.matmul(x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc)

    ref = ttnn.to_torch(run(cur)).float()
    cands = [("current", cur)]
    for pn in sorted({p for p in range(1, 33) if -(-nt // p) <= g.x * g.y and -(-nt // p) >= 24}):
        cands.append((f"1d in0-mcast pn{pn} ({-(-nt // pn)} cores)", cfg1d(pn, g.x, g.y)))
    for gx, gy in [(11, 4), (10, 4), (8, 4), (11, 2), (11, 8), (12, 4), (11, 1)]:
        if gx <= g.x and gy <= g.y and (M // 32) % gy == 0:
            cands.append((f"2d {gx}x{gy}", cfg2d(gx, gy, nt)))
    print(f"M{M} K{K} N{N}: floor {floor:.0f} us", flush=True)
    res = []
    for name, pc in cands:
        try:
            t = dev_time(lambda: run(pc))
            y = ttnn.to_torch(run(pc)).float()
            same = bool(torch.equal(y, ref))
            res.append((t, name, same))
        except Exception as e:
            res.append((1e9, name + f" FAIL {str(e).splitlines()[0][:80]}", False))
    for t, name, same in sorted(res):
        if t < 1e9:
            print(f"   {t:8.1f} us util {floor / t:.2f} {'bit-identical' if same else 'differs'}  {name}", flush=True)
        else:
            print(f"   {name}", flush=True)
ttnn.close_device(dev)
