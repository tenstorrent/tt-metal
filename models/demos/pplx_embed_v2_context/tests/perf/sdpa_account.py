# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the time of the vision tower's SDPA goes: per-phase device zones of the stock op, and controlled shapes.

    TT_METAL_DEVICE_PROFILER=1 python sdpa_account.py zones     (stock kernels copied with their zones enabled)
    python sdpa_account.py shapes"""

import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
REL = Path("ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute")
what = sys.argv[1] if len(sys.argv) > 1 else "shapes"
if what == "zones":
    src = ROOT / REL
    if not src.exists():
        src = Path(os.environ["TT_METAL_HOME"]) / REL
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(src, tmp / REL)
    f = tmp / REL / "compute_streaming.hpp"
    t = f.read_text()
    keep = ("Q@KT MM+Pack", "Reduce max", "Softmax(Q@KT)@V", "ROW_NORM", "Softmax(Q@KT)")
    t = re.sub(
        r'MaybeDeviceZoneScopedN\(profiling_enabled, "([^"]+)"\)',
        lambda m: f'MaybeDeviceZoneScopedN({"true" if m[1] in keep else "false"}, "{m[1]}")',
        t,
    )
    f.write_text(t)
    os.chdir(tmp)

import torch  # noqa: E402

import ttnn  # noqa: E402

dev = ttnn.open_device(device_id=0, trace_region_size=20_000_000)
g = dev.compute_with_storage_grid_size()
L1 = ttnn.L1_MEMORY_CONFIG
ckc = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
)


def run(sq, sk, d, qc, kc, n=8):
    q, k, v = (
        ttnn.from_torch(
            torch.randn(1, 12, s, d), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1
        )
        for s in (sq, sk, sk)
    )
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=g, q_chunk_size=qc * 32, k_chunk_size=kc * 32, exp_approx_mode=True
    )
    fn = lambda: ttnn.transformer.scaled_dot_product_attention(  # noqa: E731
        q,
        k,
        v,
        is_causal=False,
        output_concat_heads=True,
        memory_config=L1,
        program_config=pc,
        compute_kernel_config=ckc,
    )
    for _ in range(2):
        ttnn.deallocate(fn())
    us = 0.0
    if what != "zones":
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        us = (time.perf_counter() - t) / n * 1e6
        ttnn.release_trace(dev, tid)
    print(f"ACCOUNT sq {sq} sk {sk} d {d} q{qc} k{kc}: {us:.1f} us", flush=True)
    for t in (q, k, v):
        ttnn.deallocate(t)


if what == "zones":
    run(4096, 4096, 64, 15, 16)
else:
    for c in (
        (4096, 4096, 64, 15, 16),
        (4096, 2048, 64, 15, 16),
        (4096, 4096, 128, 15, 16),
        (4096, 4096, 32, 15, 16),
        (2048, 4096, 64, 7, 16),
        (4096, 512, 64, 15, 16),
    ):
        run(*c)
ttnn.close_device(dev)
