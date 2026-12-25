# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Error and traced time of ln_split.layer_norm against ttnn.layer_norm (random rows with a few massive channels)."""

import sys

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock
from models.demos.pplx_embed_v2_context.tt.vision import ln_split
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import layer_norm, residual_buffer


def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    calls, reps = (int(sys.argv[2]), 1) if len(sys.argv) > 2 else (24, 100)
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    mem = ttnn.L1_MEMORY_CONFIG
    torch.manual_seed(0)
    x, a = (torch.randn(1, 1, M, 768) + 0.3 for _ in range(2))
    x[..., ::7, 5] = 300.0
    x[..., 100] -= 20.0
    x, a = (t.to(torch.bfloat16).float() for t in (x, a))
    ref = torch.nn.functional.layer_norm(x, (768,), eps=1e-6)
    refa = torch.nn.functional.layer_norm((x + a).to(torch.bfloat16).float(), (768,), eps=1e-6)

    def up(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)

    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    tx, ta, zero = up(x), up(a), up(torch.zeros_like(a))

    def separate(b):
        y = ttnn.add(tx, b, memory_config=mem)
        n = ttnn.layer_norm(y, epsilon=1e-6, memory_config=mem, compute_kernel_config=ckc)
        ttnn.deallocate(y)
        return n

    def check(name, n, want):
        e = ttnn.to_torch(n).float() - want
        print(
            f"LN {name}: rms error {e.pow(2).mean().sqrt():.6f} max {e.abs().max():.4f} mean {e.mean():.6f}", flush=True
        )

    check("ttnn", ttnn.layer_norm(tx, epsilon=1e-6, memory_config=mem, compute_kernel_config=ckc), ref)
    check("ttnn add", separate(ta), refa)
    r, shape = residual_buffer(dev, M // 32, 24), (M, 768)
    check("split, first", layer_norm(tx, 1e-6, shape, ta, r, mem), refa)
    check("split, local", layer_norm(r, 1e-6, shape, None, None, mem), refa)
    branch = residual_buffer(dev, M // 32, 24)
    ttnn.deallocate(layer_norm(ta, 1e-6, shape, zero, branch, mem))
    ttnn.deallocate(layer_norm(tx, 1e-6, shape, zero, r, mem))
    check("split, both local", layer_norm(r, 1e-6, shape, branch, None, mem, local=True), refa)
    ttnn.deallocate(layer_norm(tx, 1e-6, shape, zero, r, mem))
    ttnn.deallocate(layer_norm(zero, 1e-6, shape, zero, branch, mem))
    clock = Clock(dev)
    F = ttnn.MathFidelity
    runs = [
        (f"{what}, {str(fid).split('.')[-1]}", fid, fn)
        for fid in (F.HiFi4, F.HiFi3, F.HiFi2, F.HiFi4)
        for what, fn in (
            ("split", lambda: layer_norm(r, 1e-6, shape, None, None, mem)),
            ("split add + norm", lambda: layer_norm(r, 1e-6, shape, zero, None, mem)),
            ("split add + norm, both local", lambda: layer_norm(r, 1e-6, shape, branch, None, mem, local=True)),
        )
    ]
    for name, ln_split.FIDELITY, fn in runs:
        check(name, fn(), ref)
        ttnn.deallocate(fn())
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(calls):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        a = clock()
        for _ in range(reps):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        b = clock()
        print(f"LN {name}: {(b[1] - a[1]) / calls / reps / 1e3:.2f} kcycles per call", flush=True)
        ttnn.release_trace(dev, tid)
    check("split add, local", layer_norm(r, 1e-6, shape, ta, None, mem), refa)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
