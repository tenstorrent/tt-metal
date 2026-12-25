# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Error and traced time of the vision MLP branch: separate ops against mlp_ring (random data). Both results are compared
after a LayerNorm, since the residual of mlp_ring is core-local.

    python vision_mlp_probe.py [--rows 4096]"""

import argparse
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock
from models.demos.pplx_embed_v2_context.tt.mm_config import prefill_linear_kwargs
from models.demos.pplx_embed_v2_context.tt.vision.fast import round_significant
from models.demos.pplx_embed_v2_context.tt.vision.gelu_lut import gelu_lut
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import layer_norm, residual_buffer
from models.demos.pplx_embed_v2_context.tt.vision.mlp_ring import mlp_ring, mlp_ring_weights, ones_tiles, preload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--reps", type=int, default=30)
    a = p.parse_args()
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    clock = Clock(dev)
    mem, dram, B16, B8 = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, ttnn.bfloat8_b
    torch.manual_seed(0)
    M, K, H = a.rows, 768, 3072
    x, r = (torch.randn(1, 1, M, K).to(torch.bfloat16).float() for _ in range(2))
    w1, w2 = round_significant(torch.randn(H, K) * 0.04), round_significant(torch.randn(K, H) * 0.02)
    b1, b2 = torch.randn(H) * 0.5 - 0.5, torch.randn(K) * 0.3
    w1[::97], b1[::97] = 0, 0  # hidden values that are exactly zero
    f = torch.nn.functional
    ref = r + f.linear(f.gelu(f.linear(x, w1, b1), approximate="tanh"), w2, b2)

    def up(t, dt, mc):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

    tx, tr = up(x, B16, mem), up(r, B16, mem)
    W1, W2 = up(w1.T[None, None], B8, dram), up(w2.T[None, None], B8, dram)
    c1, c2 = up(b1.view(1, 1, 1, -1), B16, dram), up(b2.view(1, 1, 1, -1), B16, dram)
    ones, ring = ones_tiles(dev), mlp_ring_weights(dev, w1, b1, w2, b2)

    def mm(t, w, b, out):
        kw = prefill_linear_kwargs(
            dev,
            M,
            t.shape[-1],
            w.shape[-1],
            w_dtype=B8,
            act_dtype=t.dtype,
            out_dtype=out,
            fidelity="lofi",
            fp32_acc=True,
            memory_config=mem,
            l1_budget=1_050_000,
        )
        return ttnn.linear(t, w, bias=b, **kw)

    def separate():
        h = mm(tx, W1, c1, B8)
        g = gelu_lut(h, B8, mem)
        ttnn.deallocate(h)
        m = mm(g, W2, c2, B16)
        ttnn.deallocate(g)
        y = ttnn.add(tr, m, memory_config=mem, dtype=B16)
        ttnn.deallocate(m)
        return y

    shape, local = (M, K), residual_buffer(dev, M // 32, K // 32)
    zero = up(torch.zeros_like(r), B16, mem)
    ttnn.deallocate(layer_norm(tr, 1e-6, shape, zero, local, mem))
    ref = f.layer_norm(ref, (K,), eps=1e-6)

    def normed(o):
        if tuple(o.shape) == (1, 1, M, K):
            return f.layer_norm(ttnn.to_torch(o).float(), (K,), eps=1e-6)
        return ttnn.to_torch(layer_norm(o, 1e-6, shape, None, None, mem)).float()

    def pair(pre, dt=B16):  # residual add + norm + MLP: what follows the attention in a block
        w = preload(dev, M // 32, ring) if pre else None
        h = layer_norm(local, 1e-6, shape, zero, None, mem, w, dt)
        y = mlp_ring(h, local, ring, ones, w)
        ttnn.deallocate(h)
        if w is not None:
            ttnn.deallocate(w.buffer)
        return y

    variants = [
        ("separate", separate),
        ("mlp_ring", lambda: mlp_ring(tx, local, ring, ones)),
        ("norm + mlp_ring", lambda: pair(False)),
        ("norm + mlp_ring, preload", lambda: pair(True)),
        ("norm + mlp_ring, preload, bfp8 between", lambda: pair(True, B8)),
    ]
    for name, fn in variants:
        if name.startswith("norm") and tx.is_allocated():  # as in the tower: only the residual and the branch in L1
            ttnn.deallocate(tx)
            ttnn.deallocate(tr)
        o = fn()
        y = normed(o)
        ttnn.deallocate(o)
        o = fn()
        same = torch.equal(y, normed(o))
        ttnn.deallocate(o)
        e = y - ref
        print(
            f"MLP {name}: rms error {e.pow(2).mean().sqrt():.5f} "
            f"mean {e.mean():.6f} max {e.abs().max():.4f} repeatable {same}",
            flush=True,
        )
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(a.n):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts, c0 = [], clock()
        for _ in range(a.reps):
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t) / a.n * 1e6)
        c1 = clock()
        mhz, med = (c1[1] - c0[1]) / (c1[0] - c0[0]) / 1e6, sorted(ts)[len(ts) // 2]
        print(
            f"MLP {name}: min {min(ts):.1f} median {med:.1f} us per call, {mhz:.0f} MHz, {med * mhz / 1e3:.1f} kcycles",
            flush=True,
        )
        ttnn.release_trace(dev, tid)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
