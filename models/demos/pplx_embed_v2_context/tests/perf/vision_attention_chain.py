# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated times of the stages of a vision block's attention half, placed as in the tower (4096 or ROWS rows, traced).

    python vision_attention_chain.py [ROWS] [bfp8] [zones | stages | max[=GAIN]]

max: the op with the row maximum against the one without; then with q and k of head 5 GAIN times as large (scores up to GAIN^2 times), against
ttnn's attention."""

import sys
import time
import zlib

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.mm_config import prefill_linear_kwargs
from models.demos.pplx_embed_v2_context.tt.vision.attention_ring import (
    attention_ring,
    attention_ring_weights,
    input_target,
    share_buffer,
)
from models.demos.pplx_embed_v2_context.tt.vision.fast import round_significant
from models.demos.pplx_embed_v2_context.tt.vision.global_attention import rope_attention
from models.demos.pplx_embed_v2_context.tt.vision.heads_rope import heads_rope, rope_table
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import layer_norm, residual_buffer, residual_to_torch

dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
B16, B8 = ttnn.bfloat16, ttnn.bfloat8_b
S = next((int(a) for a in sys.argv[1:] if a.isdigit()), 4096)
torch.manual_seed(0)


def up(t, dt, mem=L1):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)


def timed(name, fn, n=12):
    for _ in range(2):
        ttnn.deallocate(fn())
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n):
        ttnn.deallocate(fn())
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t) / n * 1e6)
    print(f"CHAIN {name}: {min(ts):.1f} us", flush=True)
    ttnn.release_trace(dev, tid)


def linear(x, w, b, out):
    kw = prefill_linear_kwargs(
        dev,
        S,
        x.shape[-1],
        w.shape[-1],
        w_dtype=B8,
        act_dtype=x.dtype,
        out_dtype=out,
        fidelity="lofi",
        fp32_acc=True,
        memory_config=L1,
        l1_budget=1_050_000,
    )
    return ttnn.linear(x, w, bias=b, **kw)


r = residual_buffer(dev, S // 32, 24)
e, pos = up(torch.randn(1, 1, S, 768), B16), up(torch.randn(1, 1, S, 768), B16)
ttnn.deallocate(layer_norm(e, 1e-6, (S, 768), add=pos, out=r, memory_config=L1))
ttnn.deallocate(e)
ttnn.deallocate(pos)
tq, tbq, tp, tbp = torch.randn(768, 2304) / 28, torch.randn(2304) / 2, torch.randn(768, 768) / 28, torch.randn(768) / 2
tq, tp = round_significant(tq), round_significant(tp)
wq, bq = up(tq[None, None], B8, DRAM), up(tbq[None, None, None], B16, DRAM)
wp, bp = up(tp[None, None], B8, DRAM), up(tbp[None, None, None], B16, DRAM)
share = share_buffer(dev, 768, 12)
ring_w = attention_ring_weights(dev, tq.T, tbq, tp.T, tbp, 12)
ang = torch.rand(S, 32) * 6
rot = up(rope_table(ang.cos(), ang.sin()), B8)

h = layer_norm(r, 1e-6, (S, 768), memory_config=L1)
qkv = linear(h, wq, bq, B8)
o = rope_attention(qkv, rot, 1, 12, B8, L1)
if "stages" not in sys.argv:  # room for the input in the L1 of the cores that pass it on
    ops_out = ttnn.to_torch(linear(o, wp, bp, B16))
    ttnn.deallocate(qkv)
    ttnn.deallocate(o)
X = B8 if "bfp8" in sys.argv else B16
into = input_target(dev, (S, 768), 12, X)
if into is None:
    raise RuntimeError("the input does not fit into L1 next to the tensors of this probe")
placed = layer_norm(r, 1e-6, (S, 768), dtype=X, into=into)
h = ttnn.typecast(h, X, memory_config=L1) if X != B16 else h


def one_op(loaded=True, local=True, **kw):
    return attention_ring(
        placed if local else h, ring_w, rot, share, loaded, ring_w, shape=(S, 768) if local else None, **kw
    )


def reference():
    y = (ttnn.to_torch(h).double().reshape(S, 768) @ tq.double() + tbq).reshape(S, 3, 12, 64).permute(1, 2, 0, 3)
    c, s = ang.double().cos(), ang.double().sin()
    turn = lambda v: torch.cat([v[..., :32] * c - v[..., 32:] * s, v[..., 32:] * c + v[..., :32] * s], -1)  # noqa: E731
    a = torch.softmax(turn(y[0]) @ turn(y[1]).transpose(-1, -2) / 8, -1) @ y[2]
    return a.permute(1, 0, 2).reshape(S, 768) @ tp.double() + tbp


def error(name, y, ref):
    y = ttnn.to_torch(y) if isinstance(y, ttnn.Tensor) and y.shape[-1] == 768 else y
    d = (y.double().reshape(ref.shape) if y.shape[-1] == 768 else residual_to_torch(y, S // 32, 24).double()) - ref
    bad = ~d.isfinite()
    if bad.any():
        print(
            f"CHAIN {name}: {int(bad.sum())} values not finite, tile rows {sorted(set((bad.any(1).nonzero().view(-1) // 32).tolist()))}, "
            f"tile columns {sorted(set((bad.any(0).nonzero().view(-1) // 32).tolist()))}",
            flush=True,
        )
        d = d.nan_to_num(0, 0, 0)
    print(f"CHAIN {name}: rel {float(d.norm() / ref.norm()):.5f}, mean {float(d.mean()):.6f}", flush=True)


MAX = next((a for a in sys.argv if a.startswith("max")), None)
if MAX and "zones" in sys.argv:
    for t in range(3):
        ttnn.deallocate(one_op(t > 0, row_max=True, zones=1))
elif MAX:
    ref = reference()
    ttnn.deallocate(one_op(False))
    ttnn.deallocate(placed)  # as in the tower: the input of the block with large scores is interleaved
    for m in (False, True):
        for t in range(2):
            y = one_op(row_max=m, local=False)
            z = residual_to_torch(y, S // 32, 24)
            print(f"CHAIN checksum {zlib.crc32(z.contiguous().float().numpy().tobytes()):08x}", flush=True)
            error(f"one op, row maximum {m}", y, ref)
            ttnn.deallocate(y)
        timed(f"one op, row maximum {m}", lambda: one_op(row_max=m, local=False))
    for s in (False, True):
        timed(f"one op, row maximum, spare cores {s}", lambda: one_op(row_max=True, local=False, spare=s))
    if "=" in MAX:
        for j in range(2):
            tq[:, j * 768 + 320 : j * 768 + 384] *= float(MAX.split("=")[1])
        tq = round_significant(tq)
        ring_w = attention_ring_weights(dev, tq.T, tbq, tp.T, tbp, 12)
        ref = reference()
        y = one_op(False, row_max=True, local=False)
        error("large scores, one op", y, ref)
        for t in (y, share, wq):
            ttnn.deallocate(t)
        wq = up(tq[None, None], B8, DRAM)
        q, k, v = heads_rope(linear(h, wq, bq, B8), rot, 1, 12, B8, L1)
        o = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            output_concat_heads=True,
            memory_config=L1,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                q_chunk_size=256,
                k_chunk_size=512,
                exp_approx_mode=True,
            ),
            compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
            ),
        )
        error("large scores, ttnn", ttnn.to_torch(linear(ttnn.reshape(o, (1, 1, S, 768)), wp, bp, B16)), ref)
elif "zones" in sys.argv:
    ttnn.deallocate(one_op(False))
    for _ in range(2):
        ttnn.deallocate(one_op(zones=1))
else:
    ref = reference()
    for name, t in (("normed input", ttnn.to_torch(h)), ("table", ttnn.to_torch(rot))):
        print(f"CHAIN {name}: finite {bool(t.isfinite().all())}, largest {float(t.abs().max()):.3f}", flush=True)
    if "stages" not in sys.argv:
        error("ops", ops_out, ref)
    for loaded in (False, True):
        y = one_op(loaded)
        error("one op", y, ref)
        ttnn.deallocate(y)
    y0, y1 = (residual_to_torch(one_op(spare=s), S // 32, 24) for s in (False, True))
    print(f"CHAIN checksum {zlib.crc32(y1.contiguous().float().numpy().tobytes()):08x}", flush=True)
    print(
        "CHAIN spare cores: rows that differ",
        int((y0 != y1).any(-1).sum()),
        "max",
        float((y0 - y1).abs().max()),
        flush=True,
    )
    for s in (False, True, False, True):
        timed(f"one op, spare cores {s}", lambda: one_op(spare=s))
    y2 = residual_to_torch(one_op(local=False), S // 32, 24)
    print("CHAIN input interleaved or with its cores: equal", torch.equal(y1, y2), flush=True)
    timed("one op, input interleaved", lambda: one_op(local=False))
if "stages" in sys.argv:
    timed("norm", lambda: layer_norm(r, 1e-6, (S, 768), memory_config=L1))
    timed("qkv", lambda: linear(h, wq, bq, B8))
    timed("ring", lambda: rope_attention(qkv, rot, 1, 12, B8, L1))
    timed("proj", lambda: linear(o, wp, bp, B16))
    for t in (h, qkv, o):
        ttnn.deallocate(t)

    def chain():
        h = layer_norm(r, 1e-6, (S, 768), memory_config=L1)
        q = linear(h, wq, bq, B8)
        ttnn.deallocate(h)
        o = rope_attention(q, rot, 1, 12, B8, L1)
        ttnn.deallocate(q)
        y = linear(o, wp, bp, B16)
        ttnn.deallocate(o)
        return y

    timed("all", chain)
ttnn.close_device(dev)
