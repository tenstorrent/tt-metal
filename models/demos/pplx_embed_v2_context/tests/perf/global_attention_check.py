# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""global_attention against torch and ttnn's SDPA: error and time on random data, and on the tower's own q, k, v.

    python global_attention_check.py [random] [real] [zones]"""

import importlib.util
import os
import sys
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.vision import fast
from models.demos.pplx_embed_v2_context.tt.vision.global_attention import global_attention, rope_attention
from models.demos.pplx_embed_v2_context.tt.vision.heads_rope import heads_rope, rope_table

what = sys.argv[1:] or ["random"]
L1 = ttnn.L1_MEMORY_CONFIG


def torch_attn(q, k, v):
    b, h, s, d = q.shape
    a = torch.softmax(q @ k.transpose(-1, -2) / d**0.5, dim=-1) @ v
    return a.permute(0, 2, 1, 3).reshape(1, 1, b * s, h * d)


def err(x, ref):
    x, ref = x.double().reshape(ref.shape), ref.double()
    return f"rel {float((x - ref).norm() / ref.norm()):.5f} gain {float((x * ref).sum() / (ref * ref).sum()):.5f}"


def main():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    g = dev.compute_with_storage_grid_size()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
    )

    def stock(q, k, v):
        return ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            output_concat_heads=True,
            memory_config=L1,
            compute_kernel_config=ckc,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=g, q_chunk_size=480, k_chunk_size=512, exp_approx_mode=True
            ),
        )

    def timed(name, fn, n=12):
        for _ in range(2):
            ttnn.deallocate(fn())
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        print(f"GA {name}: {(time.perf_counter() - t) / n * 1e6:.1f} us", flush=True)
        ttnn.release_trace(dev, tid)

    def up(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)

    def compare(name, q, k, v):
        ref = torch_attn(*(ttnn.to_torch(x).float() for x in (q, k, v)))
        for nm, fn in (("own", global_attention), ("stock", stock)):
            o = fn(q, k, v) if nm == "stock" else fn(q, k, v, memory_config=L1)
            print(f"GA {name} {nm}: {err(ttnn.to_torch(o).float(), ref)}", flush=True)
            ttnn.deallocate(o)

    if "rope" in what:  # heads_rope: time and error

        def up16(t):
            return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)

        x, ang = torch.randn(1, 1, 4096, 2304).to(torch.bfloat16).float(), torch.rand(4096, 32) * 6
        rot = torch.cat([ang.cos(), ang.sin()], -1).to(torch.bfloat16).float()
        qkv, r = up16(x), up16(rope_table(rot[:, :32], rot[:, 32:]))
        c, s = rot[:, :32], rot[:, 32:]
        h = x.reshape(4096, 3, 12, 64).permute(1, 2, 0, 3)
        turn = lambda y: torch.cat(
            [y[..., :32] * c - y[..., 32:] * s, y[..., 32:] * c + y[..., :32] * s], -1
        )  # noqa: E731
        outs = heads_rope(qkv, r, 1, 12, ttnn.bfloat8_b, L1)
        for nm, o, ref in zip("qkv", outs, (turn(h[0]), turn(h[1]), h[2])):
            print(f"GA rope {nm}: {err(ttnn.to_torch(o).float(), ref[None])}", flush=True)
            ttnn.deallocate(o)

        def run():
            a, b, c = heads_rope(qkv, r, 1, 12, ttnn.bfloat8_b, L1)
            ttnn.deallocate(b)
            ttnn.deallocate(c)
            return a

        if not os.environ.get("TT_METAL_DEVICE_PROFILER"):
            timed("heads_rope bf16", run)
            ttnn.deallocate(qkv)
            qkv = up(x)
            timed("heads_rope bf8", run)
        else:
            ttnn.deallocate(run())
        ttnn.deallocate(qkv)
        ttnn.deallocate(r)
    if "ring" in what:  # rope_attention against heads_rope + global_attention and torch
        x, ang = torch.randn(1, 1, 4096, 2304), torch.rand(4096, 32) * 6
        qkv = up(x)
        x = ttnn.to_torch(qkv).float()
        c, s = ang.cos(), ang.sin()
        r = up(rope_table(c, s))
        h = x.reshape(4096, 3, 12, 64).permute(1, 2, 0, 3)
        turn = lambda y: torch.cat(
            [y[..., :32] * c - y[..., 32:] * s, y[..., 32:] * c + y[..., :32] * s], -1
        )  # noqa: E731
        ref = torch_attn(turn(h[0])[None], turn(h[1])[None], h[2][None])

        def parts():
            q, k, v = heads_rope(qkv, r, 1, 12, ttnn.bfloat8_b, L1)
            o = global_attention(q, k, v, memory_config=L1)
            for y in (q, k, v):
                ttnn.deallocate(y)
            return o

        prof = bool(os.environ.get("TT_METAL_DEVICE_PROFILER"))
        ring = lambda: rope_attention(qkv, r, 1, 12, memory_config=L1, zones=int(prof))  # noqa: E731
        for nm, fn in (("ring", ring),) if prof else (("parts", parts), ("ring", ring)):
            for _ in range(2):
                o = fn()
                print(f"GA {nm}: {err(ttnn.to_torch(o).float(), ref)}", flush=True)
                ttnn.deallocate(o)
            if not prof:
                timed(nm, fn)
        if not prof:
            for n in (0, 1, 2, 3):
                o = rope_attention(qkv, r, 1, 12, memory_config=L1, math_exp=n)
                print(f"GA ring, math_exp {n}: {err(ttnn.to_torch(o).float(), ref)}", flush=True)
                ttnn.deallocate(o)
                timed(f"ring, math_exp {n}", lambda: rope_attention(qkv, r, 1, 12, memory_config=L1, math_exp=n))
            for n in (1, 2, 4):

                def rope():
                    a, b, c = heads_rope(qkv, r, 1, 12, ttnn.bfloat8_b, L1, units=n)
                    ttnn.deallocate(b)
                    ttnn.deallocate(c)
                    return a

                timed(f"heads_rope, {n} units per read", rope)
        ttnn.deallocate(qkv)
        ttnn.deallocate(r)
    if "zones" in what:
        q, k, v = (up(torch.randn(1, 12, 4096, 64)) for _ in range(3))
        for _ in range(2):
            ttnn.deallocate(global_attention(q, k, v, memory_config=L1, zones=1))
    if "random" in what:
        torch.manual_seed(0)
        for scale in (1.0, 2.0):
            q, k, v = (up(torch.randn(1, 12, 4096, 64) * s) for s in (scale, scale, 1.0))
            compare(f"random x{scale}", q, k, v)
            if scale == 1.0:
                timed("own", lambda: global_attention(q, k, v, memory_config=L1))
                timed("stock", lambda: stock(q, k, v))
            for t in (q, k, v):
                ttnn.deallocate(t)
    if "real" in what:
        spec = importlib.util.spec_from_file_location("im", os.path.join(os.path.dirname(__file__), "image_set.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ims = list(mod.image_set("dev").values())
        m = em.TtPplxContextualEmbedder(dev)
        m.model.use_trace = False
        seen, orig = [], fast.heads_rope

        def hook(*a, **kw):
            r = orig(*a, **kw)
            seen.append([ttnn.to_torch(x).float() for x in r])
            return r

        fast.heads_rope = hook
        for i, im in enumerate(ims):
            seen.clear()
            m.run_features(m.inputs.prepare_images([im], chunks=8, min_pixels=16384, max_pixels=1800000), "image")
            for b, (q, k, v) in enumerate(seen):
                a = q @ k.transpose(-1, -2) / 8
                top = a.amax(-1)
                print(
                    f"RANGE im {i} block {b}: logits {float(a.min()):.1f} .. {float(a.max()):.1f}, row max >= "
                    f"{float(top.min()):.1f}, |q||k|/8 {float((q.norm(dim=-1).amax(-1) * k.norm(dim=-1).amax(-1)).max() / 8):.1f}",
                    flush=True,
                )
            if i == 0:
                keep = [list(x) for x in seen]
        fast.heads_rope = orig
        for b, qkv in enumerate(keep):
            ts = [up(x) for x in qkv]
            compare(f"real block {b}", *ts)
            for t in ts:
                ttnn.deallocate(t)
    ttnn.close_device(dev)


main()
