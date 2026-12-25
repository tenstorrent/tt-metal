# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated device times of the vision tower's ops under several program configs (random data).

    python vision_op_sweep.py [mm] [sdpa] [ln] [--rows 4096]"""

import argparse
import math
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em

F = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
B16, B8 = ttnn.bfloat16, ttnn.bfloat8_b


def ckc(fid, fp32=True, approx=False):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=F[fid], math_approx_mode=approx, fp32_dest_acc_en=fp32, packer_l1_acc=True
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", nargs="*", default=["mm", "sdpa", "ln"])
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--n", type=int, default=12)
    a = p.parse_args()
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    g = dev.compute_with_storage_grid_size()
    M = a.rows
    mem = ttnn.L1_MEMORY_CONFIG if M <= 4608 else ttnn.DRAM_MEMORY_CONFIG
    dram = ttnn.DRAM_MEMORY_CONFIG

    def rnd(shape, dt, mc=mem):
        return ttnn.from_torch(torch.randn(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

    def bench(name, fn):
        try:
            for _ in range(2):
                ttnn.deallocate(fn())
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(a.n):
                ttnn.deallocate(fn())
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            print(f"SWEEP M{M} {name:<62} {(time.perf_counter() - t) / a.n * 1e6:8.1f} us", flush=True)
            ttnn.release_trace(dev, tid)
        except Exception as e:  # noqa: BLE001
            msg = [x for x in str(e).splitlines() if x.strip()]
            print(f"SWEEP M{M} {name:<62} FAILED {' '.join(msg[:3])[:200]}", flush=True)

    mmm = ttnn.experimental.minimal_matmul
    U = ttnn.UnaryWithParam
    T = ttnn.UnaryOpType

    def cfg(m, k, n, h, w):
        return ttnn.MinimalMatmulConfig(
            M_block_size=m, K_block_size=k, N_block_size=n, subblock_h=h, subblock_w=w, compute_with_storage_grid_size=g
        )

    if "mm" in a.what:
        x = rnd((1, 1, M, 768), B16)
        x8 = rnd((1, 1, M, 3072), B8)
        w1, b1 = rnd((1, 1, 768, 3072), B8, dram), rnd((1, 1, 1, 3072), B16, dram)
        w2, b2 = rnd((1, 1, 3072, 768), B8, dram), rnd((1, 1, 1, 768), B16, dram)
        wq, bq = rnd((1, 1, 768, 2304), B8, dram), rnd((1, 1, 1, 2304), B16, dram)
        wp = rnd((1, 1, 768, 768), B8, dram)
        for act, nm in (
            (None, "none"),
            (U(T.GELU_TANH, 1.0), "tanh_fast"),
            (U(T.GELU_TANH, 0.0), "tanh_acc"),
            (U(T.GELU, 1.0), "lut"),
            (U(T.GELU, 0.0), "erf"),
        ):
            for fp in (True, False):
                bench(
                    f"fc1 default hifi2 fp32={fp} act={nm}",
                    lambda: mmm(
                        x,
                        w1,
                        bias_tensor=b1,
                        fused_activation=act,
                        dtype=B8,
                        memory_config=mem,
                        compute_kernel_config=ckc("hifi2", fp),
                    ),
                )
        for fid in ("lofi", "hifi2"):
            for c in (
                (8, 8, 8, 2, 2),
                (12, 8, 8, 4, 1),
                (12, 12, 8, 4, 1),
                (12, 24, 8, 4, 1),
                (12, 24, 4, 4, 1),
                (4, 24, 8, 4, 1),
                (4, 8, 16, 1, 4),
            ):
                bench(
                    f"fc1 {c} {fid}",
                    lambda: mmm(
                        x,
                        w1,
                        bias_tensor=b1,
                        dtype=B8,
                        memory_config=mem,
                        config=cfg(*c),
                        compute_kernel_config=ckc(fid),
                    ),
                )
            for c in ((12, 12, 4, 4, 1), (12, 24, 3, 4, 1), (12, 24, 8, 4, 1), (6, 24, 3, 2, 1), (12, 48, 3, 4, 1)):
                bench(
                    f"fc2 {c} {fid}",
                    lambda: mmm(
                        x8,
                        w2,
                        bias_tensor=b2,
                        dtype=B16,
                        memory_config=mem,
                        config=cfg(*c),
                        compute_kernel_config=ckc(fid),
                    ),
                )
            for c in ((12, 12, 8, 4, 1), (12, 24, 8, 4, 1), (12, 24, 4, 4, 1)):
                bench(
                    f"qkv {c} {fid}",
                    lambda: mmm(
                        x,
                        wq,
                        bias_tensor=bq,
                        dtype=B16,
                        memory_config=mem,
                        config=cfg(*c),
                        compute_kernel_config=ckc(fid),
                    ),
                )
            for c in ((12, 12, 3, 4, 1), (12, 24, 3, 4, 1)):
                bench(
                    f"proj {c} {fid}",
                    lambda: mmm(
                        x,
                        wp,
                        bias_tensor=b2,
                        dtype=B16,
                        memory_config=mem,
                        config=cfg(*c),
                        compute_kernel_config=ckc(fid),
                    ),
                )
        h = rnd((1, 1, M, 3072), B8)
        for nm, u in (("tanh_fast", U(T.GELU_TANH, 1.0)), ("lut", U(T.GELU, 1.0))):
            bench(f"unary gelu {nm} bfp8", lambda: ttnn.unary_chain(h, [u], memory_config=mem))
    if "mm2d" in a.what:
        from models.demos.pplx_embed_v2_context.tt.mm_config import prefill_linear_kwargs

        x, x8, h8 = rnd((1, 1, M, 768), B16), rnd((1, 1, M, 768), B8), rnd((1, 1, M, 3072), B8)
        for fid in ("lofi", "hifi2"):
            for nm, k, n, xs in (
                ("fc1", 768, 3072, (x, x8)),
                ("fc2", 3072, 768, (h8,)),
                ("qkv", 768, 2304, (x, x8)),
                ("proj", 768, 768, (x, x8)),
            ):
                for wm in (dram, ttnn.L1_MEMORY_CONFIG):
                    w, bi = rnd((1, 1, k, n), B8, wm), rnd((1, 1, 1, n), B16, wm)
                    where = "L1" if wm is not dram else "DRAM"
                    for xx in xs:
                        ty = str(xx.dtype).split(".")[-1]
                        for ac in (True, False):
                            kw = prefill_linear_kwargs(
                                dev,
                                M,
                                k,
                                n,
                                w_dtype=B8,
                                act_dtype=xx.dtype,
                                out_dtype=B8,
                                fidelity=fid,
                                fp32_acc=ac,
                                memory_config=mem,
                            )
                            bench(f"{nm} 2D {fid} {ty} w{where} fp32={ac}", lambda: ttnn.linear(xx, w, bias=bi, **kw))
                        for c in ((8, 8, 8, 2, 2), (6, 8, 3, 2, 1), (12, 8, 5, 4, 1), (4, 8, 4, 1, 4)):
                            bench(
                                f"{nm} min{c} {fid} {ty} w{where}",
                                lambda: mmm(
                                    xx,
                                    w,
                                    bias_tensor=bi,
                                    dtype=B8,
                                    memory_config=mem,
                                    config=cfg(*c),
                                    compute_kernel_config=ckc(fid, True),
                                ),
                            )
                    ttnn.deallocate(w)
                    ttnn.deallocate(bi)
    if "sdpa" in a.what:
        b = M // 4096
        q, k, v = (rnd((b, 12, 4096, 64), B8) for _ in range(3))
        q16, k16 = (rnd((b, 12, 4096, 64), B16) for _ in range(2))
        for fid in ("lofi", "hifi2"):
            for qc, kc in ((8, 16), (8, 32), (15, 8), (15, 16), (15, 32), (13, 16), (16, 16), (12, 16), (4, 32)):
                pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=g, q_chunk_size=qc * 32, k_chunk_size=kc * 32, exp_approx_mode=True
                )
                bench(
                    f"sdpa q{qc} k{kc} {fid}",
                    lambda: ttnn.transformer.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        is_causal=False,
                        output_concat_heads=True,
                        memory_config=mem,
                        program_config=pc,
                        compute_kernel_config=ckc(fid, False),
                    ),
                )
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=g, q_chunk_size=256, k_chunk_size=512, exp_approx_mode=True
        )
        bench(
            "sdpa q8 k16 hifi2 bf16 q/k",
            lambda: ttnn.transformer.scaled_dot_product_attention(
                q16,
                k16,
                v,
                is_causal=False,
                output_concat_heads=True,
                memory_config=mem,
                program_config=pc,
                compute_kernel_config=ckc("hifi2", False),
            ),
        )
    if "ln" in a.what:
        x = rnd((1, 1, M, 768), B16)
        w, b = rnd((1, 1, 1, 768), B16, dram), rnd((1, 1, 1, 768), B16, dram)
        for fid, fp in (("hifi4", True), ("hifi2", True), ("hifi4", False), ("lofi", False)):
            bench(
                f"layer_norm {fid} fp32={fp}",
                lambda: ttnn.layer_norm(
                    x, epsilon=1e-6, weight=w, bias=b, memory_config=mem, compute_kernel_config=ckc(fid, fp)
                ),
            )
        bench(
            "layer_norm no weight hifi4",
            lambda: ttnn.layer_norm(x, epsilon=1e-6, memory_config=mem, compute_kernel_config=ckc("hifi4")),
        )
        bench("add", lambda: ttnn.add(x, x, memory_config=mem))
    if "gelu" in a.what:
        from models.demos.pplx_embed_v2_context.tt.vision.gelu_lut import gelu_lut

        x = torch.randn(1, 1, M, 3072).to(torch.bfloat16).float() * 2
        tx = ttnn.from_torch(x, dtype=B8, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
        o = ttnn.to_torch(gelu_lut(tx, B16, mem)).float()
        x = ttnn.to_torch(tx).float()
        e = (o - torch.nn.functional.gelu(x, approximate="tanh")).abs()
        print(f"SWEEP gelu_lut abs error max {e.max():.4f} mean {e.mean():.5f}", flush=True)
        bench("gelu_lut", lambda: gelu_lut(tx, B8, mem))
    if "rope" in a.what:
        from models.demos.pplx_embed_v2_context.tt.vision.heads_rope import heads_rope

        b = M // 4096
        x = torch.randn(1, 1, M, 2304).to(torch.bfloat16).float()
        ang = torch.rand(M // b, 32) * 6
        rot = torch.cat((ang.cos(), ang.sin()), dim=-1).to(torch.bfloat16).float()
        tx = ttnn.from_torch(x, dtype=B16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
        tr = ttnn.from_torch(rot[None, None], dtype=B16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = [ttnn.to_torch(t).float() for t in heads_rope(tx, tr, b, 12, B8, mem)]
        ref = x.view(b, M // b, 3, 12, 64).permute(2, 0, 3, 1, 4)
        c, sn = (t.repeat(1, 2) for t in rot.split(32, dim=-1))
        rh = torch.cat((-ref[..., 32:], ref[..., :32]), dim=-1)
        for nm, o, r in zip("qkv", out, (ref[0] * c + rh[0] * sn, ref[1] * c + rh[1] * sn, ref[2])):
            print(f"SWEEP heads_rope {nm} max abs error {(o - r).abs().max():.4f}", flush=True)

        def run():
            q, k, v = heads_rope(tx, tr, b, 12, B8, mem)
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            return v

        bench("heads_rope", run)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
