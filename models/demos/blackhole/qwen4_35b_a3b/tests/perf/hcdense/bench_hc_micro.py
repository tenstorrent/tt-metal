# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE part A P1 microbench (ONE chip, via chips.sh): the two big stock costs of the HC read chain in isolation.
(a) rms_norm over [1,4,32,2048]: interleaved DRAM / L1 vs block-sharded (LayerNormShardedMultiCoreProgramConfig), 8x4 and 8x2 grids.
(b) the K=8192 down|inject matmul: N-sharded DRAM matmul (1 reader / pipeline) vs K-split over the 8 banks with the batched DRAM-sharded
    program (weight [1,8,1024,288] height-sharded, one K slice per bank, no N padding) + on-chip sum of the 8 partials."""
import argparse
import json
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import make_residual, open_dev, pcc, trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, dm
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import EPS, FLAT, PARTIAL_WIDTH

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--what", default="norm,kbatch")
ap.add_argument("--secs", type=float, default=0.8)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


dev = open_dev()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"))
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
R4 = make_residual(3)


def run(name, fn, ref=None, getter=None, **kw):
    try:
        out = fn()
        p = None
        if ref is not None:
            o = getter(out)
            p = round(pcc(o, ref), 6)
        for t in out if isinstance(out, (tuple, list)) else (out,):
            ttnn.deallocate(t)
        t = trace_time(dev, fn, reps=10, secs=a.secs)
        rec(ev="micro", name=name, pcc=p, **t, **kw)
    except Exception as e:
        rec(
            ev="micro",
            name=name,
            error=" | ".join(l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---"))[
                :400
            ],
        )


if "norm" in a.what:
    ref = R4.float() * torch.rsqrt(R4.float().square().mean(-1, keepdim=True) + EPS)
    Rt = R4.reshape(1, 4, 32, 2048)
    for tag, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
        R = ttnn.from_torch(Rt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        run(
            f"norm_inter_{tag}",
            lambda: ttnn.rms_norm(R, epsilon=EPS, memory_config=mc, compute_kernel_config=ckc),
            ref,
            lambda o: ttnn.to_torch(o).float().reshape(4, 32, 2048),
        )
        ttnn.deallocate(R)
    # block-sharded grids: (cores across width gx) x (cores down height gy); shard = [128/gy, 2048/gx]
    for gx, gy in ((8, 4), (16, 4), (4, 4), (8, 2), (8, 1), (32, 4)):
        for sbw in (1, 2, 4):
            try:
                sh = (128 // gy, 2048 // gx)
                mc = ttnn.create_sharded_memory_config(
                    sh,
                    ttnn.CoreGrid(x=gx, y=gy),
                    ttnn.ShardStrategy.BLOCK,
                    ttnn.ShardOrientation.ROW_MAJOR,
                    use_height_and_width_as_shard_shape=True,
                )
                R = ttnn.from_torch(Rt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
                pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                    compute_with_storage_grid_size=(gx, gy),
                    subblock_w=sbw,
                    block_h=sh[0] // 32,
                    block_w=sh[1] // 32,
                    inplace=False,
                )
                run(
                    f"norm_sharded_{gx}x{gy}_sb{sbw}",
                    lambda: ttnn.rms_norm(
                        R, epsilon=EPS, memory_config=mc, program_config=pc, compute_kernel_config=ckc
                    ),
                    ref,
                    lambda o: ttnn.to_torch(o).float().reshape(4, 32, 2048),
                )
                ttnn.deallocate(R)
            except Exception as e:
                rec(ev="micro", name=f"norm_sharded_{gx}x{gy}_sb{sbw}", error=str(e).splitlines()[0][:200])

if "kbatch" in a.what:
    g = torch.Generator().manual_seed(1)
    Wt = torch.randn(1, 1, FLAT, PARTIAL_WIDTH, generator=g) / FLAT**0.5
    xt = torch.randn(1, 1, 32, FLAT, generator=g).bfloat16()
    ref = (xt.float() @ Wt.float()).reshape(32, PARTIAL_WIDTH)
    banks = dm._dram_bank_count(dev)
    workers = dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.RISCV_0_default)
    wgrid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in workers])
    dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    kb = FLAT // banks  # 1024

    def hs(grid, bt, shape):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, bt, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR)
        )

    for dn in ("bf16", "bf8"):
        fid = dm.dense_math_fidelity_name(DTYPES[dn])
        ck = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # baseline: N-sharded single reader / pipeline (same as hc_stock down)
        for var in ("sh1_32", "pipe3_32", "pipe2_32", "pipe3_16"):
            w = x = None
            try:
                from models.demos.blackhole.qwen4_35b_a3b.ttnn import dense_stock as ds

                fn, w, x, meta = ds.build(dev, xt.float(), Wt, dn, var, out_dtype=ttnn.float32)
                run(
                    f"down_nshard_{dn}_{var}",
                    fn,
                    ref,
                    lambda o: ttnn.to_torch(o).float().reshape(32, -1)[:, :PARTIAL_WIDTH],
                    nominal_bytes=meta["nominal_bytes"],
                    streamed=meta["streamed_bytes"],
                )
            except Exception as e:
                rec(ev="micro", name=f"down_nshard_{dn}_{var}", error=str(e).splitlines()[0][:200])
            for t_ in (w, x):
                if t_ is not None:
                    ttnn.deallocate(t_)
        wb = ttnn.from_torch(
            Wt.reshape(1, banks, kb, PARTIAL_WIDTH),
            dtype=DTYPES[dn],
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=hs(dgrid, ttnn.BufferType.DRAM, (kb, PARTIAL_WIDTH)),
        )
        xb = ttnn.from_torch(
            xt.reshape(32, banks, kb).permute(1, 0, 2).reshape(1, banks, 32, kb),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=hs(wgrid, ttnn.BufferType.L1, (32, kb)),
        )
        for odt, odn in ((ttnn.float32, "fp32"), (ttnn.bfloat16, "bf16")):
            for ibw in (2, 4, 8, 16, 32):
                pc = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
                    in0_block_w=ibw, per_core_M=1, per_core_N=PARTIAL_WIDTH // 32, fused_activation=None
                )
                om = hs(wgrid, ttnn.BufferType.L1, (32, PARTIAL_WIDTH))

                def mm():
                    return ttnn.linear(xb, wb, program_config=pc, memory_config=om, dtype=odt, compute_kernel_config=ck)

                def mm_sum():
                    o = mm()
                    oi = ttnn.sharded_to_interleaved(o, ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(o)
                    r = ttnn.experimental.fast_reduce_nc(
                        oi, dims=[1], output=None, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG
                    )
                    ttnn.deallocate(oi)
                    return r

                nb = (FLAT // 32) * (PARTIAL_WIDTH // 32) * {"bf16": 2048, "bf8": 1088}[dn]
                run(f"down_kbatch_{dn}_{odn}_ibw{ibw}_matmul_only", mm, nominal_bytes=nb)
                run(
                    f"down_kbatch_{dn}_{odn}_ibw{ibw}_plus_sum",
                    mm_sum,
                    ref,
                    lambda o: ttnn.to_torch(o).float().reshape(32, -1)[:, :PARTIAL_WIDTH],
                    nominal_bytes=nb,
                )
        ttnn.deallocate(wb)
        ttnn.deallocate(xb)
rec(ev="done")
ttnn.close_mesh_device(dev)
