# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-tinytile T1: STOCK ops at tile heights 32 / 16 / 8 / 4 on ONE chip, trace-replay timing + PCC. ONE op family per process.

    chips.sh run b2-tinytile -- timeout -s TERM 120 python bench_tiles.py <family> <out.jsonl> [--heights 32,16,8,4] [--cases a,b]

families
  mm_dsh    stock DRAM-sharded decode matmul (``Lin`` config of ttnn/layer.py: pipeline readers, bank-sharded weight) with the activation tile (h, 32):
            rows = h live rows. h < 16 is expected to be REJECTED on the host (matmul_device_operation.cpp:1683, #42927): recorded, not launched.
  mm_reuse  stock ``MatmulMultiCoreReuseProgramConfig`` matmul, interleaved weights (the only stock config that accepts bfp8 weights with tile_h < 16):
            isolates the compute effect of the tile height at a fixed (interleaved) read path.
  retile    ttnn.tilize: row-major -> tile (h,32), tile 32 -> tile h, tile h -> tile 32 (glue cost of a mixed-tile chain).
  eltwise   add / multiply / silu / typecast / rms_norm with a tile (h,32) TILE input (host-side validation rejects expected; nothing launches).
  emb       ttnn.embedding row-major output of h ids + tilize to (h,32) vs the stock tilized-output path (32 ids).
Every case: first call eager (reject => recorded and skipped, never launched), PCC vs a torch reference of the SAME dequantized weights (live rows),
then trace_time (>= 8 windows x 5 replays of 10 back-to-back units): median/min us per unit.
"""
import json
import math
import os
import sys
import time
import traceback

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc, trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, dm

# (name, K, N, dtype, nc storage cores, readers per bank, ibw): the per-chip dense linears of the TP4 design (ttnn/layer.py Lin call sites, TARGETS s3)
MM_CASES = [
    ("gdn_in", 2048, 3136, "bf8", 32, 2, None),
    ("gdn_out", 1024, 2048, "bf8", 16, 2, None),
    (
        "gdn_in_pad",
        2048,
        3584,
        "bf8",
        32,
        2,
        None,
    ),  # N padded to the 2-reader bank layout (14 tiles per bank) like the converter files
    ("qsa_proj_pad", 2048, 5632, "bf8", 32, 2, None),
    ("qsa_proj", 2048, 5248, "bf8", 32, 2, None),
    ("qsa_out", 2048, 2048, "bf8", 32, 2, None),
    ("hc_down", 8192, 288, "bf16", 32, 1, None),
    ("hc_up", 256, 8192, "bf16", 8, 1, None),
    ("shared_gu", 2048, 288, "bf8", 32, 1, None),
    ("shared_down", 128, 2048, "bf8", 4, 1, None),
    ("router", 2048, 256, "bf16", 32, 1, None),
    ("lm_head", 2048, 62080, "bf8", 32, 1, None),
]


def ckc_for(dev, dtype_name):
    fid = os.environ.get("TINYTILE_FID") or dm.dense_math_fidelity_name(
        DTYPES[dtype_name]
    )  # TINYTILE_FID = fidelity probe
    return fid, ttnn.init_device_compute_kernel_config(
        dev.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, fid),
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def first_line(e):
    s = str(e).strip().splitlines()
    return (s[0] if s else repr(e))[:240]


def weight(dev, K, N, dtype_name, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(K, N, generator=g) * (1.0 / math.sqrt(K))).bfloat16()
    host = ttnn.from_torch(w.reshape(1, 1, K, N), dtype=DTYPES[dtype_name], layout=ttnn.TILE_LAYOUT)
    deq = ttnn.to_torch(host).reshape(K, N).float()
    return host, deq


def act(h, K, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(h, K, generator=g).bfloat16()


def emit(fo, **k):
    print(json.dumps(k), flush=True)
    fo.write(json.dumps(k) + "\n")
    fo.flush()


def storage_grid(nc):
    return ttnn.CoreGrid(x=nc, y=1) if nc <= 8 else ttnn.CoreGrid(x=8, y=nc // 8)


# ------------------------------------------------------------------------------------------------ mm_dsh
def build_mm_dsh(dev, h, K, N, dtype_name, nc, readers, ibw, out_mc=None):
    host, deq = weight(dev, K, N, dtype_name)
    w = ttnn.to_device(host, dev, memory_config=dm.dram_sharded_weight_memory_config(dev, K, N))
    _, pc0 = dm.dram_sharded_matmul_configs(dev, K, N, num_cores=nc)
    act_mc = ttnn.create_sharded_memory_config(
        (h, K // nc),
        storage_grid(nc),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    kw = dict(num_workers_per_dram_bank=readers, use_multicore_pipeline=True) if readers > 1 else {}
    pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=ibw or pc0.in0_block_w, per_core_M=1, per_core_N=pc0.per_core_N, fused_activation=None, **kw
    )
    _, ckc = ckc_for(dev, dtype_name)
    x_t = act(h, K)
    x = ttnn.from_torch(
        x_t.reshape(1, 1, h, K),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((h, 32)),
        device=dev,
        memory_config=act_mc,
    )

    def fn():
        return ttnn.linear(
            x,
            w,
            program_config=pc,
            memory_config=out_mc or ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=ckc,
        )

    ref = x_t.float() @ deq
    return fn, ref, dict(streamed_MB=round(K * N * (1088 / 1024 if dtype_name == "bf8" else 2.0) / 1e6, 2))


# ------------------------------------------------------------------------------------------------ mm_reuse
def build_mm_reuse(dev, h, K, N, dtype_name, nc, readers, ibw):
    host, deq = weight(dev, K, N, dtype_name)
    w = ttnn.to_device(host, dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x_t = act(h, K)
    x = ttnn.from_torch(
        x_t.reshape(1, 1, h, K),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((h, 32)),
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    # the non-mcast reuse config computes a whole [per_core_M, N] block per core (N == per_core_N): ONE core for M = 1 tile row,
    # so this isolates the per-weight-tile compute cost vs the tile height (one core, interleaved DRAM weights)
    Kt, Nt = K // 32, math.ceil(N / 32)
    per_core_n = Nt
    ibw_ = max(d for d in range(1, 9) if Kt % d == 0)
    osw = max(d for d in range(1, min(per_core_n, 4) + 1) if per_core_n % d == 0)
    pc = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(1, 1),
        in0_block_w=ibw_,
        out_subblock_h=1,
        out_subblock_w=osw,
        per_core_M=1,
        per_core_N=per_core_n,
    )
    _, ckc = ckc_for(dev, dtype_name)

    def fn():
        return ttnn.matmul(
            x,
            w,
            program_config=pc,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=ckc,
        )

    return fn, x_t.float() @ deq, dict(per_core_n=per_core_n, in0_block_w=ibw_)


def run_mm(dev, fo, which, heights, cases, builder):
    ref_us = {}
    for name, K, N, dt, nc, rd, ibw in MM_CASES:
        if cases and name not in cases:
            continue
        for h in heights:
            rec = dict(fam=which, case=name, K=K, N=N, dtype=dt, h=h, rows=h)
            try:
                fn, ref, meta = builder(dev, h, K, N, dt, nc, rd, ibw)
                out = fn()
                ttnn.synchronize_device(dev)
                o = ttnn.to_torch(out)
                o = o.reshape(-1, o.shape[-1])[:h, :N].float()
                rec["pcc"] = round(pcc(o, ref), 6)
                rec["out_tile"] = list(out.tile.tile_shape)
                ttnn.deallocate(out)
                t = trace_time(dev, fn)
                rec.update(t, status="ok", fid=ckc_for(dev, dt)[0], **meta)
                ref_us.setdefault(name, {})[h] = t["median_us"]
                if 32 in ref_us[name]:
                    rec["vs_h32"] = round(t["median_us"] / ref_us[name][32], 3)
            except Exception as e:  # noqa: BLE001  host-side validation rejects arrive here (nothing was launched)
                rec.update(status="reject_or_error", msg=first_line(e))
            emit(fo, **rec)


# ------------------------------------------------------------------------------------------------ retile
def run_retile(dev, fo, heights, cases):
    W = 2048
    for h in heights:
        for src in ("rm_to_h", "h_to_32", "t32_to_h", "il32_to_sh32", "il32_to_sh32_retile_h", "sh_h_to_il"):
            rec = dict(fam="retile", case=src, h=h, W=W)
            try:
                x_t = act(h, W)
                if src in ("il32_to_sh32", "il32_to_sh32_retile_h", "sh_h_to_il"):
                    # the real chain glue at K=2048, nc=32 (gdn_in): L1 interleaved tile-32 block -> sharded act shard (+ retile to tile h);
                    # sh_h_to_il = the matmul output (tile h, L1 width-sharded) back to L1 interleaved (stock s2i rejects tiny tiles)
                    if src != "sh_h_to_il" and h == 32 and src.endswith("retile_h"):
                        continue

                    def shard_mc(rows, width):
                        return ttnn.create_sharded_memory_config(
                            (rows, width // 32),
                            storage_grid(32),
                            ttnn.ShardStrategy.WIDTH,
                            ttnn.ShardOrientation.ROW_MAJOR,
                            use_height_and_width_as_shard_shape=True,
                        )

                    if src == "sh_h_to_il":
                        x = ttnn.from_torch(
                            x_t.reshape(1, 1, h, W),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            tile=ttnn.Tile((h, 32)),
                            device=dev,
                            memory_config=shard_mc(h, W),
                        )
                        fn = lambda: ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
                    else:
                        x32 = ttnn.from_torch(
                            torch.cat([x_t, torch.zeros(32 - h, W).bfloat16()]).reshape(1, 1, 32, W),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                        )
                        if src == "il32_to_sh32":
                            fn = lambda: ttnn.to_memory_config(x32, shard_mc(32, W))
                        else:
                            fn = lambda: ttnn.tilize(
                                ttnn.to_memory_config(x32, shard_mc(32, W)),
                                tile=ttnn.Tile((h, 32)),
                                memory_config=shard_mc(h, W),
                            )
                elif src == "rm_to_h":
                    x = ttnn.from_torch(
                        x_t.reshape(1, 1, h, W),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    fn = lambda: ttnn.tilize(x, tile=ttnn.Tile((h, 32)), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                elif src == "h_to_32":
                    x = ttnn.from_torch(
                        x_t.reshape(1, 1, h, W),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        tile=ttnn.Tile((h, 32)),
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    fn = lambda: ttnn.tilize(x, tile=ttnn.Tile((32, 32)), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                else:
                    x = ttnn.from_torch(
                        x_t.reshape(1, 1, h, W),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    fn = lambda: ttnn.tilize(x, tile=ttnn.Tile((h, 32)), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                out = fn()
                ttnn.synchronize_device(dev)
                o = ttnn.to_torch(out).reshape(-1, W)[:h].float()
                rec["pcc"] = round(pcc(o, x_t.float()), 6)
                rec["out_tile"] = list(out.tile.tile_shape)
                ttnn.deallocate(out)
                rec.update(trace_time(dev, fn), status="ok")
            except Exception as e:  # noqa: BLE001
                rec.update(status="reject_or_error", msg=first_line(e))
            emit(fo, **rec)


# ------------------------------------------------------------------------------------------------ outglue
def run_outglue(dev, fo, heights, cases):
    """Way back from a tile-h L1 width-sharded matmul output [1,1,h,N] to the tile-32 world (stock ops only). N=2048, nc=32."""
    N, nc = 2048, 32
    for h in heights:
        x_t = act(h, N)
        smc = ttnn.create_sharded_memory_config(
            (h, N // nc),
            storage_grid(nc),
            ttnn.ShardStrategy.WIDTH,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        x = ttnn.from_torch(
            x_t.reshape(1, 1, h, N),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile((h, 32)),
            device=dev,
            memory_config=smc,
        )
        smc32 = ttnn.create_sharded_memory_config(
            (32, N // nc),
            storage_grid(nc),
            ttnn.ShardStrategy.WIDTH,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        ops = {
            "s2i": lambda: ttnn.sharded_to_interleaved(x, ttnn.L1_MEMORY_CONFIG),
            "tilize_up_to_il": lambda: ttnn.tilize(x, tile=ttnn.Tile((32, 32)), memory_config=ttnn.L1_MEMORY_CONFIG),
            "tilize_up_to_sh32": lambda: ttnn.tilize(x, tile=ttnn.Tile((32, 32)), memory_config=smc32),
            "tilize_same_to_il": lambda: ttnn.tilize(x, tile=ttnn.Tile((h, 32)), memory_config=ttnn.L1_MEMORY_CONFIG),
            "to_layout_rm": lambda: ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT),
            "typecast_fp32": lambda: ttnn.typecast(x, ttnn.float32),
            "reshard_sh32": lambda: ttnn.to_memory_config(x, smc32),
            "typecast_fp32_il": lambda: ttnn.typecast(x, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG),
            "typecast_fp32_sh32": lambda: ttnn.typecast(x, ttnn.float32, memory_config=smc32),
            "typecast_u32_il": lambda: ttnn.typecast(x, ttnn.uint32, memory_config=ttnn.L1_MEMORY_CONFIG),
        }
        for name, fn in ops.items():
            if cases and name not in cases:
                continue
            rec = dict(fam="outglue", case=name, h=h, N=N)
            try:
                out = fn()
                ttnn.synchronize_device(dev)
                o = ttnn.to_torch(out).reshape(-1, N)[:h].float()
                rec["pcc"] = round(pcc(o, x_t.float()), 6)
                rec["out_tile"] = list(out.tile.tile_shape) if out.layout == ttnn.TILE_LAYOUT else "RM"
                ttnn.deallocate(out)
                rec.update(trace_time(dev, fn), status="ok")
            except Exception as e:  # noqa: BLE001
                rec.update(status="reject_or_error", msg=first_line(e))
            emit(fo, **rec)


# ------------------------------------------------------------------------------------------------ eltwise / norm (host-side rejects expected)
def run_eltwise(dev, fo, heights, cases):
    W = 2048
    for h in heights:
        x_t = act(h, W)
        x = ttnn.from_torch(
            x_t.reshape(1, 1, h, W),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile((h, 32)),
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x_rm = ttnn.from_torch(
            x_t.reshape(1, 1, h, W),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        gamma = ttnn.from_torch(
            torch.ones(1, 1, 1, W).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ops = {
            "add": lambda: ttnn.add(x, x),
            "multiply": lambda: ttnn.multiply(x, x),
            "silu": lambda: ttnn.silu(x),
            "typecast_fp32": lambda: ttnn.typecast(x, ttnn.float32),
            "rms_norm": lambda: ttnn.rms_norm(x, weight=gamma, epsilon=1e-6),
            # row-major input is the stock rms_norm's only tile-free entry (layernorm_device_operation.cpp:78-86): tilizes internally
            "rms_norm_rm": lambda: ttnn.rms_norm(x_rm, weight=gamma, epsilon=1e-6),
        }
        for name, fn in ops.items():
            if cases and name not in cases:
                continue
            rec = dict(fam="eltwise", case=name, h=h, W=W)
            try:
                out = fn()  # a host TT_FATAL here means nothing was dispatched
                ttnn.synchronize_device(dev)
                o = ttnn.to_torch(out).reshape(-1, W)[:h].float()
                rec.update(
                    status="ok" if h == 32 else "ok_UNEXPECTED_launched",
                    out_tile=list(out.tile.tile_shape),
                    finite=bool(torch.isfinite(o).all()),
                )
                if name == "typecast_fp32":
                    rec["pcc"] = round(pcc(o, x_t.float()), 6)
                    rec["max_abs"] = float((o - x_t.float()).abs().max())
                ttnn.deallocate(out)
                rec.update(trace_time(dev, fn))
            except Exception as e:  # noqa: BLE001
                rec.update(status="reject", msg=first_line(e))
            emit(fo, **rec)


# ------------------------------------------------------------------------------------------------ embedding
def run_emb(dev, fo, heights, cases):
    V, W = 32768, 2048
    g = torch.Generator().manual_seed(3)
    table_t = torch.randn(V, W, generator=g).bfloat16()
    table = ttnn.from_torch(
        table_t.reshape(1, 1, V, W),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for h in heights:
        for mode in ("rm_then_tilize", "stock_tile32"):
            if mode == "stock_tile32" and h != 32:
                continue
            rec = dict(fam="emb", case=mode, h=h)
            try:
                ids_t = torch.randint(0, V, (1, h), generator=g, dtype=torch.int32)
                ids = ttnn.from_torch(
                    ids_t,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                if mode == "rm_then_tilize":
                    fn = lambda: ttnn.tilize(
                        ttnn.embedding(ids, table, layout=ttnn.ROW_MAJOR_LAYOUT), tile=ttnn.Tile((h, 32))
                    )
                else:
                    fn = lambda: ttnn.embedding(ids, table, layout=ttnn.TILE_LAYOUT)
                out = fn()
                ttnn.synchronize_device(dev)
                o = ttnn.to_torch(out).reshape(-1, W)[:h].float()
                rec["pcc"] = round(pcc(o, table_t[ids_t.reshape(-1).long()].float()), 6)
                ttnn.deallocate(out)
                rec.update(trace_time(dev, fn), status="ok")
            except Exception as e:  # noqa: BLE001
                rec.update(status="reject_or_error", msg=first_line(e))
            emit(fo, **rec)


def main():
    fam, out = sys.argv[1], sys.argv[2]
    heights = [32, 16, 8, 4]
    cases = None
    for i, a in enumerate(sys.argv[3:], 3):
        if a == "--heights":
            heights = [int(v) for v in sys.argv[i + 1].split(",")]
        if a == "--cases":
            cases = set(sys.argv[i + 1].split(","))
    dev = open_dev()
    t0 = time.time()
    try:
        with open(out, "a") as fo:
            if fam == "mm_dsh":
                run_mm(dev, fo, fam, heights, cases, build_mm_dsh)
            elif fam == "mm_reuse":
                run_mm(dev, fo, fam, heights, cases, build_mm_reuse)
            elif fam == "retile":
                run_retile(dev, fo, heights, cases)
            elif fam == "outglue":
                run_outglue(dev, fo, heights, cases)
            elif fam == "mm_dsh1":
                # ONE reader per bank, no pipeline flag: the legacy DRAM-sharded program that a 16-row in0 tile falls back to
                # (use_dram_sharded_multicore() requires full 32x32 in0/in1 tiles, matmul_utilities.cpp:598-616); h=32 here = same program
                run_mm(
                    dev,
                    fo,
                    fam,
                    heights,
                    cases,
                    lambda d, h, K, N, dt, nc, rd, ibw: build_mm_dsh(d, h, K, N, dt, nc, 1, ibw),
                )
            elif fam == "mm_dsh_il":
                # DRAM-sharded program with an INTERLEAVED L1 output request (can the matmul skip the s2i glue?)
                run_mm(dev, fo, fam, heights, cases, lambda *a: build_mm_dsh(*a, out_mc=ttnn.L1_MEMORY_CONFIG))
            elif fam == "eltwise":
                run_eltwise(dev, fo, heights, cases)
            elif fam == "emb":
                run_emb(dev, fo, heights, cases)
            else:
                raise SystemExit(f"unknown family {fam}")
    finally:
        ttnn.close_mesh_device(dev)
    print(f"done {fam} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
