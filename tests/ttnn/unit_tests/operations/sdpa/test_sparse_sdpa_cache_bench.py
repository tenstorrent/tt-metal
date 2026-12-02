# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fast dev loop for sparse_sdpa KV caching: replay captured GLM-5.3 calls (one device open, many cases).

SDPA_CASES: "L58-median-128k:12,28;L42-max-512k:1" (captures in SDPA_CAPTURE_DIR/<case>_chip<N>.pt).
SDPA_VARIANTS: "0,1" -> stage_kv values run per case (0 first gives the bit-exact reference).
SDPA_GRID: "8x10" (cols x rows from (0, 0), default), "full" (the whole compute grid) or "beside" (the model's grid
beside the sparse KV dispatch, dispatch_grids()).
SDPA_L1_RESERVE: KiB per L1 bank held by a dummy L1 tensor, to leave the op the model's free L1 (GLM-5.3 layer: ~94).
Each op launch is listed as "BENCH_OP <n> <case> <chip> <variant>" so a profiler CSV maps to cases.
"""

import hashlib
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import comp_pcc

CAP = os.environ.get("SDPA_CAPTURE_DIR", "/scratch/skrstic-prof/sdpa_capture")
ITERS = int(os.environ.get("SDPA_ITERS", "3"))


def _cases():
    spec = os.environ.get("SDPA_CASES", "L58-median-128k:12")
    for part in spec.split(";"):
        case, chips = part.split(":")
        for c in chips.split(","):
            yield case, int(c)


def _grid(device):
    spec = os.environ.get("SDPA_GRID", "8x10")
    full = device.compute_with_storage_grid_size()
    if spec == "beside":
        from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import dispatch_grids

        return dispatch_grids(full, 160)[0]
    x, y = (full.x, full.y) if spec == "full" else map(int, spec.split("x"))
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))])


def test_sparse_sdpa_cache_bench(device):
    grid = _grid(device)
    reserve = None
    if kib := int(os.environ.get("SDPA_L1_RESERVE", "0")):
        banks = device.compute_with_storage_grid_size().x * device.compute_with_storage_grid_size().y
        reserve = ttnn.from_torch(torch.zeros(1, 1, kib * banks // 2, 1024, dtype=torch.bfloat16),
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    print(f"BENCH_GRID {grid} cores={grid.num_cores()} full={device.compute_with_storage_grid_size()}")
    variants = [v == "1" for v in os.environ.get("SDPA_VARIANTS", "0,1").split(",")]
    k_chunk = int(os.environ.get("SDPA_KCHUNK", "128"))
    n = 0
    bad = []
    for case, chip in _cases():
        bc_kwargs = {}
        if case.startswith(("fullbc", "fbc_")) or case.endswith("_idxall"):
            # full-layer picks (block-cyclic cache) with a shared capture's q / kv rows; <case>_idxall: any chip's picks
            # of a shared capture with chip 0's q / kv rows
            base = case[: -len("_idxall")] + "_chip0" if case.endswith("_idxall") else f"L58-median-128k_chip{chip}"
            d = dict(torch.load(f"{CAP}/{base}.pt", weights_only=False))
            bc = torch.load(f"{CAP}/{case}.pt", weights_only=False)
            d["idx"] = bc["idx"][chip : chip + 1].contiguous()
            rows = bc["kv_shape"][2] if "kv_shape" in bc else max(bc["rows"], int((i := d["idx"].to(torch.int64) & 0xFFFFFFFF)[i != 0xFFFFFFFF].max()) + 1)
            reps = -(-rows // d["kv"].shape[2])  # a longer cache repeats the captured rows
            d["kv"] = d["kv"].repeat(1, 1, reps, 1)[:, :, :rows].contiguous()
            d["out"] = None
            # logical picks replayed as rows (the op checks a TP mesh for the block-cyclic layout)
        else:
            d = torch.load(f"{CAP}/{case}_chip{chip}.pt", weights_only=False)
        if os.environ.get("SDPA_COMPACT") == "1" and not bc_kwargs:
            # the model's shared layers: the picks' distinct rows in a compact buffer (owner-major like
            # sparse_kv_plan: owner = (row // SDPA_COMPACT_STRIPE) % 32, rank within the owner), indices rewritten
            i64 = d["idx"].to(torch.int64) & 0xFFFFFFFF
            valid = i64 != 0xFFFFFFFF
            uniq = torch.unique(i64[valid])
            stripe = int(os.environ.get("SDPA_COMPACT_STRIPE", "160"))
            order = torch.argsort((uniq // stripe % 32) * (1 << 40) + uniq, stable=True)
            rows_sorted = uniq[order]
            rank = torch.empty_like(order)
            rank[order] = torch.arange(order.numel())
            pos = torch.searchsorted(uniq, i64.clamp(max=int(uniq[-1])))
            comp = torch.where(valid, rank[pos], torch.full_like(i64, 0xFFFFFFFF))
            d = dict(d)
            d["kv"] = d["kv"][:, :, rows_sorted].contiguous()
            d["idx"] = comp.to(d["idx"].dtype)
            print(f"BENCH_COMPACT {case} {chip} distinct={uniq.numel()}")
        q = ttnn.from_torch(d["q"], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
        kv_host = d["kv"]
        kv_mem = ttnn.DRAM_MEMORY_CONFIG
        if os.environ.get("SDPA_KV_MEM") == "L1":  # the whole used prefix in L1: a perfect cache with no copy
            kv_host = kv_host[:, :, : int(d["idx"].to(torch.int64).max()) + 1]
            kv_mem = ttnn.L1_MEMORY_CONFIG
        kv = ttnn.from_torch(kv_host.view(torch.float8_e4m3fn).float(), dtype=ttnn.fp8_e4m3,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=kv_mem)
        idx = ttnn.from_torch(d["idx"], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ref_hash = None
        plan = None
        if os.environ.get("SDPA_PLAN") == "1":  # stage=1 runs take a sparse_sdpa_plan (computed once, timed apart)
            from models.demos.deepseek_v3_d_p.tt.mla.sparse_sdpa_plan import sparse_sdpa_plan, sparse_sdpa_plan5

            planner = sparse_sdpa_plan5 if os.environ.get("SDPA_PLAN_IMPL", "5") == "5" else sparse_sdpa_plan
            full = device.compute_with_storage_grid_size()
            x0, y0, x1, y1 = (int(v) for v in os.environ.get("SDPA_PLAN_GRID", f"0,0,{full.x - 1},{full.y - 1}").split(","))
            pgrid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])
            for _ in range(1 + ITERS):
                if plan is not None:
                    plan.deallocate()
                plan = planner(
                    idx,
                    kv.shape[2],
                    pgrid,
                    knee_pct=int(os.environ.get("SDPA_PLAN_KNEE", "60")),
                    min_count=int(os.environ.get("SDPA_PLAN_MIN", "2")),
                    sample_stride=int(os.environ.get("SDPA_PLAN_STRIDE", "1")),
                )
                print(f"BENCH_PLAN {case} {chip}")
            a = ttnn.to_torch(plan.indices).to(torch.int64) & 0xFFFFFFFF
            valid = a != 0xFFFFFFFF
            staged = float(((a >= 0x80000000) & valid).sum()) / max(1, int(valid.sum()))
            print(f"BENCH_PLAN_STAGED {case} {chip} {staged:.3f}")
        for stage in variants:
            out = None
            for _ in range(1 + ITERS):
                if out is not None:
                    ttnn.deallocate(out)
                use_plan = plan is not None and stage
                out = ttnn.transformer.sparse_sdpa(
                    q, kv, plan.indices if use_plan else idx, v_dim=d["kw"]["v_dim"], kv_format=d["kw"]["kv_format"], scale=d["kw"]["scale"],
                    k_chunk_size=k_chunk, sub_core_grids=grid, memory_config=ttnn.L1_MEMORY_CONFIG,
                    **({} if os.environ.get("SDPA_NO_STAGE_ARG") == "1" else {"stage_kv": stage}),
                    **({"staged_rows": plan.staged_rows} if use_plan else {}),
                    **bc_kwargs)
                print(f"BENCH_OP {n} {case} {chip} {int(stage)}")
                n += 1
            ttnn.synchronize_device(device)
            got = ttnn.to_torch(out)
            ttnn.deallocate(out)
            h = hashlib.sha1(got.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:12]
            ok, pcc = comp_pcc(d["out"].float(), got.float(), 0.999) if d["out"] is not None else (True, "n/a")
            exact = ref_hash is None or h == ref_hash
            ref_hash = ref_hash or h
            print(f"BENCH_RES {case} {chip} stage={int(stage)} pcc={pcc} hash={h} exact={exact}")
            if not ok or not exact:
                bad.append((case, chip, stage, pcc, exact))
        if plan is not None:
            plan.deallocate()
        for t in (q, kv, idx):
            ttnn.deallocate(t)
    assert not bad, bad
