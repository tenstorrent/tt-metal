# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.7 (overseer OV-96 / OV-99): re-measure x_min_piece_bytes (EXPERT_X_PIECES legacy vs min8k) on the rebased MoE
fork (ttnn.bringup.ds41.moe_block, main's flat routed expert): the flat routed expert's device time at this model's shapes on
the whole mesh, the plan the model's MoEBlock runs (its arena budget, weights_nk, MOE_DOWN_BANKS), every chip the same
expert counts. Both sides share one plan and one set of weights: outputs must be bit-identical. Mesh only (resident
runner, BATCH_SHARED): no model load. (P1.7's earlier test_expert_x_pieces.py measured the old main block; removed by CL.1.)

Terms: x block = a token row's x as the flat routed expert reads it, pieces = its reads, M = tokens, flat ms = device time.
"""

from __future__ import annotations

import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

BATCH_SHARED = True

S = spec()
MS = (64, 256, 512, 1024)  # tokens an expert
REPS = 5
LEAD = 40  # matmuls (11 x 10 cores, rule 18) ahead of each timed window (DS41-248)
K_FLAT = "flat_routed_expert/device/kernels"
SIDES = {"legacy": 0, "min8k": 8192}


def pieces(x_bytes: int, min_piece: int) -> int:
    """The program factory's choice (flat_routed_expert_program_factory.cpp)."""
    aligned = lambda n: x_bytes % n == 0 and (x_bytes // n) % 16 == 0  # noqa: E731
    if min_piece == 0:
        return 4 if aligned(4) else (2 if aligned(2) else 1)
    return next((n for n in (4, 2) if aligned(n) and x_bytes // n >= min_piece), 1)


@mesh_parametrize(timeout_s=3600)
def test_p17_x_pieces(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.bringup import hooks
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as ad
    from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged

    t_start = time.time()
    mb, fw = ad._mb(), ad._flat_weights_module()
    shape = tuple(mesh_device.shape)
    N = shape[0] * shape[1]
    cores.init_caps(mesh_device)
    mcfg = hooks._config(S)
    chunk = int(S.get("target.chunk"))
    H, I, NE = int(mcfg.dim), int(mcfg.inter), int(mcfg.n_experts)
    E = NE // N
    dims, act_name = ad.block_dims(mcfg)
    dtypes = ad.block_dtypes()
    wdtype = "bf8" if dtypes.routed_weights == ttnn.bfloat8_b else "bf4"
    # the model's block (for its arena budget and capacity), as moe_block_v2_adapter._build_block builds it
    bcfg = mb.MoEBlockConfig(chunk_tokens=chunk, num_links=ad.LINKS, persist_l1_small=True)
    bcfg.combine_snap = ad.COMBINE_SNAP
    res = mb.MoEBlockResources(mesh_device, dims, bcfg, dtypes)
    extra = ad.flat_layout_extra()
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block.moe_block import MoEBlock

    blk = MoEBlock(mesh_device, res, dtypes=dtypes, max_tokens_per_expert=max(chunk, 256),
                           layout=mb.FlatLayoutOptions(weights_nk=True, **extra))  # fmt: skip
    m_cap = int(blk.expert_kw["max_tokens_per_expert"])
    sh = blk.arena_spec.memory_config.shard_spec.shape
    arena = int(sh[0] * 64)
    rec: dict = {"H": H, "I": I, "E": E, "m": m_cap, "arena_bytes": arena, "chunk": chunk}

    g = torch.Generator().manual_seed(59)
    local = [
        (
            torch.randn(I, H, generator=g) * H**-0.5,
            torch.randn(I, H, generator=g) * H**-0.5,
            torch.randn(H, I, generator=g) * I**-0.5,
        )
        for _ in range(E)
    ]  # fmt: skip  ([N, K] as weights_nk takes them)
    gids = [list(range(k * E, (k + 1) * E)) for k in range(N)]

    def expert(min_piece: int, arena_bytes: int, weights):
        return fw.FlatRoutedExpert(
            mesh_device, weights, m=m_cap, H=H, I=I, gids=gids, n_global=NE, wdtype=wdtype, act=act_name, pin=1,
            layout=dict(weights_nk=True, x_min_piece_bytes=min_piece, arena_bytes=arena_bytes, **extra),
            keep_packed=not isinstance(weights, str),
        )  # fmt: skip

    # the plan at the block's arena (what the combine runs) and at the whole L1 (the standalone op's own)
    fe = {"legacy": expert(0, arena, [local] * N)}
    fe["min8k"] = expert(SIDES["min8k"], arena, "uninitialized")
    fe["min8k"].w_gu, fe["min8k"].w_d = fe["legacy"].w_gu, fe["legacy"].w_d  # (one set of weights: same plan)
    assert fe["legacy"].lay == fe["min8k"].lay, "x_min_piece_bytes changed the plan"
    for name, arena_b in (("block_arena", arena), ("whole_l1", -1)):
        lay = fe["legacy"].lay if arena_b == arena else expert(0, -1, "uninitialized").lay
        # (MO.1: since main #67451 the x path moves x a row pass's rows at a time with row passes, one piece a row
        # tile: the pieces the program picks are in its log line "flat_routed_expert: x read once ...")
        rp = str(lay.get("gate_up_row_passes")) == "True"
        xb = (1 if rp else int(lay["row_tiles_per_sub_block"])) * 8 * 1088
        rec[f"plan_{name}"] = {"mt": int(lay["row_tiles_per_sub_block"]), "row_passes": rp, "x_block_bytes_max": xb,
                               **{s: {"pieces_pre_mo1_rule": pieces(xb, v)} for s, v in SIDES.items()}}  # fmt: skip
        logger.info(f"XP plan {name}: {rec[f'plan_{name}']}")

    lead = ttnn.from_torch(
        torch.randn(1, 1, 4096, 4096, generator=g) * 0.01, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )  # fmt: skip
    rows = E * max(MS) + 64
    x = ttnn.from_torch(
        torch.randn(rows, H, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )  # fmt: skip
    kw = dict(down_fp32=True)

    def window(fn) -> list:
        def go():
            for _ in range(LEAD):
                ttnn.deallocate(ttnn.matmul(lead, lead, core_grid=ttnn.CoreGrid(y=10, x=11)))
            fn()

        _, per = profile_realtime_program_merged(mesh_device, go)
        return [
            e["duration_ns"] / 1e6
            for e in per.values()
            if any(K_FLAT in s.replace("\\", "/") for s in e["kernel_sources"])
        ]

    fails: list[str] = []
    table = {}
    for M in MS:
        c_ = torch.zeros(N, NE, dtype=torch.int32)
        r_ = torch.zeros(N, NE, dtype=torch.int32)
        for k in range(N):
            for j in range(E):
                c_[k, k * E + j], r_[k, k * E + j] = M, j * (-(-M // 32) * 32)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,  # noqa
                                       device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                       mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0))  # fmt: skip
        cd, rd = up(c_), up(r_)
        ys = {}
        for s in SIDES:
            y = fe[s](x, cd, rd, **kw)  # (warm: compiles)
            ys[s] = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            ttnn.deallocate(y)
        # (the rows the experts write: expert j's M rows from its region; the rest of y is never written)
        mp = -(-M // 32) * 32
        yl = {s: ys[s].reshape(N, -1, ys[s].shape[-1]) for s in SIDES}
        valid = torch.zeros(yl["legacy"].shape[1], dtype=torch.bool)
        for j in range(E):
            valid[j * mp : j * mp + M] = True
        a, b = (yl[s][:, valid] for s in SIDES)
        same = torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
        diff = float((a.float() - b.float()).abs().max())
        logger.info(f"XP M {M}: y {tuple(ys['legacy'].shape)}, {int(valid.sum())} rows a chip compared, same {same}")
        if not same:
            fails.append(f"M {M}: outputs differ, max |diff| {diff}")
        t = {}
        for rep in range(2):  # (two windows, sides alternating: drift shows as a side-order effect)
            for s in SIDES if rep == 0 else reversed(list(SIDES)):

                def run(s=s):
                    for _ in range(REPS):
                        ttnn.deallocate(fe[s](x, cd, rd, **kw))

                w = window(run)
                assert len(w) == REPS, f"{len(w)} flat programs, {REPS} calls"
                t.setdefault(s, []).extend(w)
        med = {s: statistics.median(v) for s, v in t.items()}
        table[M] = {"legacy_ms": round(med["legacy"], 4), "min8k_ms": round(med["min8k"], 4),
                    "delta_pct": round(100 * (med["min8k"] / med["legacy"] - 1), 2), "bit_identical": same,
                    "spread_ms": {s: round(max(v) - min(v), 4) for s, v in t.items()}}  # fmt: skip
        logger.info(f"XP M {M}: {table[M]}")
        metrics.record(f"p17_x_pieces_flat_ms_legacy_M{M}", table[M]["legacy_ms"])
        metrics.record(f"p17_x_pieces_flat_ms_min8k_M{M}", table[M]["min8k_ms"])
        metrics.record(f"p17_x_pieces_flat_delta_pct_M{M}", table[M]["delta_pct"])
        ttnn.deallocate(cd)
        ttnn.deallocate(rd)
    rec["table"] = {str(k): v for k, v in table.items()}
    rec["fails"] = fails
    rec["wall_s"] = round(time.time() - t_start, 1)
    metrics.record("p17_x_pieces_bit_identical", int(not fails))
    metrics.record_json("p17_x_pieces", rec)
    logger.info(f"XP summary: {rec}")
    res.release()
    assert not fails, fails
