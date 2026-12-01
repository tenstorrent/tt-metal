# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Matmul program configs (setting MATMUL_CONFIG, P.23): every dense ttnn.linear / ttnn.matmul of the model goes
through ``linear`` / ``matmul`` here. MATMUL_CONFIG=auto passes no program config (ttnn picks it: the path before
P.23); WO_A_CONFIG=auto (P.24) does the same for the batched attention wo_a call alone. tuned passes the config
``program_config`` derives from the call's own M, K, N, dtypes, fp32 DEST and the mesh's compute grid (a rule, not a
per-call constant for one box), or none (auto) where the rule has no entry. Only the program config changes: dtypes,
compute kernel config, memory configs and the op sequence are the caller's.

The rule and its numbers come from the sweep tests/perf/test_matmul_sweep.py (one chip, the model's exact calls as
captured in the model, L1 budget = what the model leaves free there); the table of results is in BREADCRUMBS P.23.
"""

from __future__ import annotations

import math

import ttnn

from .cores import worker_grid
from .settings import settings

TILE = 32
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
# Per-core CB bytes a tuned config may use. The model's forward keeps L1 buffers of its own (fabric semaphores, the
# weighted combine's arena is freed per call); the capture (test_matmul_sweep.py::test_capture) records the lowest
# occupied L1 address at every matmul call: see BREADCRUMBS P.23 for the measured free L1.
L1_BUDGET = 1_100_000  # the model leaves 1382 KiB (2x2, P.23 capture); ~300 KiB kept for other boxes / users

# Diagnostics only (tests/perf/test_matmul_sweep.py sets it to a list): one dict per call.
RECORD: list | None = None
_cache: dict = {}


def mode() -> str:
    return settings.get("MATMUL_CONFIG")


def tuned() -> bool:
    """A config is passed (tuned: the rule; galaxy: the 8x4 table, else the rule)."""
    return mode() in ("tuned", "galaxy")


def _dt(d) -> str:
    return str(d).split(".")[-1]  # DataType.BFLOAT16 -> BFLOAT16


def table_key(shape, wshape, a_dt, w_dt, o_dt, fp32: bool, gx: int, gy: int) -> tuple:
    """The GALAXY key of one call: program_config's cache key with dtype names."""
    return (tuple(shape), tuple(wshape), _dt(a_dt), _dt(w_dt), _dt(o_dt), bool(fp32), int(gx), int(gy))


def build(spec):
    """(kind, config) of a table / sweep spec: ("2d" | "1d" | "bmm" | "minimal", {params}) or ("auto", None) -> None."""
    kind, p = spec
    if kind == "auto":
        return None
    if p is None:  # minimal_matmul with its own default blocking
        return (kind, None)
    p = dict(p)
    g = p.pop("grid")
    grid = ttnn.CoreCoord(g[0], g[1])
    if kind == "minimal":
        return ("minimal", ttnn.MinimalMatmulConfig(compute_with_storage_grid_size=grid, **p))
    if kind == "2d":
        return (
            "mm",
            ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=grid, fused_activation=None, **p
            ),
        )
    if kind == "1d":
        return (
            "mm",
            ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=grid, fused_activation=None, fuse_batch=True, **p
            ),
        )
    if kind == "bmm":
        return ("mm", ttnn.MatmulMultiCoreReuseProgramConfig(compute_with_storage_grid_size=grid, **p))
    raise ValueError(f"unknown matmul config kind {kind!r}")


def _ckc_fp32(ckc) -> bool:
    return bool(getattr(ckc, "fp32_dest_acc_en", False))


def _l1_view(device) -> dict:
    v = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    base = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    low = None
    for blk in v.block_table:
        if str(blk.get("allocated", "")).lower() in ("yes", "true", "1"):
            a = int(blk["address"])
            low = a if low is None else min(low, a)
    # block addresses are offsets from the allocator base; L1 buffers sit at the top, CBs grow from the base
    return {
        "l1_base": int(base),
        "l1_bank_bytes": int(v.total_bytes_per_bank),
        "l1_allocated": int(v.total_bytes_allocated_per_bank),
        "l1_largest_free": int(v.largest_contiguous_bytes_free_per_bank),
        "l1_lowest_allocated": low,
        "l1_cb_free": int(v.total_bytes_per_bank) if low is None else low,
    }


def _record(op, site, x, w, dtype, ckc, memory_config, pc, transpose_b=False):
    RECORD.append(
        {
            "op": op,
            "site": site,
            "a": list(x.shape),
            "b": list(w.shape),
            "a_dtype": str(x.dtype),
            "b_dtype": str(w.dtype),
            "out_dtype": str(dtype),
            "a_mem": str(x.memory_config()),
            "b_mem": str(w.memory_config()),
            "out_mem": str(memory_config),
            "transpose_b": transpose_b,
            "fidelity": str(ckc.math_fidelity),
            "fp32_dest_acc_en": _ckc_fp32(ckc),
            "packer_l1_acc": bool(getattr(ckc, "packer_l1_acc", False)),
            "math_approx_mode": bool(getattr(ckc, "math_approx_mode", False)),
            "config": None if pc is None else f"{pc[0]}: {pc[1]}",
            **_l1_view(x.device()),
        }
    )


def _largest_div(n: int, cap: int) -> int:
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


# MATMUL_CONFIG=galaxy (P.19, galaxy_8x4): the best config of every distinct dense matmul call of the shipped model on
# the 8x4 (SP=32, ENGRAM_TABLE=resident; the capture at 51200 and at 512000 holds the same 187 calls, 12 distinct),
# keyed by table_key: (input shape, weight shape, input / weight / output dtype, fp32 DEST, grid x, grid y) -> build()
# spec. Swept on single cards (tests/perf/test_matmul_sweep.py::test_sweep_card, P23_SHARD=i/12, OV-27), every
# candidate held to the mesh's 12x10 grid and the L1 the model leaves (1358 KiB for CBs); merged by merge_shards into
# generated/ds41_p23/galaxy_table.py. Acceptance per entry (as P.23): deterministic over 2 runs, CBs within that L1,
# output equal to auto or within one bf16 rounding (all 12: bit-identical to auto), error vs float64 not worse than
# the current (tuned) config's; a candidate replaces the current one only when > 1 % faster. Any other call (other
# chunk lengths, other boxes' shapes or grids) takes the rule. Per-site numbers: BREADCRUMBS P.19 (galaxy_8x4-full).
GALAXY: dict = {
    # attn.wo_a x40 a chunk: 0.2060 -> 0.2060 ms (current)
    ((1, 8, 160, 4096), (1, 8, 4096, 1024), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT8_B", True, 12, 10): (
        "2d",
        {
            "grid": (11, 5),
            "transpose_mcast": False,
            "fuse_batch": False,
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 1,
            "out_block_w": 3,
            "per_core_M": 1,
            "per_core_N": 3,
        },
    ),
    # attn.wo_b x40 a chunk: 0.1506 -> 0.1506 ms (current)
    ((1, 1, 160, 8192), (1, 1, 8192, 5120), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 12, 10): (
        "1d",
        {
            "grid": (12, 10),
            "mcast_in0": True,
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 2,
        },
    ),
    # attn.wq_b x40 a chunk: 0.1897 -> 0.1897 ms (current)
    ((1, 1, 160, 1280), (1, 1, 1280, 32768), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 12, 10): (
        "1d",
        {
            "grid": (12, 10),
            "mcast_in0": True,
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 5,
            "out_block_w": 9,
            "per_core_M": 5,
            "per_core_N": 9,
        },
    ),
    # compressor x3 a chunk: 0.0431 -> 0.0431 ms (current)
    ((1, 1, 160, 5120), (1, 1, 5120, 1024), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 12, 10): (
        "2d",
        {
            "grid": (11, 5),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 1,
            "out_block_w": 3,
            "per_core_M": 1,
            "per_core_N": 3,
        },
    ),
    # compressor x1 a chunk: 0.0293 -> 0.0293 ms (current)
    ((1, 1, 160, 5120), (1, 1, 5120, 512), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 12, 10): (
        "2d",
        {
            "grid": (8, 5),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 1,
            "out_block_w": 2,
            "per_core_M": 1,
            "per_core_N": 2,
        },
    ),
    # compressor x3 a chunk: 0.0042 -> 0.0042 ms (current)
    ((1, 1, 320, 512), (1, 1, 512, 128), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 12, 10): (
        "2d",
        {
            "grid": (4, 10),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
        },
    ),
    # compressor x1 a chunk: 0.0067 -> 0.0067 ms (current)
    ((1, 1, 640, 512), (1, 1, 512, 128), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 12, 10): (
        "2d",
        {
            "grid": (4, 10),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 2,
            "out_subblock_w": 1,
            "out_block_h": 2,
            "out_block_w": 1,
            "per_core_M": 2,
            "per_core_N": 1,
        },
    ),
    # engram_kv x2 a chunk: 0.2728 -> 0.2237 ms (minimal M4 K16 N8 sb1x4)
    ((1, 1, 640, 6144), (1, 1, 6144, 6400), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 12, 10): (
        "minimal",
        {"grid": (12, 10), "M_block_size": 4, "K_block_size": 16, "N_block_size": 8, "subblock_h": 1, "subblock_w": 4},
    ),
    # hc.fn x1 a chunk: 0.0298 -> 0.0298 ms (current)
    ((1, 1, 640, 5120), (1, 1, 5120, 32), "BFLOAT16", "FLOAT32", "FLOAT32", True, 12, 10): (
        "2d",
        {
            "grid": (1, 10),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 2,
            "out_subblock_w": 1,
            "out_block_h": 2,
            "out_block_w": 1,
            "per_core_M": 2,
            "per_core_N": 1,
        },
    ),
    # indexer.weights_proj x8 a chunk: 0.0168 -> 0.0168 ms (current)
    ((1, 1, 160, 5120), (1, 1, 5120, 32), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 12, 10): (
        "2d",
        {
            "grid": (1, 5),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
        },
    ),
    # indexer.wq_b x8 a chunk: 0.0269 -> 0.0269 ms (current)
    ((1, 1, 160, 1280), (1, 1, 1280, 4096), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 12, 10): (
        "1d",
        {
            "grid": (12, 10),
            "mcast_in0": True,
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 2,
        },
    ),
    # q_a x40 a chunk: 0.0549 -> 0.0450 ms (2d 12x5 pm1 pn5 ob1x5 bw16 sb1x1)
    ((1, 1, 160, 5120), (1, 1, 5120, 1792), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 12, 10): (
        "2d",
        {
            "grid": (12, 5),
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 5,
            "per_core_M": 1,
            "per_core_N": 5,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # FIX.15 (MAX_WORKER_CORES, agent rule 18): the same 12 calls swept on the 8x4 mesh with every candidate held to
    # the capped 11 x 10 grid (tests/perf/test_matmul_sweep.py test_sweep, P23_CALLS=calls_cap110.json, P23_MIN_MS=0;
    # the capped program_config keys on grid 11 x 10, so the 12 x 10 entries above serve an uncapped 12 x 10 grid only).
    # Same acceptance as P.19; all 12 bit-identical to auto. Per-site numbers: BREADCRUMBS FIX.15.
    # attn.wo_a x40 a chunk: 0.2062 -> 0.2062 ms (current)
    ((1, 8, 160, 4096), (1, 8, 4096, 1024), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT8_B", True, 11, 10): (
        "2d",
        {
            "grid": (11, 5),
            "transpose_mcast": False,
            "fuse_batch": False,
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 1,
            "out_block_w": 3,
            "per_core_M": 1,
            "per_core_N": 3,
        },
    ),
    # attn.wo_b x40 a chunk: 0.1364 -> 0.1364 ms (current)
    ((1, 1, 160, 8192), (1, 1, 8192, 5120), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "mcast_in0": True,
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 2,
        },
    ),
    # attn.wq_b x40 a chunk: 0.1972 -> 0.1972 ms (current)
    ((1, 1, 160, 1280), (1, 1, 1280, 32768), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "mcast_in0": True,
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 10,
            "per_core_M": 5,
            "per_core_N": 10,
        },
    ),
    # compressor x3 a chunk: 0.0432 -> 0.0432 ms (current)
    ((1, 1, 160, 5120), (1, 1, 5120, 1024), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (11, 5),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 1,
            "out_block_w": 3,
            "per_core_M": 1,
            "per_core_N": 3,
        },
    ),
    # compressor x1 a chunk: 0.0297 -> 0.0297 ms (current)
    ((1, 1, 160, 5120), (1, 1, 5120, 512), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (8, 5),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 1,
            "out_block_w": 2,
            "per_core_M": 1,
            "per_core_N": 2,
        },
    ),
    # compressor x3 a chunk: 0.0042 -> 0.0042 ms (current)
    ((1, 1, 320, 512), (1, 1, 512, 128), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (4, 10),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
        },
    ),
    # compressor x1 a chunk: 0.0067 -> 0.0067 ms (current)
    ((1, 1, 640, 512), (1, 1, 512, 128), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (4, 10),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 2,
            "out_subblock_w": 1,
            "out_block_h": 2,
            "out_block_w": 1,
            "per_core_M": 2,
            "per_core_N": 1,
        },
    ),
    # engram_kv x2 a chunk: 0.2806 -> 0.2284 ms (minimal M4 K16 N8 sb1x4)
    ((1, 1, 640, 6144), (1, 1, 6144, 6400), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "minimal",
        {"grid": (11, 10), "M_block_size": 4, "K_block_size": 16, "N_block_size": 8, "subblock_h": 1, "subblock_w": 4},
    ),
    # hc.fn x1 a chunk: 0.0300 -> 0.0300 ms (current)
    ((1, 1, 640, 5120), (1, 1, 5120, 32), "BFLOAT16", "FLOAT32", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (1, 10),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 2,
            "out_subblock_w": 1,
            "out_block_h": 2,
            "out_block_w": 1,
            "per_core_M": 2,
            "per_core_N": 1,
        },
    ),
    # indexer.weights_proj x8 a chunk: 0.0169 -> 0.0169 ms (current)
    ((1, 1, 160, 5120), (1, 1, 5120, 32), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (1, 5),
            "transpose_mcast": False,
            "fuse_batch": True,
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
        },
    ),
    # indexer.wq_b x8 a chunk: 0.0286 -> 0.0286 ms (current)
    ((1, 1, 160, 1280), (1, 1, 1280, 4096), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "mcast_in0": True,
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 2,
        },
    ),
    # q_a x40 a chunk: 0.0551 -> 0.0474 ms (1d in0 pm5 pn1 bw16 sb1x1)
    ((1, 1, 160, 5120), (1, 1, 5120, 1792), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 5,
            "out_block_w": 1,
            "per_core_M": 5,
            "per_core_N": 1,
            "mcast_in0": True,
        },
    ),
}

# MM_TUNED160=on (MB.9, OWNER 2026-11-23, call-time): the 8x4 re-sweep of every dense matmul a 5120 chunk runs (160
# rows a chip; layers 0-20 under DECODER_SKIP=decode: results/MB.9_ladder.md), keyed as GALAXY. Swept in parallel on
# single cards (tests/perf/test_matmul_sweep.py::test_sweep_card, P23_WIDE=1, P23_SHARD=i/12 over
# tests/test_mm160_offon.py's capture of a real chunk), every candidate held to the 11 x 10 matmul grid (FIX.15: <= 110
# cores; "minimal auto" takes the card's 12 x 10: refused) and the model's L1; fidelity, dtypes, accumulation the call's
# own. Kept (OWNER rule 3, 2026-11-23): deterministic (every chip equal, 2 repeats), error vs float64 not worse than
# today's config's (+1 %), > 1 % faster. Bit-identity with today's config or its summation order is NOT a criterion
# (DS41-390): judged end to end by the gate's test_ladder with the switch on. Looked up before GALAXY / the rule.
GALAXY160: dict = {
    # attn.wo_b x20 a chunk: 0.1392 -> 0.1365 ms (1d in0 pm5 pn2 bw8 sb1x1)
    ((1, 1, 160, 8192), (1, 1, 8192, 5120), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 2,
            "mcast_in0": True,
        },
    ),
    # attn.wq_b x20 a chunk: 0.1941 -> 0.1756 ms (1d in0 pm5 pn10 ob5x2 bw20 sb1x2)
    ((1, 1, 160, 1280), (1, 1, 1280, 32768), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 20,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 10,
            "mcast_in0": True,
        },
    ),
    # compressor x1 a chunk: 0.0275 -> 0.0260 ms (2d 8x5 pm1 pn2 ob1x2 bw32 sb1x2)
    ((1, 1, 160, 5120), (1, 1, 5120, 512), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (8, 5),
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 1,
            "out_block_w": 2,
            "per_core_M": 1,
            "per_core_N": 2,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # engram_kv x2 a chunk: 0.2504 -> 0.2366 ms (minimal M2 K24 N8 sb1x4)
    ((1, 1, 640, 6144), (1, 1, 6144, 6400), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "minimal",
        {"grid": (11, 10), "M_block_size": 2, "K_block_size": 24, "N_block_size": 8, "subblock_h": 1, "subblock_w": 4},
    ),
    # hc.fn x1 a chunk: 0.0881 -> 0.0745 ms (2d 1x5 pm1 pn1 ob1x1 bw64 sb1x1)
    ((1, 1, 160, 20480), (1, 1, 20480, 32), "BFLOAT16", "FLOAT32", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (1, 5),
            "in0_block_w": 64,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # indexer.weights_proj x3 a chunk: 0.0161 -> 0.0134 ms (2d 1x5 pm1 pn1 ob1x1 bw40 sb1x1)
    ((1, 1, 160, 5120), (1, 1, 5120, 32), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (1, 5),
            "in0_block_w": 40,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # indexer.wq_b x3 a chunk: 0.0261 -> 0.0247 ms (1d in0 pm5 pn2 bw20 sb1x2)
    ((1, 1, 160, 1280), (1, 1, 1280, 4096), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 20,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 5,
            "out_block_w": 2,
            "per_core_M": 5,
            "per_core_N": 2,
            "mcast_in0": True,
        },
    ),
    # q_a x20 a chunk: 0.0468 -> 0.0442 ms (1d in0 pm5 pn1 bw32 sb1x1)
    ((1, 1, 160, 5120), (1, 1, 5120, 1792), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 5,
            "out_block_w": 1,
            "per_core_M": 5,
            "per_core_N": 1,
            "mcast_in0": True,
        },
    ),
}
# MM_TUNED160=on: ttnn.bringup.grouped_matmul knobs (block_w, depth, rt) of the attention's wo_a by (x shape, weight
# shape) (WO_A_GMM_BLOCK_W / WO_A_GMM_DEPTH, rt 1 otherwise); the same sweep (tests/perf/test_matmul_sweep._sweep_gmm)
GMM160: dict = {
    # attn.wo_a.gmm x20: 0.1312 -> 0.1271 ms (gmm bw2 depth4 rt1)
    ((1, 8, 160, 4096), (1, 8, 4096, 1024)): (2, 4, 1),
}

# MM_TUNED256=on (PB.MM256, OWNER 2026-11-23, call-time): the 8x4 re-sweep of every dense matmul an 8192 chunk runs (256
# rows a chip; single 8192 and chip-aligned 4x2k make the same 12 calls a layer stack: results/PB.MM256_ladder.md),
# keyed as GALAXY. Swept in parallel on single cards (tests/perf/test_matmul_sweep.py::test_sweep_card, P23_EXACT=1,
# P23_SHARD=i/12 over tests/test_mm256_offon.py's capture of a real chunk at 139264), every candidate held to the
# 11 x 10 matmul grid (FIX.15: <= 110 cores; "minimal auto" takes the card's 12 x 10: refused) and the model's L1 (1399
# KiB free for CBs at every call); fidelity, dtypes, accumulation the call's own. Kept (OWNER rule 3, 2026-11-23):
# deterministic (every chip equal, 2 repeats), within the call's accuracy, > 1 % faster. Bit-identity with today's
# config or its summation order is NOT a criterion: wq_b's minimal and wo_a's block_w 2 change the fp32 summation order
# over K (DS41-390), judged end to end by test_chunk8192_reference with the switch on. PS.2's two entries (3f9b309b676)
# were candidates: wq_b minimal (M2 K8 N16 kept below), wo_b 1d bw16 (= the winner below). Looked up before GALAXY /
# the rule; a 5120 chunk (160 rows a chip) makes none of these keys.
GALAXY256: dict = {
    # attn.wo_b x20 a chunk: 0.1809 -> 0.1560 ms (1d in0 pm8 pn2 bw16 sb4x1)
    ((1, 1, 256, 8192), (1, 1, 8192, 5120), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 16,
            "out_subblock_h": 4,
            "out_subblock_w": 1,
            "out_block_h": 8,
            "out_block_w": 2,
            "per_core_M": 8,
            "per_core_N": 2,
            "mcast_in0": True,
        },
    ),
    # attn.wq_b x20 a chunk: 0.2501 -> 0.2363 ms (minimal M2 K8 N16 sb1x4; today 1d in0 bw8: the K order changes)
    ((1, 1, 256, 1280), (1, 1, 1280, 32768), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "minimal",
        {"grid": (11, 10), "M_block_size": 2, "K_block_size": 8, "N_block_size": 16, "subblock_h": 1, "subblock_w": 4},
    ),
    # compressor x1 a chunk: 0.0106 -> 0.0089 ms (1d in1 pm1 pn4 bw16 sb1x1)
    ((1, 1, 1024, 512), (1, 1, 512, 128), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 11, 10): (
        "1d",
        {
            "grid": (11, 10),
            "in0_block_w": 16,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 4,
            "per_core_M": 1,
            "per_core_N": 4,
            "mcast_in0": False,
        },
    ),
    # compressor x3 a chunk: 0.0429 -> 0.0422 ms (2d 11x8 pm1 pn3 ob1x3 bw32 sb1x3)
    ((1, 1, 256, 5120), (1, 1, 5120, 1024), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (11, 8),
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 1,
            "out_block_w": 3,
            "per_core_M": 1,
            "per_core_N": 3,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # compressor x1 a chunk: 0.0290 -> 0.0277 ms (2d 8x8 pm1 pn2 ob1x2 bw32 sb1x2)
    ((1, 1, 256, 5120), (1, 1, 5120, 512), "BFLOAT16", "BFLOAT16", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (8, 8),
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 2,
            "out_block_h": 1,
            "out_block_w": 2,
            "per_core_M": 1,
            "per_core_N": 2,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # engram_kv x2 a chunk: 0.4209 -> 0.3937 ms (minimal M4 K8 N4 sb4x1)
    ((1, 1, 1024, 6144), (1, 1, 6144, 6400), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "minimal",
        {"grid": (11, 10), "M_block_size": 4, "K_block_size": 8, "N_block_size": 4, "subblock_h": 4, "subblock_w": 1},
    ),
    # hc.fn x1 a chunk: 0.0932 -> 0.0819 ms (2d 1x4 pm2 pn1 ob2x1 bw32 sb2x1)
    ((1, 1, 256, 20480), (1, 1, 20480, 32), "BFLOAT16", "FLOAT32", "FLOAT32", True, 11, 10): (
        "2d",
        {
            "grid": (1, 4),
            "in0_block_w": 32,
            "out_subblock_h": 2,
            "out_subblock_w": 1,
            "out_block_h": 2,
            "out_block_w": 1,
            "per_core_M": 2,
            "per_core_N": 1,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # indexer.weights_proj x3 a chunk: 0.0168 -> 0.0156 ms (2d 1x8 pm1 pn1 ob1x1 bw32 sb1x1)
    ((1, 1, 256, 5120), (1, 1, 5120, 32), "BFLOAT16", "BFLOAT16", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (1, 8),
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": 1,
            "per_core_N": 1,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # indexer.wq_b x3 a chunk: 0.0387 -> 0.0337 ms (2d 11x8 pm1 pn12 ob1x12 bw8 sb1x4)
    ((1, 1, 256, 1280), (1, 1, 1280, 4096), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (11, 8),
            "in0_block_w": 8,
            "out_subblock_h": 1,
            "out_subblock_w": 4,
            "out_block_h": 1,
            "out_block_w": 12,
            "per_core_M": 1,
            "per_core_N": 12,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
    # q_a x20 a chunk: 0.0794 -> 0.0490 ms (2d 10x8 pm1 pn6 ob1x6 bw32 sb1x3)
    ((1, 1, 256, 5120), (1, 1, 5120, 1792), "BFLOAT8_B", "BFLOAT8_B", "BFLOAT16", True, 11, 10): (
        "2d",
        {
            "grid": (10, 8),
            "in0_block_w": 32,
            "out_subblock_h": 1,
            "out_subblock_w": 3,
            "out_block_h": 1,
            "out_block_w": 6,
            "per_core_M": 1,
            "per_core_N": 6,
            "transpose_mcast": False,
            "fuse_batch": True,
        },
    ),
}
# MM_TUNED256=on: ttnn.bringup.grouped_matmul knobs (block_w, depth, rt) of the attention's wo_a by (x shape, weight
# shape) (WO_A_GMM_BLOCK_W / WO_A_GMM_DEPTH, rt 1 otherwise); the same sweep (tests/perf/test_matmul_sweep._sweep_gmm)
GMM256: dict = {
    # attn.wo_a x20 a chunk: 0.1542 -> 0.1496 ms (block_w 4 -> 2: the K order changes, DS41-390; depth 4 -> 2)
    ((1, 8, 256, 4096), (1, 8, 4096, 1024)): (2, 2, 1),
}


def tuned160() -> bool:
    """MM_TUNED160=on (call-time, MB.9): GALAXY160 / GMM160 entries first (model_bringup's, every chunk: a chunk of
    another size makes none of these keys)."""
    return settings.get("MM_TUNED160") == "on"


def tuned256() -> bool:
    """MM_TUNED256 (call-time, PB.MM256): GALAXY256 / GMM256 entries first. on (shipped, FIX.45): every chunk;
    packed (P1.2): a packed chunk only (tt/page_copy.packed_now), so a single-request 8192 chunk runs model_bringup's
    configs (GALAXY / the rule: model_bringup has no 256-row table); off: never."""
    v = settings.get("MM_TUNED256")
    if v == "packed":
        from .page_copy import packed_now

        return packed_now()
    return v == "on"


def gmm_knobs(x_shape, w_shape) -> tuple:
    """(block_w, depth, rt) of the attention's grouped wo_a: the GMM256 entry under tuned256(), the GMM160 entry under
    MM_TUNED160=on, else the settings (rt 1, the op's default)."""
    if mode() == "galaxy":
        key = (tuple(x_shape), tuple(w_shape))
        for on_, table in ((tuned256, GMM256), (tuned160, GMM160)):
            if on_():
                e = table.get(key)
                if e is not None:
                    return tuple(e)
    return settings.get("WO_A_GMM_BLOCK_W"), settings.get("WO_A_GMM_DEPTH"), 1


# WOA_BANK=on (WA.3): the bank path's (depth, w_inflight, x_ahead) of the attention's wo_a by its rows a chip (x shape
# [1, G, rows, K]); block_w and rt stay gmm_knobs' (today's K order: off == on bit-identical). WA.2's per-chip sweep
# (435 configs a row count, results/WA.2_probe.md), band 10; re-swept on the matmul-capped 11 x 10 grid with one kernel
# group (WA.3, tests/woa/test_woa_layout_probe.py WOA_LP_SWEEP=1): 256 rows 130.3 us (best 130.3-131.0), 160 rows
# 114.2 us (best 113.5, within noise)
WOA_BANK_KNOBS: dict = {256: (4, 1, 1), 160: (4, 2, 1)}


def woa_bank_knobs(x_shape) -> tuple:
    """(depth, w_inflight, x_ahead) of the wo_a bank path (WOA_BANK_KNOBS; depth 4, 1, 1 for a row count not swept)."""
    return WOA_BANK_KNOBS.get(int(x_shape[2]), (4, 1, 1))


# WQB_BANK=on (QB.1): the G = 1 bank path of the attention's wq_b by its rows a chip (x [1, 1, rows, 1280] @ w [1280,
# 32768] bfp8 -> bf16): (bank.plan shape, cores a bank, block_w, depth, w_inflight, x_ahead). FIX.42's op sweep on the
# 8x4's matmul-capped 11 x 10 grid (tests/woa/test_qbob_bank_probe.py, 4 layouts x block_w x depth x w_inflight):
# 256 rows rect 11 bw 4 d 4 wi 1 202.9 us (today 238.8), 160 rows row 11 bw 4 d 3 wi 1 151.4 us (today 195.6). The
# layout is a load-time choice (the load's rows a chip, tables.geo.q_rows); a row count not swept has no entry and
# keeps the interleaved call (MB.QB, agent rule 15: at 320+ rows a chip the bank path's fp32 partials, rows x 12 column
# tiles a core, no longer fit L1 next to its x / w buffers; tt/attention.wqb_bank_ok)
WQB_BANK_KNOBS: dict = {256: ("rect", 11, 4, 4, 1, 1), 160: ("row", 11, 4, 3, 1, 1)}


def wqb_bank_knobs(rows: int) -> tuple | None:
    """(shape, cores a bank, block_w, depth, w_inflight, x_ahead) of the wq_b bank path at ``rows`` rows a chip, or
    None (a row count not swept: the interleaved call)."""
    return WQB_BANK_KNOBS.get(int(rows))


# minimal_matmul blocking (tiles): the sweep's best within 1-2 % on every bf16-output projection of this run
MIN_BLOCK_M, MIN_BLOCK_K, MIN_BLOCK_N = 4, 4, 8
# at most this many row tiles: a wide-N bf16 projection on 1D multicast (P.9: the 160-row projections of ATTN_SP32_PROJ)
SMALL_M_TILES = 8


def rule(M: int, K: int, N: int, a_dt, w_dt, o_dt, fp32: bool, grid, batch: int = 1, l1_budget: int = L1_BUDGET):
    """(kind, config) of one call, or None (auto). kind "minimal": ttnn.experimental.minimal_matmul with a
    MinimalMatmulConfig; kind "mm": ttnn.linear / matmul with a program config. The rule:
      - a batched matmul with one weight per batch (attention wo_a): 2D multicast with fuse_batch=False (auto's own
        family: each core loops the batches, fp32 partials) at the widest in0 block, 32 tiles of K included: auto
        picks in0_block_w 1 there (K-51); bit-identical to auto, 4.1x (P.24). Never MatmulMultiCoreReuseProgramConfig:
        its K-block partials lose fp32 (rel vs float64 9.5e-3..2.8e-2 vs auto's 4.4e-3, DS41-113);
      - bf16 output, N wider than 4 tiles per grid column and at most SMALL_M_TILES row tiles (P.9, 8x4 with
        ATTN_SP32_PROJ=on: wq_b 160 x 1280 x 32768, wo_b 160 x 8192 x 5120 with full bfp8 weights; the indexer wq_b):
        1D multicast of in0 (every core all M rows, N split over the whole grid), in0 block 8 tiles of K: bit-identical
        to auto, wq_b 0.234 -> 0.199 ms, wo_b 0.279 -> 0.158 (minimal_matmul 0.275 / 0.283; probe ds41_p9_mm);
      - bf16 output, N wider than 4 tiles per grid column (q_a, wq_b, wo_b, engram wkv, indexer wq_b): minimal_matmul
        (MIN_BLOCK_*, subblock 2 x 2): 3-4.5x faster than auto, output equal to auto or within 1e-5 rel (the last
        bf16 rounding), the same error vs float64. fp32 outputs never (minimal's fp32 output is further from float64:
        router 4.33e-3 vs 4.07e-3);
      - otherwise 2D multicast (MatmulMultiCoreReuseMultiCastProgramConfig): M tiles over the grid's rows, N tiles
        over its columns, the widest in0 block (16, 8, 4, 2, 1 tiles of K) whose CBs fit ``l1_budget``, the largest
        out subblock in DEST (4 tiles with fp32 DEST, else 8): bit-identical to auto (same kernels), 1.2-3.3x
        (compressor, hc fn, router; the rule of GLM-5.3's tt/mm_configs.mm2d).
    Every count comes from the arguments (M rows a chip, the grid of this mesh): any box gets a config or auto."""
    if M % TILE or K % TILE or N % TILE:
        return None
    Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
    if batch == 1 and o_dt == ttnn.bfloat16 and Nt > 4 * grid.x and Mt <= SMALL_M_TILES:
        pc = _mcast_1d(Mt, Kt, Nt, a_dt, w_dt, o_dt, fp32, grid, l1_budget)
        if pc is not None:
            return pc
    if batch == 1 and o_dt == ttnn.bfloat16 and Nt > 4 * grid.x and Mt >= MIN_BLOCK_M:
        kb = _largest_div(Kt, MIN_BLOCK_K)
        return (
            "minimal",
            ttnn.MinimalMatmulConfig(
                M_block_size=MIN_BLOCK_M,
                K_block_size=kb,
                N_block_size=MIN_BLOCK_N,
                subblock_h=2,
                subblock_w=2,
                compute_with_storage_grid_size=grid,
            ),
        )
    a, b, o = TILE_BYTES.get(a_dt), TILE_BYTES.get(w_dt), TILE_BYTES.get(o_dt)
    if None in (a, b, o):
        return None
    pm = -(-Mt // grid.y)
    gy = -(-Mt // pm)
    pn = -(-Nt // grid.x)
    gx = -(-Nt // pn)
    dst = 4 if fp32 else 8
    # the largest out subblock h x w <= DEST (h | pm, w | pn), the wider one on a tie
    sh, sw = max(
        ((h, w) for h in range(1, pm + 1) for w in range(1, pn + 1) if pm % h == 0 and pn % w == 0 and h * w <= dst),
        key=lambda t: (t[0] * t[1], t[1]),
    )
    for bw in (32, 16, 8, 4, 2, 1) if batch > 1 else (16, 8, 4, 2, 1):
        if Kt % bw:
            continue
        interm = pm * pn * 4096 if fp32 else 0  # fp32 partials between K blocks (packer_l1_acc off)
        if 2 * pm * bw * a + 2 * bw * pn * b + pm * pn * o + interm <= l1_budget:
            return (
                "mm",
                ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                    in0_block_w=bw,
                    out_subblock_h=sh,
                    out_subblock_w=sw,
                    out_block_h=pm,
                    out_block_w=pn,
                    per_core_M=pm,
                    per_core_N=pn,
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=batch == 1,
                ),
            )
    return None


def _mcast_1d(Mt, Kt, Nt, a_dt, w_dt, o_dt, fp32, grid, l1_budget):
    """1D multicast of in0 over the whole grid (per_core_M = Mt, N split over the cores), the widest in0 block of 8,
    4, 2, 1 tiles of K whose CBs fit ``l1_budget``; None when nothing fits."""
    a, b, o = TILE_BYTES.get(a_dt), TILE_BYTES.get(w_dt), TILE_BYTES.get(o_dt)
    if None in (a, b, o):
        return None
    pn = -(-Nt // (grid.x * grid.y))
    dst = 4 if fp32 else 8
    sh, sw = max(
        ((h, w) for h in range(1, Mt + 1) for w in range(1, pn + 1) if Mt % h == 0 and pn % w == 0 and h * w <= dst),
        key=lambda t: (t[1], t[0]),
    )
    for bw in (8, 4, 2, 1):
        if Kt % bw:
            continue
        interm = Mt * pn * 4096 if fp32 else 0
        if 2 * Mt * bw * a + 2 * bw * pn * b + Mt * pn * o + interm <= l1_budget:
            return (
                "mm",
                ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=grid,
                    in0_block_w=bw,
                    out_subblock_h=sh,
                    out_subblock_w=sw,
                    out_block_h=Mt,
                    out_block_w=pn,
                    per_core_M=Mt,
                    per_core_N=pn,
                    fuse_batch=True,
                    fused_activation=None,
                    mcast_in0=True,
                ),
            )
    return None


def program_config(x, w, dtype, ckc, batched: bool = False):
    """The tuned (kind, config) of one call, or None (auto); cached by (M, K, N, batch, dtypes, fp32 DEST, grid).
    A batched call (attention wo_a) under WO_A_CONFIG=auto: None (P.24's switch; the path before it).
    MATMUL_CONFIG=galaxy: the GALAXY entry of the same key when there is one (under tuned256() the GALAXY256 entry
    first, under MM_TUNED160=on the GALAXY160 entry next), else the rule."""
    shape, wshape = tuple(x.shape), tuple(w.shape)
    if batched and math.prod(wshape[:-2]) > 1 and settings.get("WO_A_CONFIG") == "auto":
        return None
    dev = x.device()
    grid = worker_grid(dev)  # FIX.15: the grid under MAX_WORKER_CORES (11 x 10 on a Galaxy), the whole grid elsewhere
    fp32 = _ckc_fp32(ckc)
    galaxy = mode() == "galaxy"
    t256 = galaxy and tuned256()
    t160 = galaxy and tuned160()
    key = (shape, wshape, x.dtype, w.dtype, dtype, fp32, grid.x, grid.y, galaxy, t256, t160)
    if key in _cache:
        return _cache[key]
    if galaxy:
        tk = table_key(shape, wshape, x.dtype, w.dtype, dtype, fp32, grid.x, grid.y)
        spec = GALAXY256.get(tk) if t256 else None
        if spec is None and t160:
            spec = GALAXY160.get(tk)
        if spec is None:
            spec = GALAXY.get(tk)
        if spec is not None:
            _cache[key] = pc = build(spec)
            return pc
    batch = math.prod(wshape[:-2]) if batched else 1
    if batch > 1 and math.prod(shape[:-2]) != batch:  # a broadcast over per-batch weights: auto
        _cache[key] = None
        return None
    M = math.prod(shape[:-1]) if batch == 1 else shape[-2]
    pc = rule(M, shape[-1], wshape[-1], x.dtype, w.dtype, dtype, fp32, grid, batch)
    _cache[key] = pc
    return pc


def _run(op, x, w, pc, dtype, ckc, memory_config, out=None):
    # ``out`` (HOST_ALLOC=on, P.15): a load-time output the op writes (optional_output_tensor); minimal_matmul has none
    # (the op returns a new wrapper of out's buffer: hand back ``out`` itself, the object ccl.dealloc keeps, DS41-149)
    kw = {} if out is None else {"optional_output_tensor": out}
    if pc is None:
        r = op(x, w, dtype=dtype, compute_kernel_config=ckc, memory_config=memory_config, **kw)
        return r if out is None else out
    kind, cfg = pc
    if kind == "minimal":
        kw = {} if cfg is None else {"config": cfg}
        return ttnn.experimental.minimal_matmul(
            x, w, dtype=dtype, compute_kernel_config=ckc, memory_config=memory_config, **kw
        )
    r = op(x, w, dtype=dtype, compute_kernel_config=ckc, memory_config=memory_config, program_config=cfg, **kw)
    return r if out is None else out


# HOST_GLUE=on (P.21): the config of each call site, memoized while the settings are frozen (tt/model.py snapshots
# them at load): key (the weight object, the compute config object, dtypes, batched), checked against the weight's
# and the config's identity and x's shape; cleared when the snapshot changes. (snapshot, {key: (w, ckc, shape, pc)})
_SITE_MEMO: list = [None, {}]


def _site_config(x, w, dtype, ckc, batched: bool = False, rule: bool = True):
    """The config ``linear`` / ``matmul`` pass: memoized per call site under HOST_GLUE=on (frozen settings), else
    program_config's own (key-building) path every call, as before P.21."""
    snap = settings.snap
    if snap is None or snap.get("HOST_GLUE") != "on":
        on = tuned() and (rule or mode() == "galaxy")
        return program_config(x, w, dtype, ckc, batched=batched) if on else None
    if _SITE_MEMO[0] is not snap:
        _SITE_MEMO[0] = snap
        _SITE_MEMO[1] = {}
    memo = _SITE_MEMO[1]
    from .page_copy import packed_now  # (P1.2: MM_TUNED256=packed is decided per chunk)

    key = (
        id(w),
        id(ckc),
        dtype,
        x.dtype,
        batched,
        rule,
        snap.get("MM_TUNED256"),
        snap.get("MM_TUNED160"),
        packed_now(),
    )
    shape = x.shape
    hit = memo.get(key)
    if hit is not None and hit[0] is w and hit[1] is ckc and hit[2] == shape:
        return hit[3]
    on = tuned() and (rule or mode() == "galaxy")
    pc = program_config(x, w, dtype, ckc, batched=batched) if on else None
    memo[key] = (w, ckc, shape, pc)  # (holds w and ckc: their ids stay their own while the entry lives)
    return pc


def linear(x, w, *, dtype, compute_kernel_config, memory_config, site: str = "", out=None):
    """ttnn.linear(x, w) with the MATMUL_CONFIG config (x [..., M, K], w [1, 1, K, N]). ``out``: written in place
    (HOST_ALLOC=on, P.15; the result is then ``out`` itself)."""
    pc = _site_config(x, w, dtype, compute_kernel_config)
    if RECORD is not None:
        _record("linear", site, x, w, dtype, compute_kernel_config, memory_config, pc)
    return _run(ttnn.linear, x, w, pc, dtype, compute_kernel_config, memory_config, out)


def matmul(x, w, *, dtype, compute_kernel_config, memory_config, site: str = "", out=None, rule: bool = True):
    """ttnn.matmul(x, w) with the MATMUL_CONFIG config (w may carry its own batch: [1, B, K, N]). ``out``: as linear.
    ``rule`` False: no config under MATMUL_CONFIG=tuned (a site that was not routed here before P.19: rope.pairs),
    the GALAXY entry or the rule under galaxy."""
    batched = len(w.shape) >= 3 and math.prod(tuple(w.shape)[:-2]) > 1
    pc = _site_config(x, w, dtype, compute_kernel_config, batched=batched, rule=rule)
    if RECORD is not None:
        _record("matmul", site, x, w, dtype, compute_kernel_config, memory_config, pc)
    return _run(ttnn.matmul, x, w, pc, dtype, compute_kernel_config, memory_config, out)
