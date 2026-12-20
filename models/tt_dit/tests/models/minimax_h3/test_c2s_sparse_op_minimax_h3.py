# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""`ttnn.transformer.sparse_ring_sdpa` over a host-made C2S window mask, called the way the model calls it.

Scaffolds: `test_sdpa_bench_minimax_h3.py` (mesh row, pipeline preset, wall clock per call after a device sync)
and `test_vsa_attention_minimax_h3.py::test_vsa_fine_attention` (the kept-blocks-only call and its torch check).
The op is not called directly. A `MiniMaxH3Attention` is built as the pipeline's 4x8 dynamic-length path builds
it (no weights are loaded), and its own `_sparse_attention` and `_ring_attention` make the calls. So the block
size, the worker grid, the compute config, the unset `k_chunk_size`, the K/V gather pair sized at the capacity,
the length tensor and the mask laid out at the capacity's `nb_pad` are the model's, and a timing here is what a
block's attention call costs in the pipeline.

Cases (a test each, pick one with -k; `test_c2s_sparse_all` runs the cases named in C2S_SPARSE_CASES in ONE mesh
open, which is the way to run several):

  correctness  a small shape (8 x 1024 rows, 14 heads), random Q/K/V, window masks from `c2s_mask`, the first
               one a same-frame window where far shards keep only the forced block. Against a torch softmax over
               exactly the kept blocks' real rows: PCC over the real rows, the worst row, a second call that must
               repeat the first bit for bit. Then V is swapped for block indicators, so the output shows which key
               blocks each query row attended: that set must equal the mask's.
  whole_clip   the whole-clip window (everything kept) against the dense ring op on the same inputs.
  upload       build and upload time of one mask of the 15 s layout.
  timing       median call time of the sparse op for a list of windows, and of the dense ring op, at the 15 s
               layouts of three token grids (13,664 / 9,536 / 6,176 rows per chip).

Every result is logged as one line `C2S_SPARSE_OP {json}` and appended to the file named by C2S_SPARSE_OUT.

Knobs (environment, defaults in brackets):
  C2S_SPARSE_CASES [correctness,whole_clip,upload,timing]   cases of test_c2s_sparse_all, in this order
  C2S_SPARSE_OUT [unset]                 a .jsonl file for the result lines
  C2S_SPARSE_STOP_ON_FAILURE [0]         1: a failed case stops the cases after it (use it on the device)
  C2S_SPARSE_CAPACITY [120320]           rows of the K/V gather pair; also sets the mask's nb_pad
  C2S_SPARSE_BLOCK_SIZE [64]             rows per mask entry
  C2S_SPARSE_SMALL_ROWS [1024], _SMALL_PREFIX [109], _SMALL_GRID [10x24x33], _SMALL_WINDOWS [1x24x33,3x24x33,3x8x33]
  C2S_SPARSE_QK_SCALE [1.0]              standard deviation of the random Q and K
  C2S_SPARSE_MIN_PCC [0.999], C2S_SPARSE_ROW_MAX_REL [0.25]   the bars of the correctness and whole_clip cases
  C2S_SPARSE_TIMING_PREFIX [1245], _TIMING_FRAMES [107], _TIMING_GRIDS [24x42,20x35,16x28]
  C2S_SPARSE_TIMING_TIMES [107,64,48,32,24,16,8], _TIMING_HEIGHTS [full,half]
  C2S_SPARSE_REPEATS [7], C2S_SPARSE_WARM [2]   timed calls and warm-up calls per point
  C2S_SPARSE_UPLOAD_WINDOW [8x24x42], C2S_SPARSE_UPLOAD_REPEATS [3]

    pytest -s --timeout=0 \
        "models/tt_dit/tests/models/minimax_h3/test_c2s_sparse_op_minimax_h3.py::test_c2s_sparse_all[blackhole-4x8]"
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
import traceback
from datetime import datetime, timezone
from typing import Callable

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.c2s_mask import normalise_window
from ....pipelines.minimax_h3.c2s_sparse_minimax_h3 import C2SSparseLayout, expand_block_mask, upload_block_mask
from ....pipelines.minimax_h3.pipeline_minimax_h3 import (
    MINIMAX_H3_BUCKET_LADDER_4X8,
    MiniMaxH3Residency,
    _resolve_denoise_path,
    resolve_mesh_preset,
)
from ....utils.tensor import from_torch, logical_length_tensor
from .common import MESH_4X8_RING, REAL_BLOCK_CONFIG, ROPE_FREQ_DIM, fabric_topology

HEADS = REAL_BLOCK_CONFIG["num_attention_heads"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
ALL_CASES = ("correctness", "whole_clip", "upload", "timing")
# Value of V on the pad rows: no softmax may reach them, and one that did would show at once.
PAD_VALUE = 50.0
RESULT_TAG = "C2S_SPARSE_OP"


# ---------------------------------------------------------------------------------------------------------------- Knobs


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _dims(text: str, count: int) -> tuple[int, ...]:
    parts = text.lower().split("x")
    if len(parts) != count:
        raise ValueError(f"expected {count} numbers joined by x, got {text!r}")
    return tuple(int(p) for p in parts)


def _env_dims_list(name: str, default: str, count: int) -> list[tuple[int, ...]]:
    return [_dims(item, count) for item in os.environ.get(name, default).split(",") if item.strip()]


def selected_cases() -> list[str]:
    names = [n.strip() for n in os.environ.get("C2S_SPARSE_CASES", ",".join(ALL_CASES)).split(",") if n.strip()]
    unknown = [n for n in names if n not in ALL_CASES]
    if unknown:
        raise ValueError(f"C2S_SPARSE_CASES: unknown {unknown}; the cases are {ALL_CASES}")
    return names


def make_emitter() -> Callable[[dict], None]:
    """Log a result as one `C2S_SPARSE_OP {json}` line and append it to C2S_SPARSE_OUT when that is set."""
    path = os.environ.get("C2S_SPARSE_OUT")
    if path and os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def emit(record: dict) -> None:
        record = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **record}
        line = json.dumps(record)
        logger.info(f"{RESULT_TAG} {line}")
        if path:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    return emit


# ----------------------------------------------------------------- Host maths (no device): the reference and the checks


def kept_blocks_reference(q, k, v, mask, *, logical_rows: int, block_size: int = 64):
    """Attention whose softmax runs over exactly the kept blocks' real rows.

    `q`, `k`, `v`: `[shards, heads, rows, dim]`, one shard per chip. `mask`: `[shards, q rows, shards * columns]`
    bool in the op's layout (entry `[s_q, qb, s_k * columns + b]`). A key row at or past `logical_rows` is never
    attended; a query row with nothing kept gives zeros, as the op does. Returns `(out [heads, shards * rows,
    dim] float32, allowed [rows, rows] bool)`.
    """
    shards, heads, rows, dim = q.shape
    total = shards * rows
    mask = torch.as_tensor(mask)
    q_rows, columns = mask.shape[1], mask.shape[2] // shards
    row = torch.arange(total)
    shard, local = row // rows, row % rows
    flat = mask.reshape(shards * q_rows, shards * columns)
    allowed = flat[shard * q_rows + local // block_size][:, shard * columns + local // block_size]
    allowed[:, logical_rows:] = False
    blocked = ~allowed
    has_keys = allowed.any(dim=1)
    as_rows = lambda x: x.permute(1, 0, 2, 3).reshape(heads, total, dim).float()
    qf, kf, vf = as_rows(q), as_rows(k), as_rows(v)
    out = torch.zeros(heads, total, dim)
    for head in range(heads):
        scores = (qf[head] @ kf[head].T) * dim**-0.5
        scores.masked_fill_(blocked, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights[~has_keys] = 0.0
        out[head] = weights @ vf[head]
    return out, allowed


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def row_errors(out: torch.Tensor, ref: torch.Tensor, logical_rows: int, rows_per_shard: int) -> dict:
    """PCC over the real rows and the per-row relative error `|out - ref| / |ref|` (L2 over the head dim) of
    `[heads, rows, dim]` tensors, with the worst row named."""
    out, ref = out[:, :logical_rows].double(), ref[:, :logical_rows].double()
    relative = (out - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-9)
    worst = int(relative.argmax())
    head, row = divmod(worst, logical_rows)
    return {
        "pcc": round(pcc(out, ref), 7),
        "row_rel_median": round(float(relative.median()), 5),
        "row_rel_p999": round(float(relative.flatten().quantile(0.999)), 5),
        "row_rel_max": round(float(relative.max()), 5),
        "worst_row": {
            "head": head,
            "row": row,
            "shard": row // rows_per_shard,
            "block": (row % rows_per_shard) // 64,
            "row_pcc": round(pcc(out[head, row], ref[head, row]), 6),
        },
    }


def block_errors(out: torch.Tensor, ref: torch.Tensor, logical_rows: int, rows_per_shard: int, worst: int = 5) -> dict:
    """Where an error sits: the relative error `|out - ref| / |ref|` (L2 over heads, rows and the head dim) of
    every shard and of the `worst` 64-row blocks, from `[heads, rows, dim]` tensors."""
    out, ref = out[:, :logical_rows].double(), ref[:, :logical_rows].double()
    row = torch.arange(logical_rows)
    shard = row // rows_per_shard
    block = shard * math.ceil(rows_per_shard / 64) + (row % rows_per_shard) // 64
    diff2 = (out - ref).pow(2).sum(dim=(0, 2))
    ref2 = ref.pow(2).sum(dim=(0, 2))

    def relative(index: torch.Tensor) -> torch.Tensor:
        groups = int(index.max()) + 1
        top = torch.zeros(groups, dtype=torch.float64).index_add_(0, index, diff2)
        bottom = torch.zeros(groups, dtype=torch.float64).index_add_(0, index, ref2)
        return (top / bottom.clamp_min(1e-30)).sqrt()

    by_block = relative(block)
    per_shard = math.ceil(rows_per_shard / 64)
    order = torch.argsort(by_block, descending=True)[:worst]
    return {
        "shard_rel": [round(float(v), 5) for v in relative(shard)],
        "worst_blocks": [[int(i) // per_shard, int(i) % per_shard, round(float(by_block[i]), 5)] for i in order],
    }


def indicator_values(shards: int, heads: int, rows: int, dim: int, block_size: int = 64):
    """V whose channel `c` is 1 on the rows of key block `c` (shard-major, `block_size` rows) and 0 elsewhere.
    The attention output of a query row is then the softmax mass it puts on each key block: zero exactly for a
    block that was not attended. None when there are more blocks than channels."""
    per_shard = math.ceil(rows / block_size)
    if shards * per_shard > dim:
        return None
    v = torch.zeros(shards, heads, rows, dim)
    for shard in range(shards):
        for block in range(per_shard):
            v[shard, :, block * block_size : (block + 1) * block_size, shard * per_shard + block] = 1.0
    return v


def attended_blocks(out: torch.Tensor, ref: torch.Tensor, logical_rows: int, blocks: int):
    """From outputs computed with `indicator_values`: `(seen, expected)`, bool `[heads, real rows, blocks]`.
    `expected` is where the reference has mass; `seen` is where the output has at least a quarter of the row's
    smallest expected mass."""
    out, ref = out[:, :logical_rows, :blocks], ref[:, :logical_rows, :blocks]
    expected = ref > 0
    floor = torch.where(expected, ref, torch.full_like(ref, float("inf"))).amin(dim=-1, keepdim=True)
    return out > 0.25 * floor, expected


def window_name(window) -> str:
    return "x".join(str(v) for v in window)


def begin(what: str) -> None:
    """One log line before a group of device calls, so the log names the call that was running if one never
    returns."""
    logger.info(f"{RESULT_TAG} begin {what}")


# --------------------------- The device behind a small interface (the CPU tests of the checks put a host stand-in here)


class MeshBench:
    """The mesh, the CCL manager and a `MiniMaxH3Attention` built as the pipeline's 4x8 dynamic-length path
    builds it. Every op call below is the attention module's own."""

    head_dim = HEAD_DIM

    def __init__(self, mesh_device) -> None:
        preset = resolve_mesh_preset(tuple(mesh_device.shape))
        self.mesh_device = mesh_device
        self.tp_axis, self.sp_axis = preset["tp_axis"], preset["sp_axis"]
        # The pipeline's rule: the open fabric wins over the preset on a line.
        topology = ttnn.Topology.Linear if fabric_topology(mesh_device) == ttnn.Topology.Linear else preset["topology"]
        dynamic = _resolve_denoise_path(
            preset,
            trace_denoise=None,
            bucket_denoise=None,
            bucket_ladder=None,
            dynamic_length=None,
            coresident="t2va" in preset.get("residency", MiniMaxH3Residency()).coresident_tasks,
        ).dynamic_length
        if not dynamic:
            pytest.skip("the static block routing serves the dynamic-length denoise path")
        self.tp, self.sp = mesh_device.shape[self.tp_axis], mesh_device.shape[self.sp_axis]
        self.heads = HEADS // self.tp
        self.capacity = _env_int("C2S_SPARSE_CAPACITY", MINIMAX_H3_BUCKET_LADDER_4X8[-1])
        self.ccl = CCLManager(mesh_device=mesh_device, num_links=preset["num_links"], topology=topology)
        self.attention = MiniMaxH3Attention(
            hidden_size=REAL_BLOCK_CONFIG["hidden_size"],
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            rotary_dim=2 * 3 * ROPE_FREQ_DIM,
            qk_norm_eps=REAL_BLOCK_CONFIG["qk_norm_eps"],
            mesh_device=mesh_device,
            ccl_manager=self.ccl,
            parallel_config=DiTParallelConfig(
                tensor_parallel=ParallelFactor(mesh_axis=self.tp_axis, factor=self.tp),
                sequence_parallel=ParallelFactor(mesh_axis=self.sp_axis, factor=self.sp),
                cfg_parallel=None,
            ),
            is_fsdp=False,
            kv_gather_capacity=self.capacity,
            use_persistent_ccl_buffers=preset.get("use_persistent_ccl_buffers", True),
            dynamic_length=True,
            norm_row_capacity=self.capacity // self.sp,
        )
        dims = [None, None]
        dims[self.sp_axis] = 2
        dims[self.tp_axis] = 1
        self._composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape))
        logger.info(
            f"{RESULT_TAG} setup: mesh {tuple(mesh_device.shape)} TP {self.tp} SP {self.sp} heads/chip {self.heads} "
            f"links {self.ccl.num_links} {topology} capacity {self.capacity} worker grid "
            f"{self.attention.sdpa_worker_grid} TDP {os.environ.get('TT_METAL_TDP_LIMIT_WATTS')}"
        )

    def upload_shards(self, x: torch.Tensor) -> ttnn.Tensor:
        """`[sp, heads, rows, dim]`: one shard per chip of the SP axis, the same on every TP rank."""
        return from_torch(x, device=self.mesh_device, dtype=ttnn.bfloat16, mesh_axes=[self.sp_axis, None, None, None])

    def upload_same(self, x: torch.Tensor) -> ttnn.Tensor:
        """`[1, heads, rows, dim]`: the same local shard on every chip (timing: the work does not depend on the
        values, and the whole 15 s sequence would be gigabytes of host tensors)."""
        return ttnn.from_torch(
            x,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def length(self, logical_rows: int) -> ttnn.Tensor:
        return logical_length_tensor(logical_rows, device=self.mesh_device)

    def upload_mask(self, mask) -> ttnn.Tensor:
        return upload_block_mask(
            mask, mesh_device=self.mesh_device, sp_axis=self.sp_axis, heads=self.heads, synchronize=True
        )

    def sparse(self, q, k, v, routing: dict, length) -> ttnn.Tensor:
        return self.attention._sparse_attention(q, k, v, routing, length, block_size=routing["block_size"])

    def dense(self, q, k, v, length) -> ttnn.Tensor:
        return self.attention._ring_attention(q, k, v, length)

    def read(self, out: ttnn.Tensor) -> torch.Tensor:
        """`[heads, sp * rows, dim]` float32 of the first TP rank (the ranks hold the same heads here)."""
        return ttnn.to_torch(out, mesh_composer=self._composer)[0, : self.heads].float()

    def sync(self) -> None:
        ttnn.synchronize_device(self.mesh_device)

    def free(self, tensor) -> None:
        ttnn.deallocate(tensor)

    def programs(self) -> int:
        return self.mesh_device.num_program_cache_entries()


def _layout(bench, prefix: int, grid, rows: int) -> C2SSparseLayout:
    return C2SSparseLayout.for_request(
        n_prefix_rows=prefix,
        grid=grid,
        padded_rows=bench.sp * rows,
        sp_factor=bench.sp,
        max_sequence_length=bench.capacity,
        heads=bench.heads,
        block_size=_env_int("C2S_SPARSE_BLOCK_SIZE", 64),
    )


def _routing(bench, layout: C2SSparseLayout, mask) -> dict:
    return {"block_mask": bench.upload_mask(mask), "block_counts": None, "block_size": layout.block_size}


def _timed_calls(bench, call: Callable, warm: int, repeats: int) -> list[float]:
    """Milliseconds of `repeats` calls, each ended by a device sync, after `warm` untimed calls."""
    for _ in range(warm):
        out = call()
        bench.sync()
        bench.free(out)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = call()
        bench.sync()
        times.append((time.perf_counter() - t0) * 1e3)
        bench.free(out)
    return times


def _time_summary(times: list[float]) -> dict:
    return {
        "median_ms": round(statistics.median(times), 3),
        "min_ms": round(min(times), 3),
        "max_ms": round(max(times), 3),
        "calls": len(times),
    }


def _small_inputs(bench, layout: C2SSparseLayout):
    """Random Q/K/V of the small shape, rounded to bf16 as the device holds them. Pad rows keep a random K and
    get `PAD_VALUE` in V."""
    rows = layout.rows_per_chip
    scale = _env_float("C2S_SPARSE_QK_SCALE", 1.0)
    shape = (bench.sp, bench.heads, rows, bench.head_dim)
    torch.manual_seed(1234)
    q = (scale * torch.randn(shape)).bfloat16().float()
    k = (scale * torch.randn(shape)).bfloat16().float()
    v = torch.randn(shape).bfloat16().float()
    for shard in range(bench.sp):
        first_pad = max(layout.logical_rows - shard * rows, 0)
        if first_pad < rows:
            v[shard, :, first_pad:] = PAD_VALUE
    return q, k, v


def _small_layout(bench) -> C2SSparseLayout:
    rows = _env_int("C2S_SPARSE_SMALL_ROWS", 1024)
    grid = _dims(os.environ.get("C2S_SPARSE_SMALL_GRID", "10x24x33"), 3)
    return _layout(bench, _env_int("C2S_SPARSE_SMALL_PREFIX", 109), grid, rows)


# -------------------------- The cases. Each returns the list of its failures (empty = pass) after logging every number.


def run_correctness(bench, emit: Callable[[dict], None]) -> list[str]:
    layout = _small_layout(bench)
    rows, logical = layout.rows_per_chip, layout.logical_rows
    windows = _env_dims_list("C2S_SPARSE_SMALL_WINDOWS", "1x24x33,3x24x33,3x8x33", 3)
    min_pcc = _env_float("C2S_SPARSE_MIN_PCC", 0.999)
    max_rel = _env_float("C2S_SPARSE_ROW_MAX_REL", 0.25)
    q, k, v = _small_inputs(bench, layout)
    tq, tk, tv = bench.upload_shards(q), bench.upload_shards(k), bench.upload_shards(v)
    length = bench.length(logical)
    v_blocks = indicator_values(bench.sp, bench.heads, rows, bench.head_dim, layout.block_size)
    tv_blocks = None if v_blocks is None else bench.upload_shards(v_blocks)
    blocks = bench.sp * math.ceil(rows / layout.block_size)
    failures = []
    for index, window in enumerate(windows):
        name = window_name(window)
        mask, stats = layout.build(window)
        begin(
            f"correctness window {name}: rows/chip {rows}, kept {stats.kept_fraction:.4f}, forced pairs "
            f"{stats.forced_pairs}, blocks per query {stats.blocks_per_query_min}..{stats.blocks_per_query_max}"
        )
        routing = _routing(bench, layout, mask)
        before = bench.programs()
        out = bench.sparse(tq, tk, tv, routing, length)
        bench.sync()
        compiled = bench.programs() - before
        got = bench.read(out)
        bench.free(out)
        out = bench.sparse(tq, tk, tv, routing, length)
        bench.sync()
        repeats = bool(torch.equal(got, bench.read(out)))
        bench.free(out)
        ref, _ = kept_blocks_reference(q, k, v, mask, logical_rows=logical, block_size=layout.block_size)
        record = {
            "case": "correctness",
            "window": list(window),
            "rows_per_chip": rows,
            "logical_rows": logical,
            "grid": list(layout.grid),
            "block_size": layout.block_size,
            "kept_fraction": round(stats.kept_fraction, 6),
            "forced_pairs": stats.forced_pairs,
            "blocks_per_query_min": stats.blocks_per_query_min,
            "programs_compiled": compiled,
            "second_call_equal": repeats,
            **row_errors(got, ref, logical, rows),
            **block_errors(got, ref, logical, rows),
        }
        if tv_blocks is not None:
            begin(f"correctness window {name}: block-indicator V")
            out = bench.sparse(tq, tk, tv_blocks, routing, length)
            bench.sync()
            got_blocks = bench.read(out)
            bench.free(out)
            ref_blocks, _ = kept_blocks_reference(
                q, k, v_blocks, mask, logical_rows=logical, block_size=layout.block_size
            )
            seen, expected = attended_blocks(got_blocks, ref_blocks, logical, blocks)
            wrong = seen != expected
            record["attended_block_mismatches"] = int(wrong.sum())
            record["attended_block_checks"] = int(wrong.numel())
            record["attended_blocks_pcc"] = round(pcc(got_blocks[:, :logical], ref_blocks[:, :logical]), 7)
            if wrong.any():
                head, row, block = (int(x) for x in wrong.nonzero()[0])
                record["first_mismatch"] = {
                    "head": head,
                    "row": row,
                    "key_block": block,
                    "expected": bool(expected[head, row, block]),
                    "output": float(got_blocks[head, row, block]),
                    "reference": float(ref_blocks[head, row, block]),
                }
                failures.append(
                    f"window {name}: {int(wrong.sum())} (row, key block) pairs attended differ from the mask"
                )
        emit(record)
        bench.free(routing["block_mask"])
        if index == 0 and stats.forced_pairs == 0:
            failures.append(f"window {name}: no forced block in this case; pick a window that leaves far shards empty")
        if record["pcc"] < min_pcc:
            failures.append(f"window {name}: PCC over the real rows {record['pcc']} < {min_pcc}")
        if record["row_rel_max"] > max_rel:
            failures.append(f"window {name}: worst row is {record['row_rel_max']} off: {record['worst_row']}")
        if not repeats:
            failures.append(f"window {name}: the second call did not repeat the first bit for bit")
    for tensor in (tq, tk, tv, tv_blocks, length):
        if tensor is not None:
            bench.free(tensor)
    return failures


def run_whole_clip(bench, emit: Callable[[dict], None]) -> list[str]:
    layout = _small_layout(bench)
    rows, logical = layout.rows_per_chip, layout.logical_rows
    min_pcc = _env_float("C2S_SPARSE_MIN_PCC", 0.999)
    q, k, v = _small_inputs(bench, layout)
    tq, tk, tv = bench.upload_shards(q), bench.upload_shards(k), bench.upload_shards(v)
    length = bench.length(logical)
    mask, stats = layout.build(None)
    assert stats.kept_pairs == stats.real_pairs, "the whole-clip window must keep every pair of real blocks"
    begin(f"whole_clip: sparse op with everything kept, rows/chip {rows}")
    routing = _routing(bench, layout, mask)
    out = bench.sparse(tq, tk, tv, routing, length)
    bench.sync()
    sparse = bench.read(out)
    bench.free(out)
    begin(f"whole_clip: dense ring op, rows/chip {rows}")
    out = bench.dense(tq, tk, tv, length)
    bench.sync()
    dense = bench.read(out)
    bench.free(out)
    ref, _ = kept_blocks_reference(q, k, v, mask, logical_rows=logical, block_size=layout.block_size)
    sparse_vs_dense = row_errors(sparse, dense, logical, rows)
    record = {
        "case": "whole_clip",
        "rows_per_chip": rows,
        "logical_rows": logical,
        "grid": list(layout.grid),
        "kept_fraction": stats.kept_fraction,
        "sparse_vs_dense": sparse_vs_dense,
        "sparse_vs_dense_blocks": block_errors(sparse, dense, logical, rows),
        "sparse_vs_torch_pcc": round(pcc(sparse[:, :logical], ref[:, :logical]), 7),
        "dense_vs_torch_pcc": round(pcc(dense[:, :logical], ref[:, :logical]), 7),
        "sparse_vs_torch": row_errors(sparse, ref, logical, rows),
        "dense_vs_torch": row_errors(dense, ref, logical, rows),
    }
    emit(record)
    for tensor in (routing["block_mask"], tq, tk, tv, length):
        bench.free(tensor)
    failures = []
    if sparse_vs_dense["pcc"] < min_pcc:
        failures.append(f"sparse op with everything kept against the dense ring op: PCC {sparse_vs_dense['pcc']}")
    if record["sparse_vs_torch_pcc"] < min_pcc:
        failures.append(f"sparse op with everything kept against torch: PCC {record['sparse_vs_torch_pcc']}")
    return failures


def _timing_layouts(bench) -> list[C2SSparseLayout]:
    prefix = _env_int("C2S_SPARSE_TIMING_PREFIX", 1245)
    frames = _env_int("C2S_SPARSE_TIMING_FRAMES", 107)
    layouts = []
    for h_tok, w_tok in _env_dims_list("C2S_SPARSE_TIMING_GRIDS", "24x42,20x35,16x28", 2):
        logical = prefix + frames * h_tok * w_tok
        align = bench.sp * 32
        padded = -(-logical // align) * align  # the pipeline's padding: up to sp x 32 rows
        layouts.append(_layout(bench, prefix, (frames, h_tok, w_tok), padded // bench.sp))
    return layouts


def timing_windows(layout: C2SSparseLayout) -> list[tuple[int, int, int]]:
    """The windows timed on one layout: every time window with full rows, then with half the rows."""
    times = [int(t) for t in os.environ.get("C2S_SPARSE_TIMING_TIMES", "107,64,48,32,24,16,8").split(",") if t]
    heights = [h.strip() for h in os.environ.get("C2S_SPARSE_TIMING_HEIGHTS", "full,half").split(",") if h.strip()]
    windows = []
    for height in heights:
        if height == "full":
            wh = layout.h_tok
        elif height == "half":
            wh = layout.h_tok // 2
        else:
            wh = int(height)
        for wt in times:
            window = (min(wt, layout.frames), min(wh, layout.h_tok), layout.w_tok)
            if window not in windows:
                windows.append(window)
    return windows


def run_upload(bench, emit: Callable[[dict], None]) -> list[str]:
    layout = _timing_layouts(bench)[0]
    window = _dims(os.environ.get("C2S_SPARSE_UPLOAD_WINDOW", "8x24x42"), 3)
    build_s, expand_s, upload_s = [], [], []
    for repeat in range(_env_int("C2S_SPARSE_UPLOAD_REPEATS", 3)):
        begin(f"upload {repeat}: window {window_name(window)} on grid {window_name(layout.grid)}")
        t0 = time.perf_counter()
        mask, stats = layout.build(window)
        t1 = time.perf_counter()
        expand_block_mask(mask, bench.heads)  # the host copy the upload makes, timed on its own
        t2 = time.perf_counter()
        tensor = bench.upload_mask(mask)
        t3 = time.perf_counter()
        bench.free(tensor)
        build_s.append(t1 - t0)
        expand_s.append(t2 - t1)
        upload_s.append(t3 - t2)
    emit(
        {
            "case": "upload",
            "window": list(window),
            "grid": list(layout.grid),
            "rows_per_chip": layout.rows_per_chip,
            "block_size": layout.block_size,
            "mask_shape_per_chip": list(layout.mask_shape),
            "mask_mb_per_chip": round(layout.mask_bytes_per_chip / 1e6, 1),
            "kept_fraction": round(stats.kept_fraction, 6),
            "host_build_s": [round(s, 4) for s in build_s],
            "host_expand_s": [round(s, 4) for s in expand_s],
            "upload_with_sync_s": [round(s, 4) for s in upload_s],
            "upload_with_sync_median_s": round(statistics.median(upload_s), 4),
        }
    )
    return []


def run_timing(bench, emit: Callable[[dict], None]) -> list[str]:
    repeats, warm = _env_int("C2S_SPARSE_REPEATS", 7), _env_int("C2S_SPARSE_WARM", 2)
    for layout in _timing_layouts(bench):
        rows, logical = layout.rows_per_chip, layout.logical_rows
        shape = (1, bench.heads, rows, bench.head_dim)
        torch.manual_seed(1234)
        tq, tk, tv = (bench.upload_same(scale * torch.randn(shape)) for scale in (0.5, 0.5, 1.0))
        length = bench.length(logical)
        common = {
            "rows_per_chip": rows,
            "logical_rows": logical,
            "padded_rows": layout.padded_rows,
            "grid": list(layout.grid),
            "block_size": layout.block_size,
        }
        before = bench.programs()
        begin(f"timing dense ring op: rows/chip {rows}, {warm} warm + {repeats} timed calls")
        times = _timed_calls(bench, lambda: bench.dense(tq, tk, tv, length), warm, repeats)
        emit(
            {
                "case": "timing",
                "op": "dense_ring",
                **common,
                "window": None,
                "kept_fraction": 1.0,
                **_time_summary(times),
                "programs_compiled": bench.programs() - before,
            }
        )
        for window in timing_windows(layout):
            t0 = time.perf_counter()
            mask, stats = layout.build(window)
            t1 = time.perf_counter()
            begin(
                f"timing sparse op: rows/chip {rows}, window {window_name(window)}, kept {stats.kept_fraction:.4f}, "
                f"{warm} warm + {repeats} timed calls"
            )
            routing = _routing(bench, layout, mask)
            t2 = time.perf_counter()
            before = bench.programs()
            times = _timed_calls(bench, lambda: bench.sparse(tq, tk, tv, routing, length), warm, repeats)
            emit(
                {
                    "case": "timing",
                    "op": "sparse_ring",
                    **common,
                    "window": list(window),
                    "whole_grid": normalise_window(window, layout.grid) is None,
                    "kept_fraction": round(stats.kept_fraction, 6),
                    "forced_fraction": round(stats.forced_fraction, 6),
                    "blocks_per_query_mean": round(stats.blocks_per_query_mean, 2),
                    **_time_summary(times),
                    "programs_compiled": bench.programs() - before,
                    "mask_build_s": round(t1 - t0, 4),
                    "mask_upload_s": round(t2 - t1, 4),
                }
            )
            bench.free(routing["block_mask"])
        for tensor in (tq, tk, tv, length):
            bench.free(tensor)
    return []


CASES: dict[str, Callable] = {
    "correctness": run_correctness,
    "whole_clip": run_whole_clip,
    "upload": run_upload,
    "timing": run_timing,
}


def run_cases(bench, names: list[str], emit: Callable[[dict], None]) -> list[str]:
    """Run the named cases in order. A case that fails or raises is recorded and the next one still runs; with
    C2S_SPARSE_STOP_ON_FAILURE=1 the cases after a failed one are skipped (on the device each bigger case
    assumes the smaller one passed)."""
    stop_on_failure = os.environ.get("C2S_SPARSE_STOP_ON_FAILURE", "0") == "1"
    failures = []
    for index, name in enumerate(names):
        t0 = time.perf_counter()
        begin(f"case {name}")
        try:
            found = CASES[name](bench, emit)
        except Exception:  # noqa: BLE001 - keep the numbers of the cases that did run
            found = [f"raised:\n{traceback.format_exc()}"]
        emit({"case": name, "done": True, "failures": len(found), "seconds": round(time.perf_counter() - t0, 1)})
        failures += [f"{name}: {failure}" for failure in found]
        if found and stop_on_failure and names[index + 1 :]:
            for failure in found:
                logger.error(f"{RESULT_TAG} {name} failed: {failure}")
            emit({"case": name, "stopped": True, "skipped_cases": names[index + 1 :]})
            failures.append(f"not run after the failure of {name}: {names[index + 1:]}")
            break
    return failures


# ------------------------------------------------------------------------------------------------------- Tests (device)

ON_THE_4X8 = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [MESH_4X8_RING], indirect=["mesh_device", "device_params"]
)


def _run_on_mesh(mesh_device, names: list[str]) -> None:
    failures = run_cases(MeshBench(mesh_device), names, make_emitter())
    assert not failures, "\n".join(failures)


@pytest.mark.timeout(0)
@ON_THE_4X8
def test_c2s_sparse_all(mesh_device, reset_seeds):
    """The cases of C2S_SPARSE_CASES (default: all four) in one mesh open."""
    _run_on_mesh(mesh_device, selected_cases())


@pytest.mark.timeout(0)
@ON_THE_4X8
def test_c2s_sparse_correctness(mesh_device, reset_seeds):
    _run_on_mesh(mesh_device, ["correctness"])


@pytest.mark.timeout(0)
@ON_THE_4X8
def test_c2s_sparse_whole_clip(mesh_device, reset_seeds):
    _run_on_mesh(mesh_device, ["whole_clip"])


@pytest.mark.timeout(0)
@ON_THE_4X8
def test_c2s_sparse_mask_upload(mesh_device, reset_seeds):
    _run_on_mesh(mesh_device, ["upload"])


@pytest.mark.timeout(0)
@ON_THE_4X8
def test_c2s_sparse_timing(mesh_device, reset_seeds):
    _run_on_mesh(mesh_device, ["timing"])
