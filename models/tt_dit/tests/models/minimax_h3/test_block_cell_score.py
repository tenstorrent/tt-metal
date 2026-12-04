# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""BlockCellScore (models/tt_dit/layers/block_cell_score.py) on device vs the float64 CPU reference
(models/tt_dit/layers/block_scoring_reference.py), on a 4x8 Blackhole Galaxy.

The reduced tensors are made on the host with the reference's reductions from seeded Q, K ``[56, N, 128]``, rounded to
bf16 and uploaded in the op's layout: every device its 14 heads' local reduced Q and the gathered reduced K. The
reference block weights come from the same rounded tensors.

`test_block_weights`, per mode, shape, input kind and matmul fidelity:
  1. rows of the weights divided by their sum vs the reference rows normalised the same way;
  2. the reference's selection (top-k of 10 % of the blocks for `subblock`) on device and reference weights;
  3. pad rows and pad columns exactly 0;
  4. a second eager call and a traced replay reproduce the first call bit for bit; a shorter request written in place
     is honoured by the same capture with no new program, and writing the first request back restores its weights;
  5. the replay time of the program alone (2 warm-up replays, then 10, each followed by a device sync; median).
Every number is logged as one `RESULT {json}` line.

Run (Galaxy): pytest models/tt_dit/tests/models/minimax_h3/test_block_cell_score.py -k "4x8 and quick" -s --tb=short
"""

from __future__ import annotations

import json
import math
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....layers.block_cell_score import CELL, TILE, BlockCellScore, score_scale
from ....layers.block_scoring_reference import (
    SUBBLOCK,
    cell_scores,
    combine_logsumexp,
    select_top_k,
    select_top_p,
    subblock_pool,
)
from ....utils.tensor import from_torch
from .common import _BH_ONLY, _ring_8k

RING_4X8 = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "device_params"),
    [pytest.param((4, 8), 1, 0, {**_ring_8k, "trace_region_size": 50_000_000}, id="4x8sp1tp0_ring", marks=_BH_ONLY)],
    indirect=["mesh_device", "device_params"],
)

HEADS = 14
HEAD_DIM = 128
TOPICS = 8
TOPIC_TOKENS = 64
PEAKY_GAIN = 0.72
TOP_K_RATIO = 0.1
TAU = 0.9
WARMUP, REPS = 2, 10
# Bounds of check 1: rows normalised by their sum, and the error relative to the row's largest entry. The two
# selector matmuls each chop their fp32 operand to 11 significant bits (up to 2^-10 of a value).
MAX_ABS_NORMALISED = 1e-3
MAX_REL_OF_ROW_MAX = 2e-3
MIN_PCC = 0.999999
# Bounds of check 2: a block the two selections disagree on scores within this many nats of the reference's k-th.
MAX_MASK_DIFF_FRACTION = 5e-3
MAX_BOUNDARY_GAP_NATS = 2.5e-3

HIFI4, HIFI3 = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi3
QUICK = [
    pytest.param(SUBBLOCK, 512, "peaky", HIFI4, id="quick-subblock-512-peaky-hifi4"),
    pytest.param(SUBBLOCK, 1184, "peaky", HIFI4, id="quick-subblock-1184-peaky-hifi4"),
    pytest.param(SUBBLOCK, 1184, "flat", HIFI4, id="quick-subblock-1184-flat-hifi4"),
    pytest.param(SUBBLOCK, 1184, "spike", HIFI4, id="quick-subblock-1184-spike-hifi4"),
    pytest.param(SUBBLOCK, 1184, "peaky", HIFI3, id="quick-subblock-1184-peaky-hifi3"),
]
PRODUCTION = [
    pytest.param(SUBBLOCK, rows, kind, fidelity, id=f"prod-subblock-{rows}-{kind}-{name}")
    for rows, kind, fidelity, name in (
        (4736, "peaky", HIFI4, "hifi4"),
        (4736, "spike", HIFI4, "hifi4"),
        (9216, "peaky", HIFI4, "hifi4"),
        (13696, "peaky", HIFI4, "hifi4"),
        (9184, "peaky", HIFI4, "hifi4"),
        (13664, "peaky", HIFI4, "hifi4"),
        (13664, "spike", HIFI4, "hifi4"),
        (4736, "peaky", HIFI3, "hifi3"),
        (9216, "peaky", HIFI3, "hifi3"),
        (13696, "peaky", HIFI3, "hifi3"),
    )
]


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _tokens(kind: str, heads: int, shards: int, rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded Q, K ``[heads, shards * rows, D]``. ``flat``: unit-variance noise, a nearly uniform softmax. ``peaky``:
    runs of TOPIC_TOKENS tokens share one of TOPICS directions in Q and K. ``spike``: peaky, plus a few query cells of
    shard 2 that match key cells of shard 3 by about 35 nats and key cells of shard 6 by about 80 (two raises of the
    row reference in the middle of the K pass)."""
    gen = torch.Generator().manual_seed(seed)
    n = shards * rows

    def noise(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen)

    if kind == "flat":
        return noise(heads, n, HEAD_DIM), noise(heads, n, HEAD_DIM)
    topics = noise(TOPICS, HEAD_DIM)
    topic = torch.randint(0, TOPICS, (n // TOPIC_TOKENS + 1,), generator=gen).repeat_interleave(TOPIC_TOKENS)[:n]
    q = PEAKY_GAIN * (topics[topic] + 0.7 * noise(n, HEAD_DIM) + 0.3 * noise(heads, n, HEAD_DIM))
    k = PEAKY_GAIN * (topics[topic] + 0.7 * noise(n, HEAD_DIM) + 0.3 * noise(heads, n, HEAD_DIM))
    if kind == "spike":
        low, high = noise(HEAD_DIM), noise(HEAD_DIM)
        low, high = low / low.norm(), high / high.norm()
        scale = math.sqrt(math.sqrt(HEAD_DIM))

        def cell(shard: int, index: int) -> slice:
            return slice(shard * rows + index * CELL, shard * rows + (index + 1) * CELL)

        for index in range(1, min(rows // CELL, 70), 3):
            q[:, cell(2, index)] += scale * (math.sqrt(35.0) * low + math.sqrt(80.0) * high)
        for index in (5, 6):
            k[:, cell(3, index)] += scale * math.sqrt(35.0) * low
            k[:, cell(6, index + 20)] += scale * math.sqrt(80.0) * high
    return q, k


class _Reference:
    """The reference on the padded per-shard layout: reduced tensors ``[heads, S, pc_pad, C]`` as bf16 values."""

    def __init__(self, mode: str, q: torch.Tensor, k: torch.Tensor, shards: int, rows: int) -> None:
        heads = q.shape[0]
        self.mode, self.heads, self.shards = mode, heads, shards
        self.g = 4
        self.pc = rows // CELL
        self.pc_pad = _round_up(self.pc, TILE)
        self.nb_pad = _round_up(-(-self.pc // self.g), TILE)
        self.scale = score_scale(mode, HEAD_DIM)
        q_red, k_red = subblock_pool(q, k, CELL)
        gen = torch.Generator().manual_seed(1234)

        def padded(x: torch.Tensor) -> torch.Tensor:
            # Pad cells hold finite junk: the op must not read it.
            x = x.reshape(heads, shards, self.pc, -1)
            junk = 3.0 * torch.randn(heads, shards, self.pc_pad - self.pc, x.shape[-1], generator=gen)
            return torch.cat([x, junk.to(x.dtype)], dim=2).float().bfloat16().double()

        self.q_red, self.k_red = padded(q_red), padded(k_red)

    def weights(self, requests: list[list[int]]) -> list[dict]:
        """Per request (real cells per shard): ``log`` block scores ``[heads, S, nb_pad, S * nb_pad]`` (-inf on pad
        rows and columns) and the largest cell probability of every real query cell's softmax over the real keys."""
        heads, S, g, nb_pad = self.heads, self.shards, self.g, self.nb_pad
        span = nb_pad * g
        outs = [{"log": torch.empty(heads, S, nb_pad, S * nb_pad, dtype=torch.float64), "p_max": []} for _ in requests]
        k_all = torch.zeros(heads, S, span, self.k_red.shape[-1], dtype=torch.float64)
        k_all[:, :, : self.pc_pad] = self.k_red
        k_all = k_all.reshape(heads, S * span, -1)
        index = torch.arange(span)
        for h0 in range(0, heads, HEADS):
            for s in range(S):
                q_s = torch.zeros(HEADS, span, self.q_red.shape[-1], dtype=torch.float64)
                q_s[:, : self.pc_pad] = self.q_red[h0 : h0 + HEADS, s]
                scaled = cell_scores(q_s, k_all[h0 : h0 + HEADS]) * self.scale
                for out, real in zip(outs, requests):
                    real = torch.tensor(real)
                    key_real = (index[None, :] < real[:, None]).reshape(-1)
                    q_real = index < real[s]
                    masked = scaled.masked_fill(~key_real, -math.inf).masked_fill(~q_real[:, None], -math.inf)
                    out["log"][h0 : h0 + HEADS, s] = combine_logsumexp(masked, g)
                    rows_real = masked[:, q_real]
                    if rows_real.numel() and bool(key_real.any()):
                        out["p_max"].append((rows_real.amax(-1) - torch.logsumexp(rows_real, -1)).exp().flatten())
        for out in outs:
            out["p_max"] = torch.cat(out["p_max"]) if out["p_max"] else torch.zeros(1, dtype=torch.float64)
        return outs


def _compare(dev: torch.Tensor, ref_log: torch.Tensor, *, top_p: bool = False) -> dict:
    """Checks 1 to 3 for device weights and reference log scores ``[heads, S, nb_pad, S * nb_pad]``; with ``top_p``
    also the fraction of blocks the reference's top-p selection keeps."""
    assert bool(torch.isfinite(dev).all()), "the device weights hold a NaN or an infinity"
    real = torch.isfinite(ref_log)
    pad_nonzero = int((dev[~real] != 0).sum())
    rows = real.any(-1)
    cols = real.reshape(-1, real.shape[-1]).any(0)
    d = dev[rows][:, cols].double()
    r_log = ref_log[rows][:, cols]
    r = (r_log - r_log.amax(-1, keepdim=True)).exp()
    dn, rn = d / d.sum(-1, keepdim=True), r / r.sum(-1, keepdim=True)
    err = (dn - rn).abs()
    out = {
        "rows": int(rows.sum()),
        "blocks": int(cols.sum()),
        "pad_nonzero": pad_nonzero,
        "pad_entries": int((~real).sum()),
        "max_abs_normalised": float(err.max()),
        "max_rel_of_row_max": float((err / rn.amax(-1, keepdim=True)).max()),
        "pcc": float(torch.corrcoef(torch.stack([dn.flatten(), rn.flatten()]))[0, 1]),
        "zero_rows": int((d.sum(-1) <= 0).sum()),
    }
    # Check 2: top-k of 10 % of the real blocks on both.
    top_k = max(1, round(TOP_K_RATIO * int(cols.sum())))
    dev_mask, _ = select_top_k(d, top_k)
    ref_mask, _ = select_top_k(r_log, top_k)
    differ = dev_mask != ref_mask
    kth = r_log.topk(top_k, dim=-1).values[:, -1:]
    gap = (r_log - kth).abs()[differ]
    out.update(
        top_k=top_k,
        mask_bits=int(differ.numel()),
        mask_diff=int(differ.sum()),
        mask_diff_fraction=float(differ.double().mean()),
        mask_diff_rows=int(differ.any(-1).sum()),
        # Distance of the differing blocks from the reference's k-th score, in nats (relative weight gap = exp - 1).
        boundary_gap_max_nats=float(gap.max()) if gap.numel() else 0.0,
        boundary_gap_median_nats=float(gap.median()) if gap.numel() else 0.0,
    )
    if top_p:
        kept, _ = select_top_p(r, TAU)
        out["top_p_kept_fraction"] = float(kept.double().mean())
    return out


class _Case:
    def __init__(self, mesh_device, sp_axis: int, tp_axis: int, mode: str, rows: int, kind: str, seed: int) -> None:
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        shape = tuple(mesh_device.shape)
        self.shards, self.tp = shape[sp_axis], shape[tp_axis]
        heads = HEADS * self.tp
        self.rows = rows
        t0 = time.perf_counter()
        q, k = _tokens(kind, heads, self.shards, rows, seed)
        self.reference = _Reference(mode, q, k, self.shards, rows)
        ref = self.reference
        pc = ref.pc
        self.full = [pc] * self.shards
        # A shorter request: one cell less, a ragged tile inside a shard, a nearly empty, a half and an empty shard.
        self.shorter = [pc, pc - 1, pc, max(pc - 37, 1), pc, min(5, pc), pc // 2, 0][: self.shards]
        self.refs = ref.weights([self.full, self.shorter])
        self.host_seconds = time.perf_counter() - t0

        # Device (t, s) holds heads [14 t, 14 t + 14) of shard s; the gathered K is the same on every shard.
        q_dev = ref.q_red.reshape(self.tp, HEADS, self.shards, ref.pc_pad, -1).permute(0, 2, 1, 3, 4)
        q_dev = q_dev.reshape(self.tp, self.shards * HEADS, ref.pc_pad, -1).float()
        k_dev = ref.k_red.reshape(self.tp, HEADS, self.shards * ref.pc_pad, -1).float()
        self.q = from_torch(q_dev, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[tp_axis, sp_axis, None, None])
        self.k = from_torch(k_dev, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[tp_axis, None, None, None])

    def to_host(self, weights: ttnn.Tensor) -> torch.Tensor:
        """Per-device ``[1, 14, nb_pad, S * nb_pad]`` -> ``[heads, S, nb_pad, S * nb_pad]``."""
        assert (self.tp_axis, self.sp_axis) == (0, 1)
        per_device = torch.stack([ttnn.to_torch(t)[0] for t in ttnn.get_device_tensors(weights)])
        out = per_device.reshape(self.tp, self.shards, HEADS, *per_device.shape[2:]).permute(0, 2, 1, 3, 4)
        return out.reshape(self.tp * HEADS, self.shards, *per_device.shape[2:])


def _check(result: dict, label: str) -> None:
    assert result["pad_nonzero"] == 0, f"{label}: {result['pad_nonzero']} pad entries are not 0"
    assert result["zero_rows"] == 0, f"{label}: {result['zero_rows']} real rows are all 0"
    assert result["max_abs_normalised"] <= MAX_ABS_NORMALISED, (label, result["max_abs_normalised"])
    assert result["max_rel_of_row_max"] <= MAX_REL_OF_ROW_MAX, (label, result["max_rel_of_row_max"])
    assert result["pcc"] >= MIN_PCC, (label, result["pcc"])
    assert result["mask_diff_fraction"] <= MAX_MASK_DIFF_FRACTION, (label, result["mask_diff_fraction"])
    assert result["boundary_gap_max_nats"] <= MAX_BOUNDARY_GAP_NATS, (label, result["boundary_gap_max_nats"])


@RING_4X8
@pytest.mark.parametrize(("mode", "rows", "kind", "fidelity"), QUICK + PRODUCTION)
def test_block_weights(mesh_device, sp_axis, tp_axis, mode, rows, kind, fidelity, reset_seeds):
    case = _Case(mesh_device, sp_axis, tp_axis, mode, rows, kind, seed=0)
    score = BlockCellScore(
        mesh_device=mesh_device,
        sp_axis=sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=rows,
        mode=mode,
        math_fidelity=fidelity,
    )
    score.update(case.full, traced=False)
    record = {
        "mode": mode,
        "rows": rows,
        "kind": kind,
        "fidelity": str(fidelity).split(".")[-1],
        "cells_pad": score.cells_pad,
        "nb": score.nb,
        "nb_pad": score.nb_pad,
        "host_seconds": round(case.host_seconds, 1),
        "cores_per_head": score.cores_per_head,
        "resident_rows": score.resident_rows,
        "cb_bytes": score.cb_bytes(score.resident_rows),
    }
    p_max = case.refs[0]["p_max"]
    record["cell_p_max"] = float(p_max.max())
    record["cell_p_max_median"] = float(p_max.median())

    first = case.to_host(score(case.q, case.k))
    record["full"] = _compare(first, case.refs[0]["log"], top_p=True)
    logger.info(f"RESULT-PARTIAL {json.dumps(record)}")
    _check(record["full"], "full request")

    second = case.to_host(score(case.q, case.k))
    record["second_eager_identical"] = bool(torch.equal(second, first))
    assert record["second_eager_identical"], "a second eager call differs from the first"

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = score(case.q, case.k)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    times = []
    for i in range(WARMUP + REPS):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        if i >= WARMUP:
            times.append((time.perf_counter() - t0) * 1e3)
    record["replay_ms_median"] = round(statistics.median(times), 3)
    record["replay_ms_min"] = round(min(times), 3)
    record["replay_ms_max"] = round(max(times), 3)
    blocking = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        blocking.append((time.perf_counter() - t0) * 1e3)
    record["replay_blocking_ms_median"] = round(statistics.median(blocking), 3)
    record["replay_identical"] = bool(torch.equal(case.to_host(out), first))
    assert record["replay_identical"], "the traced replay differs from the eager call"

    # The first in-place write compiles the copy; from here on nothing may compile.
    score.update(case.full, traced=True)
    entries = mesh_device.num_program_cache_entries()
    score.update(case.shorter, traced=True)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    record["shorter"] = _compare(case.to_host(out), case.refs[1]["log"])
    logger.info(f"RESULT-PARTIAL {json.dumps(record)}")
    _check(record["shorter"], "shorter request written in place")

    score.update(case.full, traced=True)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    record["restored_identical"] = bool(torch.equal(case.to_host(out), first))
    record["new_programs_after_capture"] = mesh_device.num_program_cache_entries() - entries
    ttnn.release_trace(mesh_device, trace_id)
    logger.info(f"RESULT {json.dumps(record)}")
    assert record["restored_identical"], "writing the first request back does not restore its weights"
    assert record["new_programs_after_capture"] == 0, record["new_programs_after_capture"]
