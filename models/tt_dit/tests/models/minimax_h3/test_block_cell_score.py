# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""BlockCellScore (models/tt_dit/layers/block_cell_score.py) on device vs the float64 CPU reference
(models/tt_dit/layers/block_scoring_reference.py), on a 4x8 Blackhole Galaxy.

The reduced tensors are made on the host with the reference's reductions (`subblock_pool`, `dba_fold`) from seeded Q, K
``[56, N, 128]``, rounded to bf16 and uploaded in the op's layout: every device its 14 heads' local reduced Q and the
gathered reduced K. The reference block weights come from the same rounded tensors.

`test_block_weights`, per mode, shape, input kind and score-matmul fidelity:
  1. rows of the weights divided by their sum vs the reference rows normalised the same way;
  2. the reference's selection on device and reference weights: top-k of 10 % of the blocks for `subblock`, top-p at
     0.9 for `dba`;
  3. `dba`: every row sums to the number of real cells of its query block (8 for a full block);
  4. pad rows and pad columns exactly 0;
  5. a second eager call and a traced replay reproduce the first call bit for bit; a shorter request written in place
     is honoured by the same capture with no new program, and writing the first request back restores its weights;
  6. the replay time of the program alone (2 warm-up replays, then 10, each followed by a device sync; median).
The `norm` cases run the same checks on larger tokens (scores of tens of nats): the error of a matmul on the matrix
engine grows with ``|q| |k|``, so only exact matmuls keep check 1 there.
`test_reference_raises`: with a growth limit of half a nat the row references are raised all through the K pass and
the weights still meet checks 1 to 4.
`test_refusals`: a growth limit past what fp32 holds raises at construction, and reduced Q or K that are not bf16
tiles of the expected shape raise at the call, instead of weights that are inf or read from other bytes.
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

from ....layers.block_cell_score import (
    BLOCK_CELLS,
    CELL,
    GROWTH_LIMIT,
    MAX_GROWTH_LIMIT,
    TILE,
    BlockCellScore,
    score_scale,
)
from ....layers.block_scoring_reference import (
    DBA,
    SUBBLOCK,
    cell_scores,
    combine_logsumexp,
    dba_fold,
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
PEAKY_GAIN = 0.72
# Larger tokens: `peaky` at two and three times the gain (token norms of about 21 and 31 against 10), and `flat`
# times 8 (the same bf16 mantissas, scores times 64).
LARGE_GAINS = {"peaky_g144": 1.44, "peaky_g216": 2.16}
FLAT_X8 = 8.0
TOP_K_RATIO = 0.1
TAU = 0.9
WARMUP, REPS = 2, 10
# Bounds of check 1: rows normalised by their sum, and the error relative to the row's largest entry. The two
# selector matmuls each chop their fp32 operand to 11 significant bits (up to 2^-10 of a value).
MAX_ABS_NORMALISED = 1e-3
MAX_REL_OF_ROW_MAX = 2e-3
MIN_PCC = 0.999999
# Bounds of check 2. subblock: a block the two selections disagree on scores within this many nats of the reference's
# k-th. dba: no disagreement on a block whose top-p decision holds under any change of every weight by a factor
# within 1 +- TOP_P_BAND (blocks of nearly equal weight around the boundary can swap, so the mass ahead of a
# differing block is not bounded by the weight error alone).
MAX_MASK_DIFF_FRACTION = 5e-3
MAX_BOUNDARY_GAP_NATS = 2.5e-3
TOP_P_BAND = 2e-3
# Bound of check 3: a row sum relative to its number of real cells.
MAX_ROW_SUM_ERROR = 2e-3
# HiFi2 reads one bit less of every Q value in the score matmul: its bounds of checks 1 and 2 are twice as wide.
HIFI2_SLACK = 2.0

# `exact`: HiFi4 with exact matmuls asked for; the other names leave the layer's default (exact for `subblock` at
# HiFi4, the plain matmuls otherwise).
FIDELITIES = {
    "hifi4": ttnn.MathFidelity.HiFi4,
    "hifi3": ttnn.MathFidelity.HiFi3,
    "hifi2": ttnn.MathFidelity.HiFi2,
    "exact": ttnn.MathFidelity.HiFi4,
}


def _params(prefix: str, cases: tuple) -> list:
    return [
        pytest.param(
            mode,
            rows,
            kind,
            FIDELITIES[name],
            True if name == "exact" else None,
            id=f"{prefix}-{mode}-{rows}-{kind}-{name}",
        )
        for mode, rows, kind, name in cases
    ]


QUICK = _params(
    "quick",
    (
        (SUBBLOCK, 512, "peaky", "hifi4"),
        (SUBBLOCK, 1184, "peaky", "hifi4"),
        (SUBBLOCK, 1184, "flat", "hifi4"),
        (SUBBLOCK, 1184, "spike", "hifi4"),
        (SUBBLOCK, 1184, "peaky", "hifi3"),
        (DBA, 512, "peaky", "hifi4"),
        (DBA, 1184, "peaky", "hifi4"),
        (DBA, 1184, "peaky", "hifi3"),
        (DBA, 1184, "peaky", "hifi2"),
        (DBA, 1184, "flat", "hifi4"),
        (DBA, 1184, "spike", "hifi4"),
    ),
)
# Cases that share (mode, rows, kind) are adjacent: the host reference of the last one is kept.
PRODUCTION = _params(
    "prod",
    (
        (SUBBLOCK, 4736, "peaky", "hifi4"),
        (SUBBLOCK, 4736, "peaky", "hifi3"),
        (SUBBLOCK, 4736, "spike", "hifi4"),
        (SUBBLOCK, 9216, "peaky", "hifi4"),
        (SUBBLOCK, 9216, "peaky", "hifi3"),
        (SUBBLOCK, 13696, "peaky", "hifi4"),
        (SUBBLOCK, 13696, "peaky", "hifi3"),
        (SUBBLOCK, 9184, "peaky", "hifi4"),
        (SUBBLOCK, 13664, "peaky", "hifi4"),
        (SUBBLOCK, 13664, "spike", "hifi4"),
        (DBA, 4736, "peaky", "hifi4"),
        (DBA, 4736, "peaky", "hifi3"),
        (DBA, 4736, "peaky", "hifi2"),
        (DBA, 4736, "spike", "hifi4"),
        (DBA, 9216, "peaky", "hifi4"),
        (DBA, 9216, "peaky", "hifi3"),
        (DBA, 9216, "peaky", "hifi2"),
        (DBA, 13696, "peaky", "hifi4"),
        (DBA, 13696, "peaky", "hifi3"),
        (DBA, 13696, "peaky", "hifi2"),
        (DBA, 9184, "peaky", "hifi4"),
        (DBA, 13664, "peaky", "hifi4"),
        (DBA, 13664, "spike", "hifi4"),
    ),
)


# Token norms the first cases do not reach. Their cell scores span tens of nats, where the plain score matmul breaks
# check 1 for `subblock` (2.7e-3 of the row maximum at a token norm of 21, 1e-2 to 1.5e-2 at 31); its default, exact
# matmuls, keeps it. `dba` on the plain matmuls stays inside at 1184 rows and a token norm of 31 (1.5e-3) but not at
# 13696 rows (2.7e-3), so that shape is run with exact matmuls asked for.
NORMS = _params(
    "norm",
    (
        (SUBBLOCK, 1184, "peaky_g144", "hifi4"),
        (SUBBLOCK, 1184, "peaky_g216", "hifi4"),
        (SUBBLOCK, 1184, "flat_x8", "hifi4"),
        (SUBBLOCK, 13696, "peaky_g144", "hifi4"),
        (SUBBLOCK, 13696, "peaky_g216", "hifi4"),
        (SUBBLOCK, 13696, "flat_x8", "hifi4"),
        (DBA, 1184, "peaky_g216", "hifi4"),
        (DBA, 1184, "peaky_g216", "exact"),
        (DBA, 13696, "peaky_g216", "exact"),
    ),
)


RAISES = _params(
    "raise",
    (
        (SUBBLOCK, 1184, "peaky", "hifi4"),
        (DBA, 1184, "peaky", "hifi4"),
        (SUBBLOCK, 13696, "peaky", "hifi4"),
        (DBA, 13696, "peaky", "hifi4"),
    ),
)
LOW_GROWTH_LIMIT = 0.5


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _tokens(kind: str, heads: int, shards: int, rows: int, run: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded Q, K ``[heads, shards * rows, D]``. ``flat``: unit-variance noise, a nearly uniform softmax. ``peaky``:
    runs of ``run`` tokens share one of TOPICS directions in Q and K. ``spike``: peaky, plus a few query cells of
    shard 2 that match key cells of shard 3 by about 35 nats and key cells of shard 6 by about 80 (two raises of the
    row reference in the middle of the K pass). ``peaky_g144``, ``peaky_g216``: peaky at the gains of LARGE_GAINS.
    ``flat_x8``: flat times FLAT_X8."""
    gen = torch.Generator().manual_seed(seed)
    n = shards * rows

    def noise(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen)

    if kind == "flat":
        return noise(heads, n, HEAD_DIM), noise(heads, n, HEAD_DIM)
    if kind == "flat_x8":
        q, k = noise(heads, n, HEAD_DIM), noise(heads, n, HEAD_DIM)
        return FLAT_X8 * q, FLAT_X8 * k
    gain = LARGE_GAINS.get(kind, PEAKY_GAIN)
    topics = noise(TOPICS, HEAD_DIM)
    topic = torch.randint(0, TOPICS, (n // run + 1,), generator=gen).repeat_interleave(run)[:n]
    q = gain * (topics[topic] + 0.7 * noise(n, HEAD_DIM) + 0.3 * noise(heads, n, HEAD_DIM))
    k = gain * (topics[topic] + 0.7 * noise(n, HEAD_DIM) + 0.3 * noise(heads, n, HEAD_DIM))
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
        self.g = BLOCK_CELLS[mode]
        self.pc = rows // CELL
        self.pc_pad = _round_up(self.pc, TILE)
        self.nb_pad = _round_up(-(-self.pc // self.g), TILE)
        self.scale = score_scale(mode, HEAD_DIM)
        q_red, k_red = (subblock_pool if mode == SUBBLOCK else dba_fold)(q, k, CELL)
        gen = torch.Generator().manual_seed(1234)

        def padded(x: torch.Tensor) -> torch.Tensor:
            # Pad cells hold finite junk: the op must not read it.
            x = x.reshape(heads, shards, self.pc, -1)
            junk = 3.0 * torch.randn(heads, shards, self.pc_pad - self.pc, x.shape[-1], generator=gen)
            return torch.cat([x, junk.to(x.dtype)], dim=2).float().bfloat16().double()

        self.q_red, self.k_red = padded(q_red), padded(k_red)

    def weights(self, requests: list[list[int]]) -> list[dict]:
        """Per request (real cells per shard), on ``[heads, S, nb_pad, S * nb_pad]``: ``subblock`` the ``log`` block
        scores (-inf on pad rows and columns), ``dba`` the block ``weights`` (0 there). Also ``p_max``, the largest
        cell probability of every real query cell's softmax over the real keys, the real cells per query block
        ``row_cells [S, nb_pad]`` and the key blocks holding a real cell ``col_real [S * nb_pad]``."""
        heads, S, g, nb_pad = self.heads, self.shards, self.g, self.nb_pad
        span = nb_pad * g
        key = "log" if self.mode == SUBBLOCK else "weights"
        index = torch.arange(span)
        outs = []
        for real in requests:
            cell_real = index[None, :] < torch.tensor(real)[:, None]
            outs.append(
                {
                    key: torch.zeros(heads, S, nb_pad, S * nb_pad, dtype=torch.float64),
                    "p_max": [],
                    "cell_real": cell_real,
                    "row_cells": cell_real.reshape(S, nb_pad, g).sum(-1),
                    "col_real": cell_real.reshape(S * nb_pad, g).any(-1),
                }
            )
        k_all = torch.zeros(heads, S, span, self.k_red.shape[-1], dtype=torch.float64)
        k_all[:, :, : self.pc_pad] = self.k_red
        k_all = k_all.reshape(heads, S * span, -1)
        for h0 in range(0, heads, HEADS):
            for s in range(S):
                q_s = torch.zeros(HEADS, span, self.q_red.shape[-1], dtype=torch.float64)
                q_s[:, : self.pc_pad] = self.q_red[h0 : h0 + HEADS, s]
                scaled = cell_scores(q_s, k_all[h0 : h0 + HEADS]) * self.scale
                for out in outs:
                    key_real, q_real = out["cell_real"].reshape(-1), out["cell_real"][s]
                    if not bool(key_real.any()):
                        if self.mode == SUBBLOCK:
                            out[key][h0 : h0 + HEADS, s] = -math.inf
                        continue
                    masked = scaled.masked_fill(~key_real, -math.inf)
                    if bool(q_real.any()):
                        log_p_max = masked[:, q_real].amax(-1) - torch.logsumexp(masked[:, q_real], -1)
                        out["p_max"].append(log_p_max.exp().flatten())
                    if self.mode == SUBBLOCK:
                        masked = masked.masked_fill(~q_real[:, None], -math.inf)
                        out[key][h0 : h0 + HEADS, s] = combine_logsumexp(masked, g)
                    else:
                        # combine_softmax_sum with the pad query cells left out of their blocks.
                        probs = torch.softmax(masked, dim=-1)
                        probs[:, ~q_real] = 0.0
                        out[key][h0 : h0 + HEADS, s] = probs.reshape(HEADS, nb_pad, g, S * nb_pad, g).sum(dim=(2, 4))
        for out in outs:
            out["p_max"] = torch.cat(out["p_max"]) if out["p_max"] else torch.zeros(1, dtype=torch.float64)
            del out["cell_real"]
        return outs


def _normalised_rows(d: torch.Tensor, r: torch.Tensor) -> dict:
    """Check 1 on real rows and columns: device ``d`` and reference ``r``, each row divided by its sum."""
    dn, rn = d / d.sum(-1, keepdim=True), r / r.sum(-1, keepdim=True)
    err = (dn - rn).abs()
    return {
        "max_abs_normalised": float(err.max()),
        "max_rel_of_row_max": float((err / rn.amax(-1, keepdim=True)).max()),
        "pcc": float(torch.corrcoef(torch.stack([dn.flatten(), rn.flatten()]))[0, 1]),
        "zero_rows": int((d.sum(-1) <= 0).sum()),
    }


def _compare_subblock(dev: torch.Tensor, ref: dict, *, top_p: bool = False) -> dict:
    """Checks 1, 2 and 4 for device weights and reference log scores; with ``top_p`` also the fraction of blocks the
    reference's top-p selection keeps."""
    ref_log = ref["log"]
    assert bool(torch.isfinite(dev).all()), "the device weights hold a NaN or an infinity"
    real = torch.isfinite(ref_log)
    rows = real.any(-1)
    cols = real.reshape(-1, real.shape[-1]).any(0)
    d = dev[rows][:, cols].double()
    r_log = ref_log[rows][:, cols]
    r = (r_log - r_log.amax(-1, keepdim=True)).exp()
    out = {
        "rows": int(rows.sum()),
        "blocks": int(cols.sum()),
        "pad_nonzero": int((dev[~real] != 0).sum()),
        "pad_entries": int((~real).sum()),
        **_normalised_rows(d, r),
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


def _compare_dba(dev: torch.Tensor, ref: dict, g: int, band: float) -> dict:
    """Checks 1 to 4 for device and reference block weights; ``band`` is the weight error the top-p check allows."""
    assert bool(torch.isfinite(dev).all()), "the device weights hold a NaN or an infinity"
    heads = dev.shape[0]
    cols = ref["col_real"]
    rows = (ref["row_cells"] > 0)[None].expand(heads, -1, -1)
    real = rows[..., None] & cols
    d = dev[rows][:, cols].double()
    r = ref["weights"][rows][:, cols]
    cells = ref["row_cells"][None].expand(heads, -1, -1)[rows].double()
    sums = d.sum(-1)
    full = cells == g
    out = {
        "rows": int(rows.sum()),
        "blocks": int(cols.sum()),
        "pad_nonzero": int((dev[~real] != 0).sum()),
        "pad_entries": int((~real).sum()),
        **_normalised_rows(d, r),
        # Check 3: a row sums to the real cells of its query block.
        "full_rows": int(full.sum()),
        "full_row_sum_min": float(sums[full].min()) if bool(full.any()) else float(g),
        "full_row_sum_max": float(sums[full].max()) if bool(full.any()) else float(g),
        "row_sum_error_max": float((sums / cells - 1.0).abs().max()),
    }
    # Check 2: top-p on both. A block is kept when the mass ahead of it in the row's order is below TAU of the total.
    dev_mask, dev_kept = select_top_p(d, TAU)
    ref_mask, ref_kept = select_top_p(r, TAU)
    differ = dev_mask != ref_mask
    ordered, order = torch.sort(r, dim=-1, descending=True, stable=True)
    running = ordered.cumsum(-1)
    total = running[:, -1:]
    gap = (torch.empty_like(r).scatter_(-1, order, (running - ordered) / total) - TAU).abs()[differ]
    # Firm decisions: with every weight off by at most the band, the blocks surely ahead already reach TAU of the
    # total (dropped), or all that can be ahead stay below it (kept).
    lo, hi = (1 - band) / (1 + band), (1 + band) / (1 - band)
    ascending = ordered.flip(-1).contiguous()
    prefix = torch.cat([torch.zeros_like(total), running], dim=-1)
    sure = prefix.gather(-1, r.shape[-1] - torch.searchsorted(ascending, r * hi, right=True))
    maybe = prefix.gather(-1, r.shape[-1] - torch.searchsorted(ascending, r * lo, right=False)) - r
    firm = (sure * lo >= TAU * total) | (maybe * hi < TAU * total)
    out.update(
        mask_bits=int(differ.numel()),
        mask_diff=int(differ.sum()),
        mask_diff_fraction=float(differ.double().mean()),
        mask_diff_rows=int(differ.any(-1).sum()),
        mask_diff_firm=int((differ & firm).sum()),
        firm_fraction=float(firm.double().mean()),
        # Mass ahead of the differing blocks in the reference's order, as its distance from TAU of the row total.
        mass_gap_max=float(gap.max()) if gap.numel() else 0.0,
        mass_gap_median=float(gap.median()) if gap.numel() else 0.0,
        top_p_kept_fraction=float(ref_mask.double().mean()),
        top_p_kept_fraction_device=float(dev_mask.double().mean()),
        kept_per_row_min=int(ref_kept.min()),
        kept_per_row_median=float(ref_kept.double().median()),
        kept_per_row_max=int(ref_kept.max()),
        kept_per_row_max_device=int(dev_kept.max()),
    )
    return out


# The host side of the last (mode, rows, kind): its tokens and references are the same for every fidelity.
_HOST: dict = {}


class _Case:
    def __init__(self, mesh_device, sp_axis: int, tp_axis: int, mode: str, rows: int, kind: str, seed: int) -> None:
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        shape = tuple(mesh_device.shape)
        self.shards, self.tp = shape[sp_axis], shape[tp_axis]
        key = (mode, rows, kind, seed, self.shards, self.tp)
        t0 = time.perf_counter()
        if key not in _HOST:
            _HOST.clear()
            # Topic runs as long as the mode's blocks.
            q, k = _tokens(kind, HEADS * self.tp, self.shards, rows, CELL * BLOCK_CELLS[mode], seed)
            ref = _Reference(mode, q, k, self.shards, rows)
            del q, k
            pc = ref.pc
            full = [pc] * self.shards
            # A shorter request: one cell less, a ragged tile inside a shard, a nearly empty, a half and an empty
            # shard.
            shorter = [pc, pc - 1, pc, max(pc - 37, 1), pc, min(5, pc), pc // 2, 0][: self.shards]
            _HOST[key] = (ref, full, shorter, ref.weights([full, shorter]))
        ref, self.full, self.shorter, self.refs = _HOST[key]
        self.reference = ref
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

    def compare(self, dev: torch.Tensor, request: int, slack: float) -> dict:
        if self.reference.mode == SUBBLOCK:
            return _compare_subblock(dev, self.refs[request], top_p=request == 0)
        return _compare_dba(dev, self.refs[request], self.reference.g, TOP_P_BAND * slack)


def _violations(result: dict, label: str, slack: float) -> list[str]:
    """The bounds ``result`` breaks; the test goes on so that one run reports every number."""
    bounds = [
        ("pad_nonzero", 0),
        ("zero_rows", 0),
        ("max_abs_normalised", MAX_ABS_NORMALISED * slack),
        ("max_rel_of_row_max", MAX_REL_OF_ROW_MAX * slack),
        ("mask_diff_fraction", MAX_MASK_DIFF_FRACTION),
        ("boundary_gap_max_nats", MAX_BOUNDARY_GAP_NATS * slack),
        ("mask_diff_firm", 0),
        ("row_sum_error_max", MAX_ROW_SUM_ERROR),
    ]
    broken = [f"{label}: {name} {result[name]} > {bound}" for name, bound in bounds if result.get(name, 0) > bound]
    if result["pcc"] < MIN_PCC:
        broken.append(f"{label}: pcc {result['pcc']} < {MIN_PCC}")
    return broken


@RING_4X8
@pytest.mark.parametrize(("mode", "rows", "kind", "fidelity", "exact"), QUICK + PRODUCTION + NORMS)
def test_block_weights(mesh_device, sp_axis, tp_axis, mode, rows, kind, fidelity, exact, reset_seeds):
    case = _Case(mesh_device, sp_axis, tp_axis, mode, rows, kind, seed=0)
    score = BlockCellScore(
        mesh_device=mesh_device,
        sp_axis=sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=rows,
        mode=mode,
        math_fidelity=fidelity,
        exact_matmuls=exact,
    )
    score.update(case.full, traced=False)
    slack = HIFI2_SLACK if fidelity == ttnn.MathFidelity.HiFi2 else 1.0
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
        "exact_matmuls": score.exact_matmuls,
        "passes": score.passes(score.resident_rows),
        "cb_bytes": score.cb_bytes(score.resident_rows // score.passes(score.resident_rows)),
    }
    p_max = case.refs[0]["p_max"]
    record["cell_p_max"] = float(p_max.max())
    record["cell_p_max_median"] = float(p_max.median())

    first = case.to_host(score(case.q, case.k))
    record["full"] = case.compare(first, 0, slack)
    logger.info(f"RESULT-PARTIAL {json.dumps(record)}")
    problems = _violations(record["full"], "full request", slack)

    second = case.to_host(score(case.q, case.k))
    record["second_eager_identical"] = bool(torch.equal(second, first))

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

    # The first in-place write compiles the copy; from here on nothing may compile.
    score.update(case.full, traced=True)
    entries = mesh_device.num_program_cache_entries()
    score.update(case.shorter, traced=True)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    record["shorter"] = case.compare(case.to_host(out), 1, slack)
    problems += _violations(record["shorter"], "shorter request written in place", slack)

    score.update(case.full, traced=True)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    record["restored_identical"] = bool(torch.equal(case.to_host(out), first))
    record["new_programs_after_capture"] = mesh_device.num_program_cache_entries() - entries
    ttnn.release_trace(mesh_device, trace_id)
    logger.info(f"RESULT {json.dumps(record)}")
    assert not problems, problems
    assert record["second_eager_identical"], "a second eager call differs from the first"
    assert record["replay_identical"], "the traced replay differs from the eager call"
    assert record["restored_identical"], "writing the first request back does not restore its weights"
    assert record["new_programs_after_capture"] == 0, record["new_programs_after_capture"]


@RING_4X8
@pytest.mark.parametrize(("mode", "rows", "kind", "fidelity", "exact"), RAISES)
def test_reference_raises(mesh_device, sp_axis, tp_axis, mode, rows, kind, fidelity, exact, reset_seeds):
    """The rare path made common: every raise rescales the sums of its row, so wrong rescaling shows in the checks.
    That raises happen shows in the bits: the rescaled sums round differently from the default limit's."""
    case = _Case(mesh_device, sp_axis, tp_axis, mode, rows, kind, seed=0)
    record = {"mode": mode, "rows": rows, "kind": kind, "low_growth_limit": LOW_GROWTH_LIMIT}
    weights, problems = {}, []
    for name, limit in (("default", GROWTH_LIMIT), ("low", LOW_GROWTH_LIMIT)):
        score = BlockCellScore(
            mesh_device=mesh_device,
            sp_axis=sp_axis,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            rows=rows,
            mode=mode,
            math_fidelity=fidelity,
            growth_limit=limit,
            exact_matmuls=exact,
        )
        score.update(case.full, traced=False)
        weights[name] = case.to_host(score(case.q, case.k))
        record[name] = case.compare(weights[name], 0, 1.0)
        problems += _violations(record[name], f"{name} growth limit", 1.0)
    record["changed_fraction"] = float((weights["low"] != weights["default"]).double().mean())
    logger.info(f"RESULT-RAISE {json.dumps(record)}")
    assert not problems, problems
    assert record["changed_fraction"] > 0, "the low growth limit changed no bit: no reference was raised"


@RING_4X8
@pytest.mark.parametrize("mode", [SUBBLOCK, DBA])
def test_refusals(mesh_device, sp_axis, tp_axis, mode, expect_error, reset_seeds):
    """What the layer refuses instead of returning wrong weights.

    A growth limit beyond MAX_GROWTH_LIMIT (or not positive, or NaN) raises at construction: with a limit of 100 nats
    an exponential passed exp(88.7), the end of fp32, before any reference was raised, and the weights came back inf
    (10,752 entries on one test input). The largest limit that is taken still meets checks 1 to 4.

    Reduced Q or K that are not bf16 tiles of the expected shape in interleaved DRAM raise at the call: the reader
    fetches 2048 B bf16 tile pages, so a bf8 K used to be read as other bytes (millions of non-finite weights)."""
    rows = 512

    def build(**kwargs) -> BlockCellScore:
        return BlockCellScore(
            mesh_device=mesh_device, sp_axis=sp_axis, num_heads=HEADS, head_dim=HEAD_DIM, rows=rows, mode=mode, **kwargs
        )

    for limit in (100.0, 88.0, MAX_GROWTH_LIMIT * (1 + 1e-6), 0.0, -1.0, math.inf, math.nan):
        with expect_error(ValueError, "growth_limit must be in"):
            build(growth_limit=limit)
    assert 0.0 < GROWTH_LIMIT < MAX_GROWTH_LIMIT < math.log(torch.finfo(torch.float32).max)

    case = _Case(mesh_device, sp_axis, tp_axis, mode, rows, "peaky", seed=0)
    score = build(growth_limit=MAX_GROWTH_LIMIT)
    score.update(case.full, traced=False)
    ref = case.reference
    k_host = ref.k_red.reshape(case.tp, HEADS, case.shards * ref.pc_pad, -1).float()

    def other(x: torch.Tensor, **spec) -> ttnn.Tensor:
        axes = [tp_axis, None, None, None]
        return from_torch(x, device=mesh_device, mesh_axes=axes, **{"dtype": ttnn.bfloat16, **spec})

    others = {
        "bfloat8_b": other(k_host, dtype=ttnn.bfloat8_b),
        "row-major": other(k_host, layout=ttnn.ROW_MAJOR_LAYOUT),
        "another shape": other(k_host[:, :, : (case.shards - 1) * ref.pc_pad]),
    }
    for label, wrong in others.items():
        with expect_error(ValueError, "reduced k must be a bf16 tile-layout tensor"):
            score(case.q, wrong)
        with expect_error(ValueError, "reduced q must be a bf16 tile-layout tensor"):
            score(wrong, case.k)
        logger.info(f"[{mode}] reduced K and Q as {label} refused")

    record = {"mode": mode, "rows": rows, "growth_limit": MAX_GROWTH_LIMIT}
    record["full"] = case.compare(case.to_host(score(case.q, case.k)), 0, 1.0)
    logger.info(f"RESULT-REFUSALS {json.dumps(record)}")
    problems = _violations(record["full"], "the largest growth limit", 1.0)
    assert not problems, problems
