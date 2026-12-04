# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""BlockSelect (models/tt_dit/layers/block_select.py) on device vs the selection rules evaluated on host.

Block weights W are made on host: from the CPU reference's scoring (`dba` at 128-token blocks, `subblock` at 64) on
Q / K that share topics, and by hand (flat rows, ties at the threshold, one dominant block, rows that need every
block, zeros, weights below fp32's normal range). The device mask is checked against the rule on the same fp32 W:

* top-k: equal, bit for bit.
* top-p: equal, bit for bit, to the rule with the sums accumulated in fp32 in descending order (the device's order).
  Against the same rule with exact sums a row may differ only when a running sum is within n * 2**-23 of its target
  (n real blocks, relative): the reach of fp32 rounding in the running sum and in the target.

`test_quick` sweeps tau and k on small shapes with in-place request changes, also on a narrower sort,
`test_production` runs the production rows, `test_traced_replay` checks a captured trace against eager calls across
in-place changes of tau, k and the real block counts with no new program cache entry, `test_units_per_core` gives
every core several units, `test_earlier_capture` replays a trace captured before the first request was written,
`test_weights_layout` gives the op row-major weights, and `test_timing` (opt-in, BLOCK_SELECT_TIMING=<jsonl path>)
times the program alone.

Run (Galaxy): pytest models/tt_dit/tests/models/minimax_h3/test_block_select.py -k 4x8 -s --tb=short --timeout=1800
"""

from __future__ import annotations

import dataclasses
import json
import os
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn

from ....layers.block_scoring_reference import (
    DBA,
    SUBBLOCK,
    block_scores,
    expand_block_mask,
    scaled_cell_scores,
    select_top_k,
    select_top_p,
)
from ....layers.block_select import TOP_K, TOP_P, BlockSelect, SelectRequest
from ....utils.tensor import from_torch
from .common import _BH_ONLY, _ring_8k

RING_4X8 = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "device_params"),
    [
        pytest.param((4, 8), 1, 0, {**_ring_8k, "trace_region_size": 50_000_000}, id="4x8sp1tp0_ring", marks=_BH_ONLY),
    ],
    indirect=["mesh_device", "device_params"],
)

HEADS = 14
HEAD_DIM = 128
CELL = 16
TOPICS = 16
TAUS = (0.5, 0.9, 0.99, 1.0)
# fp32 below this compares as zero on device.
FP32_MIN_NORMAL = 2.0**-126
# Per real block: relative distance of a running sum to its target below which exact and fp32 sums may select
# differently.
BAND_PER_BLOCK = 2.0**-23
SCORING = {128: DBA, 64: SUBBLOCK}
# The weight of the shared topics in Q / K, first to last head: kept fractions at tau 0.9 from about 0.4 to 0.07.
GAIN = (0.6, 0.9)
TOPIC_SPAN = 128
TIMING_ENV = "BLOCK_SELECT_TIMING"


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


@dataclasses.dataclass(frozen=True)
class _Geometry:
    rows: int
    block: int
    sp: int
    tp: int
    heads: int = HEADS

    @property
    def factor(self) -> int:
        return self.block // 64

    @property
    def nb(self) -> int:
        return -(-self.rows // self.block)

    @property
    def nb_pad(self) -> int:
        return _round_up(self.nb, 32)

    @property
    def nb64(self) -> int:
        return -(-self.rows // 64)

    @property
    def nb_pad64(self) -> int:
        return _round_up(self.nb64, 32)

    def full_request(self, **rule) -> SelectRequest:
        return SelectRequest(key_blocks=(self.nb64,) * self.sp, **rule)

    def real_blocks(self, blocks64) -> list[int]:
        """Real W blocks per shard for the real 64-token blocks per shard."""
        return [-(-n // self.factor) for n in blocks64]

    def real_columns(self, request: SelectRequest) -> torch.Tensor:
        """Bool [S * nb_pad]: the real W columns."""
        real = torch.zeros(self.sp, self.nb_pad, dtype=torch.bool)
        for s, n in enumerate(self.real_blocks(request.key_blocks)):
            real[s, :n] = True
        return real.reshape(-1)

    def query_blocks(self, request: SelectRequest) -> tuple[int, ...]:
        return request.key_blocks if request.query_blocks is None else request.query_blocks


# ----------------------------------------------------------------------------- weights on host


def _structured_qk(heads: int, shard_rows: list[int], rows_pad: int, seed: int):
    """Q / K [heads, S * rows_pad, D], bf16-representable: every TOPIC_SPAN tokens share one of TOPICS directions,
    weighted per head, so block weights concentrate on the blocks of the same topic. Rows past a shard's real rows
    are zero."""
    g = torch.Generator().manual_seed(seed)
    n = len(shard_rows) * rows_pad
    topics = torch.randn(TOPICS, HEAD_DIM, generator=g)
    span_topic = torch.randint(0, TOPICS, (n // TOPIC_SPAN,), generator=g).repeat_interleave(TOPIC_SPAN)
    gain = torch.linspace(*GAIN, heads)[:, None, None]
    base = gain * topics[span_topic][None]
    real = (torch.arange(n) % rows_pad) < torch.tensor(shard_rows).repeat_interleave(rows_pad)
    q, k = (((base + torch.randn(heads, n, HEAD_DIM, generator=g)) * real[None, :, None]) for _ in range(2))
    return q.bfloat16().float(), k.bfloat16().float(), real


def _reference_weights(geo: _Geometry, seed: int) -> torch.Tensor:
    """W [S, TP * heads, nb_pad, S * nb_pad] fp32 from the CPU reference's block scores of the block size's scoring
    mode, in the device layout. Every shard holds `rows` real rows of round_up(rows, block); the cells of the other
    rows are left out of the softmax (dba) and of the log-sum-exp (subblock). A subblock row is exp(score - row max).
    The TP replicas of a head differ by a power of two per row, which no rule depends on."""
    mode, S, B = SCORING[geo.block], geo.sp, geo.block
    rows_pad = _round_up(geo.rows, B)
    H = geo.heads
    q, k, real = _structured_qk(H, [geo.rows] * S, rows_pad, seed)
    if rows_pad == geo.rows:
        scores = block_scores(q, k, mode, B, CELL, torch.float32)
        weights = scores if mode == DBA else torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    else:
        cell_real = real[::CELL]
        cells = scaled_cell_scores(q, k, mode, CELL, torch.float32).masked_fill(~cell_real, -torch.inf)
        per_block = B // CELL
        blocks = cells.shape[1] // per_block
        if mode == DBA:
            probs = torch.softmax(cells, dim=-1) * cell_real[:, None]
            weights = probs.reshape(H, blocks, per_block, blocks, per_block).sum(dim=(2, 4))
        else:
            cells = cells.masked_fill(~cell_real[:, None], -torch.inf)
            scores = torch.logsumexp(cells.reshape(H, blocks, per_block, blocks, per_block), dim=(2, 4))
            weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    nbr = rows_pad // B
    w = weights.float().reshape(H, S, nbr, S, nbr).permute(1, 0, 2, 3, 4)
    out = torch.zeros(S, H, geo.nb_pad, S, geo.nb_pad)
    out[:, :, :nbr, :, :nbr] = w
    out = out.reshape(S, 1, H, geo.nb_pad, S * geo.nb_pad).repeat(1, geo.tp, 1, 1, 1)
    g = torch.Generator().manual_seed(seed + 1)
    scale = torch.randint(-12, 13, (S, geo.tp, H, geo.nb_pad, 1), generator=g).float()
    return (out * torch.exp2(scale)).reshape(S, geo.tp * H, geo.nb_pad, S * geo.nb_pad)


def _handmade_rows(n: int, rows: int, g: torch.Generator) -> torch.Tensor:
    """[rows, n] weights, row r of pattern r % 10, every row in its own column order."""
    ramp = (n - torch.arange(n)) / n
    ties = torch.zeros(n)
    ties[:4] = 4.0
    ties[4 : 4 + min(32, n - 4)] = 1.0
    dominant = torch.full((n,), 1e-6)
    dominant[0] = 1.0
    near_flat = torch.ones(n)
    near_flat[n // 2 :] = 1.0 - 2.0**-24
    half = (torch.arange(n) % 2 == 0).float()
    quarter = (torch.arange(n) % 4 == 1).float()
    patterns = torch.stack(
        [
            torch.full((n,), 0.37),  # flat: every block ties with the threshold
            ties,  # the target falls inside the 32 tied blocks
            dominant,
            ramp,  # distinct weights: tau = 1 needs every block
            torch.zeros(n),  # plus random weights on half the blocks, below
            torch.zeros(n),
            ramp * 1e-40,  # below fp32's normal range: compares as zero
            1e-41 * ramp * quarter,  # plus random weights on half the blocks, below
            ramp * 2.0**40,
            near_flat,
        ]
    )
    kind = torch.arange(rows) % len(patterns)
    random_half = torch.rand(rows, n, generator=g) * half * ((kind == 4) | (kind == 7))[:, None]
    order = torch.rand(rows, n, generator=g).argsort(dim=-1)
    return (patterns[kind] + random_half).gather(1, order)


def _handmade_weights(geo: _Geometry, request: SelectRequest, seed: int) -> torch.Tensor:
    """W [S, TP * heads, nb_pad, S * nb_pad] fp32: hand-made rows on the even heads, skewed random rows on the odd
    ones, zero outside the request's real rows and columns."""
    g = torch.Generator().manual_seed(seed)
    S, heads = geo.sp, geo.tp * geo.heads
    columns = geo.real_columns(request)
    n = int(columns.sum())
    w = torch.zeros(S, heads, geo.nb_pad, S * geo.nb_pad)
    for s, rows in enumerate(geo.real_blocks(geo.query_blocks(request))):
        block = torch.rand(heads, rows, n, generator=g) ** 4
        even = (heads + 1) // 2
        block[0::2] = _handmade_rows(n, even * rows, g).reshape(even, rows, n)
        w[s, :, :rows, columns] = block
    return w


def _restricted(w: torch.Tensor, geo: _Geometry, request: SelectRequest) -> torch.Tensor:
    """W with the rows and columns that are padding for `request` zeroed."""
    out = w * geo.real_columns(request)
    for s, rows in enumerate(geo.real_blocks(geo.query_blocks(request))):
        out[s, :, rows:] = 0
    return out


# ----------------------------------------------------------------------------- rules on host


def _top_p_fp32(w: torch.Tensor, tau: float, cap: int | None = None) -> torch.Tensor:
    """The top-p rule as the device evaluates it: running sums accumulated in fp32 in descending order, the target
    their last one times fp32 tau. `cap`: the sort holds the cap largest weights of the row (zeros past its real
    blocks); the row total is then the fp32 sum in column order, and a row that does not reach its target in the
    sort takes the last sorted weight as threshold."""
    ordered = w.sort(dim=-1, descending=True).values.numpy()
    total = None
    if cap is not None:
        extra = np.zeros((*ordered.shape[:-1], max(cap - ordered.shape[-1], 0)), dtype=np.float32)
        ordered = np.concatenate([ordered[..., :cap], extra], axis=-1)
        total = np.cumsum(w.numpy(), axis=-1, dtype=np.float32)[..., -1:]
    running = np.cumsum(ordered, axis=-1, dtype=np.float32)
    target = (running[..., -1:] if total is None else total) * np.float32(tau)
    count = np.minimum((running < target).sum(axis=-1) + 1, ordered.shape[-1])
    return w >= torch.from_numpy(np.take_along_axis(ordered, count[..., None] - 1, axis=-1))


def _top_p_exact(w: torch.Tensor, kept: torch.Tensor, tau: float) -> dict:
    """The device rows against the top-p rule with exact (fp64) sums: `rule` its mask, `banded` the rows whose
    threshold changes within the band around the target, `in_band` the rows whose device threshold lies in that
    range, `needed` per row the relative distance to the target that explains the device's threshold (0 when it is
    the rule's)."""
    tau = float(np.float32(tau))
    w64 = w.double()
    n = w.shape[-1]
    band = n * BAND_PER_BLOCK
    ordered = w64.sort(dim=-1, descending=True).values
    running = ordered.cumsum(dim=-1)
    target = tau * running[..., -1:]
    _, count = select_top_p(w64, tau)
    rule = w64 >= ordered.gather(-1, count[..., None] - 1)
    first = ((running < target * (1 - band)).sum(dim=-1) + 1).clamp(max=n)
    last = ((running < target * (1 + band)).sum(dim=-1) + 1).clamp(max=n)
    high, low = (ordered.gather(-1, c[..., None] - 1)[..., 0] for c in (first, last))
    # The device threshold is its smallest kept weight; it sits at sorted positions [i1, i2].
    thr = torch.where(kept, w64, torch.inf).amin(dim=-1)
    i1, i2 = (ordered > thr[..., None]).sum(dim=-1), (ordered >= thr[..., None]).sum(dim=-1) - 1
    safe = target[..., 0].clamp(min=FP32_MIN_NORMAL)
    late = 1 - running.gather(-1, i2[..., None])[..., 0] / safe
    early = running.gather(-1, (i1 - 1).clamp(min=0)[..., None])[..., 0] / safe - 1
    needed = torch.maximum(late, torch.where(i1 > 0, early, -torch.inf)).clamp(min=0)
    return {
        "rule": rule,
        "banded": high != low,
        "in_band": (thr <= high) & (thr >= low) & (kept == (w64 >= thr[..., None])).all(dim=-1),
        "needed": torch.where((kept == rule).all(dim=-1), 0.0, needed),
    }


# ----------------------------------------------------------------------------- device


class _Runner:
    """One geometry on the mesh: uploads, readbacks and the checks of a device mask."""

    def __init__(self, mesh_device, sp_axis: int, tp_axis: int, rows: int, block: int, heads: int = HEADS) -> None:
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        shape = tuple(mesh_device.shape)
        self.geo = _Geometry(rows, block, shape[sp_axis], shape[tp_axis], heads)

    def select(self, mode: str, k_max: int | None = None) -> BlockSelect:
        return BlockSelect(
            mesh_device=self.mesh_device,
            sp_axis=self.sp_axis,
            num_heads=self.geo.heads,
            rows=self.geo.rows,
            block_size=self.geo.block,
            mode=mode,
            k_max=k_max,
        )

    def upload(self, w: torch.Tensor) -> ttnn.Tensor:
        """[S, TP * heads, nb_pad, S * nb_pad] -> per device [1, heads, nb_pad, S * nb_pad]."""
        axes = [self.sp_axis, self.tp_axis, None, None]
        return from_torch(w, device=self.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_axes=axes)

    def to_host(self, mask: ttnn.Tensor) -> torch.Tensor:
        """Per-device [1, heads, ...] -> [S, TP * heads, ...]."""
        dims = [None, None]
        dims[self.sp_axis], dims[self.tp_axis] = 0, 1
        composer = ttnn.ConcatMesh2dToTensor(self.mesh_device, dims=dims, mesh_shape=tuple(self.mesh_device.shape))
        return ttnn.to_torch(mask, mesh_composer=composer).long()

    def run(self, select: BlockSelect, weights: ttnn.Tensor) -> torch.Tensor:
        mask = select(weights)
        out = self.to_host(mask)
        ttnn.deallocate(mask)
        return out

    def selected(self, mask: torch.Tensor, request: SelectRequest, label: str) -> torch.Tensor:
        """The device's selection on W blocks, [S, heads, nb_pad64 / F, S * nb_pad64 / F] bool, after the checks that
        do not depend on the rule: 0 / 1 entries, zero padding, every real row keeps a block, and a 128-token
        selection written as its 2 x 2 blocks of 64 limited to the real ones."""
        geo = self.geo
        S, F, nbp = geo.sp, geo.factor, geo.nb_pad64
        assert tuple(mask.shape) == (S, geo.tp * geo.heads, nbp, S * nbp), mask.shape
        assert set(mask.unique().tolist()) <= {0, 1}, mask.unique()
        kept = mask != 0
        real_col = (torch.arange(nbp)[None] < torch.tensor(request.key_blocks)[:, None]).reshape(-1)
        real_row = torch.arange(nbp)[None] < torch.tensor(geo.query_blocks(request))[:, None]
        real = real_row[:, None, :, None] & real_col
        assert not bool(kept[~real.expand_as(kept)].any()), f"{label}: a padding row or column is not zero"
        if bool(real_col.any()):
            assert bool(
                kept.any(dim=-1)[real_row[:, None].expand(-1, kept.shape[1], -1)].all()
            ), f"{label}: a real row keeps no block"
        heads, wide = kept.shape[1], nbp // F
        selected = kept.reshape(S, heads, wide, F, S, wide, F)[:, :, :, 0, :, :, 0].reshape(S, heads, wide, S * wide)
        assert torch.equal(expand_block_mask(selected, F) & real, kept), f"{label}: not the 2 x 2 expansion"
        return selected

    def check(self, mask: torch.Tensor, w: torch.Tensor, request: SelectRequest, label: str, cap=None) -> dict:
        """The device mask against the rule of `request` on `w` (`cap`: the positions a narrower top-p sort holds);
        returns the counts it logs."""
        geo = self.geo
        selected = self.selected(mask, request, label)
        wide = selected.shape[-1] // geo.sp
        columns = geo.real_columns(request)
        dev_columns = (torch.arange(wide)[None] < torch.tensor(geo.real_blocks(request.key_blocks))[:, None]).flatten()
        stats = {"rows": 0, "kept": 0, "blocks": 0, "tiny": 0, "differ_rows": 0, "differ_bits": 0, "banded": 0}
        stats["needed"] = 0.0
        for s, rows in enumerate(geo.real_blocks(geo.query_blocks(request))):
            raw = w[s, :, :rows][..., columns]
            kept = selected[s, :, :rows][..., dev_columns]
            if raw.numel() == 0:
                continue
            ws = torch.where(raw < FP32_MIN_NORMAL, torch.zeros_like(raw), raw)
            stats["tiny"] += int(((raw > 0) & (raw < FP32_MIN_NORMAL)).sum())
            stats["rows"] += kept.shape[0] * kept.shape[1]
            stats["kept"] += int(kept.sum())
            stats["blocks"] += kept.numel()
            if request.k is not None:
                expected, _ = select_top_k(ws, request.k)
                assert torch.equal(kept, expected), f"{label}: shard {s}: the mask is not the top-k rule's"
                continue
            assert torch.equal(
                kept, _top_p_fp32(ws, request.tau, cap)
            ), f"{label}: shard {s}: the mask is not the top-p rule's with fp32 sums"
            exact = _top_p_exact(ws, kept, request.tau)
            differ = kept != exact["rule"]
            stats["differ_rows"] += int(differ.any(dim=-1).sum())
            stats["differ_bits"] += int(differ.sum())
            if cap is None:
                assert bool(exact["in_band"].all()), f"{label}: shard {s}: differs from exact sums outside the band"
                stats["banded"] += int(exact["banded"].sum())
                stats["needed"] = max(stats["needed"], float(exact["needed"].max()))
        rule = f"k={request.k}" if request.k is not None else f"tau={request.tau}"
        text = (
            f"{label} {rule}: {stats['rows']} real rows, kept fraction {stats['kept'] / max(stats['blocks'], 1):.4f}, "
            f"{stats['tiny']} weights below the normal range"
        )
        if request.k is None:
            text += f"; vs exact sums {stats['differ_rows']} rows / {stats['differ_bits']} bits differ"
            if cap is None:
                text += f", {stats['banded']} rows in the band, largest distance to the target {stats['needed']:.3e}"
            else:
                text += f" (sort {cap} wide)"
        logger.info(text)
        return stats


def _short_request(geo: _Geometry) -> SelectRequest:
    """Fewer real blocks than the shape holds: odd counts (half a 128-token block), an empty shard, a shard that
    ends in the middle of a tile, and query counts that differ from the key counts."""
    n = geo.nb64
    key = [n, n - 1, max(n - 5, 1), 0, n // 2 + 1, n, 33 if n > 33 else 1, n - 2]
    query = [n - 1, n, 3, 2, 0, n // 2, n, 1]
    return SelectRequest(key_blocks=tuple(key[: geo.sp]), query_blocks=tuple(query[: geo.sp]))


QUICK = [pytest.param(512, id="r512"), pytest.param(1184, id="r1184")]
PRODUCTION = [
    pytest.param(4736, id="r4736"),
    pytest.param(9216, id="r9216"),
    pytest.param(13696, id="r13696"),
    pytest.param(9184, id="r9184"),
    pytest.param(13664, id="r13664"),
]
BLOCKS = [pytest.param(64, id="b64"), pytest.param(128, id="b128")]


@RING_4X8
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("rows", QUICK)
def test_quick(mesh_device, sp_axis, tp_axis, rows, block, reset_seeds):
    """Every tau and k on reference and hand-made weights, each request written in place over the previous one; the
    same on a sort a quarter of the blocks wide."""
    runner = _Runner(mesh_device, sp_axis, tp_axis, rows, block)
    geo = runner.geo
    full, short = geo.full_request(), _short_request(geo)
    narrow = geo.sp * geo.nb // 4
    top_p, top_k = runner.select(TOP_P), runner.select(TOP_K)
    narrow_p, narrow_k = runner.select(TOP_P, narrow), runner.select(TOP_K, narrow)
    cap = narrow_p.kt * 32 if narrow_p.capped else None
    for name, w in (("reference", _reference_weights(geo, seed=0)), ("handmade", _handmade_weights(geo, full, 1))):
        cases = [(full, w), (short, _restricted(w, geo, short))]
        if name == "handmade":
            cases[1] = (short, _handmade_weights(geo, short, seed=2))
        for kind, (request, weights) in zip(("full", "short"), cases):
            device_weights = runner.upload(weights)
            label = f"rows {rows} block {block} {name} {kind}"
            for tau in TAUS:
                rule = dataclasses.replace(request, tau=tau)
                top_p.update(rule)
                runner.check(runner.run(top_p, device_weights), weights, rule, label)
                narrow_p.update(rule)
                runner.check(runner.run(narrow_p, device_weights), weights, rule, label, cap=cap)
            n = sum(geo.real_blocks(request.key_blocks))
            for k in (1, max(1, n // 10), n):
                rule = dataclasses.replace(request, k=k)
                top_k.update(rule)
                runner.check(runner.run(top_k, device_weights), weights, rule, label)
            for k in (1, min(narrow, n)):
                rule = dataclasses.replace(request, k=k)
                narrow_k.update(rule)
                runner.check(runner.run(narrow_k, device_weights), weights, rule, f"{label} sort {narrow} wide")
            ttnn.deallocate(device_weights)


@RING_4X8
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("rows", PRODUCTION)
def test_production(mesh_device, sp_axis, tp_axis, rows, block, reset_seeds):
    """The production rows: reference weights at tau 0.9 and at k = 10 % on a sort that wide, hand-made weights at
    tau 1 and 0.5 and k = all, and a shorter request written in place."""
    runner = _Runner(mesh_device, sp_axis, tp_axis, rows, block)
    geo = runner.geo
    full, short = geo.full_request(), _short_request(geo)
    n = geo.sp * geo.nb
    top_p, top_k, top_tenth = runner.select(TOP_P), runner.select(TOP_K), runner.select(TOP_K, n // 10)
    label = f"rows {rows} block {block}"

    def go(select, weights, device_weights, rule, name):
        select.update(rule)
        return runner.check(runner.run(select, device_weights), weights, rule, f"{label} {name}")

    weights = _reference_weights(geo, seed=0)
    device_weights = runner.upload(weights)
    stats = go(top_p, weights, device_weights, dataclasses.replace(full, tau=0.9), "reference")
    logger.info(f"{label}: reference kept fraction at tau 0.9: {stats['kept'] / stats['blocks']:.4f}")
    go(top_tenth, weights, device_weights, dataclasses.replace(full, k=n // 10), "reference")
    ttnn.deallocate(device_weights)

    weights = _handmade_weights(geo, full, seed=1)
    device_weights = runner.upload(weights)
    for tau in (1.0, 0.5):
        go(top_p, weights, device_weights, dataclasses.replace(full, tau=tau), "handmade")
    go(top_k, weights, device_weights, dataclasses.replace(full, k=n), "handmade")
    ttnn.deallocate(device_weights)

    weights = _handmade_weights(geo, short, seed=2)
    device_weights = runner.upload(weights)
    go(top_p, weights, device_weights, dataclasses.replace(short, tau=0.9), "handmade short")
    k = sum(geo.real_blocks(short.key_blocks)) // 3
    go(top_k, weights, device_weights, dataclasses.replace(short, k=k), "handmade short")
    ttnn.deallocate(device_weights)


@RING_4X8
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("rows", [QUICK[1], PRODUCTION[0]])
def test_units_per_core(mesh_device, sp_axis, tp_axis, rows, block, reset_seeds):
    """Enough heads for three (head, W tile row) units per two cores: cores run units one after the other."""
    grid = mesh_device.compute_with_storage_grid_size()
    tiles = _Geometry(rows, block, 1, 1).nb_pad // 32
    heads = -(-3 * grid.x * grid.y // (2 * tiles))
    runner = _Runner(mesh_device, sp_axis, tp_axis, rows, block, heads)
    geo = runner.geo
    short = _short_request(geo)
    weights = _handmade_weights(geo, short, seed=4)
    device_weights = runner.upload(weights)
    label = f"rows {rows} block {block} heads {heads}"
    top_p, top_k = runner.select(TOP_P), runner.select(TOP_K)
    for tau in (0.9, 1.0):
        rule = dataclasses.replace(short, tau=tau)
        top_p.update(rule)
        runner.check(runner.run(top_p, device_weights), weights, rule, label)
    rule = dataclasses.replace(short, k=sum(geo.real_blocks(short.key_blocks)) // 10)
    top_k.update(rule)
    runner.check(runner.run(top_k, device_weights), weights, rule, label)
    ttnn.deallocate(device_weights)


@RING_4X8
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("rows", [QUICK[1], PRODUCTION[0]])
def test_traced_replay(mesh_device, sp_axis, tp_axis, rows, block, reset_seeds):
    """A second eager call and replays of one captured call reproduce the first call bit for bit; tau, k and the
    real block counts changed in place are honoured by the same trace, with no new program cache entry."""
    runner = _Runner(mesh_device, sp_axis, tp_axis, rows, block)
    geo = runner.geo
    full, short = geo.full_request(), _short_request(geo)
    weights = _restricted(_reference_weights(geo, seed=3), geo, short)
    device_weights = runner.upload(weights)
    n_short = sum(geo.real_blocks(short.key_blocks))
    rules = {
        TOP_P: [dataclasses.replace(full, tau=0.9), dataclasses.replace(full, tau=0.6)],
        TOP_K: [dataclasses.replace(full, k=max(1, n_short // 10)), dataclasses.replace(full, k=max(2, n_short // 4))],
    }
    for mode, (first, second) in rules.items():
        third = dataclasses.replace(short, tau=second.tau, k=second.k)
        label = f"rows {rows} block {block} {mode}"
        # A fresh instance per request gives the masks an in-place update must reproduce.
        expected = []
        for rule in (first, second, third):
            fresh = runner.select(mode)
            fresh.update(rule)
            expected.append(runner.run(fresh, device_weights))
            runner.check(expected[-1], weights, rule, f"{label} eager")
        assert not torch.equal(expected[0], expected[1]) and not torch.equal(expected[1], expected[2]), label

        select = runner.select(mode)
        select.update(first)
        assert torch.equal(runner.run(select, device_weights), expected[0]), f"{label}: first eager call"
        assert torch.equal(runner.run(select, device_weights), expected[0]), f"{label}: second eager call"
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        mask = select(device_weights)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        entries = mesh_device.num_program_cache_entries()
        for i, (rule, want) in enumerate(zip((first, second, third, first), (*expected, expected[0]))):
            select.update(rule)
            for replay in range(3):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
                assert torch.equal(runner.to_host(mask), want), f"{label}: request {i}, replay {replay}"
        assert mesh_device.num_program_cache_entries() == entries, f"{label}: an in-place change added a program"
        logger.info(f"{label}: 12 replays over 4 in-place requests match eager; program cache entries {entries}")
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(mask)
    ttnn.deallocate(device_weights)


@RING_4X8
def test_earlier_capture(mesh_device, sp_axis, tp_axis, reset_seeds):
    """The request and selector buffers exist from construction: the replay of a trace captured before the first
    update() writes to its capture-time addresses and must leave them, and so the next mask, as they are."""
    runner = _Runner(mesh_device, sp_axis, tp_axis, 1184, 64)
    geo = runner.geo
    request = geo.full_request(tau=0.9)
    weights = _reference_weights(geo, seed=0)
    device_weights = runner.upload(weights)
    select = runner.select(TOP_P)
    x = from_torch(torch.randn(1, 1, 64, 64), device=mesh_device)
    ttnn.deallocate(ttnn.add(ttnn.multiply(x, x), x))
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    y = ttnn.add(ttnn.multiply(x, x), x)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    select.update(request)
    first = runner.run(select, device_weights)
    runner.check(first, weights, request, "before the replay")
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    assert torch.equal(runner.run(select, device_weights), first), "the replay of an earlier capture changed the mask"
    ttnn.release_trace(mesh_device, trace_id)
    for t in (x, y, device_weights):
        ttnn.deallocate(t)


@RING_4X8
def test_weights_layout(mesh_device, sp_axis, tp_axis, expect_error, reset_seeds):
    """Row-major weights are refused: the reader fetches tile pages, so it would read their rows as tiles."""
    runner = _Runner(mesh_device, sp_axis, tp_axis, 512, 64)
    geo = runner.geo
    select = runner.select(TOP_P)
    select.update(geo.full_request(tau=0.9))
    weights = from_torch(
        _reference_weights(geo, seed=0),
        device=mesh_device,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_axes=[sp_axis, tp_axis, None, None],
    )
    with expect_error(ValueError, "tile-layout"):
        select(weights)
    ttnn.deallocate(weights)


@RING_4X8
@pytest.mark.skipif(not os.environ.get(TIMING_ENV), reason=f"set {TIMING_ENV}=<jsonl path> to time the program")
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("rows", PRODUCTION[:3])
def test_timing(mesh_device, sp_axis, tp_axis, rows, block, reset_seeds):
    """The selection program alone: one captured call, 2 warm-up replays, then 10 replays each followed by a device
    synchronize; the median. Top-k at 10 %, top-p at every sort width down to an eighth of the blocks."""
    runner = _Runner(mesh_device, sp_axis, tp_axis, rows, block)
    geo = runner.geo
    full = geo.full_request()
    n = geo.sp * geo.nb
    reference = _reference_weights(geo, seed=0)
    flat = _restricted(torch.ones_like(reference), geo, full)
    inputs = {"reference": runner.upload(reference), "flat": runner.upload(flat)}
    runs = [("top_k 10 %", TOP_K, n // 10, dataclasses.replace(full, k=n // 10), "reference")]
    runs += [("top_p 0.9 exact", TOP_P, None, dataclasses.replace(full, tau=0.9), "reference")]
    runs += [("top_p 0.9 exact", TOP_P, None, dataclasses.replace(full, tau=0.9), "flat")]
    runs += [
        (f"top_p 0.9 width 1/{d}", TOP_P, n // d, dataclasses.replace(full, tau=0.9), "reference") for d in (2, 4, 8)
    ]
    for name, mode, k_max, rule, source in runs:
        select = runner.select(mode, k_max)
        select.update(rule)
        ttnn.deallocate(select(inputs[source]))
        ttnn.synchronize_device(mesh_device)
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        mask = select(inputs[source])
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        times = []
        for i in range(12):
            start = time.perf_counter()
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            if i >= 2:
                times.append((time.perf_counter() - start) * 1e3)
        kept = float((runner.to_host(mask) != 0).sum()) / (geo.tp * geo.heads * (geo.sp * geo.nb64) ** 2)
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(mask)
        record = {
            "rows": rows,
            "block": block,
            "run": name,
            "weights": source,
            "sorted_tiles": select.kt,
            "ms_median": float(np.median(times)),
            "ms_min": min(times),
            "ms_max": max(times),
            "kept_fraction": kept,
        }
        logger.info(f"timing {json.dumps(record)}")
        with open(os.environ[TIMING_ENV], "a") as f:
            f.write(json.dumps(record) + "\n")
    for t in inputs.values():
        ttnn.deallocate(t)
