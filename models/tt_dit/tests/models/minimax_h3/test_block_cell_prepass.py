# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""BlockCellPrepass (models/tt_dit/layers/block_cell_prepass.py) feeding `ttnn.transformer.sparse_ring_sdpa`, on a 4x8
Blackhole Galaxy, against the CPU reference of block scoring (models/tt_dit/layers/block_scoring_reference.py).

Seeded Q, K, V ``[56, 8 * rows, 128]`` (bf16 values): in the `peaky` kind runs of 128 tokens share one of 8 directions
in Q and K, so a query block's weight sits on the blocks of its direction; `flat` is unit noise, whose weights are
nearly equal; in `segments` runs of 24 to 232 tokens, tied to no cell or block, share one of 12 directions, with a
scale per head. Every device holds 14 heads of one shard of ``rows`` tokens.

`test_prepass`, per scoring mode, selection rule, rows per device and input kind:
  1. the device mask against the reference's mask from the same Q and K, on the full request: the share of differing
     bits, and how far the differing blocks sit from the selection boundary (`_compare`);
  2. the kept fraction, and the kept blocks per query block;
  3. the attention output with the device mask against float64 block-sparse attention with that mask, and both
     against float64 dense attention; the same op with every real block kept against float64 dense attention is its
     own accuracy on these inputs (bf16 arithmetic: about 0.9992 on the peaky kinds, 0.9997 on `flat`), and with the
     device mask it may not be less accurate than that by more than KEEP_ALL_MARGIN;
  4. one captured call (pre-pass and attention), replayed 12 times back to back and 12 times with a device sync each,
     reproduces the eager call's mask and output on every device; a shorter request (the last shard cut, its last
     block and cell ragged) and another tau or keep ratio written in place are honoured by the same capture with no
     new program, and writing the first request back restores the first result;
  5. every real query block keeps a block, and the mask is zero outside the real blocks.
The reference: `block_scores` and `select_blocks`, the two halves of `block_mask_prepass`, and `expand_block_mask`,
where the shards are whole blocks and every token is real; elsewhere `_masked_scores`, the same steps with the cells
that hold no real token left out (equal to `block_scores` where both apply: `test_reference_agrees`, CPU only).
Every number is logged as one `RESULT {json}` line.

`test_rejected_update`: a request the pre-pass refuses writes nothing, so the next call returns the mask and the
block counts of the last accepted request on every device.
`test_other_inputs_refused`: Q or K that are not bf16 tiles of the shard's shape raise instead of being reduced.
`test_constructed_before_capture`: construction during a capture or while a captured trace is held is refused; a
pre-pass constructed before a capture is not changed by replays of it.

Run (Galaxy): pytest models/tt_dit/tests/models/minimax_h3/test_block_cell_prepass.py -k "4x8 and quick" -s --tb=short
(the other three by name: -k "test_rejected_update or test_other_inputs_refused or test_constructed_before_capture").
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

from ....layers.block_cell_prepass import SCORING, BlockCellPrepass, PrepassRequest, real_blocks, top_k_blocks
from ....layers.block_cell_score import CELL
from ....layers.block_scoring_reference import (
    DBA,
    SCORING_MODES,
    SUBBLOCK,
    block_mask_prepass,
    block_scores,
    block_sparse_attention,
    cell_scores,
    expand_block_mask,
    select_blocks,
)
from ....layers.block_select import MASK_BLOCK, TOP_K, TOP_P
from ....parallel.manager import CCLManager
from ....utils.tensor import from_torch
from .common import _BH_ONLY, _ring_8k

RING_4X8 = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "trace_region_size": 50_000_000},
            ttnn.Topology.Ring,
            id="4x8sp1tp0nl2_ring",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

HEADS = 14
HEAD_DIM = 128
TOPICS = 8
TOPIC_RUN = 128
GAIN = 0.72
# The `segments` kind: directions, the shortest and the longest run, the scale of Q and K (times 0.9 to 1.1 per head).
SEGMENT_TOPICS = 12
SEGMENT_RUN = (24, 232)
SEGMENT_GAIN = 0.75
# The two parameters of each rule: the first request's, and the one written in place later.
TAUS = (0.9, 0.6)
KEEP_RATIOS = (0.1, 0.2)
# The shorter request cuts this many tokens off the last shard: its last block has 45 or 13 real tokens (a cell of 13).
SHORT_BY = 83
K_CHUNK = 256
REPLAYS = 12
# Attention is checked on these heads: one per mesh row on every shard at the quick shapes, the first and the last on
# the first and the last shard at the production ones.
QUICK_REF_HEADS = (0, 20, 34, 55)
REF_HEADS = (0, 55)
REF_SHARDS = (0, 7)
QUICK_ROWS = (512, 1184)
# Bounds of check 1. The share of mask bits that differ, and where they may sit. top_k: a differing block scores
# within this many nats of the reference's k-th. top_p: no differing block whose decision holds under any change of
# every weight by a factor within 1 +- TOP_P_BAND.
MAX_MASK_DIFF_FRACTION = 5e-3
MAX_BOUNDARY_GAP_NATS = 1e-2
TOP_P_BAND = 4e-3
# Bounds of check 3. The op against its own definition on the device mask; and against its own accuracy: the PCC it
# may lose to its float64 reference with the device mask, beyond what it loses to float64 dense attention when it
# keeps every real block of the same inputs. The op accumulates in bf16 (it refuses fp32_dest_acc_en), which sets its
# PCC on these inputs whatever the mask (HiFi4 instead of HiFi2 does not raise it), so an absolute bound above that
# PCC cannot hold and one below it says little about the mask. With the device mask the op measured 5e-6 to 1.2e-4
# above its keep-all PCC at the quick shapes (the op's own tests allow the sparse op 5e-4 below the dense op:
# DENSE_FLOOR_MARGIN in tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py).
MIN_PCC_BLOCK_SPARSE = 0.998
KEEP_ALL_MARGIN = 2e-4


def _params(prefix: str, cases: tuple) -> list:
    return [pytest.param(*case, id=f"{prefix}-{'-'.join(str(x) for x in case)}") for case in cases]


QUICK = _params(
    "quick",
    (
        (DBA, TOP_P, 512, "peaky"),
        (DBA, TOP_P, 1184, "peaky"),
        (DBA, TOP_P, 1184, "flat"),
        (DBA, TOP_K, 1184, "peaky"),
        (SUBBLOCK, TOP_K, 512, "peaky"),
        (SUBBLOCK, TOP_K, 1184, "peaky"),
        (SUBBLOCK, TOP_K, 1184, "flat"),
        (SUBBLOCK, TOP_P, 1184, "peaky"),
        (DBA, TOP_P, 1184, "segments"),
        (SUBBLOCK, TOP_K, 1184, "segments"),
    ),
)
PRODUCTION = _params(
    "prod",
    (
        (DBA, TOP_P, 4736, "peaky"),
        (DBA, TOP_K, 4736, "peaky"),
        (DBA, TOP_P, 9216, "peaky"),
        (DBA, TOP_P, 13696, "peaky"),
        (SUBBLOCK, TOP_K, 4736, "peaky"),
        (SUBBLOCK, TOP_P, 4736, "peaky"),
        (SUBBLOCK, TOP_K, 9216, "peaky"),
        (SUBBLOCK, TOP_K, 13696, "peaky"),
        (SUBBLOCK, TOP_K, 9184, "peaky"),
        (SUBBLOCK, TOP_K, 13664, "peaky"),
    ),
)


# ----------------------------------------------------------------------------- inputs and reference on host


def _tokens(kind: str, heads: int, n: int, seed: int) -> list[torch.Tensor]:
    """Seeded Q, K, V ``[heads, n, D]`` as bf16 values. ``flat``: unit noise. ``peaky``: runs of TOPIC_RUN tokens share
    one of TOPICS directions in Q and K, scaled by GAIN. ``segments``: runs of SEGMENT_RUN[0] to SEGMENT_RUN[1] tokens
    share one of SEGMENT_TOPICS directions, scaled by SEGMENT_GAIN times a factor per head."""
    gen = torch.Generator().manual_seed(seed)

    def noise(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen)

    if kind == "flat":
        q, k = noise(heads, n, HEAD_DIM), noise(heads, n, HEAD_DIM)
    elif kind == "segments":
        topics = noise(SEGMENT_TOPICS, HEAD_DIM)
        runs = torch.randint(SEGMENT_RUN[0], SEGMENT_RUN[1] + 1, (n // SEGMENT_RUN[0] + 1,), generator=gen)
        topic = torch.randint(0, SEGMENT_TOPICS, runs.shape, generator=gen).repeat_interleave(runs)[:n]
        scale = SEGMENT_GAIN * (0.9 + 0.2 * torch.rand(heads, 1, 1, generator=gen))
        q = scale * (topics[topic] + 0.6 * noise(n, HEAD_DIM) + 0.4 * noise(heads, n, HEAD_DIM))
        k = scale * (topics[topic] + 0.6 * noise(n, HEAD_DIM) + 0.4 * noise(heads, n, HEAD_DIM))
    else:
        topics = noise(TOPICS, HEAD_DIM)
        topic = torch.randint(0, TOPICS, (n // TOPIC_RUN + 1,), generator=gen).repeat_interleave(TOPIC_RUN)[:n]
        q = GAIN * (topics[topic] + 0.7 * noise(n, HEAD_DIM) + 0.3 * noise(heads, n, HEAD_DIM))
        k = GAIN * (topics[topic] + 0.7 * noise(n, HEAD_DIM) + 0.3 * noise(heads, n, HEAD_DIM))
    return [x.bfloat16().float() for x in (q, k, noise(heads, n, HEAD_DIM))]


def _masked_scores(mode: str, q: torch.Tensor, k: torch.Tensor, tokens: tuple[int, ...], rows: int) -> torch.Tensor:
    """The reference's block scores ``[H, S * nb, S * nb]`` (float64) with every shard laid out as ``nb`` blocks and
    the cells without a real token left out: `dba` the weights (0 on blocks without a real cell), `subblock` the
    log-sum-exp scores (-inf there). A ragged cell is folded, or averaged, over its real tokens."""
    heads, _, dim = q.shape
    shards, (_, block) = len(tokens), SCORING[mode]
    g = block // CELL
    nb = -(-rows // block)
    span = nb * block
    real = torch.arange(span)[None] < torch.tensor(tokens)[:, None]
    cell_tokens = real.reshape(shards * nb * g, CELL).sum(-1)
    cell_real = cell_tokens > 0

    def padded(x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(heads, shards, span, dim)
        out[:, :, :rows] = x.reshape(heads, shards, rows, dim)
        return (out * real[None, :, :, None]).reshape(heads, shards * span, dim)

    spec = SCORING_MODES[mode]
    q_reduced, k_reduced = spec.reduce(padded(q), padded(k), CELL, torch.float64)
    if mode == SUBBLOCK:
        # The mean of a ragged cell's real tokens, from the mean over all 16 with the others zero.
        ragged = (CELL / cell_tokens.clamp(min=1)).double()[None, :, None]
        q_reduced, k_reduced = q_reduced * ragged, k_reduced * ragged
    scaled = cell_scores(q_reduced, k_reduced) / spec.divisor(CELL, dim)
    scaled = scaled.masked_fill(~cell_real, -math.inf)
    if mode == DBA:
        probs = torch.softmax(scaled, dim=-1) * cell_real[None, :, None]
        return probs.reshape(heads, shards * nb, g, shards * nb, g).sum(dim=(2, 4))
    scaled = scaled.masked_fill(~cell_real[None, :, None], -math.inf)
    return torch.logsumexp(scaled.reshape(heads, shards * nb, g, shards * nb, g), dim=(2, 4))


def _reference_scores(mode: str, q: torch.Tensor, k: torch.Tensor, tokens: tuple[int, ...], rows: int) -> torch.Tensor:
    """Block scores ``[H, S * nb, S * nb]`` of a request: `block_scores` where it applies, else `_masked_scores`;
    HEADS heads at a time."""
    block = SCORING[mode][1]
    literal = rows % block == 0 and all(t == rows for t in tokens)
    out = []
    for h in range(0, q.shape[0], HEADS):
        qh, kh = q[h : h + HEADS], k[h : h + HEADS]
        out.append(block_scores(qh, kh, mode, block, CELL) if literal else _masked_scores(mode, qh, kh, tokens, rows))
    return torch.cat(out)


_RULE_KEY = {TOP_P: "tau", TOP_K: "top_k"}


def _rule_value(mode: str, rule: str, tokens: tuple[int, ...], parameter: float) -> float | int:
    """tau, or the top-k ``k`` of a keep ratio."""
    return parameter if rule == TOP_P else top_k_blocks(parameter, real_blocks(tokens, SCORING[mode][1]))


def _reference_selection(
    mode: str, rule: str, scores: torch.Tensor, tokens: tuple[int, ...], rows: int, parameter: float
) -> dict:
    """The reference's selection over the real blocks. ``kept`` and ``weights`` ``[H, n, n]`` on the real scored
    blocks (subblock weights: exp(score - row max)), ``real`` their positions in ``S * nb``, and ``mask`` bool
    ``[H, S, nb64, S, nb64]``: the selection on 64-token blocks, limited to the real ones."""
    heads = scores.shape[0]
    shards, block = len(tokens), SCORING[mode][1]
    factor = block // MASK_BLOCK
    nb, nb64 = -(-rows // block), -(-rows // MASK_BLOCK)
    real = (torch.arange(nb)[None] < torch.tensor([-(-t // block) for t in tokens])[:, None]).reshape(-1)
    index = real.nonzero().flatten()
    scored = scores[:, index[:, None], index[None, :]]
    weights = scored if mode == DBA else torch.exp(scored - scored.amax(dim=-1, keepdim=True))
    value = _rule_value(mode, rule, tokens, parameter)
    kept, _ = select_blocks(weights if rule == TOP_P or mode == DBA else scored, **{_RULE_KEY[rule]: value})
    full = torch.zeros(heads, shards * nb, shards * nb, dtype=torch.bool)
    full[:, index[:, None], index[None, :]] = kept
    wide = expand_block_mask(full, factor).reshape(heads, shards, nb * factor, shards, nb * factor)
    real64 = _real_blocks64(tokens, nb64)
    mask = wide[:, :, :nb64, :, :nb64] & real64[None, :, :, None, None] & real64[None, None, None]
    return {"kept": kept, "weights": weights, "real": real, "mask": mask, "value": value}


def _real_blocks64(tokens: tuple[int, ...], nb64: int) -> torch.Tensor:
    """Bool ``[S, nb64]``: the 64-token blocks holding a real token."""
    return torch.arange(nb64)[None] < torch.tensor([-(-t // MASK_BLOCK) for t in tokens])[:, None]


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    keep: torch.Tensor | None,
    tokens: tuple[int, ...],
    rows: int,
    heads: tuple[int, ...],
    shards: tuple[int, ...],
) -> torch.Tensor:
    """float64 ``softmax(q k^T / sqrt(D)) v`` over the real key tokens of the kept blocks, for the real query tokens
    of ``shards`` and ``heads``: ``[len(heads), S * rows, D]``, NaN elsewhere. ``keep`` bool ``[H, S, nb64, S, nb64]``
    on the 64-token blocks of every shard, or None for dense attention. A query that keeps no key gives zeros."""
    nb64 = -(-rows // MASK_BLOCK)
    token = torch.arange(len(tokens) * rows)
    token_real = (token % rows) < torch.tensor(tokens)[token // rows]
    token_block = (token // rows) * nb64 + (token % rows) // MASK_BLOCK
    out = torch.full((len(heads), len(tokens) * rows, v.shape[-1]), math.nan)
    for i, h in enumerate(heads):
        k_t, v_h = k[h].double().T.contiguous(), v[h].double()
        for s in shards:
            for r0 in range(0, tokens[s], 512):
                r1 = min(r0 + 512, tokens[s])
                span = slice(s * rows + r0, s * rows + r1)
                allowed = token_real[None, :]
                if keep is not None:
                    blocks = keep[h, s, torch.arange(r0, r1) // MASK_BLOCK].reshape(r1 - r0, -1)
                    allowed = allowed & blocks[:, token_block]
                logits = (q[h, span].double() @ k_t / math.sqrt(q.shape[-1])).masked_fill(~allowed, -math.inf)
                out[i, span] = (torch.softmax(logits, dim=-1).nan_to_num(0.0) @ v_h).float()
    return out


def _closeness(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """(PCC, relative L2 error) of ``out`` against ``ref`` where ``ref`` is defined."""
    defined = ~torch.isnan(ref)
    o, r = out[defined].double(), ref[defined].double()
    return float(torch.corrcoef(torch.stack([o, r]))[0, 1]), float((o - r).norm() / r.norm())


def _compare(mode: str, rule: str, device: torch.Tensor, ref: dict, tokens: tuple[int, ...], rows: int) -> dict:
    """Checks 1, 2 and 5 of a device mask (bool ``[H, S, nb_pad, S, nb_pad]``) against the reference's selection.

    A differing block is on the selection boundary when rounding can explain it. top_k: the reference scores it within
    ``boundary_gap_max_nats`` of the row's k-th score. top_p: ``diff_firm`` counts the differing blocks whose
    decision holds under any change of every weight by a factor within 1 +- TOP_P_BAND (the blocks surely ahead
    already reach tau of the total, or all that can be ahead stay below it); ``mass_gap`` is the mass ahead of a
    differing block as its distance from tau of the row's total.
    """
    heads = device.shape[0]
    shards, block = len(tokens), SCORING[mode][1]
    factor = block // MASK_BLOCK
    nb, nb64 = -(-rows // block), -(-rows // MASK_BLOCK)
    real64 = _real_blocks64(tokens, nb64)
    inside = device[:, :, :nb64, :, :nb64]
    region = (real64[:, :, None, None] & real64[None, None]).expand_as(inside)
    kept_rows = inside[:, real64][..., real64]
    per_row = kept_rows.sum(-1).double()
    out = {
        "tokens": list(tokens),
        "value": ref["value"],
        "bits": int(region.sum()),
        "pad_nonzero": int(device.sum() - inside[region].sum()),
        "empty_real_rows": int((per_row == 0).sum()),
        "diff_bits": int((inside != ref["mask"]).sum()),
        "kept_fraction": float(kept_rows.double().mean()),
        "kept_fraction_reference": float(ref["mask"][:, real64][..., real64].double().mean()),
        "kept_per_row_min": int(per_row.min()),
        "kept_per_row_median": float(per_row.median()),
        "kept_per_row_max": int(per_row.max()),
    }
    out["diff_fraction"] = out["diff_bits"] / out["bits"]
    # The device's selection on the scored blocks; written back as 64-token blocks it must be the device mask.
    wide = torch.zeros(heads, shards, nb * factor, shards, nb * factor, dtype=torch.bool)
    wide[:, :, :nb64, :, :nb64] = inside
    scored = wide.reshape(heads, shards * nb, factor, shards * nb, factor).any(dim=4).any(dim=2)
    again = expand_block_mask(scored, factor).reshape(heads, shards, nb * factor, shards, nb * factor)
    out["not_expansion"] = int((again[:, :, :nb64, :, :nb64][region] != inside[region]).sum())
    index = ref["real"].nonzero().flatten()
    kept = scored[:, index[:, None], index[None, :]]
    differ = kept != ref["kept"]
    out["diff_blocks"] = int(differ.sum())
    out["diff_rows"] = int(differ.any(-1).sum())
    weights = ref["weights"]
    if rule == TOP_K:
        log_w = weights.clamp(min=1e-300).log()
        kth = log_w.topk(ref["value"], dim=-1).values[..., -1:]
        gap = (log_w - kth).abs()[differ]
        out["boundary_gap_max_nats"] = float(gap.max()) if gap.numel() else 0.0
        out["boundary_gap_median_nats"] = float(gap.median()) if gap.numel() else 0.0
        return out
    tau = ref["value"]
    ordered, order = torch.sort(weights, dim=-1, descending=True, stable=True)
    running = ordered.cumsum(-1)
    total = running[..., -1:]
    gap = (torch.empty_like(weights).scatter_(-1, order, (running - ordered) / total) - tau).abs()[differ]
    ascending = ordered.flip(-1).contiguous()
    prefix = torch.cat([torch.zeros_like(total), running], dim=-1)
    n = weights.shape[-1]

    def firm(band: float) -> torch.Tensor:
        lo, hi = (1 - band) / (1 + band), (1 + band) / (1 - band)
        sure = prefix.gather(-1, n - torch.searchsorted(ascending, (weights * hi).contiguous(), right=True))
        maybe = prefix.gather(-1, n - torch.searchsorted(ascending, (weights * lo).contiguous(), right=False))
        return (sure * lo >= tau * total) | ((maybe - weights) * hi < tau * total)

    out["diff_firm"] = int((differ & firm(TOP_P_BAND)).sum())
    # Logged only: the same count at half the band shows how much of the band the differences use.
    out["diff_firm_at_half_band"] = int((differ & firm(TOP_P_BAND / 2)).sum())
    out["firm_fraction"] = float(firm(TOP_P_BAND).double().mean())
    out["mass_gap_max"] = float(gap.max()) if gap.numel() else 0.0
    out["mass_gap_median"] = float(gap.median()) if gap.numel() else 0.0
    return out


def _violations(result: dict, label: str) -> list[str]:
    """The bounds ``result`` breaks; the test goes on so that one run reports every number."""
    bounds = [
        ("pad_nonzero", 0),
        ("empty_real_rows", 0),
        ("not_expansion", 0),
        ("diff_fraction", MAX_MASK_DIFF_FRACTION),
        ("boundary_gap_max_nats", MAX_BOUNDARY_GAP_NATS),
        ("diff_firm", 0),
    ]
    return [f"{label}: {name} {result[name]} > {bound}" for name, bound in bounds if result.get(name, 0) > bound]


def test_reference_agrees():
    """On whole-block shards with every token real, `_masked_scores` is `block_scores`, the selection of
    `_reference_selection` is `block_mask_prepass` with `expand_block_mask`, and `_attention` is
    `block_sparse_attention`."""
    rows, shards = 256, 4
    full = (rows,) * shards
    q, k, v = _tokens("peaky", 3, shards * rows, seed=5)
    for mode, rule, parameter in ((DBA, TOP_P, 0.9), (SUBBLOCK, TOP_K, 0.25)):
        block = SCORING[mode][1]
        literal = block_scores(q, k, mode, block, CELL)
        masked = _masked_scores(mode, q, k, full, rows)
        assert torch.allclose(masked, literal, rtol=1e-12, atol=0.0), mode
        ref = _reference_selection(mode, rule, literal, full, rows, parameter)
        expected, _ = block_mask_prepass(q, k, mode, block, CELL, **{_RULE_KEY[rule]: ref["value"]})
        expected = expand_block_mask(expected, block // MASK_BLOCK)
        assert torch.equal(ref["mask"].reshape(expected.shape), expected), mode
        mine = _attention(q, k, v, ref["mask"], full, rows, (0, 1, 2), tuple(range(shards)))
        theirs = block_sparse_attention(q, k, v, expected, MASK_BLOCK)
        assert torch.allclose(mine.double(), theirs, rtol=0.0, atol=1e-5), mode


# ----------------------------------------------------------------------------- device


class _Mesh:
    """Uploads, readbacks and the attention op for one shape on the mesh."""

    def __init__(self, mesh_device, sp_axis: int, tp_axis: int, num_links: int, topology, rows: int) -> None:
        assert (tp_axis, sp_axis) == (0, 1)
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        self.tp, self.shards = tuple(mesh_device.shape)
        self.rows = rows
        self.ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        grid = mesh_device.compute_with_storage_grid_size()
        # The arguments MiniMaxH3Attention gives the op on its sparse path: the last grid column for the K/V gather.
        self.attention_args = dict(
            logical_n=self.shards * rows,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(grid.x - 1, grid.y),
                q_chunk_size=MASK_BLOCK,
                k_chunk_size=K_CHUNK,
                exp_approx_mode=False,
            ),
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                mesh_device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
            ),
            dim=2,
            num_links=num_links,
            cluster_axis=sp_axis,
            mesh_device=mesh_device,
            topology=topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(grid.x - 1, 0),
            use_column_major_ccl=True,
        )

    def upload(self, x: torch.Tensor) -> ttnn.Tensor:
        """``[TP * 14, S * rows, D]`` -> per device ``[1, 14, rows, D]``."""
        axes = [None, self.tp_axis, self.sp_axis, None]
        return from_torch(x[None], device=self.mesh_device, dtype=ttnn.bfloat16, mesh_axes=axes)

    def keep_all_mask(self, tokens: tuple[int, ...], nb_pad: int) -> ttnn.Tensor:
        """The block mask that keeps every real block for every real query block: uint32, per device
        ``[1, 14, nb_pad, S * nb_pad]``, as the pre-pass returns its mask."""
        real = _real_blocks64(tokens, nb_pad).reshape(-1)
        mask = (real[:, None] & real[None, :]).to(torch.int32).expand(1, self.tp * HEADS, -1, -1).contiguous()
        axes = [None, self.tp_axis, self.sp_axis, None]
        return from_torch(
            mask, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=axes
        )

    def read(self, t: ttnn.Tensor) -> torch.Tensor:
        """Per device ``[1, 14, R, C]`` -> ``[TP * 14, S, R, C]``, every device read."""
        per_device = torch.stack([ttnn.to_torch(x)[0] for x in ttnn.get_device_tensors(t)])
        out = per_device.reshape(self.tp, self.shards, HEADS, *per_device.shape[2:]).permute(0, 2, 1, 3, 4)
        return out.reshape(self.tp * HEADS, self.shards, *per_device.shape[2:])

    def read_mask(self, mask: ttnn.Tensor) -> torch.Tensor:
        """bool ``[H, S, nb_pad, S, nb_pad]``, after the check that every entry is 0 or 1."""
        raw = self.read(mask).long()
        assert int(raw.max()) <= 1 and int(raw.min()) >= 0, "a mask entry is neither 0 nor 1"
        return (raw != 0).reshape(*raw.shape[:3], self.shards, raw.shape[2])

    def read_output(self, out: ttnn.Tensor) -> torch.Tensor:
        """``[H, S * rows, D]`` float."""
        raw = self.read(out).float()
        return raw.reshape(raw.shape[0], self.shards * self.rows, raw.shape[-1])

    def attention(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, routing: dict) -> ttnn.Tensor:
        ccl = self.ccl_manager
        return ttnn.transformer.sparse_ring_sdpa(
            q,
            k,
            v,
            routing["block_mask"],
            persistent_output_buffer_k=ccl.get_ag_ping_pong_buffer(k.shape, 2, self.sp_axis, dtype=ttnn.bfloat16),
            persistent_output_buffer_v=ccl.get_ag_ping_pong_buffer(v.shape, 2, self.sp_axis, dtype=ttnn.bfloat16),
            multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(self.sp_axis),
            block_counts=routing["block_counts"],
            **self.attention_args,
        )


@RING_4X8
@pytest.mark.parametrize(("mode", "rule", "rows", "kind"), QUICK + PRODUCTION)
def test_prepass(mesh_device, sp_axis, tp_axis, num_links, topology, mode, rule, rows, kind, reset_seeds):
    mesh = _Mesh(mesh_device, sp_axis, tp_axis, num_links, topology, rows)
    shards, heads = mesh.shards, mesh.tp * HEADS
    block = SCORING[mode][1]
    quick = rows in QUICK_ROWS
    ref_heads = QUICK_REF_HEADS if quick else REF_HEADS
    ref_shards = tuple(range(shards)) if quick else REF_SHARDS
    first, second = TAUS if rule == TOP_P else KEEP_RATIOS
    full = (rows,) * shards
    shorter = (rows,) * (shards - 1) + (rows - SHORT_BY,)

    def request(tokens: tuple[int, ...], parameter: float) -> PrepassRequest:
        return PrepassRequest(tokens, **{"tau" if rule == TOP_P else "keep_ratio": parameter})

    t0 = time.perf_counter()
    q, k, v = _tokens(kind, heads, shards * rows, seed=0)
    scores = {tokens: _reference_scores(mode, q, k, tokens, rows) for tokens in (full, shorter)}
    host_seconds = time.perf_counter() - t0
    tq, tk, tv = (mesh.upload(x) for x in (q, k, v))

    k_max = None if rule == TOP_P else top_k_blocks(max(KEEP_RATIOS), real_blocks(full, block))
    prepass = BlockCellPrepass(
        mesh_device=mesh_device,
        ccl_manager=mesh.ccl_manager,
        sp_axis=sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=rows,
        mode=mode,
        select=rule,
        k_max=k_max,
    )
    prepass.update(request(full, first))
    record = {"mode": mode, "rule": rule, "rows": rows, "kind": kind, "block": block, "nb_pad": prepass.nb_pad}
    record["host_reference_seconds"] = round(host_seconds, 1)
    # The score piece's default for the mode: exact matmuls for subblock, the plain ones for dba.
    record["exact_matmuls"] = prepass.scorer.exact_matmuls
    record["score_passes"] = prepass.scorer.passes(prepass.scorer.resident_rows)
    assert prepass.scorer.exact_matmuls == (mode == SUBBLOCK), (mode, prepass.scorer.exact_matmuls)

    def call() -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        routing = prepass(tq, tk)
        return routing["block_mask"], mesh.attention(tq, tk, tv, routing), routing["block_counts"]

    def attention_checks(
        mask: torch.Tensor, output: torch.Tensor, tokens: tuple[int, ...], keep_all: torch.Tensor | None = None
    ) -> dict:
        """Check 3 on the reference heads and shards. ``keep_all``: the op's output on the reference heads with every
        real block kept."""
        got = output[list(ref_heads)]
        nb64 = -(-rows // MASK_BLOCK)
        sparse = _attention(q, k, v, mask[:, :, :nb64, :, :nb64], tokens, rows, ref_heads, ref_shards)
        dense = _attention(q, k, v, None, tokens, rows, ref_heads, ref_shards)
        pcc, rel_l2 = _closeness(got, sparse)
        pcc_dense, rel_l2_dense = _closeness(got, dense)
        ref_pcc_dense, ref_rel_l2_dense = _closeness(sparse, dense)
        result = {
            "pcc_vs_block_sparse": pcc,
            "rel_l2_vs_block_sparse": rel_l2,
            "pcc_vs_dense": pcc_dense,
            "rel_l2_vs_dense": rel_l2_dense,
            "block_sparse_pcc_vs_dense": ref_pcc_dense,
            "block_sparse_rel_l2_vs_dense": ref_rel_l2_dense,
        }
        if keep_all is not None:
            result["keep_all_pcc_vs_dense"], result["keep_all_rel_l2_vs_dense"] = _closeness(keep_all, dense)
        return result

    # Eager: checks 1, 2, 3 and 5 on the full request; then the op alone with a mask that keeps every real block.
    mask_t, out_t, counts_t = call()
    ttnn.synchronize_device(mesh_device)
    eager_mask, eager_out = mesh.read_mask(mask_t), mesh.read_output(out_t)
    ttnn.deallocate(mask_t)
    ttnn.deallocate(out_t)
    mask_t = mesh.keep_all_mask(full, prepass.nb_pad)
    out_t = mesh.attention(tq, tk, tv, {"block_mask": mask_t, "block_counts": counts_t})
    ttnn.synchronize_device(mesh_device)
    keep_all_out = mesh.read_output(out_t)[list(ref_heads)]
    ttnn.deallocate(mask_t)
    ttnn.deallocate(out_t)
    ref = _reference_selection(mode, rule, scores[full], full, rows, first)
    record["full"] = _compare(mode, rule, eager_mask, ref, full, rows)
    record["full"].update(attention_checks(eager_mask, eager_out, full, keep_all_out))
    del keep_all_out
    logger.info(f"RESULT-PARTIAL {json.dumps(record)}")
    problems = _violations(record["full"], "full request")

    # Check 4: one captured call, replayed back to back, then with a sync after every replay.
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    mask_t, out_t, _ = call()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    for _ in range(REPLAYS):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    record["back_to_back_mask_identical"] = bool(torch.equal(mesh.read_mask(mask_t), eager_mask))
    record["back_to_back_output_identical"] = bool(torch.equal(mesh.read_output(out_t), eager_out))
    times = []
    for _ in range(REPLAYS):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) * 1e3)
    record["synced_mask_identical"] = bool(torch.equal(mesh.read_mask(mask_t), eager_mask))
    record["synced_output_identical"] = bool(torch.equal(mesh.read_output(out_t), eager_out))
    record["replay_ms_median"] = round(statistics.median(times), 3)

    # In place under the capture: the shorter request, then the rule's other parameter, then the first request.
    entries = mesh_device.num_program_cache_entries()
    for label, tokens, parameter in (("shorter", shorter, first), ("other_parameter", full, second)):
        prepass.update(request(tokens, parameter))
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        mask = mesh.read_mask(mask_t)
        ref = _reference_selection(mode, rule, scores[tokens], tokens, rows, parameter)
        record[label] = _compare(mode, rule, mask, ref, tokens, rows)
        if tokens != full:
            record[label].update(attention_checks(mask, mesh.read_output(out_t), tokens))
        problems += _violations(record[label], label)
    prepass.update(request(full, first))
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    record["restored_mask_identical"] = bool(torch.equal(mesh.read_mask(mask_t), eager_mask))
    record["restored_output_identical"] = bool(torch.equal(mesh.read_output(out_t), eager_out))
    record["new_programs_after_capture"] = mesh_device.num_program_cache_entries() - entries
    ttnn.release_trace(mesh_device, trace_id)
    ttnn.deallocate(mask_t)
    ttnn.deallocate(out_t)
    logger.info(f"RESULT {json.dumps(record)}")

    assert not problems, problems
    keep_all = record["full"]["keep_all_pcc_vs_dense"]
    assert keep_all >= MIN_PCC_BLOCK_SPARSE, f"the op with every real block kept: PCC {keep_all} against dense"
    for name in ("full", "shorter"):
        assert record[name]["pcc_vs_block_sparse"] >= MIN_PCC_BLOCK_SPARSE, (name, record[name])
        assert record[name]["pcc_vs_block_sparse"] >= keep_all - KEEP_ALL_MARGIN, (name, keep_all, record[name])
    for name in ("back_to_back", "synced", "restored"):
        assert record[f"{name}_mask_identical"], f"{name}: the replayed mask differs from the eager call's"
        assert record[f"{name}_output_identical"], f"{name}: the replayed output differs from the eager call's"
    assert record["new_programs_after_capture"] == 0, record["new_programs_after_capture"]


# ----------------------------------------------------------------------------- refusals

REFUSAL_ROWS = 512


def _refusal_case(mesh_device, sp_axis, tp_axis, num_links, topology):
    """The quick shape with peaky Q and K on the mesh, and a builder of pre-passes on it."""
    mesh = _Mesh(mesh_device, sp_axis, tp_axis, num_links, topology, REFUSAL_ROWS)
    q, k, _ = _tokens("peaky", mesh.tp * HEADS, mesh.shards * REFUSAL_ROWS, seed=0)

    def build(mode: str, rule: str, k_max: int | None) -> BlockCellPrepass:
        return BlockCellPrepass(
            mesh_device=mesh_device,
            ccl_manager=mesh.ccl_manager,
            sp_axis=sp_axis,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            rows=REFUSAL_ROWS,
            mode=mode,
            select=rule,
            k_max=k_max,
        )

    def state(prepass: BlockCellPrepass, tq: ttnn.Tensor, tk: ttnn.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One call: the mask and the block counts of every device."""
        routing = prepass(tq, tk)
        ttnn.synchronize_device(mesh_device)
        mask = mesh.read_mask(routing["block_mask"])
        counts = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(routing["block_counts"])])
        ttnn.deallocate(routing["block_mask"])
        return mask, counts

    return mesh, q, k, build, state


@RING_4X8
def test_rejected_update(mesh_device, sp_axis, tp_axis, num_links, topology, expect_error, reset_seeds):
    """A request that is refused writes nothing: the next call returns the mask and the block counts of the last
    accepted request on every device, and `request` still names it.

    The first refused request is the one that showed the fault: shorter tokens with a keep ratio whose k is beyond the
    sort width. Its tokens used to be in the reduce and score buffers by the time the selection refused its k, so the
    next call returned a mask for mixed geometry (4,944 mask bits and the counts of the last shard on all 32 devices).
    """
    mesh, q, k, build, state = _refusal_case(mesh_device, sp_axis, tp_axis, num_links, topology)
    rows, shards = REFUSAL_ROWS, mesh.shards
    tq, tk = mesh.upload(q), mesh.upload(k)
    full = (rows,) * shards
    shorter = (rows,) * (shards - 1) + (rows - SHORT_BY,)
    keep = KEEP_RATIOS[0]
    cases = (
        (
            SUBBLOCK,
            TOP_K,
            {"keep_ratio": keep},
            (
                (PrepassRequest(shorter, keep_ratio=0.5), "beyond the sort width"),
                (PrepassRequest(shorter, keep_ratio=0.0), "top_k takes keep_ratio"),
                (PrepassRequest(shorter, keep_ratio=1.5), "top_k takes keep_ratio"),
                (PrepassRequest(shorter), "top_k takes keep_ratio"),
                (PrepassRequest(shorter, tau=0.9), "top_k takes keep_ratio"),
                (PrepassRequest(shorter, tau=0.9, keep_ratio=keep), "top_k takes keep_ratio"),
                (PrepassRequest(shorter[:-1], keep_ratio=keep), "tokens must be"),
                (PrepassRequest(shorter[:-1] + (rows + 1,), keep_ratio=keep), "tokens must be"),
                (PrepassRequest((0,) * shards, keep_ratio=keep), "at least one real token"),
            ),
        ),
        (
            DBA,
            TOP_P,
            {"tau": TAUS[0]},
            (
                (PrepassRequest(shorter, tau=0.0), "top_p takes tau"),
                (PrepassRequest(shorter, tau=1.5), "top_p takes tau"),
                (PrepassRequest(shorter), "top_p takes tau"),
                (PrepassRequest(shorter, keep_ratio=keep), "top_p takes tau"),
                (PrepassRequest(shorter, tau=TAUS[0], keep_ratio=keep), "top_p takes tau"),
            ),
        ),
    )
    for mode, rule, parameter, refused in cases:
        # The sort holds the first request's k and no more.
        k_max = None if rule == TOP_P else top_k_blocks(keep, real_blocks(full, SCORING[mode][1]))
        prepass = build(mode, rule, k_max)
        first = PrepassRequest(full, **parameter)
        prepass.update(first)
        mask, counts = state(prepass, tq, tk)
        for request, message in refused:
            with expect_error(ValueError, message):
                prepass.update(request)
            assert prepass.request == first, (mode, request)
            again = state(prepass, tq, tk)
            assert torch.equal(again[0], mask), f"{mode}: the mask changed after the refused {request}"
            assert torch.equal(again[1], counts), f"{mode}: the block counts changed after the refused {request}"
        # The comparison sees a request that is written: the shorter tokens change the mask and the counts.
        prepass.update(PrepassRequest(shorter, **parameter))
        other = state(prepass, tq, tk)
        assert not torch.equal(other[0], mask) and not torch.equal(other[1], counts), mode
        prepass.update(first)
        restored = state(prepass, tq, tk)
        assert torch.equal(restored[0], mask) and torch.equal(restored[1], counts), mode
        logger.info(
            f"{mode} / {rule}: {len(refused)} refused requests left the mask ({int(mask.sum())} bits kept of "
            f"{mask.numel()}) and the block counts as they were on {counts.shape[0]} devices; the shorter request, "
            f"once accepted, changed {int((other[0] != mask).sum())} mask bits"
        )


@RING_4X8
def test_other_inputs_refused(mesh_device, sp_axis, tp_axis, num_links, topology, expect_error, reset_seeds):
    """Q or K that are not bf16 tiles of the shard's shape in interleaved DRAM raise at the call. The reduce reads
    2048 B bf16 tile pages, so it used to reduce a bf8 or a row-major K as other bytes and return a mask with no
    error."""
    mesh, q, k, build, state = _refusal_case(mesh_device, sp_axis, tp_axis, num_links, topology)
    tq, tk = mesh.upload(q), mesh.upload(k)
    axes = [None, tp_axis, sp_axis, None]

    def other(x: torch.Tensor, **spec) -> ttnn.Tensor:
        return from_torch(x[None], device=mesh_device, mesh_axes=axes, **{"dtype": ttnn.bfloat16, **spec})

    others = {
        "bfloat8_b": other(k, dtype=ttnn.bfloat8_b),
        "row-major": other(k, layout=ttnn.ROW_MAJOR_LAYOUT),
        "another shape": other(k[:, : mesh.shards * (REFUSAL_ROWS - 32)]),
    }
    for mode, rule in ((SUBBLOCK, TOP_P), (DBA, TOP_P)):
        prepass = build(mode, rule, None)
        prepass.update(PrepassRequest((REFUSAL_ROWS,) * mesh.shards, tau=TAUS[0]))
        mask, counts = state(prepass, tq, tk)
        for label, wrong in others.items():
            with expect_error(ValueError, "k must be a bf16 tile-layout tensor"):
                prepass(tq, wrong)
            with expect_error(ValueError, "q must be a bf16 tile-layout tensor"):
                prepass(wrong, tk)
            logger.info(f"{mode}: K and Q as {label} refused")
        again = state(prepass, tq, tk)
        assert torch.equal(again[0], mask) and torch.equal(again[1], counts), mode


@RING_4X8
def test_constructed_before_capture(mesh_device, sp_axis, tp_axis, num_links, topology, expect_error, reset_seeds):
    """The pre-pass is constructed before any trace is captured.

    A replay writes to the addresses its capture used. A pre-pass constructed after the capture can have its buffers
    there: one replay then changed the constants, the weights and the selectors of all three pieces on all 32 devices.
    So construction is refused during a capture and while a captured trace is held, and allowed again once the trace
    is released. The supported order holds: a pre-pass constructed before the capture returns the same mask after
    replays of it.
    """
    mesh, q, k, build, state = _refusal_case(mesh_device, sp_axis, tp_axis, num_links, topology)
    tq, tk = mesh.upload(q), mesh.upload(k)
    request = PrepassRequest((REFUSAL_ROWS,) * mesh.shards, tau=TAUS[0])
    prepass = build(SUBBLOCK, TOP_P, None)
    prepass.update(request)
    mask, counts = state(prepass, tq, tk)

    # A trace whose intermediate is larger than all the buffers of a pre-pass of this shape together.
    x = from_torch(torch.randn(1, HEADS, 2048, 256), device=mesh_device)
    ttnn.deallocate(ttnn.add(ttnn.multiply(x, x), x))
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    with expect_error(RuntimeError, "a trace is being captured"):
        build(SUBBLOCK, TOP_P, None)
    y = ttnn.add(ttnn.multiply(x, x), x)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for mode in (SUBBLOCK, DBA):
        with expect_error(RuntimeError, "must be constructed before any trace is captured"):
            build(mode, TOP_P, None)

    for _ in range(3):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    again = state(prepass, tq, tk)
    assert torch.equal(again[0], mask), "replays of a later capture changed the mask of the earlier pre-pass"
    assert torch.equal(again[1], counts), "replays of a later capture changed the block counts"

    ttnn.release_trace(mesh_device, trace_id)
    later = build(SUBBLOCK, TOP_P, None)
    later.update(request)
    same = state(later, tq, tk)
    assert torch.equal(same[0], mask) and torch.equal(same[1], counts), "a pre-pass built after the release differs"
    for t in (x, y):
        ttnn.deallocate(t)
