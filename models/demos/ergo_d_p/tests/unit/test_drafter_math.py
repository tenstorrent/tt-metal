# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the Ergo-dspark drafter's prefill math: no device, torch against the production helpers.

- Key order: the checkpoint's rotate_half RoPE over ``k_norm(k_proj(h))`` equals, channel for channel in
  ``pair_order``, the adjacent-pair RoPE ``rotary_embedding_indexed`` applies (``ergo_cos_sin``) over the
  pair-ordered weights ``ErgoDrafterPrefill`` uploads. That is the order decode's drafter K cache holds.
- Window coverage: with ``drafter_slab_capacity`` slabs written circularly, ``ring_slab_rows`` finds every position
  of the 32,768 window behind any forward's end on exactly one SP row, at the slab row that holds it. A forward of up
  to ``FORWARD_CHUNKS`` chunks writes them in order and exports at its end, so the ends of full and partial forwards
  are the cases; the serving capacity is 40,960 (eight 5,120-token chunks).

Run:
    pytest models/demos/ergo_d_p/tests/unit/test_drafter_math.py
"""

import pytest
import torch

from models.demos.ergo_d_p.tt.drafter import drafter_slab_capacity, pair_order, paired_rows
from models.demos.ergo_d_p.tt.kv_migration import ring_slab_rows
from models.demos.ergo_d_p.tt.rope import ergo_cos_sin
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import bounded_blockcyclic_positions

HEAD_DIM, HEADS, HIDDEN, THETA, EPS = 128, 2, 64, 1e6, 1e-12
SP, CHUNK, WINDOW = 4, 5120, 32768
# The served PREFILL_FORWARD_TOKENS_BUDGET over CHUNK.
FORWARD_CHUNKS = 4


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def test_pair_ordered_weights_with_adjacent_rope_match_rotate_half():
    """The uploaded weights and the device's RoPE give the checkpoint's keys in pair_order."""
    torch.manual_seed(0)
    positions = torch.tensor([0, 1, 511, 32767, 102399, 1048575])
    h = torch.randn(len(positions), HIDDEN, dtype=torch.float64)
    k_proj = torch.randn(HEADS * HEAD_DIM, HIDDEN, dtype=torch.float64)
    k_norm = torch.rand(HEAD_DIM, dtype=torch.float64) + 0.5

    cos, sin = (t.double()[positions][:, None] for t in ergo_cos_sin(HEAD_DIM, int(positions.max()) + 1, THETA))
    k = rms_norm((h @ k_proj.T).reshape(-1, HEADS, HEAD_DIM), k_norm)
    half = torch.cat([-k[..., HEAD_DIM // 2 :], k[..., : HEAD_DIM // 2]], dim=-1)
    # rotate_half pairs (i, i + 64); same angles.
    reference = k * torch.cat([cos[..., 0::2]] * 2, dim=-1) + half * torch.cat([sin[..., 0::2]] * 2, dim=-1)

    paired = rms_norm((h @ paired_rows(k_proj, HEAD_DIM).T).reshape(-1, HEADS, HEAD_DIM), paired_rows(k_norm, HEAD_DIM))
    swapped = torch.stack([-paired[..., 1::2], paired[..., 0::2]], dim=-1).flatten(-2)
    device = paired * cos + swapped * sin

    torch.testing.assert_close(device, reference[..., pair_order(HEAD_DIM)], rtol=1e-5, atol=1e-5)


FORWARD = FORWARD_CHUNKS * CHUNK


@pytest.mark.parametrize(
    "end",
    [CHUNK, 3 * CHUNK + 77, 7 * CHUNK, 8 * CHUNK, 20 * CHUNK + 1000, 102400]
    + [2 * FORWARD, 2 * FORWARD + 1, 3 * FORWARD - 1, 3 * FORWARD + CHUNK + 32, 25 * FORWARD + 3 * CHUNK + 5119],
)
def test_drafter_slabs_hold_every_window_position(end):
    """Every ring row's position is on one SP row, at a slab row that holds it after the chunks up to ``end``."""
    capacity = drafter_slab_capacity(WINDOW, CHUNK)
    assert capacity == 40960 and capacity % CHUNK == 0 and capacity >= WINDOW + CHUNK
    rows = ring_slab_rows(end, SP, CHUNK, capacity, WINDOW)
    written = -(-end // CHUNK) * CHUNK
    held = bounded_blockcyclic_positions(SP, CHUNK, capacity, written).reshape(SP, capacity // SP)
    r = torch.arange(WINDOW)
    q = end - 1 - torch.remainder(end - 1 - r, WINDOW)
    owners = (rows >= 0).sum(dim=0)
    assert torch.equal(owners, (q >= 0).long())
    for c in range(SP):
        mine = rows[c] >= 0
        assert torch.equal(held[c, rows[c][mine]], q[mine])
