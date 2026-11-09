# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host test (no device) of the slot prefill's persistent inputs: the host values the pass inputs
are made of equal what the eager code uploaded before, in the layout the ops read; the pass key holds only what
selects ops; the n-gram contexts move on as before."""

import types

import torch

from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer, _history_select
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
from models.demos.qwen38_flash_next.tt.ple_state import PLEUserState
from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk, _positions
from models.demos.qwen38_flash_next.tt.slots import SKIP, SlotPass

ROWS, COLS, RATIO = 8, 4, 4


def _pass(start, n, valid, ends=None, ids=None):
    valid = torch.as_tensor(valid)
    ends = torch.zeros_like(valid, dtype=torch.bool) if ends is None else torch.as_tensor(ends)
    ids = torch.randint(0, 1000, (ROWS, COLS, n)) if ids is None else ids
    step = SlotPass("prefill", ids, valid, store=object())
    step.chunk = PrefillChunk.host(start, n, valid, ends, RATIO)
    return step


def _old_chunk(start, length, valid, ends):
    """slot_attention.PrefillChunk.build's host values before the pass inputs."""
    writes = valid > 0
    skip = torch.tensor(SKIP)
    rows = torch.where(writes, torch.tensor(start), skip)
    blocks = torch.where(writes, torch.tensor(start // RATIO), skip)
    padded = -(-length // (RATIO * 32)) * RATIO * 32
    tail = torch.zeros(*valid.shape, 1, padded)
    for r, c in ends.nonzero().tolist():
        e = int(valid[r, c])
        tail[r, c, 0, e // RATIO * RATIO : e] = 1.0
    return rows, blocks, tail, (~ends).float()[:, :, None, None]


def test_chunk_inputs_equal_the_old_uploads():
    g = torch.Generator().manual_seed(3)
    valid = torch.randint(0, 129, (ROWS, COLS), generator=g)
    ends = (valid > 0) & (torch.rand(ROWS, COLS, generator=g) > 0.5)
    chunk = PrefillChunk.host(256, 128, valid, ends, RATIO)
    rows, blocks, tail, keep = _old_chunk(256, 128, valid, ends)
    assert torch.equal(_positions(chunk.host_rows()), rows.to(torch.int32)[..., None, None])
    assert torch.equal(_positions(chunk.host_blocks()), blocks.to(torch.int32)[..., None, None])
    assert torch.equal(chunk.host_tail(), tail) and torch.equal(chunk.host_keep(), keep)


def test_pass_key_holds_only_what_selects_ops():
    a = _pass(512, 128, torch.full((ROWS, COLS), 128) * torch.tensor([1, 0, 1, 1]))
    b = _pass(512, 128, torch.randint(1, 129, (ROWS, COLS)) * torch.tensor([1, 0, 1, 1]))
    assert a.key == b.key == (512, 128, (True, False, True, True))
    assert _pass(512, 128, torch.ones(ROWS, COLS, dtype=torch.long)).key != a.key


class _Inputs:
    """A pass stand-in whose inputs are their host values."""

    def __init__(self, valid):
        self.valid = valid

    def input(self, name, make_host, dtype, layout=None, placement="rows"):
        assert placement == "rows"
        return make_host(self)


def test_gdn_masks_are_the_old_values_per_mesh_row():
    gdn = types.SimpleNamespace(n_users=COLS, K=4)
    T, K1 = 128, 3
    valid = torch.randint(0, T + 1, (ROWS, COLS))
    valid[2, 1] = 0  # a waiting user
    mask, sel, wait = Qwen38GatedDeltaNet._prefill_users_masks(gdn, valid, T, step=_Inputs(valid))
    # Row-sharded: mesh row r reads rows r * B .. (r + 1) * B - 1, i.e. exactly the old per-row [B, ...] tensors.
    assert (
        mask.shape == (ROWS * COLS, T, 1) and sel.shape == (ROWS * COLS, K1, T + K1) and wait.shape == (ROWS, COLS, 1)
    )
    for r in range(ROWS):
        for u in range(COLS):
            e = int(valid[r, u])
            old_mask = (torch.arange(T) < e).float()[:, None]
            old_sel = torch.zeros(K1, T + K1)
            old_sel[torch.arange(K1), e + torch.arange(K1)] = 1.0
            assert torch.equal(mask[r * COLS + u], old_mask)
            assert torch.equal(sel[r * COLS + u], old_sel)
            assert float(wait[r, u, 0]) == float(e == 0)


def test_history_select_is_the_old_one():
    n, hist = 128, 3
    valid = torch.randint(0, n + 1, (ROWS, COLS))
    step = _pass(0, n, valid)
    sel = _history_select(step, 2, hist)
    for r in range(ROWS):
        v = int(valid[r, 2])
        old = torch.zeros(hist, hist + n)
        old[torch.arange(hist), v + torch.arange(hist)] = 1.0
        assert torch.equal(sel[r], old)


def test_context_advance_matches_ngram_forward_rows():
    k, n = 2, 16
    ids = torch.randint(0, 1000, (ROWS, COLS, n))
    valid = torch.randint(0, n + 1, (ROWS, COLS))
    start = torch.randint(0, 1000, (ROWS, k))
    ngram = types.SimpleNamespace(
        forward=lambda ids, previous_context: (None, torch.cat([previous_context, ids], dim=1)[:, -k:])
    )
    old = PLEUserState(token_context=start.clone())
    old.ngram_forward_rows(ngram, ids[:, 1], valid[:, 1])

    layer = types.SimpleNamespace(ple_states=[PLEUserState(token_context=start.clone()) for _ in range(COLS)])
    Qwen38FlashNextDecoderLayer._advance_slot_context(layer, _pass(0, n, valid, ids=ids), 1)
    assert torch.equal(layer.ple_states[1].token_context, old.token_context)
