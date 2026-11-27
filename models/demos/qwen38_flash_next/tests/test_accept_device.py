# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host tests (no device) of tt/accept_device.py: the op sequence's host emulation (TorchOps, what the device computes
op for op) equals the host formulas of a verify step's accept and commit (SpeculativeBatch.advance's kept count,
gdn_slots' selection tensors, mtp's chain select / activity / positions, the chain's first tokens), on every chip of
random mesh rows."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt.accept_device import (
    DRAFTS_AT,
    AcceptLayout,
    accept_state,
    emulate,
    host_reference,
)
from models.demos.qwen38_flash_next.tt.decode_pack_device import FLAGS_AT, POS, STATE_WIDTH, TAKES, state_rows
from models.demos.qwen38_flash_next.tt.gdn_slots import own_selection_host, ple_selection_host, selection_host_values
from models.demos.qwen38_flash_next.tt.speculative import GivenDrafter, SpeculativeBatch

VOCAB = 248_320
COLS = 4
SEL_WIDTH = 32


def _case(gen, k, rows=1):
    """Random mesh rows: ids / picks / drafts [rows, n, cols], draft counts d [rows, cols] (-1 inactive), limits,
    starts. Picks copy the next input often, so every kept count from 1 to k + 1 shows up."""
    n = k + 1
    ids = torch.randint(0, VOCAB, (rows, n, COLS), generator=gen)
    picks = torch.randint(0, VOCAB, (rows, n, COLS), generator=gen)
    copy = torch.rand(rows, n, COLS, generator=gen) < 0.7
    picks[:, :k] = torch.where(copy[:, :k], ids[:, 1:], picks[:, :k])
    drafts = torch.randint(0, VOCAB, (rows, n, COLS), generator=gen)
    d = torch.randint(-1, k + 1, (rows, COLS), generator=gen)
    limits = torch.randint(0, 2 * k + 3, (rows, COLS), generator=gen)
    start = torch.randint(0, 200_000, (rows, COLS), generator=gen)
    return ids, picks, drafts, d, limits, start


def _token_major(x):
    """[n, cols] -> int [1, n * cols] (element t * cols + c), one chip's id row."""
    return x.reshape(1, -1)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", range(6))
def test_emulation_equals_host_formulas(k, seed):
    gen = torch.Generator().manual_seed(1000 * k + seed)
    lay = AcceptLayout(cols=COLS, k=k, taps=4, slots=k + 1, sel_width=SEL_WIDTH, chain_rows=max(k - 1, 1) + 1)
    ids, picks, drafts, d, limits, start = _case(gen, k, rows=2)
    for r in range(2):
        active = d[r] >= 0
        state0 = accept_state(state_rows(start[r][None], active[None]), d[r][None], limits[r][None])[0]
        ref = host_reference(ids[r], picks[r], drafts[r], d[r], limits[r], start[r], lay)
        for c in range(COLS):  # every chip of the row
            out = emulate(_token_major(ids[r]), _token_major(picks[r]), _token_major(drafts[r]), state0[c], lay)
            sel = ref["sel"]
            assert torch.equal(out["sel"].reshape(-1), sel.float())
            row = selection_host_values(sel[None])[0, c].reshape(-1)  # chip c's sel row
            assert torch.equal(out["sel_row"].reshape(-1), row.float())
            own = own_selection_host(sel[None])  # [1, cols, ...]: chip c's own
            assert float(out["own_sel"].reshape(())) == float(own[0, c].reshape(()))
            ple = ple_selection_host(sel[None])[0, c].reshape(-1)
            assert torch.equal(out["sel"].reshape(-1), ple)
            assert torch.equal(out["conv"][0, 0], ref["conv"])
            assert torch.equal(out["chain_select"][0, 0], ref["chain_select"])
            assert torch.equal(out["firsts"].reshape(-1), ref["firsts"].float())
            state = out["chain_state"][0, 0]  # [chain_rows, STATE_WIDTH]
            for depth in range(2, k + 1):
                takes = ref["chain_takes"][depth - 2]
                want = state_rows(ref["chain_positions"][depth - 2][None], takes[None])[0, c]
                assert torch.equal(state[depth - 2], want), f"depth {depth} chip {c}"
            assert not state[max(k - 1, 0) :].any(), "rows past the chain's depths are zero"


@pytest.mark.parametrize("k", [1, 3])
def test_kept_equals_speculative_batch(k):
    """The device kept count (sel + 1 of an active user) equals SpeculativeBatch.advance's on its own drafts."""
    gen = torch.Generator().manual_seed(7 + k)
    lay = AcceptLayout(cols=COLS, k=k, taps=4, slots=k + 1, sel_width=SEL_WIDTH, chain_rows=k)
    for _ in range(20):
        ids, picks, drafts, d, limits, start = _case(gen, k)
        d = d[0].clamp(min=0)  # every user active
        batch = SpeculativeBatch(COLS, k)
        batch.drafters = [GivenDrafter() for _ in range(COLS)]
        batch.start([[1, 2, 3]] * COLS, ids[0, 0].tolist())
        for j in range(COLS):
            batch.drafters[j].next = ids[0, 1 : 1 + int(d[j]), j].tolist()
        inputs = batch.verify_inputs(limits=torch.full((COLS,), k), width=k)
        assert torch.equal(inputs[:, 0], ids[0, 0]) and torch.equal(batch.draft_counts, d)
        result = batch.advance(picks[0].T, torch.ones(COLS, dtype=torch.bool))
        state0 = accept_state(state_rows(start, torch.ones(1, COLS, dtype=torch.bool)), d[None], limits)[0]
        out = emulate(_token_major(ids[0]), _token_major(picks[0]), _token_major(drafts[0]), state0[0], lay)
        assert torch.equal(out["sel"].reshape(-1).long() + 1, torch.as_tensor(result.kept))


def test_accept_state_columns_leave_the_pack_fields_alone():
    state = state_rows(torch.tensor([[5, 6, 7, 8]]), torch.tensor([[True, False, True, True]]))
    out = accept_state(state, torch.tensor([[2, -1, 0, 3]]), torch.tensor([[9, 9, 9, 9]]))
    for col in (POS, TAKES, *range(FLAGS_AT, STATE_WIDTH)):
        assert torch.equal(out[..., col], state[..., col])
    assert torch.equal(out[0, 2, DRAFTS_AT : DRAFTS_AT + COLS], torch.tensor([3.0, 0.0, 1.0, 4.0]))  # drafts + 1
