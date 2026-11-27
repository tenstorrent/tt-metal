# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A traced speculative step with its picks and MTP drafts merged on device (QWEN38_SPEC_DEVICE_FEEDBACK, on with the
device token feedback): host tests, no device.

- verify_picks_from_ids lays the device-merged ids out as verify_picks lays out the host-merged ones;
- SlotVerifyTrace.verify with device picks: the verify and MTP replays back to back, one wait, the picks and drafts
  read from the merged ids, no host write of the picks as the MTP head's ids; without: the host path as before.
The device merge itself on verify rows (n * cols rows per mesh row): the Galaxy tests traced == eager
(test_galaxy_speculative spec_b1, test_galaxy_mtp chain_gen), not run.
"""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt import spec_trace
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.spec_trace import SlotVerifyTrace

ROWS, COLS, K = 2, 4, 3


def _token_major(picks):
    """picks [rows, cols, n] -> the pass's rows [rows, n * cols], token-major (row t * cols + c)."""
    return picks.permute(0, 2, 1).reshape(ROWS, -1)


def test_device_merged_picks_have_the_host_merges_layout():
    picks = torch.arange(ROWS * COLS * (K + 1)).reshape(ROWS, COLS, K + 1)
    rows = _token_major(picks)
    model = SimpleNamespace(rows=ROWS, cols=COLS, _row_ids_host=lambda ids: rows, _greedy_host=lambda idx, val: rows)
    from_ids = Qwen38FlashNextModel.verify_picks_from_ids(model, "ids")
    from_candidates = Qwen38FlashNextModel.verify_picks(model, "idx", "val")
    assert torch.equal(from_ids, picks) and torch.equal(from_candidates, picks)


def _trace(monkeypatch, on_device, log):
    picks = torch.randint(0, 50, (ROWS, COLS, K + 1), generator=torch.Generator().manual_seed(1))
    drafts = picks + 1
    monkeypatch.setattr(
        spec_trace.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid))
    )
    monkeypatch.setattr(spec_trace.ttnn, "record_event", lambda mesh, cq: "event")
    monkeypatch.setattr(spec_trace.ttnn, "event_synchronize", lambda event: log.append(("wait",)))
    monkeypatch.setattr(
        spec_trace.ttnn, "copy_host_to_device_tensor", lambda host, dev, cq_id: log.append(("write ids", dev))
    )
    reads = {"picks ids": picks, "drafts ids": drafts, ("idx", "val"): picks, ("midx", "mval"): drafts}
    reads["both ids"] = (picks, drafts)
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        mesh=None,
        args=SimpleNamespace(max_seq_len=4096),
        slots=SimpleNamespace(position=torch.zeros(ROWS, COLS, dtype=torch.long), live=torch.ones(ROWS, COLS).bool()),
        decode_width=lambda active, positions: 512,
        verify_inputs=lambda tokens, active, inputs, width: log.append(("inputs",)) or [],
        verify_picks_from_ids=lambda ids: log.append(("read", ids)) or reads[ids],
        verify_picks_and_drafts_from_ids=lambda ids: log.append(("read", ids)) or reads[ids],
        verify_picks=lambda idx, val: log.append(("read", (idx, val))) or reads[(idx, val)],
        _token_ids=lambda tokens, on_device: "host ids",
    )
    model.verify_input_activity = Qwen38FlashNextModel.verify_input_activity.__get__(model)
    model.check_verify_positions = Qwen38FlashNextModel.check_verify_positions.__get__(model)
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k, trace.mtp = model, K, True
    trace.picks_on_device = on_device
    trace._pending, trace.replays, trace.step_times, trace.drafts = None, {}, deque(), None
    trace.traces = {
        512: {
            "inputs": None,
            "verify": "verify",
            "mtp": "mtp",
            "mtp_ids": "mtp ids",
            "outputs": ("idx", "val", "picks ids") if on_device else ("idx", "val"),
            "mtp_outputs": ("midx", "mval", "drafts ids", "both ids") if on_device else ("midx", "mval"),
        }
    }
    return trace, picks, drafts


@pytest.mark.parametrize("on_device", [True, False])
def test_traced_verify_reads_and_waits(monkeypatch, on_device):
    log = []
    trace, picks, drafts = _trace(monkeypatch, on_device, log)
    tokens = torch.zeros(ROWS, COLS, K + 1, dtype=torch.long)
    got = trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool))
    assert torch.equal(got, picks) and torch.equal(trace.drafts, drafts)
    names = [e[0] for e in log]
    if on_device:  # the head follows the verify replay with no host step between them
        assert names == ["inputs", "replay", "replay", "wait", "read"]  # one read: the picks' and drafts' ids stacked
        assert [e[1] for e in log if e[0] == "read"] == ["both ids"]
    else:  # the host merges the picks and writes them as the head's ids
        assert names == ["inputs", "replay", "wait", "read", "write ids", "replay", "wait", "read"]
    assert trace.step_times[-1]["mtp_ms"] == 0.0 or not on_device
    assert trace._pending is not None


def test_the_stacked_picks_and_drafts_read_as_two_reads_would(monkeypatch, expect_error):
    """verify_picks_and_drafts_from_ids: one [2, n * cols] tensor per chip (row 0 picks, row 1 drafts, token-major),
    composed over the mesh as (rows * 2, cols * m) -> the same (picks, drafts) as verify_picks_from_ids of each."""
    from models.demos.qwen38_flash_next.tt import model as model_module

    n = K + 1
    picks = torch.randint(0, 50, (ROWS, COLS, n), generator=torch.Generator().manual_seed(2))
    drafts = picks + 100
    per_row = torch.stack([_token_major(picks), _token_major(drafts)], dim=1)  # [rows, 2, n * cols]
    composed = per_row[:, :, None, :].expand(ROWS, 2, COLS, n * COLS).reshape(ROWS * 2, COLS * n * COLS)
    monkeypatch.setattr(model_module.ttnn, "ConcatMesh2dToTensor", lambda *a, **kw: None)
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda t, mesh_composer=None: composed)
    model = SimpleNamespace(rows=ROWS, cols=COLS, mesh=SimpleNamespace(shape=(ROWS, COLS)))
    model._row_chips_host = lambda t: None  # the every-chip read
    got_picks, got_drafts = Qwen38FlashNextModel.verify_picks_and_drafts_from_ids(
        model, SimpleNamespace(shape=(2, n * COLS))
    )
    assert torch.equal(got_picks, picks) and torch.equal(got_drafts, drafts)
    composed[ROWS * 2 - 1, 0] += 1  # a chip of the last row disagrees
    with expect_error(RuntimeError, "disagree"):
        Qwen38FlashNextModel.verify_picks_and_drafts_from_ids(model, SimpleNamespace(shape=(2, n * COLS)))


@pytest.mark.parametrize("k", [0, 1, 3, 7])
def test_the_device_merge_on_verify_rows_equals_the_host_merge(k):
    """The device merge (emulated op for op) on a verify pass's (k + 1) * cols rows per mesh row, ties included, gives
    the host merge's ids: the merge is per row, so the row count does not change it."""
    from models.demos.qwen38_flash_next.tt.model import greedy_merge_device_emulation, greedy_merge_host

    gen = torch.Generator().manual_seed(k)
    rows, part = (k + 1) * COLS, 1000
    idx = torch.randint(0, part, (ROWS, rows, COLS), generator=gen)
    val = torch.randint(-4, 4, (ROWS, rows, COLS), generator=gen).float()  # small range: many ties across chips
    assert torch.equal(greedy_merge_device_emulation(idx, val, part), greedy_merge_host(idx, val, part))
