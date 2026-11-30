# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""VerifyInputs.state_at: where set t's state row starts in a verify step's device row, with the chip rows
(QWEN38_VERIFY_CHIP_ROWS, VerifyChipRowLayout) and with the written rows; the accept on device slices set 0's state row
there. The chip rows leave VerifyInputs.layout unset, so reading it there crashed the speculative warm-up. Host-only."""

from types import SimpleNamespace

import models.demos.qwen38_flash_next.tt.model as model_module
from models.demos.qwen38_flash_next.tt.decode_pack_device import STATE_WIDTH
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.slots import VerifyChipRowLayout, VerifyInputs, verify_set_layout


def _chip_inputs(n=4, cols=4):
    inputs = VerifyInputs(n)
    inputs.chip_layout = VerifyChipRowLayout(n, cols, STATE_WIDTH, ((1, 64),))
    inputs.tensor = object()  # written
    return inputs


def test_state_at_of_chip_rows_and_of_written_rows():
    chip = _chip_inputs()
    assert chip.layout is None, "the chip rows do not lay out the written row"
    assert [chip.state_at(t) for t in range(4)] == [chip.chip_layout.state_at(t) for t in range(4)]
    rows = VerifyInputs(4)
    rows.tensor, rows.layout = object(), verify_set_layout(96, 64, 4)
    assert [rows.state_at(t) for t in range(4)] == [at for at, _ in rows.layout]


def test_the_accept_on_device_slices_set_0s_state_row_of_chip_rows(monkeypatch):
    sliced = []
    monkeypatch.setattr(model_module.ttnn, "slice", lambda t, start, end: sliced.append((start, end)) or object())
    monkeypatch.setattr(model_module, "accept_device", lambda ops, ids, picks, drafts, state, lay: {"stop": True})
    inputs = _chip_inputs()
    ops = SimpleNamespace(owned=[])
    model = SimpleNamespace(gdn_selection=object(), accept_layout=lambda k: None, accept_ops=lambda k: ops)
    try:
        Qwen38FlashNextModel.accept_verify_device(model, inputs, None, None, None, 3)
    except KeyError:  # past the slice: accept_device's stand-in returns no outputs
        pass
    at = inputs.chip_layout.state_at(0)
    assert sliced[0] == ((0, 0, 0, at), (1, 1, 1, at + STATE_WIDTH))
