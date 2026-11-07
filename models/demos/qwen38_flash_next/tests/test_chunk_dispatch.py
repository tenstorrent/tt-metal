# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.qwen38_flash_next.tt.prefill_runtime import PrefillChunkExecution
from models.demos.qwen38_flash_next.tt.trace_prefill import SparsePrefillTraceController


class FakeModel:
    rows = 8

    def __init__(self):
        self.calls = []

    def prefill_chunk_persistent(self, tokens, start, inputs, valid_len=None):
        self.calls.append(("persistent", start, tokens.shape[1], valid_len))
        return "persistent-result"

    def _prefill_chunk(self, tokens, start, valid_len=None):
        self.calls.append(("eager", start, tokens.shape[1], valid_len))
        return "eager-result"


class FakeInputs:
    def __init__(self, model, chunk_size=2048):
        self.model = model
        self.chunk_size = chunk_size


def test_full_chunk_uses_persistent_path():
    model = FakeModel()
    controller = SparsePrefillTraceController(model)
    inputs = FakeInputs(model)
    plan = PrefillChunkExecution(0, 2048, 2048, 2048, 4224)

    result = controller.run_planned_chunk(
        torch.zeros(8, 2048, dtype=torch.long),
        plan,
        inputs,
    )

    assert result == "persistent-result"
    assert model.calls == [("persistent", 0, 2048, 2048)]
    assert controller.position_tracker.position == 2048


def test_short_chunk_uses_eager_path():
    model = FakeModel()
    controller = SparsePrefillTraceController(model)
    controller.position_tracker.position = 4096
    plan = PrefillChunkExecution(4096, 128, 104, 2048, 4224)

    result = controller.run_planned_chunk(
        torch.zeros(8, 128, dtype=torch.long),
        plan,
    )

    assert result == "eager-result"
    assert model.calls == [("eager", 4096, 128, 104)]
    assert controller.position_tracker.position == 4200


def test_reject_missing_persistent_inputs(expect_error):
    model = FakeModel()
    controller = SparsePrefillTraceController(model)
    plan = PrefillChunkExecution(0, 2048, 2048, 2048, 4224)

    with expect_error(ValueError, "full-size chunk requires persistent inputs"):
        controller.run_planned_chunk(
            torch.zeros(8, 2048, dtype=torch.long),
            plan,
        )


def test_failed_chunk_does_not_advance():
    class FailingModel(FakeModel):
        def _prefill_chunk(self, tokens, start, valid_len=None):
            raise RuntimeError("device execution failed")

    model = FailingModel()
    controller = SparsePrefillTraceController(model)

    try:
        controller.run_short_chunk(
            torch.zeros(8, 128, dtype=torch.long),
            0,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected device execution failure")

    assert controller.position_tracker.position == 0
    assert controller.chunks_executed == 0
