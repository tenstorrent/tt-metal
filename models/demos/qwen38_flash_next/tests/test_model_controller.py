# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.trace_prefill import SparsePrefillTraceController


class FakeModel:
    rows = 8

    prefill_with_controller = Qwen38FlashNextModel.prefill_with_controller

    def __init__(self, fail=False):
        self.fail = fail
        self.reset_count = 0
        self.calls = []

    def reset_state(self):
        self.reset_count += 1

    def prefill_chunk_persistent(self, tokens, start, inputs, valid_len=None):
        self.calls.append(("persistent", start, tokens.shape[1]))
        if self.fail:
            raise RuntimeError("simulated execution failure")
        return start

    def _prefill_chunk(self, tokens, start, valid_len=None):
        self.calls.append(("eager", start, tokens.shape[1]))
        return start


class FakeInputs:
    def __init__(self, model):
        self.model = model
        self.chunk_size = 2048


def test_model_controller_sequence():
    model = FakeModel()
    controller = SparsePrefillTraceController(model)

    results = model.prefill_with_controller(
        torch.zeros(8, 4224, dtype=torch.long),
        controller,
        FakeInputs(model),
        cache_capacity=4224,
        valid_tokens=4200,
    )

    assert results == [0, 2048, 4096]
    assert model.calls == [
        ("persistent", 0, 2048),
        ("persistent", 2048, 2048),
        ("eager", 4096, 128),
    ]
    assert model.reset_count == 1


def test_model_controller_resets_after_failure():
    model = FakeModel(fail=True)
    controller = SparsePrefillTraceController(model)

    try:
        model.prefill_with_controller(
            torch.zeros(8, 2048, dtype=torch.long),
            controller,
            FakeInputs(model),
            cache_capacity=2048,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected execution failure")

    assert model.reset_count == 2
    assert controller.position_tracker.position == 0
    assert controller.chunks_executed == 0


def test_model_controller_rejects_foreign_controller(expect_error):
    pass

    model = FakeModel()
    other_model = FakeModel()

    controller = SparsePrefillTraceController(other_model)
    inputs = FakeInputs(model)

    with expect_error(ValueError, "different model"):
        model.prefill_with_controller(
            torch.zeros(8, 2048, dtype=torch.long),
            controller,
            inputs,
            cache_capacity=2048,
        )

    assert model.reset_count == 0


def test_model_controller_two_full_chunks():
    model = FakeModel()
    controller = SparsePrefillTraceController(model)

    model.prefill_with_controller(
        torch.zeros(8, 4096, dtype=torch.long),
        controller,
        FakeInputs(model),
        cache_capacity=4096,
    )

    assert model.calls == [
        ("persistent", 0, 2048),
        ("persistent", 2048, 2048),
    ]
    assert controller.position_tracker.position == 4096
    assert controller.chunks_executed == 2
    assert model.reset_count == 1
