# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.qwen38_flash_next.tt.trace_prefill import SparsePrefillTraceController


class FakeModel:
    rows = 8

    def __init__(self):
        self.calls = []

    def prefill_chunk_persistent(self, tokens, start, inputs, valid_len=None):
        self.calls.append(("persistent", start, tokens.shape[1], valid_len))
        return start

    def _prefill_chunk(self, tokens, start, valid_len=None):
        self.calls.append(("eager", start, tokens.shape[1], valid_len))
        return start


class FakeInputs:
    def __init__(self, model):
        self.model = model
        self.chunk_size = 2048


def test_sequence_with_short_final_chunk():
    model = FakeModel()
    controller = SparsePrefillTraceController(model)

    tokens = torch.zeros(8, 4224, dtype=torch.long)

    result = controller.run_sequence(
        tokens,
        FakeInputs(model),
        cache_capacity=4224,
        valid_tokens=4200,
    )

    assert result == [0, 2048, 4096]
    assert model.calls == [
        ("persistent", 0, 2048, 2048),
        ("persistent", 2048, 2048, 2048),
        ("eager", 4096, 128, 104),
    ]
    assert controller.position_tracker.position == 4200
    assert controller.chunks_executed == 3


def test_sequence_rejects_small_cache(expect_error):
    model = FakeModel()
    controller = SparsePrefillTraceController(model)

    with expect_error(ValueError, "chunk exceeds cache capacity"):
        controller.run_sequence(
            torch.zeros(8, 4224, dtype=torch.long),
            FakeInputs(model),
            cache_capacity=4096,
        )

    assert model.calls == []


def test_sequence_rejects_reuse_without_reset(expect_error):
    model = FakeModel()
    controller = SparsePrefillTraceController(model)

    controller.run_sequence(
        torch.zeros(8, 2048, dtype=torch.long),
        FakeInputs(model),
        cache_capacity=2048,
    )

    with expect_error(RuntimeError, "controller must be reset"):
        controller.run_sequence(
            torch.zeros(8, 2048, dtype=torch.long),
            FakeInputs(model),
            cache_capacity=2048,
        )
