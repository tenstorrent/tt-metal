# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.qwen38_flash_next.tt.trace_prefill import SparsePrefillTraceController


class FakeModel:
    rows = 8

    def __init__(self):
        self.calls = []

    def prefill_chunk_persistent(self, tokens, start, inputs, valid_len=None):
        self.calls.append((tokens, start, inputs, valid_len))
        return "eager"


class FakeInputs:
    chunk_size = 2048

    def __init__(self, model):
        self.model = model


class FakeCapture:
    def __init__(self):
        self.replays = 0
        self.released = False

    def replay(self, blocking=False):
        self.replays += 1
        return "traced"

    def release(self):
        self.released = True


def test_controller_defaults_to_eager():
    model = FakeModel()
    controller = SparsePrefillTraceController(model)
    result = controller.run_chunk(
        torch.zeros((8, 2048), dtype=torch.long),
        0,
        FakeInputs(controller.model),
    )

    assert result == "eager"
    assert len(model.calls) == 1


def test_controller_rejects_different_positions():
    controller = SparsePrefillTraceController(FakeModel())
    controller.capture = FakeCapture()
    controller.capture_start = 0
    controller.replay_enabled = True

    # Replay is disabled until all runtime capabilities are supported.
    assert not controller.can_replay(0)
    assert not controller.can_replay(2048)


def test_controller_rejects_different_valid_lengths():
    controller = SparsePrefillTraceController(FakeModel())
    controller.capture = FakeCapture()
    controller.capture_start = 0
    controller.capture_valid_len = 2048
    controller.replay_enabled = True

    # Matching position and length are insufficient without trace safety.
    assert not controller.can_replay(0, 2048)
    assert not controller.can_replay(0, 1024)


def test_controller_rejects_replay_without_capabilities():
    controller = SparsePrefillTraceController(FakeModel())
    controller.capture = FakeCapture()
    controller.capture_start = 0
    controller.capture_valid_len = 2048
    controller.replay_enabled = True

    assert not controller.capabilities.supports_multichunk_replay
    assert not controller.can_replay(0, 2048)


def test_controller_release():
    controller = SparsePrefillTraceController(FakeModel())
    capture = FakeCapture()
    controller.capture = capture
    controller.replay_enabled = True

    controller.release()

    assert capture.released
    assert controller.capture is None
    assert not controller.replay_enabled


def test_chunk_plan_2048():
    controller = SparsePrefillTraceController(FakeModel())

    chunks = controller.plan_chunks(2048)

    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].valid_len == 2048
    assert chunks[0].chunk_size == 2048


def test_chunk_plan_4096():
    controller = SparsePrefillTraceController(FakeModel())

    chunks = controller.plan_chunks(4096)

    assert len(chunks) == 2
    assert [c.start for c in chunks] == [0, 2048]
    assert [c.valid_len for c in chunks] == [2048, 2048]


def test_chunk_plan_final_partial():
    controller = SparsePrefillTraceController(FakeModel())

    chunks = controller.plan_chunks(
        total_tokens=4224,
        valid_tokens=4200,
    )

    assert len(chunks) == 3
    assert chunks[-1].start == 4096
    assert chunks[-1].chunk_size == 128
    assert chunks[-1].valid_len == 104


def test_trace_disabled_by_default():
    controller = SparsePrefillTraceController(FakeModel())

    controller.capture = FakeCapture()
    controller.capture_start = 0

    assert not controller.can_replay(0)


def test_eager_execution_counter():
    controller = SparsePrefillTraceController(FakeModel())

    result = controller.run_chunk(
        torch.zeros((8, 2048), dtype=torch.long),
        0,
        FakeInputs(controller.model),
    )

    assert result == "eager"
    assert controller.chunks_executed == 1
    assert controller.position_tracker.position == 2048
