# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


from models.demos.qwen38_flash_next.tt.prefill_runtime import (
    PrefillRuntimePosition,
    PrefillTraceKey,
    PrefillTraceRegistry,
)


class FakeCapture:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


def test_trace_key_distinguishes_positions():
    a = PrefillTraceKey(0, 2048, 2048, True)
    b = PrefillTraceKey(2048, 2048, 2048, True)
    assert a != b


def test_trace_key_distinguishes_partial_chunks():
    a = PrefillTraceKey(4096, 2048, 2048, True)
    b = PrefillTraceKey(4096, 2048, 104, True)
    assert a != b


def test_trace_key_from_position():
    position = PrefillRuntimePosition(2048, 2048, 2048)
    key = PrefillTraceKey.from_position(position)
    assert key.start == 2048
    assert key.chunk_size == 2048
    assert key.sparse_moe


def test_trace_registry_lookup_and_release():
    registry = PrefillTraceRegistry()
    key = PrefillTraceKey(0, 2048, 2048, True)
    capture = FakeCapture()

    registry.register(key, capture)

    assert registry.contains(key)
    assert registry.get(key) is capture

    registry.release()

    assert capture.released
    assert not registry.contains(key)


def test_trace_registry_rejects_duplicate(expect_error):
    registry = PrefillTraceRegistry()
    key = PrefillTraceKey(0, 2048, 2048, True)
    registry.register(key, FakeCapture())

    with expect_error(ValueError, "duplicate prefill trace key"):
        registry.register(key, FakeCapture())
