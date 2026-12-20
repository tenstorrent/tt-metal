# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host checks of Flash sequencing. No assertions about numerical device results."""

from types import SimpleNamespace

import pytest

from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import runtime as R
from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import stage as S
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.schedule import SlotState


def test_stage_order(monkeypatch):
    events = []
    stage = S.FlashStage.__new__(S.FlashStage)
    stage.front = lambda ids, meta: (0, 0, 0, {1: 1, 14: 14})
    stage.sliding = lambda positions: False
    stage.compressed = lambda positions: True

    def block(i):
        def residual(x, pre, *, rows, attention, ffn):
            assert x == pre == i
            assert rows == (i if i in (1, 14) else None)
            assert ffn(attention(x)) == i + 1
            return x + 1, pre + 1

        def attention(x, rope, meta, **kwargs):
            assert rope == (i >= 2)
            events.append(("attention", i))
            return x

        def experts(x, positions):
            events.append(("experts", i))
            return x + 1

        attention.window = SimpleNamespace(cache=i)
        return residual, attention, experts

    stage.blocks = [block(i) for i in range(20)]
    stage.head = lambda x, pre, angles, pos: (x, pre)
    stage.terminal_history = SimpleNamespace(write=lambda kv, keys, meta: keys, active_kv=20)

    def history(layer, meta, kv, keys):
        assert layer == kv == keys == 20
        events.append(("history", layer))

    stage.served = SimpleNamespace(window=lambda i, meta, ring: events.append(("snapshot", ring)), history=history)
    monkeypatch.setattr(S, "bfp4_round_trip", lambda x: x)
    stage(None, None, on_ready=lambda i: events.append(("ack", i)))
    assert events == [(op, i) for i in range(20) for op in ("attention", "experts", "snapshot", "ack")] + [
        ("history", 20)
    ] + [("ack", i) for i in range(20, 40)]


@pytest.mark.parametrize("traced", [False, True])
def test_runtime_sequence(monkeypatch, traced):
    calls = []
    cache = SimpleNamespace(state=SlotState(2, 61440))

    class Model:
        served = cache

        def __call__(self, ids, record, on_ready):
            for layer in range(40):
                on_ready(layer)

    runtime = R.FlashRuntime(None, ".", SimpleNamespace(use_trace=traced))
    runtime.stage = Model()
    runtime.ids, runtime.record = object(), object()
    if traced:
        runtime.trace = 123
    monkeypatch.setattr(R.ttnn, "copy", lambda src, dst: calls.append(("copy", src, dst)))
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda mesh: calls.append("sync"))
    monkeypatch.setattr(R.ttnn, "execute_trace", lambda mesh, trace, **kwargs: calls.append(("trace", trace)))
    runtime.set_layer_completion_sink(
        SimpleNamespace(layers_completed=lambda i, j, s, a, b: calls.append((i, j, s, a, b)))
    )
    for slot, start, end in [(0, 0, 5120), (1, 0, 2536), (1, 2496, 6072), (0, 5120, 10240), (1, 0, 31)]:
        calls.clear()
        runtime.prefill_chunk("input", cache, slot_id=slot, actual_start=start, actual_end=end, metadata_msg="metadata")
        assert calls[:2] == [("copy", "metadata", runtime.record), ("copy", "input", runtime.ids)]
        expected = [(i, i + 1, slot, start, end) for i in range(40)]
        if traced:
            assert calls[2:] == [("trace", 123), "sync", *expected]
        else:
            assert calls[2:] == [entry for event in expected for entry in ("sync", event)] + ["sync"]
        assert cache.state.ends[slot] == end // 64 * 64
