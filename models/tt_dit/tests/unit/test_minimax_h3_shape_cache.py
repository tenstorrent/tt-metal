# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU contract for the H3 denoise preamble's per-shape reuse: what counts as the same shape, when a
resident tensor is trusted to still hold its value, and what drops the reuse. No device."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ...pipelines.minimax_h3 import packing
from ...pipelines.minimax_h3 import pipeline_minimax_h3 as pipeline
from ...utils import tracing

KEY = ("shape",)
RUNG_TENSORS = ("rope_cos", "rope_sin", "adaln", "tsi", "assembly_idx")


@pytest.fixture
def tracers(monkeypatch):
    """The process's tracers, replaced by a list the test fills."""
    live = []
    monkeypatch.setattr(tracing.Tracer, "_instances", live)
    return live


def _layout(text_len=40, num_frames=124):
    return packing.build_packed_sequence(
        torch.ones(text_len, dtype=torch.long),
        packing.video_latent_num_frames(num_frames),
        768 // 16,
        1344 // 16,
        packing.audio_latent_num_frames(num_frames),
        (1, 2, 2),
        (),
    )


def _bound_state(names=RUNG_TENSORS):
    state = pipeline._BucketState(shape_key=KEY)
    for name in names:
        getattr(state, name).update(object(), traced=False)
    return state


def test_layout_digest_separates_shapes():
    assert _layout().digest() == _layout().digest()
    assert _layout(text_len=41).digest() != _layout().digest()
    assert _layout(num_frames=73).digest() != _layout().digest()
    retagged = _layout()
    retagged.token_tags = retagged.token_tags.clone()
    retagged.token_tags[0] += 1
    assert retagged.digest() != _layout().digest()


def test_state_tensor_keeps_value_only_when_bound_before_any_trace(tracers):
    state = tracing.StateTensor()
    assert not state.keeps_value

    tracers.append(SimpleNamespace(trace_captured=False))
    state.update(object(), traced=False)
    assert state.keeps_value
    # A trace captured later sees the buffer allocated, so its replay leaves it alone.
    tracers[0].trace_captured = True
    assert state.keeps_value

    state.update(object(), traced=False)  # rebound under a live trace: its replay may overwrite it
    assert not state.keeps_value

    tracers.clear()
    state.update(object(), traced=False)
    assert state.keeps_value
    state._data = None  # release() without a device
    assert not state.keeps_value


def test_bucket_state_holds_only_its_own_shape(tracers):
    assert not pipeline._BucketState().holds(KEY)

    state = _bound_state()
    assert state.holds(KEY)
    assert not state.holds(("other",))

    state.tile_rows = True  # the tile-row pair is in use but was never bound
    assert not state.holds(KEY)
    assert _bound_state((*RUNG_TENSORS, "adaln_tile_map", "adaln_expanded")).holds(KEY)


def test_bucket_state_does_not_hold_a_tensor_bound_under_a_live_trace(tracers):
    state = _bound_state()
    tracers.append(SimpleNamespace(trace_captured=True))
    state.tsi.update(object(), traced=False)
    assert not state.holds(KEY)


def test_tables_written_before_any_trace_keep_no_host_twin(tracers):
    state = _bound_state()
    state.keep(KEY, {"tsi": object()})
    assert state.holds(KEY)
    assert state.kept_tables(KEY) is None


def test_a_repeat_under_a_live_trace_uploads_the_host_tables_of_its_own_shape_only(tracers):
    tracers.append(SimpleNamespace(trace_captured=True))
    state, host = _bound_state(), {"tsi": object()}
    state.keep(KEY, host)
    assert not state.holds(KEY)
    assert state.kept_tables(KEY) is host
    assert state.kept_tables(("other",)) is None


def test_one_state_serving_two_kinds_in_turn_never_hands_one_the_other_tables(tracers):
    """The dynamic-length state takes a text clip, a first + last clip and a text clip again."""
    tracers.append(SimpleNamespace(trace_captured=True))
    text, first_last = ("text", 73728), ("first+last", 77824)
    state = _bound_state()
    for kind in (text, first_last, text, first_last):
        assert state.kept_tables(kind) is None  # the other kind's tables: this request rebuilds
        host = {"tsi": object()}
        state.keep(kind, host)
        assert state.kept_tables(kind) is host


@pytest.mark.parametrize("loaded", [True, False])
def test_weight_load_drops_the_shape_keys(monkeypatch, loaded):
    monkeypatch.setattr(pipeline.cache, "load_model", Mock())
    rung_state, request_state = pipeline._BucketState(shape_key=KEY), pipeline._BucketState(shape_key=KEY)
    rung_state.host_tables = host = {"tsi": object()}
    self = Mock(_buckets={8192: rung_state}, _request_state=request_state, _index_shape_key=KEY)
    self.mesh_device.shape = (4, 8)
    self._transformer.is_loaded.return_value = loaded

    pipeline.MiniMaxH3Pipeline._prepare_transformer(self)

    kept = KEY if loaded else None
    assert (rung_state.shape_key, request_state.shape_key, self._index_shape_key) == (kept, kept, kept)
    assert rung_state.kept_tables(KEY) is (host if loaded else None)
