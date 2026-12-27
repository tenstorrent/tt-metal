# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: a traced packed forward adds one capture per real-chunk count below forward_chunks only while the free
trace region still holds a full capture; the counts left without one replay the full capture."""

from types import SimpleNamespace

import pytest

from models.demos.deepseek_v3_d_p.tt import tt_prefill_runtime as runtime_module
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

MB = 2**20


class _Region:
    def __init__(self, size):
        self.size, self.used = size, 0


class _Controller:
    """A capture that takes ``size`` bytes of the shared region; trace_bytes() is the whole region in use, as
    SubDeviceTraceController.trace_bytes() reads it."""

    num_segments = 1

    def __init__(self, region, size):
        self.region, self.size = region, size

    def begin_capture(self):
        pass

    def end_capture(self):
        self.region.used += self.size

    def trace_bytes(self):
        return self.region.used


def _mla(rows, cutoff):
    return SimpleNamespace(
        _full_layers_from=cutoff,
        _sparse_kv_gather_buffer=SimpleNamespace(shape=(1, 1, rows, 1)),
        _sparse_kv_gather_spec={"seq_len": 8},
    )


def _capture(monkeypatch, region_mb, full_mb, partial_mb, used_before_mb=0, planner=None, cutoff=None, max_seq_len=8):
    region = _Region(region_mb * MB)
    region.used = used_before_mb * MB  # e.g. another capture made earlier on the device
    rt = object.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(
        forward_chunks=4,
        use_trace=True,
        num_layers=1,
        is_last_rank=True,
        chunk_size=1,
        max_seq_len=max_seq_len,
        num_users=1,
    )
    rt.mtp_predictor = None
    rt._on_layer_complete = None
    rt.mesh_device = SimpleNamespace(num_program_cache_entries=lambda: 0)
    mla = _mla(rows=max(4, cutoff or 0), cutoff=cutoff)
    rt.model = SimpleNamespace(
        layers=[SimpleNamespace(mla=mla)],
        packed_trace_skips_empty_positions=True,
        set_trace_controller=lambda c: None,
        last_indexer_indices=None,
    )
    rt._controller = _Controller(region, full_mb * MB)
    rt._trace_d2h_service = None
    rt._trace_output = None
    rt._trace_indices_out = None
    rt._controllers_by_real_count = {}
    rt._forward_traced = lambda kv: None
    rt._forward_traced_with_empty_tail = lambda kv, real, capture: None
    # (one contiguous region: its largest free run is all of its free space)
    view = lambda mesh, kind: SimpleNamespace(
        num_banks=1,
        total_bytes_free_per_bank=region.size - region.used,
        largest_contiguous_bytes_free_per_bank=region.size - region.used,
    )
    monkeypatch.setattr(runtime_module.ttnn, "get_memory_view", view)
    monkeypatch.setattr(runtime_module.ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(runtime_module, "SubDeviceTraceController", lambda mesh: _Controller(region, partial_mb * MB))
    ccl = SimpleNamespace(
        set_shared_rs_input_keepalive=lambda t: None,
        sparse_kv_dispatch_planner=planner,
    )
    monkeypatch.setattr(runtime_module, "get_tt_ccl", lambda mesh: ccl)
    rt._dispatch_captures = None
    rt._trace_captured = False
    rt.capture_trace(None)
    return rt


@pytest.mark.parametrize(
    "region_mb, full_mb, partial_mb, used_before_mb, counts",
    [
        (100, 40, 10, 0, [1, 2, 3]),  # 40 MB left before the last capture: still one full capture's worth
        (100, 40, 25, 0, [1]),  # 35 MB left after the first: the 2- and 3-real forwards replay the full capture
        (100, 20, 10, 30, [1, 2, 3]),  # region used before the full capture is not part of the full capture
        (40, 40, 10, 0, []),
    ],
)
def test_captures_stop_when_the_region_cannot_hold_a_full_capture(
    monkeypatch, region_mb, full_mb, partial_mb, used_before_mb, counts
):
    rt = _capture(monkeypatch, region_mb, full_mb, partial_mb, used_before_mb)
    assert sorted(rt._controllers_by_real_count) == counts


def test_capture_only_reachable_occupancies(monkeypatch):
    rt = _capture(monkeypatch, 100, 20, 10, max_seq_len=1)
    assert rt._trace_captured and list(rt._controllers_by_real_count) == [1]


def test_the_full_dispatching_capture_comes_before_the_optional_ones(monkeypatch):
    """Past the cutoff the bounded gather buffer holds no prefix, so the full capture with full layers dispatching is
    required: it takes its room before the gathering partial captures, which then take what is left, and the
    dispatching partial ones after them."""
    planner = SimpleNamespace(full_layers_dispatch=False)
    # 40 MB full, 10 MB dispatching: 50 MB left, two gathering partials, then two dispatching partials
    rt = _capture(monkeypatch, 100, 40, 10, planner=planner, cutoff=2)
    assert sorted(rt._controllers_by_real_count) == [1, 2]
    assert sorted(rt._dispatch_captures[1]) == [1, 2]


def test_runtimes_sharing_a_planner_keep_their_own_dispatch_cutoffs(monkeypatch):
    planner = SimpleNamespace(full_layers_dispatch=False)
    early = _capture(monkeypatch, 160, 40, 10, planner=planner, cutoff=2)
    late = _capture(monkeypatch, 160, 40, 10, planner=planner, cutoff=6)
    shared = _capture(monkeypatch, 160, 40, 10, planner=planner)
    assert shared._dispatch_captures is None
    assert not planner.full_layers_dispatch
    # A start beyond the early runtime's four-row buffer must still dispatch after the other captures.
    assert early._replays_dispatching(5)
    assert not late._replays_dispatching(5)
    assert late._replays_dispatching(6)


def test_no_dispatch_capture_when_only_a_ragged_chunk_can_reach_the_cutoff():
    rt = object.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(chunk_size=2, max_seq_len=8)
    rt.model = SimpleNamespace(layers=[SimpleNamespace(mla=_mla(8, 7))])
    assert not rt._dispatch_capture_possible(MB)


def test_bounded_gather_is_read_from_this_models_full_layers():
    """Only this model's full layers with the cutoff decide whether its gathering capture holds no long prefix."""
    rt = object.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(chunk_size=1, max_seq_len=8)
    shared = SimpleNamespace(mla=_mla(4, None))
    unbounded = SimpleNamespace(mla=_mla(8, 2))
    rt.model = SimpleNamespace(layers=[SimpleNamespace(), shared, unbounded])
    assert not rt._full_layer_gather_buffer_bounded()  # a shared layer's smaller buffer does not count
    rt.model.layers.append(SimpleNamespace(mla=_mla(4, 2)))
    assert rt._full_layer_gather_buffer_bounded()
    # Kimi K3: the block's attention wraps the ttMLA (TtK3MlaAttention.mla)
    kimi = SimpleNamespace(attention=SimpleNamespace(mla=_mla(4, 2)))
    rt.model.layers = [unbounded, kimi]
    assert rt._full_layer_gather_buffer_bounded()


def test_dispatch_capture_required_when_only_mtp_has_a_full_indexer(expect_error):
    """A GLM-5.3 last rank can have only shared trunk layers and a full MTP block."""
    rt = object.__new__(TtPrefillRuntime)
    rt.config = SimpleNamespace(chunk_size=1, max_seq_len=8)
    rt.model = object.__new__(TtPrefillTransformer)
    rt.model.layers = [SimpleNamespace(mla=_mla(4, None))]
    mtp_mla = _mla(4, 2)
    rt.mtp_predictor = SimpleNamespace(module=SimpleNamespace(layer=SimpleNamespace(mla=mtp_mla)))
    rt.model.mtp_predictor = rt.mtp_predictor
    rt._trace_output = rt._trace_indices_out = None
    rt._trace_room = lambda: 0

    rt._full_layer_gathers_bounded = rt._full_layer_gather_buffer_bounded()
    with expect_error(RuntimeError, "PREFILL_TRACE_REGION_SIZE"):
        rt._dispatch_capture_possible(MB)


@pytest.mark.parametrize(
    "bounded, start, dispatching",
    [(True, None, True), (False, None, False), (True, 0, False), (True, 8, True), (False, 8, True)],
)
def test_a_chunk_without_a_host_start_replays_dispatching_when_bounded(bounded, start, dispatching):
    """One-chunk replay: the start decides on the host; with the start only on device, the dispatching capture when
    the gather buffer may hold too few rows for the prefix."""
    rt = object.__new__(TtPrefillRuntime)
    rt._dispatch_captures = (object(), {})
    rt._full_layer_gathers_bounded = bounded
    rt.config = SimpleNamespace(chunk_size=1, max_seq_len=16)
    rt.model = SimpleNamespace(layers=[SimpleNamespace(mla=SimpleNamespace(_full_layers_from=8))])
    assert rt._replays_dispatching(start) == dispatching
    rt._dispatch_captures = None
    assert not rt._replays_dispatching(start)
