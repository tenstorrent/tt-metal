# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The KV pad-zero and migration ack, exercised on host with both transports faked.

`zero_pad_and_ack` was lifted verbatim out of `TtPrefillBlock.forward` so Kimi-K3 — whose blocks are
not that class, because only 24 of its 93 layers write KV — can hand off to migration through the
same code instead of a second copy. The move is mechanical, but what it moved is not: two ack
transports with different flush requirements, a layout guard that silently skips the zero for sparse
caches, and two argument forms for the zero op depending on whether the caller is traced.

None of that needs a device to pin. The op and the sync are the only two things it touches, so
faking them turns the whole decision tree into a host test — which is worth having, because the
failure mode of getting it wrong is a migration worker copying pre-zero data, and that surfaces as
a rare wrong answer downstream rather than an error here.
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tt.kv_ack import zero_pad_and_ack


class _Recorder:
    """Stands in for `zero_padded_kv_cache` and `synchronize_device`."""

    def __init__(self):
        self.zero_calls = []
        self.zero_kwargs = []
        self.syncs = 0
        self.socket_syncs = []

    def install(self, monkeypatch):
        monkeypatch.setattr(
            ttnn.experimental.deepseek_prefill,
            "zero_padded_kv_cache",
            lambda *args, **kwargs: (self.zero_calls.append(args), self.zero_kwargs.append(kwargs)),
        )
        monkeypatch.setattr(
            ttnn.experimental.deepseek_prefill,
            "outbound_socket_service_sync",
            lambda service, metadata=None: self.socket_syncs.append((service, metadata)),
        )
        monkeypatch.setattr(ttnn, "synchronize_device", lambda device: setattr(self, "syncs", self.syncs + 1))


def _cache(layout=ttnn.TILE_LAYOUT):
    return SimpleNamespace(storage=SimpleNamespace(layout=layout))


def _call(**overrides):
    args = dict(
        kvpe_cache=_cache(),
        mesh_device="MESH",
        cache_layer_idx=2,
        cache_user_id=1,
        layer_num=6,
        sp_factor=8,
        sp_axis=0,
        global_layer_idx=23,
        seq_len_local=640,
        actual_end=5000,
        metadata=None,
        d2h_service=None,
        metadata_msg=None,
        on_layer_complete=None,
        trace_controller=None,
    )
    args.update(overrides)
    return args


def test_no_transport_is_a_no_op(monkeypatch):
    """Safe to call unconditionally: a block with no migration engine wired does nothing."""
    rec = _Recorder()
    rec.install(monkeypatch)
    zero_pad_and_ack(**_call())
    assert rec.zero_calls == [] and rec.syncs == 0 and rec.socket_syncs == []


def test_host_callback_flushes_before_acking(monkeypatch):
    """The pipeline transport is a HOST callback, so the zero must be flushed first.

    The migration worker reads the cache over NoC out-of-band from the ttnn queue; without the sync
    it can copy pre-zero data. The ack carries the GLOBAL layer index, because the scheduler orders
    acks across pipeline ranks.
    """
    rec = _Recorder()
    rec.install(monkeypatch)
    acked = []
    zero_pad_and_ack(**_call(on_layer_complete=acked.append))

    assert len(rec.zero_calls) == 1
    assert rec.syncs == 1, "host-callback ack must be preceded by a device sync"
    assert acked == [23], "the ack carries the global layer index, not the cache slot"


def test_device_ack_needs_no_sync(monkeypatch):
    """The d2h transport enqueues its ack on the same queue, so zero-completion is implied."""
    rec = _Recorder()
    rec.install(monkeypatch)
    zero_pad_and_ack(**_call(d2h_service="SVC", metadata_msg="REC"))

    assert len(rec.zero_calls) == 1
    assert rec.socket_syncs == [("SVC", "REC")]
    assert rec.syncs == 0, "the device-op ack must NOT force a host sync"


def test_trace_controller_takes_precedence_only_with_an_ack(monkeypatch):
    """A controller without an ack callback is the test path and must not swallow the ack."""
    rec = _Recorder()
    rec.install(monkeypatch)

    acked, controller_acks = [], []
    live = SimpleNamespace(has_layer_ack=lambda: True, layer_ack=controller_acks.append)
    zero_pad_and_ack(**_call(on_layer_complete=acked.append, trace_controller=live))
    assert controller_acks == [23] and acked == [] and rec.syncs == 0

    inert = SimpleNamespace(has_layer_ack=lambda: False, layer_ack=controller_acks.append)
    zero_pad_and_ack(**_call(on_layer_complete=acked.append, trace_controller=inert))
    assert acked == [23] and rec.syncs == 1


def test_row_major_cache_skips_the_zero_but_still_acks(monkeypatch):
    """A DSA-sparse cache is ROW_MAJOR and the zero op asserts TILE, so the zero is skipped.

    The ack is not: migration still needs to know the layer is done.
    """
    rec = _Recorder()
    rec.install(monkeypatch)
    acked = []
    zero_pad_and_ack(**_call(kvpe_cache=_cache(ttnn.ROW_MAJOR_LAYOUT), on_layer_complete=acked.append))

    assert rec.zero_calls == [], "the zero op is TILE-only and must be skipped for a sparse cache"
    assert acked == [23]


@pytest.mark.parametrize(
    "sp_axis,sp_factor,seq_len_local",
    [
        pytest.param(0, 8, 640, id="8x4-sp0"),
        pytest.param(0, 4, 1280, id="4x4"),
    ],
)
def test_metadata_and_scalar_forms_pass_different_arguments(monkeypatch, sp_axis, sp_factor, seq_len_local):
    """Traced callers pass on-device 1-element tensors; eager callers pass Python scalars. Both forward
    the stage's SP axis, which the zero op needs to find each chip's row of the sequence."""
    rec = _Recorder()
    rec.install(monkeypatch)
    stage = dict(sp_axis=sp_axis, sp_factor=sp_factor, seq_len_local=seq_len_local)

    zero_pad_and_ack(**_call(**stage, on_layer_complete=lambda _idx: None))
    scalar_args = rec.zero_calls[-1]
    assert scalar_args[1:] == (1, 2, 6, 5000, 5120, sp_axis)
    assert rec.zero_kwargs[-1] == {"tp_axis": None}

    tp_axis = 1 - sp_axis
    zero_pad_and_ack(**_call(**stage, tp_axis=tp_axis, on_layer_complete=lambda _idx: None))
    assert rec.zero_calls[-1] == scalar_args and rec.zero_kwargs[-1] == {"tp_axis": tp_axis}

    zero_pad_and_ack(**_call(**stage, metadata=("SLOT", "START", "END"), on_layer_complete=lambda _idx: None))
    traced_args = rec.zero_calls[-1]
    assert traced_args[1:] == ("SLOT", "END", 2, 6, 5120, sp_axis), "traced form reads slot and end on device"
    assert rec.zero_kwargs[-1] == {"tp_axis": None}


def test_missing_end_and_metadata_is_rejected(expect_error):
    """Without either, the zero has no idea where the pad window starts."""
    with expect_error(AssertionError, "actual_end or metadata required"):
        zero_pad_and_ack(**_call(actual_end=None, on_layer_complete=lambda _idx: None))


def test_d2h_without_metadata_msg_is_rejected(expect_error):
    with expect_error(AssertionError, "metadata_msg required"):
        zero_pad_and_ack(**_call(d2h_service="SVC", metadata_msg=None))


def _mla_layer(rt, state, log):
    from models.demos.deepseek_v3_d_p.tt.kv_ack import send_layer_ack

    def forward(x, *args, chunks=None, on_layer_complete=None, metadata=None, **kw):
        width = rt.config.forward_chunks
        records = [kw.get("metadata_msg")] if width == 1 else kw.get("ack_records")
        if metadata is not None and records:
            fields = [metadata] if width == 1 else metadata
            padding = records[0] if width == 1 else kw["padding_config"].forward_metadata
            log.metadata = ([(m.scalars, r) for m, r in zip(fields, records, strict=True)], padding)
        for lane in range(kw.get("active_chunks") or width):
            if chunks and chunks[lane].is_empty:
                continue
            log.events.append(("write", lane))
            if kw.get("d2h_service") is None and on_layer_complete is None:
                continue
            complete = on_layer_complete
            if complete and width > 1:
                complete = lambda i, c=chunks[lane]: on_layer_complete(i, c)
            send_layer_ack(
                mesh_device=rt.mesh_device,
                global_layer_idx=3,
                d2h_service=kw.get("d2h_service"),
                metadata_msg=records[lane] if records else None,
                on_layer_complete=complete,
                trace_controller=None,
            )
        return x

    return SimpleNamespace(forward=forward, forward_packed=forward)


def _completion_stage(name, width, monkeypatch, *, trace):
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case
    from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import HybridKvCaches
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

    case = get_case(name)
    if path := getattr(case, "CONFIG", None):
        monkeypatch.setenv("PREFILL_HF_MODEL", str(path))
    cls = case.completion_runtime()
    cfg = TtPrefillRuntimeConfig(
        num_layers=4,
        max_seq_len=2560 * 410,
        num_users=16,
        model_cfg=get_adapter(name).model_config,
        chunk_size=2560,
        forward_tokens_budget=2560 * width,
        use_trace=trace,
        is_first_rank=True,
        is_last_rank=False,
    )
    monkeypatch.setattr(cls, "_build_model", lambda self, sd: None)
    rt = cls(object(), None, {}, cfg)
    state = HybridKvCaches(None, None)
    log = SimpleNamespace(events=[], placeholder=None, chunks=None, register_early=False)
    rt.model = getattr(case, "completion_layer", _mla_layer)(rt, state, log)
    rt.model_built = True
    rt.model.traced_media = None
    rt.model.packed_trace_skips_empty_positions = getattr(cls.MODEL_CLS, "packed_trace_skips_empty_positions", False)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: log.events.append("sync"))
    monkeypatch.setattr(ttnn, "deallocate", lambda _: None)
    monkeypatch.setattr(
        ttnn.experimental.deepseek_prefill,
        "outbound_socket_service_sync",
        lambda dst, metadata: log.events.append((dst, metadata)),
    )
    return rt, state, log


_ACK_CASES = [("mistral_large_4", 1), ("kimi_k3_1", 4), ("mistral_5_flash", 1), ("mistral_5_flash", 4)]


def _submit(rt, state, chunks, **kwargs):
    if len(chunks) > 1:
        return rt.prefill_forward(None, state, chunks, **kwargs)
    (c,) = chunks
    return rt.prefill_chunk(
        None, state, slot_id=c.slot_id, actual_start=c.actual_start, actual_end=c.actual_end, **kwargs
    )


@pytest.mark.parametrize("model,width", _ACK_CASES)
def test_eager_ack_records(model, width, monkeypatch):
    from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK
    from models.demos.common.prefill.tests.producer_inputs import mixed_continuation

    rt, state, log = _completion_stage(model, width, monkeypatch, trace=False)
    rt.compiled = True
    chunks = (mixed_continuation(rt.config.chunk_size) + [EMPTY_CHUNK])[:width]
    live = [c for c in chunks if not c.is_empty]

    rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: log.events.append(args)))
    _submit(rt, state, chunks)
    assert log.events == [
        event
        for i, c in enumerate(live)
        for event in (("write", i), "sync", (3, 4, c.slot_id, c.actual_start, c.actual_end))
    ]
    if hasattr(rt, "live_prefixes"):
        assert rt.live_prefixes == {c.slot_id: c.actual_end for c in live}
    rt.set_layer_completion_sink(None)
    service = object()
    log.events.clear()
    monkeypatch.setattr(rt, "_ensure_packed_ack_records", lambda: None)
    monkeypatch.setattr(rt, "_write_packed_ack_records", lambda batch: setattr(rt, "_packed_ack_records", batch))
    _submit(rt, state, chunks, d2h_service=service, metadata_msg=live[0])
    assert log.events == [event for i, c in enumerate(live) for event in (("write", i), (service, c))]


@pytest.mark.parametrize("model,width", _ACK_CASES)
def test_capture_uses_same_lane_for_state_and_completion(model, width, monkeypatch, expect_error):
    from models.demos.common.prefill.prefill_chunk import PrefillChunk

    rt, state, log = _completion_stage(model, width, monkeypatch, trace=True)
    rt._trace_input = object()
    service = object()
    metadata = [SimpleNamespace(scalars=object()) for _ in range(width)]
    records = [object() for _ in range(width)]
    if width == 1:
        rt._trace_metadata, rt._trace_metadata_msg = metadata[0], records[0]
        padding = records[0]
    else:
        with expect_error(AssertionError, "AFTER compile"):
            rt.set_d2h_ack_service(service)
        rt._packed_metadata, rt._packed_ack_records = metadata, records
        rt._packed_padding = SimpleNamespace(forward_metadata=object())
        padding = rt._packed_padding.forward_metadata
        assert rt._real_counts_with_empty_tail() == list(range(1, width))

    rt._controller = SimpleNamespace(has_layer_ack=lambda: False)
    if log.register_early:
        rt.set_d2h_ack_service(service)
    # The stage compile pass cannot put phantom completions in the socket.
    rt._forward_traced(state)
    assert log.events == [("write", i) for i in range(width)]
    rt.compiled = True
    if not log.register_early:
        rt.set_d2h_ack_service(service)
    for live in range(1, width + 1):
        log.events.clear()
        out = rt._forward_traced(state) if live == width else rt._forward_traced_packed(state, active_chunks=live)
        assert out is rt._trace_input
        assert log.metadata == ([(m.scalars, r) for m, r in zip(metadata, records, strict=True)], padding)
        assert log.events == [event for i in range(live) for event in (("write", i), (service, records[i]))]
        if log.chunks is not None:
            assert [c.is_empty for c in log.chunks] == [i >= live for i in range(width)]
            if width == 1:
                assert log.chunks == [log.placeholder]

    # Replay can only notify the service recorded at capture. Reject a replacement before the first write.
    rt._trace_captured = True
    log.events.clear()
    error = getattr(log, "wrong_service", (AssertionError, "pass the D2H layer-ack service"))
    with expect_error(*error):
        _submit(rt, state, [PrefillChunk(i, 0, 31) for i in range(width)], d2h_service=object(), metadata_msg=object())
    assert not log.events
