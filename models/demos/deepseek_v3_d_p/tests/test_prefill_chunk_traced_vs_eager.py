# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Compare traced and eager activations and cache state on the two-stage Mistral profiles."""

import gc
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import stage_mesh_4x4
from models.demos.deepseek_v3_d_p.tests.prefill_cases import mistral_5_flash, mistral_large_4
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import TraceSchedule, full_moe_loop, metadata_msg

ML4_CHUNK = 2560


@stage_mesh_4x4(
    payload=mistral_large_4.ML4_FABRIC_PAYLOAD,
    l1_small_size=mistral_large_4.STAGE.small_l1,
    name="torus-x-4x4",
    trace_region_size=256 << 20,
)
def test_ml4_ssmax_traced_positions(mesh_device, device_params, monkeypatch):
    """Expose the exact query-scale operand at the model boundary, using the real compile, capture
    and chunk staging. Cover both reported offsets and a return to zero after a long request."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import (
        MistralLarge4Config,
        mistral_large_4_hf_config,
    )
    from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, ssmax_position_terms_host
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MAX_SEQ_LEN
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig

    def build_probe(runtime, state_dict):
        runtime.model = SimpleNamespace(
            rope_setup=RotarySetup(runtime.hf_config, mesh_device),
            set_trace_controller=lambda controller: None,
            forward=lambda *args, metadata, **kwargs: metadata.ssmax_terms,
        )
        runtime.model_built = True

    monkeypatch.setattr(TtPrefillRuntime, "_build_model", build_probe)
    config = TtPrefillRuntimeConfig(
        num_layers=1,
        mesh_shape=tuple(mesh_device.shape),
        chunk_size=ML4_CHUNK,
        max_seq_len=MAX_SEQ_LEN,
        model_cfg=MistralLarge4Config,
        use_trace=True,
        is_last_rank=False,
    )
    runtime = TtPrefillRuntime(mesh_device, mistral_large_4_hf_config(max_seq=MAX_SEQ_LEN), {}, config)
    caches = SimpleNamespace(kvpe=None, index=None)
    sp, tp = config.sp_factor, config.tp_factor
    local = ML4_CHUNK // sp
    try:
        runtime.compile(caches)
        runtime.capture_trace(caches)
        for start, end in [
            (32, 79),
            (2560, 5120),
            (31936, 32247),
            (32192, 32503),
            (MAX_SEQ_LEN - ML4_CHUNK - 32, MAX_SEQ_LEN - 33),
            # A runtime call can also pad beyond the cache, even though the common runner never does.
            (MAX_SEQ_LEN - 32, MAX_SEQ_LEN),
            (0, 1),
        ]:
            msg = metadata_msg(mesh_device, (1, start, end))
            out = runtime.prefill_chunk(
                runtime.make_chunk_input([0] * ML4_CHUNK), caches, 1, start, end, metadata_msg=msg
            )
            ttnn.deallocate(msg)
            shards = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            expected = ssmax_position_terms_host(start, sp, local).view(sp, 1, local, 2)
            assert torch.equal(shards.view(sp, tp, local, 2), expected.expand(-1, tp, -1, -1)), start
    finally:
        runtime.release_trace()


def _activation(out, rows):
    # The next replay overwrites the persistent output. Read all chips now, including every residual stream.
    host = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)])[..., :rows, :]
    assert host.shape[-2] == rows and torch.isfinite(host).all() and host.any()
    return host.contiguous().view(torch.uint8)


def _offset(batch, delta):
    return [c if c.is_empty else replace(c, slot_id=c.slot_id + delta) for c in batch]


def _allocation(mesh):
    ttnn.synchronize_device(mesh)
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return (view.total_bytes_allocated_per_bank, view.total_bytes_free_per_bank, mesh.num_program_cache_entries())


def _digest(tensor):
    # Bound host memory when comparing every field of a resident stage.
    return torch.tensor(list(hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).digest()), dtype=torch.uint8)


class _TraceDriver:
    """Capture once per runtime. Drive both modes through the serving API on exactly the same inputs."""

    def __init__(self, rt, state, inputs, read_state, schedule: TraceSchedule):
        self.rt, self.state, self.mesh = rt, state, rt.mesh_device
        self.inputs, self.read_state, self.schedule = inputs, read_state, schedule
        self.width = rt.config.forward_chunks
        self.rows = rt.config.chunk_size // rt.config.sp_factor
        self.ends = {}
        self.events = []
        self.compared = 0

    def _check(self, label, expected, actual):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda m: f"{label} {m}")
        self.compared += 1

    def _message(self, chunks):
        return metadata_msg(self.mesh, forward_metadata_words(chunks, self.width))

    def _capture(self):
        rt = self.rt
        if self.schedule.completion_layers:
            rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: self.events.append(args)))
        rt.capture_trace(self.state)
        self.programs = self.mesh.num_program_cache_entries()
        assert not self.events
        if self.schedule.dispatch_from is not None:
            assert rt._full_layers_from == self.schedule.dispatch_from and rt._dispatch_captures is not None
        if self.width > 1:
            counts = set(range(1, self.width))
            assert set(rt._controllers_by_real_count) == counts
            assert rt.capture_new_programs == dict.fromkeys(range(1, self.width + 1), 0)
            assert len({r.buffer_address() for r in rt._packed_ack_records}) == self.width
            if rt._dispatch_captures is not None:
                assert set(rt._dispatch_captures[1]) == counts

    def _forward(self, chunks, x, msg, *, eager=False, request_id=0):
        self.events.clear()
        rt = self.rt
        # Eager controls after the last replay may compile. Nothing may allocate a new program
        # between capture and any replay, including during the first replay itself.
        if not eager:
            assert self.mesh.num_program_cache_entries() == self.programs, chunks
        with patch.object(rt.config, "use_trace", not eager):
            if self.width == 1:
                (c,) = chunks
                out = rt.prefill_chunk(
                    x,
                    self.state,
                    slot_id=c.slot_id,
                    actual_start=c.actual_start,
                    actual_end=c.actual_end,
                    request_id=request_id,
                    metadata_msg=msg,
                )
                if self.schedule.completion_layers:
                    assert self.events == [
                        (i, i + 1, c.slot_id, c.actual_start, c.actual_end) for i in self.schedule.completion_layers
                    ]
            else:
                out = rt.prefill_forward(x, self.state, chunks, request_id=request_id, metadata_msg=msg)
        if not eager:
            assert self.mesh.num_program_cache_entries() == self.programs, chunks
        if hasattr(rt, "live_prefixes"):
            self.ends.update((c.slot_id, c.actual_end) for c in chunks if not c.is_empty)
            assert rt.live_prefixes == self.ends
        return out

    def _sequence(self, seq, pages, queued=None):
        make_inputs = [self.inputs(i, b) for i, b in enumerate(seq.batches)] if queued is None else None
        windows = seq.windows or {c.slot_id: (0, c.actual_end) for b in seq.batches for c in b if not c.is_empty}

        def snapshot(delta):
            return {
                (slot, key): value
                for slot, (start, end) in windows.items()
                for key, value in self.read_state(slot + delta, start, end).items()
            }

        outputs, states = {}, []
        for step, (mode, delta) in enumerate(seq.passes):
            assert mode in ("eager", "trace")
            eager = mode == "eager"
            for i, batch in enumerate(seq.batches):
                chunks = _offset(batch, delta)
                if queued is not None:
                    ids, msg = queued[i]
                    if eager:
                        x, msg = ids, None  # the control must construct its own padding metadata
                    else:
                        x = self.received
                        ttnn.copy(ids, x)
                        self.rt.stage_metadata(msg)
                else:
                    msg = pages[step % len(pages)]
                    ttnn.copy(self._message(chunks), msg)
                    x = make_inputs[i]()
                sample = seq.samples is None or i in seq.samples
                if sample and not eager and self.schedule.dispatch_from is not None:
                    dispatch = self.rt._dispatch_captures[0]
                    with patch.object(dispatch, "replay", wraps=dispatch.replay) as replay:
                        out = self._forward(chunks, x, msg, request_id=i)
                    assert replay.call_count == int(chunks[0].actual_start >= self.schedule.dispatch_from)
                else:
                    out = self._forward(chunks, x, msg, eager=eager, request_id=i)
                if sample:
                    live = sum(not c.is_empty for c in chunks)
                    host = _activation(out, live * self.rows)
                    if step == 0:
                        outputs[i] = host
                    else:
                        self._check(f"{mode} {chunks}", outputs[i], host)
                del out
            if queued is not None:
                # The next pass reuses the same slots from zero, so save their live state now.
                states.append(snapshot(delta))
        if not outputs:
            return
        if not states:
            # Disjoint slots allow a single bulk cache read after all four passes.
            states = [snapshot(delta) for _, delta in seq.passes]
        expected = states[0]
        assert expected
        for (mode, delta), actual in zip(seq.passes[1:], states[1:]):
            assert actual.keys() == expected.keys()
            for key, want in expected.items():
                self._check(f"{mode} offset={delta} {key}", want, actual[key])

    def _full_loop(self, batches, monkeypatch):
        """Compare prefix and fallback traces to full-loop controls with matching BF16 grouping."""
        rt = self.rt
        requests = {}
        for i, batch in enumerate(batches):
            live = sum(not c.is_empty for c in batch)
            requests[live] = batch, self.inputs(i, batch)(), self._message(batch)
        assert set(requests) == set(range(1, self.width + 1))

        def snapshot(live, out):
            chunks = requests[live][0]
            slot, end = chunks[0].slot_id, chunks[live - 1].actual_end
            result = {"residual": _digest(_activation(out, live * self.rows))}
            for layer, fields in self.read_state(slot, 0, end).items():
                for key, tensor in fields.items():
                    result[layer, key] = _digest(tensor)
            if self.schedule.state_fields is not None:
                assert len(result) - 1 == self.schedule.state_fields
            return result

        controls = {}
        for live, (chunks, x, msg) in requests.items():
            rt._stage_packed(ttnn.clone(x), chunks, msg)
            rt._write_packed_ack_records(chunks)
            controls[live, False] = snapshot(live, rt._forward_traced(self.state))
            # An odd prefix cannot use the fallback's grouped head.
            if live % 2:
                with full_moe_loop(monkeypatch, self.width, live):
                    controls[live, True] = snapshot(live, rt._forward_traced(self.state))
            else:
                controls[live, True] = controls[live, False]

        self._capture()
        received = rt.claim_persistent_input()
        assert received is not None
        choices = rt._controllers_by_real_count

        def replay(live, bounded):
            chunks, x, msg = requests[live]
            with patch.object(rt, "_controllers_by_real_count", choices if bounded else {}):
                ttnn.copy(x, received)
                return self._forward(chunks, received, msg)

        for live, bounded in controls:
            self._check(f"live={live} prefix={bounded}", controls[live, bounded], snapshot(live, replay(live, bounded)))
        # Queue both orders without per-call synchronization.
        before = _allocation(self.mesh)
        for i in range(9):
            for live in requests if i % 2 == 0 else reversed(requests):
                replay(live, bool(i % 2))
                replay(live, not bool(i % 2))
        assert before == _allocation(self.mesh)

    def run(self, monkeypatch):
        for name, (actual, expected) in (self.schedule.resources or {}).items():
            assert actual == expected, name
        if self.schedule.full_loop_batches is not None:
            self._full_loop(self.schedule.full_loop_batches, monkeypatch)
        elif self.schedule.wire_words:
            (seq,) = self.schedule.sequences
            queued = [(self.inputs(i, b)(), self._message(b)) for i, b in enumerate(seq.batches)]
            # Compare the real socket words on every TP column, including pad sentinels.
            for (ids, _), words in zip(queued, self.schedule.wire_words, strict=True):
                shape = (*self.mesh.shape, self.rows)
                actual = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(ids)])
                torch.testing.assert_close(actual.int().reshape(shape), words.expand(shape), rtol=0, atol=0)
            self.received = self.rt.claim_persistent_input()
            assert self.received is not None
            self._capture()
            self._sequence(seq, [], queued)
        else:
            # Reserve socket buffers before capture, then overwrite them in command-queue order.
            seed = [PrefillChunk(0, 0, self.rt.config.chunk_size)]
            pages = [self._message(seed) for _ in range(2)]
            ttnn.copy(*pages)
            self._capture()
            for seq in self.schedule.sequences:
                self._sequence(seq, pages)
        assert self.compared, "No controls were compared"
        return self.compared


@pytest.mark.parametrize(
    "mesh_device,device_params,stages",
    [*mistral_large_4.trace_cases(), *mistral_5_flash.trace_cases()],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 stage traces")
def test_traced_matches_eager(mesh_device, device_params, request, stages, monkeypatch):
    """Require exact equality on each live output and every corresponding state tensor."""
    mesh_device.enable_program_cache()
    assert (
        ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1_SMALL).total_bytes_per_bank
        == device_params["l1_small_size"]
    )
    count = 0
    for build in stages:
        with build(mesh_device, request) as stage:
            count += _TraceDriver(*stage).run(monkeypatch)
        del stage
        gc.collect()
    assert count
    logger.info("{} compared {} activations and state records", request.node.name, count)
