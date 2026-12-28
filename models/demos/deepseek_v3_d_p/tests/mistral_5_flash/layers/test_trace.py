# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verify F1 and F4 traces against eager execution on disjoint user slots."""

import hashlib
import json
import os
import statistics
import time
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words, pad_chunks
from models.demos.common.prefill.tests.producer_inputs import STAGE_LENGTHS, boundary_forwards, input_row, stage_wire
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import check_checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.dsa_data import check_dispatch_boundaries
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import allocation, read, resident_stack
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import (
    full_moe_loop,
    metadata_msg,
    traced_norm_resources,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import NAME, flash_stage_mesh
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH, SPARSE_DISPATCH_FROM
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids


@contextmanager
def _check_projections(layers, width):
    """Check the actual reduce-scatter programs during an existing cold eager pass."""
    # Per-head indexer projections use BF16 and HiFi2. The other projections read BFP8_B.
    expected = Counter()
    for layer in layers:
        if layer.dsa:
            expected.update(
                [(1408, n, "HiFi2") for n in (128, 1024, 32)] + [(1408, 8704, "HiFi4"), (2048, 5632, "HiFi4")]
            )
        else:
            expected[768, 5632, "HiFi3"] += 1
        if layer.ffn == "dense":
            expected[5632, 5632, "HiFi4"] += 1

    actual = Counter()

    def check(fn):
        def invoke(x, w, *args, **kwargs):
            y = fn(x, w, *args, **kwargs)
            plan = ttnn._ttnn.operations.experimental.ccl_experimental._matmul_reduce_scatter_prefill_last_plan()
            k, n = w.shape[-2], w.shape[-1]
            if (k, n) in shapes:
                assert x.shape[-2] == 640 and x.dtype == ttnn.bfloat16
                assert w.dtype == (ttnn.bfloat16 if n <= 1024 else ttnn.bfloat8_b)
                assert kwargs["cluster_axis"] == 1 and kwargs["num_links"] == 2
                assert all(t.dtype == ttnn.bfloat16 for t in (y if isinstance(y, (list, tuple)) else [y]))
                assert plan["schedule"] == "ring_balanced"
                if (k, n) == (1408, 8704):
                    # A packed residual in L1 can change QKV reduction order and slow the projection.
                    assert plan["kb"] == 11
                config = kwargs.get("compute_kernel_config")
                fidelity = ttnn.MathFidelity.HiFi2 if config is None else config.math_fidelity
                actual[k, n, fidelity.name] += 1
            return y

        return invoke

    shapes = {(k, n) for k, n, _ in expected}
    with ExitStack() as stack:
        for name in ("matmul_reduce_scatter_prefill", "matmul_reduce_scatter_prefill_split"):
            stack.enter_context(patch.object(ttnn.experimental, name, check(getattr(ttnn.experimental, name))))
        yield
    assert actual == {key: count * width for key, count in expected.items()}


def _eager_control(rt, state, x, chunks, metadata):
    # A program compiled after capture can allocate persistent buffers in
    # trace scratch. Catch it before the next replay overwrites those buffers.
    programs = rt.mesh_device.num_program_cache_entries()
    cold = all(c.actual_start == 0 and c.actual_end == CHUNK for c in chunks)
    with _check_projections(rt.model.layers, len(chunks)) if cold else nullcontext():
        result = rt._run(x, state, chunks, None, metadata)
    assert rt.mesh_device.num_program_cache_entries() == programs, chunks
    return result


def _check_endpoints(rt):
    """Exercise all three planes on the production embedding and the validation readout."""
    mesh, ref = rt.mesh_device, NemoChonkReference(rt.weights.ckpt, layers=[])
    vocab = ref.cfg["vocab_size"]
    ids = torch.randint(0, vocab, (CHUNK,), generator=torch.Generator().manual_seed(226))
    ids.view(4, -1)[:, :3] = torch.tensor([0, 11, vocab - 1])
    out = rt.model.embed(rt.make_forward_input([ids.tolist()], [0]))
    read_logit, gamma, weight = ref.head_weights()
    sample = torch.linspace(0, vocab - 1, 1024).long()
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.wide import reader_mix
    from models.demos.deepseek_v3_d_p.tt.projections import hifi4_fp32_config

    shape = tuple(mesh.shape)
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=shape, dims=(2, 3))
    mix = reader_mix(mesh, read_logit)
    compute = hifi4_fp32_config(mesh)
    assert compute.math_fidelity == ttnn.MathFidelity.HiFi4 and compute.fp32_dest_acc_en
    gamma_dev = ttnn.from_torch(
        gamma.bfloat16().reshape(1, 1, 1, -1),
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    projection = ttnn.from_torch(
        weight[sample].T.contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=shape, dims=(None, 1)),
    )

    def logits_for(x):
        hidden = ttnn.all_gather(mix(x), dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        norm = ttnn.rms_norm(hidden, weight=gamma_dev, epsilon=ref.eps, compute_kernel_config=compute)
        scores = ttnn.linear(norm, projection, dtype=ttnn.float32, compute_kernel_config=compute)
        return ttnn.to_torch(scores, mesh_composer=composer).reshape(-1, len(sample))

    streams = ttnn.to_torch(out, mesh_composer=composer)[0].transpose(0, 1)
    assert torch.equal(streams, rt.weights.embed_weight()[ids].unsqueeze(1).expand(-1, 3, -1))
    logits = logits_for(out)
    expected = ref.final_norm(streams.reshape(-1, ref.H).float()) @ weight[sample].float().T
    assert logits.dtype == torch.float32 and (logits - expected).norm() / expected.norm() <= 0.02
    end = CHUNK // shape[0]
    tile = ttnn.slice(out, [0, 0, end - ttnn.TILE_SIZE, 0], [1, out.shape[1], end, out.shape[-1]])
    last = logits_for(tile)[-1]
    assert last.isfinite().all() and last.argmax().item() == logits[-1].argmax().item()


@flash_stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(3600)
def test_f1_tail_dispatch(mesh_device, device_params, monkeypatch, expect_error):
    """Compare the short dispatch replay with eager on the same prefix, including a recycled slot."""
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9821)
    with resident_stack(mesh, monkeypatch, users=2) as (rt, state, read_state):
        meta = metadata_msg(mesh, (0, 0, CHUNK))
        rt.capture_trace(state)
        assert rt._full_layers_from == SPARSE_DISPATCH_FROM
        dispatch = rt._dispatch_captures[0]
        programs = mesh.num_program_cache_entries()

        def submit(slot, start, end, ids, *, eager=False):
            ttnn.copy(metadata_msg(mesh, (slot, start, end)), meta)
            x = rt.make_forward_input([ids], [start])
            if eager:
                return _eager_control(rt, state, x, [PrefillChunk(slot, start, end)], meta)
            return rt.prefill_chunk(x, state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=meta)

        # Leave stale data immediately after a recycled slot's first dispatch,
        # then populate a complete 1M prefix for the independent cache probes.
        probes = {0, 20 * CHUNK, 200 * CHUNK, (DEPTH // CHUNK - 1) * CHUNK}
        probes.update(SPARSE_DISPATCH_FROM + i * CHUNK for i in (-1, 0, 1))
        for stop in (SPARSE_DISPATCH_FROM + CHUNK, SPARSE_DISPATCH_FROM + 1, DEPTH):
            for start in range(0, stop, CHUNK):
                end = min(stop, start + CHUNK)
                ids = input_row(
                    torch.randint(2, rt.weights.cfg["vocab_size"], (end - start,), generator=generator).tolist()
                )
                if end < stop and (stop != DEPTH or start not in probes):
                    for slot in (0, 1):
                        submit(slot, start, end, ids)
                    continue

                control = submit(0, start, end, ids, eager=True)
                expected = read(control)
                del control
                with patch.object(dispatch, "replay", wraps=dispatch.replay) as replay:
                    result = submit(1, start, end, ids)
                assert replay.call_count == int(start >= SPARSE_DISPATCH_FROM)
                assert state.live_prefixes == {0: end, 1: end}
                assert mesh.num_program_cache_entries() == programs
                torch.testing.assert_close(read(result), expected, rtol=0, atol=0)
                for layer in rt.model.layers:
                    a, b = (read_state(layer.layer, slot, end, start=start) for slot in (0, 1))
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                del result
                print(f"Flash F1 start={start} end={end} dispatch={replay.called}", flush=True)
        # The forced, fixed-ID transport control can compile a program the
        # serving path never needs. Finish every replay before calling it.
        rt.release_captures()
        att = next(layer.attention for layer in rt.model.layers if layer.dsa)
        check_dispatch_boundaries(att, state, expect_error)


def _trace_schedule(width, before):
    """Slot IDs, initial offsets, final chunk length and distance to the eager controls."""
    if width == 1:
        for slot, control_slot, start, length in [
            (1, 3, 0, CHUNK),
            (0, 2, 0, CHUNK),
            (1, 3, CHUNK, CHUNK),
            (0, 2, CHUNK, 32),
            (0, 2, CHUNK + 32, CHUNK),
            (0, 2, 2 * CHUNK + 32, 17),
            (1, 3, 2 * CHUNK, CHUNK - 1),
            # Recycle a longer history and compare the new prompt plus one decode token with a fresh slot.
            (0, 4, 0, CHUNK),
            (0, 4, CHUNK, 1),
            (0, 2, 0, 1),
            (0, 2, 0, 159),
            (0, 2, 0, 128),
            (0, 2, 0, 193),
            (0, 2, 0, 1360),
            (1, 3, 0, CHUNK),
            (0, 2, 0, CHUNK),
        ]:
            yield [slot], start, length, control_slot - slot
        return
    for slots, start, tail in (
        ([0, 1, 2, 3], 0, CHUNK),
        ([0, 0, 1], CHUNK, CHUNK),
        ([3], CHUNK, CHUNK),
        ([1, 1, 1, 1], 0, CHUNK),
        ([0, 0, 2, 2], 0, CHUNK),
        ([0, 2], 2 * CHUNK, 32),
        ([2], 2 * CHUNK + 32, CHUNK),
        ([0], 3 * CHUNK, 1),
        ([2, 3, 0, 1], 0, CHUNK),
        ([3, 3, 3, 3], 0, CHUNK - 1),
        ([1, 1, 1, 1], 0, 1360),
        ([1, 1, 1], 0, 159),
        ([0, 1], 0, 128),
        ([0], 0, 1360),
        ([3, 3, 3, 1], 0, CHUNK),
        ([0, 0, 2, 3], 0, CHUNK),
        # Fill one slot to the chunk before the cutoff. A cold first lane then
        # shares a dispatch replay with three lanes spanning the switch.
        *(([1] * min(4, (before - p) // CHUNK), p, CHUNK) for p in range(0, before, 4 * CHUNK)),
        ([0, 1, 1, 1], {0: 0, 1: before}, CHUNK),
        # One live lane must reuse the dispatch program on a rotated restart.
        ([1], before + 3 * CHUNK, 32),
        ([1], before + 3 * CHUNK + 32, 1),
    ):
        yield slots, start, tail, 4


def trace_replay(mesh, request, width, check):
    """Trace full and partial forwards against disjoint eager slots, including a shorter prompt after reuse."""
    monkeypatch = request.getfixturevalue("monkeypatch")
    rng = torch.Generator().manual_seed(37880 + width)
    before = SPARSE_DISPATCH_FROM - CHUNK
    lengths = {}
    events = []
    with resident_stack(mesh, monkeypatch, users=5 if width == 1 else 8, width=width, packed_trace=True) as (
        rt,
        state,
        read_state,
    ):

        def message(batch):
            return metadata_msg(mesh, forward_metadata_words(batch, width))

        # Reserve both socket pages before capture. Subsequent eager calls must reuse them.
        if width == 1:
            _check_endpoints(rt)
        record = message([PrefillChunk(0, 0, CHUNK)])
        eager_record = message([PrefillChunk(2 if width == 1 else 4, 0, CHUNK)])
        if width == 1:
            rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: events.append(args)))
            rt.capture_trace(state)
            assert not events
        else:
            ccl = rt.model.layers[0].before.distributed.tt_ccl
            with traced_norm_resources(rt, ccl, CHUNK // mesh.shape[0], monkeypatch):
                rt.capture_trace(state)
            assert set(rt._controllers_by_real_count) == {1, 2, 3}
            if rt._dispatch_captures is not None:
                assert set(rt._dispatch_captures[1]) == {1, 2, 3}
            assert len({r.buffer_address() for r in rt._packed_ack_records}) == 4

        for slots, start, tail, delta in _trace_schedule(width, before):
            ids, chunks = [], []
            for lane, slot in enumerate(slots):
                length = tail if lane == len(slots) - 1 else CHUNK
                offset = (start[slot] if isinstance(start, dict) else start) + CHUNK * slots[:lane].count(slot)
                lengths[slot] = offset + length
                chunks.append(PrefillChunk(slot, offset, offset + length))
                tokens = torch.randint(2, rt.weights.cfg["vocab_size"], (length,), generator=rng)
                ids.append(input_row(tokens.tolist()))
            chunks = pad_chunks(chunks, width)
            eager = [c if c.is_empty else PrefillChunk(c.slot_id + delta, c.actual_start, c.actual_end) for c in chunks]
            ids += [input_row([]) for c in chunks if c.is_empty]

            def tokens_in():
                return rt.make_forward_input(ids, [c.actual_start for c in chunks])

            ttnn.copy(message(eager), eager_record)
            ttnn.copy(message(chunks), record)
            if isinstance(start, int) and 4 * CHUNK <= start < before:
                # Replay both histories to the dispatch boundary. Compare the mixed-depth forward below.
                rt.prefill_forward(tokens_in(), state, eager, metadata_msg=eager_record)
                rt.prefill_forward(tokens_in(), state, chunks, metadata_msg=record)
                continue
            events.clear()
            expected = read(_eager_control(rt, state, tokens_in(), eager, eager_record))
            if width == 1:
                slot = slots[0]
                end = lengths[slot]
                assert events == [(i, i + 1, slot + delta, start, end) for i in range(4)]
                events.clear()
                result = rt.prefill_chunk(
                    tokens_in(), state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=record
                )
                assert events == [(i, i + 1, slot, start, end) for i in range(4)]
            else:
                result = rt.prefill_forward(tokens_in(), state, chunks, metadata_msg=record)
            assert all(state.live_prefixes[s] == end for s, end in lengths.items())
            live = len(slots) * CHUNK // mesh.shape[0]
            label = f"F{width} slots={slots} start={start} tail={tail}"
            check(label, expected[..., :live, :], read(result)[..., :live, :])
            for layer in rt.model.layers:
                for slot in slots if width == 1 else lengths:
                    end = lengths[slot]
                    offset = before if end > before else 0
                    a, b = (read_state(layer.layer, i, end, start=offset) for i in (slot, slot + delta))
                    check(f"{label} L{layer.layer} slot {slot}", b, a)


def _mixed_inputs(mesh):
    with stage_wire(NAME, 1, len(STAGE_LENGTHS)) as wire:
        batches = boundary_forwards(wire, STAGE_LENGTHS, os.getenv("PREFILL_PRODUCER_SLOT_TRACES"))
    # Allocate before capture. Use the same stable receive buffer and stage
    # metadata ahead of each prefill, as in the common request loop. The pad
    # word is UINT32_MAX on the wire, not token zero.
    queued = []
    for (chunk,), rows in batches:
        words = torch.from_numpy(rows.view("int32"))
        ids = _upload_ids(words, mesh, tuple(mesh.shape), 0)
        if chunk.slot_id == 12:
            # Both the full input and its continuation must retain every
            # wire bit on all TP columns, including the sentinel.
            torch.testing.assert_close(read(ids).int().reshape(4, 4, 640), words.expand(4, 4, 640), rtol=0, atol=0)
        meta = metadata_msg(mesh, (chunk.slot_id, chunk.actual_start, chunk.actual_end))
        queued.append((chunk, ids, meta))
    assert queued[16][0] == PrefillChunk(12, CHUNK, CHUNK + 1)
    return queued


def _mixed_prefills(rt, state, queued):
    claimed = rt.claim_persistent_input()
    assert claimed is not None
    rt.capture_trace(state)
    for i, (c, ids, meta) in enumerate(queued):
        ttnn.copy(ids, claimed)
        rt.stage_metadata(meta)
        print(f"Flash mixed forward {i} {c}", flush=True)
        out = rt.prefill_chunk(
            claimed,
            state,
            slot_id=c.slot_id,
            actual_start=c.actual_start,
            actual_end=c.actual_end,
            metadata_msg=meta,
        )
        yield i, c, out


@flash_stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(1800)
def test_mixed_first_continuation(mesh_device, device_params, monkeypatch):
    """Isolate the first one-token return after five full traces without sockets or acknowledgments."""
    mesh = mesh_device
    queued = _mixed_inputs(mesh)
    with resident_stack(mesh, monkeypatch, users=16) as (rt, state, read_state):
        pending = {}
        lengths = {}
        for i, c, out in _mixed_prefills(rt, state, queued):
            lengths[c.slot_id] = c.actual_end
            # No intervening readback on the full -> one-token transition.
            if i in (16, len(queued) - 1):
                pending[i] = read(out)
                print(f"Flash mixed retired through {i} {c}", flush=True)
        assert len(lengths) == 16

        def snapshot():
            return {
                (layer.layer, slot): read_state(layer.layer, slot, length)
                for layer in rt.model.layers
                for slot, length in lengths.items()
            }

        actual = snapshot()
        # Reuse the same slots from position zero. The eager path packs its
        # own padding metadata and does not depend on any staged socket record.
        for i, (c, ids, _) in enumerate(queued):
            expected = rt._run(ids, state, [c], None, None)
            if i in pending:
                torch.testing.assert_close(pending[i], read(expected), rtol=0, atol=0)
        torch.testing.assert_close(actual, snapshot(), rtol=0, atol=0)


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


@flash_stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(2700)
@pytest.mark.skipif(
    not (os.getenv("M5_CHECKPOINT") and os.getenv("M5_REAL_REPLAY")), reason="requires M5_CHECKPOINT and M5_REAL_REPLAY"
)
def test_packed_tail(mesh_device, device_params, monkeypatch):
    """Check every live state field before timing. Each pass resets the same slot at position zero."""
    mesh = mesh_device
    slot = 3
    manifest = json.loads((Path(os.environ["M5_REAL_REPLAY"]) / "manifest.json").read_text())
    check_checkpoint(Path(os.environ["M5_CHECKPOINT"]), manifest["inputs"])
    assert len(manifest["tokens"]) >= CHUNK * 4
    with resident_stack(mesh, monkeypatch, users=16, full_rank=0, width=4, packed_trace=True) as (
        rt,
        state,
        read_state,
    ):
        # Allocate every source before capture. The socket, trace output and cache addresses are shared.
        requests = {}
        for live in range(1, 5):
            chunks = pad_chunks([PrefillChunk(slot, i * CHUNK, (i + 1) * CHUNK) for i in range(live)], 4)
            rows = [
                manifest["tokens"][c.actual_start : c.actual_end] if not c.is_empty else input_row([]) for c in chunks
            ]
            x = rt.make_forward_input(rows, [c.actual_start for c in chunks])
            msg = metadata_msg(mesh, forward_metadata_words(chunks, 4))
            requests[live] = (chunks, x, msg)

        def snapshot(live, out):
            result = {"residual": _digest(read(out)[..., : live * (CHUNK // 4), :])}
            for layer in rt.model.layers:
                values = read_state(layer.layer, slot, live * CHUNK)
                for name, tensor in values.items():
                    result[f"{layer.layer}.{name}"] = _digest(tensor)
            assert len(result) == 59
            return result

        # The stock F4 fallback groups pairs of chunks. An odd live prefix cannot use
        # that head. Compare both traces exactly against their own full-loop controls.
        full, prefix = {}, {}
        for live, (chunks, x, msg) in requests.items():
            rt._stage_packed(ttnn.clone(x), chunks, msg)
            rt._write_packed_ack_records(chunks)
            full[live] = snapshot(live, rt._forward_traced(state))
            if live % 2:
                with full_moe_loop(monkeypatch, len(chunks), live):
                    prefix[live] = snapshot(live, rt._forward_traced(state))
            else:
                prefix[live] = full[live]

        rt.capture_trace(state)
        received = rt.claim_persistent_input()
        assert received is not None
        choices = rt._controllers_by_real_count
        assert set(choices) == {1, 2, 3}
        assert rt._dispatch_captures is not None and set(rt._dispatch_captures[1]) == set(choices)
        assert rt.capture_new_programs == {n: 0 for n in range(1, 5)}

        def replay(live, bounded):
            chunks, x, msg = requests[live]
            # The normal runtime falls back to the full capture if a prefix cannot fit.
            # Force this choice without changing the program, input, slot or memory placement.
            with monkeypatch.context() as trial:
                trial.setattr(rt, "_controllers_by_real_count", choices if bounded else {})
                ttnn.synchronize_device(mesh)
                start = time.perf_counter()
                ttnn.copy(x, received)
                out = rt.prefill_forward(received, state, chunks, metadata_msg=msg)
                ttnn.synchronize_device(mesh)
                return out, (time.perf_counter() - start) * 1000

        for live in requests:
            assert snapshot(live, replay(live, False)[0]) == full[live]
            assert snapshot(live, replay(live, True)[0]) == prefix[live]

        before = allocation(mesh)
        samples = {n: {"full": [], "prefix": []} for n in requests}
        for i in range(9):
            for live in requests if i % 2 == 0 else reversed(requests):
                for bounded in (bool(i % 2), not bool(i % 2)):
                    _, elapsed = replay(live, bounded)
                    samples[live]["prefix" if bounded else "full"].append(elapsed)
        assert before == allocation(mesh)
        for live, times in samples.items():
            saved = statistics.median(times["full"]) - statistics.median(times["prefix"])
            print("Flash packed tail " + json.dumps(dict(live=live, matches=59, saved_ms=saved, samples_ms=times)))
