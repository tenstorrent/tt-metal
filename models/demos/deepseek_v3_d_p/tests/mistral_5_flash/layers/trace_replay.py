# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the Flash stage, live-state reader and inputs for the shared replay driver."""

import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk, pad_chunks
from models.demos.common.prefill.tests.producer_inputs import STAGE_LENGTHS, boundary_forwards, input_row, stage_wire
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import check_checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.dsa_data import check_dispatch_boundaries
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import read, resident_stack
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import (
    TraceSchedule,
    TraceSequence,
    paired_forwards,
    traced_norm_resources,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import NAME
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH, SPARSE_DISPATCH_FROM
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids


def _guard_qkv(monkeypatch):
    # L1 pressure from a packed residual once changed the QKV reduction order.
    from models.demos.deepseek_v3_d_p.tt.mla.direct_mqa import TtDirectMQA

    project = TtDirectMQA._project

    def checked(self, x):
        out = project(self, x)
        plan = ttnn._ttnn.operations.experimental.ccl_experimental._matmul_reduce_scatter_prefill_last_plan()
        assert plan["kb"] == 11
        return out

    monkeypatch.setattr(TtDirectMQA, "_project", checked)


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


def _paired_rows(width, before):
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
            yield [slot], start, length, control_slot - slot, True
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
        yield slots, start, tail, 4, not (isinstance(start, int) and 4 * CHUNK <= start < before)


def _dispatch_rows():
    # Dirty the final partial record, reuse it for one token, then keep the full 1M prefix.
    probes = {0, 20 * CHUNK, 200 * CHUNK, (DEPTH // CHUNK - 1) * CHUNK}
    probes.update(SPARSE_DISPATCH_FROM + i * CHUNK for i in (-1, 0, 1))
    for stop in (SPARSE_DISPATCH_FROM + CHUNK, SPARSE_DISPATCH_FROM + 1, DEPTH):
        for start in range(0, stop, CHUNK):
            end = min(stop, start + CHUNK)
            probe = end == stop or (stop == DEPTH and start in probes)
            passes = (("eager" if probe else "trace", 0), ("trace", 1))
            yield TraceSequence([[PrefillChunk(0, start, end)]], passes, None if probe else (), {0: (start, end)})


def _random_inputs(rt, seed):
    rng = torch.Generator().manual_seed(seed)

    def inputs(i, chunks):
        rows = [
            input_row(
                torch.randint(2, rt.weights.cfg["vocab_size"], (c.actual_end - c.actual_start,), generator=rng).tolist()
            )
            for c in chunks
        ]
        return lambda: rt.make_forward_input(rows, [c.actual_start for c in chunks])

    return inputs


def _interleaved(mesh):
    with stage_wire(NAME, 1, len(STAGE_LENGTHS)) as wire:
        batches = list(boundary_forwards(wire, STAGE_LENGTHS, os.getenv("PREFILL_PRODUCER_SLOT_TRACES")))
    chunks = [list(batch) for batch, _ in batches]
    assert chunks[16] == [PrefillChunk(12, CHUNK, CHUNK + 1)]
    assert {c.slot_id for c, in chunks} == set(range(len(STAGE_LENGTHS)))

    def inputs(i, batch):
        words = torch.from_numpy(batches[i][1].view("int32"))
        ids = _upload_ids(words, mesh, tuple(mesh.shape), 0)
        if batch[0].slot_id == 12:
            # Retain the all-ones wire sentinel on each TP column of the one-token return.
            shape = (*mesh.shape, CHUNK // mesh.shape[0])
            torch.testing.assert_close(read(ids).int().reshape(shape), words.expand(shape), rtol=0, atol=0)
        return lambda: ids

    sequence = TraceSequence(chunks, (("trace", 0), ("eager", 0)), samples=(16, len(chunks) - 1))
    return inputs, TraceSchedule([sequence], stage_inputs=True)


def _tail_inputs(rt):
    manifest = json.loads((Path(os.environ["M5_REAL_REPLAY"]) / "manifest.json").read_text())
    check_checkpoint(Path(os.environ["M5_CHECKPOINT"]), manifest["inputs"])
    assert len(manifest["tokens"]) >= 4 * CHUNK

    def inputs(i, chunks):
        rows = [manifest["tokens"][c.actual_start : c.actual_end] if not c.is_empty else input_row([]) for c in chunks]
        return lambda: rt.make_forward_input(rows, [c.actual_start for c in chunks])

    chunks = [PrefillChunk(3, i * CHUNK, (i + 1) * CHUNK) for i in range(4)]
    batches = [pad_chunks(chunks[:n], 4) for n in range(1, 5)]
    return inputs, TraceSchedule(full_loop_batches=batches, dispatch_from=SPARSE_DISPATCH_FROM)


@contextmanager
def trace_stage(mesh, request, *, scenario):
    """Keep Flash probes with the runtime under test. The shared driver owns every forward."""
    monkeypatch = request.getfixturevalue("monkeypatch")
    width, users = {1: (1, 5), 4: (4, 8), "F1-dispatch": (1, 2), "F1-interleaved": (1, 16), "F4-tail": (4, 16)}[
        scenario
    ]
    rank = 0 if scenario == "F4-tail" else None
    with resident_stack(mesh, monkeypatch, users, full_rank=rank, width=width, packed_trace=True) as (
        rt,
        state,
        read_state,
    ), ExitStack() as stack:

        def snapshot(slot, start, end):
            values = {layer.layer: read_state(layer.layer, slot, end, start=start) for layer in rt.model.layers}
            if rank is not None:
                # Six sparse layers with K, V and index, twenty recurrent layers with state and history.
                assert sum(map(len, values.values())) == 58
            return values

        if scenario == "F4-tail":
            inputs, schedule = _tail_inputs(rt)
        elif scenario == "F1-interleaved":
            inputs, schedule = _interleaved(mesh)
        elif scenario == "F1-dispatch":
            _guard_qkv(monkeypatch)
            inputs = _random_inputs(rt, 9821)
            schedule = TraceSchedule(_dispatch_rows(), dispatch_from=SPARSE_DISPATCH_FROM)
        else:
            _guard_qkv(monkeypatch)
            if width == 1:
                _check_endpoints(rt)
            else:
                ccl = rt.model.layers[0].before.distributed.tt_ccl
                stack.enter_context(traced_norm_resources(rt, ccl, CHUNK // mesh.shape[0], monkeypatch))
            before = SPARSE_DISPATCH_FROM - CHUNK
            inputs = _random_inputs(rt, 37880 + width)
            groups = paired_forwards(_paired_rows(width, before), CHUNK, width, state_from=before)
            schedule = TraceSchedule(groups, completion_layers=tuple(range(4)) if width == 1 else ())

        yield rt, state, inputs, snapshot, schedule

        if scenario == "F1-dispatch":
            # These forced transport probes can compile programs the serving path never needs.
            rt.release_captures()
            att = next(layer.attention for layer in rt.model.layers if layer.dsa)
            check_dispatch_boundaries(att, state, request.getfixturevalue("expect_error"))
