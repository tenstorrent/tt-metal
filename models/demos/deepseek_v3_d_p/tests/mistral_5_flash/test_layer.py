# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic Flash layers for three-stream boundaries, wide norms and terminal state writes."""

import os
from copy import copy
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.replay import load_only
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.state import stage_reader
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import (
    interleaved_errors,
    offset_slots,
    read_shards,
    rows_to_mesh,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_mesh, requires_checkpoint
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage


def _dense_tail(mesh, cfg, monkeypatch, *, layers, users, width):
    end = cfg["num_hidden_layers"]
    load_only(monkeypatch, range(end - layers, end))
    weights = SimpleNamespace(cfg=cfg, layer=lambda i: _dense_weights(cfg, i))
    decoder = FlashDecoderStage(mesh, weights, 1, users=users, forward_chunks=width, kv_only_last_layer=layers == 1)
    state = decoder.stage.allocate_caches(mesh)
    read_state = None if os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") else stage_reader(mesh, decoder.stage, state, cfg)
    return decoder, state, read_state


@flash_stage_mesh
def test_terminal_state_matches_full_layer(mesh_device, device_params, monkeypatch, cfg):
    """A state-only final layer must skip the readout and publish identical carry, history and completions."""
    from models.demos.deepseek_v3_d_p.tt.kda import multi_update

    mesh = mesh_device
    decoder, state, read_state = _dense_tail(mesh, cfg, monkeypatch, layers=1, users=8, width=4)
    (last,) = decoder.layers
    rng = torch.Generator().manual_seed(516)

    def part():
        rows = torch.randn(97, cfg["num_residual_streams"], cfg["hidden_size"], generator=rng)
        return rows_to_mesh(mesh, rows.repeat(-(-CHUNK // len(rows)), 1, 1)[:CHUNK], 0)

    parts = [part() for _ in range(4)]
    packed = ttnn.concat(parts, dim=2)
    cases = [
        [PrefillChunk(0, 0, CHUNK)],
        [PrefillChunk(0, CHUNK, CHUNK + 1)],
        [PrefillChunk(0, 0, 32)],
        [PrefillChunk(0, 32, CHUNK + 32)],
        [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(4)],
        [PrefillChunk(i, 0, CHUNK) for i in range(4)],
        [
            PrefillChunk(1, CHUNK, 2 * CHUNK),
            PrefillChunk(1, 2 * CHUNK, 2 * CHUNK + 7),
            PrefillChunk(2, CHUNK, CHUNK + 1),
            EMPTY_CHUNK,
        ],
    ]

    def unexpected(*args, **kwargs):
        pytest.fail("Executed an unused terminal output operation")

    for request in cases:
        expected = {c.slot_id: c.actual_end for c in request if not c.is_empty}
        for only in (False, True):
            chunks = offset_slots(request, 4) if only else request
            prefixes = {c.slot_id: c.actual_start for c in reversed(chunks) if not c.is_empty}
            acks = []
            with monkeypatch.context() as patch:
                if only:
                    patch.setattr(multi_update, "gate_and_norm", unexpected)
                    patch.setattr(multi_update, "output_projection", unexpected)
                    patch.setattr(last, "after", unexpected)
                    patch.setattr(last, "feed_forward", unexpected)
                taps = []
                out, updated = decoder.forward(
                    parts[0] if len(request) == 1 else packed,
                    state,
                    chunks=chunks,
                    prefix_lengths=prefixes,
                    on_write=lambda *args: acks.append(args),
                    after_layer=None if only else lambda layer, _: taps.append(layer),
                )
            assert taps == ([] if only else [last.layer])
            assert updated == {slot + (4 if only else 0): end for slot, end in expected.items()}
            assert (out is None) == only
            assert acks == [(last.layer, lane, c) for lane, c in enumerate(chunks) if not c.is_empty]
        if read_state is not None:
            for slot, end in expected.items():
                full, just_state = read_state(last.layer, slot, end), read_state(last.layer, slot + 4, end)
                assert set(full) == set(just_state) == {"gdp_state", "conv_state"}
                for name, value in full.items():
                    assert torch.isfinite(value).all() and torch.count_nonzero(value)
                    torch.testing.assert_close(just_state[name], value, atol=0, rtol=0)
    ttnn.synchronize_device(mesh)


@flash_stage_mesh(trace_region_size=16 << 20)
@pytest.mark.parametrize("capacity", [1, 4])
def test_flash_wide_norm_staging(mesh_device, device_params, capacity):
    """Compare direct L1 reads and the packed shortcut trace with two independent DRAM reads."""
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.wide import TtWideRead
    from tt_py_test_utils_common.measure.trace import TracedStep

    mesh = mesh_device
    gen = torch.Generator().manual_seed(23)
    logits, gamma = torch.randn(3, generator=gen), torch.randn(5632, generator=gen)
    rows = CHUNK // mesh.shape[0]
    limit = rows * capacity if capacity > 1 else None
    reader = TtWideRead(mesh, logits, gamma, 1e-5, row_capacity=limit)
    fixed = TtWideRead(mesh, logits, gamma, 1e-5) if limit else reader
    shortcut = TtWideRead(
        mesh, torch.randn(3, generator=gen), torch.randn(5632, generator=gen), 1e-5, row_capacity=limit
    )
    heights = (4, 1, 3, 2) if limit else (1,)
    # F4 varies the live height on each chip. F1 also checks a distinct input on each SP row.
    length, dims = (rows, (None, 3)) if limit else (CHUNK, (2, 3))
    inputs = [
        chunk_to_device(mesh, torch.randn(1, 3, n * length, 5632, generator=gen).bfloat16(), dims) for n in heights
    ]

    def dram_read(r, x):
        mixture = r.mix(x)
        assert mixture.memory_config() == ttnn.L1_MEMORY_CONFIG
        return r._normalize_shard(ttnn.to_memory_config(mixture, ttnn.DRAM_MEMORY_CONFIG))

    def reads():
        return [out for x in inputs for out in (reader(x), *reader.read_with_shortcut(x, shortcut))]

    expected = []
    for x in inputs:
        target = dram_read(fixed, x)
        expected.extend((target, target, dram_read(shortcut, x)))

    def compare(outputs):
        for actual, reference in zip(outputs, expected, strict=True):
            assert actual.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            assert actual.shape == reference.shape and actual.dtype == reference.dtype == ttnn.bfloat16
            if not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
                for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(reference), strict=True):
                    torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), rtol=0, atol=0)

    compare(reads())
    programs = mesh.num_program_cache_entries()
    with TracedStep(mesh, reads, compile_runs=0) as trace:
        trace.capture()
        assert mesh.num_program_cache_entries() == programs
        for _ in range(10):
            trace.replay(sync=False)
        ttnn.synchronize_device(mesh)
        compare(trace.output)


def _dense_weights(cfg, layer):
    """Distinct BF16 weights for each dense GDP layer, including the state-only tail."""
    h, f, planes = (cfg[k] for k in ("hidden_size", "intermediate_size", "num_residual_streams"))
    heads, updates = cfg["linear_num_key_heads"], cfg["linear_num_householder"]
    q = heads * cfg["linear_key_head_dim"]
    v = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    generator = torch.Generator().manual_seed(1729 + layer)

    def w(*shape):
        return torch.randn(shape, generator=generator).mul_(shape[-1] ** -0.5).bfloat16()

    result = {
        "attention.wq.weight": w(q, h),
        "attention.wk.weight": w(q * updates, h),
        "attention.wv.weight": w(v * updates, h),
        "attention.wo.weight": w(h, v),
        "attention.wo_gate.weight": w(v, h),
        "attention.w_decay.weight": w(heads, h),
        "attention.w_beta.weight": w(heads * updates, h),
        "attention.decay.A_log": w(heads),
        "attention.decay.dt_bias": w(heads),
        "attention.o_norm.weight": 1 + w(v),
        "conv_w": w(q + (q + v) * updates, cfg["linear_conv_kernel_dim"]),
        "ffn.ffn.w1.weight": w(f, h),
        "ffn.ffn.w2.weight": w(h, f),
    }
    for name in ("attention", "ffn"):
        result[name + "_norm.weight"] = 1 + w(h)
        for role in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            result[f"{name}_connection.{role}"] = w(planes)
    return result


@flash_stage_mesh
@pytest.mark.skipif(bool(os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH")), reason="Requires device residual readback")
def test_interleaved_split_stage(mesh_device, device_params, monkeypatch, cfg):
    """Compare serial users on one stage with round robin through a three-plane boundary."""
    full, state, read_state = _dense_tail(mesh_device, cfg, monkeypatch, layers=2, users=4, width=1)
    left, right = copy(full), copy(full)
    left.layers, right.layers = full.layers[:1], full.layers[1:]

    def run(slot, step):
        rng = torch.Generator().manual_seed(321 + step + 2 * (slot % 2))
        rows = torch.randn(CHUNK, cfg["num_residual_streams"], cfg["hidden_size"], generator=rng)
        hidden = rows_to_mesh(mesh_device, rows, 0)
        start = step * CHUNK
        chunks = [PrefillChunk(slot, start, start + CHUNK)]
        for part in (full,) if slot < 2 else (left, right):
            hidden, updated = part.forward(hidden, state, chunks=chunks, prefix_lengths={slot: start})
            assert updated == {slot: start + CHUNK}
            if part is left:
                hidden = ttnn.clone(hidden)
        return read_shards(hidden)

    failures = interleaved_errors(run, 2, 2, 0.9999, 0.99)
    assert not failures, failures
    for layer in full.layers:
        for user in range(2):
            a, b = (read_state(layer.layer, slot, 2 * CHUNK) for slot in (user, user + 2))
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@flash_stage_mesh()
@requires_checkpoint()
def test_embedding_and_readout(mesh_device, device_params, request, monkeypatch):
    """Exercise all three planes on the production embedding and the validation readout."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids

    mesh, ref = mesh_device, NemoChonkReference(os.environ["PREFILL_HF_MODEL"], layers=[])
    request.addfinalizer(ref.ckpt.close)
    load_only(monkeypatch, ())
    model = FlashDecoderStage(mesh, ref, 0, users=1, forward_chunks=1)
    vocab = ref.cfg["vocab_size"]
    ids = torch.randint(0, vocab, (CHUNK,), generator=torch.Generator().manual_seed(226))
    ids.view(4, -1)[:, :3] = torch.tensor([0, 11, vocab - 1])
    out = model.embed(_upload_ids(ids.reshape(mesh.shape[0], 1, -1), mesh, tuple(mesh.shape), 0))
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
    assert torch.equal(streams, ref.embed_weight()[ids].unsqueeze(1).expand(-1, 3, -1))
    logits = logits_for(out)
    expected = ref.final_norm(streams.reshape(-1, ref.H).float()) @ weight[sample].float().T
    assert logits.dtype == torch.float32 and (logits - expected).norm() / expected.norm() <= 0.02
    end = CHUNK // shape[0]
    tile = ttnn.slice(out, [0, 0, end - ttnn.TILE_SIZE, 0], [1, out.shape[1], end, out.shape[-1]])
    last = logits_for(tile)[-1]
    assert last.isfinite().all() and last.argmax().item() == logits[-1].argmax().item()
