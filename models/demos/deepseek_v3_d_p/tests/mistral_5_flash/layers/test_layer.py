# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated layers, rotated packed forwards against F1 and terminal state-only execution."""

import os
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import FlashWeights
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layers.resident_replay import replay_input
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import isolated_layers, load_only, read
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import interleaved_errors
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import (
    flash_stage_mesh,
    flash_stage_reader,
    layer_sample,
)
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks


def _terminal_state_paths(mesh, monkeypatch, *, compare_state):
    """Same input on disjoint slots. Verify the writes via the producer's view of the migration table."""
    from models.demos.deepseek_v3_d_p.tt.kda import multi_update

    ref = FlashWeights(os.environ["M5_CHECKPOINT"])
    try:
        load_only(monkeypatch, [51])
        decoder = FlashDecoderStage(mesh, ref, 1, users=8, forward_chunks=4, kv_only_last_layer=True)
        stage, (last,) = decoder.stage, decoder.layers
        state = stage.allocate_caches(mesh)
        read = flash_stage_reader(mesh, stage, state, ref.cfg) if compare_state else None
        rng = torch.Generator().manual_seed(516)
        parts = [replay_input(mesh, torch.randn((3 * 97, 5632), generator=rng)) for _ in range(4)]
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
            expected = {}
            for c in request:
                if not c.is_empty:
                    expected[c.slot_id] = c.actual_end
            for only in (False, True):
                chunks = [
                    PrefillChunk(c.slot_id + 4, c.actual_start, c.actual_end) if only and not c.is_empty else c
                    for c in request
                ]
                prefixes = {}
                for c in chunks:
                    if not c.is_empty:
                        prefixes.setdefault(c.slot_id, c.actual_start)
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
                assert taps == ([] if only else [51])
                assert updated == {slot + (4 if only else 0): end for slot, end in expected.items()}
                assert (out is None) == only
                assert acks == [(51, lane, c) for lane, c in enumerate(chunks) if not c.is_empty]
            if compare_state:
                for slot, end in expected.items():
                    full, just_state = read(51, slot, end), read(51, slot + 4, end)
                    assert set(full) == set(just_state) == {"gdp_state", "conv_state"}
                    for name, value in full.items():
                        assert torch.isfinite(value).all() and torch.count_nonzero(value)
                        torch.testing.assert_close(just_state[name], value, atol=0, rtol=0)
        ttnn.synchronize_device(mesh)
    finally:
        release_blocks(mesh)
        ref.ckpt.close()


@flash_stage_mesh
@pytest.mark.skipif(os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") is not None, reason="Requires device state readback")
def test_terminal_state_matches_full_layer(mesh_device, device_params, monkeypatch):
    _terminal_state_paths(mesh_device, monkeypatch, compare_state=True)


@flash_stage_mesh
@pytest.mark.skipif(not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"), reason="Compile-only mock mesh regression")
def test_mock_terminal_state_commands(mesh_device, device_params, monkeypatch):
    _terminal_state_paths(mesh_device, monkeypatch, compare_state=False)


@flash_stage_mesh
@pytest.mark.parametrize("layer", layer_sample())
def test_packed_layer(mesh_device, device_params, layer):
    mesh = mesh_device
    golden = load_file(Path(os.environ["M5_GOLDEN"]) / f"0-L{layer}.safetensors")
    x = golden["in"].reshape(-1, 3, golden["in"].shape[-1])
    with isolated_layers(mesh, [layer], width=4, users=2) as ((model,), state, _):

        def forward(chunks, prefix, offset):
            starts = [c.actual_start for c in chunks]
            order = torch.tensor(
                pack_forward_tokens([list(range(i * CHUNK, (i + 1) * CHUNK)) for i in range(len(chunks))], starts, 4)
            )
            # Vary the repeated reference rows independently on each lane.
            source = (order + order // CHUNK + offset * (CHUNK + 1)) % len(x)
            dev = replay_input(mesh, x[source])
            out = model(dev, state, chunks=chunks, prefix_lengths=prefix)
            values = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
            live = torch.cat([torch.arange(c.actual_end - c.actual_start) + i * CHUNK for i, c in enumerate(chunks)])
            return values[0].transpose(0, 1)[order.argsort()[live]].float()

        initial = [PrefillChunk(0, 0, 672)]
        chunks = [PrefillChunk(0, 672, 3232), PrefillChunk(0, 3232, 3297), PrefillChunk(1, 0, 123), EMPTY_CHUNK]
        forward(initial, {0: 0}, 3)
        actual = forward(chunks, {0: 672, 1: 0}, 0)
        # Reuse dirty slots to exercise the zero-start path in both cache types.
        forward(initial, {0: 0}, 3)
        expected = torch.cat(
            [forward([c], {c.slot_id: c.actual_start}, i) for i, c in enumerate(chunks) if not c.is_empty]
        )
        for i, (a, b) in enumerate(zip(actual.split([2560, 65, 123]), expected.split([2560, 65, 123]), strict=True)):
            error = ((a - b).norm() / b.norm()).item()
            print(f"Flash packed layer={layer} lane={i} error={error:.6f}")
            assert error <= 0.01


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
    """Two GDP layers with distinct BF16 weights and no checkpoint dependency."""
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
def test_interleaved_split_stage(mesh_device, device_params, monkeypatch, cfg):
    """Compare serial users on one stage with round robin through a three-plane boundary."""
    end = cfg["num_hidden_layers"]
    load_only(monkeypatch, range(end - 2, end))
    weights = SimpleNamespace(cfg=cfg, layer=lambda i: _dense_weights(cfg, i))
    full = FlashDecoderStage(mesh_device, weights, 1, users=4, forward_chunks=1)
    left, right = copy(full), copy(full)
    left.layers, right.layers = full.layers[:1], full.layers[1:]
    state = full.stage.allocate_caches(mesh_device)
    read_state = flash_stage_reader(mesh_device, full.stage, state, cfg)

    def run(slot, step):
        rng = torch.Generator().manual_seed(321 + step + 2 * (slot % 2))
        hidden = replay_input(
            mesh_device, torch.randn((CHUNK, cfg["num_residual_streams"], cfg["hidden_size"]), generator=rng)
        )
        start = step * CHUNK
        chunks = [PrefillChunk(slot, start, start + CHUNK)]
        for part in (full,) if slot < 2 else (left, right):
            hidden, updated = part.forward(hidden, state, chunks=chunks, prefix_lengths={slot: start})
            assert updated == {slot: start + CHUNK}
            if part is left:
                hidden = ttnn.clone(hidden)
        return read(hidden)

    failures = interleaved_errors(run, 2, 2, 0.9999, 0.99)
    assert not failures, failures
    for layer in full.layers:
        for user in range(2):
            a, b = (read_state(layer.layer, slot, 2 * CHUNK) for slot in (user, user + 2))
            torch.testing.assert_close(a, b, rtol=0, atol=0)
