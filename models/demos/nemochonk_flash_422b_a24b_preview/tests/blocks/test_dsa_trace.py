# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Trace the two production DSA branches and change slot, start and query on replay."""

import os
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import prefix_chunk_input
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata, write_chunk_metadata
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.dsa_attention import FlashDsa
from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import SPARSE_DISPATCH_FROM
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import AttentionCache
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH, FlashStage


@pytest.mark.parametrize("gather_qkv", [False, True], ids=["scatter", "gather"])
@stage_mesh(trace_region_size=128 << 20)
def test_dsa_trace_transfer(mesh_device, device_params, request, monkeypatch, expect_error, gather_qkv):
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[3]
    )
    request.addfinalizer(ref.ckpt.close)
    stage_config = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=16)
    depth = stage_config.layout.padded_extent
    slots = stage_config.token_slots()
    owners = (0, slots - 1)
    tail = DEPTH - DEPTH % CHUNK
    att = FlashDsa(
        mesh,
        ref.cfg,
        ref.w[3],
        layer_idx=3,
        first_layer_idx=3,
        layer_num=1,
        seq_len=depth,
        slots=slots,
        gather_qkv=gather_qkv,
    )
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    planner = att._dispatch
    assert planner is not None and att._full_layers_from == SPARSE_DISPATCH_FROM
    assert att._sparse_kv_gather_buffer.shape[2] == CHUNK // 16 * ref.cfg["index_topk"]
    cache = AttentionCache.allocate(mesh, extent=depth, layers=1, slots=slots)
    starts = (
        0,
        20 * CHUNK,
        SPARSE_DISPATCH_FROM - CHUNK,
        SPARSE_DISPATCH_FROM,
        SPARSE_DISPATCH_FROM + CHUNK,
        200 * CHUNK,
        tail - CHUNK,
    )
    inputs = {}
    expected = {}

    def read(tensor):
        return ttnn.to_torch(
            tensor, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
        ).clone()

    for slot in owners:
        direction = torch.randn(5632, generator=torch.Generator().manual_seed(999 + slot))
        for start in range(0, starts[-1] + CHUNK, CHUNK):
            x = prefix_chunk_input(
                mesh,
                SimpleNamespace(hidden_size=5632),
                start,
                chunk=CHUNK,
                shard_dims=[-2, -1],
                prompt_direction=direction,
            )
            if start in starts:
                inputs[slot, start] = x
                result = att(x, cache, slot=slot, start=start, end=start + CHUNK)
                expected[slot, start] = read(result)
                ttnn.deallocate(result)
                if att._full_layer_dispatches(start, None):
                    # Force both packet geometries through the program cache. This
                    # changes neither slot addressing nor the persistent cache.
                    with monkeypatch.context() as full:
                        full.setattr(att, "_dispatch_vk_only", False)
                        result = att(x, cache, slot=slot, start=start, end=start + CHUNK)
                        torch.testing.assert_close(read(result), expected[slot, start], rtol=0, atol=0)
                        ttnn.deallocate(result)
                # Compare the former TP gather and DRAM handoff for both
                # slots, on both sides of the dispatch threshold.
                with monkeypatch.context() as baseline:
                    baseline.setattr(att, "_direct_kv_write", False)
                    baseline.setattr(att, "_SDPA_OUT_L1_MAX_BYTES", 0)
                    result = att(x, cache, slot=slot, start=start, end=start + CHUNK)
                    torch.testing.assert_close(read(result), expected[slot, start], rtol=0, atol=0)
                    ttnn.deallocate(result)
            else:
                att.indexer.write_k(
                    x, CHUNK // 4, start, cache_user_id=slot, index_kbuf=cache.index_key, actual_end=start + CHUNK
                )
                ttnn.deallocate(att.write_kv(x, cache, slot, start, start + CHUNK))
                ttnn.deallocate(x)
        print("Flash DSA history", slot, len(expected), flush=True)
    assert not torch.equal(expected[0, starts[-1]], expected[owners[-1], starts[-1]])
    scalars = ChunkMetadata(*(_metadata_msg(mesh, (value,)) for value in (0, 0, CHUNK)))
    record = _metadata_msg(mesh, (0, 0, CHUNK))
    staged = ttnn.clone(inputs[0, 0])

    def stage(slot, start):
        words = (slot, start, start + CHUNK)
        write_chunk_metadata(scalars, words, mesh_device=mesh, chunk_size_global=CHUNK)
        ttnn.copy(_metadata_msg(mesh, words), record)
        ttnn.copy(inputs[slot, start], staged)

    def run():
        # Match the runtime's placeholder. The device record owns all live offsets.
        return att(staged, cache, slot=0, start=0, end=CHUNK, device_chunk=(scalars.scalars, record))

    with ExitStack() as stack:
        traces = {}
        for flag in (True, False):
            planner.full_layers_dispatch = flag
            try:
                trace = TracedStep(
                    mesh, run, attach=att.set_trace_controller, detach=lambda: att.set_trace_controller(None)
                )
                traces[flag] = stack.enter_context(trace).capture()
                # Every replay overwrites its output. Keep both cache buffers tracked.
                acknowledge_corruptible(trace.output)
            finally:
                planner.full_layers_dispatch = False
                att.set_trace_controller(None)
        for idx in (0, 3, 2, 5, 6, 4, 1, 0):
            start = starts[idx]
            for slot in (owners[idx % 2], owners[1 - idx % 2]):
                stage(slot, start)
                trace = traces[att._full_layer_dispatches(start, None)]
                trace.replay()
                actual = read(trace.output)
                want = expected[slot, start]
                print(
                    "Flash DSA replay",
                    slot,
                    start,
                    float((actual.float() - want.float()).norm() / want.float().norm()),
                    flush=True,
                )
                torch.testing.assert_close(actual, want, atol=0, rtol=0)

    # Partial chunks use eager metadata. Compare the end of a direct request
    # with the shorter prefill cut when the serving path reserves 64 tokens.
    selected = []
    finalize = att.indexer.finalize_distribution

    def capture(local, state):
        indices = finalize(local, state)
        selected.append(
            ttnn.to_torch(indices, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(0, 1)))
            .reshape(CHUNK, -1)
            .int()
            .clone()
        )
        return indices

    monkeypatch.setattr(att.indexer, "finalize_distribution", capture)
    for slot in reversed(owners):
        x = read(inputs[slot, 0])
        for end in (DEPTH + 1, tail + CHUNK):
            with expect_error(ValueError, "Invalid DSA prefix"):
                att(inputs[slot, 0], cache, slot=slot, start=tail, end=end)
        expected_rows = None
        for end in (DEPTH, DEPTH - 64, DEPTH):
            count = end - tail
            # Give ignored tokens a different value in every replay.
            padded = x.clone()
            padded[:, :, count:] = 17 if expected_rows is None else -23
            dev = ttnn.from_torch(
                padded,
                device=mesh,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)),
            )
            result = att(dev, cache, slot=slot, start=tail, end=end)
            actual = read(result).reshape(CHUNK, -1)[:count]
            ttnn.deallocate(result)
            ttnn.deallocate(dev)
            assert len(selected) == 1
            ids = selected.pop()[:count]
            assert (ids >= 0).all() and (ids <= torch.arange(tail, end)[:, None]).all()
            assert (ids.sort(1).values.diff(dim=1) > 0).all()
            assert ids.min() < tail - CHUNK
            assert torch.isfinite(actual).all() and actual.abs().max() > 0
            if expected_rows is None:
                expected_rows = actual
                expected_ids = ids
            torch.testing.assert_close(ids, expected_ids[:count], atol=0, rtol=0)
            torch.testing.assert_close(actual, expected_rows[:count], atol=0, rtol=0)
            print("Flash DSA final chunk", slot, tail, end, count, flush=True)
