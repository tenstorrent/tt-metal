# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Trace the two production DSA branches and change slot, start and query on replay."""

import os
from types import SimpleNamespace

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import prefix_chunk_input
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata, write_chunk_metadata
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.dsa_data import transport_traces
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.projection_plans import selected_rows
from models.demos.nemochonk_flash_422b_a24b_preview.tt.dsa_attention import FlashDsa
from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import SPARSE_DISPATCH_FROM
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import AttentionCache
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH, FlashStage


@stage_mesh(trace_region_size=128 << 20)
def test_dsa_trace_transfer(mesh_device, device_params, request, monkeypatch, expect_error):
    # The two stage processes cover both trace widths without rebuilding the same 1M history.
    rank = int(os.environ["M5_RANK"])
    width = (1, 4)[rank]
    mesh = mesh_device
    ref = NemoChonkReference(
        os.environ["M5_CHECKPOINT"],
        layers=FlashConfig.DSA_LAYERS[rank * 6 : (rank + 1) * 6],
    )
    request.addfinalizer(ref.ckpt.close)
    stage_config = FlashStage.build(ref.cfg, rank, forward_chunks=width, users=16)
    depth = stage_config.layout.padded_extent
    slots = stage_config.token_slots()
    owners = (0, stage_config.layout.slots - 1)
    tail = DEPTH - DEPTH % CHUNK
    layers = [
        FlashDsa(
            mesh,
            ref.cfg,
            ref.w[i],
            layer_idx=i,
            first_layer_idx=stage_config.layout.layers[0],
            layer_num=26,
            seq_len=depth,
            slots=slots,
        )
        for i in stage_config.layout.dsa
    ]
    att = layers[-1]
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    planner = att._dispatch
    assert planner is not None
    for layer in layers:
        assert layer._dispatch is planner
        assert not layer._full_layer_dispatches(SPARSE_DISPATCH_FROM - CHUNK_START_ALIGN, None)
        assert layer._full_layer_dispatches(SPARSE_DISPATCH_FROM, None)

    # Measure first use after all six layers reserved the same storage.
    def allocated():
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        return view.num_banks * view.total_bytes_allocated_per_bank

    before = allocated()
    scratch = att._sparse_kv_gather_buffer
    assert all(layer._sparse_kv_gather_buffer is scratch for layer in layers)
    assert not att.tt_ccl.mla_sparse_kv_gather_outgrown
    rows = CHUNK // 16 * ref.cfg["index_topk"]
    assert SPARSE_DISPATCH_FROM + CHUNK <= rows
    assert tuple(scratch.shape) == (1, 1, rows, 528)
    assert allocated() - before == rows * scratch.buffer_aligned_page_size() == 180 << 20
    print("Flash DSA scratch", width, len(layers), scratch.buffer_address(), allocated() - before, flush=True)
    cache = AttentionCache.allocate(mesh, extent=depth, layers=len(layers), slots=slots)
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

    control = ttnn.empty((1, 1, rows, 656), dtype=scratch.dtype, layout=scratch.layout, device=mesh)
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
                # Reuse the full cache pitch only for the control, on both
                # sides of the switch. Exercise both widths in one program cache.
                with monkeypatch.context() as full:
                    full.setattr(type(att), "_sparse_kv_gather_buffer", control)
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
    ttnn.deallocate(control)
    assert not torch.equal(expected[0, starts[-1]], expected[owners[-1], starts[-1]])
    scalars = ChunkMetadata(*(_metadata_msg(mesh, (value,)) for value in (0, 0, CHUNK)))
    record = _metadata_msg(mesh, (0, 0, CHUNK))
    staged = ttnn.clone(inputs[0, 0])

    def stage(slot, start):
        words = (slot, start, start + CHUNK)
        write_chunk_metadata(scalars, words, mesh_device=mesh, chunk_size_global=CHUNK)
        ttnn.copy(_metadata_msg(mesh, words), record)
        ttnn.copy(inputs[slot, start], staged)

    def run(x=staged, metadata=(scalars.scalars, record)):
        # Match the runtime's placeholder. The device record owns all live offsets.
        return att(x, cache, slot=0, start=0, end=CHUNK, device_chunk=metadata)

    with transport_traces(att, run) as traces:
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

    if width == 4:
        # A deep lane selects dispatch for the entire trace. Keep all four
        # outputs live while the following lanes overwrite the same scratch.
        keys = [(0, 0)] + [(owners[-1], pos) for pos in starts[2:5]]
        records = []
        for slot, start in keys:
            words = (slot, start, start + CHUNK)
            records.append((tuple(_metadata_msg(mesh, (w,)) for w in words), _metadata_msg(mesh, words)))

        def packed():
            return [run(inputs[key], fields) for key, fields in zip(keys, records, strict=True)]

        with monkeypatch.context() as ctx:
            ctx.setattr(planner, "full_layers_dispatch", True)
            with TracedStep(
                mesh, packed, attach=att.set_trace_controller, detach=lambda: att.set_trace_controller(None)
            ) as trace:
                trace.capture().replay()
                for key, out in zip(keys, trace.output, strict=True):
                    torch.testing.assert_close(read(out), expected[key], atol=0, rtol=0)
        assert att._sparse_kv_gather_buffer is scratch and not att.tt_ccl.mla_sparse_kv_gather_outgrown

    # Last legal rotated gather. Its end crosses the dispatch cutoff. Use
    # the very same IDs on both transports to exclude top-k tie breaking.
    start = SPARSE_DISPATCH_FROM - CHUNK_START_ALIGN
    end = start + CHUNK
    x = inputs[0, SPARSE_DISPATCH_FROM - CHUNK]
    assert not att._full_layer_dispatches(start, None)
    with selected_rows(att) as rows:
        gathered = att(x, cache, slot=0, start=start, end=end)
    with monkeypatch.context() as fixed:
        fixed.setattr(att.indexer, "finalize_distribution", lambda *_: rows[0])
        dispatched = att._forward(x, cache, 0, start, end, None, compact=True)
    torch.testing.assert_close(read(dispatched), read(gathered), rtol=0, atol=0)
    ttnn.deallocate(dispatched)
    ttnn.deallocate(gathered)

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
