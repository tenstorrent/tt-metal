# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate F1 and packed projection plans with the actual TTNN planner on a 4×4 mesh.

Exercise program selection and trace reuse on a physical or mock Galaxy. No tensor values
or durations from this test are used as correctness or performance evidence.
"""

import itertools
import json
import math
import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import operation_costs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.projection_plans import projection_plans, selected_rows
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.stream_profile import profile_chip_ids
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage


@stage_mesh(trace_region_size=128 << 20)
def test_flash_gdp_placement_plans(mesh_device, device_params, request, monkeypatch):
    """Switch placements under trace and check shapes, L1 usage and program reuse."""
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[0]
    )
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=2)
    state = StageState.allocate(mesh, stage)
    x = ttnn.from_torch(
        torch.zeros(1, 1, CHUNK, 5632, dtype=torch.bfloat16),
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
    )
    layouts = ("standard", "single", "resident")
    blocks = [
        FlashLayer(
            mesh, ref.cfg, stage, 0, ref.w[0], gdp_placement=p, gdp_direct_prep=direct, gdp_compact_state=compact
        ).attention
        for compact in (False, True)
        for direct in (False, True)
        for p in layouts
    ]
    kda = ttnn.experimental.kda
    relay_scan = kda.relay_chunk_scan
    prepare = kda.prepare_chunk_recurrence
    summary = kda.summarize_chunk_recurrence
    allocations = {}

    def check_relay(*inputs, **kwargs):
        width = 64 if block.compact_state else 128
        assert tuple(inputs[2].shape) == (1, 3, 128, width)
        assert kwargs["raw_output_width"] == 64
        result = relay_scan(*inputs, **kwargs)
        assert result[1].buffer_address() == inputs[2].buffer_address()
        assert tuple(result[1].shape) == tuple(inputs[2].shape)
        return result

    def check_inputs(*inputs, **kwargs):
        direct = block.scan.compact_gdp
        assert kwargs["compact_gdp"] == direct
        widths = (1536, 4608, 2304, 32, 96) if direct else (1536, 1536, 1536, 12, 32)
        rows = 640 if direct else 1920
        for x, width in zip(inputs[:5], widths):
            assert tuple(x.shape) == (1, rows, width) and x.dtype == ttnn.bfloat16
        if direct:
            assert all(x.memory_config() == ttnn.L1_MEMORY_CONFIG for x in inputs[:5])
        result = prepare(*inputs, **kwargs)
        assert all(tuple(x.shape)[:2] == (12, 60) for x in result)
        return result

    def observe(*inputs, **kwargs):
        mask = sum((t.memory_config().buffer_type == ttnn.BufferType.L1) << i for i, t in enumerate(inputs[:7]))
        assert mask == (127 if block.placement == "resident" else 95)
        assert kwargs["parallel_paths"] == block.scan.parallel_summary_paths
        assert kwargs["share_state_storage"] == block.scan.share_summary_state
        result = summary(*inputs, **kwargs)
        assert result[1].memory_config() == relay.terms_memory_config
        kib = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank // 1024
        assert kib == allocations.setdefault(block.placement, kib)
        return result

    monkeypatch.setattr(kda, "relay_chunk_scan", check_relay)
    monkeypatch.setattr(kda, "prepare_chunk_recurrence", check_inputs)
    monkeypatch.setattr(kda, "summarize_chunk_recurrence", observe)

    def run():
        return block.forward_slot(x, state, layer=0, slot=1, start=0)

    for iteration in range(2):
        for block in blocks:
            relay = block.scan._affine_relay
            heads = 2 if block.placement == "standard" else 1
            assert relay.num_links == 2
            assert relay.cores_per_head == 6 and relay.heads_per_relay_core == heads
            assert len(set((core.x, core.y) for core in relay.cores)) == len(relay.cores)
            first_row = math.ceil((2 * relay.num_links + 12 // heads) / 12)
            assert [(c.x, c.y) for c in relay.cores[:72]] == [
                (x, y) for x in range(12) for y in range(first_row, first_row + 6)
            ]
            for parallel, shared in itertools.product((False, True), repeat=2):
                block.scan.parallel_summary_paths = parallel
                block.scan.share_summary_state = shared
                ttnn.deallocate(run())
                with TracedStep(mesh, run) as trace:
                    trace.capture()
                    trace.replay()
                    assert tuple(trace.output.shape) == tuple(x.shape)
        count = mesh.num_program_cache_entries()
        if iteration == 0:
            baseline = count
        else:
            assert count == baseline
    assert allocations["standard"] - allocations["single"] == 128
    assert allocations["resident"] - allocations["single"] == 48
    print("Flash GDP scan L1 KiB per core", allocations, flush=True)


@pytest.mark.parametrize("chunks,gather_qkv", [(1, False), (1, True), (4, False)], ids=["scatter", "gather", "packed"])
@stage_mesh(trace_region_size=128 << 20)
def test_flash_projection_plans(mesh_device, device_params, request, monkeypatch, chunks, gather_qkv):
    mesh = mesh_device
    print("Flash profile chip IDs by expert owner", profile_chip_ids(mesh))
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[0, 3]
    )
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=chunks, users=16)
    state = StageState.allocate(mesh, stage)
    packed = ttnn.from_torch(
        torch.zeros(1, 1, chunks * CHUNK, 5632, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
    )
    x = packed if chunks == 1 else ttnn.slice(packed, [0, 0, 0, 0], [1, 1, 640, 1408])
    dense = FlashLayer(mesh, ref.cfg, stage, 0, ref.w[0])
    sparse = FlashLayer(mesh, ref.cfg, stage, 3, ref.w[3], gather_qkv=gather_qkv)
    request.addfinalizer(sparse.attention.release_sparse_mla_overlap_manager)
    score = ttnn.experimental.ring_indexer_score_dsa
    score_plans = []

    def observe_score(q, k, weights, local, semaphores, **kwargs):
        outputs = score(q, k, weights, local, semaphores, **kwargs)
        cfg = kwargs["program_config"]
        print("Flash score inputs", q.shape, q.dtype, k.shape, k.dtype, local.shape, weights.shape, cfg, outputs.shape)
        assert tuple(q.shape) == (1, 8, 160, 128) and q.dtype == ttnn.bfloat16
        assert kwargs["cluster_axis"] is None and kwargs["num_links"] == 2
        assert (cfg.q_chunk_size, cfg.k_chunk_size) == (32, 320)
        assert kwargs["block_cyclic_chunk_local"] == 160 and kwargs["block_max_from_length"] == 163840
        assert k.dtype == local.dtype == ttnn.bfloat8_b
        assert k.layout == local.layout == ttnn.TILE_LAYOUT
        assert tuple(k.shape) == (1, 1, 1064960, 128)
        assert local.shape[2] * 16 == k.shape[2]
        assert tuple(outputs.shape) == (1, 1, 160, 1064960)
        assert outputs.dtype == ttnn.bfloat16 and outputs.layout == ttnn.ROW_MAJOR_LAYOUT
        assert all(t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in (outputs, k, local))
        score_plans.append(cfg.k_chunk_size)
        return outputs

    monkeypatch.setattr(ttnn.experimental, "ring_indexer_score_dsa", observe_score)
    sdpa = ttnn.transformer.sparse_sdpa
    contexts = []

    def observe_sdpa(q, kv, ids, **kwargs):
        assert kwargs["kv_format"] == ttnn.transformer.SparseKVFormat.SCALED_FP8_VK
        assert kwargs.get("compute_kernel_config") is None
        assert q.dtype == ttnn.bfloat16 and ids.dtype == ttnn.uint32
        assert kwargs["k_chunk_size"] == 128 and kwargs["v_dim"] == 256
        assert kv.layout == ttnn.ROW_MAJOR_LAYOUT and kv.dtype == ttnn.fp8_e4m3
        assert tuple(ids.shape) == (1, 1, 160, 2048)
        out = sdpa(q, kv, ids, **kwargs)
        assert out.layout == ttnn.ROW_MAJOR_LAYOUT and out.dtype == ttnn.bfloat16
        assert out.memory_config() == ttnn.L1_MEMORY_CONFIG
        contexts.append(tuple(out.shape))
        return out

    monkeypatch.setattr(ttnn.transformer, "sparse_sdpa", observe_sdpa)
    update = ttnn.experimental.deepseek_prefill.update_padded_kv_cache
    writes = []
    key_writes = []

    def observe_update(cache, values, *args, **kwargs):
        if cache.dtype == ttnn.fp8_e4m3:
            rows = values.shape[2]
            assert tuple(values.shape) == (1, 1, rows, 512)
            assert tuple(kwargs["rope"].shape) == (1, 1, rows, 64)
            writes.append((rows, kwargs["cluster_axis"], kwargs["tp_axis"]))
        if cache.dtype == ttnn.bfloat8_b:
            rows = values.shape[2]
            assert tuple(values.shape) == (1, 1, rows, 128)
            assert values.dtype == ttnn.bfloat8_b and values.layout == ttnn.TILE_LAYOUT
            key_writes.append((rows, kwargs["cluster_axis"], kwargs["tp_axis"]))
        return update(cache, values, *args, **kwargs)

    monkeypatch.setattr(ttnn.experimental.deepseek_prefill, "update_padded_kv_cache", observe_update)
    gathered, exchanges, input_widths = [], [], []
    agmm = ttnn.experimental.all_gather_minimal_matmul_async
    all_to_all = ttnn.experimental.all_to_all_async_generic

    def observe_gather(**kw):
        outputs = agmm(**kw)
        w = kw["weight_tensor"]
        if tuple(w.shape) in ((5632, 8448), (5632, 5632)):
            gdp = w.shape[-1] == 8448
            inp = kw["input_tensor"]
            assert tuple(inp.shape) == (1, 640, 1408)
            assert inp.dtype == ttnn.bfloat16 and w.dtype == ttnn.bfloat8_b
            compute = kw["compute_kernel_config"]
            assert compute.math_fidelity == (ttnn.MathFidelity.HiFi2 if gdp else ttnn.MathFidelity.HiFi4)
            assert compute.fp32_dest_acc_en and not compute.math_approx_mode
            assert compute.packer_l1_acc == gdp
            assert len(outputs) == 1 and outputs[0].dtype == (ttnn.bfloat16 if gdp else ttnn.float32)
            input_widths.append(w.shape[-1])
        if tuple(w.shape) == (5632, 2176):
            config = kw["config"]
            grid = config.compute_with_storage_grid_size
            assert (grid.x, grid.y) == (10, 10)
            assert (config.M_block_size, config.K_block_size, config.N_block_size) == (2, 11, 7)
            assert (config.subblock_h, config.subblock_w) == (2, 1)
            assert kw["chunk_sizes"] == [2048, 128] and kw["chunks"] == 2
            assert kw["num_links"] == 2 and kw["cluster_axis"] == 1 and kw["topology"] == ttnn.Topology.Ring
            assert kw["compute_kernel_config"].math_fidelity == ttnn.MathFidelity.HiFi4
            assert kw["compute_kernel_config"].fp32_dest_acc_en and w.dtype == ttnn.bfloat8_b
            assert tuple(kw["input_tensor"].shape) == (1, 640, 1408)
            assert len(outputs) == 2
            gathered.append((kw["input_tensor"].shape[-2], *w.shape))
        return outputs

    def observe_exchange(x, **kw):
        out = all_to_all(x, **kw)
        if tuple(x.shape) in ((1, 1, 640, 2048), (1, 1, 640, 128)):
            width = x.shape[-1]
            assert kw["in_dim"] == 3 and kw["out_dim"] == 2
            assert kw["num_links"] == 2 and kw["cluster_axis"] == 1
            assert tuple(out.shape) == (1, 1, 160, 4 * width)
            assert out.dtype == x.dtype == ttnn.bfloat16 and out.layout == x.layout == ttnn.TILE_LAYOUT
            assert x.memory_config().buffer_type == ttnn.BufferType.L1
            assert out.memory_config().buffer_type == (ttnn.BufferType.L1 if width == 2048 else ttnn.BufferType.DRAM)
            exchanges.append((width, out.shape[-1]))
        return out

    def run_blocks():
        # F4 passes one 640-row slice per slot to attention and all lanes to the dense FFN.
        for slot in range(1, chunks + 1):
            ttnn.deallocate(dense.attention.forward_slot(x, state, layer=dense.local, slot=slot, start=0))
        ttnn.deallocate(dense.feed_forward(packed))
        for slot in range(1, chunks + 1):
            ttnn.deallocate(sparse.attention(x, state.dsa, slot=slot, start=0, end=CHUNK))

    def run():
        input_widths.clear()
        gathered.clear()
        exchanges.clear()
        with monkeypatch.context() as watch:
            watch.setattr(ttnn.experimental, "all_gather_minimal_matmul_async", observe_gather)
            watch.setattr(ttnn.experimental, "all_to_all_async_generic", observe_exchange)
            run_blocks()
        assert input_widths == [8448] * chunks + [5632] * chunks
        if gather_qkv:
            assert gathered == [(640, 5632, 2176)]
            assert exchanges == [(2048, 8192), (128, 512)]
        else:
            assert not gathered and not exchanges

    with projection_plans() as plans, selected_rows(sparse.attention, expected=chunks) as picks:
        run()
    for ids in picks:
        assert ids.is_allocated() and ids.dtype == ttnn.uint32
        assert tuple(ids.shape) == (1, 1, 160, 2048)
    picks.clear()
    # Exercise both cache programs outside the cost model's aligned call.
    ttnn.deallocate(sparse.attention.write_kv(x, state.dsa, 1, CHUNK, CHUNK + 1))
    ttnn.deallocate(sparse.attention.write_kv(x, state.dsa, 1, 672, 672 + CHUNK))
    index = sparse.attention.indexer
    reserved = index._k_all_gather_output
    assert reserved is not None and reserved.is_allocated()
    for start, length in ((CHUNK, 1), (672, CHUNK)):
        index.write_k(
            x, 640, start, cache_user_id=1, cache_layer_idx=0, index_kbuf=state.dsa.index_key, actual_end=start + length
        )
    assert index._k_all_gather_output is reserved
    assert writes == key_writes == [(160, None, None)] * (chunks + 1) + [(640, 0, 1)]
    assert score_plans == [320] * chunks
    assert contexts == [(1, 32, 160, 256)] * chunks
    print(f"Flash F{chunks} projections", json.dumps(plans))

    att = sparse.attention
    with TracedStep(
        mesh, run, attach=att.set_trace_controller, detach=lambda: att.set_trace_controller(None), compile_runs=0
    ) as trace:
        with projection_plans() as captured:
            trace.capture()
        assert captured == plans
        programs = mesh.num_program_cache_entries()
        trace.replay()
        assert mesh.num_program_cache_entries() == programs

    costs = {(c["block"], c["region"]): c for c in operation_costs(1.35, index_key_row_scatter=True)}
    projections = {
        (768, 5632): ("gdp", "output"),
        (5632, 5632): ("ffn", "down"),
        (1408, 128): ("dsa", "index_key"),
        (1408, 1024): ("dsa", "index_query"),
        (1408, 32): ("dsa", "index_weight"),
        (1408, 8704): ("dsa", "projection"),
        (2048, 5632): ("dsa", "output"),
    }
    if gather_qkv:
        projections.pop((1408, 8704))
    # The per-chunk cost model should match every lane and every occurrence.
    assert len(plans) == len(projections) * chunks
    for shape in projections:
        matches = [p for p in plans if (p["k"], p["n"]) == shape]
        assert len(matches) == chunks and all(p == matches[0] for p in matches)
    assert {(p["k"], p["n"]) for p in plans if p["weight"] == str(ttnn.bfloat16)} == {
        (1408, 128),
        (1408, 1024),
        (1408, 32),
    }
    for p in plans:
        assert p["m"] == 640 and p["cluster_axis"] == 1 and p["num_links"] == 2
        assert p["schedule"] == "ring_balanced"
        assert p["source"] == p["weight_source"] == str(ttnn.BufferType.DRAM)
        assert p["dtype"] == str(ttnn.bfloat16)
        assert p["outputs"] and set(p["outputs"]) == {str(ttnn.bfloat16)}
        if p["weight"] == str(ttnn.bfloat16):
            assert p["requested_fidelity"] is None and p["fidelity"] == "HiFi2"
            tile_bytes = 2048
        else:
            assert p["weight"] == str(ttnn.bfloat8_b)
            assert p["requested_fidelity"] == p["fidelity"]
            tile_bytes = 1088
        case = costs[projections[p["k"], p["n"]]]
        if case["region"] == "index_key":
            assert p["scatter_dim"] == -2 and tuple(p["grid"]) == (5, 4)
        assert case["tp_bytes"] == 3 * p["m"] * p["n"] * 2 // 4
        assert case["workers"] == math.prod(p["grid"])
        assert case["fidelity"] == p["fidelity"]
        assert tuple(p["chunks"]) == (1, 1) and p["waves"] == 1
        # TTNN chunk_cost_us with a single chunk and TP=4.
        passes = 4 if p["scatter_dim"] == -2 and p["xblock"] == "stream" else 1
        assert case["weight_reads"] == passes
        assert case["weight_bytes"] == passes * (p["k"] // 32) * (p["n"] // 32) * tile_bytes
        assert case["input_bytes"] == p["m"] * p["k"] * 2
        assert case["dram_bytes"] == case["input_bytes"] + case["weight_bytes"]
        # Per-worker critical path, including an uneven last column.
        tile_products = 4 * p["P"] * (p["k"] // 32)
        cycles = tile_products * {"HiFi2": 32, "HiFi3": 48, "HiFi4": 64}[p["fidelity"]]
        assert case["compute_us"] == pytest.approx(cycles / 1350)
