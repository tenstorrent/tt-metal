# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The token-mixer halves of the MTP verify against their 1-row decode halves, traced, with checkpoint weights.

One GDN layer (0) and one QSA layer (3): the attention half (GR read -> mixer -> GR write) of the 1-row decode body
and of the verify body at R rows on the 32-row tile (with the per-pass commit), then the verify mixer's stages alone
(cumulative prefixes of the chain: the difference of two prefixes is the cost the stage adds in context). Replays of
a trace of ITERATIONS calls give the cost per call. Positions are set on the device scalar; the caches hold whatever
the earlier calls wrote, which does not change the work.

Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (as test_layer_tp); QWEN38_VMT_POSITIONS (default 200,16000),
QWEN38_VMT_ROWS (default 1,2,4).
"""

import dataclasses
import os
import statistics
import time
import traceback
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38TTNNDevicePosition,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan, row_ccl
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs, Qwen38TTNNRoPETable

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ITERATIONS = 8
REPLAYS = 7
ALLOCATED_CONTEXT = 32_768
GDN_LAYER, QSA_LAYER = 0, 3
_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 200_000_000, "worker_l1_size": 1_460_288 - 48 * 1024}
POSITIONS = [int(p) for p in os.environ.get("QWEN38_VMT_POSITIONS", "200,16000").split(",") if p]
# QWEN38_VMT_TESTS: comma-separated test function names to run (default: all)
SELECTED_TESTS = {name for name in os.environ.get("QWEN38_VMT_TESTS", "").split(",") if name}


def _selected(function):
    return pytest.mark.skipif(
        bool(SELECTED_TESTS) and function.__name__ not in SELECTED_TESTS, reason="not in QWEN38_VMT_TESTS"
    )(function)


ROWS = [int(r) for r in os.environ.get("QWEN38_VMT_ROWS", "1,2,4").split(",") if r]


def _free(*tensors):
    seen = set()
    for t in tensors:
        if t is None or not t.is_allocated():
            continue
        key = t.buffer_address()
        if key in seen:
            continue
        seen.add(key)
        ttnn.deallocate(t)


def _timed(mesh, label, step):
    """``step`` ITERATIONS times eagerly (compile, warm), then traced; prints and returns µs per call."""

    try:
        for _ in range(ITERATIONS):
            step()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(ITERATIONS):
            step()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(REPLAYS):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append((time.perf_counter() - start) * 1e6)
        ttnn.release_trace(mesh, trace)
    except Exception as error:  # one failing form must not hide the others' numbers
        print(f"RESULT vmt {label} FAILED {type(error).__name__}: {str(error)[:300]}")
        traceback.print_exc()
        return None
    per_call = statistics.median(times) / ITERATIONS
    spread = (max(times) - min(times)) / ITERATIONS
    print(f"RESULT vmt {label} us={per_call:.1f} spread={spread:.1f}")
    return per_call


@pytest.mark.skipif(os.environ.get("QWEN38_VMT_STAGES", "1") == "0", reason="stage timing switched off")
@_selected
@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_verify_mixer_timing(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)  # the MTP session's GDN state form (no slice order)
    builder = harness.build_builder()
    gdn_layer = builder.build_backbone_layer(GDN_LAYER)
    qsa_layer = builder.build_backbone_layer(QSA_LAYER)
    gdn, qsa = gdn_layer.attention, qsa_layer.attention
    contract = gdn.mesh_contract
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, qsa.allocated_compressed_blocks
    )
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, qsa.allocated_compressed_blocks)
    gdn_generic = gdn_layer.allocate_generic_state()
    qsa_generic = qsa_layer.allocate_generic_state()
    generator = torch.Generator().manual_seed(77)

    def residual(rows):
        host = (torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
        return harness.upload_sharded(host)

    def block_tile(rows):
        host = torch.zeros((1, 1, 32, HIDDEN_SIZE), dtype=torch.bfloat16)
        host[:, :, :rows] = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        return harness.upload_sharded(host)

    for position in POSITIONS:
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)

        # ---- 1-row decode halves
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        rope = rope_table.rows(rope_index_row, block_start_row)
        qsa_position = qsa_module.derive_qsa_position_inputs(device_position.scalar, position_constants)

        box = [residual(1)]

        def gdn_decode_half():
            block, gr_state = gdn_layer.attention_gr.read(box[0], prefetch=gdn.decode_prefetch())
            result = gdn.forward_decode(block, gdn_generic.attention)
            _free(block)
            box[0] = gdn_layer.attention_gr.write(result.hidden_sharded, gr_state)
            _free(result.hidden_sharded, gr_state.residual, gr_state.injection)

        def qsa_decode_half():
            block, gr_state = qsa_layer.attention_gr.read(box[0])
            hidden = qsa.forward_decode_generic(
                block,
                qsa_generic.attention,
                cos=rope.cos,
                sin=rope.sin,
                block_start_cos=rope.block_start_cos,
                block_start_sin=rope.block_start_sin,
                position=qsa_position,
            )
            _free(block)
            box[0] = qsa_layer.attention_gr.write(hidden, gr_state)
            _free(hidden, gr_state.residual, gr_state.injection)

        def gr_only_half(layer):
            def step():
                block, gr_state = layer.attention_gr.read(box[0])
                box[0] = layer.attention_gr.write(block, gr_state)
                _free(block, gr_state.residual, gr_state.injection)

            return step

        _timed(mesh, f"P={position} decode gdn_half", gdn_decode_half)
        _timed(mesh, f"P={position} decode qsa_half", qsa_decode_half)
        _timed(mesh, f"P={position} decode gr_only", gr_only_half(gdn_layer))
        _free(box[0])

        # ---- verify halves at R rows
        for rows in ROWS:
            try:
                rows_constants = gdn.allocate_rows_constants(rows)
                verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
                    mesh, contract, chunk_constants, rows=rows
                )
                gdn_rows_state = gdn.allocate_rows_state(rows_constants)
                qsa_verify_state = qsa.allocate_verify_state()
                accepted = mtp_v2._upload_replicated(
                    mesh,
                    contract,
                    torch.full((1, 1, 1, 1), float(rows - 1)),
                    ttnn.float32,
                    ttnn.TILE_LAYOUT,
                    label="vmt accept scalar",
                )
                verify_ns = SimpleNamespace(
                    qsa_chunk_constants=chunk_constants,
                    rows_constants=rows_constants,
                    accepted=accepted,
                    qsa_verify_constants=verify_constants,
                )
                model_ns = SimpleNamespace(rope_table=rope_table, qsa_position_constants=position_constants)
                selectors, rope_rows, qsa_verify = mtp_v2._split_prologue(
                    model_ns, verify_ns, SimpleNamespace(position=device_position), catch_up=True
                )
            except Exception as error:
                print(f"RESULT vmt P={position} R={rows} setup FAILED {type(error).__name__}: {str(error)[:300]}")
                traceback.print_exc()
                continue
            print(f"RESULT vmt P={position} R={rows} scan={gdn_rows_scan.buffers_of(gdn_rows_state) is not None}")
            box = [residual(32)]

            def gdn_verify_half(commit):
                def step():
                    block, gr_state = gdn_layer.attention_gr.read_rows(box[0], flat_views=True)
                    if commit:
                        gdn.commit_rows(gdn_generic.attention, gdn_rows_state, selectors)
                    result = gdn.forward_rows(block, gdn_generic.attention, gdn_rows_state, full_tile=True)
                    _free(result.final_state, block)
                    out = gdn_layer.attention_gr.write_rows(result.hidden_rows, gr_state)
                    _free(result.hidden_rows, box[0], gr_state.injection)
                    box[0] = out

                return step

            def qsa_verify_half(commit):
                def step():
                    block, gr_state = qsa_layer.attention_gr.read_rows(box[0], flat_views=True)
                    if commit:
                        qsa.commit_verify(qsa_verify_state, selectors)
                    hidden = qsa.forward_verify_generic(
                        block,
                        qsa_generic.attention,
                        qsa_verify_state,
                        cos=rope_rows.cos,
                        sin=rope_rows.sin,
                        block_start_cos=rope_rows.block_start_cos,
                        block_start_sin=rope_rows.block_start_sin,
                        verify=qsa_verify,
                        constants=chunk_constants,
                    )
                    _free(block)
                    out = qsa_layer.attention_gr.write_rows(hidden, gr_state)
                    _free(hidden, box[0], gr_state.injection)
                    box[0] = out

                return step

            def gr_rows_half():
                block, gr_state = gdn_layer.attention_gr.read_rows(box[0], flat_views=True)
                out = gdn_layer.attention_gr.write_rows(block, gr_state)
                _free(block, box[0], gr_state.injection)
                box[0] = out

            tag = f"P={position} R={rows}"
            _timed(mesh, f"{tag} verify gdn_half", gdn_verify_half(False))
            _timed(mesh, f"{tag} verify gdn_half+commit", gdn_verify_half(True))
            _timed(mesh, f"{tag} verify qsa_half", qsa_verify_half(False))
            _timed(mesh, f"{tag} verify qsa_half+commit", qsa_verify_half(True))
            _timed(mesh, f"{tag} verify gr_only", gr_rows_half)
            _free(box[0])

            if rows == max(ROWS):
                tile = block_tile(rows)
                for stop in range(1, 7):
                    _timed(mesh, f"{tag} stage gdn<= {stop}", _gdn_prefix(gdn, tile, gdn_generic, gdn_rows_state, stop))
                for stop in range(1, 9):
                    _timed(
                        mesh,
                        f"{tag} stage qsa<= {stop}",
                        _qsa_prefix(
                            qsa, tile, qsa_generic, qsa_verify_state, rope_rows, qsa_verify, chunk_constants, stop
                        ),
                    )
                _free(tile)
            qsa_verify.deallocate()
            rope_rows.deallocate()
            selectors.deallocate()
            _free(accepted)
            qsa.release_verify_state(qsa_verify_state)
            gdn_rows_state.deallocate()
            verify_constants.deallocate()
            rows_constants.deallocate()
        qsa_position.deallocate()
        rope.deallocate()
        _free(index_row, rope_index_row, block_start_row)
        device_position.deallocate()


GDN_STAGES = ("all_gather", "in_proj linear + S2I", "qkv landing", "rows scan", "out_proj linear", "reduce_scatter")


def _gdn_prefix(gdn, tile, generic, rows_state, stop):
    """The verify GDN body (gdn_rows_scan.rows_body_scan) through stage ``stop`` of GDN_STAGES."""

    def step():
        state = generic.attention
        state.use_tile_order()
        full_hidden = gdn._all_gather_rows(tile, rows_state.constants.rows)
        if stop >= 2:
            projected = gdn._project_rows_linear(full_hidden, rows_state)
            if stop >= 3:
                gdn._land_rows_qkv(projected, rows_state)
            if stop >= 4:
                buffers = gdn_rows_scan.buffers_of(rows_state)
                gated = gdn_rows_scan.fp.allocate(
                    (1, 1, gdn_rows_scan.TILE, gdn_rows_scan.VALUE_WIDTH),
                    gdn_rows_scan.BF16,
                    ttnn.TILE_LAYOUT,
                    gdn.mesh_device,
                    buffers.gated_memory_config,
                )
                gdn_rows_scan.run(
                    projected,
                    rows_state.history,
                    gdn.weights.conv_taps,
                    buffers.constants,
                    gdn.weights.norm,
                    state.recurrent,
                    buffers.prefix,
                    gated,
                )
                if stop >= 5:
                    partial = ttnn.linear(
                        gated,
                        gdn.weights.out,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                        program_config=gdn.out_proj_program_config,
                        compute_kernel_config=gdn.projection_compute_config,
                    )
                    if stop >= 6:
                        gdn.mesh_contract.mark_local_partial(
                            partial, replicated_reference=full_hidden, expected_shape=(1, 1, 32, HIDDEN_SIZE)
                        )
                        output = ttnn.reduce_scatter(
                            partial,
                            dim=3,
                            cluster_axis=gdn_module.TP_AXIS,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            topology=gdn.collective_topology,
                        )
                        _free(output)
                    _free(partial)
                _free(gated)
            _free(projected)
        _free(full_hidden)

    return step


QSA_STAGES = (
    "all_gather",
    "index projection",
    "compressed index write",
    "block scores",
    "top-k + selection",
    "main linears + main tail",
    "sparse attention + post",
    "out projection + reduce_scatter",
)


def _qsa_prefix(qsa, tile, generic, verify_state, rope_rows, verify, constants, stop):
    """``forward_verify_generic`` through stage ``stop`` of QSA_STAGES."""

    def step():
        state = generic.attention
        full_hidden = qsa._all_gather_hidden_rows(tile, constants)
        if stop >= 2:
            index_query, raw_key = qsa._index_projection_rows(
                full_hidden, None, rope_rows.cos, rope_rows.sin, constants
            )
            if stop >= 3:
                qsa._write_compressed_index_verify(
                    state,
                    verify_state,
                    raw_key,
                    rope_rows.block_start_cos,
                    rope_rows.block_start_sin,
                    verify,
                    constants,
                )
            else:
                _free(raw_key)
            if stop >= 4:
                masked = qsa._score_blocks_chunk(index_query, state, verify.chunk)
                if stop >= 5:
                    sparse_indices = qsa._materialize_rows_chunk(masked, verify.chunk, constants)
                    if stop >= 6:
                        sparse_query, gate, qg_ws = qsa._main_tail_rows_step(
                            full_hidden, rope_rows.cos, rope_rows.sin, state, verify, constants
                        )
                        if stop >= 7:
                            local = qsa._sparse_value_attention_rows(
                                None, gate, sparse_indices, state, constants, sparse_query=sparse_query, qg_ws=qg_ws
                            )
                            if stop >= 8:
                                output = qsa._project_output_rows(local, full_hidden, constants)
                                _free(output)
                            else:
                                _free(local)
                        else:
                            _free(sparse_query, gate, qg_ws)
                    _free(sparse_indices)
                else:
                    _free(masked)
            _free(index_query)
        _free(full_hidden)

    return step


SERVED_STAGES = ("gather", "merged", "index", "compressed", "score", "select", "main_tail", "attend", "out")


def _served_prefix(qsa, hidden, state, verify_state, rope_rows, verify, constants, stop):
    """The served ``forward_verify_generic`` (merged projection, rows form) through SERVED_STAGES[stop - 1]."""

    def step():
        full_hidden = qsa._all_gather_hidden_rows(hidden, constants)
        merged = qsa._project_merged(full_hidden) if stop >= 2 else None
        live = [full_hidden, merged]
        if stop >= 3 and os.environ.get(qsa_module.VERIFY_INDEX_PROGRAM_ENV, "1") != "0":
            index_query = qsa._index_verify_rows(
                merged,
                full_hidden,
                state,
                verify_state,
                rope_rows.cos,
                rope_rows.sin,
                verify,
                rope_rows.block_start_cos,
                rope_rows.block_start_sin,
            )
            live.append(index_query)
        elif stop >= 3:
            rope_inplace = os.environ.get(qsa_module.VERIFY_ROPE_INPLACE_ENV, "1") != "0"
            index_query, raw_key = qsa._index_projection_rows(
                full_hidden,
                None,
                rope_rows.cos,
                rope_rows.sin,
                constants,
                projections=merged,
                rope_inplace=rope_inplace,
            )
            live.append(index_query)
            if stop >= 4:
                qsa._write_compressed_index_verify(
                    state,
                    verify_state,
                    raw_key,
                    rope_rows.block_start_cos,
                    rope_rows.block_start_sin,
                    verify,
                    constants,
                    rope_inplace=rope_inplace,
                )
            else:
                _free(raw_key)
        if stop >= 5:
            real_rows = None if verify.real_rows is None else (verify.real_rows, verify.real_rows_mask)
            masked = qsa._score_blocks_chunk(index_query, state, verify.chunk, real_rows=real_rows)
            live.append(masked)
        if stop >= 6:
            sparse_indices = qsa._materialize_rows_chunk(masked, verify.chunk, constants, attended_rows=verify.rows)
            live.append(sparse_indices)
        if stop >= 7:
            sparse_query, gate, qg_ws = qsa._main_tail_rows_step(
                full_hidden, rope_rows.cos, rope_rows.sin, state, verify, constants, projections=merged
            )
            live += [sparse_query, gate, qg_ws]
        if stop >= 8:
            local = qsa._sparse_value_attention_rows(
                None,
                gate,
                sparse_indices,
                state,
                constants,
                sparse_query=sparse_query,
                qg_ws=qg_ws,
                qg_first=qsa_module.PROJECTION_FIRST_TILE["qg"],
                skip_zero_query=True,
                valid_rows=verify.rows,
                k_helpers=int(os.environ.get(qsa_module.VERIFY_SDPA_HELPERS_ENV, "4")),
            )
            live.append(local)
        if stop >= 9:
            output = qsa._project_output_rows(local, full_hidden, constants, valid_rows=verify.rows)
            live.append(output)
        _free(*[t for t in live if t is not None])  # skips what the stages consumed

    return step


def _bound_tensor(position_scalar, rows: int):
    """max((P + rows) // 4, 1): the largest complete-block count over the verify rows, UINT32 ROW_MAJOR [1,1,1,1]."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    ahead = ttnn.add(position_scalar, rows, memory_config=dram)
    blocks = ttnn.bitwise_right_shift(ahead, 2, memory_config=dram)
    bound = ttnn.maximum(blocks, 1, memory_config=dram)
    _free(ahead, blocks)
    return bound


def _randomize(tensor, generator, scale):
    """Random bf16 values (the same bits on every device) written in place; the tensor keeps its mesh placement."""

    mesh = tensor.device()
    topology = tensor.tensor_topology()
    local_shape = tuple(ttnn.get_device_tensors(tensor)[0].shape)
    source = ttnn.from_torch(
        (torch.randn(local_shape, generator=generator) * scale).to(torch.bfloat16),
        dtype=tensor.dtype,
        layout=tensor.layout,
        device=mesh,
        memory_config=tensor.memory_config(),
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )
    ttnn.copy(source, tensor)
    tensor.update_tensor_topology(topology)
    _free(source)


def _host(tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


@_selected
@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_verify_qsa_parts(tp_harness):
    """The QSA verify chain's parts timed alone (R = 4), and two bitwise checks: the merged projection's windows
    against the five linears, and the top-k selection bounded on device by the rows' largest complete-block count
    against the unbounded one (random compressed index cache, every row of the tile)."""

    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    builder = harness.build_builder()
    qsa_layer = builder.build_backbone_layer(QSA_LAYER)
    qsa = qsa_layer.attention
    contract = qsa.mesh_contract
    rows = 4
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, qsa.allocated_compressed_blocks
    )
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, qsa.allocated_compressed_blocks)
    verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
    qsa_generic = qsa_layer.allocate_generic_state()
    state = qsa_generic.attention
    verify_state = qsa.allocate_verify_state()
    generator = torch.Generator().manual_seed(5)
    print(f"RESULT vmt parts merged_weight={qsa.weights.projections is not None} merged_on={qsa.merged_projections}")

    # random compressed index cache (the same bits on every device), so block scores are distinct
    _randomize(state.compressed_index_cache, generator, 1.0)

    host = torch.zeros((1, 1, 32, HIDDEN_SIZE), dtype=torch.bfloat16)
    host[:, :, :rows] = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
    tile = harness.upload_sharded(host)
    full_hidden = qsa._all_gather_hidden_rows(tile, chunk_constants)

    def linear(weight, config):
        return ttnn.linear(
            full_hidden,
            weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=config,
            compute_kernel_config=qsa.projection_compute_config,
        )

    def timed_linear(label, weight, config):
        _timed(mesh, label, lambda: _free(linear(weight, config)))

    # ---- merged projection windows vs the five linears (bitwise)
    if qsa.weights.projections is not None:
        merged = linear(qsa.weights.projections, qsa.proj_program_config)
        merged_dram = ttnn.to_memory_config(merged, ttnn.DRAM_MEMORY_CONFIG)
        for name, weight, config in (
            ("index_q", qsa.weights.index_q, qsa.index_program_config),
            ("index_k", qsa.weights.index_k, qsa.index_program_config),
            ("qg", qsa.weights.qg, qsa.qg_program_config),
            ("k", qsa.weights.k_pair_grouped, qsa.kv_program_config),
            ("v", qsa.weights.v_pair_grouped, qsa.kv_program_config),
        ):
            separate = linear(weight, config)
            separate_dram = ttnn.to_memory_config(separate, ttnn.DRAM_MEMORY_CONFIG)
            first = qsa_module.PROJECTION_FIRST_TILE[name] * 32
            cols = _shape_last(separate_dram)
            equal, worst = True, 0.0
            for m_dev, s_dev in zip(ttnn.get_device_tensors(merged_dram), ttnn.get_device_tensors(separate_dram)):
                m = ttnn.to_torch(m_dev).float()[..., first : first + cols]
                s_host = ttnn.to_torch(s_dev).float()
                equal = equal and torch.equal(m, s_host)
                worst = max(worst, float((m - s_host).abs().max()))
            print(f"RESULT vmt merged window {name}: cols {cols} bitwise={equal} max_abs_diff={worst:.3e}")
            _free(separate, separate_dram)
        _free(merged, merged_dram)
        timed_linear("parts linear merged", qsa.weights.projections, qsa.proj_program_config)
    timed_linear("parts linear index_q", qsa.weights.index_q, qsa.index_program_config)
    timed_linear("parts linear index_k", qsa.weights.index_k, qsa.index_program_config)
    timed_linear("parts linear qg", qsa.weights.qg, qsa.qg_program_config)
    timed_linear("parts linear k", qsa.weights.k_pair_grouped, qsa.kv_program_config)
    timed_linear("parts linear v", qsa.weights.v_pair_grouped, qsa.kv_program_config)
    selection_positions = [3, 30, 200, 2046, 2047, 2049, 4093, 4094, 4095, 4096, 8189, 16000, 16383, 30000]
    for position in sorted(set(selection_positions + POSITIONS)):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        verify = qsa_module.derive_qsa_verify_inputs(device_position.scalar, position_constants, verify_constants)
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        block_start_rows = ttnn.add(
            block_start_row, chunk_constants.block_start_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        bound = _bound_tensor(device_position.scalar, rows)
        index_query, raw_key = qsa._index_projection_rows(
            full_hidden, None, rope_rows.cos, rope_rows.sin, chunk_constants
        )
        _free(raw_key)

        def scores(with_bound):
            local = ttnn.experimental.indexer_score_dsa(
                index_query,
                state.compressed_index_cache,
                qsa.index_gate,
                chunk_start_idx=qsa.indexer_chunk_start,
                compute_kernel_config=qsa.indexer_compute_config,
                seq_shard_axes=[qsa_module.STAGING_AXIS],
                valid_end_tensor=bound if with_bound else None,
            )
            score_rows = ttnn.slice(
                local, (0, 0, 0, 0), (1, 1, 32, qsa.allocated_compressed_blocks), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            _free(local)
            qsa.mesh_contract.mark_local_partial(
                score_rows,
                replicated_reference=state.compressed_index_cache,
                expected_shape=(1, 1, 32, qsa.allocated_compressed_blocks),
            )
            masked = qsa._rows_fused.score_blocks_rows(
                score_rows, verify.chunk.indexer_neg_mask, cluster_axis=qsa_module.TP_AXIS
            )
            _free(score_rows)
            return masked

        def select(with_bound):
            masked = scores(with_bound)
            if with_bound:
                ids = ttnn.experimental.topk_large_indices(masked, k=qsa_module.BLOCK_TOPK, valid_length_tensor=bound)
            else:
                ids = ttnn.experimental.topk_large_indices(masked, k=qsa_module.BLOCK_TOPK)
            _free(masked)
            sparse = qsa._rows_fused.selection_rows(
                ids,
                qsa.sentinel_pad,
                chunk_constants.block_offsets_rows,
                verify.chunk.row_keep_bits,
                verify.chunk.row_fill,
            )
            _free(ids)
            return sparse

        full = select(False)
        bounded = select(True)
        a, b = _host(full).to(torch.int64), _host(bounded).to(torch.int64)
        differing = [r for r in range(32) if not torch.equal(a[0, 0, r], b[0, 0, r])]
        print(
            f"RESULT vmt bounded selection P={position} bound={(position + rows) // 4} "
            f"bitwise_rows={32 - len(differing)}/32 differing={differing[:8]}"
        )
        _free(full, bounded)
        if position in POSITIONS:
            tag = f"parts P={position}"
            _timed(
                mesh,
                f"{tag} index projection rows (2 linears + S2I + norm + rope)",
                lambda: _free(
                    *qsa._index_projection_rows(full_hidden, None, rope_rows.cos, rope_rows.sin, chunk_constants)
                ),
            )
            _timed(mesh, f"{tag} scores full", lambda: _free(scores(False)))
            _timed(mesh, f"{tag} scores bound", lambda: _free(scores(True)))
            masked = scores(False)
            _timed(
                mesh,
                f"{tag} topk full",
                lambda: _free(ttnn.experimental.topk_large_indices(masked, k=qsa_module.BLOCK_TOPK)),
            )
            _timed(
                mesh,
                f"{tag} topk bound",
                lambda: _free(
                    ttnn.experimental.topk_large_indices(masked, k=qsa_module.BLOCK_TOPK, valid_length_tensor=bound)
                ),
            )
            _free(masked)
            _timed(mesh, f"{tag} select full", lambda: _free(select(False)))
            _timed(mesh, f"{tag} select bound", lambda: _free(select(True)))
            sparse_indices = select(False)
            sparse_query, gate, qg_ws = qsa._main_tail_rows_step(
                full_hidden, rope_rows.cos, rope_rows.sin, state, verify, chunk_constants
            )

            def main_tail_only():
                qg = linear(qsa.weights.qg, qsa.qg_program_config)
                k = linear(qsa.weights.k_pair_grouped, qsa.kv_program_config)
                v = linear(qsa.weights.v_pair_grouped, qsa.kv_program_config)
                _free(qg, k, v)

            _timed(mesh, f"{tag} qg+k+v linears", main_tail_only)
            for skip in (0, qsa_module.HEAD_DIM):

                def attend(skip=skip):
                    _free(
                        ttnn.transformer.sparse_sdpa(
                            sparse_query,
                            state.packed_kv_cache,
                            sparse_indices,
                            qsa_module.HEAD_DIM,
                            kv_format=ttnn.transformer.SparseKVFormat.BF16,
                            scale=qsa_module.HEAD_DIM**-0.5,
                            k_chunk_size=ttnn.TILE_SIZE,
                            compute_kernel_config=qsa.compute_config,
                            q_zero_prefix=skip,
                        )
                    )

                _timed(mesh, f"{tag} sparse_sdpa q_zero_prefix={skip}", attend)
            _free(sparse_query, gate, qg_ws, sparse_indices)
        _free(index_query, bound, index_rows, block_start_rows, index_row, rope_index_row, block_start_row)
        rope_rows.deallocate()
        verify.deallocate()
        device_position.deallocate()
    _free(full_hidden, tile)


def _shape_last(tensor) -> int:
    return int(tuple(tensor.shape)[-1])


FORM_VARIANTS = {
    name: {
        f"QWEN38_QSA_VERIFY_{key}": value
        for key, value in zip(("MERGED", "QSKIP", "REAL_ROWS", "SDPA_REAL_ROWS", "PAD_IDS"), switches)
    }
    for name, switches in {
        "chain": ("0", "0", "0", "0", "last"),
        "real_rows": ("1", "1", "1", "0", "last"),
        "sdpa_real": ("1", "1", "1", "1", "last"),
        "sdpa_real_pad0": ("1", "1", "1", "1", "zero"),
    }.items()
}
# the chain reference keeps the KV core's late RISC zero fill; every other form zeroes early by NoC writes, and
# "real_rows_late" isolates the zero fill
FORM_VARIANTS["real_rows_late"] = dict(FORM_VARIANTS["real_rows"])
# the draft rows' form with the lane derive's RoPE tiles (single-row checks only)
FORM_VARIANTS["lane_rope"] = dict(FORM_VARIANTS["sdpa_real"])
# sparse_sdpa's K tilize on an idle core per real row (and two V halves per row)
FORM_VARIANTS["sdpa_helpers"] = dict(FORM_VARIANTS["sdpa_real"])
FORM_VARIANTS["sdpa_vsplit"] = dict(FORM_VARIANTS["sdpa_real"])
FORM_VARIANTS["sdpa_vsplit4"] = dict(FORM_VARIANTS["sdpa_real"])
# the shipped form (served_ix) with 0, 1, 2 or 4 K helpers per row, or a helper pair per row with 1, 2 or 4 V parts
# (h9, h10, h12) (served_ix: 2)
_IX_HELPERS = (
    "served_ix_h0",
    "served_ix_h1",
    "served_ix_h2",
    "served_ix_h4",
    "served_ix_h9",
    "served_ix_h10",
    "served_ix_h12",
)
# the served defaults (two V parts per row, zero-padded ids): before the real-rows selection and the in-place index
# RoPE and the one-step score slice, with the selection alone, with all three
for _name in ("served_old", "served_sel", "served_i1", "served_cw", "served_ix", "served", "served_h1") + _IX_HELPERS:
    FORM_VARIANTS[_name] = dict(FORM_VARIANTS["sdpa_real_pad0"])
# the earlier served form; + the compressed rows in one program; the index chain as one program; + the output by
# row_ccl's fp32 row reduce-scatter (served); served with one K helper per row
_ITER1 = ("chain", "served_old", "served_sel", "served_i1")
for _name, _switches in FORM_VARIANTS.items():
    _switches["QWEN38_QSA_VERIFY_SELECTION_REAL_ROWS"] = "0" if _name in ("chain", "served_old") else "1"
    _switches["QWEN38_QSA_VERIFY_ROPE_INPLACE"] = "0" if _name in ("chain", "served_old", "served_sel") else "1"
    _switches["QWEN38_QSA_VERIFY_SCORE_SLICE"] = "0" if _name in ("chain", "served_old", "served_sel") else "1"
    _switches["QWEN38_QSA_VERIFY_COMPRESSED_WRITE"] = "0" if _name in _ITER1 else "1"
    _switches["QWEN38_QSA_VERIFY_ROW_RS"] = (
        "0" if _name in _ITER1 or _name in ("served_cw", "served_ix") + _IX_HELPERS else "1"
    )
    _switches["QWEN38_QSA_VERIFY_INDEX_PROGRAM"] = "0" if _name in _ITER1 or _name == "served_cw" else "1"
    _switches["QWEN38_QSA_ROWS_KV_ZERO_EARLY"] = "0" if _name in ("chain", "real_rows_late") else "1"
    _switches["QWEN38_VMT_LANE_ROPE"] = "1" if _name == "lane_rope" else "0"
    _switches["QWEN38_QSA_VERIFY_SDPA_HELPERS"] = {
        "sdpa_helpers": "1",
        "sdpa_vsplit": "2",
        "sdpa_vsplit4": "4",
        "served_old": "2",
        "served_sel": "2",
        "served_i1": "2",
        "served_cw": "2",
        "served_ix": "2",
        "served": "2",
        "served_h1": "1",
        "served_ix_h0": "0",
        "served_ix_h1": "1",
        "served_ix_h2": "2",
        "served_ix_h4": "4",
        "served_ix_h9": "9",
        "served_ix_h10": "10",
        "served_ix_h12": "12",
    }.get(_name, "0")
# QWEN38_VMT_FORMS: comma-separated forms to check and time besides the chain (default: all)
_FORMS = {name for name in os.environ.get("QWEN38_VMT_FORMS", "").split(",") if name}
if _FORMS:
    FORM_VARIANTS = {name: switches for name, switches in FORM_VARIANTS.items() if name == "chain" or name in _FORMS}


@_selected
@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_verify_qsa_forms(tp_harness, monkeypatch):
    """forward_verify_generic under each FORM_VARIANTS switch set against the chain form, on random KV and compressed
    index caches: the output tile and the caches it writes, bit for bit, at many positions (the verify rows R = 4 and
    the draft's single-row form); then each form's verify half (GR read -> QSA -> GR write) timed."""

    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    builder = harness.build_builder()
    qsa_layer = builder.build_backbone_layer(QSA_LAYER)
    qsa = qsa_layer.attention
    contract = qsa.mesh_contract
    if qsa._row_reduce_scatter is not None:
        row_ccl.prepare(mesh, row_ccl.ROWS_MAX)  # the verify's R rows, as the server
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, qsa.allocated_compressed_blocks
    )
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, qsa.allocated_compressed_blocks)
    qsa_generic = qsa_layer.allocate_generic_state()
    state = qsa_generic.attention
    verify_state = qsa.allocate_verify_state()
    generator = torch.Generator().manual_seed(11)

    print(
        f"RESULT vmt forms merged_weight={qsa.weights.projections is not None} rows_fused={qsa._rows_fused is not None}"
    )
    _randomize(state.compressed_index_cache, generator, 1.0)
    _randomize(state.packed_kv_cache, generator, 1.0)
    _randomize(verify_state.raw_history, generator, 1.0)

    def tile(rows):
        host = torch.zeros((1, 1, 32, HIDDEN_SIZE), dtype=torch.bfloat16)
        host[:, :, :rows] = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        return harness.upload_sharded(host)

    def run(position, rows, single_row, hidden, shift=0):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position, rope_shift=shift)
        constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
        dram = ttnn.DRAM_MEMORY_CONFIG
        lane_rope = single_row and os.environ.get("QWEN38_VMT_LANE_ROPE") == "1"
        shift_row = None
        if lane_rope:
            shift_row = ttnn.multiply(device_position.ones_row, device_position.shift, memory_config=dram)
        verify = qsa_module.derive_qsa_verify_inputs(
            device_position.scalar,
            position_constants,
            constants,
            single_row=single_row,
            rope_tables=(rope_table.cos_table, rope_table.sin_table) if lane_rope else None,
            rope_shift_row=shift_row,
        )
        _free(shift_row)
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
        if lane_rope:
            if verify.lane_rope is None:
                raise RuntimeError("the lane derive did not keep its RoPE tiles")
            rope_rows = Qwen38TTNNRoPEInputs(None, *verify.lane_rope)
            verify = dataclasses.replace(verify, lane_rope=None)
        else:
            rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        output = qsa.forward_verify_generic(
            hidden,
            state,
            verify_state,
            cos=rope_rows.cos,
            sin=rope_rows.sin,
            block_start_cos=rope_rows.block_start_cos,
            block_start_sin=rope_rows.block_start_sin,
            verify=verify,
            constants=chunk_constants,
        )
        result = harness.download_sharded(output)
        kv = _host(state.packed_kv_cache)
        compressed = _host(state.compressed_index_cache)
        raw = _host(verify_state.raw_rows)
        _free(output, index_rows, block_start_rows, index_row, rope_index_row, block_start_row)
        rope_rows.deallocate()
        verify.deallocate()
        constants.deallocate()
        device_position.deallocate()
        return result, kv, compressed, raw

    def set_variant(name):
        for key, value in FORM_VARIANTS[name].items():
            monkeypatch.setenv(key, value)

    checks = [(p, 4, False) for p in (3, 30, 200, 2045, 2046, 2047, 2049, 4093, 4094, 4095, 8190, 16000, 16381, 30000)]
    checks = [(p, r, single, 0) for p, r, single in checks]
    checks += [(p, 1, True, 0) for p in (200, 4095, 16000)] + [(4095, 1, True, 1024), (16001, 1, True, 12)]
    failures = []
    for position, rows, single_row, shift in checks:
        hidden = tile(rows)
        set_variant("chain")
        reference = run(position, rows, single_row, hidden, shift)
        for name in FORM_VARIANTS:
            if name == "chain" or (name == "lane_rope" and not single_row):
                continue
            set_variant(name)
            try:
                got = run(position, rows, single_row, hidden, shift)
            except Exception as error:
                print(f"RESULT vmt form {name} P={position} FAILED {type(error).__name__}: {str(error)[:300]}")
                failures.append((name, position, rows, shift, type(error).__name__))
                continue
            real = [r for r in range(rows) if torch.equal(got[0][0, 0, r], reference[0][0, 0, r])]
            all_rows = torch.equal(got[0], reference[0])
            caches = [torch.equal(a, b) for a, b in zip(got[1:], reference[1:])]
            finite = bool(torch.isfinite(got[0]).all())
            worst = float((got[0][0, 0, :rows] - reference[0][0, 0, :rows]).abs().max())
            print(
                f"RESULT vmt form {name} P={position} S={shift} R={rows} single={single_row}: real rows bitwise "
                f"{len(real)}/{rows} all rows {all_rows} kv/compressed/raw {caches} finite {finite} "
                f"max_abs_diff {worst:.3e}"
            )
            if len(real) != rows or not all(caches) or not finite:
                failures.append((name, position, rows, shift, "not bitwise"))
        _free(hidden)
    print(f"RESULT vmt forms failures={failures}")

    for position in POSITIONS * int(os.environ.get("QWEN38_VMT_REPEAT", "1")):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=4)
        dram = ttnn.DRAM_MEMORY_CONFIG
        for name in [n for n in ("chain", "real_rows") if n in FORM_VARIANTS]:
            set_variant(name)
            _timed(
                mesh,
                f"form {name} P={position} derive_qsa_verify_inputs R=4",
                lambda: qsa_module.derive_qsa_verify_inputs(
                    device_position.scalar, position_constants, constants
                ).deallocate(),
            )
            _timed(
                mesh,
                f"form {name} P={position} derive_qsa_verify_inputs single_row",
                lambda: qsa_module.derive_qsa_verify_inputs(
                    device_position.scalar, position_constants, constants, single_row=True
                ).deallocate(),
            )
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
        rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        for name in FORM_VARIANTS:
            if name == "lane_rope":
                continue
            set_variant(name)
            verify = qsa_module.derive_qsa_verify_inputs(device_position.scalar, position_constants, constants)
            box = [
                harness.upload_sharded(
                    (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(
                        torch.bfloat16
                    )
                )
            ]

            def step():
                block, gr_state = qsa_layer.attention_gr.read_rows(box[0], flat_views=True)
                hidden = qsa.forward_verify_generic(
                    block,
                    state,
                    verify_state,
                    cos=rope_rows.cos,
                    sin=rope_rows.sin,
                    block_start_cos=rope_rows.block_start_cos,
                    block_start_sin=rope_rows.block_start_sin,
                    verify=verify,
                    constants=chunk_constants,
                )
                _free(block)
                out = qsa_layer.attention_gr.write_rows(hidden, gr_state)
                _free(hidden, box[0], gr_state.injection)
                box[0] = out

            _timed(mesh, f"form {name} P={position} verify qsa_half", step)
            _free(box[0])
            if name == "served" and os.environ.get("QWEN38_VMT_SERVED_STAGES") == "1":
                hidden = harness.upload_sharded(
                    (torch.randn((1, 1, 32, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
                )
                for stop in range(1, len(SERVED_STAGES) + 1):
                    _timed(
                        mesh,
                        f"form served P={position} stage {stop} {SERVED_STAGES[stop - 1]}",
                        _served_prefix(qsa, hidden, state, verify_state, rope_rows, verify, chunk_constants, stop),
                    )
                _free(hidden)
            verify.deallocate()
        rope_rows.deallocate()
        _free(index_rows, block_start_rows, index_row, rope_index_row, block_start_row)
        constants.deallocate()
        device_position.deallocate()
    assert not failures, failures


def _mm_1d(grid, in0_block_w, per_core_m, per_core_n, fuse_batch):
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=per_core_m,
        out_block_w=per_core_n,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        fuse_batch=fuse_batch,
        fused_activation=None,
        mcast_in0=True,
    )


def _mm_2d(grid, in0_block_w, per_core_m, per_core_n):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=True,
    )


@_selected
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_mtp_input_projection_configs(tp_harness):
    """The MTP input fusion's fc linears (bf16 [2560, 640] per device, HiFi4, fp32 dest, no L1 accumulation) under
    explicit program configs against the default one: bitwise on every device, and each one's traced time. Shapes of
    the verify tail's rows form ([1, B, 32, 2560], B = 1 embedding / 4 residual branches) and the draft's 1-row form."""

    harness = tp_harness
    mesh = harness.mesh_device
    generator = torch.Generator().manual_seed(3)
    weight = ttnn.from_torch(
        (torch.randn((1, 1, HIDDEN_SIZE, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )
    config = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    k_tiles, n_tiles = HIDDEN_SIZE // 32, HIDDEN_SIZE // 4 // 32
    for batch, rows in ((1, 32), (4, 32), (1, 1), (4, 1)):
        activation = harness.upload_replicated(
            (torch.randn((1, batch, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        )
        m_tiles = batch * ((rows + 31) // 32)

        def run(program_config):
            kwargs = {} if program_config is None else {"program_config": program_config}
            return ttnn.linear(
                activation,
                weight,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=config,
                **kwargs,
            )

        reference = run(None)
        expected = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(reference)]
        _free(reference)
        variants = {"default": None}
        for w in (4, 8, 10, 16):
            variants[f"1d20_k{w}"] = _mm_1d((10, 2), w, m_tiles, 1, True)
        variants["1d10_k8"] = _mm_1d((10, 1), 8, m_tiles, 2, True)
        if m_tiles > 1:
            variants["2d_10x4_k8"] = _mm_2d((10, m_tiles), 8, 1, 2)
            variants["2d_5x4_k8"] = _mm_2d((5, m_tiles), 8, 1, 4)
        for name, program_config in variants.items():
            tag = f"mtp_input B={batch} rows={rows} {name}"
            try:
                got = run(program_config)
                bitwise = all(torch.equal(ttnn.to_torch(t), e) for t, e in zip(ttnn.get_device_tensors(got), expected))
                _free(got)
            except Exception as error:
                print(f"RESULT vmt {tag} FAILED {type(error).__name__}: {str(error)[:200]}")
                continue
            print(f"RESULT vmt {tag} bitwise={bitwise}")
            _timed(mesh, tag, lambda program_config=program_config: _free(run(program_config)))
        _free(activation)
    _free(weight)


def _snapshot(tensors):
    return [(t, t.tensor_topology(), [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]) for t in tensors]


def _restore(snapshot):
    for tensor, topology, shards in snapshot:
        mesh = tensor.device()
        source = ttnn.from_torch(
            torch.stack(shards).reshape(len(shards) * shards[0].shape[0], *shards[0].shape[1:]),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=mesh,
            memory_config=tensor.memory_config(),
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        ttnn.copy(source, tensor)
        tensor.update_tensor_topology(topology)
        _free(source)


@_selected
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_draft_layer_forms(tp_harness):
    """A draft row through a QSA layer two ways, from the same caches and input row: the rows form the draft trace
    runs today (the 32-row verify GR / QSA forms on the padded row, single-row QSA inputs) and the 1-row decode body
    after the device hand-off (QWEN38_MTP_DRAFT_FORM=decode), with qsa_attend on and off. Both forms run the same 1-row
    MoE program, so its input (compared) stands in for its output. Bitwise per device on the output residual row, the
    MoE input and the KV cache row the row writes; each form's traced time."""

    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    builder = harness.build_builder()
    layer = builder.build_backbone_layer(QSA_LAYER)
    qsa = layer.attention
    contract = qsa.mesh_contract
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, qsa.allocated_compressed_blocks
    )
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, qsa.allocated_compressed_blocks)
    verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=1)
    generic = layer.allocate_generic_state()
    qsa_state = qsa.allocate_verify_state()
    ring_select_table = mtp_v2._upload_replicated(
        mesh,
        contract,
        qsa_module.verify_handoff_ring_select_table(),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        label="ring select table",
    )
    generator = torch.Generator().manual_seed(21)
    _randomize(generic.attention.compressed_index_cache, generator, 1.0)
    _randomize(generic.attention.packed_kv_cache, generator, 1.0)
    _randomize(qsa_state.raw_history, generator, 1.0)
    mixed_host = (torch.randn((1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE), generator=generator) * 0.05).to(torch.bfloat16)
    mixed_source = harness.upload_sharded(mixed_host)
    dram = ttnn.DRAM_MEMORY_CONFIG

    def mixed_row():
        row = ttnn.clone(mixed_source, memory_config=dram)
        row.update_tensor_topology(mixed_source.tensor_topology())
        return row

    for position in (200, 4095, 16000):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        scalar = device_position.scalar
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        rope = rope_table.rows(rope_index_row, block_start_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
        block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
        rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        qsa_rows_inputs = qsa_module.derive_qsa_verify_inputs(
            scalar, position_constants, verify_constants, single_row=True
        )
        qsa_position = qsa_module.derive_qsa_position_inputs(scalar, position_constants)
        snapshot = _snapshot(
            [generic.attention.packed_kv_cache, generic.attention.compressed_index_cache, qsa_state.raw_history]
        )

        def rows_form():
            # _forward_layer_verify's sequence with the MoE replaced by its input (both forms run the same 1-row MoE
            # program on that input): GR read rows -> QSA verify -> GR write rows -> MLP GR read rows -> MLP GR write
            mixed = mtp_v2._pad_rows(mixed_row(), 1, label="draft mixed row")
            block, gr_state = layer.attention_gr.read_rows(mixed, flat_views=True)
            hidden = qsa.forward_verify_generic(
                block,
                generic.attention,
                qsa_state,
                cos=rope_rows.cos,
                sin=rope_rows.sin,
                block_start_cos=rope_rows.block_start_cos,
                block_start_sin=rope_rows.block_start_sin,
                verify=qsa_rows_inputs,
                constants=chunk_constants,
            )
            _free(block)
            residual = layer.attention_gr.write_rows(hidden, gr_state)
            _free(hidden, mixed, gr_state.injection)
            mlp_input, mlp_state = layer.mlp_gr.read_rows(residual, flat_views=True)
            moe_input = ttnn.slice(mlp_input, (0, 0, 0, 0), (1, 1, 1, 640), memory_config=dram)
            moe_input.update_tensor_topology(mlp_input.tensor_topology())
            stand_in = ttnn.clone(moe_input, memory_config=dram)
            stand_in.update_tensor_topology(moe_input.tensor_topology())
            out = layer.mlp_gr.write_rows(mtp_v2._pad_rows(stand_in, 1, label="draft MoE stand-in"), mlp_state)
            _free(mlp_input, mlp_state.residual, mlp_state.injection, stand_in)
            row = ttnn.slice(out, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, 1, 640), memory_config=dram)
            row.update_tensor_topology(out.tensor_topology())
            _free(out)
            return row, moe_input

        def decode_form():
            # the layer's 1-row decode body with the same stand-in for the MoE
            qsa.handoff_verify_state_device(
                generic.attention,
                qsa_state,
                position_scalar=scalar,
                constants=position_constants,
                arange32_lanes=chunk_constants.arange32_lanes,
                ring_select_table=ring_select_table,
            )
            mixed = mixed_row()
            block, gr_state = layer.attention_gr.read(mixed)
            hidden = qsa.forward_decode_generic(
                block,
                generic.attention,
                cos=rope.cos,
                sin=rope.sin,
                block_start_cos=rope.block_start_cos,
                block_start_sin=rope.block_start_sin,
                position=qsa_position,
            )
            _free(block)
            residual = layer.attention_gr.write(hidden, gr_state)
            _free(hidden, gr_state.residual, gr_state.injection)
            mlp_input, mlp_state = layer.mlp_gr.read(residual)
            stand_in = ttnn.clone(mlp_input, memory_config=dram)
            stand_in.update_tensor_topology(mlp_input.tensor_topology())
            out = layer.mlp_gr.write(stand_in, mlp_state)
            _free(stand_in, mlp_state.residual, mlp_state.injection)
            return out, mlp_input

        results = {}
        for name, body, attend in (
            ("rows", rows_form, None),
            ("decode_chain", decode_form, False),
            ("decode_attend", decode_form, True),
        ):
            _restore(snapshot)
            if attend is not None:
                qsa.use_qsa_attend(attend)
            try:
                out, moe_input = body()
                results[name] = (
                    [ttnn.to_torch(d) for d in ttnn.get_device_tensors(out)],
                    _host(generic.attention.packed_kv_cache)[0, 0, position].clone(),
                    [ttnn.to_torch(d) for d in ttnn.get_device_tensors(moe_input)],
                )
                _free(out, moe_input)
            except Exception as error:
                print(f"RESULT vmt draft form {name} P={position} FAILED {type(error).__name__}: {str(error)[:300]}")
                traceback.print_exc()
        if "rows" in results:
            reference, kv_reference, moe_reference = results["rows"]
            for name, (shards, kv_row, moe_shards) in results.items():
                if name == "rows":
                    continue
                bitwise = all(torch.equal(a, b) for a, b in zip(shards, reference))
                worst = max(float((a.float() - b.float()).abs().max()) for a, b in zip(shards, reference))
                moe_bitwise = all(torch.equal(a, b) for a, b in zip(moe_shards, moe_reference))
                print(
                    f"RESULT vmt draft form {name} vs rows P={position}: residual bitwise={bitwise} "
                    f"max_abs_diff={worst:.3e} moe_input bitwise={moe_bitwise} "
                    f"kv_row bitwise={torch.equal(kv_row, kv_reference)}"
                )
        _restore(snapshot)
        _timed(mesh, f"draft form rows P={position}", lambda: _free(*rows_form()))
        for attend in (False, True):
            qsa.use_qsa_attend(attend)
            _timed(mesh, f"draft form decode attend={attend} P={position}", lambda: _free(*decode_form()))
        qsa_position.deallocate()
        qsa_rows_inputs.deallocate()
        rope_rows.deallocate()
        rope.deallocate()
        _free(index_rows, block_start_rows, index_row, rope_index_row, block_start_row)
        device_position.deallocate()


@_selected
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_verify_projection_blocks(tp_harness):
    """The verify tile's DRAM-sharded projections (GDN in / out, QSA merged / out) with every K block width that
    divides the K tiles per storage core, against the production width: bitwise per device and traced time."""

    harness = tp_harness
    mesh = harness.mesh_device
    builder = harness.build_builder()
    gdn = builder.build_backbone_layer(GDN_LAYER).attention
    qsa = builder.build_backbone_layer(QSA_LAYER).attention
    generator = torch.Generator().manual_seed(9)
    cases = [
        (
            "gdn in",
            gdn.weights.qkvzab,
            gdn.in_proj_act_memory_config,
            gdn.in_proj_program_config,
            gdn.projection_compute_config,
        ),
        (
            "gdn out",
            gdn.weights.out,
            gdn.out_proj_act_memory_config,
            gdn.out_proj_program_config,
            gdn.projection_compute_config,
        ),
        ("qsa out", qsa.weights.out, qsa.out_act_memory_config, qsa.out_program_config, qsa.projection_compute_config),
    ]
    if qsa.weights.projections is not None:
        cases.append(
            (
                "qsa merged",
                qsa.weights.projections,
                qsa.hidden_act_memory_config,
                qsa.proj_program_config,
                qsa.projection_compute_config,
            )
        )
    for label, weight, act_config, production, compute_config in cases:
        k = int(tuple(weight.shape)[2])
        host = torch.zeros((1, 1, 32, k), dtype=torch.bfloat16)
        host[:, :, :4] = (torch.randn((1, 1, 4, k), generator=generator) * 0.5).to(torch.bfloat16)
        activation = ttnn.from_torch(
            host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=act_config,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
        )
        shard_k_tiles = act_config.shard_spec.shape[1] // 32

        def run(config):
            return ttnn.linear(
                activation,
                weight,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=config,
                compute_kernel_config=compute_config,
            )

        reference = run(production)
        expected = [
            ttnn.to_torch(t) for t in ttnn.get_device_tensors(ttnn.to_memory_config(reference, ttnn.DRAM_MEMORY_CONFIG))
        ]
        _free(reference)
        print(f"RESULT vmt proj {label} production in0_block_w={production.in0_block_w} shard_k_tiles={shard_k_tiles}")
        _timed(mesh, f"proj {label} production", lambda: _free(run(production)))
        for width in [w for w in range(1, shard_k_tiles + 1) if shard_k_tiles % w == 0 and w != production.in0_block_w]:
            config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                in0_block_w=width,
                per_core_M=production.per_core_M,
                per_core_N=production.per_core_N,
                fused_activation=None,
                num_workers_per_dram_bank=production.num_workers_per_dram_bank,
                use_multicore_pipeline=getattr(production, "use_multicore_pipeline", False),
            )
            try:
                got = run(config)
                got_host = [
                    ttnn.to_torch(t)
                    for t in ttnn.get_device_tensors(ttnn.to_memory_config(got, ttnn.DRAM_MEMORY_CONFIG))
                ]
                _free(got)
            except Exception as error:
                print(f"RESULT vmt proj {label} k{width} FAILED {type(error).__name__}: {str(error)[:200]}")
                continue
            bitwise = all(torch.equal(a, b) for a, b in zip(got_host, expected))
            print(f"RESULT vmt proj {label} k{width} bitwise={bitwise}")
            _timed(mesh, f"proj {label} k{width}", lambda config=config: _free(run(config)))
        _free(activation)


@_selected
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_verify_lane_derive(tp_harness):
    """derive_qsa_verify_inputs with the fused lane derive (rope_tables given) against the op chain: every field bitwise
    on device 0 at many positions, for R = 4 and the draft's single-row form; then both forms timed."""

    harness = tp_harness
    mesh = harness.mesh_device
    contract = harness.contract
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    tables = (rope_table.cos_table, rope_table.sin_table)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    fields = ("kv_block_start_next", "kv_read_row", "stage_keep", "stage_a_select", "stage_b_select", "pool_select")
    chunk_fields = ("kv_block_start", "indexer_neg_mask", "row_keep_bits", "row_fill")

    def host_fields(inputs):
        got = {name: _host(getattr(inputs, name)) for name in fields if getattr(inputs, name) is not None}
        got.update({f"chunk.{name}": _host(getattr(inputs.chunk, name)) for name in chunk_fields})
        got.update({f"block_index[{i}]": _host(t) for i, t in enumerate(inputs.chunk.block_index_i32)})
        return got

    for rows, single in ((4, False), (1, True)):
        constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
        for position in (0, 1, 3, 30, 200, 2045, 2047, 2048, 2051, 4093, 4095, 8190, 16000, 16381, 30000, 32700):
            device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
            chain = qsa_module.derive_qsa_verify_inputs(
                device_position.scalar, position_constants, constants, single_row=single
            )
            lane = qsa_module.derive_qsa_verify_inputs(
                device_position.scalar, position_constants, constants, single_row=single, rope_tables=tables
            )
            a, b = host_fields(chain), host_fields(lane)
            differing = [name for name in a if not torch.equal(a[name].view(-1), b[name].view(-1))]
            print(f"RESULT vmt lane derive R={rows} single={single} P={position}: bitwise={not differing} {differing}")
            chain.deallocate()
            lane.deallocate()
            if position in POSITIONS:
                scalar = device_position.scalar
                _timed(
                    mesh,
                    f"lane derive chain R={rows} P={position}",
                    lambda: qsa_module.derive_qsa_verify_inputs(
                        scalar, position_constants, constants, single_row=single
                    ).deallocate(),
                )
                _timed(
                    mesh,
                    f"lane derive fused R={rows} P={position}",
                    lambda: qsa_module.derive_qsa_verify_inputs(
                        scalar, position_constants, constants, single_row=single, rope_tables=tables
                    ).deallocate(),
                )
            device_position.deallocate()
        constants.deallocate()


# (label, valid tokens; 0: all 32)
SDPA_FORMS = [("base", 0), ("valid4", 4), ("valid1", 1)]


@_selected
@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_sparse_sdpa_gather_forms(tp_harness):
    """The verify's sparse_sdpa (32 query rows, 32-key chunks) on all tokens and on valid tokens only (the padding rows
    written as zeros): each form compared with the all-token one on every device (the valid rows bit for bit, the
    padding rows zero) and timed."""

    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    builder = harness.build_builder()
    qsa_layer = builder.build_backbone_layer(QSA_LAYER)
    qsa = qsa_layer.attention
    contract = qsa.mesh_contract
    rows = 4
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, qsa.allocated_compressed_blocks
    )
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, qsa.allocated_compressed_blocks)
    verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
    qsa_generic = qsa_layer.allocate_generic_state()
    state = qsa_generic.attention
    generator = torch.Generator().manual_seed(7)
    _randomize(state.compressed_index_cache, generator, 1.0)
    _randomize(state.packed_kv_cache, generator, 1.0)

    host = torch.zeros((1, 1, 32, HIDDEN_SIZE), dtype=torch.bfloat16)
    host[:, :, :rows] = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
    tile = harness.upload_sharded(host)
    full_hidden = qsa._all_gather_hidden_rows(tile, chunk_constants)

    def attend(query, indices, valid):
        return ttnn.transformer.sparse_sdpa(
            query,
            state.packed_kv_cache,
            indices,
            qsa_module.HEAD_DIM,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=qsa_module.HEAD_DIM**-0.5,
            k_chunk_size=ttnn.TILE_SIZE,
            compute_kernel_config=qsa.compute_config,
            q_zero_prefix=qsa_module.HEAD_DIM,
            **({"valid_tokens": valid} if valid else {}),
        )

    for position in sorted(set(POSITIONS + [4095, 30000])):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        verify = qsa_module.derive_qsa_verify_inputs(device_position.scalar, position_constants, verify_constants)
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        block_start_rows = ttnn.add(
            block_start_row, chunk_constants.block_start_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        index_query, raw_key = qsa._index_projection_rows(
            full_hidden, None, rope_rows.cos, rope_rows.sin, chunk_constants
        )
        _free(raw_key)
        masked = qsa._score_blocks_chunk(index_query, state, verify.chunk)
        _free(index_query)
        sparse_indices = qsa._materialize_rows_chunk(masked, verify.chunk, chunk_constants)
        sparse_query, gate, qg_ws = qsa._main_tail_rows_step(
            full_hidden, rope_rows.cos, rope_rows.sin, state, verify, chunk_constants
        )
        ids = _host(sparse_indices).to(torch.int64)
        keys = [int(((ids[0, 0, r] != 0xFFFFFFFF) & (ids[0, 0, r] != -1)).sum()) for r in range(rows)]
        reference = attend(sparse_query, sparse_indices, 0)
        expected = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(reference)]
        _free(reference)
        for label, valid in SDPA_FORMS:
            tag = f"sdpa P={position} keys={keys} {label}"
            output = attend(sparse_query, sparse_indices, valid)
            got = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(output)]
            _free(output)
            checked = valid or 32
            equal = all(torch.equal(g[:, :, :checked], e[:, :, :checked]) for g, e in zip(got, expected))
            worst = max(
                float((g[:, :, :checked].float() - e[:, :, :checked].float()).abs().max())
                for g, e in zip(got, expected)
            )
            zeros = all(not torch.any(g[:, :, checked:] != 0) for g in got)
            finite = all(bool(torch.isfinite(g.float()).all()) for g in got)
            print(
                f"RESULT vmt {tag} bitwise_rows<{checked}={equal} max_abs_diff={worst:.3e} "
                f"padding_zero={zeros} finite={finite}"
            )
            _timed(mesh, tag, lambda valid=valid: _free(attend(sparse_query, sparse_indices, valid)))
        _free(sparse_query, gate, qg_ws, sparse_indices)
        rope_rows.deallocate()
        verify.deallocate()
        device_position.deallocate()
        _free(index_rows, block_start_rows, index_row, rope_index_row, block_start_row)
    _free(full_hidden, tile)
