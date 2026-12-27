# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The QSA block top-k (k = 512) on the allocated row at a long context, in this process's form of
TT_TOPK_LARGE_INDICES_WIDE_K512 (unset: rows longer than 32 chunks of 512 take K' 1024, fused, row split; 0: K' 512,
the Classic body). The flag is read once per process: the other form is the same test in another item.

- ``test_topk_wide_correct``: rows of QWEN38_TKW_ALLOC / 4 blocks with tied and untied bf16 scores, searched over an
  on-device bound with NaN and +max garbage past it (the served verify leaves those columns unwritten): the kept ids
  are distinct, under the bound, and hold the reference top-k's values; their order against value-descending,
  index-ascending, and against the same values in a 16384-wide row (32 chunks: the fused K' 512 body).
- ``test_topk_wide_timing``: traced µs per call, R = 1 and 4 rows, whole row and bounded (labels as
  test_qsa_verify_bound_device.test_topk_wide_row, so the two forms line up across items).
- ``test_topk_wide_layer``: one QSA layer (3) with checkpoint weights: the 1-row decode half with its bound and the
  verify half (R = 4, lean derive, verify bound) traced at QWEN38_TKW_POSITIONS (default 200,16000,130000).

Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (layer test); QWEN38_TKW_TIMING (default 1, 0 under
TT_METAL_WATCHER).
"""

import dataclasses
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, RESIDUAL_BRANCHES
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import (
    _PARAMS,
    QSA_LAYER,
    _free,
    _host,
    _randomize,
    _timed,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38TTNNDevicePosition,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ALLOCATED_CONTEXT = int(os.environ.get("QWEN38_TKW_ALLOC", "131072"))
POSITIONS = [int(p) for p in os.environ.get("QWEN38_TKW_POSITIONS", "200,16000,130000").split(",") if p]
WIDE_FORM = "k512" if os.environ.get("TT_TOPK_LARGE_INDICES_WIDE_K512") == "0" else "k1024"
# the timed tests (op alone, layer halves) skip under the watcher, whose per-kernel overhead makes their µs meaningless
TIMING = os.environ.get("QWEN38_TKW_TIMING", "0" if os.environ.get("TT_METAL_WATCHER") else "1") != "0"
NARROW_WIDTH = 32 * 512
K = qsa_module.BLOCK_TOPK


def _upload(mesh, host, dtype):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _bound(mesh, valid):
    return _upload(mesh, torch.tensor([[[[valid]]]], dtype=torch.int64), ttnn.uint32)


def _row_values(generator, levels, width):
    if levels:
        return torch.randint(0, levels, (1, 1, 1, width), generator=generator).float()
    return torch.randn((1, 1, 1, width), generator=generator)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_wide_correct(mesh_device):
    mesh = mesh_device
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    generator = torch.Generator().manual_seed(41)
    big = torch.finfo(torch.bfloat16).max
    failures = []
    for levels in (4, 64, 0):
        for valid in (1, 50, 511, 512, 700, 1025, 4000, 9000, 16000, 16384, 20000, 24001, 32000, blocks):
            if valid > blocks:
                continue
            values = _row_values(generator, levels, blocks).to(torch.bfloat16).float()
            host = values.clone()
            host[..., valid::2] = float("nan")
            host[..., valid + 1 :: 2] = big
            scores = _upload(mesh, host.to(torch.bfloat16), ttnn.bfloat16)
            bound = _bound(mesh, valid)
            out = ttnn.experimental.topk_large_indices(scores, k=K, valid_length_tensor=bound)
            kept = min(valid, K)
            ids = _host(out).to(torch.int64).flatten()[:kept]
            _free(scores, bound, out)
            row = values.flatten()
            in_range = bool(((ids >= 0) & (ids < valid)).all())
            distinct = len(set(ids.tolist())) == kept
            got = row[ids.clamp(0, blocks - 1)]
            reference = torch.topk(row[:valid], kept).values
            values_equal = torch.equal(got.sort(descending=True).values, reference)
            descending = bool((got[1:] <= got[:-1]).all())
            # value descending, index ascending (stable sort of the negated values)
            order = torch.sort(-row[:valid], stable=True).indices[:kept]
            ordered = torch.equal(ids, order)
            print(
                f"RESULT tkw {WIDE_FORM} correct levels={levels} valid={valid}: in range {in_range} distinct "
                f"{distinct} values {values_equal} descending {descending} value-desc-index-asc {ordered}",
                flush=True,
            )
            if not (in_range and distinct and values_equal):
                failures.append((levels, valid))

    # the same values in the narrow row (the fused K' 512 body) and at the head of the wide row
    if blocks > NARROW_WIDTH:
        for levels in (4, 64, 0):
            for valid in (700, 9000, NARROW_WIDTH):
                values = _row_values(generator, levels, NARROW_WIDTH)
                values[..., valid:] = qsa_module.INDEXER_MASK_VALUE
                wide = torch.full((1, 1, 1, blocks), qsa_module.INDEXER_MASK_VALUE)
                wide[..., :NARROW_WIDTH] = values
                ids = []
                for host in (values, wide):
                    scores = _upload(mesh, host.to(torch.bfloat16), ttnn.bfloat16)
                    bound = _bound(mesh, valid)
                    out = ttnn.experimental.topk_large_indices(scores, k=K, valid_length_tensor=bound)
                    ids.append(_host(out).to(torch.int64).flatten()[: min(valid, K)])
                    _free(scores, bound, out)
                print(
                    f"RESULT tkw {WIDE_FORM} narrow-vs-wide levels={levels} valid={valid}: order equal "
                    f"{torch.equal(ids[0], ids[1])} sets equal {set(ids[0].tolist()) == set(ids[1].tolist())}",
                    flush=True,
                )
    print(f"RESULT tkw {WIDE_FORM} correct failures={failures}", flush=True)
    assert not failures, failures


@pytest.mark.skipif(not TIMING, reason="timed tests are off (QWEN38_TKW_TIMING=0 or the watcher)")
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_wide_timing(mesh_device):
    mesh = mesh_device
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    generator = torch.Generator().manual_seed(37)
    for rows in (1, 4):
        scores = _upload(mesh, torch.randn((1, 1, rows, blocks), generator=generator).to(torch.bfloat16), ttnn.bfloat16)
        _timed(
            mesh,
            f"topk R={rows} width={blocks} full [{WIDE_FORM}]",
            lambda: _free(ttnn.experimental.topk_large_indices(scores, k=K)),
        )
        for valid in (50, 4000, 16000, 16384, 24000, 32000):
            if valid > blocks:
                continue
            bound = _bound(mesh, valid)
            _timed(
                mesh,
                f"topk R={rows} width={blocks} bound={valid} [{WIDE_FORM}]",
                lambda: _free(ttnn.experimental.topk_large_indices(scores, k=K, valid_length_tensor=bound)),
            )
            _free(bound)
        _free(scores)


def _decode_bound(position_scalar):
    """max((P + 1) // 4, 1), UINT32 ROW_MAJOR [1,1,1,1] (the plain step's selection bound)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    ahead = ttnn.add(position_scalar, 1, memory_config=dram)
    blocks = ttnn.bitwise_right_shift(ahead, 2, memory_config=dram)
    bound = ttnn.maximum(blocks, 1, memory_config=dram)
    _free(ahead, blocks)
    return bound


@pytest.mark.skipif(not TIMING, reason="timed tests are off (QWEN38_TKW_TIMING=0 or the watcher)")
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_wide_layer(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    builder = harness.build_builder()
    builder.qsa_cache_capacity = ALLOCATED_CONTEXT  # the layer's caches only; the weights do not depend on it
    qsa_layer = builder.build_backbone_layer(QSA_LAYER)
    qsa = qsa_layer.attention
    contract = qsa.mesh_contract
    blocks = qsa.allocated_compressed_blocks
    dram = ttnn.DRAM_MEMORY_CONFIG
    assert blocks * qsa_module.COMPRESS_RATIO == ALLOCATED_CONTEXT
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    rope_tables = (rope_table.cos_table, rope_table.sin_table)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=4)
    state = qsa_layer.allocate_generic_state().attention
    verify_state = qsa.allocate_verify_state()
    lean = qsa_module.verify_derive_lean([qsa])
    generator = torch.Generator().manual_seed(43)
    _randomize(state.compressed_index_cache, generator, 1.0)
    _randomize(state.packed_kv_cache, generator, 1.0)
    _randomize(verify_state.raw_history, generator, 1.0)
    print(f"RESULT tkw {WIDE_FORM} layer alloc={ALLOCATED_CONTEXT} blocks={blocks} lean={lean}", flush=True)

    for position in POSITIONS:
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        block_start_row = device_position.rope_block_start_index_row(index_row)

        # the plain step's QSA half (GR read -> QSA decode with its selection bound -> GR write)
        rope = rope_table.rows(rope_index_row, block_start_row)
        qsa_position = qsa_module.derive_qsa_position_inputs(device_position.scalar, position_constants)
        decode_bound = _decode_bound(device_position.scalar)
        position_inputs = dataclasses.replace(qsa_position, selection_bound=decode_bound)
        box = [
            harness.upload_sharded(
                (torch.randn((1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
            )
        ]

        def decode_half():
            block, gr_state = qsa_layer.attention_gr.read(box[0])
            hidden = qsa.forward_decode_generic(
                block,
                state,
                cos=rope.cos,
                sin=rope.sin,
                block_start_cos=rope.block_start_cos,
                block_start_sin=rope.block_start_sin,
                position=position_inputs,
            )
            _free(block)
            box[0] = qsa_layer.attention_gr.write(hidden, gr_state)
            _free(hidden, gr_state.residual, gr_state.injection)

        _timed(mesh, f"P={position} decode qsa_half bound=1 [{WIDE_FORM}]", decode_half)
        _free(box[0], decode_bound)
        rope.deallocate()
        qsa_position.deallocate()

        # the verify half at R = 4 as served (lean derive with its bound, RoPE rows from the table)
        verify = qsa_module.derive_qsa_verify_inputs(
            device_position.scalar,
            position_constants,
            verify_constants,
            rope_tables=rope_tables,
            lean=lean,
        )
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
        block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
        rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        _free(index_rows, block_start_rows)
        box = [
            harness.upload_sharded(
                (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
            )
        ]

        def verify_half():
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

        _timed(
            mesh,
            f"P={position} verify qsa_half R=4 bound={int(verify.selection_bound is not None)} [{WIDE_FORM}]",
            verify_half,
        )
        _free(box[0], index_row, rope_index_row, block_start_row)
        rope_rows.deallocate()
        verify.deallocate()
        device_position.deallocate()
