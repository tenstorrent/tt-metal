# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The verify rows' selection bound (QWEN38_QSA_VERIFY_BOUND) at a long allocated context, with checkpoint weights.

One QSA layer (3) at the allocated context QWEN38_VBD_ALLOC (default 131072): forward_verify_generic on the lean derive
(as served) with the bound on and off, on random KV / compressed index / raw caches, bit for bit (output tile and the
caches it writes) at many positions, for the verify rows (R = 4) and the draft's single-row form; then traced µs per
call of the verify half (GR read -> QSA -> GR write) and the 1-row decode half with and without their bounds, the lean
derive, and the score and the block top-k alone over the allocated row.

Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (as test_layer_tp); QWEN38_VBD_ALLOC, QWEN38_VBD_POSITIONS
(default 200,16000,130000).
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

ALLOCATED_CONTEXT = int(os.environ.get("QWEN38_VBD_ALLOC", "131072"))
POSITIONS = [int(p) for p in os.environ.get("QWEN38_VBD_POSITIONS", "200,16000,130000").split(",") if p]
BOUND_ENV = qsa_module.VERIFY_BOUND_ENV


def _bound_tensor(position_scalar, rows: int):
    """max((P + rows) // 4, 1), UINT32 ROW_MAJOR [1,1,1,1]."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    ahead = ttnn.add(position_scalar, rows, memory_config=dram)
    blocks = ttnn.bitwise_right_shift(ahead, 2, memory_config=dram)
    bound = ttnn.maximum(blocks, 1, memory_config=dram)
    _free(ahead, blocks)
    return bound


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_qsa_verify_bound(tp_harness, monkeypatch):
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
    print(f"RESULT vbd alloc={ALLOCATED_CONTEXT} blocks={blocks} rows_fused={qsa._rows_fused is not None}")
    assert blocks * qsa_module.COMPRESS_RATIO == ALLOCATED_CONTEXT
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    rope_tables = (rope_table.cos_table, rope_table.sin_table)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    verify_constants = {
        rows: qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
        for rows in (1, 4)
    }
    qsa_generic = qsa_layer.allocate_generic_state()
    state = qsa_generic.attention
    verify_state = qsa.allocate_verify_state()
    lean = qsa_module.verify_derive_lean([qsa])
    print(f"RESULT vbd lean={lean}")
    generator = torch.Generator().manual_seed(23)
    _randomize(state.compressed_index_cache, generator, 1.0)
    _randomize(state.packed_kv_cache, generator, 1.0)
    _randomize(verify_state.raw_history, generator, 1.0)

    def derive_verify(device_position, rows):
        return qsa_module.derive_qsa_verify_inputs(
            device_position.scalar,
            position_constants,
            verify_constants[rows],
            single_row=rows == 1,
            rope_tables=rope_tables,
            lean=lean,
        )

    def derive(device_position, rows):
        """The served verify pass's inputs: the lean derive and the RoPE rows at P + lane from the table."""

        verify = derive_verify(device_position, rows)
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
        rope_rows = rope_table.rows_chunk(index_rows, block_start_rows)
        _free(index_row, rope_index_row, index_rows, block_start_row, block_start_rows)
        return verify, rope_rows

    def verify_call(hidden, verify, rope_rows):
        return qsa.forward_verify_generic(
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

    def run(position, rows, hidden):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        verify, rope_rows = derive(device_position, rows)
        has_bound = verify.selection_bound is not None
        output = verify_call(hidden, verify, rope_rows)
        result = harness.download_sharded(output)
        kv_start = position & ~31
        kv_end = min(kv_start + 64, ALLOCATED_CONTEXT)
        kv = ttnn.slice(
            state.packed_kv_cache, (0, 0, kv_start, 0), (1, 1, kv_end, 2 * qsa_module.HEAD_DIM), memory_config=dram
        )
        caches = (_host(kv), _host(state.compressed_index_cache), _host(verify_state.raw_rows))
        _free(output, kv)
        rope_rows.deallocate()
        verify.deallocate()
        device_position.deallocate()
        return has_bound, result, caches

    # ---- bitwise: bound on vs off
    last = ALLOCATED_CONTEXT - 8
    long_positions = [p for p in (16381, 32765, 65533, 98301, 130000, last) if p <= last]
    checks = [(p, 4) for p in (3, 30, 200, 2045, 2046, 2047, 2049, 4093, 4095, 8190, 16000) + tuple(long_positions)]
    checks += [(p, 1) for p in (3, 200, 2047, 4095, 16001, 130001, last + 4) if p <= last + 4]
    failures = []
    for position, rows in checks:
        host = torch.zeros((1, 1, 32, HIDDEN_SIZE), dtype=torch.bfloat16)
        host[:, :, :rows] = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        hidden = harness.upload_sharded(host)
        monkeypatch.setenv(BOUND_ENV, "0")
        ref_bound, reference, ref_caches = run(position, rows, hidden)
        monkeypatch.setenv(BOUND_ENV, "1")
        got_bound, got, got_caches = run(position, rows, hidden)
        _free(hidden)
        real = sum(torch.equal(got[0, 0, r], reference[0, 0, r]) for r in range(rows))
        caches = [torch.equal(a, b) for a, b in zip(got_caches, ref_caches)]
        finite = bool(torch.isfinite(got[0, 0, :rows]).all())
        worst = float((got[0, 0, :rows].float() - reference[0, 0, :rows].float()).abs().max())
        print(
            f"RESULT vbd bitwise P={position} R={rows} bound(off,on)=({ref_bound},{got_bound}) real rows {real}/{rows} "
            f"kv/compressed/raw {caches} finite {finite} max_abs_diff {worst:.3e}"
        )
        if ref_bound or not got_bound or real != rows or not all(caches) or not finite:
            failures.append((position, rows))
    print(f"RESULT vbd failures={failures}")

    # ---- traced µs per call
    for position in POSITIONS:
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        for rows in (4, 1):
            for bound in ("0", "1"):
                monkeypatch.setenv(BOUND_ENV, bound)
                _timed(
                    mesh,
                    f"P={position} lean derive R={rows} bound={bound}",
                    lambda: derive_verify(device_position, rows).deallocate(),
                )
        for rows in (4, 1):
            for bound in ("0", "1"):
                monkeypatch.setenv(BOUND_ENV, bound)
                verify, rope_rows = derive(device_position, rows)
                box = [
                    harness.upload_sharded(
                        (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(
                            torch.bfloat16
                        )
                    )
                ]

                def verify_half():
                    block, gr_state = qsa_layer.attention_gr.read_rows(box[0], flat_views=True)
                    hidden = verify_call(block, verify, rope_rows)
                    _free(block)
                    out = qsa_layer.attention_gr.write_rows(hidden, gr_state)
                    _free(hidden, box[0], gr_state.injection)
                    box[0] = out

                _timed(mesh, f"P={position} verify qsa_half R={rows} bound={bound}", verify_half)
                _free(box[0])
                rope_rows.deallocate()
                verify.deallocate()

        # the 1-row decode half (the plain step's QSA half) with and without the decode bound
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        rope = rope_table.rows(rope_index_row, block_start_row)
        qsa_position = qsa_module.derive_qsa_position_inputs(device_position.scalar, position_constants)
        decode_bound = _bound_tensor(device_position.scalar, 1)
        for bound in (None, decode_bound):
            position_inputs = dataclasses.replace(qsa_position, selection_bound=bound)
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

            _timed(mesh, f"P={position} decode qsa_half bound={int(bound is not None)}", decode_half)
            _free(box[0])

        # the block top-k alone over the allocated row (the score's share is the half's bound delta less this one's)
        for rows in (1, 4):
            scores = ttnn.from_torch(
                torch.randn((1, 1, rows, blocks), generator=generator).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            )
            row_bound = _bound_tensor(device_position.scalar, rows)
            for name, kwargs in (("full", {}), ("bound", {"valid_length_tensor": row_bound})):
                _timed(
                    mesh,
                    f"P={position} topk R={rows} {name}",
                    lambda kwargs=kwargs: _free(
                        ttnn.experimental.topk_large_indices(scores, k=qsa_module.BLOCK_TOPK, **kwargs)
                    ),
                )
            _free(scores, row_bound)
        _free(decode_bound, index_row, rope_index_row, block_start_row)
        rope.deallocate()
        qsa_position.deallocate()
        device_position.deallocate()
    assert not failures, failures


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_bound_tie_order(mesh_device):
    """The block top-k over a whole allocated row (64 chunks of 512 at c131072: the classic body) against the same row
    searched only over its first B columns (the fused body up to 32 chunks), on scores with many ties and the mask value
    past B: the kept ids in order, and as sets."""

    mesh = mesh_device
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    dram = ttnn.DRAM_MEMORY_CONFIG
    generator = torch.Generator().manual_seed(31)
    for levels in (8, 256, 0):
        for valid in (300, 2000, 16000, 16384, 20000, 32000):
            if valid > blocks:
                continue
            host = (
                torch.randint(0, levels, (1, 1, 1, blocks), generator=generator).float()
                if levels
                else torch.randn((1, 1, 1, blocks), generator=generator)
            )
            host[..., valid:] = qsa_module.INDEXER_MASK_VALUE
            scores = ttnn.from_torch(
                host.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            )
            bound = ttnn.from_torch(
                torch.tensor([[[[valid]]]], dtype=torch.int64),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            )
            full = ttnn.experimental.topk_large_indices(scores, k=qsa_module.BLOCK_TOPK)
            bounded = ttnn.experimental.topk_large_indices(scores, k=qsa_module.BLOCK_TOPK, valid_length_tensor=bound)
            kept = min(valid, qsa_module.BLOCK_TOPK)
            a = _host(full).to(torch.int64).flatten()[:kept]
            b = _host(bounded).to(torch.int64).flatten()[:kept]
            values = host.flatten()
            print(
                f"RESULT vbd tie levels={levels} valid={valid}: order equal {torch.equal(a, b)} "
                f"sets equal {set(a.tolist()) == set(b.tolist())} kept values equal "
                f"{torch.equal(values[a].sort().values, values[b].sort().values)} "
                f"first diff {int((a != b).nonzero()[0]) if not torch.equal(a, b) else -1}"
            )
            _free(scores, bound, full, bounded)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_wide_row(mesh_device):
    """The block top-k on the allocated row (blocks wide), traced µs per call for R = 1 and 4 rows at several on-device
    bounds; and its ids against the same values in a row of 16384 (32 chunks of 512: the fused body), tied scores, the
    mask value past the valid columns."""

    mesh = mesh_device
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    dram = ttnn.DRAM_MEMORY_CONFIG
    generator = torch.Generator().manual_seed(37)
    replicate = replicate_tensor_2d_mesh_mapper(mesh)

    def upload(host, dtype):
        return ttnn.from_torch(
            host, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=dram, mesh_mapper=replicate
        )

    narrow_width = 32 * 512
    if blocks > narrow_width:
        for levels in (4, 64, 0):
            for valid in (700, 9000, narrow_width):
                values = (
                    torch.randint(0, levels, (1, 1, 1, narrow_width), generator=generator).float()
                    if levels
                    else torch.randn((1, 1, 1, narrow_width), generator=generator)
                )
                values[..., valid:] = qsa_module.INDEXER_MASK_VALUE
                wide = torch.full((1, 1, 1, blocks), qsa_module.INDEXER_MASK_VALUE)
                wide[..., :narrow_width] = values
                ids = []
                for host in (values, wide):
                    scores = upload(host.to(torch.bfloat16), ttnn.bfloat16)
                    out = ttnn.experimental.topk_large_indices(scores, k=qsa_module.BLOCK_TOPK)
                    ids.append(_host(out).to(torch.int64).flatten()[: min(valid, qsa_module.BLOCK_TOPK)])
                    _free(scores, out)
                print(
                    f"RESULT vbd wide levels={levels} valid={valid}: narrow vs wide order equal "
                    f"{torch.equal(ids[0], ids[1])} sets equal {set(ids[0].tolist()) == set(ids[1].tolist())}"
                )

    for rows in (1, 4):
        scores = upload(torch.randn((1, 1, rows, blocks), generator=generator).to(torch.bfloat16), ttnn.bfloat16)
        _timed(
            mesh,
            f"topk R={rows} width={blocks} full",
            lambda: _free(ttnn.experimental.topk_large_indices(scores, k=qsa_module.BLOCK_TOPK)),
        )
        for valid in (50, 4000, 16000, 16384, 24000, 32000):
            if valid > blocks:
                continue
            bound = upload(torch.tensor([[[[valid]]]], dtype=torch.int64), ttnn.uint32)
            _timed(
                mesh,
                f"topk R={rows} width={blocks} bound={valid}",
                lambda: _free(
                    ttnn.experimental.topk_large_indices(scores, k=qsa_module.BLOCK_TOPK, valid_length_tensor=bound)
                ),
            )
            _free(bound)
        _free(scores)
