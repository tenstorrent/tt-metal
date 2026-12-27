# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The bounded verify score gather (row_ccl.score_gather, QWEN38_QSA_VERIFY_SCORE_GATHER) against the slice + ttnn
all_gather of the same bounded scores, at the served context.

One QSA layer (3) at QWEN38_SG_CONTEXT (default 131072) on random KV and compressed index caches. Forms: ``full``
(bound off), ``slice`` (bound on, the R score rows sliced and all-gathered at the allocated width), ``gather`` (bound
on, the pages under the bound gathered by row_ccl.score_gather). At many positions (R = 4 and the draft's single row):
the masked block scores under the bound and the top-k ids of ``gather`` against ``slice`` bit for bit, and the layer's
output rows of ``gather`` against ``slice`` and ``full``. Then QWEN38_SG_STRESS back-to-back gathers at alternating
positions (the protocol under skew; run it under the watcher), then each form's verify half and the selection stage
timed, traced (QWEN38_SG_POSITIONS, default 200,16000,120000).

Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT; QWEN38_SG_CHECK_SET=paths (7 check positions);
QWEN38_SG_CHECKS=0, QWEN38_SG_STRESS=0, QWEN38_SG_TIMING=0 skip those parts. The timing compares ``slice``,
``gather`` and ``gather_unpaired`` (QWEN38_SCORE_GATHER_PAIRED=0).
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, RESIDUAL_BRANCHES
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import (
    _PARAMS,
    _free,
    _host,
    _randomize,
    _timed,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38TTNNDevicePosition
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

QSA_LAYER = 3
CONTEXT = int(os.environ.get("QWEN38_SG_CONTEXT", "131072"))
TIMING_POSITIONS = [int(p) for p in os.environ.get("QWEN38_SG_POSITIONS", "200,16000,120000").split(",") if p]
STRESS = int(os.environ.get("QWEN38_SG_STRESS", "64"))
TIMING = os.environ.get("QWEN38_SG_TIMING", "1") != "0"
CHECKS = os.environ.get("QWEN38_SG_CHECKS", "1") != "0"  # 0: timing only (no bitwise checks)
FORMS = {
    "full": {qsa_module.VERIFY_BOUND_ENV: "0", qsa_module.VERIFY_SCORE_GATHER_ENV: "0"},
    "slice": {qsa_module.VERIFY_BOUND_ENV: "1", qsa_module.VERIFY_SCORE_GATHER_ENV: "0"},
    "gather": {
        qsa_module.VERIFY_BOUND_ENV: "1",
        qsa_module.VERIFY_SCORE_GATHER_ENV: "1",
        row_ccl.SCORE_GATHER_PAIRED_ENV: "1",
    },
    "gather_unpaired": {
        qsa_module.VERIFY_BOUND_ENV: "1",
        qsa_module.VERIFY_SCORE_GATHER_ENV: "1",
        row_ccl.SCORE_GATHER_PAIRED_ENV: "0",
    },
}
_CHECK_CANDIDATES = (
    3,
    30,
    200,
    2045,
    2046,
    2047,
    2049,
    4093,
    4094,
    4095,
    4096,
    8190,
    16000,
    16381,
    30000,
    65000,
    120000,
)
CHECK_POSITIONS = tuple(sorted({p for p in _CHECK_CANDIDATES if p + 4 < CONTEXT} | {CONTEXT - 72}))
_SINGLE_CANDIDATES = (3, 200, 4095, 12000, 16000, 120000)  # 12000: an odd page count on one row
SINGLE_POSITIONS = tuple(sorted({p for p in _SINGLE_CANDIDATES if p + 4 < CONTEXT} | {CONTEXT - 72}))
if os.environ.get("QWEN38_SG_CHECK_SET", "all") == "paths":
    # the paired gather's paths only: 1, 2, 4 and 8 ring halves at R=4; one chunk, a pair + a single, 8 chunks at R=1
    CHECK_POSITIONS = tuple(sorted({p for p in (200, 4096, 16000) if p + 4 < CONTEXT} | {CONTEXT - 72}))
    SINGLE_POSITIONS = tuple(sorted({p for p in (3, 12000) if p + 4 < CONTEXT} | {CONTEXT - 72}))


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_score_gather(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    builder = harness.build_builder()
    builder.qsa_cache_capacity = CONTEXT  # the layer's caches only; the weights do not depend on it
    qsa_layer = builder.build_backbone_layer(QSA_LAYER)
    qsa = qsa_layer.attention
    contract = qsa.mesh_contract
    row_ccl.prepare(mesh, row_ccl.ROWS_MAX)
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, CONTEXT)
    rope_tables = (rope_table.cos_table, rope_table.sin_table)
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, qsa.allocated_compressed_blocks
    )
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, qsa.allocated_compressed_blocks)
    state = qsa_layer.allocate_generic_state().attention
    verify_state = qsa.allocate_verify_state()
    lean = qsa_module.verify_derive_lean([qsa])
    generator = torch.Generator().manual_seed(1123)
    print(
        f"RESULT sg setup context={CONTEXT} blocks={qsa.allocated_compressed_blocks} lean={lean} "
        f"rows_fused={qsa._rows_fused is not None}",
        flush=True,
    )
    assert qsa.allocated_compressed_blocks * qsa_module.COMPRESS_RATIO == CONTEXT
    _randomize(state.compressed_index_cache, generator, 1.0)
    _randomize(state.packed_kv_cache, generator, 1.0)
    _randomize(verify_state.raw_history, generator, 1.0)

    recorded = []
    top_blocks = qsa_module.Qwen38TTNNQSA._top_blocks

    def recording_top_blocks(self, masked_scores, bound):
        ids = top_blocks(self, masked_scores, bound)
        if bound is not None:
            width = int(_host(bound).reshape(-1)[0])
            recorded.append((width, _host(masked_scores)[..., :width].clone(), _host(ids).clone()))
        return ids

    monkeypatch.setattr(qsa_module.Qwen38TTNNQSA, "_top_blocks", recording_top_blocks)
    score_gather = row_ccl.score_gather
    gathers = [0]

    def counting_score_gather(*args, **kwargs):
        gathers[0] += 1
        return score_gather(*args, **kwargs)

    monkeypatch.setattr(row_ccl, "score_gather", counting_score_gather)

    def set_form(name):
        for key, value in FORMS[name].items():
            monkeypatch.setenv(key, value)

    def rope_for(device_position):
        """The verify body's RoPE rows at P .. P + 31 (mtp_v2._split_prologue's)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        index_row = device_position.index_row()
        rope_index_row = device_position.rope_index_row(index_row)
        index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
        block_start_row = device_position.rope_block_start_index_row(index_row)
        block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
        rope = rope_table.rows_chunk(index_rows, block_start_rows)
        _free(index_row, rope_index_row, index_rows, block_start_row, block_start_rows)
        return rope

    def derive(device_position, constants, single_row):
        return qsa_module.derive_qsa_verify_inputs(
            device_position.scalar,
            position_constants,
            constants,
            single_row=single_row,
            rope_tables=rope_tables,
            lean=lean,
        )

    def forward(hidden, verify, rope_rows):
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

    def run(position, rows, single_row, hidden):
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
        verify = derive(device_position, constants, single_row)
        rope_rows = rope_for(device_position)
        recorded.clear()
        gathers[0] = 0
        output = forward(hidden, verify, rope_rows)
        result = harness.download_sharded(output)
        stage = (list(recorded), gathers[0])
        _free(output)
        rope_rows.deallocate()
        verify.deallocate()
        constants.deallocate()
        device_position.deallocate()
        return result, stage

    checks = [(p, 4, False) for p in CHECK_POSITIONS] + [(p, 1, True) for p in SINGLE_POSITIONS] if CHECKS else []
    failures = []
    for position, rows, single_row in checks:
        host = torch.zeros((1, 1, 32, HIDDEN_SIZE), dtype=torch.bfloat16)
        host[:, :, :rows] = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        hidden = harness.upload_sharded(host)
        results = {}
        for name in ("full", "slice", "gather"):
            set_form(name)
            try:
                results[name] = run(position, rows, single_row, hidden)
            except Exception as error:
                print(f"RESULT sg form {name} P={position} R={rows} FAILED {type(error).__name__}: {str(error)[:300]}")
                failures.append((name, position, rows, type(error).__name__))
        _free(hidden)
        if not all(name in results for name in ("full", "slice", "gather")):
            continue
        (got, (got_stage, got_gathers)), (sliced, (sliced_stage, sliced_gathers)), (full, _) = (
            results["gather"],
            results["slice"],
            results["full"],
        )
        stage_equal = len(got_stage) == len(sliced_stage) == 1 and all(
            a[0] == b[0] and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
            for a, b in zip(got_stage, sliced_stage)
        )
        width = got_stage[0][0] if got_stage else None
        expected_width = min(max((position + rows) // 4, 1), qsa.allocated_compressed_blocks)
        real_slice = sum(torch.equal(got[0, 0, r], sliced[0, 0, r]) for r in range(rows))
        real_full = sum(torch.equal(got[0, 0, r], full[0, 0, r]) for r in range(rows))
        finite = bool(torch.isfinite(got[0, 0, :rows]).all())
        print(
            f"RESULT sg P={position} R={rows} single={single_row}: bound {width} (expected {expected_width}) "
            f"stage scores+ids gather==slice {stage_equal}; real rows bitwise vs slice {real_slice}/{rows}, "
            f"vs full {real_full}/{rows}; finite {finite}; score_gather calls (gather, slice) "
            f"({got_gathers}, {sliced_gathers})",
            flush=True,
        )
        # the bound's own proof (bound vs full) is test_qsa_verify_bound_device's; this test owns gather vs slice
        if (
            not stage_equal
            or width != expected_width
            or real_slice != rows
            or not finite
            or (got_gathers, sliced_gathers) != (1, 0)
        ):
            failures.append(("gather", position, rows, "mismatch"))
    print(f"RESULT sg failures={failures}", flush=True)

    # back-to-back gathers at alternating positions and row counts (no other collective between them)
    if STRESS:
        set_form("gather")
        try:
            stress_positions = [(200, 4, False), (16000, 4, False), (4095, 1, True), (CONTEXT - 72, 4, False)]
            prepared = []
            for position, rows, single_row in stress_positions:
                device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
                constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
                prepared.append((device_position, constants, derive(device_position, constants, single_row), rows))
            host = (torch.randn((1, 1, 32, qsa_module.INDEX_HEAD_DIM * 4), generator=generator) * 0.5).to(
                torch.bfloat16
            )
            reference = {}
            for i in range(STRESS):
                device_position, constants, verify, rows = prepared[i % len(prepared)]
                query = ttnn.from_torch(
                    host,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
                )
                local = ttnn.experimental.indexer_score_dsa(
                    query,
                    state.compressed_index_cache,
                    qsa.index_gate,
                    chunk_start_idx=qsa.indexer_chunk_start,
                    compute_kernel_config=qsa.indexer_compute_config,
                    seq_shard_axes=[qsa_module.STAGING_AXIS],
                    valid_end_tensor=verify.selection_bound,
                )
                mask = verify.real_rows_mask
                masked = qsa._rows_fused.score_blocks_rows_bounded(local, mask, verify.selection_bound, rows=rows)
                width = int(_host(verify.selection_bound).reshape(-1)[0])
                bits = _host(masked)[..., :width].clone()
                key = i % len(prepared)
                if key in reference:
                    if not torch.equal(bits, reference[key]):
                        failures.append(("stress", i, rows, "differs from its first call"))
                else:
                    reference[key] = bits
                _free(query, local, masked)
            print(f"RESULT sg stress calls={STRESS} failures={[f for f in failures if f[0] == 'stress']}", flush=True)
            for device_position, constants, verify, _ in prepared:
                verify.deallocate()
                constants.deallocate()
                device_position.deallocate()
        except Exception as error:
            print(f"RESULT sg stress FAILED {type(error).__name__}: {str(error)[:300]}", flush=True)
            failures.append(("stress", -1, 0, type(error).__name__))

    if TIMING:
        monkeypatch.setattr(qsa_module.Qwen38TTNNQSA, "_top_blocks", top_blocks)
        for position in TIMING_POSITIONS:
            device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
            for rows, single_row in ((4, False), (1, True)):
                constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=rows)
                for name in ("slice", "gather", "gather_unpaired"):
                    set_form(name)
                    verify = derive(device_position, constants, single_row)
                    rope_rows = rope_for(device_position)
                    box = [
                        harness.upload_sharded(
                            (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(
                                torch.bfloat16
                            )
                        )
                    ]

                    def step():
                        block, gr_state = qsa_layer.attention_gr.read_rows(box[0], flat_views=True)
                        hidden = forward(block, verify, rope_rows)
                        _free(block)
                        out = qsa_layer.attention_gr.write_rows(hidden, gr_state)
                        _free(hidden, box[0], gr_state.injection)
                        box[0] = out

                    _timed(mesh, f"sg {name} P={position} R={rows} qsa_half", step)
                    _free(box[0])
                    rope_rows.deallocate()
                    verify.deallocate()
                constants.deallocate()
            device_position.deallocate()
    assert not failures, failures
