# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The lean QSA verify derive (QWEN38_QSA_VERIFY_LEAN_DERIVE), alone and with the one-program position scalars
(QWEN38_QSA_VERIFY_SCALARS: KV block start, block indices, pool select), against the full one: every field the lean
forms keep is bitwise the full form's (chunk masks and sparse rows, block indices, pool select, real-rows mask, the
lane derive's RoPE rows) at the verify rows and the single (draft) row, over positions near block and tile edges; the
omitted fields are None; then the three derives traced. Env: QWEN38_FUSED_DEVICE_TEST=1."""

import os

import pytest

from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS, _compare, _host
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import (
    ALLOCATED_CONTEXT,
    QSA_LAYER,
    _timed,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38TTNNDevicePosition
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

POSITIONS = (3, 31, 200, 4095, 4096, 16000, 30000)
ROWS = 4


def _kept(inputs):
    chunk = inputs.chunk
    fields = {
        "kv_block_start": chunk.kv_block_start,
        "indexer_neg_mask": chunk.indexer_neg_mask,
        "row_keep_bits": chunk.row_keep_bits,
        "row_fill": chunk.row_fill,
        "pool_select": inputs.pool_select,
        "real_rows_mask": inputs.real_rows_mask,
    }
    fields.update({f"block_index_i32[{i}]": t for i, t in enumerate(chunk.block_index_i32)})
    fields.update({f"lane_rope[{i}]": t for i, t in enumerate(inputs.lane_rope or ())})
    return {name: tensor for name, tensor in fields.items() if tensor is not None}


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_qsa_lean_derive(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    qsa = harness.build_builder().build_backbone_layer(QSA_LAYER).attention
    assert qsa_module.verify_derive_lean([qsa]), "the qsa_rows fused form is off: the lean derive does not apply"
    contract = qsa.mesh_contract
    rope_table = Qwen38TTNNRoPETable.build(mesh, contract, harness.config, ALLOCATED_CONTEXT)
    tables = (rope_table.cos_table, rope_table.sin_table)
    blocks = qsa.allocated_compressed_blocks
    position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    forms = {
        "verify": qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=ROWS),
        "single": qsa_module.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_constants, rows=1),
    }
    failures = []
    for position in POSITIONS:
        device_position = Qwen38TTNNDevicePosition.allocate(mesh, contract, position=position)
        for form, constants in forms.items():
            single = form == "single"

            def derive(lean, scalars=False):
                os.environ[qsa_module.VERIFY_SCALARS_ENV] = "1" if scalars else "0"
                return qsa_module.derive_qsa_verify_inputs(
                    device_position.scalar,
                    position_constants,
                    constants,
                    single_row=single,
                    rope_tables=tables,
                    lean=lean,
                )

            full = derive(False)
            full_fields = _kept(full)
            for variant, scalars in (("lean", False), ("scalars", True)):
                lean = derive(True, scalars)
                assert lean.lean and not full.lean
                missing = [name for name in qsa_module.LEAN_DERIVE_OMITS if getattr(lean, name) is not None]
                if missing:
                    failures.append(f"P={position} {form} {variant} kept {missing}")
                lean_fields = _kept(lean)
                if full_fields.keys() != lean_fields.keys():
                    got = sorted(lean_fields)
                    failures.append(f"P={position} {form} {variant} fields {sorted(full_fields)} vs {got}")
                for name in full_fields.keys() & lean_fields.keys():
                    label = f"P={position} {form} {variant} {name}"
                    if not _compare(label, _host(lean_fields[name]), _host(full_fields[name])):
                        failures.append(label)
                lean.deallocate()
            full.deallocate()
            if position == 200:
                for name, flag, scalars in (("full", False, False), ("lean", True, False), ("scalars", True, True)):

                    def step(flag=flag, scalars=scalars):
                        inputs = derive(flag, scalars)
                        inputs.deallocate()

                    _timed(mesh, f"lean derive {form} {name}", step)
        device_position.deallocate()
    os.environ.pop(qsa_module.VERIFY_SCALARS_ENV, None)
    print(f"RESULT lean derive failures={failures}")
    assert not failures, failures
