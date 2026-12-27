# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The served verify GDN half (GR read rows -> forward_rows -> GR write rows, checkpoint GDN layer 0) traced at R rows
under the rows scan's out-projection knobs: the old form (whole gated tiles, weight stream at once, the reduce-scatter
packing the partial), the rows form, the weight stream delayed by QWEN38_GDN_SCAN_OUT_DELAY_US values, and the packed
partial on and off; plus the GR read + write alone, the half with
the commit's pick, and the GR read + gdn_in_rows front and the half under gdn_in_rows' weight CB forms (the 4-block
ring with one block in flight, the whole slice with 1 or 4 in flight). Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_GSOT_ROWS (default 4,1); QWEN38_GSOT_DELAYS (default
0,8,12,16,24)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, RESIDUAL_BRANCHES
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS, _free
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import _timed
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in, gdn_rows_scan, row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

GDN_LAYER = 0
ROWS = [int(r) for r in os.environ.get("QWEN38_GSOT_ROWS", "4,1").split(",") if r]
DELAYS = [d for d in os.environ.get("QWEN38_GSOT_DELAYS", "0,8,12,16,24").split(",") if d]


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_gdn_rows_scan_out_timing(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    row_ccl.prepare(mesh)
    layer = harness.build_builder().build_backbone_layer(GDN_LAYER)
    gdn = layer.attention
    contract = gdn.mesh_contract
    state = layer.allocate_generic_state().attention
    generator = torch.Generator().manual_seed(1115)
    knobs = (
        gdn_rows_scan.OUT_ROWS_ENV,
        gdn_rows_scan.OUT_DELAY_ENV,
        gdn_rows_scan.OUT_PACKED_ENV,
        gdn_in.ROWS_DEPTH_ENV,
        gdn_in.ROWS_READ_DEPTH_ENV,
    )
    saved = {key: os.environ.get(key) for key in knobs}

    def configure(rows_only: str, delay: str, packed: str = "1") -> None:
        os.environ[gdn_rows_scan.OUT_ROWS_ENV] = rows_only
        os.environ[gdn_rows_scan.OUT_DELAY_ENV] = delay
        os.environ[gdn_rows_scan.OUT_PACKED_ENV] = packed

    for rows in ROWS:
        constants = gdn.allocate_rows_constants(rows)
        rows_state = gdn.allocate_rows_state(constants)
        rows_state.output_rows_only = (
            mtp_v2.verify_gr_rows()
            and mtp_v2.verify_row_ccl()
            and rows <= row_ccl.ROWS_MAX
            and row_ccl.resolve("row_reduce_scatter", mesh) is not None
        )
        accepted = mtp_v2._upload_replicated(
            mesh,
            contract,
            torch.full((1, 1, 1, 1), float(rows - 1)),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            label="gsot accept scalar",
        )
        selectors = gdn_module.build_rows_selectors(accepted, constants)
        host = (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
        box = [harness.upload_sharded(host)]
        gr_rows = rows if mtp_v2.verify_gr_rows() else None
        print(f"RESULT gsot R={rows} output_rows_only={rows_state.output_rows_only} gr_rows={gr_rows}")

        def half(commit):
            def step():
                block, gr_state = layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=gr_rows)
                if commit:
                    gdn.commit_rows(state, rows_state, selectors)
                result = gdn.forward_rows(block, state, rows_state, full_tile=True)
                _free(result.final_state, block)
                out = layer.attention_gr.write_rows(result.hidden_rows, gr_state, valid_rows=gr_rows)
                _free(result.hidden_rows, box[0], gr_state.injection)
                box[0] = out

            return step

        def gr_only():
            block, gr_state = layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=gr_rows)
            out = layer.attention_gr.write_rows(block, gr_state, valid_rows=gr_rows)
            _free(block, box[0], gr_state.injection)
            box[0] = out

        _timed(mesh, f"gsot R={rows} gr_only", gr_only)
        configure("0", "0")
        _timed(mesh, f"gsot R={rows} half old", half(False))
        configure("1", "0", "0")
        _timed(mesh, f"gsot R={rows} half rows delay=0 packed=0", half(False))
        configure("1", "0")
        _timed(mesh, f"gsot R={rows} half rows delay=0", half(False))
        for delay in DELAYS:
            if delay == "0":
                continue
            configure("1", delay)
            _timed(mesh, f"gsot R={rows} half rows delay={delay}", half(False))
        configure("0", "0")
        _timed(mesh, f"gsot R={rows} half+commit old", half(True))
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        _timed(mesh, f"gsot R={rows} half+commit default", half(True))

        def front():
            block, gr_state = layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=gr_rows)
            projected, _, _ = gdn_in.gdn_in_rows(gdn, block, rows_state)
            _free(projected, block, gr_state.injection)

        for depth, in_flight in (("ring", "1"), ("full", "1"), ("full", "4")):
            os.environ[gdn_in.ROWS_DEPTH_ENV] = depth
            os.environ[gdn_in.ROWS_READ_DEPTH_ENV] = in_flight
            _timed(mesh, f"gsot R={rows} front in_depth={depth}/{in_flight}", front)
            _timed(mesh, f"gsot R={rows} half default in_depth={depth}/{in_flight}", half(False))
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        _free(box[0])
        selectors.deallocate()
        _free(accepted)
        rows_state.deallocate()
