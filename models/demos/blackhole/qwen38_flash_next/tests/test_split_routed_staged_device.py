# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``split_routed``'s staged form (the hidden rows and the router weight in L1, as gr_span leaves them) against the form
that reads the hidden tensor, on layer 0's real weights: the packed partial of 1 and 4 rows from 1..4 distinct vectors,
then the traced time of both. Env: QWEN38_FUSED_DEVICE_TEST=1. Prints RESULT lines."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_moe_half_stamps_device import _per_iteration_us, _stamp_lines
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_span, halfprog
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl, split_routed

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ROWS = split_routed.SHORT_ROWS


def _upload(mesh, host, **kwargs):
    return ttnn.from_torch(
        host.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        **kwargs,
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 64 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_split_routed_staged(tp_harness):
    mesh = tp_harness.mesh_device
    row_ccl.reserve_rows(ROWS)
    row_ccl.prepare(mesh)
    packed = row_ccl.packed_partial(mesh)
    builder, layer = tp_harness.build_layer(0)
    weights, banks = layer.mlp.weights, layer.mlp.split_banks
    res = gr_span.resources(mesh)
    stage = res.stage.tensor
    router = res.reserve_preload(split_routed.ROUTER_RUN_BYTES)
    staged = split_routed.Staged(stage, router)
    run = lambda c: split_routed.router_run(c, weights.split_router_plan)
    helpers = [(x, y) for y in range(8) for x in range(8)]
    preload = gr_span.Preload(weights.split_router, split_routed.ROUTER_RUN_BYTES, run)
    runs = [(ttnn.CoreCoord(*c), preload.args(c, router)) for c in helpers]
    kernel = fp.reader_kernel(gr_span.KERNELS["preload"], halfprog.core_set(helpers), [], runs)
    fp.run_program([weights.split_router, router], fp.program_descriptor([kernel]))
    vectors = torch.randn((ROWS, HIDDEN_SIZE), generator=torch.Generator().manual_seed(4200))
    stamps = split_routed.stamps_tensor(mesh)
    cores = stage.shape[2]

    with builder.expert_streamer.layer(0) as (gate_up, down):

        def split(rows, full=None, with_stamps=False):
            form = dict(rows=rows, staged=staged) if full is None else {}
            return split_routed.split_routed(
                full, weights.split_router, gate_up, down, weights.split_shared_gate_up, weights.split_shared_down,
                banks=banks, router_plan=weights.split_router_plan, packed=packed, stamps=stamps if with_stamps else None, **form,
            )  # fmt: skip

        for rows, distinct in ((1, 1), (4, 1), (4, 2), (4, 3), (4, 4)):
            host = vectors[[r % distinct for r in range(rows)]]
            full = _upload(mesh, host[None, None], layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
            lanes = torch.zeros(ROWS, HIDDEN_SIZE)
            lanes[:rows] = host
            tiles = lanes.reshape(ROWS, 80, 2, 16).permute(1, 2, 0, 3).reshape(1, 1, 1, -1)
            marks = int(stage.shape[3]) - tiles.shape[3]  # behind the rows; not read here
            tiles = torch.nn.functional.pad(tiles, (0, marks))
            source = _upload(
                mesh,
                tiles.expand(1, 1, cores, -1).contiguous(),
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=stage.memory_config(),
            )
            ttnn.copy(source, stage)
            ttnn.deallocate(source)
            want = [ttnn.to_torch(t).float()[0, 0, :rows] for t in ttnn.get_device_tensors(split(rows, full))]
            split(rows)
            got = [ttnn.to_torch(t).float().reshape(80, 2, ROWS, 16) for t in ttnn.get_device_tensors(packed)]
            got = [g.permute(2, 0, 1, 3).reshape(ROWS, HIDDEN_SIZE)[:rows] for g in got]
            error = max(float((g - w).norm() / w.norm()) for g, w in zip(got, want))
            same = all(torch.equal(g, w) for g, w in zip(got, want))
            logger.info(f"RESULT {rows} rows, {distinct} distinct: relative difference {error:.2e}, bitwise {same}")
            assert error < 1e-3
            us = [
                _per_iteration_us(mesh, lambda: ttnn.deallocate(split(rows, full))),
                _per_iteration_us(mesh, lambda: split(rows)),
            ]
            logger.info(
                f"RESULT {rows} rows, {distinct} distinct: {us[0]:.2f} us from the tensor, {us[1]:.2f} us staged"
            )
            split(rows, with_stamps=True)
            ttnn.synchronize_device(mesh)
            logger.info(f"RESULT stamps {_stamp_lines(mesh, stamps)[0].split('||')[0]}")
            ttnn.deallocate(full)
    ttnn.deallocate(stamps)
