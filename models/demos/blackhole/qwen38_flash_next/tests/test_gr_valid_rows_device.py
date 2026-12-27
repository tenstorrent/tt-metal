# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The MTP verify's GR read and write on its 32-row tile: the whole-tile forms against the row forms for the verify's
valid rows (bitwise on the valid rows, zero past them), then both timed (traced slope, µs per instance).

Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

LAYER_INDEX = 0
SHORT, LONG, REPS = 8, 40, 5
TILE_ROWS = 32
BRANCHES = 4


def _replay_ms(mesh, op, n: int) -> float:
    op()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(n):
            op()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(REPS):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e3)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


def _us(mesh, op) -> float:
    return (_replay_ms(mesh, op, LONG) - _replay_ms(mesh, op, SHORT)) / (LONG - SHORT) * 1e3


def _report(label: str, mesh, op) -> float:
    try:
        us = _us(mesh, op)
    except Exception as error:  # one failing form must not hide the others' numbers
        logger.info(f"RESULT {label}: FAILED {type(error).__name__}: {str(error)[:300]}")
        return float("nan")
    logger.info(f"RESULT {label}: {us:.2f} us per instance")
    return us


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 96 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_gr_valid_rows(tp_harness):
    """The verify's GR read and write on its 32-row tile (rows past the valid ones zero, as the verify keeps them):
    the whole-tile forms against the row forms for valid_rows 1..4 (attention and MLP GR of layer 0): block, injection
    and written residual bitwise on the valid rows, zero past them; then both forms timed, interleaved."""

    harness = tp_harness
    mesh = harness.mesh_device
    _builder, layer = harness.build_layer(LAYER_INDEX)
    generator = torch.Generator().manual_seed(4600)

    def host_of(tensor):
        return [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(tensor)]

    def run(gr, residual, block_in, valid):
        block, state = gr.read_rows(residual, flat_views=True, valid_rows=valid)
        out = gr.write_rows(block_in, state, valid_rows=valid)
        result = (host_of(block), host_of(state.injection), host_of(out))
        for tensor in (block, state.injection, out):
            ttnn.deallocate(tensor)
        return result

    owned = []
    for name, gr in (("attention", layer.attention_gr), ("mlp", layer.mlp_gr)):
        for valid in (4, 1, 2, 3):
            for trial in range(2):
                values = torch.zeros((1, BRANCHES, TILE_ROWS, HIDDEN_SIZE))
                values[:, :, :valid] = torch.randn((1, BRANCHES, valid, HIDDEN_SIZE), generator=generator)
                block_values = torch.zeros((1, 1, TILE_ROWS, HIDDEN_SIZE))
                block_values[:, :, :valid] = torch.randn((1, 1, valid, HIDDEN_SIZE), generator=generator)
                residual = harness.upload_sharded(values)
                block_in = harness.upload_sharded(block_values)
                owned += [residual, block_in]
                old = run(gr, residual, block_in, None)
                new = run(gr, residual, block_in, valid)
                for label, olds, news in zip(("block", "injection", "residual"), old, new):
                    for device, (o, n) in enumerate(zip(olds, news)):
                        assert torch.equal(
                            o[..., :valid, :], n[..., :valid, :]
                        ), f"{name} GR {label}, valid rows {valid}, device {device}, trial {trial}: rows differ"
                        assert not n[..., valid:, :].any(), f"{name} GR {label}: rows past {valid} not zero"
                        logger.info(
                            f"RESULT {name} GR {label} valid {valid} trial {trial} device {device}: bitwise; whole-tile "
                            f"form's padding rows nonzero elements {int(o[..., valid:, :].count_nonzero())}"
                        )
        residual, block_in = owned[-2], owned[-1]

        def pair(valid):
            def step():
                block, state = gr.read_rows(residual, flat_views=True, valid_rows=valid)
                out = gr.write_rows(block_in, state, valid_rows=valid)
                for tensor in (block, state.injection, out):
                    ttnn.deallocate(tensor)

            return step

        for round_ in range(3):
            for valid in (None, 4, 1):
                _report(
                    f"{name} GR read_rows + write_rows 32-row tile valid_rows={valid} (round {round_})",
                    mesh,
                    pair(valid),
                )
    for tensor in owned:
        ttnn.deallocate(tensor)
