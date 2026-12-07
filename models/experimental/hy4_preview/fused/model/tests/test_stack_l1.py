# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""How far up a core's L1 the PREFILL STACK's programs reach (mock: programs are compiled and their static buffers
checked against the L1 tensors that exist; nothing runs).

In the serving form the stack's trace is captured BEFORE the decode model exists, so its programs' static circular
buffers were never checked against the decode side's L1 tensors; a trace replay checks nothing (the check is
ProgramImpl::compile_and_allocate's, at an enqueue). Here a probe tensor is put on every worker core so that the
lowest occupied L1 address is HY4_STACK_L1_LOW (default 948,096: the lowest L1 tensor of the serving form with
drafts) and the stack is built and captured as PrefillDecodeModel does it: either every program of the stack fits
below that address, or the runtime names the first one that does not and where its buffers end.

    HY4_MOCK=1 HY4_DM_LAYERS=6 [HY4_RING_EXTRA=16384|0] [HY4_STACK_L1_LOW=<address>] pytest <this file>

Lines start with HY4_STACKL1."""

import os

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.model.program import DEFAULT_RING, RING_EXTRA, is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

EXTRA = int(os.environ.get("HY4_RING_EXTRA", RING_EXTRA))
LOW = int(os.environ.get("HY4_STACK_L1_LOW", "948096"))
MAX_SEQ = int(os.environ.get("HY4_STACK_L1_SEQ", "32768"))

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=256 << 20, worker_l1_size=worker_l1_size(EXTRA)), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


@galaxy
@pytest.mark.timeout(0)
def test_stack_l1(mesh_device):
    assert is_mock(), "mock only: HY4_MOCK=1"
    mesh = mesh_device
    grid = mesh.compute_with_storage_grid_size()
    cores = [(x, y) for x in range(grid.x) for y in range(grid.y)]
    first = tp.core_buffer(mesh, cores, 512)
    top = tp.address(first) + 512
    ttnn.deallocate(first)
    size = (top - LOW) // 512 * 512
    probe = tp.core_buffer(mesh, cores, size) if size > 0 else None
    low = tp.address(probe) if probe is not None else top
    label = f"stack L1 [{TD.LAYERS} layers, ring {DEFAULT_RING + EXTRA} B ({EXTRA} more than the default), a probe tensor from {low} to {top} on every core]"
    bridge, stage, error = None, "build", None
    try:
        bridge = pb.PrefillBridge(
            mesh, num_layers=TD.LAYERS, num_users=1, max_seq_len=MAX_SEQ, use_trace=True, layout="tp32"
        )
        bridge.build()
        stage = "capture"
        bridge.runtime.capture_trace(bridge.kv_caches)
        stage = "done"
    except Exception as e:  # (the runtime's message names the program and where its static buffers end)
        error = str(e)
    clash = [line.strip() for line in (error or "").splitlines() if "clash" in line or "circular buffer" in line]
    logger.info(
        f"HY4_STACKL1 {label}: stage reached: {stage}; "
        + (
            "every program of the stack was prepared with its static buffers below the probe"
            if error is None
            else f"stopped: {(clash or [error[:400]])[0][:400]}"
        )
    )
    try:
        if bridge is not None:
            bridge.close()
    except Exception as e:
        logger.info(f"HY4_STACKL1 closing the bridge: {str(e)[:200]}")
    assert error is None or clash, error[:2000]
