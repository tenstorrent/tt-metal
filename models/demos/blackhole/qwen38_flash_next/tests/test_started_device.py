# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Device stress test of the fused "started" handshake (ttnn/fused/kernels/started.h, ttnn/fused/started.py).

A P-core program in which every core waits for every other core's "started" raise, then writes into every peer's
mailbox CB and checks what it received, launched back to back eagerly and under trace replay; on BRISC (NoC 0), on
NCRISC (NoC 1) and on both at once (each with its own global pair, mailbox and arrival semaphore). Passes when every
core saw every launch (call count = launches), no mailbox ever held another launch's value, and nothing hung."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import started as st

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held chip")

KERNEL = "models/demos/blackhole/qwen38_flash_next/tests/kernels/started_stress.cpp"
WIDTH, HEIGHT = 8, 8
EAGER, TRACED, REPLAYS = 200, 300, 3


@pytest.fixture(scope="module")
def mesh():
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16_000_000)
    yield device
    st.release(device)
    ttnn.close_mesh_device(device)


def _program(mesh, risc_roles, results):
    cores = WIDTH * HEIGHT
    rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(WIDTH - 1, HEIGHT - 1))])
    table = []
    for c in range(cores):
        noc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(c % WIDTH, c // WIDTH))
        table += [noc.x, noc.y]
    kernels, cbs, sems = [], [], []
    for slot, role in enumerate(risc_roles):
        started, calls = st.started_globals(mesh, ("stress", role), rect)
        mailbox_cb, scratch_cb, arrival = 2 * slot, 2 * slot + 1, slot
        cbs += [
            ttnn.CBDescriptor(
                total_size=cores * 16,
                core_ranges=rect,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=mailbox_cb, data_format=ttnn.uint32, page_size=cores * 16)
                ],
            ),
            ttnn.CBDescriptor(
                total_size=256,
                core_ranges=rect,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=scratch_cb, data_format=ttnn.uint32, page_size=256)
                ],
            ),
        ]
        sems.append(ttnn.SemaphoreDescriptor(id=arrival, core_ranges=rect, initial_value=0))
        result = results[role]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=rect,
                compile_time_args=[
                    cores,
                    mailbox_cb,
                    arrival,
                    scratch_cb,
                    *ttnn.TensorAccessorArgs(result).get_compile_time_args(),
                ],
                defines=[("STRESS_X0", "0"), ("STRESS_Y0", "0"), ("STRESS_W", str(WIDTH))],
                common_runtime_args=[started, calls, result.buffer_address(), *table],
                config=ttnn.WriterConfigDescriptor() if role == "brisc" else ttnn.ReaderConfigDescriptor(),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


@pytest.mark.parametrize("risc_roles", [("brisc",), ("ncrisc",), ("brisc", "ncrisc")])
def test_started_handshake_back_to_back(mesh, risc_roles):
    cores = WIDTH * HEIGHT
    zeros = torch.zeros(1, 1, cores, 16, dtype=torch.int32)
    results = {
        role: ttnn.from_torch(
            zeros, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        for role in risc_roles
    }
    dummy = ttnn.from_torch(torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=mesh)
    descriptor = _program(mesh, risc_roles, results)

    def run():
        ttnn.generic_op([dummy, *results.values()], descriptor)

    for _ in range(EAGER):
        run()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(TRACED):
        run()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    for _ in range(REPLAYS):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    ttnn.release_trace(mesh, trace)

    launches = EAGER + TRACED * REPLAYS
    for role, result in results.items():
        rows = (ttnn.to_torch(result).reshape(cores, 16).to(torch.int64) & 0xFFFFFFFF).tolist()
        last_calls = {r[0] for r in rows}
        mismatches = sum(r[1] for r in rows)
        counted = {r[2] for r in rows}
        print(
            f"RESULT started {'+'.join(risc_roles)} {role}: launches {launches}, per-core launches {sorted(counted)}, "
            f"last call {sorted(last_calls)}, mismatches {mismatches}",
            flush=True,
        )
        # whether capture also executes the recorded programs depends on the trace mode: accept either, but one value
        assert len(counted) == 1 and counted <= {
            launches,
            launches + TRACED,
        }, f"{role}: per-core launches {sorted(counted)}"
        assert len(last_calls) == 1, f"{role}: cores disagree on the call count {sorted(last_calls)}"
        assert mismatches == 0, f"{role}: {mismatches} mailbox slots held another launch's value"
