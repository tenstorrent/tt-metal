# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The plain chain's token push: a traced TAIL stand-in (the token row advanced in place, then send_async_d2h of the
row) replayed through ``Qwen38TracedChain.execute_tail`` and read back with the chain's D2H socket pops."""

import os
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session
from models.demos.blackhole.qwen38_flash_next.tools import resident_decode
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import TOKEN_ROW_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

BASE = 1000


def _chain(mesh, trace, socket, page):
    chain = object.__new__(session.Qwen38TracedChain)
    chain.construction = SimpleNamespace(builder=SimpleNamespace(mesh_device=mesh))
    chain.tail_trace_ids = [trace]
    chain.mtp = None
    chain.ple_rows_unproven = False
    chain.token_socket, chain.token_page, chain.token_pushes = socket, page, 0
    return chain


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 1_000_000}], indirect=True)
def test_token_push_replays(mesh_device):
    mesh = mesh_device
    host = torch.zeros(TOKEN_ROW_SHAPE, dtype=torch.float32)
    host[..., 0] = float(BASE)
    row = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    socket, page = session.open_token_socket(mesh, row)
    assert socket is not None, "D2HSocket unavailable on this system"

    def tail():
        ttnn.add(row, 1.0, output_tensor=row)
        ttnn.experimental.send_async_d2h(row, socket)

    tail()  # compile the add outside the capture
    ttnn.synchronize_device(mesh)
    socket.read_tensor(page)
    assert float(page[0]) == BASE + 1
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    tail()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    assert not socket.has_data(), "the capture pushed a page"
    chain = _chain(mesh, trace, socket, page)
    value = BASE + 1

    # the decode loop's order: TAIL(t-1) enqueued, its page popped while the next work is queued
    pops = []
    for _ in range(64):
        chain.execute_tail(0)
        value += 1
        started = time.perf_counter_ns()
        assert chain.pop_pushed_token() == value
        pops.append((time.perf_counter_ns() - started) / 1e3)
        assert chain.token_pushes == 0

    # more TAILs than the FIFO holds without a read: execute_tail frees the oldest page itself
    for _ in range(3 * session.TOKEN_PUSH_PAGES):
        chain.execute_tail(0)
        value += 1
        assert chain.token_pushes <= session.TOKEN_PUSH_PAGES - 1
    assert chain.pop_pushed_token() == value and chain.token_pushes == 0

    # two TAILs, one pop: the later TAIL's token
    chain.execute_tail(0)
    chain.execute_tail(0)
    value += 2
    assert chain.pop_pushed_token() == value

    # left-over pages are drained; the row agrees with the last push
    chain.execute_tail(0)
    value += 1
    chain.drain_pushed_tokens()
    assert chain.token_pushes == 0 and not socket.has_data()
    assert resident_decode.token_row_value(row) == value

    # the command-queue path for comparison: TAIL, nonblocking row read, event, wait (execute_tail keeps the FIFO from
    # filling: the device would block in the push)
    reads = []
    for _ in range(64):
        chain.execute_tail(0)
        started = time.perf_counter_ns()
        pending = ttnn.from_device(ttnn.get_device_tensors(row)[0], blocking=False)
        ttnn.event_synchronize(ttnn.record_event(mesh, cq_id=0))
        value += 1
        assert resident_decode.token_row_host_value(ttnn.to_torch(pending)) == value
        reads.append((time.perf_counter_ns() - started) / 1e3)
    chain.drain_pushed_tokens()
    ttnn.release_trace(mesh, trace)
    pops.sort()
    reads.sort()
    print(
        f"RESULT TOKEN_PUSH replay+pop median {pops[len(pops) // 2]:.1f} us, replay+cq read+event median "
        f"{reads[len(reads) // 2]:.1f} us (host time after the replay enqueue)"
    )


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 1_000_000}], indirect=True)
def test_token_push_with_cq1_writes(mesh_device):
    """The loop's order with the second-queue writes: pop TAIL(t-1)'s page, write TAIL(t)'s input on cq1, fence cq0
    on it, replay TAIL(t) (which adds the written input to the row and pushes the row)."""

    mesh = mesh_device

    def replicated(value: float):
        host = torch.zeros(TOKEN_ROW_SHAPE, dtype=torch.float32)
        host[..., 0] = value
        return ttnn.from_torch(
            host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )

    row = ttnn.to_device(replicated(float(BASE)), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    step = ttnn.to_device(replicated(0.0), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    socket, page = session.open_token_socket(mesh, row)
    assert socket is not None

    def tail():
        ttnn.add(row, step, output_tensor=row)
        ttnn.experimental.send_async_d2h(row, socket)

    tail()
    ttnn.synchronize_device(mesh)
    socket.read_tensor(page)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    tail()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    chain = _chain(mesh, trace, socket, page)
    value = BASE
    ttnn.copy_host_to_device_tensor(replicated(1.0), step, cq_id=1)
    chain.fence_tail_writes(1)
    chain.execute_tail(0)
    value += 1
    for k in range(2, 130):
        assert chain.pop_pushed_token() == value, k
        ttnn.copy_host_to_device_tensor(replicated(float(k)), step, cq_id=1)
        chain.fence_tail_writes(1)
        chain.execute_tail(0)
        value += k
    assert chain.pop_pushed_token() == value
    ttnn.synchronize_device(mesh)
    assert resident_decode.token_row_value(row) == value
    ttnn.release_trace(mesh, trace)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 1_000_000}], indirect=True)
def test_uniform_write_in_place(mesh_device):
    """write_uniform's persistent per-device host row lands the same 64 B on every device as the replicated
    write_uniforms row, on cq0 and cq1, also after a multi-row write; host µs per call of both forms."""

    mesh = mesh_device
    zeros = torch.zeros(1, 1, 1, sampler_tail.SCALAR_LANES, dtype=torch.float32)
    uniforms = ttnn.from_torch(
        zeros,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    constants = sampler_tail.Qwen38TTNNSamplerTailConstants(
        rows=sampler_tail.MAX_ROWS,
        policy_row=None,
        uniforms=uniforms,
        weight_table=None,
        history=None,
        guard=None,
        mesh_device=mesh,
    )

    def device_rows():
        ttnn.synchronize_device(mesh)
        return [ttnn.to_torch(local).reshape(-1) for local in ttnn.get_device_tensors(uniforms)]

    def expected(*draws):
        row = torch.zeros(sampler_tail.SCALAR_LANES, dtype=torch.float32)
        row[: len(draws)] = torch.tensor(draws, dtype=torch.float32)
        return row

    for k in range(64):
        draw = (k * 7919 % 2**24) * 2.0**-24
        constants.write_uniform(draw, cq_id=k % 2)
        if k % 2:
            ttnn.wait_for_event(0, ttnn.record_event(mesh, cq_id=1))
        rows = device_rows()
        assert len(rows) == 4
        for device, row in enumerate(rows):
            assert torch.equal(row, expected(draw)), (k, device, row)
        if k % 16 == 15:
            constants.write_uniforms([0.25, 0.5, 0.75])
            assert all(torch.equal(row, expected(0.25, 0.5, 0.75)) for row in device_rows())

    def host_us(write):
        times = []
        for k in range(256):
            draw = k * 2.0**-9
            started = time.perf_counter_ns()
            write(draw)
            times.append((time.perf_counter_ns() - started) / 1e3)
            if k % 16 == 15:
                ttnn.synchronize_device(mesh)
        times.sort()
        return times[len(times) // 2]

    in_place = host_us(lambda draw: constants.write_uniform(draw, cq_id=1))
    replicated = host_us(lambda draw: constants.write_uniforms([draw], cq_id=1))
    ttnn.synchronize_device(mesh)
    print(
        f"RESULT UNIFORM_WRITE host per call median: in-place row {in_place:.1f} us, replicated from_torch row "
        f"{replicated:.1f} us"
    )
    ttnn.deallocate(uniforms)
