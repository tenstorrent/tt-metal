# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-142: the mechanism a traced speculative step relies on when it enqueues its accept and chain before reading the
picks (tt/spec_trace.py, slots.READ_CQ), on the Galaxy (8, 4) opened with two command queues:

- has_command_queue sees the second queue (and the compute grid the model's configs assume is unchanged: printed);
- a result on device before an event on DECODE_CQ reads back right on READ_CQ (wait_for_event) while DECODE_CQ still
  runs a long queue of later work: the value is right and the read does not wait for that work.

Prints READ_QUEUE lines: the grid, the read's time after the enqueue and the time until DECODE_CQ drains.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_read_queue.py -s | grep READ_QUEUE"""

import time

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slots import DECODE_CQ, READ_CQ, has_command_queue

# The work queued behind the event on DECODE_CQ, replayed as a trace with blocking=False as tt/spec_trace.py replays the
# accept and the chain. Enqueued eagerly it would not stay queued: an eager 4096^3 matmul held the host ~2.8 ms, about
# its device time (Galaxy 11-27: 10 matmuls enqueued in 28.5 of 30.1 ms), so the work was done before the read began.
LATER_MATMULS = 100
LATER_MATMUL_SIDE = 4096
TRACE_REGION_SIZE = 64 << 20  # the trace of LATER_MATMULS matmuls (commands only)
MIN_DRAIN_TO_READ = 4  # the queued work must outlast the read by this factor, or the test cannot tell them apart


@parametrize_galaxy(num_command_queues=2, trace_region_size=TRACE_REGION_SIZE)
def test_a_read_on_the_read_queue_does_not_wait_for_later_decode_work(mesh_device):
    assert has_command_queue(mesh_device, READ_CQ)
    grid = mesh_device.compute_with_storage_grid_size()
    print(f"READ_QUEUE grid {grid.x}x{grid.y} with 2 command queues")

    rows, cols = mesh_device.shape
    ids = torch.arange(rows * 64, dtype=torch.int32).reshape(rows, 64)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, None))
    picks = ttnn.from_torch(
        ids[:, None, None, :], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, mesh_mapper=mapper
    )
    a = ttnn.from_torch(
        torch.randn(1, 1, LATER_MATMUL_SIDE, LATER_MATMUL_SIDE),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    ttnn.synchronize_device(mesh_device)

    ttnn.deallocate(ttnn.matmul(a, a))  # compile outside the trace
    later_work = ttnn.begin_trace_capture(mesh_device, cq_id=DECODE_CQ)
    for _ in range(LATER_MATMULS):
        ttnn.deallocate(ttnn.matmul(a, a))
    ttnn.end_trace_capture(mesh_device, later_work, cq_id=DECODE_CQ)
    ttnn.synchronize_device(mesh_device)

    done = ttnn.record_event(mesh_device, DECODE_CQ)  # the "MTP replay" is done: picks hold their values
    ttnn.execute_trace(mesh_device, later_work, cq_id=DECODE_CQ, blocking=False)  # the "accept and chain" behind it
    t_enqueued = time.perf_counter()
    ttnn.wait_for_event(READ_CQ, done)
    chips = ttnn.get_device_tensors(picks)
    host = torch.stack([ttnn.to_torch(chips[r * cols], cq_id=READ_CQ) for r in range(rows)])
    t_read = time.perf_counter()
    ttnn.event_synchronize(ttnn.record_event(mesh_device, DECODE_CQ))
    t_drained = time.perf_counter()

    assert torch.equal(host.reshape(rows, 64).to(torch.int32), ids)
    read_ms, drain_ms = 1e3 * (t_read - t_enqueued), 1e3 * (t_drained - t_enqueued)
    print(f"READ_QUEUE read {read_ms:.2f} ms after the enqueue, DECODE_CQ drained {drain_ms:.2f} ms after it")
    # The read must not have waited for the later work (it would then end about when the queue drains); that only shows
    # when the later work outlasts a read that does not wait by a wide margin.
    read_did_not_wait = read_ms * MIN_DRAIN_TO_READ < drain_ms
    read_waited = read_ms > 0.5 * drain_ms
    assert not read_waited, f"the read on READ_CQ waited for DECODE_CQ: {read_ms:.2f} vs {drain_ms:.2f} ms"
    assert (
        read_did_not_wait
    ), f"inconclusive: the later work ({drain_ms:.2f} ms) is too short against the read ({read_ms:.2f} ms)"
    ttnn.release_trace(mesh_device, later_work)
    ttnn.deallocate(a)
    ttnn.deallocate(picks)
