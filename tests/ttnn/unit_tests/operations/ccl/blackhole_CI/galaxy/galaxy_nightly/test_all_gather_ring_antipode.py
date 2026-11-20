# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Multicast all_gather on an even ring: the antipode's completion must cover both arcs.

On an even ring the multicast all_gather alternates its data packets between two routes, so the device at distance
ring_size / 2 (the antipode) gets each sender's data over both arcs. Its completion has to come over both arcs too,
or the op can finish there while the other arc's last packet is still in flight and the next op reads a stale tile.
Host-side reads after a sync never see that (the packet has landed by then), so every gather here is followed at
once by an on-device copy of its output, and the copies are checked.

CALLS gathers of the same shape (one program, one barrier semaphore), each followed by its copy:
  - eager, with a device sync after every gather: one invocation in flight, so a stale tile can only come from
    that invocation's own completion ordering (the race), never from a neighbouring invocation's increments;
  - eager, back to back;
  - traced, replays one by one, each checked;
  - BURST replays back to back without host sync, then checked, then the eager gathers again (the semaphore must
    return to its baseline after every invocation: a missing increment hangs).
Each checked phase runs on the other of two input sets than the phase / replay before it (written in place), since
freed outputs are reallocated at the same addresses: a tile left over from before would otherwise hold the very
same value and pass. Within the burst only the last replay is checked, so it shows no hang, not a stale read.
Both 1D gather axes of the 8x4 torus: axis 0 (8-device ring, antipode at 4) and axis 1 (4-device ring, antipode at 2).
Every checked phase prints one "PHASE ..." summary line (wrong gathers, destination ring positions).
"""

import os
from collections import Counter

import pytest
import torch

import ttnn
from models.common.utility_functions import skip_for_wormhole_b0

ROWS, COLS = 8, 4  # Blackhole Galaxy, FABRIC_2D_TORUS_XY: both axes are rings
HEAD_DIM = 256
# 256 tokens: one chip's chunk is 128 KB bf16 in 2 KB tiles -> the multicast factory on Blackhole
TOKENS = int(os.environ.get("TT_AG_ANTIPODE_TOKENS", "256"))
OUT_MEM = ttnn.L1_MEMORY_CONFIG if os.environ.get("TT_AG_ANTIPODE_L1") == "1" else ttnn.DRAM_MEMORY_CONFIG
TILE = 32
CALLS = int(os.environ.get("TT_AG_ANTIPODE_CALLS", "32"))
REPLAYS = int(os.environ.get("TT_AG_ANTIPODE_REPLAYS", "50"))
BURST = int(os.environ.get("TT_AG_ANTIPODE_BURST", "100"))


def _device_outputs(t):
    """[ROWS * COLS, *per_device_shape], device (r, c) at r * COLS + c."""
    return torch.stack([ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)])


def _expected(host, cluster_axis):
    """host [ROWS, COLS, TOKENS, HEAD_DIM] -> each device's gather along dim 2 over its ring, same layout as above."""
    want = []
    for r in range(ROWS):
        for c in range(COLS):
            ring = host[:, c] if cluster_axis == 0 else host[r, :]
            want.append(ring.reshape(1, 1, -1, HEAD_DIM))
    return torch.stack(want)


def _wrong_tiles(got, want, ring_size):
    """[(device, source position on the ring, tile within the source chunk)] for every tile that differs."""
    bad = []
    for dev in range(got.shape[0]):
        if torch.equal(got[dev], want[dev]):
            continue
        rows_differ = (got[dev, 0, 0] != want[dev, 0, 0]).any(-1)
        for tile in torch.nonzero(rows_differ.view(-1, TILE).any(-1)).flatten().tolist():
            bad.append((dev, tile * TILE // TOKENS, tile * TILE % TOKENS // TILE))
    return bad


@skip_for_wormhole_b0()
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (ROWS, COLS),
            {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "trace_region_size": 64 * 1024 * 1024},
            id="8x4_torus",
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize("cluster_axis", [0, 1], ids=["axis0_ring8", "axis1_ring4"])
@pytest.mark.timeout(1800)
def test_all_gather_ring_antipode_traced(mesh_device, cluster_axis):
    if tuple(mesh_device.shape) != (ROWS, COLS):
        pytest.skip(f"needs an {ROWS}x{COLS} Blackhole Galaxy")
    ring_size = (ROWS, COLS)[cluster_axis]
    g = torch.Generator().manual_seed(cluster_axis)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(ROWS, COLS), dims=(0, 1))
    # Two input sets: traced replays alternate between them, so every replay changes every expected tile.
    sets = []
    for _ in range(2):
        hosts = [torch.randn(ROWS, COLS, TOKENS, HEAD_DIM, generator=g).to(torch.bfloat16) for _ in range(CALLS)]
        on_host = [ttnn.from_torch(h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper) for h in hosts]
        sets.append((on_host, [_expected(h, cluster_axis) for h in hosts]))
    inputs = [ttnn.to_device(h, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for h in sets[0][0]]
    current = 0  # the input set the device tensors hold

    def load_set(s):
        nonlocal current
        if s != current:
            for host, dev in zip(sets[s][0], inputs):
                ttnn.copy_host_to_device_tensor(host, dev, cq_id=0)  # in place: the trace keeps reading it
            current = s

    def gather_then_read(x):
        gathered = ttnn.all_gather(x, dim=2, cluster_axis=cluster_axis, memory_config=OUT_MEM)
        return gathered, ttnn.clone(gathered, memory_config=OUT_MEM)  # reads it right away

    def ring_position(dev):
        return dev // COLS if cluster_axis == 0 else dev % COLS

    failures = []

    def check(outputs, what):
        """Record wrong outputs of one phase (against the input set loaded now): counts per (destination, source)
        ring position, both tensors, and one PHASE summary line."""
        wants = sets[current][1]
        wrong_calls, where = 0, Counter()
        for i, (gathered, copied) in enumerate(outputs):
            bad_copy = _wrong_tiles(_device_outputs(copied), wants[i], ring_size)
            bad_gather = _wrong_tiles(_device_outputs(gathered), wants[i], ring_size)
            wrong_calls += bool(bad_copy or bad_gather)
            where.update(("copy", ring_position(dev), src) for dev, src, _ in bad_copy)
            where.update(("gather", ring_position(dev), src) for dev, src, _ in bad_gather)
        positions = sorted({dst for _, dst, _ in where})
        print(f"PHASE axis={cluster_axis} phase={what!r} wrong={wrong_calls}/{len(outputs)} positions={positions}")
        if wrong_calls:
            failures.append(f"{what}: {wrong_calls} of {len(outputs)} gathers wrong")
            for (tensor, dst, src), n in where.most_common(8):
                print(f"{what}: {n} wrong tiles in the {tensor}, ring position {dst} <- source position {src}")

    def free(outputs):
        for gathered, copied in outputs:
            ttnn.deallocate(gathered)
            ttnn.deallocate(copied)

    synced = []
    for x in inputs:  # one invocation in flight at a time
        synced.append(gather_then_read(x))
        ttnn.synchronize_device(mesh_device)
    check(synced, "eager synced")
    free(synced)

    load_set(1)  # the reallocated outputs still hold set 0
    eager = [gather_then_read(x) for x in inputs]
    check(eager, "eager")
    free(eager)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = [gather_then_read(x) for x in inputs]
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for replay in range(REPLAYS):
            load_set(replay % 2)  # not what the outputs hold (set 1 from the eager phase, then the last replay)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            check(traced, f"replay {replay}")
        load_set(1 - current)
        for _ in range(BURST):  # back to back, no host sync: CALLS * BURST invocations on one semaphore
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        check(traced, f"after a burst of {BURST} replays")
    finally:
        ttnn.release_trace(mesh_device, trace_id)

    load_set(1 - current)
    check([gather_then_read(x) for x in inputs], "eager after the replays")
    print(f"ring of {ring_size}: {len(failures)} phases with wrong gathers of {REPLAYS + 4}")
    assert not failures, "; ".join(failures[:5])
