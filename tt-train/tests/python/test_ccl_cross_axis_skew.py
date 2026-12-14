# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression test: CCLs on different mesh axes must not share semaphores.

What went wrong
---------------
``deepseek_moe_16b_tp8_dp4`` hung on Galaxy a few steps into training. Each step runs many
collectives within mesh rows (TP, axis 1) and then gradient all_reduces within mesh columns
(DP, axis 0). ``CCLResources`` handed out semaphores round-robin from small pools (2 deep), and
every axis drew from the same pools. A collective only keeps the devices *on its own axis* in step,
so one row can run ahead of the others. The leading row then signals a lagging row on a semaphore
that the lagging row is still using for a row collective, and one of the two collectives waits
forever. The fix gives each axis its own pools (``AutoContext::get_ccl_resources(cluster_axis)``).

How this test reproduces it
---------------------------
On a 2x2 mesh, each iteration:

1. delays every device except row 0 with ``ttnn.apply_device_delay``;
2. runs a few collectives within rows (axis 1), then one within columns (axis 0).

Row 0 is not delayed, so it finishes its row collectives and sends the column collective's
barrier ("handshake") signal into row 1 while row 1 is still spinning. The sequences are chosen so
that, with one shared 2-deep pool, the column collective gets the same barrier semaphore as row 1's
*first* row collective. When row 1 wakes up, its barrier semaphore holds an extra count.

That stray count alone is not enough to hang: it would just stand in for a later signal. The
barrier wait is ``wait_min(sem, n); set(sem, 0)``, so the hang needs two counts to arrive before
the wait and one to be thrown away by the reset. Delaying column 1 of row 1 slightly longer than
column 0 (``STAGGER_CYCLES``) makes column 0's legitimate signal land next to row 0's stray one;
column 1 consumes both as one and zeroes the semaphore, and the column collective then hangs. This
is the same place the CI hang stopped (``minimal_default_writer.cpp``, barrier ``wait_min``).

The delays are timing-based: they must outlast host dispatch, so a slow host can make this test
pass without the fix. Run it with the operation timeout armed so a hang fails instead of blocking::

    TT_METAL_OPERATION_TIMEOUT_SECONDS=5 pytest tt-train/tests/python/test_ccl_cross_axis_skew.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

import ttnn
import ttml

pytestmark = [
    pytest.mark.requires_device,
    pytest.mark.galaxy,
    # Opening the mesh and compiling the CCL programs for both axes can exceed the default 300 s.
    pytest.mark.timeout(900, method="thread"),
]

PER_DEVICE_SHAPE = (1, 1, 64, 256)
# all_gather / reduce_scatter split the last dim into whole tiles, so neither falls back to the
# composite path (which brings its own semaphores).
SPLIT_DIM = 3
NUM_ITERS = 4

# Row 1's delay. Must outlast host dispatch of one sequence plus row 0 running its row collectives.
# About 0.2 s at Blackhole's AI clock.
LAG_CYCLES = 300_000_000
# Extra delay for row 1, column 1, so column 0's barrier signal is already waiting there (see the
# module docstring). Only has to cover a fabric hop; ~20 ms leaves room for dispatch jitter.
STAGGER_CYCLES = 30_000_000
# One entry per device, laid out [row][column] like the mesh; the test checks it matches the mesh shape.
DELAYS = [
    [0, 0],  # row 0 runs ahead
    [LAG_CYCLES, LAG_CYCLES + STAGGER_CYCLES],  # row 1 lags; its column 1 lags a bit more
]

# Each sequence is row collectives ("tp") followed by one column collective ("dp"). The first and
# last ops use the same barrier pool with exactly one draw from it in between, so a shared 2-deep
# pool gives them the same semaphore. They are the same op type, so the last op places its workers
# on the same cores as the first, and its stray signal reaches the cores the lagging row is waiting on.
SEQUENCES = {
    # all_reduce: the CI hang (TP all_reduces in the model, then DP gradient all_reduces).
    "all_reduce": [("all_reduce", "tp"), ("all_reduce", "tp"), ("all_reduce", "dp")],
    "all_gather": [("all_gather", "tp"), ("all_gather", "tp"), ("all_gather", "dp")],
    "reduce_scatter": [("reduce_scatter", "tp"), ("reduce_scatter", "tp"), ("reduce_scatter", "dp")],
    # all_gather and reduce_scatter share a barrier pool; all_reduce has its own. So the shared
    # pool sees all_gather, reduce_scatter, all_gather, and the all_reduce only advances the
    # all_gather / reduce_scatter data-semaphore pools.
    "mixed": [("all_gather", "tp"), ("all_reduce", "tp"), ("reduce_scatter", "tp"), ("all_gather", "dp")],
}


def _device():
    return ttml.autograd.AutoContext.get_instance().get_device()


# ── host <-> device ──────────────────────────────────────────────────────────


def _random_blocks(mesh_shape: tuple[int, int], seed: int) -> np.ndarray:
    """``[rows, cols, H, W]``: one block per device. Small integers, so bf16 sums are exact."""
    rng = np.random.default_rng(seed)
    return rng.integers(-2, 3, size=(*mesh_shape, *PER_DEVICE_SHAPE[2:])).astype(np.float32)


def _to_device(blocks: np.ndarray):
    """Device ``(r, c)`` gets ``blocks[r, c]`` as a ``PER_DEVICE_SHAPE`` tensor."""
    mapper = ttnn.create_mesh_mapper(_device(), ttnn.MeshMapperConfig([ttnn.PlacementShard(0), ttnn.PlacementShard(1)]))
    return ttml.autograd.Tensor.from_numpy(blocks, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper).get_value()


def _to_numpy(tensor) -> np.ndarray:
    """Inverse of ``_to_device``: device ``(r, c)``'s tensor lands at ``[r, c]``."""
    composer = ttnn.create_mesh_composer(_device(), ttnn.MeshComposerConfig([0, 1]))
    return ttnn.to_torch(tensor, mesh_composer=composer).float().numpy()


# ── collectives and their numpy references ───────────────────────────────────


def _run(op: str, tensor, axis: int):
    distributed = ttml.core.distributed
    if op == "all_reduce":
        return distributed.all_reduce(tensor, cluster_axis=axis)
    if op == "all_gather":
        return distributed.all_gather(tensor, SPLIT_DIM, cluster_axis=axis)
    if op == "reduce_scatter":
        return distributed.reduce_scatter(tensor, SPLIT_DIM, cluster_axis=axis)
    raise ValueError(op)


def _expected(op: str, blocks: np.ndarray, axis: int) -> np.ndarray:
    """What every device should hold after ``op`` along ``axis``, in ``_to_numpy`` layout."""
    group_size = blocks.shape[axis]
    if op == "all_reduce":
        return np.broadcast_to(blocks.sum(axis=axis, keepdims=True), blocks.shape)
    if op == "all_gather":
        gathered = np.concatenate([np.take(blocks, i, axis=axis) for i in range(group_size)], axis=-1)
        return np.stack([gathered] * group_size, axis=axis)
    if op == "reduce_scatter":
        return np.stack(np.split(blocks.sum(axis=axis), group_size, axis=-1), axis=axis)
    raise ValueError(op)


# ── test ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("sequence", list(SEQUENCES.values()), ids=list(SEQUENCES))
def test_cross_axis_collectives_with_lagging_row(dp_tp_mesh, sequence):
    mesh_shape = tuple(dp_tp_mesh.shape)
    assert mesh_shape == np.shape(DELAYS), f"DELAYS is laid out for a {np.shape(DELAYS)} mesh, not {mesh_shape}"
    sequence = [(op, dp_tp_mesh.axis_index(axis_name)) for op, axis_name in sequence]
    blocks = [_random_blocks(mesh_shape, seed=i) for i in range(len(sequence))]
    inputs = [_to_device(b) for b in blocks]

    # Warm-up: compile every program, syncing after each op so compilation cannot hide the skew
    # below and the warm-up itself cannot collide. Where the pools start does not matter: the
    # collision only needs the first and last op of a sequence to be one draw apart.
    ttnn.apply_device_delay(_device(), DELAYS)
    ttnn.synchronize_device(_device())
    for (op, axis), tensor in zip(sequence, inputs):
        _run(op, tensor, axis)
        ttnn.synchronize_device(_device())

    # The real run: no syncs between ops, so row 0 races ahead of the delayed row.
    outputs = []
    for _ in range(NUM_ITERS):
        ttnn.apply_device_delay(_device(), DELAYS)
        outputs.append([_run(op, tensor, axis) for (op, axis), tensor in zip(sequence, inputs)])
    ttnn.synchronize_device(_device())  # hangs here without the fix

    for it, iteration_outputs in enumerate(outputs):
        for i, ((op, axis), b, out) in enumerate(zip(sequence, blocks, iteration_outputs)):
            np.testing.assert_array_equal(
                _to_numpy(out), _expected(op, b, axis), err_msg=f"iteration {it}, op {i} ({op} on axis {axis})"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
