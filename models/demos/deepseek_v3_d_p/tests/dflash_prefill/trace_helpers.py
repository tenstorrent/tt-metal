# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared device setup and trace replay for DFlash finalize tests."""

from contextlib import ExitStack

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep


def _meta_scalar(mesh_device, val: int):
    """A 1-element uint32 replicated-DRAM tensor, matching the runtime's traced metadata scalars."""
    return ttnn.from_torch(
        torch.tensor([val], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def eager_and_traced_caches(mesh_device, drafter, windows, slot, host_hidden, alloc_caches, read_caches):
    """Run identical chunks with host scalars and with replayed device metadata."""
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, 3))
    targets = drafter.config.target_layer_ids

    def hidden(chunk, tap):
        return ttnn.from_torch(
            host_hidden(chunk, tap),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    def keep(stack, tensors):
        for tensor in tensors:
            stack.callback(ttnn.deallocate, tensor)
        return tensors

    with ExitStack() as stack:
        caches = keep(stack, alloc_caches())
        for chunk, (lo, hi) in enumerate(windows):
            drafter.reset()
            for j, target in enumerate(targets):
                h = hidden(chunk, j)
                drafter.tap(h, target)
                ttnn.deallocate(h)
            drafter.forward(*caches, lo, slot_idx=slot, actual_end=hi)
        ttnn.synchronize_device(mesh_device)
        eager = read_caches(*caches)

    with ExitStack() as stack:
        caches = keep(stack, alloc_caches())
        persistent = keep(stack, [hidden(0, j) for j in range(len(targets))])
        # Seed a different slot so ignoring metadata refresh must fail the comparison.
        metadata = keep(stack, tuple(_meta_scalar(mesh_device, v) for v in (0, 0, windows[0][1])))

        def step(outputs):
            drafter.reset()
            for h, target in zip(persistent, targets):
                drafter.tap(h, target)
            drafter.forward(*outputs, metadata=metadata)

        # Compile on scratch so the warmup cannot populate the replay caches.
        with ExitStack() as scratch:
            step(keep(scratch, alloc_caches()))
            ttnn.synchronize_device(mesh_device)

        with TracedStep(mesh_device, lambda: step(caches), compile_runs=0) as traced:
            traced.capture()
            for chunk, (lo, hi) in enumerate(windows):
                for j, dst in enumerate(persistent):
                    fresh = hidden(chunk, j)
                    ttnn.copy(fresh, dst)
                    ttnn.deallocate(fresh)
                for dst, val in zip(metadata, (slot, lo, hi)):
                    fresh = _meta_scalar(mesh_device, val)
                    ttnn.copy(fresh, dst)
                    ttnn.deallocate(fresh)
                traced.replay(sync=False)
            ttnn.synchronize_device(mesh_device)
            return eager, read_caches(*caches)
