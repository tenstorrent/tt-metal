# SPDX-License-Identifier: Apache-2.0
"""Queued device check of all per-rank histories and states across snapshot replacement."""

import torch

import ttnn

from ..gdp.op import dram
from ..probe import traced_us
from .state import StateStore


def run(mesh):
    torch.manual_seed(92752)
    cache = {}
    expected = {}
    for i in range(32):
        h = torch.randn(4, 2, 6, 2112, dtype=torch.bfloat16)
        s = torch.randn(4, 2, 48, 1024, dtype=torch.float32)
        cache[i] = (
            dram(mesh, h.flatten(1, 2).unbind(0), ttnn.bfloat16),
            dram(mesh, s.flatten(1, 2).unbind(0), ttnn.float32),
        )
        expected[i] = (h, s)
    store = StateStore(mesh, cache, 32)
    copy = store.copy
    copy(0, 31, save=True)
    copy(1, 0, save=True)
    copy(1, 31, save=False)
    copy(0, 0, save=False)
    ttnn.synchronize_device(mesh)
    for i, pair in cache.items():
        for t, original in zip(pair, expected[i]):
            for rank, shard in enumerate(ttnn.get_device_tensors(t)):
                data = ttnn.to_torch(shard).reshape_as(original[rank])
                assert torch.equal(data, original[rank].flip(0)), (i, rank, t.shape)
    print("Verified 32 layers and all ranks, two independent snapshots", flush=True)
    for save in (True, False):
        print("save" if save else "restore", traced_us(mesh, lambda: copy(1, 0, save=save)), "us", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    assert ttnn.get_num_devices() == 4
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
