# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn

from ..tt.layer import buffer, kernel, workers
from ..tt.platform_probe import traced_us


def run(mesh):
    coords, cores = workers(72)
    x = torch.arange(72 * 1024).reshape(72, 32, 32).float() % 13
    a = ttnn.from_torch(
        x, dtype=ttnn.float32, device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    b = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    compute = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    compute.enable_trisc2_rvv = True
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "vector_io.cpp",
                cores,
                [a],
                ttnn.WriterConfigDescriptor(),
                [(c, [a.buffer_address(), b.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel("vector.cpp", cores, [], compute),
        ],
        cbs=[buffer(cores, i, ttnn.float32, 1) for i in (0, 16)],
        semaphores=[],
    )
    print("launch")
    print(traced_us(mesh, lambda: ttnn.generic_op([a, b], program)), "us")
    for t in ttnn.get_device_tensors(b):
        vals = ttnn.to_torch(t)
        vl = vals[0, 0, 1].view(torch.int32).item()
        print("vl", vl, "values", vals[0, 0, :6])
        assert 0 < vl <= 32
        expected = x.square()
        expected[:, 0, 0] = expected[:, :2, :16].reshape(72, 32)[:, :vl].sum(-1)
        expected[:, 0, 1] = torch.tensor(vl, dtype=torch.int32).view(torch.float32)
        torch.testing.assert_close(vals, expected, rtol=0, atol=0)


if __name__ == "__main__":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
