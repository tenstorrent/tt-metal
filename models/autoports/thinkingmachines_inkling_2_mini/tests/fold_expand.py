# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate row expansion with the same CB layout and overlap as single-token QKV."""

import torch

import ttnn

from ..tt.layer import buffer, kernel, workers


def measure(mesh):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1024]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = workers(1)
    file = "../../tests/fold_expand.cpp"
    compute = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_approx_mode=False)
    compute.enable_trisc2_rvv = True
    for mode in ("ORIGINAL", "LOOP", "GATHER"):
        spec = ttnn.ProgramDescriptor(
            kernels=[
                kernel(file, cores, [out], ttnn.WriterConfigDescriptor(), [(coords[0], [out.buffer_address()])]),
                kernel(file, cores, [], compute, defines=[("INK_EXPAND_" + mode, "1")]),
            ],
            cbs=[buffer(cores, cb, ttnn.bfloat16, 72) for cb in (0, 2)] + [buffer(cores, 29, ttnn.float32, 1)],
            semaphores=[],
        )
        ttnn.generic_op([out], spec)
        copies = torch.stack([ttnn.to_torch(t).long().flatten()[:19] for t in ttnn.get_device_tensors(out)])
        assert copies.shape == (4, 19)
        cycles = copies[:, 2:10]
        print(
            "expand",
            mode,
            "vlen",
            copies[:, 0].tolist(),
            "cycles",
            cycles.min().item(),
            cycles.median().item(),
            cycles.max().item(),
            "wrong",
            int(copies[:, 10:].sum()),
            flush=True,
        )
        assert copies[:, 10:].eq(0).all() and cycles.gt(0).all() and copies[:, 0].gt(0).all()


if __name__ == "__main__":
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1328 * 1024)
    try:
        measure(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
