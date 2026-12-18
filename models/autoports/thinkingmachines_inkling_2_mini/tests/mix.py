# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import torch

import ttnn

from ..reference.model import read_blocks, rms
from ..reference.weights import Checkpoint
from ..tt.layer import kernel, workers
from ..tt.platform_probe import traced_us
from ..tt.roofline import VISITS


def check(mesh, ckpt, visit, rows, golden, mlp):
    index = VISITS[visit]
    data = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
    states = data["blocks"][:rows]
    if mlp:
        if index % 6 == 0:
            states = torch.cat((states, data["input"][:rows, None]), dim=1)
        partial = data["residual"][:rows]
        query = ckpt.tensor(f"attn_res.mlp_queries.{index}")
        gamma = ckpt.tensor(f"layers.{index}.mlp_norm.weight")
    else:
        partial = data["input"][:rows]
        query = ckpt.tensor(f"attn_res.attn_queries.{index-1}").view(-1, 2304)[0]
        gamma = ckpt.tensor(f"layers.{index}." + ("q_input_norm.weight" if index % 6 == 5 else "attn_norm.weight"))
    states = torch.cat((states, partial[:, None]), dim=1)
    n = states.size(1)
    ref = rms(read_blocks(states.unbind(1), query)[:, 0], 1e-6, gamma)
    if data["messages"] is None:
        torch.testing.assert_close(ref, data["mlp_input" if mlp else "q_input"][:rows], rtol=1e-4, atol=1e-5)
    batch = torch.zeros(rows, 7, 2304)
    batch[:, :n] = states
    batch[:, 5] = query
    batch[:, 6] = gamma
    x = ttnn.from_torch(
        batch.view(-1, 2304),
        dtype=ttnn.float32,
        device=mesh,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, 2304]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    coords, cores = workers(rows)
    cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    cfg.enable_trisc2_rvv = True
    cbs = [
        ttnn.CBDescriptor(
            total_size=9216 * count,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=9216)],
        )
        for i, count in ((6, 7), (7, 1))
    ]
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "mix_io.cpp",
                cores,
                [x],
                ttnn.ReaderConfigDescriptor(),
                [(c, [x.buffer_address(), y.buffer_address(), i, n]) for i, c in enumerate(coords)],
            ),
            kernel("mix.cpp", cores, [], cfg, [(c, [n]) for c in coords]),
        ],
        cbs=cbs,
        semaphores=[],
    )
    print("visit", visit, "blocks", n, "rows", rows, "mlp", mlp, flush=True)
    us = traced_us(mesh, lambda: ttnn.generic_op([x, y], program))
    for t in ttnn.get_device_tensors(y):
        actual = ttnn.to_torch(t)
        err = (actual - ref).norm() / ref.norm()
        print("us", us, "relative", err.item(), "max", (actual - ref).abs().max().item())
        torch.testing.assert_close(actual, ref, rtol=3e-4, atol=1e-4)


if __name__ == "__main__":
    torch.set_num_threads(3)
    ckpt = Checkpoint(
        next(
            (Path(os.environ["TT_METAL_HOME"]).parent / "hf/hub").glob(
                "models--thinkingmachines--Inkling-2-Mini/snapshots/*"
            )
        )
    )
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for visit, mlp in ((0, True), (5, False), (18, True), (23, False), (47, True)):
            for rows in (1, 32):
                check(mesh, ckpt, visit, rows, golden, mlp)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
