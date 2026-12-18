# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..layer import buffer, kernel, workers
from ..platform_probe import traced_us
from ..roofline import VISITS
from . import pack


def check(mesh, ckpt, golden, visit, rows, mlp, chunk):
    index = VISITS[visit]
    d = torch.load(golden / f"layer_{visit:02}.pt", weights_only=True, map_location="cpu")
    w = ckpt.layer(index, experts=None)
    start = 9
    # Place row 10 at a page boundary, including crossing the page-table DMA alignment.
    offset = 2048 - 10
    idx = torch.arange(rows) + start if chunk else (torch.arange(rows) + 9)
    xv = d["moe" if mlp else "attn"]
    ref = d["output" if mlp else "residual"][idx]
    base = d["residual" if mlp else "input"][idx]
    add_base = mlp or index % 6 != 0
    taps = pack(w[("mlp" if mlp else "attn") + "_sconv.weight"])
    pos = torch.full((1, 16), -1, dtype=torch.int32)
    pos[0, :rows] = idx + offset
    pages = torch.zeros((1 if chunk else rows, 32), dtype=torch.int32)
    pages[:, 15] = torch.arange(len(pages)) * 2 + 1
    pages[:, 16] = torch.arange(len(pages)) * 2
    cache = torch.zeros(len(pages) * 6, 2304)

    def slot(i, p):
        return int(pages[0 if chunk else i, p // 128]) * 3 + p % 128 % 3

    for i in range(1 if chunk else rows):
        for k in range(1, 4):
            cache[slot(i, int(pos[0, i]) - k)] = xv[idx[i] - k]

    def put(x, tile=False):
        return ttnn.to_device(
            ttnn.from_torch(
                x.contiguous(),
                dtype=ttnn.int32 if x.dtype == torch.int32 else ttnn.float32,
                layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            mesh,
        )

    inputs = [put(base), put(torch.zeros_like(base)), put(cache), put(taps), put(pos), put(pages)]
    x = put(torch.nn.functional.pad(xv[idx], (0, 0, 0, 32 - rows)), True)
    coords, cores = workers(72)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    cfg.enable_trisc2_rvv = True
    shared = [rows, int(chunk), int(add_base)]
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../conv/probe_reader.cpp",
                cores,
                [x],
                ttnn.ReaderConfigDescriptor(),
                [(c, [i, x.buffer_address()]) for i, c in enumerate(coords)],
            ),
            kernel(
                "../conv/probe_writer.cpp",
                cores,
                [inputs[0], *inputs[3:]],
                ttnn.WriterConfigDescriptor(),
                [(c, [i, *shared, *[a.buffer_address() for a in inputs]]) for i, c in enumerate(coords)],
            ),
            kernel("../conv/probe_compute.cpp", cores, [], cfg, [(c, shared) for c in coords]),
        ],
        cbs=[buffer(cores, cb, ttnn.float32, n) for cb, n in ((17, 1), (32, 3), (33, 1))],
        semaphores=[],
    )

    def run():
        ttnn.generic_op([x, *inputs], desc)

    print("conv", visit, rows, mlp, chunk)
    run()
    for i in range(rows):
        cache[slot(i, int(pos[0, i]))] = xv[idx[i]]
    for rank, (dst, hist) in enumerate(zip(ttnn.get_device_tensors(inputs[1]), ttnn.get_device_tensors(inputs[2]))):
        actual = ttnn.to_torch(dst)
        err = (actual - ref).norm() / ref.norm()
        print("rank", rank, "relative", err.item())
        torch.testing.assert_close(ttnn.to_torch(hist), cache, atol=0, rtol=0)
        assert err < 1e-5
    print("time_us", traced_us(mesh, run))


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
        for visit in (0, 5, 18, 47):
            for mlp in (False, True):
                for rows, chunk in ((1, False), (16, False), (16, True)):
                    check(mesh, ckpt, golden, visit, rows, mlp, chunk)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
