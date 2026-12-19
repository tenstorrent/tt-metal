# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify the six controller gate inputs before their nonlinearities."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.weights import put
from ..platform_probe import traced_us
from ..roofline import VISITS
from .local_probe import controller_case, controller_inputs, program
from .packing import controller_weights


def check(mesh, ckpt, visit, widths):
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    data = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
    params = ckpt.layer(VISITS[visit], experts=None)
    _, latent = controller_inputs(ckpt, params, data)
    dense = controller_weights(params).view(4, 576, 32, 32)[:, 288:].reshape(4, 24, 6, 64, 32)
    values, banks, expected, _ = controller_case(latent, dense)
    weights = put(mesh, banks, tile=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([72, 6, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def run(x, *, rows=None, vector=False, block=False, trace=False):
        desc = program(x, weights, out, 1, 2, False, True, False, up_rows=rows, up_vector=vector, up_block=block)

        def launch():
            ttnn.generic_op([x, weights, out], desc)

        def read():
            return torch.cat([ttnn.to_torch(d).clone() for d in ttnn.get_device_tensors(out)])

        launch()
        result = read()
        us = None
        if trace:
            us = traced_us(mesh, launch, repeats=16)
            after = read()
            active = [base + i for base in (0, 16) for i in range(rows or 16)]
            torch.testing.assert_close(after[:, :, active], result[:, :, active], atol=0, rtol=0)
        return result, us

    ref, baseline = run(put(mesh, values, tile=True), trace=True)
    error = float((ref.double() - expected).norm() / expected.norm())
    assert ref.shape == expected.shape and error < 4e-6
    print("up_weights", visit, round(baseline, 2), "relative", error, flush=True)
    # Exercise every row in every live position, including the wrap from
    # 15 to zero. The previous run leaves a different value at each row.
    for rows in widths:
        active = [base + i for base in (0, 16) for i in range(rows)]
        for vector, block in ((False, False), (True, False), (False, True), (True, True)):
            elapsed = None
            for shift in range(1, 17):
                rolled = [x.unflatten(1, (2, 16)).roll(-shift, 2).flatten(1, 2) for x in values]
                actual, us = run(put(mesh, rolled, tile=True), rows=rows, vector=vector, block=block, trace=shift == 16)
                indices = [base + (i + shift) % 16 for base in (0, 16) for i in range(rows)]
                torch.testing.assert_close(actual[:, :, active], ref[:, :, indices], atol=0, rtol=0)
                if us is not None:
                    elapsed = us
            print("up_inputs", visit, rows, vector, block, round(elapsed, 2), "exact", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", type=int, nargs="+", choices=range(18, 42), default=[18, 23, 41])
    parser.add_argument("--widths", type=int, nargs="+", choices=range(1, 17), default=[1, 2, 4, 8, 16])
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1328 * 1024, trace_region_size=33554432
    )
    try:
        for visit in args.visits:
            check(device, checkpoint, visit, args.widths)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
