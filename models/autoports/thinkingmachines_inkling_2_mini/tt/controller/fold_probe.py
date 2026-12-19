# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare one-token folded masks with each row of the four-sum dense kernels."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.weights import put
from ..packing import output
from ..platform_probe import traced_us
from ..roofline import VISITS
from .local_probe import controller_case, controller_inputs, program, split_input
from .packing import controller_weights


def compare(mesh, visit, depth, inputs, weights, expected):
    bank = put(mesh, weights, tile=True)
    count = 24 if depth == 36 else 72
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([count, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def run(x, *, fold=False, gather=False, trace=True):
        desc = program(x, bank, out, 1, depth, False, True, True, decoder=depth == 24, fold=fold, gather=gather)

        def launch():
            ttnn.generic_op([x, bank, out], desc)

        def read():
            return torch.cat([ttnn.to_torch(d).clone() for d in ttnn.get_device_tensors(out)])

        launch()
        data = read()
        us = None
        if trace:
            us = traced_us(mesh, launch, repeats=16)
            after = read()
            if fold:
                torch.testing.assert_close(after[:, (0, 16)], data[:, (0, 16)], atol=0, rtol=0)
            else:
                torch.testing.assert_close(after, data, atol=0, rtol=0)
        return data, us

    name = "down" if depth == 36 else "WO"
    ref, baseline = run(put(mesh, inputs, tile=True))
    rel = float((ref.double() - expected).norm() / expected.norm())
    print("four sums", visit, name, round(baseline, 2), "relative", rel, flush=True)
    assert ref.shape == expected.shape and rel < 4e-6
    for gather in (False, True):
        elapsed = None
        for row in range(16):
            # Both terms rotate in lockstep. The candidate publishes only
            # rows zero and sixteen. Compare them with every active pair
            # in the original, unrotated, four-accumulator output.
            rotated = [v.unflatten(1, (2, 16)).roll(-row, 2).flatten(1, 2) for v in inputs]
            actual, us = run(put(mesh, rotated, tile=True), fold=True, gather=gather, trace=row == 0)
            if us is not None:
                elapsed = us
            torch.testing.assert_close(actual[:, (0, 16)], ref[:, (row, row + 16)], atol=0, rtol=0)
        print(
            "fold_us", visit, name, "gather" if gather else "merge", round(elapsed, 2), "exact", ref.numel(), flush=True
        )


def check(mesh, visits):
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    for visit in visits:
        params = ckpt.layer(VISITS[visit], experts=None)
        saved = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
        values = (saved["context"].flatten(1) * saved["gate"]).chunk(4, dim=1)
        terms = [split_input(v, 1) for v in values]
        weights = [output(params, rank).bfloat16() for rank in range(4)]
        expected = torch.cat(
            [
                torch.einsum("rk,nkc->nrc", x.transpose(0, 1).reshape(32, 768).double(), w.double())
                for x, w in zip(terms, weights, strict=True)
            ]
        )
        compare(mesh, visit, 24, terms, weights, expected)
        if 18 <= visit < 42:
            source, _ = controller_inputs(ckpt, params, saved)
            bank = controller_weights(params).view(4, 576, 32, 32)
            inputs, dense, expected, _ = controller_case(source, bank[:, :288].reshape(4, 8, 1, 1152, 32))
            compare(mesh, visit, 36, inputs, dense, expected[:, 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", nargs="+", type=int, default=[18, 23, 41, 0, 47])
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        check(device, args.visits)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
