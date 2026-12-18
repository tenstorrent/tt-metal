# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare streamed masks and two groups of reusable local masks on WO."""

import argparse
import os
from pathlib import Path

import torch

from ..packing import output


def pack_masks(dense):
    tiles = dense.view(72, 24, 32, 32)
    masked = tiles.new_zeros(72, 24, 8, 32, 32)
    for lane in range(8):
        masked[:, :, lane, lane::8] = tiles[:, :, lane::8]
    assert torch.equal(masked.sum(2), tiles)
    return masked.view(72, 24 * 8 * 32, 32)


def split_input(value, rows):
    high = value.bfloat16()
    low = (value - high.float()).bfloat16()
    if rows == 1:
        wave = torch.cat((high[:16], low[:16]))[None]
    else:
        wave = torch.stack((high, high.roll(7, 0), low, low.roll(7, 0)))
    # Each contraction tile is followed by the corresponding tiles from the other rows.
    return wave.view(rows, 32, 24, 32).permute(2, 0, 1, 3).contiguous().view(24 * rows, 32, 32)


def combine(tensor, rows):
    if rows == 1:
        return tensor[:, 0, :16] + tensor[:, 0, 16:]
    return tensor[:, :2] + tensor[:, 2:]


def program(x, w, out, rows, single, local, quad):
    import ttnn

    from ..layer import buffer, kernel, workers

    coords, cores = workers(72)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    compute.enable_trisc2_rvv = True
    flags = [
        ("INK_WO_ROWS", str(rows)),
        ("INK_WO_SINGLE", str(int(single))),
        ("INK_WO_LOCAL", str(int(local))),
        ("INK_WO_QUAD", str(int(quad))),
    ]
    file = "../controller/local.cpp"
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                file,
                cores,
                [w],
                ttnn.ReaderConfigDescriptor(),
                [(c, [i, w.buffer_address()]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(
                file,
                cores,
                [x, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [i, x.buffer_address(), out.buffer_address()]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(file, cores, [], compute, defines=flags),
        ],
        cbs=[buffer(cores, i, ttnn.bfloat16, pages) for i, pages in ((0, rows * 24), (1, 16), (2, 16))]
        + [buffer(cores, 16, ttnn.float32, rows)],
        semaphores=[],
    )


def measure(mesh, visit, params, data):
    import ttnn

    from ..decoder.weights import put
    from ..platform_probe import traced_us

    values = (data["context"].flatten(1) * data["gate"]).chunk(4, dim=1)
    dense = [output(params, r) for r in range(4)]
    assert all(torch.equal(v.bfloat16().float(), v) for v in dense)
    base = put(mesh, [v.bfloat16() for v in dense], tile=True)
    full = put(mesh, [pack_masks(v.bfloat16()) for v in dense], tile=True)
    errors = []
    for rows in (1, 4):
        packed = [split_input(value, rows) for value in values]
        x = put(mesh, packed, tile=True)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([72 * rows, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        expected = []
        target = []
        for value, src, w in zip(values, packed, dense, strict=True):
            terms = src.view(24, rows, 32, 32).permute(1, 2, 0, 3).reshape(rows, 32, 768)
            expected.append(torch.einsum("rmk,nkc->nrmc", terms.double(), w.double()))
            fp32 = value[:16] if rows == 1 else torch.stack((value, value.roll(7, 0)))
            target.append(torch.einsum("...k,nkc->n...c", fp32.double(), w.double()))
        golden, merged = torch.cat(expected), torch.cat(target)

        def read():
            return torch.cat([ttnn.to_torch(t).view(72, rows, 32, 32).clone() for t in ttnn.get_device_tensors(out)])

        reference = {}
        for tag in ("ordinary", "expanded", "local", "expanded4", "local4"):
            quad = tag.endswith("4")
            if rows == 4 and quad:
                continue
            local = tag.startswith("local")
            weights = full if tag.startswith("expanded") else base
            desc = program(x, weights, out, rows, tag == "ordinary", local, quad)

            def launch():
                ttnn.generic_op([x, weights, out], desc)

            print("launch WO", visit, rows, tag, flush=True)
            launch()
            initial = read()
            us = traced_us(mesh, launch, repeats=12)
            actual = read()
            torch.testing.assert_close(initial, actual, atol=0, rtol=0)
            error = float((actual.double() - golden).norm() / golden.norm())
            final = float((combine(actual, rows).double() - merged).norm() / merged.norm())
            print("WO", visit, rows, tag, "us", round(us, 3), "term", error, "merged", final, flush=True)
            errors.append((tag, error))
            if local:
                torch.testing.assert_close(actual, reference[quad], atol=0, rtol=0)
                print("WO exact", visit, rows, tag, actual.numel(), flush=True)
            elif tag.startswith("expanded"):
                reference[quad] = actual
    return errors


def main():
    import ttnn

    from ...reference.weights import Checkpoint
    from ...serving.launch import CHECKPOINT
    from ..roofline import VISITS

    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    args = parser.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        errors = []
        for visit in args.visits:
            params = ckpt.layer(VISITS[visit], experts=None)
            data = torch.load(golden / f"layer_{visit:02}.pt", weights_only=True, map_location="cpu", mmap=True)
            errors.extend(measure(mesh, visit, params, data))
        assert all(e < (1e-3 if tag == "ordinary" else 4e-6) for tag, e in errors)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
