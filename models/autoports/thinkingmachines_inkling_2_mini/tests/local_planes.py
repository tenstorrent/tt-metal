# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stream eight K classes versus locally isolating the same terms in the same order."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import packing
from ..tt.layer import buffer, kernel, projection_probe, workers
from ..tt.platform_probe import traced_us
from ..tt.roofline import VISITS
from .projection import upload


def program(
    x,
    w,
    out,
    local,
    quarters,
    stationary=False,
    triple=False,
    *,
    eighths=False,
    half=False,
    two_phase=False,
    lane=False,
):
    coords, cores = workers(70)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if two_phase else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    compute.enable_trisc2_rvv = True
    file = "../../tests/local_planes.cpp"
    flags = [("INK_LOCAL_PLANES", "1")] if local else []
    if eighths:
        compute.dst_full_sync_en = True
        flags.append(("INK_SUM_EIGHTHS", "1"))
    if lane:
        if not eighths or stationary:
            raise ValueError("Need eight independently addressed accumulators")
        flags.append(("INK_SUM_LANES", "1"))
    if half:
        flags.append(("INK_LOCAL_HALF", "1"))
    if quarters:
        flags.append(("INK_SUM_QUARTERS", "1"))
    if stationary:
        flags.append(("INK_STATIONARY", "1"))
    if triple:
        flags.append(("INK_THREE_SLOTS", "1"))
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "reader.cpp" if local else file,
                cores,
                [w],
                ttnn.ReaderConfigDescriptor(),
                [(c, [w.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel(
                "writer.cpp",
                cores,
                [x, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [x.buffer_address(), out.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel(file, cores, [], compute, defines=flags),
        ],
        cbs=[
            buffer(cores, i, ttnn.bfloat16, pages)
            for i, pages in ((0, 72), (1, 72 if triple else 16), (2, 24 if triple else 16))
        ]
        + [buffer(cores, 16, ttnn.float32, 1)],
        semaphores=[],
    )


def measure(mesh, gold, ckpt, visit, quarters):
    data = torch.load(gold / f"layer_{visit:02}.pt", weights_only=True, map_location="cpu", mmap=True)
    layer = ckpt.layer(VISITS[visit], experts=None)
    w = torch.cat([packing.projection(layer, r) for r in range(4)])
    assert torch.equal(w, w.bfloat16().float())
    x = torch.stack([data[k + "_input"] for k in "qkv"]).bfloat16()
    select = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
    gold = x.double()[select].bmm(w.double())
    dense = w.bfloat16().reshape(280, 72, 32, 32)
    masked = dense.new_zeros(280, 72, 8, 32, 32)
    for lane in range(8):
        masked[:, :, lane, lane::8] = dense[:, :, lane::8]
    assert torch.equal(masked.sum(2), dense)
    inputs = upload(mesh, x)
    base = upload(mesh, w, True)
    expanded = upload(mesh, masked.view(280, 72 * 8 * 32, 32), True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def read():
        return torch.cat([ttnn.to_torch(t).float().clone() for t in ttnn.get_device_tensors(out)])

    ref = None
    for tag, weights, desc in (
        ("ordinary", base, projection_probe(inputs, base, out)),
        ("expanded", expanded, program(inputs, expanded, out, False, quarters)),
        ("local", base, program(inputs, base, out, True, quarters)),
        ("stationary", base, program(inputs, base, out, True, quarters, stationary=True)),
        ("three", base, program(inputs, base, out, True, quarters, triple=True)),
        ("both", base, program(inputs, base, out, True, quarters, stationary=True, triple=True)),
    ):

        def launch():
            ttnn.generic_op([inputs, weights, out], desc)

        print("launch", visit, tag, flush=True)
        launch()
        initial = read()
        us = traced_us(mesh, launch)
        actual = read()
        torch.testing.assert_close(initial, actual, atol=0, rtol=0)
        diff = actual.double() - gold
        err = diff.norm() / gold.norm()
        gain = (diff * gold).sum() / gold.square().sum()
        orthogonal = (diff - gain * gold).norm() / gold.norm()
        print("bias", visit, tag, "gain", float(gain), "orthogonal", float(orthogonal), flush=True)
        print("precision", visit, tag, "us", round(us, 3), "rel", float(err), flush=True)
        assert err < (1e-3 if tag == "ordinary" else 4e-6)
        if tag == "expanded":
            ref = actual
        elif tag in ("local", "stationary", "three", "both"):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            print("exact", visit, actual.numel(), tag, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true", help="Reproduce the original single accumulator")
    args = parser.parse_args()
    print("partials", 1 if args.single else 4, flush=True)
    torch.set_num_threads(4)
    ckpt = Checkpoint(CHECKPOINT)
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for visit in (0, 5, 18, 23, 47):
            measure(mesh, root, ckpt, visit, not args.single)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
