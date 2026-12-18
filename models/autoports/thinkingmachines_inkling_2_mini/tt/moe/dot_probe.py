# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure gain error and orthogonal residual of the isolated W13 and W2 dot products."""

import argparse
import os
from pathlib import Path

import torch

from ...reference.weights import Checkpoint
from ..packing import column_tiles
from ..roofline import VISITS
from .precision import expert_weights
from .probe import upload


def matrices(ckpt, root, visit):
    saved = torch.load(root / f"layer_{visit:02d}.pt", weights_only=True)
    prefix = f"layers.{VISITS[visit]}.mlp.experts."
    ids = saved["router_ids"][0]
    pair = expert_weights(ckpt, prefix + "w13_weight", ids[:4].tolist())
    w13 = torch.stack([pair[int(e)][0] for e in ids[:4]])
    yield "W13", saved["mlp_input"][:16].expand(4, -1, -1).contiguous(), w13

    # Each rank keeps its 288 channels of all eight selected experts,
    # in the decoder's K order. Row zero is the actual routed down dot.
    # The remaining rows provide activation samples for the same matrix.
    selection, order = ids.sort()
    down = expert_weights(ckpt, prefix + "w2_weight", selection.tolist())
    w2 = torch.cat([down[int(e)][0].view(2304, 4, 288) for e in selection], dim=2).transpose(0, 1).contiguous()
    act = saved["activation"]
    n = len(act)
    scale = torch.stack([down[int(e)][1] for e in selection])
    y = act[:, order] * saved["router_weights"][:n, order, None] * scale[None, :, None]
    y = y.view(n, 8, 4, 288).permute(2, 0, 1, 3).reshape(4, n, 2304)
    yield "W2", y, w2


def projection(tensors, groups, mask_low, left, sparse):
    import ttnn

    from ..fabric import fp32_compute_config
    from ..layer import buffer, kernel, workers

    coords, cores = workers(72)
    cfg = fp32_compute_config(
        math_fidelity=ttnn.MathFidelity.HiFi2 if left else ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        unpack_to_dest_fp32=(49,),
    )
    cfg.enable_trisc2_rvv = True
    addresses = [x.buffer_address() for x in tensors]
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../moe/dot_io.cpp",
                cores,
                tensors,
                ttnn.WriterConfigDescriptor(),
                [(c, [*addresses, i]) for i, c in enumerate(coords)],
            ),
            kernel(
                "../moe/dot_compute.cpp",
                cores,
                [],
                cfg,
                [(c, [groups]) for c in coords],
                [("INK_MOE_PLANES", "8")]
                + ([("INK_MOE_MASK_LOW", "1")] if mask_low else [])
                + ([("INK_DOT_LEFT", "1")] if left else [])
                + ([("INK_MOE_" + s, "1") for s in ("WEIGHT_MASK", "CACHE", "AHEAD", "MASK_BATCH")] if sparse else [])
                + ([("INK_DOT_STRIDED", "1")] if sparse == "strided" else []),
            ),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 72),
            buffer(cores, 1, ttnn.bfloat16, 72),
            buffer(cores, 60, ttnn.bfloat16, 24),
            buffer(cores, 16, ttnn.float32, 1),
            buffer(cores, 49, ttnn.float32, 1),
        ],
        semaphores=[],
    )


def errors(y, ref):
    delta = y.double() - ref
    norm = ref.square().sum()
    bias = (delta * ref).sum() / norm
    orth = ((delta - bias * ref).square().sum() / norm).sqrt()
    error = (delta.square().sum() / norm).sqrt()
    return tuple(float(v * 1e6) for v in (error, bias, orth))


def describe(y, ref):
    return "/".join(f"{v:.5g}" for v in errors(y, ref))


def check(mesh, x, w, groups, mask_low, left, sparse, baseline):
    import ttnn

    from ..platform_probe import traced_us

    n = x.shape[1]
    assert 0 < n <= 16 and w.shape == (4, 2304, 2304)
    hi = x.bfloat16()
    lo = (x - hi.float()).bfloat16()
    packed = torch.zeros(4, 32, 2304, dtype=torch.bfloat16)
    packed[:, :n] = hi
    packed[:, 16 : 16 + n] = lo
    weight = w.double().transpose(-1, -2)
    high = hi.double() @ weight
    low = lo.double() @ weight
    target = x.double() @ weight
    ref = high + low
    print("representation ppm", describe(ref, target), flush=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([72, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    tiles = torch.cat([column_tiles(rank) for rank in w])
    if left:
        assert mask_low and not torch.count_nonzero(w.view(torch.int16) & 1)
        if sparse != "strided":
            packed = packed.view(4, 32, 72, 32).permute(0, 2, 3, 1).reshape(4, 2304, 32).contiguous()
        tiles = tiles.view(-1, 32, 32).transpose(1, 2).contiguous().view_as(tiles)
    tensors = [upload(mesh, packed, shard=True), upload(mesh, tiles, shard=True), out]
    for count in groups:
        desc = projection(tensors, count, mask_low, left, sparse)
        us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc), repeats=8)
        values = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
        if left:
            values = values.transpose(2, 3)
        result = values.transpose(1, 2).reshape(4, 32, 2304)
        a, b = result[:, :n], result[:, 16 : 16 + n]
        total = a + b
        print(
            "groups",
            count,
            "us",
            round(us, 2),
            "high",
            describe(a, high),
            "low",
            describe(b, low),
            "both",
            describe(total, ref),
            "fp32",
            describe(total, target),
            "row0",
            describe(total[:, 0], ref[:, 0]),
            flush=True,
        )
        print("mean/RMS ppm", float((total.double() - ref).mean() / ref.square().mean().sqrt() * 1e6), flush=True)
        if sparse:
            assert torch.equal(result.view(torch.int32), baseline[count].view(torch.int32))
        else:
            baseline[count] = result
        assert torch.isfinite(result).all() and errors(total, ref)[0] < 100
        assert not torch.count_nonzero(result[:, n:16]) and not torch.count_nonzero(result[:, 16 + n :])


def main():
    import ttnn

    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument(
        "--groups",
        nargs="+",
        type=int,
        choices=(1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72),
        default=[1, 2, 3, 4, 8, 12, 24, 72],
    )
    ap.add_argument("--mask-low", action="store_true")
    ap.add_argument(
        "--left",
        action="store_true",
        help="Compare each fully masked HiFi4 product with HiFi2 on W-transpose times X-transpose",
    )
    ap.add_argument("--sparse", action="store_true", help="Compare sparse RHS masks and a fused tile transpose")
    args = ap.parse_args()
    if args.sparse and not args.mask_low:
        ap.error("--sparse requires --mask-low")
    if args.left and not args.mask_low:
        ap.error("--left requires --mask-low")
    torch.set_num_threads(2)
    root = Path(os.environ["TT_METAL_HOME"])
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), worker_l1_size=1368 * 1024, l1_small_size=24576, trace_region_size=33554432
    )
    try:
        print("Errors in ppm, relative RMS / gain bias / orthogonal RMS", flush=True)
        for visit in args.visits:
            for name, x, w in matrices(ckpt, golden, visit):
                print("visit", visit, "matrix", name, flush=True)
                for left in (False, True) if args.left else (False,):
                    baseline = {}
                    mode = "left" if left else "right"
                    options = [""]
                    if args.sparse:
                        options.append("sparse")
                        if left:
                            options.append("strided")
                    for sparse in options:
                        print("orientation", mode + sparse, flush=True)
                        check(mesh, x, w, args.groups, args.mask_low, left, sparse, baseline)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
