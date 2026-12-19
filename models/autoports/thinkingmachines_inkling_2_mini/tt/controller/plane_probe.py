# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise WO and controller precision on the same prefill and decode checkpoints."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.planes import expand_projection
from ..decoder.probe import check as narrow
from ..decoder.variants import VARIANTS, schedule, worker_l1_bytes
from ..decoder.weights import load, put
from ..fabric import Fabric
from ..packing import projection
from ..platform_probe import traced_us
from ..roofline import VISITS
from ..wide.output import MASK_MODES, project
from ..wide.probe import check as wide
from .planes import configure_layer


def narrow_wo(mesh, weights, values, *, block=False, half=False):
    from .local_probe import program, split_input

    if half:
        from .fold_probe import half_input

        x = put(mesh, [half_input(v) for v in values], tile=True)
    else:
        x = put(mesh, [split_input(v, 1) for v in values], tile=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([72, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    desc = program(x, weights, out, 1, 24, False, True, True, decoder=True, block=block, half=half)
    ttnn.generic_op([x, weights, out], desc)
    results = []
    for dev in ttnn.get_device_tensors(out):
        pair = ttnn.to_torch(dev).transpose(0, 1).reshape(32, 2304)
        if half:
            results.append(pair[:16] * 2**-27 + pair[16:] * 2**-34)
        else:
            results.append(pair[:16] + pair[16:])
    return results


def check_mlp(mesh, weights, golden, visit, variant, full):
    from ..stripe.program import probe_descriptor

    def read(index):
        return torch.load(golden / f"layer_{index:02}.pt", map_location="cpu", weights_only=True)

    data, prior = read(visit), read(17 if visit < 30 else 29)
    current = list(data["blocks"].unbind(1))
    if VISITS[visit] % 6 == 0:
        current.append(data["input"])
    current.append(data["residual"])
    states = put(mesh, torch.cat([v[:16] for v in (*current, prior["blocks"][:, -1], prior["output"])]))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([32, 2304]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    params, weight = weights["message"], weights["controllers"]
    desc = probe_descriptor(
        mesh, states, params, weight, out, 1, len(current), True, True, 16, variant=variant, paired_local=True
    )
    ttnn.generic_op([states, params, weight, out], desc)
    for rank, dev in enumerate(ttnn.get_device_tensors(out)):
        expected = torch.cat([ttnn.to_torch(ttnn.get_device_tensors(t)[rank])[:16] for t in full])
        torch.testing.assert_close(ttnn.to_torch(dev), expected, atol=0, rtol=0)
    print("MLP narrow equals wide", visit, flush=True)


def check_wo(mesh, params, golden, visit, rows, weights, *, local=False, variant=()):
    """Measure only the projection from corrected attention outputs."""
    saved = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
    values = (saved["context"].flatten(1) * saved["gate"]).chunk(4, dim=1)
    high = [v.bfloat16() for v in values]
    low = [(v - h.float()).bfloat16() for v, h in zip(values, high, strict=True)]
    x = put(mesh, [v.repeat(rows // 32, 1) for v in high], tile=True)
    correction = put(mesh, [v.repeat(rows // 32, 1) for v in low], tile=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, 2304]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    planes = weights.get("wo_planes", 1)
    us = traced_us(
        mesh,
        lambda: project(mesh, x, weights["o"], out, low=correction, planes=planes, local=local, variant=variant),
        repeats=8,
    )
    errors = []
    shards = params["attn.wo_ud.weight"].chunk(4, dim=1)
    block = bool(set(variant).intersection(MASK_MODES))
    narrow_rows = narrow_wo(mesh, weights["o"], values, block=block) if local else []
    for rank, (shard, value, dev) in enumerate(zip(shards, values, ttnn.get_device_tensors(out), strict=True)):
        actual = ttnn.to_torch(dev).view(-1, 32, 2304)
        torch.testing.assert_close(actual, actual[:1].expand_as(actual), atol=0, rtol=0)
        if local:
            torch.testing.assert_close(actual[0, :16], narrow_rows[rank], atol=0, rtol=0)
        ref = value.double() @ shard.double().T
        errors.append(float((actual[0] - ref).norm() / ref.norm()))
    print("WO", visit, rows, "local4" if local else planes, round(us, 2), "relative", errors, flush=True)
    assert max(errors) < 0.01
    return max(errors)


def check(mesh, args):
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    fabrics = [Fabric(mesh, batch) for batch in (1, 16)]
    for visit in args.visits:
        print("loading", visit, flush=True)
        index = VISITS[visit]
        params = ckpt.layer(index, experts=None)
        w = load(mesh, ckpt, index, scaled="INK_MOE_OUTER" in args.variant, paired="INK_LOW_REL" in args.variant)
        if args.qkv_planes > 1:
            qkv = [expand_projection(projection(params, rank), args.qkv_planes) for rank in range(4)]
            w["qkv"] = put(mesh, qkv, tile=True)
            w["qkv_planes"] = args.qkv_planes
            w["deep_qkv"] = index
        if args.route_planes > 1:
            from ..moe.planes import expand

            w["router"] = put(mesh, expand(params["mlp.gate.weight"], args.route_planes), tile=True)
            w["route_planes"] = args.route_planes
        baseline = check_wo(mesh, params, golden, visit, args.rows, w)
        configure_layer(mesh, ckpt, index, w, args.planes)
        candidate = check_wo(
            mesh, params, golden, visit, args.rows, w, local="INK_LOCAL_WO" in args.variant, variant=args.variant
        )
        assert candidate < baseline
        for mlp in (False, True):
            flags = schedule(args.variant, 16)
            result = wide(mesh, ckpt, w, visit, args.rows, mlp, False, (*flags, "INK_WIDE_PIPE"), [], False)
            if mlp and 18 <= visit < 42 and "INK_LOCAL_CTRL" in flags:
                check_mlp(mesh, w, golden, visit, flags, result)
        samples = []
        for fabric in fabrics:
            flags = schedule(args.variant, fabric.valid_rows)
            samples.append(narrow(fabric, w, golden, visit, flags))
        for first, many in zip(*samples, strict=True):
            torch.testing.assert_close(first[0], many[0], atol=0, rtol=0)
        print("dense identical", visit, args.planes, "QKV", args.qkv_planes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--planes", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--route-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--qkv-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--rows", type=int, choices=(128, 512, 2048), default=128)
    parser.add_argument("--visits", type=int, nargs="+", default=[18, 23, 0, 47])
    parser.add_argument("--variant", choices=VARIANTS, nargs="+", required=True)
    opts = parser.parse_args()
    if (opts.planes == 1) != ("INK_LOCAL_WO" in opts.variant):
        parser.error("Use --planes 1 for local WO masks")
    if "INK_LOCAL_CTRL" in opts.variant and "INK_MOE_LOW_X" not in opts.variant:
        parser.error("Local MLP equality needs the corrected output term")
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=worker_l1_bytes(opts.variant),
        trace_region_size=33554432,
    )
    try:
        check(device, opts)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
