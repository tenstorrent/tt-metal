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
from ..decoder.variants import VARIANTS, schedule
from ..decoder.weights import load, put
from ..fabric import Fabric
from ..packing import projection
from ..platform_probe import traced_us
from ..roofline import VISITS
from ..wide.output import project
from ..wide.probe import check as wide
from .planes import configure_layer


def check_wo(mesh, params, golden, visit, rows, weights):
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
    us = traced_us(mesh, lambda: project(mesh, x, weights["o"], out, low=correction, planes=planes), repeats=8)
    errors = []
    shards = params["attn.wo_ud.weight"].chunk(4, dim=1)
    for shard, value, dev in zip(shards, values, ttnn.get_device_tensors(out), strict=True):
        actual = ttnn.to_torch(dev).view(-1, 32, 2304)
        torch.testing.assert_close(actual, actual[:1].expand_as(actual), atol=0, rtol=0)
        ref = value.double() @ shard.double().T
        errors.append(float((actual[0] - ref).norm() / ref.norm()))
    print("WO", visit, rows, planes, round(us, 2), "relative", errors, flush=True)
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
        baseline = check_wo(mesh, params, golden, visit, args.rows, w)
        configure_layer(mesh, ckpt, index, w, args.planes)
        candidate = check_wo(mesh, params, golden, visit, args.rows, w)
        assert candidate < baseline
        for mlp in (False, True):
            wide(mesh, ckpt, w, visit, args.rows, mlp, False, (*args.variant, "INK_WIDE_PIPE"), [], False)
        samples = []
        for fabric in fabrics:
            flags = schedule(args.variant, fabric.valid_rows)
            samples.append(narrow(fabric, w, golden, visit, flags))
        for first, many in zip(*samples, strict=True):
            torch.testing.assert_close(first[0], many[0], atol=0, rtol=0)
        print("dense identical", visit, args.planes, "QKV", args.qkv_planes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--planes", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--qkv-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--rows", type=int, choices=(128, 512, 2048), default=128)
    parser.add_argument("--visits", type=int, nargs="+", default=[18, 23, 0, 47])
    parser.add_argument("--variant", choices=VARIANTS, nargs="+", required=True)
    opts = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        check(device, opts)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
