# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Capture B1 expert states before each normal PACK release for projection debugging."""

import argparse
import os
from pathlib import Path

import torch

from ...reference.weights import Checkpoint
from ..roofline import VISITS
from .dot_probe import describe, errors
from .planes import expand
from .probe import program, upload, validate_grid
from .scaled import factor_tile


def inspect(data, saved, factors, packed, grouped):
    # The non-pushed workers follow ascending expert order in all modes.
    ids, order = saved["router_ids"][0].sort()
    words = data[:, 72].reshape(4, 2, 16, 2, 16).transpose(2, 3).reshape(4, 64, 16)
    # Reference.moe uses topk(sorted=False). Validate the raw device
    # order against descending biased scores, then apply that same
    # independent permutation to the IDs and scales as a pair.
    expected = (saved["scores"][0] + packed[0][1][:, 0].flatten()).topk(8).indices
    observed = words[:, 16, :8].view(torch.int32).long()
    assert torch.equal(observed, expected.expand_as(observed)), (observed, expected)
    indices = expected.argsort()[order.argsort()]
    words[:, 16] = words[:, 16].reshape(4, 2, 8)[:, :, indices].reshape(4, 16)
    assert torch.equal(words[:, 16, :8].view(torch.int32).long(), saved["router_ids"][0].expand(4, -1))
    torch.testing.assert_close(words[:, 16, 8:], saved["router_weights"][0].expand(4, -1), atol=0.005, rtol=0)
    scale = words[0, 16, 8:][order]

    def rank(t):
        return t[order].view(8, 4, 288).transpose(0, 1).contiguous()

    route = scale[None, :, None].expand(4, 8, 288).double()
    expected = rank(saved["activation"][0]) * route * factors[ids, 1][None, :, None]
    up = rank(saved["w13"][0, :, 1::2].contiguous()).double()
    row = data.view(4, -1, 72, 32, 32).transpose(2, 3).reshape(4, -1, 32, 8, 288)
    high, low = row[:, 2, 0], row[:, 2, 16]
    activation = high + low
    payload = high.bfloat16().float() + low.bfloat16().float()
    print(
        "up",
        describe(row[:, 3, 0], up),
        "route",
        describe(row[:, 4, 0], route),
        "weighted",
        describe(activation, expected),
        flush=True,
    )
    checks = [errors(row[:, 3, 0], up)[0], errors(row[:, 4, 0], route)[0]]
    terms = []
    for rank_id, weights in enumerate(packed):
        b = weights[3].view(128, 72, 288, 32)[ids].double()
        terms.append(torch.einsum("ek,eckn->ecn", payload[rank_id].double(), b).flatten(1))
    dots = torch.stack(terms)
    if grouped:
        partials = row[:, 6::2, 0] + row[:, 6::2, 16]
        local = row[:, 7::2, 0] + row[:, 7::2, 16]
        for i in range(7):
            checks.extend(
                [
                    errors(local[:, i].flatten(1), dots[:, i])[0],
                    errors(partials[:, i].flatten(1), dots[:, : i + 1].sum(1))[0],
                ]
            )
            print(
                "W2",
                i,
                "current",
                describe(local[:, i].flatten(1), dots[:, i]),
                "sum",
                describe(partials[:, i].flatten(1), dots[:, : i + 1].sum(1)),
                flush=True,
            )
    result = row[:, 0, 0].flatten(1)
    ref = saved["moe"][0].double()
    print("down", describe(result, dots.sum(1)), "output", describe(result.double().sum(0), ref), flush=True)
    checks.extend(
        [errors(activation, expected)[0], errors(result, dots.sum(1))[0], errors(result.double().sum(0), ref)[0]]
    )
    assert torch.isfinite(torch.tensor(checks)).all(), checks
    return max(checks)


def main():
    import ttnn

    from .precision_probe import scaled_pack

    ap = argparse.ArgumentParser()
    ap.add_argument("--visit", type=int, default=0)
    ap.add_argument("--sums", nargs="+", type=int, choices=range(4), default=[0, 1, 2, 3])
    args = ap.parse_args()
    torch.set_num_threads(2)
    root = Path(os.environ["TT_METAL_HOME"])
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    saved = torch.load(golden / f"layer_{args.visit:02d}.pt", weights_only=True)
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), worker_l1_size=1368 * 1024, l1_small_size=24576)
    results = {}
    try:
        validate_grid(mesh, root)
        packed, factors = scaled_pack(ckpt, VISITS[args.visit])
        router, bias = packed[0][:2]
        weights = [upload(mesh, expand(router.transpose(-1, -2).reshape(128, 2304), 8)), upload(mesh, bias)]
        for column in (2, 3):
            weights.append(upload(mesh, torch.cat([p[column] for p in packed]), shard=True))
        weights.append(upload(mesh, factor_tile(factors)))
        x = saved["mlp_input"][:16]
        high = x.bfloat16()
        inputs = upload(mesh, torch.cat((high, (x - high.float()).bfloat16())))
        for value in args.sums:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1440 if value in (1, 2) else 432, 32, 32]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            tensors = [inputs, *weights, out]
            print("expert sum", value, flush=True)
            desc = program(
                tensors,
                1,
                3,
                early=True,
                precision="XA",
                diagnostic=("NORM", "SITU"),
                planes=8,
                route_sum=True,
                expert_sum=value,
                capture=True,
            )
            ttnn.generic_op(tensors, desc)
            data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
            results[value] = inspect(data, saved, factors, packed, value in (1, 2))
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    assert all(v < 100 for v in results.values()), results


if __name__ == "__main__":
    main()
