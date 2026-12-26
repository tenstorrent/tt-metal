# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare active expert TP partial sums and residuals to layer-streamed goldens."""

import argparse

import torch

import ttnn

from . import moe
from .layer import Weights, check, run, upload


def exercise(mesh, batch, index, pos, union):
    hidden = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"]
    x, y = hidden[index : index + 2, pos : pos + batch]
    weights = Weights()
    gamma, w = weights.layer(index)
    print("packing", index)
    gate, *aux = moe.prepare(mesh, w, index=index)
    gamma = upload(mesh, gamma.expand(32, -1))
    inp = upload(mesh, torch.nn.functional.pad(x, (0, 0, 0, 32 - batch)))
    out = upload(mesh, torch.zeros(4, 32, 2688), True)
    print("Launching MoE")
    run(mesh, batch, "MOE", 4, inp, gamma, gate, None, out, aux=aux, extra_cbs=moe.cbs(), route_union=union)
    result = sum(ttnn.to_torch(t).view(32, -1)[:batch].float() for t in ttnn.get_device_tensors(out))
    print(result[0, :8], (y - x)[0, :8])
    check(x + result, y)
    check(result, y - x)
    if union:
        multi = torch.stack([ttnn.to_torch(t).view(32, -1)[:batch].clone() for t in ttnn.get_device_tensors(out)])
        solo = []
        for row in x:
            token = upload(mesh, torch.nn.functional.pad(row[None], (0, 0, 0, 31)))
            run(mesh, 1, "MOE", 4, token, gamma, gate, None, out, aux=aux, extra_cbs=moe.cbs())
            solo.append(torch.stack([ttnn.to_torch(t).view(32, -1)[0].clone() for t in ttnn.get_device_tensors(out)]))
        solo = torch.stack(solo, dim=1)
        diff = (multi.float() - solo.float()).abs()
        print("different partials", int(diff.ne(0).sum()), "/", diff.numel(), "max", float(diff.max()), flush=True)
        torch.testing.assert_close(multi, solo, rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--pos", type=int, default=0)
    parser.add_argument("--union", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        exercise(dev, args.batch, args.layer, args.pos, args.union)
    finally:
        ttnn.close_mesh_device(dev)
