# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate all 52 layers by replacing each residual with its CPU golden.

Use the same persistent KV and Mamba states through the entire token sequence.
This test includes the TP reduction and does not change the serving kernels.
"""

import argparse
import json
from pathlib import Path

import torch

import ttnn

from .collective import Collective
from .layer import check
from .model import Model


def measure(actual, target):
    actual = actual.float().flatten()
    target = target.float().flatten()
    return dict(
        pcc=float(torch.corrcoef(torch.stack((actual, target)))[0, 1]),
        gain=float(actual.dot(target) / target.dot(target)),
        rel=float((actual - target).norm() / target.norm()),
        maximum=float((actual - target).abs().max()),
    )


def verify(m, data, mode):
    mesh = m.mesh
    golden = data["hidden"]
    tokens = data["tokens"].flatten()
    expanded = mode in ("page256", "page512", "page1024")
    rows = int(mode[4:]) if expanded else 128
    assert golden.shape == (53, rows, 2688)
    assert tokens.numel() == rows
    dtype = torch.float32 if m.residual_dtype == ttnn.float32 else torch.bfloat16
    result = torch.empty_like(golden[1:])
    start = 0
    width = rows if expanded or mode == "prompt" else 1

    def observe(index, tensor):
        shards = [ttnn.to_torch(d).view(-1, 2688)[:width].float() for d in ttnn.get_device_tensors(tensor)]
        for shard in shards[1:]:
            torch.testing.assert_close(shard, shards[0], atol=0, rtol=0)
        result[index, start : start + width] = shards[0]
        # Preserve the configured residual type at the boundary. The golden
        # replacement has its own storage and never becomes a kernel output.
        value = torch.zeros((max(width, 32), 2688), dtype=dtype)
        value[:width] = golden[index + 1, start : start + width]
        host = ttnn.from_torch(
            value, dtype=m.residual_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        ttnn.copy_host_to_device_tensor(host, tensor)

    m._table(torch.arange(5, 5 + rows // 128, dtype=torch.int32).view(1, -1))
    if expanded or mode == "prompt":
        (page,) = [
            g for g in (m.prompt.wide, m.prompt.bulk, *m.prompt.intermediate) if g is not None and g.length == rows
        ]
        page.inputs(tokens, 0, 0)
        page.forward(False, observe)
    else:
        m.rings[1] = Collective(mesh, 1, m.ring_pool)
        assert mode == "decode" and rows == 128
        for start in range(128):
            m._inputs(tokens[start : start + 1], torch.tensor([start]), [0])
            m._forward(1, observe, head=False)
            if start % 8 == 7:
                print("recurrent goldens", start + 1, flush=True)
    errors = []
    for index, layer in enumerate(m.layers):
        actual = result[index]
        ref = golden[index + 1]
        part = actual - golden[index].to(dtype).float()
        branch = ref - golden[index]
        print(
            json.dumps(
                dict(
                    **({"bulk": rows} if expanded else {}),
                    mode=mode,
                    layer=index,
                    kind=layer["mode"],
                    residual=measure(actual, ref),
                    branch=measure(part, branch),
                )
            ),
            flush=True,
        )
        for name, y, target in (("residual", actual, ref), ("branch", part, branch)):
            try:
                check(y, target)
            except AssertionError:
                errors.append((mode, index, name))
    return errors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["prompt", "decode"], choices=["prompt", "decode"])
    p.add_argument("--bulk-goldens", type=Path, help="Full 1024-row agent trajectory from reference.trajectory_layers")
    args = p.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
        model = Model(device, 16, 1048576)
        try:
            model.allocate_cache(8208, 128)
            failures = []
            for name in args.modes:
                failures.extend(verify(model, data, name))
            if args.bulk_goldens:
                root = args.bulk_goldens
                agent = torch.load("/tmp/cascade-reference/agent.pt", weights_only=True, mmap=True)

                def load(name):
                    return torch.load(root / f"{name}.pt", weights_only=True, mmap=True)

                torch.testing.assert_close(load("verified"), agent["logits"], rtol=0, atol=0)
                hidden = torch.stack([load(i) for i in range(-1, 52)])
                assert hidden.shape == (53, 1024, 2688) and hidden.dtype == torch.float32
                for size in (256, 512, 1024):
                    sample = dict(hidden=hidden[:, :size], tokens=agent["tokens"][:size])
                    failures.extend(verify(model, sample, f"page{size}"))
            assert not failures, failures
        finally:
            model.close()
    finally:
        ttnn.close_mesh_device(device)
