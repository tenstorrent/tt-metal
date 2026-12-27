# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check paired dense decode on short, teacher-forced streams at every selected width."""

import argparse
import os
from unittest.mock import patch

import torch

import ttnn

from . import attention, fold
from .collective import Collective, CollectivePool
from .layer import Weights, check, run, upload
from .model import host_tensor, load_layer
from .projection_planes import clipped_planes, decode_pairs
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards
from .test_wide_schedule import cache, metadata


def capture(layer):
    if layer["mode"] == "MAMBA":
        return tuple(part.reshape(4, 17, -1)[:, 1].clone() for part in cache(layer))
    return tuple(
        torch.stack([ttnn.to_torch(t).reshape(16, 128, 128)[0, :8] for t in ttnn.get_device_tensors(kv)])
        for kv in layer["aux"]
    )


def probe(mesh, pool, weights, data, index, batches):
    attn = index in (5, 12, 19, 26, 33, 42)
    layer = load_layer(mesh, weights, index, "*" if attn else "M", 16)
    assert "prompt_down" in layer
    extra = {}
    if attn:
        layer["aux"] = attention.prepare(mesh, 16, 128, split_key=True, split_value=True, index=index)
        table = torch.zeros(16, 8192, dtype=torch.int32)
        table[:, 0] = torch.arange(16)
        extra["pages"] = ttnn.to_device(host_tensor(mesh, table), mesh)
    if index == 0:
        raw = weights["backbone.embeddings.weight"]
        extra["embeddings"] = []
        for part in raw.chunk(8):
            extra["embeddings"].append(ttnn.to_device(host_tensor(mesh, part.reshape(-1, 32).clone()), mesh))
            ttnn.synchronize_device(mesh)
        extra["folded"] = fold.upload_tables(mesh, weights.path)
        assert torch.equal(raw[data["tokens"][:8].long()].float(), data["hidden"][0, :8])

    x = data["hidden"][index]
    truth = data["hidden"][index + 1, :8]
    target = truth - x[:8]
    y = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
    controls = {}
    for batch in batches:
        ring = Collective(mesh, batch, pool)
        steps = []
        next_pos = torch.zeros(batch, dtype=torch.int32)
        for pos in range(8):
            rows = torch.arange(batch) * 7 + pos
            labels = torch.full((16, 2), -1, dtype=torch.int32)
            labels[:batch, 0] = torch.arange(batch)
            labels[:batch, 1] = next_pos
            if pos in (3, 5):
                labels[1:batch:pos] = -1
            next_pos += (labels[:batch, 0] >= 0).int()
            step = dict(metadata=metadata(mesh, labels), site=pos % 2)
            if index == 0:
                ids = torch.zeros(32, dtype=torch.int32)
                ids[:batch] = data["tokens"][rows].int()
                step.update(x=extra["embeddings"][0], ids=metadata(mesh, ids))
            else:
                values = torch.zeros(32, 2688)
                values[:batch] = x[rows]
                step["x"] = upload(mesh, values, dtype=ttnn.float32)
            steps.append(step)

        def launch(pos):
            run(mesh, batch, output=y, collective=ring, **extra, **steps[pos], **layer)

        def pair():
            launch(6)
            launch(7)

        choices = (0, 2) if attn or not index else (0, 1, 2, 3)
        for mask in choices:
            with patch.dict(
                os.environ,
                CASCADE_DECODE_UP=str(index) if mask & 1 else "",
                CASCADE_DECODE_DOWN=str(index) if mask & 2 else "",
            ):
                assert decode_pairs(index, folded=index == 0) == (bool(mask & 1), bool(mask & 2))
                print(f"layer={index} batch={batch} mask={mask}", flush=True)
                outputs = []
                for pos in range(8):
                    launch(pos)
                    actual = shards(y)[:, :batch].clone()
                    torch.testing.assert_close(actual, actual[:1].expand_as(actual), atol=0, rtol=0)
                    outputs.append(actual[0, 0])
                got = torch.stack(outputs)
                check(got, truth)
                check(got - x[:8], target)
                observed = (got, *capture(layer))
                if batch == 1:
                    controls[mask] = observed
                else:
                    for a, b in zip(observed, controls[mask], strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                if mask & 2:
                    # The output projection is downstream of all writes.
                    for a, b in zip(observed[1:], controls[mask & 1][1:], strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                benchmark(mesh, pair, "decode x2", batch)


def exercise(mesh, args):
    data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    weights = Weights()
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    for i in args.layers:
        probe(mesh, pool, weights, data, i, args.batch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", nargs="+", type=int, default=[0, 2, 4, 5])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 6, 8, 16])
    args = p.parse_args()
    assert args.batch[0] == 1 and clipped_planes()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        exercise(dev, args)
    finally:
        ttnn.close_mesh_device(dev)
