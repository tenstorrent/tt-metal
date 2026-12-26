# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check grouped Mamba scan and output projection against the independent programs."""

import argparse

import torch

import ttnn

from . import mamba, mamba_prefill, prompt_projection
from .collective import Collective, CollectivePool
from .layer import Weights, check, upload
from .model import host_tensor, load_layer
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards


def exercise(mesh, args):
    weights = Weights()
    gold = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    collective = Collective(mesh, 32, CollectivePool(mesh, prompt_pairs=True))
    sampler = Sampler(mesh)
    print(f"Prompt and sampler L1 {collective.pool.buf.buffer_address()} {sampler.recv.buffer_address()}", flush=True)
    embeds = []
    if 0 in args.layer:
        for part in weights["backbone.embeddings.weight"].chunk(8):
            embeds.append(ttnn.to_device(host_tensor(mesh, part.reshape(-1, 32).clone()), mesh))
            ttnn.synchronize_device(mesh)
    for idx in args.layer:
        layer = load_layer(mesh, weights, idx, "M", 4)
        _, params = weights.layer(idx)
        other = mamba.prepare(mesh, params, 4)
        for n in args.length:
            order = torch.cat([torch.arange(128).roll(g * 19) for g in range(n // 128)])
            y_type = ttnn.bfloat16 if args.bf16 else ttnn.float32
            embed = {}
            if idx == 0:
                ids = ttnn.to_device(host_tensor(mesh, gold["tokens"][order].reshape(-1, 32).int()), mesh)
                embed = dict(ids=ids, embeddings=embeds)
                x = embeds[0]
            else:
                x = upload(mesh, gold["hidden"][idx, order], dtype=y_type)
            z = upload(mesh, torch.zeros(4, n, 2592), True)
            mixed = upload(mesh, torch.zeros(4, n, 1024), True)
            ref = upload(mesh, torch.zeros(n, 2688), dtype=y_type)
            actual = upload(mesh, torch.zeros(n, 2688), dtype=y_type)
            prompt_projection.project(mesh, x, layer, z, **embed)

            def labels(slot, pos, valid, restore, save, rows):
                fields = torch.tensor([slot, pos, valid, restore, save, rows, int(valid < n)], dtype=torch.int32)
                host = torch.zeros(1, 32, dtype=torch.int32)
                host[0, : len(fields)] = fields
                return ttnn.from_torch(host, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

            def current():
                mamba_prefill.run(mesh, z, mixed, other, meta, n)
                prompt_projection.post(mesh, x, mixed, layer, ref, collective, **embed)

            def fused():
                prompt_projection.mamba_post(
                    mesh, x, z, layer, meta, actual, collective, split_norm=args.split_norm, **embed
                )

            def verify():
                observed = shards(actual)
                torch.testing.assert_close(observed, shards(ref), atol=0, rtol=0)
                for j in (2, 3):
                    for observed_slot, expected_slot in zip(
                        ttnn.get_device_tensors(layer["aux"][j]), ttnn.get_device_tensors(other[j]), strict=True
                    ):
                        torch.testing.assert_close(
                            ttnn.to_torch(observed_slot), ttnn.to_torch(expected_slot), atol=0, rtol=0
                        )
                return observed

            print(f"Test grouped SSD and post layer {idx} T{n} {y_type}", flush=True)
            meta = labels(0, 0, n, 0, 3, 128)
            current()
            fused()
            cold = verify()
            check(cold[0, :128], gold["hidden"][idx + 1])
            if args.benchmark:
                benchmark(mesh, current, f"split {idx}", n)
                benchmark(mesh, fused, f"joined {idx}", n)
                torch.testing.assert_close(verify(), cold, atol=0, rtol=0)
            for through in range(256, n, 128):
                meta = labels(0, 0, n, 0, 3, through)
                current()
                fused()
                torch.testing.assert_close(verify(), cold, atol=0, rtol=0)
                meta = labels(1, through, n, 3, 4, 0)
                current()
                fused()
                verify()
                print(f"Exact T{n} layer {idx} interior boundary {through}", flush=True)
            live_counts = (1, 33, 65, 95, 97, 127, 128) if n == 128 else (n,)
            for valid in live_counts:
                meta = labels(1, 128, valid, 3, 4, 0)
                current()
                fused()
                verify()
                print(f"Exact T{n} layer {idx} restore and save, live={valid}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", nargs="+", type=int, choices=(128, 256, 512, 1024), default=[128, 256, 512, 1024])
    parser.add_argument("--layer", nargs="+", type=int, default=[2, 0])
    parser.add_argument("--split-norm", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        exercise(dev, opts)
    finally:
        ttnn.close_mesh_device(dev)
