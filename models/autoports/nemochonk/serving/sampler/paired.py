# SPDX-License-Identifier: Apache-2.0
"""Device-only paired sampler timings on full FP32 vocabulary rows, at the evaluation policy."""

import argparse
import statistics
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ...tt.probe import traced_us
from .device import Sampler
from .probe import check, upload
from .reference import VOCAB, pick


def measure(mesh, sampler, logits, positions, group):
    batch = len(logits)
    local = torch.cat(logits.chunk(4, dim=-1)).reshape(4 * batch, 64, 1024)
    scores = upload(mesh, local, ttnn.float32, shard=True)
    policy = SimpleNamespace(
        temperature=[1.0] * batch,
        min_p=[0.005] * batch,
        seed=[(-1) ** i * (2**61 + group * 16 + i) for i in range(batch)],
        top_p=[1.0] * batch,
        top_k=[VOCAB] * batch,
    )
    sampler.configure(policy, reset=True)
    start = torch.full((32,), -1, dtype=torch.int32)
    start[:batch] = positions.int()
    assert (start[:batch] >= 0).all()
    cases = [
        ("control", False, False, 128),
        ("score", True, False, 128),
        ("rotate", True, True, 128),
        ("small", True, True, 64),
        ("repeat", False, False, 128),
    ]
    result = {}
    for name, sampler.score_first, sampler.rotate, sampler.region in cases:
        token = upload(mesh, torch.zeros((1, 32), dtype=torch.int32), ttnn.uint32)
        position = upload(mesh, start.view(1, -1), ttnn.int32)
        op = sampler.bind(scores, token, position, batch)
        op()
        check(name + " eager", token, pick(logits, sampler.host_params, start))
        check(name + " position", position, start + (start >= 0).int())
        result[name] = traced_us(mesh, op, group=4)
        end = ttnn.to_torch(ttnn.get_device_tensors(position)[0]).flatten().int().clone()
        count = int(end[0] - start[0])
        # Eager, trace warmup, optional four capture steps and 6 x 8 x 4 replays.
        assert count in (194, 198)
        check(name + " final position", position, start + count * (start >= 0).int())
        check(name + " final", token, pick(logits, sampler.host_params, end - (end >= 0).int()))
        if name == "control":
            baseline = end
        else:
            assert torch.equal(end, baseline)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", nargs="+", type=Path)
    parser.add_argument("--batch", nargs="+", type=int, default=[16], choices=range(1, 17))
    parser.add_argument("--groups", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64_000_000, l1_small_size=24576)
    try:
        sampler = Sampler(mesh)
        for folder in args.goldens:
            data = torch.load(folder / "logits.pt", map_location="cpu", weights_only=True, mmap=True)
            assert data["logits"].shape == (len(data["positions"]), VOCAB)
            for batch in args.batch:
                assert 0 < batch * args.groups <= len(data["logits"])
                times = defaultdict(list)
                # Interleave independent rows from across the golden to avoid repeating one local passage.
                stride = len(data["logits"]) // batch
                for group in range(args.groups):
                    ids = torch.arange(batch) * stride + group * stride // args.groups
                    row = measure(mesh, sampler, data["logits"][ids], data["positions"][ids], group)
                    for name, us in row.items():
                        times[name].append(us)
                    print(folder.name, batch, group, {k: round(v, 3) for k, v in row.items()}, flush=True)
                means = {k: round(statistics.mean(v), 3) for k, v in times.items()}
                print(folder.name, batch, "mean us", means, "floor", batch * 0.512, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
