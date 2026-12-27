# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify that wide Mamba schedule changes leave every output and cache bit exact."""

import argparse
import os
from unittest.mock import patch

import torch

import ttnn

from . import mamba_prefill, prompt_projection
from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .model import load_layer
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards


def metadata(mesh, labels):
    return ttnn.from_torch(labels.reshape(1, 32).clone(), device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def cache(layer):
    return tuple(
        torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(value)]).clone() for value in layer["aux"][2:]
    )


def check(got, expected):
    for actual, ref in zip(got, expected, strict=True):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)


def decode(mesh, pool, batch, layer, x, windows, gathers, pipes):
    ring = Collective(mesh, batch, pool)
    steps = []
    for pos in range(8):
        rows = torch.zeros(32, 2688)
        rows[:batch] = x[torch.arange(batch) * 7 + pos]
        labels = torch.full((16, 2), -1, dtype=torch.int32)
        labels[:batch, 0] = torch.arange(batch).roll(3)
        labels[:batch, 1] = pos
        if (windows or gathers or pipes) and pos in (3, 5):
            labels[1 : batch : 3 if pos == 3 else 5] = -1
        steps.append((upload(mesh, rows, dtype=ttnn.float32), metadata(mesh, labels)))
    y = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)

    def launch(pos):
        inp, slots = steps[pos]
        run(mesh, batch, x=inp, output=y, metadata=slots, collective=ring, site=pos % 2, **layer)

    def pair():
        launch(6)
        launch(7)

    trials = [-1] + [n for n in gathers if n < 5 or batch == 16] if gathers else windows or pipes or range(4)
    for speed in trials:
        env = (
            dict(CASCADE_WIDE_STATE="3", CASCADE_WIDE_WINDOW=str(speed))
            if windows
            else dict(CASCADE_WIDE_STATE=str(speed), CASCADE_WIDE_WINDOW="0")
        )
        if pipes:
            env = dict(CASCADE_WIDE_STATE="3", CASCADE_WIDE_WINDOW="27", CASCADE_WIDE_PIPE=str(speed))
        if gathers:
            env = dict(
                CASCADE_WIDE_STATE="3", CASCADE_WIDE_WINDOW="27", CASCADE_HALF_PROJECTION="7" if speed >= 0 else "0"
            )
            env[f"CASCADE_WIDE_GATHER_{batch}"] = str(max(0, speed))
        with patch.dict(os.environ, **env):
            name = "gather" if gathers else "window" if windows else "pipe" if pipes else "state"
            print("decode", batch, name, speed, flush=True)
            outputs = []
            for pos in range(8):
                launch(pos)
                outputs.append(shards(y)[:, :batch].clone())
            result = (*outputs, *cache(layer))
            if speed == (-1 if gathers else 0):
                reference = result
            else:
                check(result, reference)
            benchmark(mesh, pair, "decode x2", batch)


def prompt(mesh, pool, length, layer, x):
    ring = Collective(mesh, 32, pool)
    rows = torch.cat([x.roll(11 * j, 0) for j in range(length // 128)])
    inputs = upload(mesh, rows, dtype=ttnn.float32)
    z = upload(mesh, torch.zeros(4, length, 2592), True, dtype=ttnn.float32)
    mixed = upload(mesh, torch.zeros(4, length, 2048), True)
    y = upload(mesh, torch.zeros(length, 2688), dtype=ttnn.float32)
    labels = torch.zeros(32, dtype=torch.int32)
    labels[4] = 3
    labels[5] = 128 if length > 128 else 0
    slots = metadata(mesh, labels)
    labels[2] = length - 17
    labels[6] = 1
    partial = metadata(mesh, labels)

    def first():
        prompt_projection.project(mesh, inputs, layer, z)

    def scan(meta=slots):
        mamba_prefill.run(mesh, z, mixed, layer["aux"], meta, length)

    def post():
        prompt_projection.post(mesh, inputs, mixed, layer, y, ring)

    for option, launch, target, modes in (
        ("CASCADE_WIDE_RELAY", first, z, (0, 3, 11)),
        ("CASCADE_WIDE_SCAN", scan, mixed, (0, 1, 2)),
        ("CASCADE_WIDE_RETURN", post, y, (0, 1, 2)),
    ):
        for speed in modes:
            with patch.dict(os.environ, {option: str(speed)}):
                print("prompt", length, option, speed, flush=True)
                launch()
                result = (shards(target),)
                if launch is scan:
                    result += cache(layer)
                    scan(partial)
                    result += (shards(target), *cache(layer))
                    launch()
                if speed == 0:
                    reference = result
                else:
                    check(result, reference)
                benchmark(mesh, launch, option, length)
                check((shards(target),), (reference[0],))


def exercise(mesh, args):
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print(
        "L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), "FP32 partials", pool.fp32_partials, flush=True
    )
    x = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"][args.layer]
    layer = load_layer(mesh, Weights(), args.layer, "M", 16)
    assert layer["aux"][2].dtype == ttnn.float32
    if not args.prompt_only:
        for b in args.batch:
            decode(mesh, pool, b, layer, x, args.windows, args.gathers, args.pipes)
    if not args.decode_only:
        for n in args.length:
            prompt(mesh, pool, n, layer, x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--length", nargs="+", type=int, default=[128, 1024])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt-only", action="store_true")
    group.add_argument("--decode-only", action="store_true")
    parser.add_argument("--windows", type=int, nargs="+")
    parser.add_argument("--gathers", type=int, nargs="+")
    parser.add_argument("--pipes", type=int, nargs="+", choices=range(8))
    args = parser.parse_args()
    if args.pipes and (
        args.gathers
        or args.windows
        or args.batch != [16]
        or not args.decode_only
        or args.pipes[0] != 0
        or args.pipes.count(0) != 1
    ):
        parser.error("Pipeline trials require --batch 16 --decode-only and one initial control 0")
    if args.gathers and (
        args.windows
        or not args.decode_only
        or args.gathers[0] != 0
        or any(n not in range(7) for n in args.gathers)
        or not set(args.batch) <= {1, 16}
    ):
        parser.error("Use --decode-only with batches 1/16, initial control 0, then gathers 1..6")
    if args.windows and (
        args.batch != [16] or args.windows[0] != 0 or args.windows.count(0) != 1 or not args.decode_only
    ):
        parser.error("Window trials require --batch 16 --decode-only and one initial control 0")
    torch.set_num_threads(2)
    torch.manual_seed(1243)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        exercise(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
