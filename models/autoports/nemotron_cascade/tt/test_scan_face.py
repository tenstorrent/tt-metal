# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare precise SSD schedules on identical FP32 teacher projections and state."""

import argparse
import os
from unittest.mock import patch

import torch
from transformers import DynamicCache

import ttnn

from ..reference.goldens import Checkpoint
from ..reference.max_mamba import unpack
from . import mamba, mamba_prefill
from .collective import CollectivePool
from .layer import Weights, upload
from .model import load_layer
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards
from .test_wide_prompt import cache_state, compare


@torch.inference_mode()
def probe(mesh, weights, idx, lengths, modes, bits, schedules):
    reference = Checkpoint(weights.path)
    layer = reference.block(idx)
    data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    w = mamba.pack_in(layer.mixer.state_dict()).float()
    mixed = []
    hook = layer.mixer.out_proj.register_forward_pre_hook(lambda _, x: mixed.append(x[0][0].clone()))
    for length in lengths:
        indices = torch.cat([torch.arange(128).roll(13 * i) for i in range(length // 128)])
        x = data["hidden"][idx][indices]
        projected = layer.norm(x) @ w
        cache = DynamicCache(config=reference.config)
        mixed.clear()
        target = layer(x[None], past_key_values=cache)[0]
        mixer = torch.cat(mixed)
        history = cache.layers[idx].conv_states[0][:, :, -3:]
        state = cache.layers[idx].recurrent_states[0]
        labels = torch.zeros((1, 32), dtype=torch.int32)
        labels[0, 4] = 2
        meta = ttnn.from_torch(labels, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for mode in modes:
            wide = mode >= 0
            with patch.dict(os.environ, CASCADE_SCAN_FACE=str(max(0, mode)), CASCADE_WIDE_MAMBA="all" if wide else ""):
                print(f"layer={idx} length={length} mode={mode}", flush=True)
                args = load_layer(mesh, weights, idx, "M", 3)
                assert (args["aux"][2].dtype == ttnn.float32) == wide
                z = upload(mesh, projected, True, dtype=ttnn.float32 if wide else ttnn.bfloat16)
                mix = upload(mesh, torch.zeros(4, length, 2048 if wide else 1024), True)

                def scan():
                    mamba_prefill.run(mesh, z, mix, args["aux"], meta, length)

                def result():
                    values = shards(mix)
                    if wide:
                        values = values[:, :, :1024] + values[:, :, 1024:]
                    return values.transpose(0, 1).reshape(length, 4096)

                for paired in bits:
                    for fast in schedules:
                        with patch.dict(os.environ, CASCADE_SCAN_PAIRED_BITS=str(paired), CASCADE_SCAN_FAST=str(fast)):
                            print(f"paired={paired} schedule={fast}", flush=True)
                            scan()
                            got = result()
                            compare("scan", got, mixer)
                            got_history, got_state = unpack(cache_state(args, 1))
                            compare("history", got_history, history)
                            compare("carry", got_state, state)
                            post = layer.mixer.out_proj
                            compare(
                                "with_fp32_post", torch.nn.functional.linear(got, post.weight, post.bias), target - x
                            )
                            for part, saved in zip(cache_state(args, 1), cache_state(args, 2), strict=True):
                                assert torch.equal(part, saved)
                            benchmark(mesh, scan, "scan", length)
                            assert torch.equal(result(), got)
                            raw = shards(mix), *cache_state(args, 1)
                            if fast == 0:
                                control = tuple(item.clone() for item in raw)
                            else:
                                for part, expected in zip(raw, control, strict=True):
                                    torch.testing.assert_close(part, expected, atol=0, rtol=0)

    hook.remove()


def exercise(mesh, args):
    assert all(length in (128, 256, 512, 1024) for length in args.length)
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    weights = Weights()
    for idx in args.layer:
        probe(mesh, weights, idx, args.length, args.mode, args.paired, args.schedule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", nargs="+", type=int, default=[0, 2, 32])
    parser.add_argument("--mode", nargs="+", type=int, default=[0, 1, 3, 7, -1])
    parser.add_argument("--length", nargs="+", type=int, default=[128, 1024])
    parser.add_argument("--paired", nargs="+", type=int, default=[0])
    parser.add_argument("--schedule", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if args.schedule[0] != 0 or args.schedule.count(0) != 1:
        parser.error("Schedule 0 must be the first and only reference entry")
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
