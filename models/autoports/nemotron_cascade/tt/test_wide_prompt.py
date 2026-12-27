# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-stage precision probe for T32 and grouped Mamba, including state handoff."""

import argparse

import torch
from transformers import DynamicCache

import ttnn

from ..reference.goldens import Checkpoint
from ..reference.max_mamba import unpack
from . import mamba, mamba_prefill, prompt_projection
from .collective import Collective, CollectivePool
from .layer import Weights, check, run, upload
from .model import host_tensor, load_layer
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards


def cache_state(layer, slot):
    history, state = layer["aux"][2:]
    return tuple(
        torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(value)]).reshape(4, 4, -1)[:, slot]
        for value in (history, state)
    )


def compare(stage, device, golden):
    print(stage, end=" ", flush=True)
    check(device, golden)


@torch.inference_mode()
def probe(mesh, pool, weights, idx, lengths, embeddings, profile):
    data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    capacity = max((n + 127) // 128 * 128 for n in lengths)
    indices = torch.cat([torch.arange(128).roll(13 * i) for i in range(capacity // 128)])
    inputs = data["hidden"][idx][indices]
    reference = Checkpoint(weights.path)
    layer = reference.block(idx)
    packed_weight = mamba.pack_in(layer.mixer.state_dict()).float()
    args = load_layer(mesh, weights, idx, "M", 3)
    wide = args["aux"][2].dtype == ttnn.float32
    dtype = ttnn.float32 if wide else ttnn.bfloat16
    ring = Collective(mesh, 32, pool)
    step = Collective(mesh, 1, pool)
    mixed = []
    layer.mixer.out_proj.register_forward_pre_hook(lambda _, x: mixed.append(x[0][0].clone()))
    for n in lengths:
        length = 32 if n <= 32 else 128 if n <= 128 else 256 if n <= 256 else 512 if n <= 512 else 1024
        print(f"layer={idx} length={n} physical={length} wide={wide}", flush=True)
        pad = inputs[:length]
        true = pad[:n]
        norm = layer.norm(pad)
        projected = norm @ packed_weight
        cache = DynamicCache(config=reference.config)
        mixed.clear()
        expected = layer(true[None], past_key_values=cache)[0]
        ref_mixed = torch.cat(mixed)
        history = cache.layers[idx].conv_states[0][:, :, -3:].clone()
        state = cache.layers[idx].recurrent_states[0].clone()
        embed = {}
        if idx == 0 and embeddings:
            ids = ttnn.to_device(host_tensor(mesh, data["tokens"][indices[:length]].reshape(-1, 32).int()), mesh)
            embed = dict(ids=ids, embeddings=embeddings)
            x = embeddings[0]
        else:
            x = upload(mesh, pad, dtype=ttnn.float32)
        z = upload(mesh, torch.zeros(4, length, 2592), True, dtype=dtype)
        mix = upload(mesh, torch.zeros(4, length, 2048 if wide else 1024), True)
        y = upload(mesh, torch.zeros(length, 2688), dtype=ttnn.float32)
        live = length > 32 and n < length
        snapshot = 128 if n > 128 else 0
        fields = [0, 0, n if live else n % 32, 0, 2, snapshot, int(live)]
        labels = torch.zeros(1, 32, dtype=torch.int32)
        labels[0, : len(fields)] = torch.tensor(fields)
        meta = ttnn.from_torch(labels, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

        def first():
            if length == 32:
                run(mesh, 32, "PROJECTION_ONLY", 81, x, args["gamma"], args["up"], None, z, **embed)
            else:
                prompt_projection.project(mesh, x, args, z, **embed)

        paired = length > 32 and "prompt_down" in args

        def scan():
            mamba_prefill.run(mesh, z, mix, args["aux"], meta, length, paired_output=paired)

        def last():
            if length == 32:
                for site in (0, 1):
                    run(mesh, 32, "POST_ONLY", 84, x, None, mix, args["down"], y, collective=ring, site=site, **embed)
            else:
                prompt_projection.post(mesh, x, mix, args, y, ring, **embed)

        first()
        compare("project", shards(z), projected)
        scan()
        values = shards(mix)
        if wide:
            values = values[:, :, :1024] + values[:, :, 1024:]
        values = values.transpose(0, 1).reshape(length, 4096)[:n]
        compare("scan", values, ref_mixed)
        captured = cache_state(args, 1)
        got_history, got_state = unpack(captured)
        compare("history", got_history, history)
        compare("carry", got_state, state)
        for zero in cache_state(args, 0):
            assert not zero.any()
        if not snapshot:
            for part, saved in zip(captured, cache_state(args, 2), strict=True):
                assert torch.equal(part, saved)
        else:
            # Reuse the snapshot on the same metadata slots for each prompt size.
            labels[0, :7] = torch.tensor([0, 128, n - 128, 2, 0, 0, 1])
            restored = ttnn.from_torch(labels, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            shifted = torch.zeros_like(projected)
            shifted[:, :-128] = shards(z)[:, 128:]
            src = upload(mesh, shifted, True, dtype=dtype)
            result = upload(mesh, torch.zeros_like(shards(mix)), True)
            mamba_prefill.run(mesh, src, result, args["aux"], restored, length, paired_output=paired)
            assert torch.equal(shards(result)[:, : n - 128], shards(mix)[:, 128:n])
            for part, got in zip(captured, cache_state(args, 1), strict=True):
                assert torch.equal(part, got)
        last()
        outputs = shards(y)[:, :n]
        torch.testing.assert_close(outputs, outputs[:1].expand_as(outputs), atol=0, rtol=0)
        compare("residual", outputs[0], expected)
        compare("branch", outputs[0] - true, expected - true)

        if profile and n == length:
            benchmark(mesh, first, "input", length)
            benchmark(mesh, scan, "scan", length)
            benchmark(mesh, last, "post x2" if length == 32 else "post", length)

        # Resume one B1 step from the final live row, including counted tails.
        token = data["hidden"][idx, (n + 7) % 128]
        target = layer(token[None, None], past_key_values=cache)[0, 0]
        inp = upload(mesh, token.expand(32, -1), dtype=ttnn.float32)
        out = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
        labels.fill_(-1)
        labels[0, :2] = torch.tensor([0, n])
        slots = ttnn.from_torch(labels, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        run(mesh, 1, x=inp, output=out, metadata=slots, collective=step, site=0, **args)
        compare("decode", shards(out)[0, 0], target)


def exercise(mesh, args):
    weights = Weights()
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print(
        "L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), "FP32 partials", pool.fp32_partials, flush=True
    )
    embeddings = []
    if args.embed:
        for part in weights["backbone.embeddings.weight"].chunk(8):
            embeddings.append(ttnn.to_device(host_tensor(mesh, part.reshape(-1, 32).clone()), mesh))
            ttnn.synchronize_device(mesh)
    for i in args.layer:
        probe(mesh, pool, weights, i, args.length, embeddings, args.profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", nargs="+", type=int, default=[0])
    parser.add_argument("--length", nargs="+", type=int, default=[32, 117, 128, 256, 401, 1024])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--embed", action="store_true")
    args = parser.parse_args()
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
