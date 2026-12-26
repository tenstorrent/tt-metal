# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay short layer goldens and test a recurrent handoff from a CPU-prefilled state."""

import argparse

import torch

from . import mamba


def pack_cache(history, state, capacity):
    # HF cache [1,6144,4] is the pre-convolution x/B/C stream, newest on the right.
    parts = history[0, :, -3:].split((4096, 1024, 1024))
    past = torch.cat([x.reshape(4, -1, 3) for x in parts], dim=1)
    history = torch.zeros(4, capacity + 1, 48, 3, 32, dtype=torch.bfloat16)
    history[:, 1] = past.reshape(4, 48, 32, 3).transpose(2, 3)
    # HF state [1,64,64,128] to [rank, half-head, state tile, 4 faces, 16, 16].
    packed = torch.zeros(4, capacity + 1, 32, 4, 4, 16, 16)
    faces = state.reshape(4, 32, 2, 16, 4, 2, 16).permute(0, 1, 4, 2, 5, 3, 6)
    packed[:, 1] = faces.reshape(4, 32, 4, 4, 16, 16)
    return history.reshape(-1, 96), packed.reshape(-1, 1024)


@torch.inference_mode()
def prefill(weights, i, x):
    from transformers import DynamicCache

    from ..reference.goldens import Checkpoint

    model = Checkpoint(weights.path)
    layer = model.block(i)
    cache = DynamicCache(config=model.config)
    layer(x[None], past_key_values=cache)
    return pack_cache(cache.layers[i].conv_states[0], cache.layers[i].recurrent_states[0], 1)


def exercise(mesh, layer_index, steps, batch):
    import ttnn

    from .layer import Weights, check, run, upload

    hidden = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"]
    weights = Weights()
    x, expected = hidden[layer_index : layer_index + 2]
    gamma, w = weights.layer(layer_index)
    up = upload(mesh, mamba.pack_in(w), True)
    down = upload(mesh, w["out_proj.weight"].T.reshape(4, 1024, 2688), True)
    g = upload(mesh, gamma.expand(32, -1))
    out = upload(mesh, torch.zeros(4, 32, 2688), True)
    aux = mamba.prepare(mesh, w, batch)
    for rows, dtype in [(193, torch.bfloat16), (2, torch.float32)]:
        aux.append(
            ttnn.from_torch(
                torch.zeros((4 * rows, 1024), dtype=dtype),
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
        )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (10, 19, 25):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
        ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
    )
    if vector:
        modes = vector(modes)

    def replay(pos):
        rows = torch.zeros(32, 2688)
        rows[:batch] = x[pos]
        inp = upload(mesh, rows)
        meta = torch.full((16, 2), -1, dtype=torch.int32)
        meta[:batch, 0] = torch.arange(batch)
        meta[:batch, 1] = pos
        slots = ttnn.from_torch(meta.reshape(1, 32), device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        run(
            mesh, batch, "MAMBA", 81, inp, g, up, down, out, metadata=slots, aux=aux, extra_cbs=mamba.cbs(), modes=modes
        )
        partials = [ttnn.to_torch(t).reshape(32, -1)[:batch].float() for t in ttnn.get_device_tensors(out)]
        actual = sum(partials)
        desired = expected[pos] - x[pos]
        residual = rows[:batch] + actual
        maxerr = (residual - expected[pos]).abs().max()
        print(f"layer={layer_index} pos={pos} B={batch} residual_maxerr={maxerr:.6g}", flush=True)
        torch.save(
            [torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(a)]) for a in aux],
            f"/tmp/cascade-reference/debug{pos}.pt",
        )
        check(actual, desired.expand_as(actual))
        check(residual, expected[pos].expand_as(residual))

    for pos in range(steps):
        replay(pos)
    replay(0)  # reset after a live trajectory
    if batch == 1:
        print("Independent HF prefill to 63 tokens, then resume", flush=True)
        for k, data in enumerate(prefill(weights, layer_index, x[:63])):
            aux[2 + k] = ttnn.from_torch(data, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        for pos in range(63, 67):
            replay(pos)


def main():
    import ttnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch", type=int, choices=(1, 16), default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        exercise(dev, args.layer, args.steps, args.batch)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
