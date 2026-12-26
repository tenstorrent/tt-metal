# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate the standalone mixer with HF input/output projection boundaries."""

import argparse
import statistics
import time

import torch


@torch.inference_mode()
def exercise(mesh, index, length, benchmark):
    from transformers import DynamicCache

    import ttnn

    from ..reference.goldens import Checkpoint
    from . import mamba, mamba_prefill
    from .layer import Weights, check, upload
    from .test_mamba import pack_cache

    weights = Weights()
    gold = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    capacity = (length + 31) // 32 * 32
    padded = gold[index].repeat((length + 127) // 128, 1)[:capacity]
    x = padded[:length]
    model = Checkpoint(weights.path)
    layer = model.block(index)
    cache = DynamicCache(config=model.config)
    values = []
    layer.mixer.out_proj.register_forward_pre_hook(lambda mod, inp: values.append(inp[0][0].clone()))
    for chunk in x.split(128):
        layer(chunk[None], past_key_values=cache)
    reference = torch.cat(values)
    past = cache.layers[index]
    history, state = pack_cache(past.conv_states[0], past.recurrent_states[0], 1)
    w = layer.mixer.state_dict()
    projected = layer.norm(padded) @ mamba.pack_in(w).float()
    inp = upload(mesh, projected, True)
    out = upload(mesh, torch.zeros(4, capacity, 1024), True)
    aux = mamba.prepare(mesh, w, 1)
    meta = torch.zeros(1, 32, dtype=torch.int32)
    meta[0, 2] = length % 32
    metadata = ttnn.from_torch(meta, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def run():
        mamba_prefill.run(mesh, inp, out, aux, metadata, capacity)

    def download(t):
        return torch.stack([ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(t)])

    print(f"Launch SSD layer={index} T={length}", flush=True)
    run()

    def active():
        return download(out).float().reshape(4, capacity, 1024).transpose(0, 1).reshape(capacity, 4096)[:length]

    actual = active()
    got_history = download(aux[2]).reshape_as(history)
    got_state = download(aux[3]).reshape_as(state)
    print("history", flush=True)
    check(got_history, history)
    print("final state", flush=True)
    print(got_state.abs().max(), state.abs().max(), flush=True)
    for i in range(0, length, 32):
        r = reference[i : i + 32]
        a = actual[i : i + 32]
        print(
            f"block={i} rel={(a-r).norm()/r.norm():.6g} maxerr={(a-r).abs().max():.6g} first={a[0,:4]} ref={r[0,:4]}",
            flush=True,
        )
    check(got_state, state)
    check(actual, reference)
    if capacity != length:
        # Even a different projected padding must give identical active
        # output rows, convolution histories and carried matrices.
        projected[:, length:].zero_()
        inp = upload(mesh, projected, True)
        run()
        assert torch.equal(actual, active())
        assert torch.equal(got_history, download(aux[2]).reshape_as(history))
        assert torch.equal(got_state, download(aux[3]).reshape_as(state))
        print("Trailing-row invariance verified", flush=True)
    if benchmark:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            for _ in range(32):
                run()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        try:
            for _ in range(7):
                start = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                times.append((time.perf_counter() - start) * 1e6 / 32)
        finally:
            ttnn.release_trace(mesh, trace)
        print(f"SSD mixer layer={index} T={length} median us={statistics.median(times):.3f} samples={times}")


def main():
    import ttnn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length", nargs="+", type=int, default=[128, 256])
    p.add_argument("--layer", nargs="+", type=int, default=[0])
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        for i in args.layer:
            for n in args.length:
                exercise(dev, i, n, args.benchmark)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
