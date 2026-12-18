# SPDX-License-Identifier: Apache-2.0
"""Re-run suspect teacher positions one fused program at a time and save intermediate residuals."""

import argparse
from pathlib import Path

import torch

import ttnn

from ..serving.accuracy import admit, decode, initialize, load
from .dense import ring
from .dispatch import DEFAULT_RING_KIB, DEFAULT_TRACE_BYTES, worker_l1_size


def host(tensor, n):
    value = ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])
    return ring.tile_rows_to_flat(value, n).clone()


def record(g, out):
    binding = g.bindings[1]
    m = g.model
    residuals = m.residual_path(1)

    def layerwise(trace):
        assert trace is binding.forward_trace
        embed, *middle, head = binding.forward.programs
        embed()
        out["embedding"] = host(residuals[0], 9216)
        for i, (kind, op) in enumerate(zip(m.pattern, middle, strict=True)):
            op()
            views = m.moe_exchange._buffers if kind == "E" else m.exchange._buffers
            data = dict(
                output=host(residuals[i + 1], 9216),
                x=host(views[0, 3], 3072),
                update=host(views[3 if kind == "E" else 1, 3], 3072),
            )
            if kind == "E":
                data["selected"] = host(views[5, 1], 64).view(torch.int32)[:10].clone()
                data["scores"] = host(views[4, 1], 1024).view(torch.float32)
                data["shortcut"] = host(views[1, 6 if (1, 6) in views else 3], 3072)
            out[i] = data
        head()

    return layerwise


def run(model, args):
    g = model.generator
    data = load(args.directory, "tokens")["input_ids"]
    start = int(load(args.directory, "logits")["positions"][0])
    table = (1 + torch.randperm(g.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    if args.from_start:
        assert start == 0 and min(args.offsets) > 0 and args.control is not None
    else:
        assert start > 0
    assert max(args.offsets) + start < len(data)
    for chunk in args.chunks:
        for i in range(0, start, chunk):
            admit(model, data, table, i, min(i + chunk, start), False)
            if (i + chunk) % 8192 == 0:
                g.runtime.sync()
                print("prefilled", chunk, i + chunk, flush=True)
        saved = {}
        if args.from_start:
            first = admit(model, data, table, 0, 1)
            baseline = load(args.control, f"teacher_{args.directory.name}_0")
            assert torch.equal(first, baseline["logits"][0])
        for j in range(int(args.from_start), max(args.offsets) + 1):
            n = j + start
            if j not in args.offsets:
                decode(model, data, table, n)
                continue
            saved[j] = {}
            replay = g.runtime.replay
            g.runtime.replay = record(g, saved[j])
            try:
                logits = decode(model, data, table, n)
            finally:
                g.runtime.replay = replay
            saved[j]["logits"] = logits.float().clone()
            print("position", n, "top", int(logits.argmax()), flush=True)
        model.release_request(0)
        torch.save(saved, f"layers_{chunk}.pt")
        if args.control and chunk == args.chunks[-1]:
            baseline = load(args.control, f"teacher_{args.directory.name}_{start}")
            for j, row in saved.items():
                delta = (row["logits"] - baseline["logits"][j]).abs()
                print("control", j, int(delta.count_nonzero()), float(delta.max()), flush=True)
                assert not delta.count_nonzero()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--chunks", nargs="+", type=int, default=[128, 2048])
    p.add_argument("--offsets", nargs="+", type=int, default=[0, 1, 12, 29, 30, 31, 32, 63])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--context", type=int, default=33792)
    p.add_argument("--from-start", action="store_true", help="Reproduce teacher admission at position 0")
    p.add_argument("--control", type=Path)
    args = p.parse_args()
    torch.set_num_threads(5)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=DEFAULT_TRACE_BYTES,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        model = initialize(mesh, 16, args.context, args.cache)
        try:
            run(model, args)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
