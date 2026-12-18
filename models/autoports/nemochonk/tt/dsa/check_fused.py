# SPDX-License-Identifier: Apache-2.0
"""Compare index-key schedules on the complete B1 layer at sparse positions."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..attention import Attention, upload
from ..check_dense import check
from ..dense import Exchange, flat, ring
from ..mixer import Mixer
from ..probe import traced_us
from .check import extend, pack_cache, projections


def run(mesh, args):
    torch.manual_seed(27)
    i = args.layer
    ckpt = Checkpoint(snapshot_path())
    layer = Mixer(mesh, ckpt, i, Attention, readers=3)
    boundary = Exchange(mesh)
    gold = torch.load(args.goldens / f"layer_{i:02d}.pt", map_location="cpu", weights_only=True, mmap=True)

    def w(key):
        return ckpt(f"layers.{i}.attention." + key)

    def staged(data):
        host = ttnn.from_torch(
            data,
            dtype=ttnn.int32 if data.dtype == torch.int32 else ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        return ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    q, kv, _, ik, _ = projections(gold["attention_input"], w)
    pages = max(args.positions) // 32 + 1
    slots = 32 * pages
    perm = torch.randperm(pages)
    table = upload(mesh, F.pad(perm[None], (0, -pages % 16)).int())
    inv = perm.argsort()

    def shuffled(data):
        rows = extend(data, slots)[:slots].bfloat16().view(pages, 32, -1)
        return rows[inv].flatten(0, 1)

    physical = shuffled(kv)
    cache = staged(pack_cache(physical) if args.compressed else physical)
    del physical
    index = staged(shuffled(ik))
    # Descending positions keep cache writes out of the next iteration's past.
    for p in sorted(args.positions, reverse=True):
        assert 0 <= p < slots
        row = p % len(q)
        pos = upload(mesh, torch.full((1, 16), p, dtype=torch.int32))
        layer.stage.cache = (pos, table, cache, index, 32)
        res = flat(mesh, 9, gold["input"][row])
        out = flat(mesh, 9)
        reference = None
        for mode in args.modes:
            layer.stage.index_mode = mode
            op, x, update = layer.bind(boundary, 0, res, out)
            other, _, _ = layer.bind(boundary, 1, res, out)
            us = traced_us(mesh, lambda: (op(), other()), group=2 if p > 131072 else 8) / 2
            print(f"DSA layer={i} pos={p} mode={mode} compressed={args.compressed} us={us:.3f}")
            assert check("normalized", x, gold["attention_input"][row])
            if p < len(q):
                assert check("update", update, gold["attention_output"][row])
            values = torch.stack(
                [ring.tile_rows_to_flat(ttnn.to_torch(t), 3 * 3072).float() for t in ttnn.get_device_tensors(out)]
            )
            assert values.isfinite().all() and torch.equal(values, values[:1].expand_as(values))
            if reference is None:
                reference = values
                baseline_mode = mode
                baseline_update = ring.tile_rows_to_flat(
                    ttnn.to_torch(ttnn.get_device_tensors(update)[0]), 3072
                ).float()
            elif p >= 65535 and (mode.startswith("tp") != baseline_mode.startswith("tp")):
                # The distributed selection can permute the same IDs within
                # each 32-way softmax partial, changing BF16 rounding.
                assert check("vs baseline update", update, baseline_update)
                assert check("vs baseline output", out, reference[0])
            else:
                torch.testing.assert_close(values, reference, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--positions", nargs="+", type=int, default=[511, 4096, 32768])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("base", "packed", "window", "dual", "tp", "shared", "tp_shared"),
        default=["window", "dual"],
    )
    parser.add_argument("--compressed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
