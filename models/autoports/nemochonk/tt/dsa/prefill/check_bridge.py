# SPDX-License-Identifier: Apache-2.0
"""Locate decode versus one-row prefill differences at a session boundary."""

import argparse
from pathlib import Path

import torch

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...attention import Attention
from ...dense import Exchange as DecodeExchange
from ...dense import flat, ring
from ...gdp.connection import Exchange
from ...gdp.mixer import ProjectionPair
from ...mixer import Mixer
from ...runtime import Runtime
from ..cache import pack_index, unpack_index
from ..check import extend, projections
from .stage import allocate


@torch.inference_mode()
def check(mesh, ckpt, args):
    torch.manual_seed(101)
    rt = Runtime(mesh, sampler=False)
    gold = torch.load(args.goldens / f"layer_{args.layer:02d}.pt", weights_only=True, mmap=True)
    rows = args.rows
    layer = Mixer(mesh, ckpt, args.layer, Attention, readers=3)
    meta = rt.zeros(1, 32)
    blocks = max(args.prefix) // 32 + 1
    table = rt.zeros(1, max(args.table_width, 32 * ((blocks + 31) // 32)))
    pages = torch.randperm(blocks, dtype=torch.int32) + 1
    ht = torch.zeros(1, table.shape[-1], dtype=torch.int32)
    ht[0, :blocks] = pages
    rt.put(table, ht)
    slots = (pages[:, None] * 32 + torch.arange(32)).flatten()
    _, kv, _, ik, _ = projections(gold["attention_input"], lambda key: ckpt(f"layers.{args.layer}.attention." + key))
    arena = (blocks + 1) * 32
    caches = [(allocate(mesh, arena, 512), allocate(mesh, arena, 128), 32) for _ in range(2)]
    for idx, x in enumerate((kv, ik)):
        data = torch.zeros(arena, x.shape[-1], dtype=torch.bfloat16)
        data[slots] = extend(x, len(slots))[: len(slots)].bfloat16()
        for cache in caches:
            rt.put(cache[idx], pack_index(data) if idx else data)
    # Reuse identical weights, inputs and page numbers. Compare each
    # reachable intermediate at the active row on every rank.
    x = gold["input"][args.row].reshape(3, 3072).bfloat16()
    boundary = DecodeExchange(mesh)
    layer.stage.cache = meta, table, *caches[0]
    output = flat(mesh, 9)
    decode, norm, update = layer.bind(boundary, 0, flat(mesh, 9, x), output)
    _, _, partial, projected, mixed = boundary.scratch(3, 3, 3, 3, 1)
    source = allocate(mesh, 3 * rows, 3072)
    rt.put(source, x.repeat(rows, 1))
    dest = allocate(mesh, 3 * rows, 3072)
    exchange = Exchange(mesh, links=2).reserve(rows)
    pair = ProjectionPair(layer)
    prompt, px, pu = pair.bind_wide(exchange, source, dest, rows, metadata=meta, cache=caches[1], table=table)
    pp = exchange.scratch("projected", rows, 2304)
    pm = exchange.scratch("mixed", rows, 1024)
    pd = exchange.scratch("mixer_partial", rows, 3072)

    def read(tensor):
        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]

    def compare(name, lhs, rhs):
        a, b = torch.stack(lhs).float(), torch.stack(rhs).float()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        mismatch = int(torch.count_nonzero(a != b))
        print(name, "differences", mismatch, "of", a.numel(), "maximum", float((a - b).abs().max()), flush=True)
        if mismatch:
            failed.add(name)

    failed = set()
    for prefix in args.prefix:
        print("decode vs prefill", prefix, rows, flush=True)
        host = torch.zeros(1, 32, dtype=torch.int32)
        host[0, 0], host[0, 2] = prefix, 1
        rt.put(meta, host)
        decode()
        prompt()
        rt.sync()

        def intermediates(name, a, b, width, lo=0):
            compare(
                name, [ring.tile_rows_to_flat(t, width)[lo:] for t in read(a)], [t.flatten()[lo:width] for t in read(b)]
            )

        intermediates("normalization", norm, px, 3072)
        intermediates("index input", layer.stage.normalized, pair.stage.normalized_x, 3072)
        for name, lo, hi in [
            ("queries", 0, 1024),
            ("kv", 1024, 1536),
            ("index queries", 1536, 2048),
            ("index weights", 2240, 2244),
        ]:
            intermediates(name, projected, pp, hi, lo)
        for idx, name in enumerate(("kv cache", "index key cache")):
            a, b = ([(unpack_index(t) if idx else t)[slots[prefix]] for t in read(cache[idx])] for cache in caches)
            compare(name, a, b)
        intermediates("heads", mixed, pm, 1024)
        intermediates("partial", partial, pd, 3072)
        intermediates("update", update, pu, 3072)
        intermediates("residual", output, dest, 9216)
    assert not failed, sorted(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--rows", type=int, choices=(128, 256, 512), default=128)
    p.add_argument("--row", type=int, default=104)
    p.add_argument("--table-width", type=int, default=4096)
    p.add_argument("--prefix", type=int, nargs="+", default=[0, 1166, 1279, 2049, 4102, 14260])
    args = p.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        check(mesh, ckpt, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
