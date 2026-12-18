# SPDX-License-Identifier: Apache-2.0
"""Replay a real prompt, then capture 512 rows at each sparse layer for standalone checks."""

import argparse
import time
from pathlib import Path

import torch

import ttnn

from ....serving.accuracy import admit, initialize, load
from ...dispatch import DEFAULT_RING_KIB, worker_l1_size
from ..cache import unpack_index

WINDOW = 512
CONTEXT = 1048576


def gather(cache, table, end):
    kv, ik, block = cache
    assert block == 32 and end % block == 0 and kv.shape[-1] == 272
    pages = table[0, : end // block].long()
    assert pages.unique().numel() == len(pages) and (pages > 0).all()

    def select(x, rows):
        # Keep only valid pages and never serialize free cache storage.
        raw = ttnn.to_torch(ttnn.get_device_tensors(x)[0])
        return raw.reshape(-1, rows, raw.shape[-1]).index_select(0, pages).flatten(0, 1)

    keys = unpack_index(select(ik, block))
    assert keys.shape == (end, 128) and keys.isfinite().all()
    return keys, select(kv, block // 2)


def save_native(generator, table, end, layer):
    """After a full traced wide DSA layer, scratch holds its last window."""
    from ...recorded import normalized_projection, valid_cache, verify_native
    from . import record_keys

    p = generator.model.prompt

    def read(tag, width):
        buf = p.exchange._scratch[(tag, width, 1)]
        result = torch.stack([ttnn.to_torch(t)[:WINDOW] for t in ttnn.get_device_tensors(buf)])
        assert result.shape == (4, WINDOW, width) and result.dtype == torch.bfloat16
        return result

    start = time.monotonic()
    prefix = end - WINDOW
    projected = read("projected", 2304)
    mixed = read("mixed", 1024)
    projected[:, :, 2048:2112] = 0
    projected[:, :, 2244:] = 0
    assert mixed.isfinite().all()
    kv, ik, block = generator.cache[layer]
    assert block == 32
    physical = generator._table(table, 1, 1)

    def select(x):
        return valid_cache(ttnn.to_torch(ttnn.get_device_tensors(x)[0]), physical, end)

    keys = unpack_index(select(ik))
    values = select(kv)
    normalized_keys = torch.stack([ttnn.to_torch(item) for item in ttnn.get_device_tensors(record_keys)])
    verify_native(values, keys, normalized_projection(projected, normalized_keys), prefix)
    capture = dict(
        native_bf16=True,
        normalized_keys=normalized_keys,
        prefix=prefix,
        layer=layer,
        keys=keys,
        kv=values,
        projected=projected,
        mixed=mixed,
        iq=projected[0, :, 1536:2048].reshape(WINDOW, 4, 128).contiguous(),
        mix=projected[0, :, 2240:2244].contiguous(),
    )
    path = Path(f"capture_{layer}_{prefix}.pt")
    torch.save(capture, path)
    print("saved BF16 window", path, "outside timers", time.monotonic() - start, flush=True)


def run(model, tokens, prefix, layers):
    g = model.generator
    rt = g.runtime
    p = g.model.prompt
    table = (1 + torch.randperm(g.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    start = time.monotonic()
    for pos in range(0, prefix, 2048):
        admit(model, tokens, table, pos, pos + 2048, False)
        if (pos + 2048) % 16384 == 0:
            rt.sync()
            print("prefix", pos + 2048, time.monotonic() - start, flush=True)
    rt.sync()
    end = prefix + WINDOW
    rt.put(p.table, g._table(table, 1, 1))
    p.inputs(tokens[prefix:end], prefix, 0)

    def read(tag, width):
        buf = p.exchange.scratch(tag, WINDOW, width, limit=WINDOW)
        x = torch.stack([ttnn.to_torch(t)[:WINDOW] for t in ttnn.get_device_tensors(buf)])
        assert x.shape == (4, WINDOW, width) and x.dtype == torch.bfloat16
        return x

    pending = set(layers)
    for i, (kind, op) in enumerate(zip("I" + g.model.pattern, p.bindings[WINDOW].programs, strict=True), -1):
        if i not in pending:
            op()
            continue
        assert kind == "*"
        rt.sync()
        tick = time.monotonic()
        op()
        rt.sync()
        elapsed = time.monotonic() - tick
        projected = read("projected", 2304)
        mixed = read("mixed", 1024)
        # Padding around the index query is unspecified. Zero it in the
        # exported diagnostic tensors without changing live device data.
        projected[:, :, 2048:2112] = 0
        projected[:, :, 2244:] = 0
        assert projected.isfinite().all() and mixed.isfinite().all()
        keys, kv = gather(g.cache[i], table, end)
        capture = dict(
            prefix=prefix,
            layer=i,
            keys=keys,
            kv=kv,
            projected=projected,
            mixed=mixed,
            iq=projected[0, :, 1536:2048].reshape(WINDOW, 4, 128).contiguous(),
            mix=projected[0, :, 2240:2244].contiguous(),
        )
        path = Path(f"capture_{i}_{prefix}.pt")
        torch.save(capture, path)
        print("recorded", path, "synchronized us/token", elapsed * 1e6 / WINDOW, flush=True)
        pending.remove(i)
        if not pending:
            break
    assert not pending
    model.release_request(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prefix", type=int, default=262144)
    parser.add_argument("--layers", nargs="+", type=int, default=[5, 12, 21, 30, 39, 48, 57, 64])
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(5)
    tokens = load(args.folder, "tokens")["input_ids"]
    assert 0 < args.prefix and args.prefix % 2048 == 0 and args.prefix + WINDOW <= min(len(tokens), CONTEXT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        model = initialize(mesh, 1, CONTEXT, args.cache)
        try:
            run(model, tokens, args.prefix, args.layers)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
