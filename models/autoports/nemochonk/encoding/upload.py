# SPDX-License-Identifier: Apache-2.0
"""Time physical split weight uploads with a complete four-chip readback after each sample."""

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import torch

import ttnn

from .pack import cached_group

METHODS = ("unsigned", "signed", "staged", "cache", "staged-u32")


def test(mesh, pages, folder, methods):
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh.shape, dims=(None, 1))
    spec = dict(mesh_mapper=mapper, layout=ttnn.ROW_MAJOR_LAYOUT)
    target = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    results = {k: [] for k in methods}
    for t in range(4):
        for method in methods[t:] + methods[:t]:
            print("uploading", method, t, flush=True)
            ttnn.synchronize_device(mesh)
            start = time.perf_counter()
            if method == "cache":
                w = ttnn.as_tensor(
                    pages if not t else None, **spec, **target, dtype=ttnn.uint32, cache_file_name=str(folder / "probe")
                )
            elif method in ("staged", "staged-u32"):
                host = ttnn.from_torch(pages, **spec, dtype=ttnn.int32 if method == "staged" else ttnn.uint32)
                w = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            else:
                dtype = ttnn.uint32 if method == "unsigned" else ttnn.int32
                w = ttnn.from_torch(pages, **spec, **target, dtype=dtype)
            ttnn.synchronize_device(mesh)
            elapsed = time.perf_counter() - start
            print("reading back", method, t, elapsed, flush=True)
            shards = ttnn.get_device_tensors(ttnn.from_device(w))
            assert len(shards) == 4
            for rank, part in enumerate(shards):
                raw = ttnn.to_torch(part)
                assert tuple(raw.shape) == (1, 1, *pages.shape[2:])
                assert torch.equal(raw[0, 0].view(torch.int32), pages[0, rank]), (method, t, rank)
            print(method, t, elapsed, "verified bytes", pages.numel() * pages.element_size(), flush=True)
            if t:
                results[method].append(elapsed)
            del part, shards, w
    for name, times in results.items():
        print(name, "seconds per 448 groups", statistics.median(times) * 448, flush=True)


def verify_cache(mesh, cache):
    """Check all 448 serialized groups against the independent physical CPU dumps."""
    from ..tt.moe import layout

    paths = sorted(cache.glob("split_v1_*.bin"))
    layers = sorted({int(p.stem.split("_")[2]) for p in paths})
    assert len(layers) == 28 and len(paths) == 448
    total, elapsed = 0, 0.0
    for layer in layers:
        start = time.perf_counter()
        groups = layout.split_experts(mesh, layer, None, cache)
        ttnn.synchronize_device(mesh)
        elapsed += time.perf_counter() - start
        for wi, chunks in enumerate(groups):
            for j, tensor in enumerate(chunks):
                pages = cached_group(cache, layer, None, wi, j * layout.GROUP)
                shards = ttnn.get_device_tensors(ttnn.from_device(tensor))
                assert len(shards) == 4
                for rank, shard in enumerate(shards):
                    raw = ttnn.to_torch(shard)
                    assert torch.equal(raw[0, 0].view(torch.int32), pages[0, rank]), (layer, wi, j, rank)
                total += pages.numel() * pages.element_size()
        print("verified through layer", layer, "bytes", total, "upload seconds", elapsed, flush=True)
        del tensor, chunks, groups
    assert total == 448 * 176160768


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--methods", choices=METHODS, nargs="+", default=["cache", "staged-u32"])
    p.add_argument("--verify-cache", action="store_true")
    a = p.parse_args()
    assert len(set(a.methods)) == len(a.methods)
    torch.set_num_threads(4)
    assert (a.cache / "split_v1_5_0_0.bin").is_file()
    pages = cached_group(a.cache, 5, None, 0, 0)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        if a.verify_cache:
            verify_cache(mesh, a.cache)
            return
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            test(mesh, pages, Path(tmp), a.methods)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
