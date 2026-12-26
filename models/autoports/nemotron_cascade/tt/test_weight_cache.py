# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure native TTNN host-shard archives with a real TP4 expert layer."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from . import moe
from .layer import Weights, upload


def key(snapshot, index, kind, dtype):
    # A cache entry owns one tensor. Changing one precision option should
    # still allow a hit on the remaining matrices.
    model_index = (snapshot / "model.safetensors.index.json").read_bytes()
    manifest = {
        "snapshot": snapshot.name,
        "index": hashlib.sha256(model_index).hexdigest(),
        "mesh": [1, 4],
        "pack": "cascade-experts-130x480-v1",
        "archive": "ttnn-tensorbin-57d4ca8d9112",
        "layer": index,
        "projection": kind,
        "dtype": str(dtype),
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def measure(mesh, weights, layer, precision, root):
    start = time.monotonic()
    _, state = weights.layer(layer)
    packed = {}

    def record(mesh, x, shard=False, *, dtype=ttnn.bfloat16):
        nonlocal start
        if not shard:
            return upload(mesh, x, shard, dtype=dtype)
        kind = "up" if x.shape[-1] == 480 else "down"
        assembled = time.monotonic()
        if dtype == ttnn.bfloat8_b:
            x = x.float()
        host = ttnn.from_torch(
            x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
        )
        converted = time.monotonic()
        expected = ttnn.to_device(host, mesh)
        ttnn.synchronize_device(mesh)
        complete = time.monotonic()
        print(
            f"{kind} {dtype} assemble={assembled-start:.4f} convert={converted-assembled:.4f} "
            f"upload={complete-converted:.4f} total={complete-start:.4f} s",
            flush=True,
        )
        packed[kind] = host
        start = time.monotonic()
        return expected

    # Capture the actual pre-upload TTNN shard tensors in this isolated test.
    with patch.dict(os.environ, CASCADE_EXPERT_PRECISION=precision), patch.object(moe, "upload", record):
        _, up, down, _ = moe.prepare(mesh, state, index=layer)
    for kind, expected in (("up", up), ("down", down)):
        host = packed.pop(kind)
        path = root / (key(weights.path, layer, kind, expected.dtype) + ".tensorbin")
        begin = time.monotonic()
        ttnn.dump_tensor(path, host, mode=ttnn.DumpTensorMode.LOCAL)
        wrote = time.monotonic()
        with open(path, "rb") as f:
            os.fsync(f.fileno())
            synced = time.monotonic()
            # Discard only the temporary file written by this probe. This
            # advice is best effort and does not touch system-wide caches.
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        print(
            f"{kind} {expected.dtype} size={path.stat().st_size} write={wrote-begin:.4f} fsync={synced-wrote:.4f} s",
            flush=True,
        )
        del host
        for i in range(4):
            begin = time.monotonic()
            actual = ttnn.load_tensor(path, device=mesh)
            ttnn.synchronize_device(mesh)
            duration = time.monotonic() - begin
            print(
                f"{kind} {expected.dtype} read {i}={duration:.4f} s rate={path.stat().st_size/duration/1e9:.3f} GB/s",
                flush=True,
            )
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            if i in (0, 3):
                shards = ttnn.get_device_tensors(actual)
                assert len(shards) == 4
                for a, b in zip(shards, ttnn.get_device_tensors(expected), strict=True):
                    assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b))
                print(f"{kind} {expected.dtype} all four shards equal", flush=True)
                del shards, a, b
            del actual
        path.unlink()


def persistent(mesh, weights, index, precision):
    """Require a real cache hit on a second lookup with assembly disabled."""
    _, state = weights.layer(index)
    with patch.dict(os.environ, CASCADE_EXPERT_PRECISION=precision):
        baseline = moe.prepare(mesh, state, index=index)
        ttnn.synchronize_device(mesh)
        for attempt in (1, 2):
            started = time.monotonic()
            condition = dict(state)
            if attempt == 2:
                # Only the tiny router tensors should need host access.
                condition = {k: v for k, v in state.items() if k.startswith("gate.")}
            actual = moe.prepare(mesh, condition, snapshot=weights.path, index=index)
            ttnn.synchronize_device(mesh)
            print(
                f"Persistent layer={index} {precision} attempt={attempt} elapsed={time.monotonic()-started:.4f}s",
                flush=True,
            )
            for a, b in zip(actual, baseline, strict=True):
                assert (a.shape, a.dtype) == (b.shape, b.dtype)
                for sa, sb in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b), strict=True):
                    assert torch.equal(ttnn.to_torch(sa), ttnn.to_torch(sb))
            print("Persistent projection and router tensors exact on every chip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--precision", nargs="+", choices=("bf16", "up", "down", "both"), default=("up",))
    parser.add_argument("--parent", type=Path, default=Path("/tmp/cascade-reference"))
    parser.add_argument("--persistent", action="store_true")
    args = parser.parse_args()
    if shutil.disk_usage(args.parent).free < 12 * 2**30:
        raise RuntimeError("Insufficient space for a cache throughput sample")
    torch.set_num_threads(4)
    weights = Weights()
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        with tempfile.TemporaryDirectory(dir=args.parent) as tmp:
            for mode in args.precision:
                if args.persistent:
                    persistent(dev, weights, args.layer, mode)
                else:
                    measure(dev, weights, args.layer, mode, Path(tmp))
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
