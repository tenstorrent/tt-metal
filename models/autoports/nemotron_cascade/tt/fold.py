# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fold the token-only first RMS and Mamba input linear into an FP32 embedding.

This is a checkpoint conversion over the complete vocabulary. The unfused
embedding is still needed for the residual. There is no recurrent state
or prompt input in this conversion.
"""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .weight_cache import DEFAULT_ROOT, _location, _stamp

ROWS = 8192
PARTS = 16


def _parts(y):
    z, x, b, c, dt = y.split((4096, 4096, 1024, 1024, 64), dim=1)
    parts = [t.view(len(y), 4, -1) for t in (z, x, b, c, dt)]
    parts[-1] = torch.nn.functional.pad(parts[-1], (0, 16))
    return torch.cat(parts, dim=2).transpose(0, 1).contiguous().view(4, -1, 32)


def _cached(entry):
    if not entry.exists():
        return None
    path = entry / "input.safetensors"
    manifest = entry / "stamp.json"
    if entry.is_symlink() or manifest.is_symlink() or json.loads(manifest.read_bytes()) != [entry.name, _stamp(path)]:
        raise OSError("Changed folded embedding cache entry")
    with safe_open(path, framework="pt") as f:
        return f.get_tensor("projection")


@torch.inference_mode()
def tables(snapshot):
    start = time.monotonic()
    cfg = json.loads((snapshot / "config.json").read_bytes())
    assert cfg["hybrid_override_pattern"][0] == "M" and cfg["vocab_size"] == ROWS * PARTS
    files = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]

    def read(key):
        with safe_open(snapshot / files[key], framework="pt") as f:
            return f.get_tensor(key)

    root = os.getenv("CASCADE_WEIGHT_CACHE", DEFAULT_ROOT)
    eps = float(cfg["layer_norm_epsilon"])
    embeddings = read("backbone.embeddings.weight")
    gain = read("backbone.layers.0.norm.weight").float()
    weights = read("backbone.layers.0.mixer.in_proj.weight").float()
    assert embeddings.shape == (131072, 2688) and weights.shape == (10304, 2688)
    for i, rows in enumerate(embeddings.split(ROWS)):
        entry = None
        if root and root != "0":
            entry = _location(root, snapshot, i, f"embedded-projection-v1-{eps}", "fp32")
        result = _cached(entry) if entry is not None else None
        if result is None:
            x = rows.float()
            # Preserve the reference RMS multiplication order.
            norm = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * gain
            result = _parts(torch.nn.functional.linear(norm, weights))
            assert result.isfinite().all()
            if entry is not None and shutil.disk_usage(entry.parent).free > 16 * (1 << 30):
                with tempfile.TemporaryDirectory(dir=entry.parent) as tmp:
                    work = Path(tmp)
                    path = work / "input.safetensors"
                    save_file({"projection": result}, path)
                    (work / "stamp.json").write_text(json.dumps([entry.name, _stamp(path)]))
                    work.rename(entry)
        assert result.dtype == torch.float32 and tuple(result.shape) == (4, ROWS * 81, 32)
        print("Cascade folded input", i + 1, "of", PARTS, "elapsed", round(time.monotonic() - start, 3), flush=True)
        yield result


def upload_tables(mesh, snapshot):
    import ttnn

    device = []
    for data in tables(snapshot):
        # Keep individual mesh transfers below the successful expert shard
        # size. Each table still has 81 contiguous sticks per token.
        for part in data.chunk(4, dim=1):
            host = ttnn.from_torch(
                part.contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            if not device:
                print("Folded host shard", host.shape, flush=True)
            device.append(ttnn.to_device(host, mesh))
            ttnn.synchronize_device(mesh)
            if len(device) == 1:
                print("Folded mesh shard", device[0].shape, flush=True)
    assert len(device) == 64
    return device


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("snapshot", type=Path)
    args = a.parse_args()
    torch.set_num_threads(3)
    from ..reference.goldens import Checkpoint

    cpu = Checkpoint(args.snapshot)
    block = cpu.block(0)
    embed = cpu.weight("backbone.embeddings.weight")
    with torch.inference_mode():
        for i, t in enumerate(tables(args.snapshot)):
            rows = torch.arange(0, ROWS, 67)
            y = block.mixer.in_proj(block.norm(embed[rows + ROWS * i]))
            ref = _parts(y)
            got = t.view(4, ROWS, 81, 32)[:, rows].reshape_as(ref)
            delta = (ref - got).norm() / ref.norm()
            print(i, "relative", float(delta), flush=True)
            assert delta < 2e-6
