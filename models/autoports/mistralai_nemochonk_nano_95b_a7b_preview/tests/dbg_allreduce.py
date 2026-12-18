"""Bisect the all-reduce hang after gdp_prefill in the whole-model prefill (job model_prefill3)."""
import sys
import time

import torch

import ttnn

from ..tt import ckpt
from ..tt.common import all_reduce, close_mesh, open_mesh, replicate


ROWS = int(__import__("os").environ.get("DBG_ROWS", "96"))


def ok(mesh, what):
    x = ttnn.from_torch(torch.randn(1, 1, ROWS, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if False else ttnn.ReplicateTensorToMesh(mesh))
    t = time.time()
    y = all_reduce(x)
    ttnn.synchronize_device(mesh)
    print(f"[dbg] all_reduce ok after {what} ({time.time() - t:.2f}s)", flush=True)


def main():
    from ..tt import gdp, mqa

    mesh = open_mesh()
    try:
        ok(mesh, "open")
        b0 = ckpt.blocks()[0]
        st = gdp.allocate_gdp_state(mesh, [b0], 2)
        ok(mesh, "gdp state")
        mb = [b for b in ckpt.blocks() if b.mixer == "mqa"]
        mc = mqa.allocate_mqa_caches(mesh, mb, 64, 128)
        ok(mesh, "mqa caches")
        w = gdp.prepare_gdp_weights(mesh, b0)
        ok(mesh, "gdp weights")
        h = replicate(mesh, torch.randn(1, 1, 96, 3072) * 0.5)
        y = gdp.gdp_prefill(w, h, st[0], 0, 0, 90)
        ttnn.synchronize_device(mesh)
        print("[dbg] gdp_prefill done", y.shape, y.dtype, y.memory_config(), flush=True)
        ok(mesh, "gdp_prefill")
        z = all_reduce(y)
        ttnn.synchronize_device(mesh)
        print("[dbg] all_reduce(y) ok", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
