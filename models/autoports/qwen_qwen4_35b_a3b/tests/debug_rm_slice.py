#!/usr/bin/env python3
"""Is a 1-column ROW_MAJOR ttnn.slice correct on both chips? (the QSA top-k threshold read through one gave other
values on chip 1). Patterns used by tt/prefill.py: cols(to_layout(x, RM), c, c + 1) for fp32 / bf16 at several
widths, offsets and row counts; reports wrong elements per chip vs torch.
Run through tools/devjob.sh: python -u tests/debug_rm_slice.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402


def main():
    md = open_q4_mesh()
    torch.manual_seed(0)
    bad_any = False
    try:
        for dt, tdt in ((ttnn.float32, torch.float32), (ttnn.bfloat16, torch.bfloat16)):
            for W, rows, c0, c1 in (
                (32, 128, 0, 1),
                (32, 128, 1, 2),
                (32, 128, 3, 4),
                (32, 2560, 3, 4),
                (128, 2560, 127, 128),
                (128, 128, 127, 128),
                (32, 4096, 31, 32),
                (64, 512, 5, 6),
                (32, 128, 0, 4),
            ):
                x = torch.randn(1, 1, rows, W).to(tdt)
                xd = ttnn.from_torch(
                    x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
                )
                rm = ttnn.to_layout(xd, ttnn.ROW_MAJOR_LAYOUT)
                s = ttnn.slice(rm, [0, 0, 0, c0], [1, 1, rows, c1])
                st = ttnn.to_layout(s, ttnn.TILE_LAYOUT)
                ref = x[..., c0:c1].float()
                res = []
                for name, t in (("rm", s), ("tile", st)):
                    for ch, d in enumerate(ttnn.get_device_tensors(t)):
                        o = ttnn.to_torch(d).float()[..., : c1 - c0]
                        nb = int((o != ref).sum())
                        bad_any |= nb > 0
                        res.append(f"{name} chip{ch} wrong {nb}")
                print(f"[slice] {dt} W={W} rows={rows} cols [{c0},{c1}): " + ", ".join(res), flush=True)
    finally:
        ttnn.close_mesh_device(md)
    print("ALL CORRECT" if not bad_any else "WRONG VALUES FOUND", flush=True)


if __name__ == "__main__":
    main()
