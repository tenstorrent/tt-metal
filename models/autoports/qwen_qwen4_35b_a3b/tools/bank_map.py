# SPDX-License-Identifier: Apache-2.0
"""Per-chip DRAM bank -> worker map probe (docs/HC_MIX.md, "bank map per chip").
Opens the 1x2 mesh, then each chip as a 1x1 submesh, and prints for NOC0 / NOC1 the optimal logical worker per
DRAM bank, plus the virtual NOC coords of a few logical cores (translated coordinates hide harvesting).
Usage: python tools/bank_map.py"""
import os
import sys

import ttnn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def show(tag, d):
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        opt = d.get_optimal_dram_bank_to_logical_worker_assignment(noc)
        print(f"{tag} {noc}: bank -> logical worker", [(c.x, c.y) for c in opt])
    print(
        f"{tag} virtual coords of logical (0,0) (10,0) (0,9) (10,9):",
        [
            (v.x, v.y)
            for v in (
                d.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in ((0, 0), (10, 0), (0, 9), (10, 9))
            )
        ],
    )


def main():
    from tt.fused.common import open_q4_mesh

    md = open_q4_mesh()
    try:
        show("mesh", md)
        for col in range(2):
            sub = md.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, col))
            show(f"chip{col}", sub)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
