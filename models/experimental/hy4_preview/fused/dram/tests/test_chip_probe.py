# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What every chip of the 8x4 mesh says about where its DRAM banks and its worker columns are (fused/dram/links.py
takes it): the cluster descriptor's harvesting section, each chip's bank anchors on both NoCs, and the NoC 0 hop
counts from logical column 0 to every logical column and from logical row 0 to every row (the physical positions of
the logical grid). Mock or board; log lines start with HY4_DRAM."""

import json
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.tt import prefill_bridge as pb

galaxy = pytest.mark.parametrize("device_params, mesh_device", [(pb.device_params(), (8, 4))], indirect=True, ids=["8x4"])


@galaxy
def test_chip_probe(mesh_device):
    grid = mesh_device.compute_with_storage_grid_size()
    exp = ttnn._ttnn.multi_device.experimental
    rows, cols = tuple(mesh_device.shape)
    logger.info(f"HY4_DRAM probe grid {grid.x}x{grid.y} device ids {list(mesh_device.get_device_ids())}")
    try:
        path = ttnn.cluster.serialize_cluster_descriptor()
        text = Path(path).read_text()
        logger.info(f"HY4_DRAM probe cluster descriptor {path}")
        at = text.find("harvesting:")
        for line in text[at:].splitlines():
            logger.info(f"HY4_DRAM probe cd| {line}")
    except Exception as e:  # noqa: BLE001 (a probe: say what the build cannot tell)
        logger.info(f"HY4_DRAM probe: no cluster descriptor ({e})")
    out = {}
    for r in range(rows):
        for c in range(cols):
            coord = ttnn.MeshCoordinate(r, c)
            rec = {"id": int(mesh_device.get_device_id(coord))}
            for name, noc in (("noc0", ttnn.NOC.NOC_0), ("noc1", ttnn.NOC.NOC_1)):
                a = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(noc, coord)
                a = [a[b] for b in sorted(a)] if isinstance(a, dict) else list(a)
                rec[name] = [(v.x, v.y) for v in a]
            o = ttnn.CoreCoord(0, 0)
            rec["col_hops"] = [
                int(exp.get_worker_noc_hop_distance(mesh_device, coord, o, ttnn.CoreCoord(x, 0), ttnn.NOC.NOC_0))
                for x in range(grid.x)
            ]
            rec["row_hops"] = [
                int(exp.get_worker_noc_hop_distance(mesh_device, coord, o, ttnn.CoreCoord(0, y), ttnn.NOC.NOC_0))
                for y in range(grid.y)
            ]
            out[f"{r},{c}"] = rec
            logger.info(f"HY4_DRAM probe chip ({r}, {c}) {json.dumps(rec)}")
