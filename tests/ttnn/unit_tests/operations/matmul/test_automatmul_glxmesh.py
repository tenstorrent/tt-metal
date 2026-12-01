# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GLX (2026-11-27): automatmul.matmul (no fused collectives) on Blackhole Galaxy meshes: the whole 8 x 4 mesh and a
1 x 8 row, one SPMD program over every chip (the dies share the translated logical-to-NoC map), replicated /
column- / row-parallel weights. Skipped off a Galaxy."""
import os
import sys

import pytest
import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_automatmul import test_automatmul_mesh as _mesh_case  # noqa: E402


def _galaxy():
    try:
        return "GALAXY" in str(ttnn.cluster.get_cluster_type()).upper()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _galaxy(), reason="Blackhole Galaxy only")
@pytest.mark.parametrize("mesh_device", [(8, 4), (1, 8)], indirect=True)
@pytest.mark.parametrize("shard", [None, 1, 0], ids=["replicated", "column_parallel", "row_parallel"])
@pytest.mark.parametrize("M", [1, 128, 1024])
def test_automatmul_galaxy_mesh(mesh_device, shard, M):
    _mesh_case(mesh_device, shard, M)
