# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Coordinator domain sweep: whole-op device time on several chunk geometries (run under --profile).
Per chunk: 1 warm-up call + CALLS measured calls, in CHUNKS order; summarize with chunk_summary.py."""
import pytest
import ttnn

from eval.golden_tests.swa_halo_attention.helpers import Case, call
from ttnn.operations.swa_halo_attention import swa_halo_attention

CHUNKS = [(1, 5120, 10240), (1, 0, 5120), (0, 1280, 6400), (1, 5120, 9120)]
CALLS = 4

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_chunk_perf(mesh_device):
    for slot, start, end in CHUNKS:
        case = Case(mesh_device, seed=0, slot=slot, start=start, end=end)
        for _ in range(CALLS + 1):
            out = call(swa_halo_attention, case)
            ttnn.deallocate(out)
        ttnn.synchronize_device(mesh_device)
