# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf harness for swa_halo_attention (run with run_safe_pytest.sh --profile): the golden perf chunk (slot 1, start
5120, end 10240), compiled once, then N_CALLS measured calls; read DEVICE KERNEL DURATION per chip from the CSV."""

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.helpers import Case, call
from ttnn.operations.swa_halo_attention import swa_halo_attention

N_CALLS = 5

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_swa_halo_attention_perf(mesh_device):
    case = Case(mesh_device, seed=0, **GOLDEN_CHUNK)
    for _ in range(N_CALLS + 1):
        out = call(swa_halo_attention, case)
        ttnn.deallocate(out)
    ttnn.synchronize_device(mesh_device)
