# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MX.1: moe_tail's owner-rows tail (MoEBlockConfig.shared_owner_tail, MOE_SHARED_OWNER_MOVE=fused) on the model's mesh
(resident runner, no model load): byte-equal to the all_to_all + to_layout + add path it replaces and to the host's
owner rows, deterministic, re-armed across calls, at chunks 8192 and 5120.
tests/moe_block/test_shared_owner_tail.py's check."""

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"


@mesh_parametrize(timeout_s=1500)
def test_moe_tail_owner_rows(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests.moe_block.test_shared_owner_tail import check_owner_tails

    for r in check_owner_tails(mesh_device):
        print(f"MX.1 moe_tail owner rows: {r}", flush=True)
