# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared device parametrization for the M4 prefill silicon tests: one SP8 x TP1 stage on an (8, 1) Y-torus ring."""

import pytest

from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params

RING_8X1 = pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)


def pcc_report(name, ref, got, bar):
    """(ok, pcc) with PCC and rel-L2 logged."""
    from loguru import logger

    from models.common.utility_functions import comp_pcc

    ref, got = ref.float(), got.float()
    ok, pcc = comp_pcc(ref, got, bar)
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    logger.info(f"{name}: PCC {pcc:.6f} rel_L2 {rel:.5f} (bar PCC {bar})")
    return ok, pcc
