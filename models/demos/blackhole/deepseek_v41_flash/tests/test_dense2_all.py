# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2): several dense2 device checks on ONE open of the full 4x8 mesh (fabric ring, as in decode), so that each needs one audited reset.

test_d2_timed    : test_dense2_mhc.test_d2_mhc_us (mHC front variants, traced us) then test_dense2_router.test_d2_router (router RBANK bits + us)
test_d2_prof_all : test_dense2_mhc.test_d2_mhc_prof (front zones) then test_dense2_prof.test_dense2_prof (af / wo / router + shared zones)
Env: as the tests called.
"""

import os

for _k, _v in (("DSV41_ROUTER", "fused2"), ("DSV41_ROUTER_S", "5")):  # tt/router.py reads DSV41_ROUTER_S at import
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402

DEV = dict(l1_small_size=16384, fabric_config=ttnn.FabricConfig.FABRIC_1D_RING, trace_region_size=200_000_000)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_timed(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_mhc as M
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_router as R

    parts = os.environ.get("D2_PARTS", "mhc,router").split(",")
    if "mhc" in parts:
        M.test_d2_mhc_us(mesh_device)
    if "router" in parts:
        R.test_d2_router(mesh_device)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_prof_all(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_mhc as M
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_prof as P

    parts = os.environ.get("D2_PARTS", "mhc,dense").split(",")
    if "mhc" in parts:
        M.test_d2_mhc_prof(mesh_device)
    if "dense" in parts:
        P.test_dense2_prof(mesh_device)
