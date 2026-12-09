# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2): several dense2 device checks on ONE open of the full 4x8 mesh (fabric ring, as in decode), so that each needs one audited reset.

test_d2_timed    : test_dense2_mhc.test_d2_mhc_us (mHC front variants, traced us) then test_dense2_router.test_d2_router (router RBANK bits + us)
test_d2_prof_all : test_dense2_mhc.test_d2_mhc_prof (front zones) then test_dense2_prof.test_dense2_prof (af / wo / router + shared zones)
test_d2_j2       : test_dense2_rarms.test_d2_rarms (router weight-stream arms: bits + us) then test_dense2_prec.test_d2_prec (format cuts)
test_d2_j2_prof  : test_dense2_rarms.test_d2_rarms_prof (router arms, zones per core)
test_d2_j3 / _prof: min-byte front, indexer select, router arms (bits + us) / min-byte zones
test_d2_v1_prof  : fused min-byte front + indexer select under the profiler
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


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_d2_j2(mesh_device):
    """router weight-stream arms (test_dense2_rarms.test_d2_rarms) then the weight-format cuts (test_dense2_prec.test_d2_prec); D2_PARTS"""
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_prec as C
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_rarms as A

    parts = os.environ.get("D2_PARTS", "rarms,prec").split(",")
    err = []
    for name, fn in (("rarms", A.test_d2_rarms), ("prec", C.test_d2_prec)):
        if name in parts:
            try:
                fn(mesh_device)
            except Exception as e:  # keep going: the next part's numbers are independent
                import traceback

                traceback.print_exc()
                err.append(f"{name}: {e!r}")
    assert not err, err


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_j2_prof(mesh_device):
    """router arms under the device profiler (test_dense2_rarms.test_d2_rarms_prof)"""
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_rarms as A

    A.test_d2_rarms_prof(mesh_device)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_d2_j3(mesh_device):
    """min-byte attention front (test_dense2_minbyte.test_d2_minbyte), indexer select (test_dense2_sel.test_d2_sel), then router arms
    (D2A_ARMS, e.g. layout + bfp8); D2_PARTS"""
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_minbyte as B
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_rarms as A
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_sel as S

    parts = os.environ.get("D2_PARTS", "minbyte,sel,rarms").split(",")
    err = []
    for name, fn in (("minbyte", B.test_d2_minbyte), ("sel", S.test_d2_sel), ("rarms", A.test_d2_rarms)):
        if name in parts:
            try:
                fn(mesh_device)
            except Exception as e:
                import traceback

                traceback.print_exc()
                err.append(f"{name}: {e!r}")
    assert not err, err


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_j3_prof(mesh_device):
    """min-byte attention front under the device profiler (test_dense2_minbyte.test_d2_minbyte_prof)"""
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_minbyte as B

    B.test_d2_minbyte_prof(mesh_device)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_v1_prof(mesh_device):
    """under the device profiler: the fused min-byte front (test_dense2_minbyte.test_d2_mbfused with D2F_PROF=1: deployed, 3-program and
    fused, eager) then the indexer select against the deployed pair (test_dense2_sel.test_d2_sel_prof); D2_PARTS picks (mbf,sel)
    """
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_minbyte as B
    from models.demos.blackhole.deepseek_v41_flash.tests import test_dense2_sel as S

    os.environ["D2F_PROF"] = "1"
    parts = os.environ.get("D2_PARTS", "mbf,sel").split(",")
    err = []
    for name, fn in (("mbf", B.test_d2_mbfused), ("sel", S.test_d2_sel_prof)):
        if name in parts:
            try:
                fn(mesh_device)
            except Exception as e:
                import traceback

                traceback.print_exc()
                err.append(f"{name}: {e!r}")
    assert not err, err
