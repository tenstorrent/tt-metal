# scratch: ws_group (4 x 20 cores, 1 x 20 groups) with every expert's weights read from DRAM (wsrc "dram"), large M

import pytest
from loguru import logger

from models.demos.ws_expert.tests.test_ws_group import run_group
from models.demos.ws_expert.ws_group import GCfg


@pytest.mark.parametrize("wsrc", ["dram", "l1"])
@pytest.mark.parametrize("M", [586, 2048, 8192, 31250])
def test_zz_group_dram(device, M, wsrc):
    nexp = 12 if M <= 8192 else 8
    cfg = GCfg(nexp=nexp, G=4, wsrc=wsrc, MMAX=M, T=max(8192, M))
    r = run_group(device, cfg, [M] * nexp)
    logger.info(
        f"ZZG {wsrc} M {M} nexp {nexp}: {r['per_expert']:.0f} cyc/expert ({r['per_expert'] / r['aiclk']:.1f} us), "
        f"util tile {100 * r['util_tile']:.1f}% (whole run {100 * r['util_all']:.1f}%), aiclk {r['aiclk']}, "
        f"pcc {[round(p, 5) for p in r['pcs']]}"
    )
    assert r["pcc"] > 0.999
