# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The site's fetch from the DRAM table in its other forms; the compute kernel is the one of the default form:
    fetch2    IhcSite(fetch2=True): each site core's reader takes the first half of its fn^T pages and its writer
              the second half, and every core reads its own copy of the site's constants page
    stream    IhcSite(stream_table=True): the table holds one run per (site, core) in the core's DRAM bank (the
              constants page, the norm's weight pages, the fn^T pages) and the reader takes it as packets of the
              largest size instead of one request per 4 KB page
    stream2   both: the stream table, the fn^T pages split between reader and writer

    pytest <this file> -x -k equal      one chip: pre of one site, post + pre of two more, each bit-equal to the default
                                        form's (y, 1 / RMS, coefficients, streams), 8 and 16 cores, SFPU projection
    pytest <this file> -x -k time       post + pre from DRAM as a traced replay, every form, 16 cores, and from L1

On the mock Galaxy the programs are built and compiled; nothing runs. Log lines start with HY4_IHC_SITE.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.ihc_site.op import SiteRef
from models.experimental.hy4_preview.fused.ihc_site.tests.test_ihc_site import (
    C_HY4,
    MOCK,
    TRACE_REGION_BYTES,
    Checks,
    _inputs,
    _random_params,
    _site,
)
from models.experimental.hy4_preview.reference.ihc import IHCConfig

pytestmark = pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES})


FORMS = {
    "fetch2": dict(fetch2=True),
    "stream": dict(stream_table=True),
    "stream2": dict(stream_table=True, fetch2=True),
}


def _state(site, d_x, d_y, T):
    return (
        site.rows_to_torch(d_y, T),
        site.stat_to_torch(T),
        *site.coef_to_torch(T),
        site.streams_to_torch(d_x, T),
    )


@pytest.mark.parametrize("K", [8, 16], ids=lambda k: f"K{k}")
@pytest.mark.parametrize("form", list(FORMS))
def test_equal(device, K, form):
    """Three sites in the table; pre of site 2, post + pre of site 0, post + pre of site 1: the form's fetch against
    the default fetch on a second copy of the streams, bit for bit."""
    cfg = IHCConfig(dim=C_HY4)
    T = 8
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(3)]
    x, f = _inputs(cfg, T, seed=8)
    one = _site(device, cfg, num_cores=K, sfpu_proj=True, fetch2=False, stream_table=False)
    two = _site(device, cfg, num_cores=K, sfpu_proj=True, **dict(dict(fetch2=False, stream_table=False), **FORMS[form]))
    t_one, t_two = one.site_table(weights), two.site_table(weights)
    assert t_two.stream == two.stream_table and (t_two.stream or t_two.const_copies == K)
    x_one, x_two = one.streams_to_device(x), two.streams_to_device(x)
    d_f = one.rows_to_device(f)
    chk = Checks(f"{form} K{K}")
    for step, index in enumerate((2, 0, 1)):
        if step == 0:
            y_one = one.pre(x_one, SiteRef(t_one, index))
            y_two = two.pre(x_two, SiteRef(t_two, index))
        else:
            y_one = one.post_pre(x_one, d_f, SiteRef(t_one, index))
            y_two = two.post_pre(x_two, d_f, SiteRef(t_two, index))
        if MOCK:
            continue
        a, b = _state(one, x_one, y_one, T), _state(two, x_two, y_two, T)
        names = ("y", "1 / RMS(y)", "pre", "post", "streams")
        differ = [n for n, u, v in zip(names, a, b) if not torch.equal(u, v)]
        chk.true(f"site {index}: bit-equal to the default fetch (differ: {differ or 'nothing'})", not differ)
        chk.true(
            f"site {index}: y is finite and not zero", bool(torch.isfinite(b[0]).all()) and float(b[0].abs().max()) > 0
        )
        # the second site object's post-mix must use the coefficients its own pre left
        for t in (y_one, y_two):
            ttnn.deallocate(t)
    if not MOCK:
        chk.done()


def test_time(device):
    """post + pre on 16 cores, SFPU projection, as traced replays: the site's data in L1, from DRAM with the default
    fetch, from DRAM with the two-processor fetch."""
    cfg = IHCConfig()
    K, T = 16, 8
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(2)]
    x, f = _inputs(cfg, T, seed=0)
    one = _site(device, cfg, num_cores=K, sfpu_proj=True, fetch2=False, stream_table=False)
    t_one = one.site_table(weights)
    local = one.site_params(*weights[1])
    d_x, d_f, d_y = one.streams_to_device(x), one.rows_to_device(f * 1e-3), one.empty_rows()
    programs = {
        "post_pre, site data in L1": lambda: one.post_pre(d_x, d_f, local, d_y),
        "post_pre, site data from DRAM": lambda: one.post_pre(d_x, d_f, SiteRef(t_one, 1), d_y),
        "pre, site data from DRAM": lambda: one.pre(d_x, SiteRef(t_one, 1), d_y),
    }
    for form, kw in FORMS.items():
        site = _site(device, cfg, num_cores=K, sfpu_proj=True, **dict(dict(fetch2=False, stream_table=False), **kw))
        table = site.site_table(weights)
        programs[f"post_pre, site data from DRAM, {form}"] = lambda s=site, t=table: s.post_pre(
            d_x, d_f, SiteRef(t, 1), d_y
        )
        programs[f"pre, site data from DRAM, {form}"] = lambda s=site, t=table: s.pre(d_x, SiteRef(t, 1), d_y)
    if MOCK:
        for run in programs.values():
            run()
        return
    for name, run in programs.items():
        t = tracing.traced_ms(device, run)
        logger.info(
            f"HY4_IHC_SITE fetch2 latency K{K} {name}: {1e3 * t['replay_ms']:.1f} us per replay "
            f"(rounds {[round(1e3 * v, 1) for v in t['rounds_ms']]})"
        )
