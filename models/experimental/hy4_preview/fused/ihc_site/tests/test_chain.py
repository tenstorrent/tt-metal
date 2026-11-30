# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The site chain (IhcSite.set_chain): a site program's reader also fetches, when its own work is done, the NEXT
site's constants and fn^T pages into an L1 buffer, and the next site's program reads them from there
(program(resident=True)) instead of fetching them at its start.

    pytest <this file> -x -k equal      one chip, 8 and 16 cores: pre of site 2 with a tail for site 0, post + pre of
                                        site 0 resident, post + pre of site 1 fetched (with a tail for site 2), post +
                                        pre of site 2 resident: every step bit-equal to the same steps of a site
                                        without a chain on a second copy of the streams
    pytest <this file> -x -k time       post + pre on 16 cores as traced replays: fetched, fetched with a tail,
                                        resident (a pair "fetched with a tail, then resident" per replay)

On the mock Galaxy the programs are built and compiled; nothing runs. Log lines start with HY4_IHC_SITE.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.ihc_site.op import SiteRef, _run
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


def _chained(device, cfg, K, next_site):
    site = _site(device, cfg, num_cores=K, sfpu_proj=True, fetch2=False, stream_table=False)
    pages = site.chain_bytes() // 4096
    buf = site._pages(torch.zeros(32, 32 * K * pages), ttnn.float32)
    site.set_chain(buf, 0, buf.buffer_address(), next_site)
    return site, buf


def _state(site, d_x, d_y, T):
    return (site.rows_to_torch(d_y, T), site.stat_to_torch(T), *site.coef_to_torch(T), site.streams_to_torch(d_x, T))


@pytest.mark.parametrize("K", [8, 16], ids=lambda k: f"K{k}")
def test_equal(device, K):
    cfg = IHCConfig(dim=C_HY4)
    T = 8
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(3)]
    x, f = _inputs(cfg, T, seed=8)
    plain = _site(device, cfg, num_cores=K, sfpu_proj=True, fetch2=False, stream_table=False)
    chained, buf = _chained(device, cfg, K, {2: 0, 1: 2}.get)
    t_plain, t_chain = plain.site_table(weights), chained.site_table(weights)
    x_plain, x_chain = plain.streams_to_device(x), chained.streams_to_device(x)
    d_f = plain.rows_to_device(f)
    chk = Checks(f"chain K{K}")
    # (site, post-mix first, resident): site 2's tail leaves site 0; site 1's tail leaves site 2
    for step, (index, post, resident) in enumerate(
        ((2, False, False), (0, True, True), (1, True, False), (2, True, True))
    ):
        y_plain = (
            plain.post_pre(x_plain, d_f, SiteRef(t_plain, index))
            if post
            else plain.pre(x_plain, SiteRef(t_plain, index))
        )
        y_chain = chained.empty_rows()
        _run(
            *chained.program(
                x_chain, f=d_f if post else None, params=SiteRef(t_chain, index), y=y_chain, resident=resident
            )
        )
        if MOCK:
            continue
        a, b = _state(plain, x_plain, y_plain, T), _state(chained, x_chain, y_chain, T)
        names = ("y", "1 / RMS(y)", "pre", "post", "streams")
        differ = [n for n, u, v in zip(names, a, b) if not torch.equal(u, v)]
        what = (
            "resident" if resident else "fetched" + (", with a tail" if chained.chain_next(index) is not None else "")
        )
        logger.info(
            f"HY4_IHC_SITE chain K{K} step {step} site {index} ({what}): differs from the site without a chain in: {differ or 'nothing'}"
        )
        chk.true(f"step {step} site {index} ({what}): bit-equal (differ: {differ})", not differ)
        chk.true(
            f"step {step}: y is finite and not zero", bool(torch.isfinite(b[0]).all()) and float(b[0].abs().max()) > 0
        )
        for t in (y_plain, y_chain):
            ttnn.deallocate(t)
    if not MOCK:
        chk.done()


def test_time(device):
    cfg = IHCConfig()
    K, T = 16, 8
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(2)]
    x, f = _inputs(cfg, T, seed=0)
    plain = _site(device, cfg, num_cores=K, sfpu_proj=True, fetch2=False, stream_table=False)
    chained, buf = _chained(device, cfg, K, {0: 1}.get)
    t_plain, t_chain = plain.site_table(weights), chained.site_table(weights)
    d_x, d_f, d_y = plain.streams_to_device(x), plain.rows_to_device(f * 1e-3), plain.empty_rows()
    run = lambda site, table, index, **kw: _run(*site.program(d_x, f=d_f, params=SiteRef(table, index), y=d_y, **kw))

    def pair():
        run(chained, t_chain, 0)  # (fetched, with a tail for site 1)
        run(chained, t_chain, 1, resident=True)

    programs = {
        "post_pre fetched": lambda: run(plain, t_plain, 1),
        "post_pre fetched, with a tail": lambda: run(chained, t_chain, 0),
        "the pair: post_pre fetched with a tail, then post_pre resident": pair,
    }
    if MOCK:
        for fn in programs.values():
            fn()
        return
    times = {}
    for name, fn in programs.items():
        t = tracing.traced_ms(device, fn)
        times[name] = 1e3 * t["replay_ms"]
        logger.info(
            f"HY4_IHC_SITE chain latency K{K} {name}: {times[name]:.1f} us per replay (rounds {[round(1e3 * v, 1) for v in t['rounds_ms']]})"
        )
    logger.info(
        f"HY4_IHC_SITE chain latency K{K}: the resident post_pre alone = the pair minus the program with a tail: "
        f"{times['the pair: post_pre fetched with a tail, then post_pre resident'] - times['post_pre fetched, with a tail']:.1f} us "
        f"(fetched: {times['post_pre fetched']:.1f})"
    )
