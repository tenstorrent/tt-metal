# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fn^T as BF16 pages in the site table (IhcSite(w_bf16=True), kernels/ihc_site.cpp HY4_IHC_W_BF16; fused/layer_attn
PLAN.md section 19.15): the checkpoint keeps fn as BF16, so the SFPU projection's fp32 pages (four per streams page)
hold BF16 values; stored as BF16 they are half the bytes a site core fetches, and they reach DEST through SrcA,
widened exactly. One chip, 16 cores, the Hy4 width, the site table in DRAM, three forms side by side:

    L1 form      the site's fp32 fn pages as L1 tensors (no fetch)
    fp32 table   the form the layers run: fp32 pages fetched from the DRAM table
    BF16 table   the same pages as BF16

  test_equal    pre, then post + pre on two more sites: y, the coefficient page, 1 / RMS and the streams of the BF16
                table BIT-EQUAL to the fp32 table's (the values in DEST are the same floats)
  test_time     pre and post + pre of each form as a trace; with the reader's and the writer's stamps
                (HY4_IHC_FETCH_STAMPS): the core's pages landed, the projection's partial seen, the mix's sum seen

    HY4_MOCK=1 run_in_ktree.sh mk8a_wbf16_mock <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mk8a_wbf16_equal <this file> -x -k equal
"""

import statistics

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.ihc_site.op import SiteRef, golden_pre
from models.experimental.hy4_preview.fused.ihc_site.tests.test_ihc_site import C_HY4, MOCK, Checks, _inputs, _random_params, _site
from models.experimental.hy4_preview.reference.ihc import IHCConfig

K, T = 16, 8
CYCLE_NS = 1e3 / 1350


def sites(device, cfg):
    """(the fp32-table site, the BF16-table site): the same cores, each with its own coefficient and statistic pages."""
    kw = dict(num_cores=K, per_row=2, origin=(5, 0), sfpu_proj=True)
    return _site(device, cfg, **kw), _site(device, cfg, w_bf16=True, **kw)


def test_equal(device):
    cfg = IHCConfig(dim=C_HY4)
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(3)]
    x, f = _inputs(cfg, T, seed=8)
    plain, bf16 = sites(device, cfg)
    tables = plain.site_table(weights), bf16.site_table(weights)
    assert tables[1].w.dtype == ttnn.bfloat16 and tables[0].w.dtype == ttnn.float32
    chk = Checks(f"w_bf16 C{C_HY4} K{K}")
    d_f = plain.rows_to_device(f)
    streams = [plain.streams_to_device(x), bf16.streams_to_device(x)]
    for step, index in enumerate((2, 0, 1)):
        got = []
        for site, table, d_x in zip((plain, bf16), tables, streams):
            d_y = site.pre(d_x, SiteRef(table, index)) if step == 0 else site.post_pre(d_x, d_f, SiteRef(table, index))
            if MOCK:
                continue
            got.append((site.rows_to_torch(d_y, T), site.stat_to_torch(T), site.coef_to_torch(T), site.streams_to_torch(d_x, T)))
            ttnn.deallocate(d_y)
        if MOCK:
            continue
        (y0, s0, c0, x0), (y1, s1, c1, x1) = got
        differ = [int((a != b).sum()) for a, b in ((y0, y1), (s0, s1), (c0[0], c1[0]), (c0[1], c1[1]), (x0, x1))]
        logger.info(
            f"HY4_IHC_SITE w_bf16 step {step} (site {index}, {'pre' if step == 0 else 'post + pre'}): elements that differ between the "
            f"BF16 table and the fp32 table: y {differ[0]} of {y0.numel()}, 1/RMS {differ[1]}, pre / post coefficients "
            f"{differ[2]} / {differ[3]}, streams {differ[4]} of {x0.numel()}"
        )
        chk.true(f"site {index}: the BF16 table bit-equal to the fp32 table", not any(differ))
        r_y, _, _, r_stat = golden_pre(cfg, *weights[index], x0 if step else x)
        chk.pcc(f"site {index}: y vs ref on the device's streams", r_y, y1)
    if not MOCK:
        chk.done()


def test_time(device):
    """us per program as a trace for the three forms, and the stamps of one launch of the two table forms."""
    from models.experimental.hy4_preview.fused.layer_common import transport as tp

    cfg = IHCConfig(dim=C_HY4)
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(2)]
    x, f = _inputs(cfg, T, seed=0)
    plain, bf16 = sites(device, cfg)
    tables = {"fp32 table": (plain, plain.site_table(weights)), "BF16 table": (bf16, bf16.site_table(weights))}
    local = plain.site_params(*weights[1])
    d_x, d_f, d_y = plain.streams_to_device(x), plain.rows_to_device(f * 1e-3), plain.empty_rows()
    programs = {"L1 form": (plain, local)}
    programs.update({name: (site, SiteRef(table, 1)) for name, (site, table) in tables.items()})
    out = {}
    for name, (site, params) in programs.items():
        for what, run in (("pre", lambda: site.pre(d_x, params, d_y)), ("post + pre", lambda: site.post_pre(d_x, d_f, params, d_y))):
            if MOCK:
                run()
                continue
            t = tracing.traced_ms(device, run)
            out[(name, what)] = 1e3 * t["replay_ms"]
            logger.info(f"HY4_IHC_SITE w_bf16 time K{K} {name}, {what}: {out[(name, what)]:.1f} us per replay (a trace of its own)")
    # the stamps: one more program per table form, built with them
    stamps = tp.core_buffer(device, plain.grid, 64, ttnn.uint32, width=16)
    address = stamps.buffer_address()
    for name, (site, table) in tables.items():
        site.fetch_stamps = address
        for _ in range(3):
            site.pre(d_x, SiteRef(table, 1), d_y)
        site.fetch_stamps = None
        if MOCK:
            continue
        ttnn.synchronize_device(device)
        words = ttnn.to_torch(stamps).to(torch.int64).reshape(-1, 16) & 0xFFFFFFFF
        signed = lambda a, b: ((int(a) - int(b) + (1 << 31)) % (1 << 32) - (1 << 31)) * CYCLE_NS / 1e3
        for i, what in ((1, "constants landed"), (2, "fn^T pages landed"), (4, "projection's partial seen"), (5, "mix's sum seen")):
            v = [signed(w[i], w[0]) for w in words[: len(site.cores)]]
            logger.info(f"HY4_IHC_SITE w_bf16 stamps K{K} {name}, pre, us after the core's reader started: {what}: min {min(v):.1f} median {statistics.median(v):.1f} max {max(v):.1f}")
        proj = [signed(w[4], w[2]) for w in words[: len(site.cores)]]
        logger.info(f"HY4_IHC_SITE w_bf16 stamps K{K} {name}: the projection's partial after the core's own pages: min {min(proj):.1f} median {statistics.median(proj):.1f} max {max(proj):.1f} us")
    if out:
        logger.info(
            f"HY4_IHC_SITE w_bf16 time K{K}: pre " + ", ".join(f"{n} {out[(n, 'pre')]:.1f}" for n in programs)
            + "; post + pre " + ", ".join(f"{n} {out[(n, 'post + pre')]:.1f}" for n in programs) + " us"
        )
