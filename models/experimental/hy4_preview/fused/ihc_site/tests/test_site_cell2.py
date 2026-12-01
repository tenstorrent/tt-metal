# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The two RESIDENT iHC sites a decode layer runs on the root chip, on ONE chip, in the forms of the serving launch
(goal50/engine/r25/set.env on the trunk: HY4_SITE_SPLIT=1, HY4_SITE_SPLIT_OS=np, HY4_SITE_PAD_P1=3328, HY4_LINK2=4,
HY4_MLP_LINK2=2; the MLP program's resident site is fused/model's default):

    U   the MLP program's site (fused/layer_mlp MlpLayer._site_program / _place_resident): resident, UNSPLIT, its three
        data buffers as program buffers behind its own (a fetch before it writes them there: P2's riding fetch in the
        layer, a program of its own here), ``terms="relay"``: 8 other cores bring the next attention site's fn^T into
        the chain's range and the site's compute kernel turns them into that site's terms when its own work is done;
    S   P1's site (fused/layer_attn AttnLayer.p1): resident, SPLIT, on the terms U left, pad HY4_SITE_PAD_P1.

Both hand x to TWO sender cores (NormOut(sender2=): the broadcast over the fabric's two links) and leave the op's own
stamps (NormOut(stamps=): the root writer's start and the moment it made the op ready). A cycle is: the fetch of U's
data, U, S; site table entries 1 (U) and 2 (S), the chain's rule of the layer (an odd entry leaves the next one).

    test_site_cell2   one device session:
        1. the cycle once, eager: everything it leaves (x in both stagings, xn, y, the streams, the coefficient and
           statistic pages, the chain's range, status and gather words 0) against a SAVED run in every bit
           (``<HY4_SITE_CELL2_GOLDEN>/site_cell2_n<N>.pt``, N = the cycles run so far; written only with
           HY4_SITE_CELL2_SAVE=1);
        2. (HY4_SITE_CELL2_SINGLES > 0) the cycle captured as one trace; HY4_SITE_CELL2_SAMPLES samples of
           HY4_SITE_CELL2_SINGLES blocking replays with the stamps read after each: a sample is the median of U's
           "start -> x staged" plus the median of S's; then per sample HY4_SITE_CELL2_REPLAYS replays of the cycle
           behind one wait and as many of the fetch alone (a second trace): the two sites' programs, whole, as the
           difference; then the state again against the saved run of that many cycles.

Lines start with HY4_SITE_CELL2; the last ones are, per sample, ``HY4_SITE_CELL2 sample us=<U staged + S staged>``
and once ``HY4_SITE_CELL2 staged us=<the median sample>``. On the mock the programs are compiled and placed; nothing
runs. For a host that keeps the device open the steps are functions: inputs(), build(), cycle(), read_state(),
read_stamps(), against_saved().
"""

from __future__ import annotations

import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite, NormOut, SiteRef, _run
from models.experimental.hy4_preview.fused.ihc_site.tests.test_ihc_site import (
    MOCK,
    TRACE_REGION_BYTES,
    _inputs,
    _random_params,
)
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_mlp import site_fetch as sf
from models.experimental.hy4_preview.reference.ihc import IHCConfig

pytestmark = pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES})

# the serving launch's build switches of the site (read by IhcSite when it is made); a caller's own values stand
SERVING_ENV = {"HY4_SITE_SPLIT_OS": "np", "HY4_SITE_PAD_P1": "3328"}
SITE = dict(num_cores=16, origin=(5, 0), per_row=2, cb_base=32)  # fused/layer_attn/program.py SITE
RELAYS = [(4, 6), (4, 7), (4, 8), (4, 9), (5, 8), (6, 8), (11, 8), (11, 9)]  # fused/layer_mlp ROOT_REDUCE (8)
SENDER, SENDER2 = (6, 9), (7, 9)
T = 8
U_INDEX, S_INDEX = 1, 2
W_STAMP_U, W_STAMP_S = tp.W_STAMP, tp.W_STAMP + 2
CYCLE_NS = 1e3 / 1350  # the wall clock counts AICLK cycles (1350 MHz)

SINGLES = int(os.environ.get("HY4_SITE_CELL2_SINGLES", "32"))
REPLAYS = int(os.environ.get("HY4_SITE_CELL2_REPLAYS", "100"))
SAMPLES = int(os.environ.get("HY4_SITE_CELL2_SAMPLES", "9"))
GOLDEN = os.environ.get("HY4_SITE_CELL2_GOLDEN", "")
SAVE = os.environ.get("HY4_SITE_CELL2_SAVE", "0") == "1"
TENSORS = ("x1", "x2", "xn", "y", "streams", "coef", "stat", "chain")
# HY4_SITE_ROWS4=1 (op.py; A MEASUREMENT ONLY: the sites without their sweeps of token rows 4..7): the state is compared
# with the saved run's on TOKEN ROWS 0..3 only (rows0_masks), and what differs elsewhere is counted and said.
ROWS4 = os.environ.get("HY4_SITE_ROWS4") == "1"


def rows0_masks(c, state):
    """Per tensor of TENSORS a bool mask of its values that belong to token rows 0..3 (the G = 0 cells of
    kernels/ihc_sfpu.hpp) or to no token row at all (constants, weights): what a site without its sweeps of token
    rows 4..7 must still leave as the full site does.
      x1, x2      [8, 32] BF16 row tiles (256 values: 8 rows x 16 columns, twice): the first 4 rows of each half
      xn, y, streams   page matrices [32, .]: matrix row R is token row R % 8
      coef        cell 2 o + g and every cell of the slot's second half is lane set g: the even columns
      stat        1 / RMS of token rows 0..3: unit 0 of each core's page (rows 0..3, the even columns of face 0); the
                  rest of the page is what DEST held (nobody reads it)
      chain       per core [constants | py norm-weight pages | 4 px pages]: the last as U's tail leaves it: G pages
                  2 t + g (g = 0: whole), the partials page 2 px (face 1, units 0..3: matrix rows 0..7, columns
                  16..31), then the rest of fn^T (whole)."""
    site = c.site
    K, px, py = site.K, site.px, site.py
    masks = {}
    for name in ("x1", "x2"):
        t = state[name]
        v = torch.arange(t.shape[-1])
        masks[name] = (((v % 128) // 16) < 4).expand(t.shape).clone()
    for name in ("xn", "y", "streams"):
        t = state[name]
        r = torch.arange(t.shape[-2])
        masks[name] = ((r % 8) < 4)[:, None].expand(t.shape).clone()
    t = state["coef"]
    masks["coef"] = (torch.arange(t.shape[-1]) % 2 == 0).expand(t.shape).clone()
    t = state["stat"]
    col = torch.arange(t.shape[-1])
    row = torch.arange(t.shape[-2])
    masks["stat"] = ((row < 4)[:, None] & ((col % 32 < 16) & (col % 2 == 0))[None, :]).expand(t.shape).clone()
    t = state["chain"]
    pages = site.chain_bytes() // 4096
    assert t.shape[-1] == 32 * K * pages and pages == 1 + py + 4 * px, (tuple(t.shape), K, pages)
    col = torch.arange(t.shape[-1])
    row = torch.arange(t.shape[-2])
    q = (col // 32) % pages - (1 + py)  # the page of the last region (negative: constants, norm weight)
    in_page = col % 32
    whole = (q < 0) | ((q < 2 * px) & (q % 2 == 0)) | (q > 2 * px)
    part = (q == 2 * px) & (in_page >= 16)
    masks["chain"] = (whole[None, :] | (part[None, :] & (row < 8)[:, None])).expand(t.shape).clone()
    return masks


def inputs():
    """(cfg, x [T, 4, C], F [T, C], the site table's weights and norm weights: 3 entries)."""
    cfg = IHCConfig()
    x, f = _inputs(cfg, T, seed=0)
    f = (f * 1e-3).to(torch.bfloat16).float()  # small, so the replayed post-mixes keep the streams finite
    g = torch.Generator().manual_seed(11)
    gammas = [(1.0 + 0.2 * torch.randn(cfg.dim, generator=g)).to(torch.bfloat16).float() for _ in range(3)]
    weights = [_random_params(cfg, 0.01, seed=40 + i) for i in range(3)]
    return cfg, x, f, weights, gammas


def build(device):
    """The site with its tensors and the three programs of a cycle (built once: every run is the same program)."""
    for key, value in SERVING_ENV.items():
        os.environ.setdefault(key, value)
    cfg, x, f, weights, gammas = inputs()
    site = IhcSite(device, cfg, f_dtype=ttnn.bfloat16, **SITE)
    K = site.K
    assert not set(RELAYS + [SENDER, SENDER2]) & {(c.x, c.y) for c in site.cores}
    pages = site.chain_bytes() // 4096
    buf = site._pages(torch.zeros(32, 32 * K * pages), ttnn.float32)
    site.set_chain(buf, 0, buf.buffer_address(), lambda index: index + 1 if index % 2 == 1 else None)
    site.split = True
    table = site.site_table(weights, gammas=gammas)
    words = tp.core_buffer(device, tp.grid_set(device), 4 * tp.WORDS, ttnn.uint32, width=tp.WORDS)
    staging = tp.core_buffer(device, [SENDER], 2 * 8 * cfg.dim)
    staging2 = tp.core_buffer(device, [SENDER2], 8 * cfg.dim)
    xn = site.empty_rows(ttnn.bfloat16)
    w = words.buffer_address()

    def noc(core):
        p = device.worker_core_from_logical_core(ttnn.CoreCoord(*core))
        return p.x | (p.y << 16)

    def norm(stamp_word):
        return NormOut(
            gamma=None,
            xn=xn,
            sender=noc(SENDER),
            staging=staging.buffer_address(),
            ready=w + 4 * tp.W_READY,
            ready_bit=1,
            gather=w + 4 * tp.W_GATHER,
            status=w + 4 * tp.W_STATUS,
            wait_limit=20_000_000,
            stamps=w + 4 * stamp_word,
            sender2=noc(SENDER2),
            staging2=staging2.buffer_address(),
            ready2=w + 4 * tp.W_READY,
            ready_bit2=1,
            split=K // 2,
        )

    d_x = site.streams_to_device(x)
    d_y = site.empty_rows()
    d_f = site.rows_to_device(f, ttnn.bfloat16)
    c = SimpleNamespace(
        device=device, site=site, table=table, buf=buf, words=words, staging=staging, staging2=staging2, xn=xn,
        d_x=d_x, d_y=d_y, d_f=d_f,
    )
    # the coefficient state a first post-mix needs: a fetched pre-mix of entry 0 (no tail: entry 0 leaves nothing)
    c.first = site.program(d_x, params=SiteRef(table, 0), y=d_y, norm_out=norm(W_STAMP_U))
    # ---- U (fused/layer_mlp MlpLayer._site_program, _place_resident)
    nxt = site.chain_next(U_INDEX)
    assert nxt == S_INDEX and 0 <= nxt < table.sites
    u_io, u_desc = site.program(
        d_x,
        f=d_f,
        params=SiteRef(table, U_INDEX),
        y=d_y,
        norm_out=norm(W_STAMP_U),
        resident=True,
        terms="relay",
        pad=site.pads["mlp"],
    )
    b = site.cb_base
    ids = (b + 5, b + 10, b + 2)  # CB_CONST, CB_GAMMA, CB_W of fused/ihc_site op.py
    by_id = {int(cb.format_descriptors[0].buffer_index): cb for cb in u_desc.cbs}
    sizes = (sf.PAGE, site.py * sf.PAGE, 4 * site.px * sf.PAGE)
    assert [by_id[i].total_size for i in ids] == list(sizes), [by_id[i].total_size for i in ids]
    resident = [
        ttnn.CBDescriptor(
            total_size=by_id[i].total_size, core_ranges=site.grid, format_descriptors=list(by_id[i].format_descriptors)
        )
        for i in ids
    ]
    u_desc.cbs = [cb for cb in u_desc.cbs if int(cb.format_descriptors[0].buffer_index) not in ids]
    ends = sf.cb_ends(u_desc)
    c.offset = max(ends.get((core.x, core.y), 0) for core in site.cores)
    u_desc.cbs = list(u_desc.cbs) + resident
    fetch = sf.SiteFetch(device, site, table)
    u_io = list(u_io) + list(
        fetch.append_relay(u_desc, nxt, site.chain["address"], RELAYS, hold_us=0.0, done=site.sem_base + 1)
    )
    c.u = (u_io, u_desc)
    c.fetch = fetch.own_descriptor(U_INDEX, c.offset)
    # ---- S (fused/layer_attn AttnLayer.p1: resident, split, no terms, its pad)
    c.s = site.program(
        d_x,
        f=d_f,
        params=SiteRef(table, S_INDEX),
        y=d_y,
        norm_out=norm(W_STAMP_S),
        resident=True,
        split=True,
        terms=None,
        pad=site.pads["p1"],
    )
    return c


def fetch_only(c):
    _run(*c.fetch)


def cycle(c):
    """One layer's worth: the fetch of U's data, U (its tail leaves S's terms), S."""
    _run(*c.fetch)
    _run(*c.u)
    _run(*c.s)


def _words(c):
    wd = ttnn.to_torch(c.words).reshape(-1, tp.WORDS).to(torch.int64) & 0xFFFFFFFF
    grid = c.device.compute_with_storage_grid_size()
    root = c.site.cores[0]
    return wd[root.y * grid.x + root.x]


def read_stamps(c):
    """(U, S): us from the root writer's start to the op made ready, of the last run of each."""
    row = _words(c)
    us = lambda word: ((int(row[word + 1]) - int(row[word])) & 0xFFFFFFFF) * CYCLE_NS / 1e3  # noqa: E731
    return us(W_STAMP_U), us(W_STAMP_S)


def read_state(c):
    row = _words(c)
    return dict(
        x1=ttnn.to_torch(c.staging),
        x2=ttnn.to_torch(c.staging2),
        xn=ttnn.to_torch(c.xn),
        y=ttnn.to_torch(c.d_y),
        streams=ttnn.to_torch(c.d_x),
        coef=ttnn.to_torch(c.site.coef),
        stat=ttnn.to_torch(c.site.stat),
        chain=ttnn.to_torch(c.buf),
        status=int(row[tp.W_STATUS]),
        gather=int(row[tp.W_GATHER]),
    )


def _bits(t):
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype in (torch.float32, torch.int32, torch.uint32):
        return t.view(torch.int32)
    if t.dtype == torch.float64:
        return t.view(torch.int64)
    return t


def against_saved(label, name, state, c=None):
    """True when everything the cycles left is the saved run's in every bit (or was saved now). HY4_SITE_ROWS4=1 (with
    ``c``): true when the values of token rows 0..3 are (rows0_masks)."""
    assert GOLDEN, "HY4_SITE_CELL2_GOLDEN is not set"
    assert (state["status"], state["gather"]) == (0, 0), f"{label}: status {state['status']:#x} gather {state['gather']:#x}"
    got = {k: state[k].detach().clone() for k in TENSORS}
    path = os.path.join(GOLDEN, f"{name}.pt")
    if not os.path.exists(path):
        assert SAVE, f"{path}: no saved run (HY4_SITE_CELL2_SAVE=1 writes one)"
        os.makedirs(GOLDEN, exist_ok=True)
        torch.save(got, path)
        logger.info(f"HY4_SITE_CELL2 {label}: the state saved to {path}")
        return True
    ref = torch.load(path)
    if ROWS4:
        assert c is not None and not SAVE
        masks = rows0_masks(c, got)
        counts, rest = {}, {}
        for k in TENSORS:
            assert ref[k].dtype == got[k].dtype and ref[k].shape == got[k].shape, (k, ref[k].dtype, got[k].dtype)
            differ = _bits(ref[k]) != _bits(got[k])
            counts[k] = int((differ & masks[k]).sum())
            rest[k] = (int((differ & ~masks[k]).sum()), int((~masks[k]).sum()))
        finite = {k: bool(torch.isfinite(got[k].float()).all()) for k in TENSORS}
        logger.info(
            f"HY4_SITE_CELL2 {label} [HY4_SITE_ROWS4: token rows 0..3 against the saved run's]: values of token rows "
            "0..3 that differ in a bit: "
            + ", ".join(f"{k} {counts[k]} of {int(masks[k].sum())}" for k in TENSORS)
            + "; the other values (token rows 4..7, scratch) that differ: "
            + ", ".join(f"{k} {rest[k][0]} of {rest[k][1]}" for k in TENSORS)
            + "; not finite: "
            + (", ".join(k for k in TENSORS if not finite[k]) or "none")
        )
        return not any(counts.values())
    counts = {}
    for k in TENSORS:
        assert ref[k].dtype == got[k].dtype and ref[k].shape == got[k].shape, (k, ref[k].dtype, got[k].dtype)
        counts[k] = int((_bits(ref[k]) != _bits(got[k])).sum())
    finite = all(bool(torch.isfinite(got[k].float()).all()) for k in TENSORS)
    logger.info(
        f"HY4_SITE_CELL2 {label}: values that differ in a bit from the saved run's: "
        + ", ".join(f"{k} {counts[k]} of {got[k].numel()}" for k in TENSORS)
        + ("" if finite else " (NOT ALL FINITE)")
    )
    return not any(counts.values())


def _capture(device, fn):
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            fn()
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)
    except BaseException:
        ttnn.release_trace(device, tid)
        raise
    return tid


def test_site_cell2(device):
    c = build(device)
    _run(*c.first)
    cycle(c)
    logger.info(
        f"HY4_SITE_CELL2 forms: U = entry {U_INDEX}, resident unsplit, terms by a relay of {len(RELAYS)} cores, pad "
        f"{c.site.pads['mlp']}, its data at {c.offset} B of the site cores' buffers; S = entry {S_INDEX}, resident split, "
        f"pad {c.site.pads['p1']}; split_os {os.environ.get('HY4_SITE_SPLIT_OS')}; two sender cores; {c.site.K} site cores"
    )
    if MOCK:
        logger.info("HY4_SITE_CELL2 the cycle compiled and placed on the mock")
        return
    ttnn.synchronize_device(device)
    cycles = 1
    ok = against_saved(f"{cycles} cycle", f"site_cell2_n{cycles}", read_state(c), c)
    if not SINGLES:
        assert ok, "the cycle's state is not the saved run's in every bit"
        return
    med = statistics.median
    tid = _capture(device, lambda: cycle(c))
    cycles += 1
    try:
        tid_f = _capture(device, lambda: fetch_only(c))
        try:
            staged, whole = [], []
            for _ in range(SAMPLES):
                u, s = [], []
                for _ in range(SINGLES):
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
                    ttnn.synchronize_device(device)
                    a, b = read_stamps(c)
                    u.append(a)
                    s.append(b)
                cycles += SINGLES
                staged.append((med(u), med(s), min(u), max(u), min(s), max(s)))
                t = []
                for trace, count in ((tid, REPLAYS), (tid_f, REPLAYS)):
                    t0 = time.perf_counter()
                    for _ in range(count):
                        ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
                    ttnn.synchronize_device(device)
                    t.append(1e6 * (time.perf_counter() - t0) / max(count, 1))
                cycles += REPLAYS
                whole.append(t)
        finally:
            ttnn.release_trace(device, tid_f)
    finally:
        ttnn.release_trace(device, tid)
    ok = against_saved(f"{cycles} cycles", f"site_cell2_n{cycles}", read_state(c), c) and ok
    logger.info(
        f"HY4_SITE_CELL2 x staged, us after the root writer's start (median of {SAMPLES} samples of {SINGLES} single "
        f"replays): U {med([v[0] for v in staged]):.3f} (singles {min(v[2] for v in staged):.2f} .. "
        f"{max(v[3] for v in staged):.2f}), S {med([v[1] for v in staged]):.3f} (singles "
        f"{min(v[4] for v in staged):.2f} .. {max(v[5] for v in staged):.2f})"
    )
    if REPLAYS:
        cyc, fet = med([t[0] for t in whole]), med([t[1] for t in whole])
        logger.info(
            f"HY4_SITE_CELL2 whole programs as traces, us a replay ({SAMPLES} samples of {REPLAYS}): the cycle "
            f"{cyc:.2f}, the fetch alone {fet:.2f}, U + S whole {med([t[0] - t[1] for t in whole]):.2f}"
        )
    assert ok, "the cycle's state is not the saved run's in every bit"
    for v in staged:
        logger.info(f"HY4_SITE_CELL2 sample us={v[0] + v[1]:.3f}")
    logger.info(f"HY4_SITE_CELL2 staged us={med([v[0] + v[1] for v in staged]):.3f}")
