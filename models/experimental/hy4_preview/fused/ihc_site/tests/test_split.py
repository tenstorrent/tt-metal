# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The split site (IhcSite.split; kernels/ihc_site.cpp HY4_IHC_SPLIT / HY4_IHC_TERMS) on one chip, in the layer
program's form (norm_out: x handed to a sender core's staging, which the host reads back here).

A pair of programs: site A (post + pre + norm, its data fetched) whose compute kernel goes on, when its own work is
done and its reader has fetched site B's pages into the chain's buffer, to leave B's terms there (terms="own"); then
site B resident and split. The same pair runs unsplit on a second site object with its own streams (B resident, as
the layer runs it today), and both are compared with reference/ihc.py in float64:

    pytest <this file> -x -k equal      16 cores, random and checkpoint parameters, BF16 F: after A everything
                                        bit-equal (the tail changes nothing of A); after B the streams bit-equal
                                        (the same post-mix, later), pre / post / 1 / RMS(y) within the piece's
                                        bounds of float64 (5e-6, 5e-6, 2e-6) next to the unsplit site's errors, x
                                        against the unsplit site's x (elements that differ, by more than two BF16
                                        steps); then a third program (site A again, unsplit, post + pre) on both:
                                        the split site's coefficient state serves the next post-mix
    pytest <this file> -x -k time       the pair as traced replays on 16 cores, split and unsplit
    pytest <this file> -x -k chain3     three sites in a row, as a layer's MLP program, the next layer's P1 and its
                                        MLP program run them with HY4_SITE_SPLIT_MLP=1: A (fetched, unsplit, with
                                        the tail for B), B (resident, split, and then the tail for C on pages that
                                        were in place before it started: terms="resident"), C (resident, split, on
                                        what B's tail left). Against the unsplit chain and float64, as above.
                                        HY4_SITE_LOOPS=0: the split programs' sweeps unrolled (default here: the
                                        loop form, IhcSite.loops, which is what the layer runs with that switch)
    pytest <this file> -x -k time3      the three as traced replays

On the mock Galaxy the programs are built and compiled; nothing runs. Log lines start with HY4_IHC_SITE.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.ihc_site.op import NormOut, SiteRef, _run
from models.experimental.hy4_preview.fused.ihc_site.tests.test_ihc_site import (
    C_HY4,
    MOCK,
    TRACE_REGION_BYTES,
    Checks,
    _checkpoint_params,
    _inputs,
    _random_params,
    _site,
)
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.moe.layout import from_row_tiles
from models.experimental.hy4_preview.reference.ihc import IHCConfig
from models.experimental.hy4_preview.tests.common import hy4_tensors

pytestmark = pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES})
SENDER = (6, 9)


class Half:
    """One site object with its streams, its chain buffer, its norm hand-over (staging and words) on one chip."""

    def __init__(self, device, cfg, K, split, x, gammas, weights, wait_limit=20_000_000, tail=False):
        self.site = site = _site(
            device, cfg, num_cores=K, sfpu_proj=True, fetch2=False, stream_table=False, root_exchange=True
        )
        pages = site.chain_bytes() // 4096
        self.buf = site._pages(torch.zeros(32, 32 * K * pages), ttnn.float32)
        # (tail: a second range, the place of the third site's data: test_chain3)
        self.buf2 = site._pages(torch.zeros(32, 32 * K * pages), ttnn.float32) if tail else None
        site.set_chain(self.buf, 0, self.buf.buffer_address(), {0: 1}.get)
        site.split = split
        site.loops = split and tail and os.environ.get("HY4_SITE_LOOPS", "1") == "1"
        self.table = site.site_table(weights, gammas=gammas)
        self.words = tp.core_buffer(device, tp.grid_set(device), 4 * tp.WORDS, ttnn.uint32, width=tp.WORDS)
        self.staging = tp.core_buffer(device, [SENDER], 2 * 8 * cfg.dim)
        sender = device.worker_core_from_logical_core(ttnn.CoreCoord(*SENDER))
        w = self.words.buffer_address()
        self.norm = NormOut(
            gamma=None,
            xn=site.empty_rows(ttnn.bfloat16),
            sender=sender.x | (sender.y << 16),
            staging=self.staging.buffer_address(),
            ready=w + 4 * tp.W_READY,
            ready_bit=1,
            gather=w + 4 * tp.W_GATHER,
            status=w + 4 * tp.W_STATUS,
            wait_limit=wait_limit,
        )
        self.d_x = site.streams_to_device(x)
        self.d_y = site.empty_rows()
        self.device = device

    def run(self, index, d_f, resident=False):
        site = self.site
        split = resident and site.split
        terms = "own" if site.split and not resident and site.chain_next(index) is not None else None
        _run(
            *site.program(
                self.d_x,
                f=d_f,
                params=SiteRef(self.table, index),
                y=self.d_y,
                norm_out=self.norm,
                resident=resident,
                split=split,
                terms=terms,
            )
        )

    # ---- the three-site chain (test_chain3): each step as (io, descriptor), built once
    def chain3(self, d_f):
        """{name: (io, descriptor)}: "first" (site 1's pre-mix: the coefficient state A's post-mix reads; on the
        split half its reader also fetches site 2's data into the second range, as an earlier program's relay does
        in the layer), "a" (site 0, fetched, unsplit; the split half: with the tail for site 1), "b" (site 1,
        resident; the split half: split, then the tail for site 2 in the second range), "c" (site 2; the split
        half: resident and split on the second range; the other: fetched, unsplit)."""
        site, table = self.site, self.table
        first_chain = (self.buf, {0: 1}.get)
        out = {}
        if site.split:
            site.set_chain(self.buf2, 0, self.buf2.buffer_address(), {1: 2}.get)
        out["first"] = site.program(self.d_x, params=SiteRef(table, 1), y=self.d_y, norm_out=self.norm)
        site.set_chain(first_chain[0], 0, first_chain[0].buffer_address(), first_chain[1])
        common = dict(y=self.d_y, norm_out=self.norm)
        out["a"] = site.program(
            self.d_x, f=d_f[0], params=SiteRef(table, 0), terms="own" if site.split else None, **common
        )
        if site.split:
            site.set_tail(self.buf2, 0)
            out["b"] = site.program(
                self.d_x, f=d_f[1], params=SiteRef(table, 1), resident=True, split=True, terms="resident", **common
            )
            site.set_tail(None, 0)
            site.set_chain(self.buf2, 0, self.buf2.buffer_address(), {}.get)
            out["c"] = site.program(self.d_x, f=d_f[2], params=SiteRef(table, 2), resident=True, split=True, **common)
            site.set_chain(first_chain[0], 0, first_chain[0].buffer_address(), first_chain[1])
        else:
            out["b"] = site.program(self.d_x, f=d_f[1], params=SiteRef(table, 1), resident=True, **common)
            out["c"] = site.program(self.d_x, f=d_f[2], params=SiteRef(table, 2), **common)
        return out

    def state(self, T, split=False):
        site = self.site
        pre, post = site.coef_to_torch(T)
        stat = site.split_stat_to_torch(T) if split else site.stat_to_torch(T)
        x = from_row_tiles(ttnn.to_torch(self.staging).float().reshape(-1, 256))
        wd = ttnn.to_torch(self.words).reshape(-1, tp.WORDS).to(torch.int64) & 0xFFFFFFFF
        grid = self.device.compute_with_storage_grid_size()
        root = site.cores[0]
        status = int(wd[root.y * grid.x + root.x, tp.W_STATUS])
        gather = int(wd[root.y * grid.x + root.x, tp.W_GATHER])
        return dict(
            pre=pre, post=post, stat=stat, x=x, streams=site.streams_to_torch(self.d_x, T), status=status, gather=gather
        )


def _ref64(cfg, x, f, post, fn, base, scale, gamma):
    """reference/ihc.py's post + pre + RMSNorm in float64 on fp32-valued inputs: (streams, pre, post, 1 / RMS, x)."""
    X = x.double() + post.double()[:, :, None] * f.double()[:, None, :]
    flat = X.reshape(X.shape[0], -1)
    mix = (flat @ fn.double().t()) * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + cfg.norm_eps)
    b, s = base.double(), scale.double()
    pre = torch.sigmoid(mix[:, :4] * s[0] + b[:4]) + cfg.eps
    po = cfg.magnitude * torch.sigmoid(mix[:, 4:] * s[1] + b[4:]) + cfg.eps
    y = (pre[:, :, None] * X).sum(1)
    stat = torch.rsqrt(y.pow(2).mean(-1) + cfg.norm_eps)
    return X, pre, po, stat, y * stat[:, None] * gamma.double()[None, :]


def _weights(kind, cfg, sites=2):
    if kind == "random":
        g = torch.Generator().manual_seed(11)
        gammas = [(1.0 + 0.2 * torch.randn(cfg.dim, generator=g)).to(torch.bfloat16).float() for _ in range(sites)]
        return [_random_params(cfg, 0.01, seed=40 + i) for i in range(sites)], gammas
    # (layer 1's MLP site, layer 2's attention site, layer 2's MLP site: the order a pass runs them in)
    weights = [_checkpoint_params(1, "hc_mlp_layer"), _checkpoint_params(2, "hc_attn_layer")]
    names = ["model.layers.1.post_attention_layernorm.weight", "model.layers.2.input_layernorm.weight"]
    if sites == 3:
        weights.append(_checkpoint_params(2, "hc_mlp_layer"))
        names.append("model.layers.2.post_attention_layernorm.weight")
    return weights, hy4_tensors(names)


@pytest.mark.parametrize("kind", ["random", "checkpoint"])
@pytest.mark.parametrize(
    "K", [16], ids=lambda k: f"K{k}"
)  # (two site objects with a chain buffer each: 8 cores do not hold them)
def test_equal(device, K, kind):
    cfg = IHCConfig(dim=C_HY4)
    T = 8
    weights, gammas = _weights(kind, cfg)
    x, f = _inputs(cfg, T, seed=8)
    f = f.to(torch.bfloat16).float()
    f2 = (0.5 * f.flip(0)).to(torch.bfloat16).float()
    halves = {name: Half(device, cfg, K, name == "split", x, gammas, weights) for name in ("plain", "split")}
    d_f = {
        name: (h.site.rows_to_device(f, ttnn.bfloat16), h.site.rows_to_device(f2, ttnn.bfloat16))
        for name, h in halves.items()
    }
    for h in halves.values():
        # (a first pre-mix of site 1 gives the coefficient state the pair's first post-mix reads)
        _run(*h.site.program(h.d_x, params=SiteRef(h.table, 1), y=h.d_y, norm_out=h.norm))
    if MOCK:
        for name, h in halves.items():
            h.run(0, d_f[name][0])
            h.run(1, d_f[name][1], resident=True)
            h.run(0, d_f[name][0])
        return
    chk = Checks(f"split K{K} {kind}")
    names = ("pre", "post", "stat", "x", "streams")
    # ---- program A: site 0, fetched, with the tail (the split half: also the terms of site 1)
    post0 = halves["plain"].site.coef_to_torch(T)[1]
    for name, h in halves.items():
        h.run(0, d_f[name][0])
    a = {name: h.state(T) for name, h in halves.items()}
    differ = [n for n in names if not torch.equal(a["plain"][n], a["split"][n])]
    chk.true(f"program A (the tail behind it changes nothing of it): differ in {differ}", not differ)
    for name in halves:
        chk.true(
            f"program A {name}: status {a[name]['status']:#x} gather {a[name]['gather']}",
            (a[name]["status"], a[name]["gather"]) == (0, 0),
        )
    r_x, r_pre, r_post, r_stat, _ = _ref64(cfg, x, f, post0, *weights[0], gammas[0])
    # ---- program B: site 1, resident; split on the split half
    for name, h in halves.items():
        h.run(1, d_f[name][1], resident=True)
    b = {"plain": halves["plain"].state(T), "split": halves["split"].state(T, split=True)}
    r_x2, r_pre2, r_post2, r_stat2, r_xn2 = _ref64(
        cfg, a["plain"]["streams"], f2, a["plain"]["post"], *weights[1], gammas[1]
    )
    rel = lambda v, r: float(((v.double() - r).abs() / r.abs()).max())
    for name in halves:
        e = {n: rel(b[name][n], r) for n, r in (("pre", r_pre2), ("post", r_post2), ("stat", r_stat2))}
        step = torch.pow(2.0, torch.floor(torch.log2(r_xn2.abs().clamp_min(1e-30))) - 7)
        off = int(((b[name]["x"].double() - r_xn2).abs() > 2 * step).sum())
        logger.info(
            f"HY4_IHC_SITE split K{K} {kind} program B {name}: against float64: pre {e['pre']:.2e} post {e['post']:.2e} "
            f"1/rms {e['stat']:.2e}; x: {off} of {r_xn2.numel()} elements more than two BF16 steps off; status {b[name]['status']:#x}"
        )
        if name == "split":
            for n, bound in (("pre", 5e-6), ("post", 5e-6), ("stat", 2e-6)):
                chk.true(f"program B split {n} within {bound:.0e} of float64 ({e[n]:.2e})", e[n] <= bound)
            chk.true(f"program B split x: {off} elements more than two BF16 steps off float64", off == 0)
        chk.true(
            f"program B {name}: status {b[name]['status']:#x} gather {b[name]['gather']}",
            (b[name]["status"], b[name]["gather"]) == (0, 0),
        )
    dx = b["plain"]["x"] != b["split"]["x"]
    step = torch.pow(2.0, torch.floor(torch.log2(b["plain"]["x"].abs().clamp_min(1e-30))) - 7)
    beyond = int(((b["plain"]["x"] - b["split"]["x"]).abs() > 2 * step).sum())
    logger.info(
        f"HY4_IHC_SITE split K{K} {kind} program B split against unsplit: x {int(dx.sum())} of {dx.numel()} elements "
        f"differ, {beyond} by more than two BF16 steps; pre max_rel {rel(b['split']['pre'], b['plain']['pre'].double()):.2e}, "
        f"post {rel(b['split']['post'], b['plain']['post'].double()):.2e}, 1/rms {rel(b['split']['stat'], b['plain']['stat'].double()):.2e}; "
        f"streams bit-equal: {torch.equal(b['plain']['streams'], b['split']['streams'])}"
    )
    chk.true(
        "program B: the streams are bit-equal (the same post-mix)",
        torch.equal(b["plain"]["streams"], b["split"]["streams"]),
    )
    chk.true(f"program B: x differs from the unsplit site's by more than two BF16 steps in {beyond} elements", beyond == 0)
    chk.true(
        "program B: x is finite and not zero",
        bool(torch.isfinite(b["split"]["x"]).all()) and float(b["split"]["x"].abs().max()) > 0,
    )
    # ---- a third program, unsplit, on both: the split site's coefficient page serves the post-mix after it
    for name, h in halves.items():
        h.run(0, d_f[name][0])
    c = {name: h.state(T) for name, h in halves.items()}
    worst = float(((c["plain"]["streams"].double() - c["split"]["streams"].double()).abs().max()))
    scale = float(c["plain"]["streams"].abs().max())
    logger.info(
        f"HY4_IHC_SITE split K{K} {kind} program C (unsplit behind the split one): streams max_abs difference {worst:.3e} "
        f"(max {scale:.3e}); pre max_rel {rel(c['split']['pre'], c['plain']['pre'].double()):.2e}, post {rel(c['split']['post'], c['plain']['post'].double()):.2e}, "
        f"1/rms {rel(c['split']['stat'], c['plain']['stat'].double()):.2e}"
    )
    chk.true(
        f"program C: streams within 1e-5 of the unsplit chain's ({worst:.3e} of {scale:.3e})", worst <= 1e-5 * scale
    )
    chk.true("program C: post within 1e-5", rel(c["split"]["post"], c["plain"]["post"].double()) <= 1e-5)
    chk.done()


def test_time(device):
    cfg = IHCConfig()
    K, T = 16, 8
    weights, gammas = _weights("random", cfg)
    x, f = _inputs(cfg, T, seed=0)
    f = (f * 1e-3).to(torch.bfloat16).float()  # small, so the replayed post-mixes keep the streams finite
    times = {}
    for name in ("plain", "split"):
        h = Half(device, cfg, K, name == "split", x, gammas, weights)
        d_f = h.site.rows_to_device(f, ttnn.bfloat16)
        _run(*h.site.program(h.d_x, params=SiteRef(h.table, 1), y=h.d_y, norm_out=h.norm))

        def first():
            h.run(0, d_f)

        def pair():
            h.run(0, d_f)
            h.run(1, d_f, resident=True)

        if MOCK:
            pair()
            continue
        for label, fn in (("A (fetched, with its tail)", first), ("the pair A, B", pair)):
            t = tracing.traced_ms(device, fn)
            times[(name, label)] = 1e3 * t["replay_ms"]
            logger.info(
                f"HY4_IHC_SITE split latency K{K} {name} {label}: {times[(name, label)]:.1f} us per replay "
                f"(rounds {[round(1e3 * v, 1) for v in t['rounds_ms']]})"
            )
        st = h.state(T, split=name == "split")
        assert (st["status"], st["gather"]) == (0, 0), (name, st["status"], st["gather"])
    if not MOCK:
        b = {n: times[(n, "the pair A, B")] - times[(n, "A (fetched, with its tail)")] for n in ("plain", "split")}
        logger.info(
            f"HY4_IHC_SITE split latency K{K}: B alone (the pair minus A): unsplit {b['plain']:.1f} us, split {b['split']:.1f} us; "
            f"A with the tail {times[('split', 'A (fetched, with its tail)')]:.1f} us against {times[('plain', 'A (fetched, with its tail)')]:.1f} without"
        )


@pytest.mark.parametrize("kind", ["random", "checkpoint"])
def test_chain3(device, kind):
    cfg = IHCConfig(dim=C_HY4)
    K, T = 16, 8
    weights, gammas = _weights(kind, cfg, sites=3)
    x, f = _inputs(cfg, T, seed=8)
    fs = [f.to(torch.bfloat16).float(), (0.5 * f.flip(0)).to(torch.bfloat16).float(), (0.7 * f.flip(1)).to(torch.bfloat16).float()]
    halves = {name: Half(device, cfg, K, name == "split", x, gammas, weights, tail=name == "split") for name in ("plain", "split")}
    progs = {}
    for name, h in halves.items():
        d_f = [h.site.rows_to_device(v, ttnn.bfloat16) for v in fs]
        progs[name] = h.chain3(d_f)
    if MOCK:
        for name in halves:
            for step in ("first", "a", "b", "c"):
                _run(*progs[name][step])
        return
    chk = Checks(f"chain3 K{K} {kind} loops {int(halves['split'].site.loops)}")
    rel = lambda v, r: float(((v.double() - r).abs() / r.abs()).max())
    state = {}
    for step in ("first", "a", "b", "c"):
        for name, h in halves.items():
            _run(*progs[name][step])
        state[step] = {
            name: h.state(T, split=name == "split" and step in ("b", "c")) for name, h in halves.items()
        }
        for name in halves:
            st = state[step][name]
            chk.true(f"{step} {name}: status {st['status']:#x} gather {st['gather']}", (st["status"], st["gather"]) == (0, 0))
    a = state["a"]
    differ = [n for n in ("pre", "post", "stat", "x", "streams") if not torch.equal(a["plain"][n], a["split"][n])]
    chk.true(f"A (the tail behind it changes nothing of it): differ in {differ}", not differ)
    # B and C: each half against float64 on its OWN inputs (the streams and the post coefficients it started with)
    before = {"b": "a", "c": "b"}
    for step, site_index in (("b", 1), ("c", 2)):
        for name in halves:
            was, now = state[before[step]][name], state[step][name]
            r_x, r_pre, r_post, r_stat, r_xn = _ref64(
                cfg, was["streams"], fs[site_index], was["post"], *weights[site_index], gammas[site_index]
            )
            e = {n: rel(now[n], r) for n, r in (("pre", r_pre), ("post", r_post), ("stat", r_stat))}
            bf = torch.pow(2.0, torch.floor(torch.log2(r_xn.abs().clamp_min(1e-30))) - 7)
            off = int(((now["x"].double() - r_xn).abs() > 2 * bf).sum())
            s_err = float((now["streams"].double() - r_x).abs().max() / r_x.abs().max())
            logger.info(
                f"HY4_IHC_SITE chain3 K{K} {kind} {step.upper()} {name}: against float64: pre {e['pre']:.2e} post {e['post']:.2e} "
                f"1/rms {e['stat']:.2e}; x: {off} of {r_xn.numel()} elements more than two BF16 steps off; streams {s_err:.2e}"
            )
            if name == "split":
                for n, bound in (("pre", 5e-6), ("post", 5e-6), ("stat", 2e-6)):
                    chk.true(f"{step.upper()} split {n} within {bound:.0e} of float64 ({e[n]:.2e})", e[n] <= bound)
                chk.true(f"{step.upper()} split x: {off} elements more than two BF16 steps off float64", off == 0)
                chk.true(f"{step.upper()} split streams within 1e-6 of float64 ({s_err:.2e})", s_err <= 1e-6)
        p, q = state[step]["plain"], state[step]["split"]
        dx = p["x"] != q["x"]
        bf = torch.pow(2.0, torch.floor(torch.log2(p["x"].abs().clamp_min(1e-30))) - 7)
        beyond = int(((p["x"] - q["x"]).abs() > 2 * bf).sum())
        logger.info(
            f"HY4_IHC_SITE chain3 K{K} {kind} {step.upper()} split against unsplit: x {int(dx.sum())} of {dx.numel()} elements "
            f"differ, {beyond} by more than two BF16 steps; pre max_rel {rel(q['pre'], p['pre'].double()):.2e}, post "
            f"{rel(q['post'], p['post'].double()):.2e}, 1/rms {rel(q['stat'], p['stat'].double()):.2e}; streams bit-equal: "
            f"{torch.equal(p['streams'], q['streams'])}, max_abs difference {float((p['streams'] - q['streams']).abs().max()):.3e}"
        )
        chk.true(f"{step.upper()}: x differs from the unsplit chain's by more than two BF16 steps in {beyond} elements", beyond == 0)
        chk.true(
            f"{step.upper()}: x is finite and not zero",
            bool(torch.isfinite(q["x"]).all()) and float(q["x"].abs().max()) > 0,
        )
    chk.done()


def test_time3(device):
    cfg = IHCConfig()
    K, T = 16, 8
    weights, gammas = _weights("random", cfg, sites=3)
    x, f = _inputs(cfg, T, seed=0)
    f = (f * 1e-3).to(torch.bfloat16).float()  # small, so the replayed post-mixes keep the streams finite
    times = {}
    for name in ("plain", "split"):
        h = Half(device, cfg, K, name == "split", x, gammas, weights, tail=name == "split")
        d_f = [h.site.rows_to_device(f, ttnn.bfloat16)] * 3
        progs = h.chain3(d_f)
        if MOCK:
            for step in ("first", "a", "b", "c"):
                _run(*progs[step])
            continue
        _run(*progs["first"])
        # (every replay starts with "first": the split half's second range gets site 2's pages again, which B's
        # tail turns into terms in place)
        for upto in ("a", "b", "c"):
            steps = ["first", "a", "b", "c"][: ["a", "b", "c"].index(upto) + 2]

            def run(steps=steps):
                for step in steps:
                    _run(*progs[step])

            t = tracing.traced_ms(device, run)
            times[(name, upto)] = 1e3 * t["replay_ms"]
            logger.info(
                f"HY4_IHC_SITE chain3 latency K{K} {name} first .. {upto.upper()}: {times[(name, upto)]:.1f} us per replay "
                f"(rounds {[round(1e3 * v, 1) for v in t['rounds_ms']]})"
            )
        st = h.state(T, split=name == "split")
        assert (st["status"], st["gather"]) == (0, 0), (name, st["status"], st["gather"])
    if not MOCK:
        d = {n: (times[(n, "b")] - times[(n, "a")], times[(n, "c")] - times[(n, "b")]) for n in ("plain", "split")}
        logger.info(
            f"HY4_IHC_SITE chain3 latency K{K}: B alone: unsplit {d['plain'][0]:.1f} us, split with the tail for C {d['split'][0]:.1f} us; "
            f"C alone: unsplit and fetched {d['plain'][1]:.1f} us, split and resident {d['split'][1]:.1f} us (whole programs: the tail is in B's)"
        )
