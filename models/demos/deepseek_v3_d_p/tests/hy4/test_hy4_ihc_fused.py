# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The two chip-local programs of an iHC site (``tt/hy4/ihc_fused.py``: ``mix``, ``post``) against the op chains they
replace (``models/experimental/hy4_preview/tt/ihc.py`` ``_mix`` / ``hc_post`` with the block's two typecasts), on
host-written streams, coefficients and sublayer output: EQUAL IN EVERY BIT is the pass criterion.

    test_ihc_site_one_chip   ONE chip (no mesh): the first board run of the kernels; the rows of HY4_PF_IHC_ROWS
                             (a chip's rows of a 1,024-row and of a 4,096-row pass: 128, 512). The programs:
                             broadcast (the coefficients spread over the columns, against slices + repeat), mix,
                             post, coefficients (everything behind the hidden-axis all-gather, on host-written
                             gathered partials); HY4_PF_IHC_ONLY picks a subset
    test_ihc_site_mesh       the 32 chips, other values on every chip; eager, then each chain and each program as a
                             trace of its own, HY4_PF_IHC_REPLAYS replays behind one wait: the time of the site's
                             parts with no host launch in it

On the mock the programs are compiled and their buffers placed (``prepare_generic_op``); nothing runs, nothing is
compared. Lines start with HY4_PF.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.hy4 import ihc_fused
from models.experimental.hy4_preview.tt import ihc as chain
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
ROWS = [int(v) for v in os.environ.get("HY4_PF_IHC_ROWS", "128,512").split(",") if v]
REPLAYS = int(os.environ.get("HY4_PF_IHC_REPLAYS", "20"))
ONLY = [v for v in os.environ.get("HY4_PF_IHC_ONLY", "").split(",") if v]  # ("mix", "post", "coef": a subset)
N, C, TP = 4, 1536, 4  # Hy4: 4 streams, hidden 6144 over 4 TP chips
TRACE_REGION = 64 << 20


def host_inputs(rows, chips, seed):
    """Per chip: streams [rows, N C] fp32 over several magnitudes with exact zeros, both signs of zero and a few tiny
    and huge values; coefficients [rows, 2N] in the site's range (pre in (0, 1], post up to the magnitude); the
    sublayer's output [rows, C] as bf16 values."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(chips, 1, rows, N * C, generator=g) * torch.pow(
        10.0, torch.randint(-3, 3, (chips, 1, rows, 1), generator=g).float()
    )
    x[:, :, ::7, ::11] = 0.0
    x[:, :, 1::13, 3::17] = -0.0
    x[:, :, 2::29, 5::31] = 1e-30
    x[:, :, 3::37, 7::41] = -3e30
    coef = torch.rand(chips, 1, rows, 2 * N, generator=g) + 1e-6
    coef[:, :, :, N:] *= 4.0
    h = (torch.randn(chips, 1, rows, C, generator=g) * 3.0).to(torch.bfloat16).float()
    h[:, :, ::5, ::9] = 0.0
    return x, coef, h


def upload(t, device, dtype, mesh):
    """``t`` [chips, ...]: chip c gets t[c : c + 1] (one chip: chip 0's)."""
    shards = [t[c : c + 1].contiguous() for c in range(t.shape[0] if mesh else 1)]
    if not mesh:
        return ttnn.from_torch(
            shards[0], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    hosts = [ttnn.from_torch(s, dtype=dtype, layout=ttnn.TILE_LAYOUT) for s in shards]
    return ttnn.to_device(ttnn.from_host_shards(hosts, device.shape), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def download(t, device, mesh):
    """[chips, ...]: the chips' tensors stacked."""
    if mesh:
        return torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)])
    return ttnn.to_torch(t).unsqueeze(0)


def chain_broadcast(g):
    """Every coefficient over 32 columns of its own, by stock ops (the test's reference for the broadcast program; the
    stack has no such tensor today): a one-column slice a coefficient, repeated."""
    return ttnn.concat([ttnn.repeat(c, [1, 1, 1, ttnn.TILE_SIZE]) for c in chain._cols(g, 2 * N)], dim=-1)


def chain_mix(x, g):
    """hc_pre's mix and the block's cast, as the stack runs them today."""
    y = chain._mix(chain._streams(x, N), chain._cols(g, N))
    out = ttnn.typecast(y, ttnn.bfloat16)
    ttnn.deallocate(y)
    return out


def chain_post(x, h, g):
    """The block's cast of the sublayer's output, the slice of the post columns, and hc_post."""
    T = x.shape[-2]
    post = ttnn.slice(g, [0, 0, 0, N], [1, 1, T, 2 * N])
    out_f = ttnn.typecast(h, ttnn.float32)
    new = ttnn.add(x, ttnn.concat([ttnn.multiply(p, out_f) for p in chain._cols(post, N)], dim=-1))
    ttnn.deallocate(out_f)
    ttnn.deallocate(post)
    return new


def fake_wrap(device, chips, seed):
    """What ``ihc_fused._consts`` and ``TtIHCWrap.parametrize`` read of a site: its three rows (on the host and on
    the device), the two eps, the hidden split. Values of the checkpoint's order of magnitude."""
    from types import SimpleNamespace

    g = torch.Generator().manual_seed(seed)
    ones = torch.ones(N)
    scale = torch.cat([ones * 0.37, ones * 1.9]).float()
    base = (torch.randn(2 * N, generator=g) * 0.8).float()
    gain = torch.cat([ones, ones * 2.0]).float()
    row = lambda t: ttnn.from_torch(  # noqa: E731
        t.reshape(1, 1, 1, 2 * N), layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32
    )
    return SimpleNamespace(
        n=N,
        plan=SimpleNamespace(hidden_tp=TP, mesh_device=device),
        norm_eps=1e-5,
        eps=1e-2,
        host_rows={"scale": scale, "base": base, "gain": gain},
        scale_row=row(scale),
        base_row=row(base),
        gain_row=row(gain),
    )


def host_gathered(rows, chips, seed):
    """Per chip [TP, rows, 2N + 1]: each hidden-axis chip's partial mixes and, in the last column, its partial sum of
    squares (positive, of the size a 6,144-wide slice of unit-variance streams gives)."""
    g = torch.Generator().manual_seed(seed)
    mixes = torch.randn(chips, TP, rows, 2 * N, generator=g) * 40.0
    ss = (torch.rand(chips, TP, rows, 1, generator=g) + 0.5) * N * C
    ss[:, :, ::9] *= 1e-4
    ss[:, :, 1::11] *= 1e3
    return torch.cat([mixes, ss], dim=-1)


def chain_coef(wrap, gathered, width):
    """Everything the stack runs behind the hidden-axis all-gather today: tt/hy4/ihc.py all_reduce's slices and adds,
    ihc.py project's tail, parametrize."""
    T, k1 = gathered.shape[-2], gathered.shape[-1]
    parts = [ttnn.slice(gathered, [0, i, 0, 0], [1, i + 1, T, k1]) for i in range(TP)]
    both = parts[0]
    for part in parts[1:]:
        both = ttnn.add(both, part)
    k = k1 - 1
    mixes_un = ttnn.slice(both, [0, 0, 0, 0], [1, 1, T, k])
    ss = ttnn.slice(both, [0, 0, 0, k], [1, 1, T, k + 1])
    ms = ttnn.multiply(ss, 1.0 / (width * TP))
    mixes = ttnn.multiply(mixes_un, ttnn.rsqrt(ttnn.add(ms, wrap.norm_eps)))
    return chain.TtIHCWrap.parametrize(wrap, mixes)


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.float().view(torch.int32)


def compare(name, want, got):
    """(equal in every bit, a line)."""
    w, g = bits(want), bits(got)
    differ = w != g
    n = int(differ.sum())
    line = f"{name}: {n} of {w.numel()} values differ in a bit"
    if n:
        d = (want.float() - got.float()).abs()
        d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
        rows = int(differ.reshape(-1, differ.shape[-2], differ.shape[-1]).any(dim=-1).sum())
        line += f" ({rows} rows; largest difference {float(d.max()):.3e})"
    return n == 0, line


def timed(device, fn, repeats=3):
    """(the last result, eager wall ms min of ``repeats``: launch to wait; mostly the host's launch)."""
    out, times = None, []
    for _ in range(repeats):
        if out is not None:
            ttnn.deallocate(out)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(device)
        times.append(1e3 * (time.perf_counter() - t0))
    return out, min(times)


def free(out):
    for t in out if isinstance(out, tuple) else (out,):
        ttnn.deallocate(t)


def traced_ms(device, fn, replays):
    """``fn`` as a trace of its own: ms a replay over ``replays`` replays behind one wait. ``fn`` runs once eagerly
    first (every program compiled); the capture is closed whatever ``fn`` does inside it."""
    warm = fn()
    ttnn.synchronize_device(device)
    free(warm)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            out = fn()
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)
    except BaseException:
        ttnn.release_trace(device, tid)
        raise
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ms = 1e3 * (time.perf_counter() - t0) / replays
    ttnn.release_trace(device, tid)
    free(out)
    return ms


def run(device, rows, mesh, trace):
    chips = device.get_num_devices() if mesh else 1
    hx, hg, hh = host_inputs(rows, chips, seed=rows + chips)
    x = upload(hx, device, ttnn.float32, mesh)
    g = upload(hg, device, ttnn.float32, mesh)
    h = upload(hh, device, ttnn.bfloat16, mesh)
    label = f"iHC site programs [{chips} chip(s), {rows} rows a chip, {N} streams of {C}]"
    wrap = fake_wrap(device, chips, seed=rows)
    hgat = host_gathered(rows, chips, seed=7 * rows + chips)
    gathered = upload(hgat, device, ttnn.float32, mesh)  # (a chip's [1, TP, rows, 2N + 1], as the all-gather leaves it)
    consts = ihc_fused._consts(wrap, N * C)
    spread = ihc_fused.broadcast(g)  # (compiled, and on the board run, before anything that reads it)
    programs = (
        ("broadcast (fp32)", lambda: chain_broadcast(g), lambda: ihc_fused.broadcast(g)),
        ("mix (bf16)", lambda: chain_mix(x, g), lambda: ihc_fused.mix(x, spread, N)),
        ("post (fp32)", lambda: chain_post(x, h, g), lambda: ihc_fused.post(x, h, spread, N)),
        (
            "coefficients (fp32)",
            lambda: chain_coef(wrap, gathered, N * C),
            lambda: ihc_fused.coefficient_program(gathered, consts, N, TP),
        ),
    )
    pairs = [p for p in programs if not ONLY or any(o in p[0] for o in ONLY)]
    if MOCK:
        for name, _, fn in pairs:
            fn()
            logger.info(f"HY4_PF {label} {name}: compiled and placed on the mock")
        return
    ok = True
    for name, chain_fn, fused_fn in pairs:
        want, t_chain = timed(device, chain_fn)
        got, t_fused = timed(device, fused_fn)
        host_want, host_got = download(want, device, mesh), download(got, device, mesh)
        same, line = compare(name, host_want, host_got)
        ok = ok and same
        logger.info(f"HY4_PF {label} {line}; eager wall ms: chain {t_chain:.2f}, one program {t_fused:.2f}")
        ttnn.deallocate(want)
        ttnn.deallocate(got)
        if trace:
            a, b = traced_ms(device, chain_fn, REPLAYS), traced_ms(device, fused_fn, REPLAYS)
            logger.info(
                f"HY4_PF {label} {name} AS A TRACE, ms a replay ({REPLAYS} replays, one wait): chain {a:.3f}, one "
                f"program {b:.3f} ({b - a:+.3f})"
            )
    if trace and not ONLY:
        # for the record: what the part of a site that stays as it is costs as a trace (the projection's matmul, the
        # sum of squares, their concat; the hidden-axis all-gather needs the stack's TT_CCL and is not here)
        from models.experimental.hy4_preview.tt.common import compute_config

        ckc = compute_config(ttnn.MathFidelity.HiFi4, fp32_acc=True, packer_l1_acc=False)
        fn_t = ttnn.from_torch(
            torch.randn(1, 1, N * C, 2 * N, generator=torch.Generator().manual_seed(3)) * 0.02,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            dtype=ttnn.float32,
        )
        parts = (
            ("matmul [rows, n C] x [n C, 2n]", lambda: ttnn.matmul(x, fn_t, compute_kernel_config=ckc)),
            ("x * x", lambda: ttnn.multiply(x, x)),
            ("sum(x * x)", lambda: ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)),
            (
                "matmul, sum of squares, concat",
                lambda: ttnn.concat(
                    [
                        ttnn.matmul(x, fn_t, compute_kernel_config=ckc),
                        ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True),
                    ],
                    dim=-1,
                ),
            ),
        )
        for name, fn in parts:
            logger.info(
                f"HY4_PF {label} THE PROJECTION'S FRONT AS A TRACE, {name}: {traced_ms(device, fn, REPLAYS):.3f} ms a replay"
            )
    assert ok, f"{label}: a program's values are not the op chain's in every bit"


@pytest.mark.parametrize("rows", ROWS)
def test_ihc_site_one_chip(device, rows):
    run(device, rows, mesh=False, trace=False)


@pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), pb.MESH)],  # (the mesh as every Hy4 job opens it)
    indirect=True,
    ids=["8x4"],
)
@pytest.mark.parametrize("rows", ROWS)
def test_ihc_site_mesh(mesh_device, rows):
    run(mesh_device, rows, mesh=True, trace=True)


@pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), pb.MESH)],
    indirect=True,
    ids=["8x4"],
)
@pytest.mark.parametrize("rows", ROWS)
def test_ihc_site_whole(mesh_device, device_params, rows):
    """A WHOLE site on the 32 chips as the prefill block runs it (``TtPrefillBlock._ihc_pre`` / ``_ihc_post`` on a
    TtIHCWrap over the stack's PrefillMeshPlan: the projection, the hidden-axis all-gather on the stack's TT_CCL, the
    coefficients, the mix, a sublayer output written by the host, the write-back), with HY4_PF_FUSE off and with each
    of ihc / coef / both: the sublayer input (bf16) and the new streams (fp32) of every chip bit for bit against off;
    then the site as a trace, off and with both."""
    from models.demos.deepseek_v3_d_p.tt.hy4 import ihc as hy4_ihc
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
    from models.experimental.hy4_preview.reference.ihc import IHCConfig

    mesh = mesh_device
    cfg = IHCConfig()
    assert cfg.n == N and cfg.dim == C * TP, (cfg.n, cfg.dim)
    topo = per_axis_topology(device_params["fabric_config"])
    plan = hy4_ihc.ihc_plan(mesh, 1, num_links=2, topology=topo[1] if isinstance(topo, tuple) else topo)
    assert plan.hidden_tp == TP, plan.hidden_tp
    gen = torch.Generator().manual_seed(11 + rows)
    fn = torch.randn(2 * N, N * cfg.dim, generator=gen) * 0.02
    base = torch.randn(2 * N, generator=gen) * 0.5
    scale = torch.tensor([0.4, 1.7])
    wrap = chain.TtIHCWrap(plan, cfg, fn, base, scale, dtype=ttnn.float32)
    chips = mesh.get_num_devices()
    hx, _, hh = host_inputs(rows, chips, seed=3 * rows + chips)
    x = upload(hx, mesh, ttnn.float32, True)
    h = upload(hh, mesh, ttnn.bfloat16, True)
    label = f"iHC whole site [{chips} chips, {rows} rows a chip, the stack's plan and TT_CCL]"

    def pre(names):
        ihc_fused.set_override(names)
        try:
            return TtPrefillBlock._ihc_pre(wrap, x)
        finally:
            ihc_fused.set_override(None)

    def site(names):
        ihc_fused.set_override(names)
        try:
            y, post = TtPrefillBlock._ihc_pre(wrap, x)
            return y, TtPrefillBlock._ihc_post(wrap, h, x, post, free_streams=False)
        finally:
            ihc_fused.set_override(None)

    variants = (["ihc"], ["coef"], ["coef", "ihc"])
    if MOCK:
        for names in ([],) + variants:
            free(site(names))
            logger.info(f"HY4_PF {label} fusions {names or 'none'}: compiled and placed on the mock")
        return
    ref = site([])
    ttnn.synchronize_device(mesh)
    want = [download(t, mesh, True) for t in ref]
    free(ref)
    ok = True
    for names in variants:
        got = site(names)
        ttnn.synchronize_device(mesh)
        for what, w, t in zip(("the sublayer's input (bf16)", "the new streams (fp32)"), want, got):
            same, line = compare(what, w, download(t, mesh, True))
            ok = ok and same
            logger.info(f"HY4_PF {label} fusions {'+'.join(names)} against off, {line}")
        free(got)
    # TWO sites a replay: the all-gather takes TT_CCL's two semaphore sets in turn (decided at capture), so with an
    # even number a replay no two consecutive all-gathers share a set, across replays too (as in a pass of the stack,
    # where a wait separates the passes): replays back to back are then safe to queue.
    for names in ([], ["coef", "ihc"]):
        a = traced_ms(mesh, lambda: pre(names) + pre(names), REPLAYS) / 2
        b = traced_ms(mesh, lambda: site(names) + site(names), REPLAYS) / 2
        logger.info(
            f"HY4_PF {label} AS A TRACE, fusions {'+'.join(names) or 'none'}: the read side (projection, all-gather, "
            f"coefficients, mix) {a:.3f} ms a site; the whole site with its write-back {b:.3f} ms ({REPLAYS} replays "
            f"of two sites, one wait)"
        )
    assert ok, f"{label}: a fused site's values are not the unfused site's in every bit"


SIZES = [int(v) for v in os.environ.get("HY4_PF_IHC_SIZES", "512,128").split(",") if v]
ORDER = [int(v) for v in os.environ.get("HY4_PF_IHC_ORDER", "0,1,0,1,1,0").split(",") if v]


@pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), pb.MESH)],
    indirect=True,
    ids=["8x4"],
)
def test_ihc_site_two_sizes(mesh_device):
    """The site's programs at TWO row counts in ONE device session, as a process that holds a long and a short prefill
    stack runs them (HY4_PF_IHC_SIZES: a chip's rows of a 4,096-row and of a 1,024-row pass). generic_op's program hash
    leaves out the runtime arguments and the tensors' shapes, and ``mix`` / ``post`` take the whole grid at both sizes
    with the same compile-time arguments: the two sizes share ONE cached program each, and a core's unit range (and
    every address) is rewritten at each call. Checked here, every chip's values against the op chains' in every bit:
    eager, the sizes in turn, twice (the second round's calls are cache hits behind the OTHER size's); then one capture
    a size, both alive, replayed in the order HY4_PF_IHC_ORDER (indices into the sizes), the capture's outputs zeroed
    by the host before every replay, so that a replay that did not write them cannot pass."""
    mesh = mesh_device
    chips = mesh.get_num_devices()
    label = f"iHC site programs, two sizes in one session [{chips} chips, rows a chip {SIZES}]"
    names = ("mix (bf16)", "post (fp32)", "coefficients (fp32)")
    sets = []
    for rows in SIZES:
        hx, hg, hh = host_inputs(rows, chips, seed=5 * rows + chips)
        wrap = fake_wrap(mesh, chips, seed=rows + 1)
        sets.append(
            dict(
                rows=rows,
                x=upload(hx, mesh, ttnn.float32, True),
                g=upload(hg, mesh, ttnn.float32, True),
                h=upload(hh, mesh, ttnn.bfloat16, True),
                gathered=upload(host_gathered(rows, chips, seed=9 * rows + chips), mesh, ttnn.float32, True),
                wrap=wrap,
                consts=ihc_fused._consts(wrap, N * C),
            )
        )

    def fused(s):
        """(the spread coefficients, mix, post, coefficients): the four programs of a site at this size."""
        spread = ihc_fused.broadcast(s["g"])
        return (
            spread,
            ihc_fused.mix(s["x"], spread, N),
            ihc_fused.post(s["x"], s["h"], spread, N),
            ihc_fused.coefficient_program(s["gathered"], s["consts"], N, TP),
        )

    def zero(outs):
        """Every chip's copy of the outputs overwritten with zeros by the host (one host shard a chip, as
        fused/model/restore.py writes its image)."""
        for t in outs:
            zeros = torch.zeros([int(d) for d in t.shape], dtype=torch.float32)
            shards = [ttnn.from_torch(zeros, dtype=t.dtype, layout=ttnn.TILE_LAYOUT) for _ in range(chips)]
            ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh.shape), t)

    if MOCK:
        for s in sets:
            outs = fused(s)
            zero(outs)
            free(outs)
            logger.info(f"HY4_PF {label} {s['rows']} rows: compiled and placed on the mock")
        return

    for s in sets:  # (the op chains' values at each size: the reference)
        refs = (
            chain_mix(s["x"], s["g"]),
            chain_post(s["x"], s["h"], s["g"]),
            chain_coef(s["wrap"], s["gathered"], N * C),
        )
        ttnn.synchronize_device(mesh)
        s["want"] = [download(t, mesh, True) for t in refs]
        free(refs)

    ok = True

    def check(s, outs, when):
        nonlocal ok
        for name, want, t in zip(names, s["want"], outs[1:]):
            same, line = compare(name, want, download(t, mesh, True))
            ok = ok and same
            logger.info(f"HY4_PF {label} {s['rows']} rows, {when}: {line}")

    for turn in range(2):
        for s in sets:
            outs = fused(s)
            ttnn.synchronize_device(mesh)
            check(s, outs, f"eager, turn {turn}")
            free(outs)

    try:
        for s in sets:  # (one capture a size; its outputs stay allocated, so the next capture's buffers lie elsewhere)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                s["outs"] = fused(s)
            finally:
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            s["tid"] = tid
        for k, i in enumerate(ORDER):
            s = sets[i % len(sets)]
            zero(s["outs"])
            ttnn.synchronize_device(mesh)
            stale = download(s["outs"][1], mesh, True)
            assert not bool(stale.float().abs().any()), "the host's zeros did not reach the capture's output"
            ttnn.execute_trace(mesh, s["tid"], cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh)
            check(s, s["outs"], f"replay {k} (capture of this size, both captures alive)")
    finally:
        for s in sets:
            if "tid" in s:
                ttnn.release_trace(mesh, s["tid"])
            if "outs" in s:
                free(s["outs"])
    assert ok, f"{label}: a program's values are not the op chain's in every bit"
