# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The step's ends at 16 token rows (model/ends_fused.py EndsIn(rows=16), EndsHead(rows=16)) on a Stack(rows16=True):
the 16-row program sets' two sites on the root, their transport and arena.

    HY4_MOCK=1 pytest <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=20 pytest <this file> -x -k "test_in16 and solo"
    TT_METAL_OPERATION_TIMEOUT_SECONDS=20 pytest <this file> -x -k "test_head16 and solo"     (then "all")

test_in16    kernels/ends_in.cpp on both sites of the root (data movement only): 16 random ids -> F of rows 0..7 on
             the first site and of rows 8..15 on the second equal to the table's rows bit for bit, both sites'
             streams zero and their coefficient pages "post = 1"; after both sites' post programs the 4 streams of
             each of the 16 rows equal its embedding row; then forced rows on both sites and an id outside the table.
test_head16  the HEAD at 16 rows: both sites' pass with the head's entry and the final norm, x as [16, 32] row tiles
             to every chip, the 64 units (head_compute.cpp through hifi_mm16) clear of the second site's cores, the
             merges for 16 rows, 16 ids. x against the reference, every chip's logits against float64 on the device's
             x and its own shard, the ids against the first maximum over the chips' own logits.

Lines start with HY4_E16.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_ends_fused as TE
from models.experimental.hy4_preview.fused.model.tests import test_rows16 as R16
from models.experimental.hy4_preview.fused.model.tests.test_mock import galaxy
from models.experimental.hy4_preview.reference.ihc import ihc_expand
from models.experimental.hy4_preview.tests.common import pcc

C = TE.C
R = 2 * ROWS
RUNGS = {"solo": [(0, 0)], "all": None}
VOCAB = int(os.environ.get("HY4_FENDS_VOCAB", "4096"))


def root_site2(st, name, image=None):
    """A range of the second site in the root's arena as a [32, w] page matrix over its cores ("x": the streams,
    "coef": the coefficient pages)."""
    a16 = st.a16
    image = a16.read_arena(st.topo.root) if image is None else image
    lay = a16.lay
    return torch.cat(
        [
            A.bytes_pages(a16.arena_bytes(image, (c.x, c.y), getattr(lay, "s2_" + name), lay.s2_sizes[name]))
            for c in a16.site2.cores
        ],
        dim=1,
    )


def read_sites(st):
    """(F [16, C], streams [16, 4, C], post coefficients of every core of both sites [2, K, 8, 4])."""
    m16, a16 = st.mlp16, st.a16
    root = st.topo.chip(st.topo.root)
    rows = lambda t: ihc_layout.pages_to_rows(ttnn.to_torch(ttnn.get_device_tensors(t)[root]).float()[0, 0])
    f = torch.cat((rows(a16.site_f), rows(m16.site2_tensors["f"])))
    image = a16.read_arena(st.topo.root)
    streams = torch.cat((st.read_streams(), ihc_layout.pages_to_streams(root_site2(st, "x", image))))
    page1 = ttnn.to_torch(ttnn.get_device_tensors(st.site.coef)[root]).float()[0, 0]
    page2 = root_site2(st, "coef", image)
    K, lanes = st.site.K, st.site.lanes
    post = torch.stack(
        [
            torch.stack([ihc_layout.coef_from_page(p[:, 32 * k : 32 * k + 32], 8, lanes)[1] for k in range(K)])
            for p in (page1, page2)
        ]
    )
    return f, streams, post


def scribble(mesh, st, seed):
    """Other values in everything IN must write: both sites' F, streams and coefficient pages."""
    g = torch.Generator().manual_seed(seed)
    st.a16.scribble_site2(seed)  # (random bytes over the second site's ranges, its coefficient page included)
    st.mlp16.set_f(torch.randn(R, C, generator=g))
    st.set_streams(torch.randn(R, 4, C, generator=g))
    page = torch.randn(1, 1, 32, 32 * st.site.K, generator=g)
    host = ttnn.from_torch(
        page, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    ttnn.copy_host_to_device_tensor(host, st.site.coef)
    ttnn.synchronize_device(mesh)


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
def test_in16(mesh_device, rung):
    mesh = mesh_device
    coords = RUNGS[rung]
    st = R16.build(mesh, 1, small_streams=True, **({} if coords is None else {"chips": coords}))
    table = TE.random_table(VOCAB)
    ein = EF.EndsIn(st, table, rows=R)
    ttnn.synchronize_device(mesh)
    label = f"the ends at 16 rows, IN [{rung}]"
    g = torch.Generator().manual_seed(21)
    tokens = [int(v) for v in torch.randint(0, VOCAB, (R,), generator=g)]
    ids = EF.id_tensor(mesh, tokens)
    force = EF.id_tensor(mesh)
    post = st.mlp16.post_program()
    if is_mock():
        ein.launch(ids)
        ein.launch(ids, force)
        Stack.launch([("post", *post)])
        sites = [(len(s.cores), (s.cores[0].x, s.cores[0].y), row0) for s, _, _, _, row0 in ein.sites()]
        logger.info(f"HY4_E16 {label}: compiled on the mock; sites (cores, first core, first token row) {sites}")
        return
    scribble(mesh, st, 5)
    ein.launch(ids)
    ttnn.synchronize_device(mesh)
    want = ein.host_f(table, tokens)
    f, streams, coef = read_sites(st)
    logger.info(
        f"HY4_E16 {label}: F of the 16 rows equal to the table's rows: rows 0..7 (first site) "
        f"{torch.equal(f[:ROWS], want[:ROWS])}, rows 8..15 (second site) {torch.equal(f[ROWS:], want[ROWS:])}; "
        f"streams zero: {not bool(streams[:ROWS].any())}, {not bool(streams[ROWS:].any())}; coefficient pages "
        f"post = 1 on every core: {bool((coef[0] == 1).all())}, {bool((coef[1] == 1).all())}"
    )
    assert torch.equal(f, want), "F is not the embedding rows"
    assert not bool(streams.any()) and bool((coef == 1).all())
    Stack.launch([("post", *post)])
    ttnn.synchronize_device(mesh)
    _, streams, _ = read_sites(st)
    expanded = ihc_expand(want.unsqueeze(0), 4)[0]
    logger.info(
        f"HY4_E16 {label}: after both sites' post programs the 4 streams equal the embedding row: rows 0..7 "
        f"{torch.equal(streams[:ROWS], expanded[:ROWS])}, rows 8..15 {torch.equal(streams[ROWS:], expanded[ROWS:])}"
    )
    assert torch.equal(streams, expanded)
    # forced rows on both sites and an id outside the table on each
    fed = list(tokens)
    fed[6], fed[13] = VOCAB + 5, VOCAB + 9
    EF.write_ids(ids, fed)
    host = [None] * R
    host[2], host[5], host[8], host[15] = [(tokens[r] + 1 + r) % VOCAB for r in (2, 5, 8, 15)]
    ein.write_ids(force, host, forced=True)
    scribble(mesh, st, 6)
    ein.launch(ids, force)
    ttnn.synchronize_device(mesh)
    now = [host[r] if host[r] is not None else (0 if fed[r] >= VOCAB else fed[r]) for r in range(R)]
    f, _, _ = read_sites(st)
    logger.info(
        f"HY4_E16 {label}: with rows 2, 5, 8, 15 forced and the ids of rows 6 and 13 outside the table: F as "
        f"expected {torch.equal(f, ein.host_f(table, now))}"
    )
    assert torch.equal(f, ein.host_f(table, now))
    t0 = time.perf_counter()
    for _ in range(20):
        ein.launch(ids)
    ttnn.synchronize_device(mesh)
    each = (time.perf_counter() - t0) / 20 * 1e6
    fed[6], fed[13] = 0, 0
    f, _, _ = read_sites(st)
    assert torch.equal(f, ein.host_f(table, fed))
    logger.info(f"HY4_E16 {label}: 20 launches back to back, untraced: {each:.0f} us each from the host")


def build_head(mesh, coords, shard):
    fn, base, scale, norm_w = TE.random_head()
    st = R16.build(
        mesh,
        1,
        small_streams=True,
        extra_sites=[EF.head_site(fn, base, scale)],
        extra_gammas=[norm_w],
        **({} if coords is None else {"chips": coords}),
    )
    stream = EF.head_stream(mesh, shard)
    ttnn.synchronize_device(mesh)
    head = EF.EndsHead(st, 2, stream, K=TE.K, rows=R)
    return st, head, (fn, base, scale, norm_w)


def root_x(st):
    """x [16, C] as the two sites left it (BF16): rows 0..7 the first site's tensor, rows 8..15 the second's range."""
    a16 = st.a16
    root = st.topo.chip(st.topo.root)
    first = ihc_layout.pages_to_rows(ttnn.to_torch(ttnn.get_device_tensors(a16.xn)[root]).float()[0, 0])
    lay, image = a16.lay, a16.read_arena(st.topo.root)
    second = torch.cat(
        [
            A.bytes_pages(a16.arena_bytes(image, (c.x, c.y), lay.s2_xn, lay.s2_sizes["xn"]), True)
            for c in a16.site2.cores
        ],
        dim=1,
    )
    return torch.cat((first, ihc_layout.pages_to_rows(second)))


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
def test_head16(mesh_device, rung):
    mesh = mesh_device
    coords = RUNGS[rung]
    solo = coords is not None
    st, head, (fn, base, scale, norm_w) = build_head(mesh, coords, TE.random_shard(0) if solo else TE.random_shard)
    label = f"the ends at 16 rows, HEAD [{rung}]"
    chips = [st.topo.chip(c) for c in st.topo.chips]
    g = torch.Generator().manual_seed(3)
    streams = torch.randn(R, 4, C, generator=g)
    ids, kept = EF.id_tensor(mesh, [7] * R), EF.logits_tensor(mesh, R)
    if is_mock():
        head.launch(ids, kept)
        head.launch(ids)
        by_bank = {}
        for (x, y), bank, j in head.units:
            by_bank.setdefault(bank, []).append((x, y))
        for coord in [st.topo.root] + [c for c in st.topo.chips if c != st.topo.root][:1]:
            rows, kernels, cbs, worst, core = TE.head_audit(head, coord)
            logger.info(
                f"HY4_E16 {label} mock chip {coord}: {kernels} kernels, {cbs} CBs; {rows} (core, buffer) rows each "
                f"with one producer and one consumer; largest program-buffer set {worst} B on core {core}; with the "
                f"L1 tensors {worst + st.l1_bytes()} of {st.l1_report()['core']} B"
            )
        logger.info(
            f"HY4_E16 {label} mock: units by DRAM bank {by_bank}; list {head.list_bytes} B; hub arena ranges: logits "
            f"{head.a_logits}, slots {head.a_slots}, landings {head.a_land1} / {head.a_land2}, scratch "
            f"{head.a_scratch}, end {head.a_end} of {st.arena_bytes}; L1 tensors {st.l1_bytes()} B per core"
        )
        return
    st.set_streams(streams)
    st.mlp16.set_f(torch.zeros(R, C))  # (the leading post-mix adds post x 0)
    head.launch(ids, kept)
    ttnn.synchronize_device(mesh)
    status = st.status()
    logger.info(f"HY4_E16 {label}: status {status or 'empty'}")
    assert not status, f"words not at rest: {status}"

    def check(what):
        x = root_x(st)
        want_x = TE.reference_x(streams, fn, base, scale, norm_w)
        probes = [st.topo.chips[0], st.topo.chips[-1]] + [c for c in st.topo.chips if st.topo.is_head(c)][1:2]
        hubs = {c: head.read_hub(c) for c in dict.fromkeys(probes)}
        same = [torch.equal(hubs[c]["x"], x) for c in hubs]
        logits = EF.read_logits(kept, chips)
        worst, rounds, halves = (1.0, 0.0, None), {}, [1.0, 1.0]
        for n, chip in enumerate(chips):
            want = (x.double() @ TE.random_shard(0 if solo else chip).double().T).float()
            p, e = pcc(want, logits[n]), float((logits[n] - want).abs().max())
            if p < worst[0]:
                worst = (p, e, chip)
            halves = [min(halves[h], pcc(want[h * ROWS :][:ROWS], logits[n][h * ROWS :][:ROWS])) for h in (0, 1)]
            for name, (count, pc, err) in TE.column_rounds(head, logits[n], want).items():
                old = rounds.get(name, (1.0, 0.0))
                rounds[name] = (min(old[0], pc), max(old[1], err))
        whole = torch.cat([logits[n] for n in range(len(chips))], dim=-1)
        offsets = torch.tensor([chip * EF.VOCAB_PER_CHIP for chip in chips]).repeat_interleave(EF.VOCAB_PER_CHIP)
        keys, best = EF.host_best(whole, head.K)
        want_ids = [int(offsets[int(b)] + int(b) % EF.VOCAB_PER_CHIP) for b in best[:, 0]]
        got = EF.read_ids(ids, st.topo.chip(st.topo.root), rows=R)
        kept_same = torch.equal(hubs[st.topo.chips[0]]["logits"], logits[0])
        logger.info(
            f"HY4_E16 {label} {what}: x of the 16 rows against the reference pcc {pcc(want_x, x):.7f} (rows 0..7 "
            f"{pcc(want_x[:ROWS], x[:ROWS]):.7f}, rows 8..15 {pcc(want_x[ROWS:], x[ROWS:]):.7f}), max abs "
            f"{float((x - want_x).abs().max()):.3e}; the hub's x equal to the sites' on chips {list(hubs)}: {same}; "
            f"logits [16, {logits.shape[-1]}] of {len(chips)} chip(s) against float64 on x and their own shard: worst "
            f"pcc {worst[0]:.8f} (max abs {worst[1]:.3e}, chip {worst[2]}; rows 0..7 {halves[0]:.8f}, rows 8..15 "
            f"{halves[1]:.8f}); by the unit's round (min pcc, max abs) {rounds}; the hub's logits range equal to the "
            f"kept tensor {kept_same}; ids {got} = the first maximum over the chips' own logits {got == want_ids}"
        )
        assert pcc(want_x, x) > 0.99999 and all(same)
        assert worst[0] > 0.99999 and min(halves) > 0.99999 and kept_same
        assert got == want_ids, (got, want_ids)

    check("first launch")
    t0 = time.perf_counter()
    for _ in range(20):
        head.launch(ids, kept)
    ttnn.synchronize_device(mesh)
    each = (time.perf_counter() - t0) / 20 * 1e6
    assert not st.status()
    check("after 20 more launches")
    canary = head.canary_summary()
    logger.info(
        f"HY4_E16 {label}: 20 launches back to back, untraced: {each:.0f} us each from the host; canary on the "
        f"landings {canary}"
    )
    assert canary["failed"] == 0
    # the program alone as a trace: 20 replays behind one synchronize
    io, desc = head.program(ids, kept)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    ttnn.generic_op(io, desc)
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    times = []
    for _ in range(3):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(20):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append(1e6 * (time.perf_counter() - t0) / 20)
    ttnn.release_trace(mesh, trace)
    assert not st.status()
    check("after 60 traced replays")
    logger.info(f"HY4_E16 {label}: the HEAD program alone, traced: {[round(t, 1) for t in times]} us a replay")
