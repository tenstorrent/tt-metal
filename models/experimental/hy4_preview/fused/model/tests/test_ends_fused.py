# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The fused ends (model/ends_fused.py, PLAN.md section 46), piece by piece.

    HY4_MOCK=1 run_in_ktree.sh mk11_fends_mock <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mk11_fends_in_solo <this file> -x -k "test_in and solo"

test_in: kernels/ends_in.cpp on the root's site cores (data movement only, nothing over the fabric). A Stack with
random parameters; the host fills F, the streams and the coefficient page with other values, then:
  1. IN on 8 random ids: F equal to the table's rows bit for bit, the streams zero, the coefficients post = 1;
  2. the site's post program (what P1(post=True) of layer 0 does first): the 4 streams equal to the embedding row;
  3. IN again with two rows forced from the host and one id outside the table: the forced rows take the host's
     tokens, the others the fed-back ones, the id outside the table reads token 0;
  4. 20 launches back to back: the host's time of one (untraced).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.program import Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests.test_mock import build_random, galaxy
from models.experimental.hy4_preview.reference.ihc import ihc_expand

C = 6144
RUNGS = {"solo": [(0, 0)], "all": None}
VOCAB = int(os.environ.get("HY4_FENDS_VOCAB", "4096"))


def random_table(vocab, seed=11):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(vocab, C, generator=g) * 0.05).to(torch.bfloat16)


def scribble(mesh, st, seed=5):
    """Other values in everything IN must write: F, the streams, the coefficient page."""
    g = torch.Generator().manual_seed(seed)
    st.a.set_f(torch.randn(8, C, generator=g))
    st.set_streams(torch.randn(8, 4, C, generator=g))
    page = torch.randn(1, 1, 32, 32 * st.site.K, generator=g)
    host = ttnn.from_torch(page, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    ttnn.copy_host_to_device_tensor(host, st.site.coef)
    ttnn.synchronize_device(mesh)


def root_coef(st, core=0):
    """(pre [8, 4], post [8, 4]) of the root's coefficient page on site core ``core``."""
    page = ttnn.to_torch(ttnn.get_device_tensors(st.site.coef)[st.topo.chip(st.topo.root)]).float()[0, 0]
    return ihc_layout.coef_from_page(page[:, 32 * core : 32 * core + 32], 8, st.site.lanes)


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
def test_in(mesh_device, rung):
    mesh = mesh_device
    coords = RUNGS[rung]
    st = build_random(mesh, 2, **({} if coords is None else {"chips": coords}))
    table = random_table(VOCAB)
    t0 = time.perf_counter()
    ein = EF.EndsIn(st, table)
    ttnn.synchronize_device(mesh)
    logger.info(
        f"HY4_MK11 fused ends IN [{rung}]: table {VOCAB} x {C} BF16 to the device in {time.perf_counter() - t0:.1f} s; a core "
        f"moves {ein.slice} B of a token's row as {ein.slice // EF.PIECE} pieces to {ein.half} cores; L1 tensors {st.l1_bytes()} B per core"
    )
    g = torch.Generator().manual_seed(21)
    tokens = [int(v) for v in torch.randint(0, VOCAB, (8,), generator=g)]
    ids = EF.id_tensor(mesh, tokens)
    force = EF.id_tensor(mesh)
    post = st.layers[-1].mlp.post_program()
    scribble(mesh, st)
    ein.launch(ids)
    if is_mock():
        ein.launch(ids, force)
        Stack.launch([("post", *post)])
        logger.info(f"HY4_MK11 fused ends IN [{rung}]: compiled on the mock; program-cache entries {mesh.num_program_cache_entries()}")
        return
    ttnn.synchronize_device(mesh)
    want = ein.host_f(table, tokens)
    f = st.a.read_root()["f"]
    streams = st.read_streams()
    pre, coef_post = root_coef(st)
    logger.info(
        f"HY4_MK11 fused ends IN [{rung}]: F equal to the table's rows {torch.equal(f, want)} (max abs {float((f - want).abs().max()):.3e}); "
        f"streams zero {not bool(streams.any())}; coefficients post = 1 {bool((coef_post == 1).all())}, pre = 0 {not bool(pre.any())}"
    )
    assert torch.equal(f, want), "F is not the embedding rows"
    assert not bool(streams.any()) and bool((coef_post == 1).all())
    assert all(bool((root_coef(st, k)[1] == 1).all()) for k in range(st.site.K)), "a site core's coefficient page"
    # the leading post-mix of layer 0's P1: streams += post x F
    Stack.launch([("post", *post)])
    ttnn.synchronize_device(mesh)
    streams = st.read_streams()
    expanded = ihc_expand(want.unsqueeze(0), 4)[0]
    logger.info(f"HY4_MK11 fused ends IN [{rung}]: after the site's post program the 4 streams equal the embedding row: {torch.equal(streams, expanded)}")
    assert torch.equal(streams, expanded)
    # forced rows and an id outside the table
    fed = list(tokens)
    fed[6] = VOCAB + 5
    EF.write_ids(ids, fed)  # (the raw write: the asserting one, ein.write_ids, refuses this id)
    with pytest.raises(AssertionError):
        ein.write_ids(ids, fed)
    host = [None] * 8
    host[2], host[5] = (tokens[2] + 1) % VOCAB, (tokens[5] + 7) % VOCAB
    ein.write_ids(force, host, forced=True)
    scribble(mesh, st, seed=6)
    ein.launch(ids, force)
    ttnn.synchronize_device(mesh)
    now = list(tokens)
    now[2], now[5], now[6] = host[2], host[5], 0
    f = st.a.read_root()["f"]
    logger.info(f"HY4_MK11 fused ends IN [{rung}]: with rows 2 and 5 forced and row 6's id outside the table: F as expected {torch.equal(f, ein.host_f(table, now))}")
    assert torch.equal(f, ein.host_f(table, now))
    status = st.status()
    assert not status, f"words not at rest: {status}"
    t0 = time.perf_counter()
    for _ in range(20):
        ein.launch(ids)
    ttnn.synchronize_device(mesh)
    logger.info(f"HY4_MK11 fused ends IN [{rung}]: 20 launches back to back, untraced: {(time.perf_counter() - t0) / 20 * 1e6:.0f} us each from the host")
    f = st.a.read_root()["f"]
    fed[6] = 0
    assert torch.equal(f, ein.host_f(table, fed))


# ------------------------------------------------------------------------------------------------ HEAD
from models.experimental.hy4_preview.fused.layer_attn import program as A  # noqa: E402
from models.experimental.hy4_preview.reference.ihc import IHCConfig, IHCHead  # noqa: E402
from models.experimental.hy4_preview.tests.common import pcc  # noqa: E402

LAYERS = 2
K = int(os.environ.get("HY4_FENDS_K", "1"))


def random_head(seed=31):
    g = torch.Generator().manual_seed(seed)
    fn = torch.randn(4, 4 * C, generator=g) * 0.02
    base = torch.randn(4, generator=g)
    scale = torch.tensor([0.01])
    norm_w = 1.0 + 0.1 * torch.randn(C, generator=g)
    return fn, base, scale, norm_w


def random_shard(chip, seed=41):
    g = torch.Generator().manual_seed(seed + chip)
    return (torch.randn(EF.VOCAB_PER_CHIP, C, generator=g) * 0.05).to(torch.bfloat16)


def reference_x(streams, fn, base, scale, norm_w):
    """reference/ihc.py IHCHead on the streams [8, 4, C], then the final RMSNorm (eps 1e-5) with its weight: fp32."""
    cfg = IHCConfig(dim=C)
    head = IHCHead(cfg)
    head.fn.data, head.base.data, head.scale.data = fn.float(), base.float(), scale.float()
    with torch.no_grad():
        y = head(streams.float().unsqueeze(0))[0]
    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + cfg.norm_eps) * norm_w.float()


def head_audit(head, coord):
    """One producer and one consumer processor per circular buffer of the HEAD's own kernels on a chip, and no
    buffer id declared twice on a core (the root also carries the site's buffers)."""
    desc, _ = head._chip_program(coord, EF.id_tensor(head.mesh), None)
    roles = {  # kernel file -> (pushes, pops or waits on)
        "stream_reader.cpp": ([EF.CB_W], []),
        "head_unit.cpp": ([EF.CB_X], [EF.CB_OUT]),
        "head_compute.cpp": ([EF.CB_OUT], [EF.CB_X, EF.CB_W]),
        "head_hub.cpp": ([], []),
    }
    table = {}
    for kernel in desc.kernels:
        name = str(kernel.kernel_source).split("/")[-1]
        if name not in roles:
            continue
        for kind, ids in zip(("push", "pop"), roles[name]):
            for core in ttnn.corerange_to_cores(kernel.core_ranges):
                for cb in ids:
                    table.setdefault(((core.x, core.y), cb), {"push": [], "pop": []})[kind].append(name)
    bad = {k: v for k, v in table.items() if len(v["push"]) != 1 or len(v["pop"]) != 1}
    assert not bad, f"{coord}: buffers without exactly one producer and one consumer: {list(bad.items())[:4]}"
    seen = set()
    for cb in desc.cbs:
        for fmt in cb.format_descriptors:
            for core in ttnn.corerange_to_cores(cb.core_ranges):
                key = (core.x, core.y, fmt.buffer_index)
                assert key not in seen, f"{coord}: circular buffer {fmt.buffer_index} twice on core {(core.x, core.y)}"
                seen.add(key)
    per_core = {}
    for cb in desc.cbs:
        backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
        if not backed:
            for c in ttnn.corerange_to_cores(cb.core_ranges):
                per_core[(c.x, c.y)] = per_core.get((c.x, c.y), 0) + cb.total_size
    worst = max(per_core, key=per_core.get)
    return len(table), len(desc.kernels), len(desc.cbs), per_core[worst], worst


def column_rounds(head, logits, want):
    """{"first column of a two-column unit" | "second column" | "the one-column units": (ids, pcc, max abs)} of the
    device's logits [8, 3776] against the host's: a fault of the compute kernel's second round shows as its own
    line."""
    groups = {"first": [], "second": [], "single": []}
    for col in range(EF.COLS):
        i = col % EF.COLS_PER_BANK
        name = "single" if i == EF.COLS_PER_BANK - 1 else ("first" if i % 2 == 0 else "second")
        groups[name] += [t for t in range(col * 32, col * 32 + 32) if t < logits.shape[-1]]
    out = {}
    for name, ids in groups.items():
        idx = torch.tensor(ids)
        a, b = logits[:, idx], want[:, idx]
        out[name] = (len(ids), round(pcc(b, a), 8), float(f"{float((a - b).abs().max()):.3e}"))
    return out


def build_head(mesh, coords, parse_only=False, virtual=None, shard=None):
    fn, base, scale, norm_w = random_head()
    kw = {} if coords is None else {"chips": coords}
    if os.environ.get("HY4_FENDS_TIMING") == "1":
        kw["timing"] = True
    if parse_only:
        kw.update(parse_only=True, attn_kwargs=dict(parse_only=True))
    st = build_random(mesh, LAYERS, extra_sites=[EF.head_site(fn, base, scale)], extra_gammas=[norm_w], **kw)
    t0 = time.perf_counter()
    stream = EF.head_stream(mesh, shard if shard is not None else random_shard(0))
    ttnn.synchronize_device(mesh)
    seconds = time.perf_counter() - t0
    head = EF.EndsHead(st, 2 * LAYERS, stream, K=K, virtual=virtual)
    return st, head, (fn, base, scale, norm_w), seconds


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS))
def test_head_mock(mesh_device, rung):
    """The HEAD program assembled and compiled for the rung's chips: audits, L1, the units' placement."""
    if not is_mock():
        pytest.skip("the mock's compile and size check")
    mesh = mesh_device
    st, head, _, _ = build_head(mesh, RUNGS[rung])
    ids, kept = EF.id_tensor(mesh), EF.logits_tensor(mesh)
    before = mesh.num_program_cache_entries()
    head.launch(ids, kept)
    head.launch(ids)
    by_bank = {}
    for (x, y), bank, j in head.units:
        by_bank.setdefault(bank, []).append((x, y))
    logger.info(f"HY4_MK11 fused ends HEAD [{rung}] mock: units by DRAM bank {by_bank}")
    coords = [st.topo.root] + [c for c in st.topo.chips if st.topo.is_head(c) and c != st.topo.root][:1] + [c for c in st.topo.chips if not st.topo.is_head(c)][:1]
    for coord in coords:
        rows, kernels, cbs, worst, core = head_audit(head, coord)
        logger.info(
            f"HY4_MK11 fused ends HEAD [{rung}] mock chip {coord}: {kernels} kernels, {cbs} CBs; {rows} (core, buffer) rows each with one "
            f"producer and one consumer; largest program-buffer set {worst} B on core {core}; with the L1 tensors "
            f"{worst + st.l1_bytes()} of {st.l1_report()['core']} B"
        )
    feed = head.feed_audit()
    two = next(r for r in feed if r[2] == 0)
    second = next(r for r in feed if r[2] == 0 and r[3] == 1)
    one = next(r for r in feed if r[2] == EF.UNITS_PER_BANK - 1)
    logger.info(
        f"HY4_MK11 fused ends HEAD [{rung}] mock feed audit: {len(feed)} (unit, column) rows = {len({r[4] for r in feed})} tile columns on "
        f"{len({r[0] for r in feed})} units; x held (pushed 192 once, never popped); a two-column unit (bank {two[1]}, index 0): column 0 = tile "
        f"column {two[4]} {two[5]}, column 1 = tile column {second[4]} {second[5]}; the one-column unit of a bank (index 7): tile column {one[4]} {one[5]}; "
        f"units with one column {sum(1 for r in feed if r[2] == EF.UNITS_PER_BANK - 1)}"
    )
    assert len(feed) == EF.COLS and sorted(r[4] for r in feed) == list(range(EF.COLS))
    logger.info(
        f"HY4_MK11 fused ends HEAD [{rung}] mock: K {head.K}, list {head.list_bytes} B; hub arena ranges: logits {EF.A_LOGITS}, slots "
        f"{head.a_slots}, landings {head.a_land1} / {head.a_land2}, scratch {head.a_scratch}, end {head.a_end} of {A.ARENA_BYTES}; "
        f"L1 tensors {st.l1_bytes()} B per core; program-cache entries {before} -> {mesh.num_program_cache_entries()}"
    )


@galaxy
def test_head_solo(mesh_device):
    """The root alone, no fabric connection: the site's pass with the head's entry and the final norm, the sender's
    own copy of x, the hub, the 64 units (head_compute.cpp), the merge, the ids."""
    mesh = mesh_device
    shard = random_shard(0)
    st, head, (fn, base, scale, norm_w), seconds = build_head(mesh, [(0, 0)], shard=shard)
    logger.info(f"HY4_MK11 fused ends HEAD solo: the head stream (47.2 MB a chip) made and written in {seconds:.1f} s")
    g = torch.Generator().manual_seed(3)
    streams = torch.randn(8, 4, C, generator=g)
    st.set_streams(streams)
    st.a.set_f(torch.zeros(8, C))  # (the leading post-mix adds post x 0)
    ids, kept = EF.id_tensor(mesh, [7] * 8), EF.logits_tensor(mesh)
    head.launch(ids, kept)
    if is_mock():
        return
    ttnn.synchronize_device(mesh)
    status = st.status()
    logger.info(f"HY4_MK11 fused ends HEAD solo: status {status or 'empty'}")
    assert not status, f"words not at rest: {status}"
    root = (0, 0)
    x = st.a.read_root()["x"]
    want_x = reference_x(streams, fn, base, scale, norm_w)
    hub = head.read_hub(root)
    logger.info(
        f"HY4_MK11 fused ends HEAD solo: x (head readout + final norm, BF16) against the reference pcc {pcc(want_x, x):.7f}, max abs "
        f"{float((x - want_x).abs().max()):.3e} (BF16 step at the largest value {float(want_x.abs().max()) * 2.0**-8:.3e}); the hub's x equal to "
        f"the site's {torch.equal(hub['x'], x)}"
    )
    assert pcc(want_x, x) > 0.99999 and torch.equal(hub["x"], x)
    logits = EF.read_logits(kept, [0])[0]
    want = (x.double() @ shard.double().T).float()
    err = (logits - want).abs()
    logger.info(
        f"HY4_MK11 fused ends HEAD solo: logits [8, {logits.shape[1]}] against float64 on the device's x and the stored BF16 head: pcc "
        f"{pcc(want, logits):.8f}, max abs {float(err.max()):.3e}, rms {float(err.pow(2).mean().sqrt()):.3e} (logits rms {float(want.pow(2).mean().sqrt()):.3f}); "
        f"the hub's logits range equal to the kept tensor {torch.equal(hub['logits'], logits)}"
    )
    by_round = column_rounds(head, logits, want)
    logger.info(f"HY4_MK11 fused ends HEAD solo: logits by the unit's round: {by_round}")
    assert pcc(want, logits) > 0.99999 and torch.equal(hub["logits"], logits)
    assert all(v[1] > 0.99999 for v in by_round.values()), "a round of the units is off"
    keys, best = EF.host_best(logits, head.K)
    got = EF.read_ids(ids)
    host_ids = [int(v) for v in want.argmax(-1)]
    lists = hub["lists"]
    logger.info(
        f"HY4_MK11 fused ends HEAD solo: ids {got}; the first maximum of the device's own logits {[int(v) for v in best[:, 0]]}; of the "
        f"host's logits {host_ids}; the hub's final list equal to the K best of the device's logits: keys "
        f"{torch.equal(lists[2][:, :, 0], keys)}, ids {torch.equal(lists[2][:, :, 1], best)}"
    )
    assert got == [int(v) for v in best[:, 0]], "the ids are not the argmax of the device's logits"
    assert torch.equal(lists[2][:, :, 0], keys) and torch.equal(lists[2][:, :, 1], best)
    t0 = time.perf_counter()
    for _ in range(20):
        head.launch(ids, kept)
    ttnn.synchronize_device(mesh)
    logger.info(f"HY4_MK11 fused ends HEAD solo: 20 launches back to back, untraced: {(time.perf_counter() - t0) / 20 * 1e6:.0f} us each from the host")
    assert not st.status() and EF.read_ids(ids) == got
    log_stamps(st, head, "solo")


def log_stamps(st, head, what):
    """The hubs' stamps of the last run (Stack(timing=True)): us from the hub's start."""
    if not st.timing:
        return
    stamps = head.mt.stamps(lambda coord: head.hub)
    words = head.mt.read_words()
    for coord in sorted(stamps):
        s = stamps[coord] + [int(head.mt.core_words(words[coord], head.hub)[15])]
        d = [((v - s[0]) & 0xFFFFFFFF) / 1000.0 for v in s]
        mb = EF.COLS * EF.ITEM / 1e6
        units = d[3] - d[2]
        logger.info(
            f"HY4_MK11 fused ends HEAD {what} stamps chip {coord}: x arrived {d[1]:.1f} us, units released {d[2]:.1f}, every list in "
            f"{d[3]:.1f}, handed on {d[4]:.1f}; release to lists {units:.1f} us = {mb / units * 1e3:.0f} GB/s for the {mb:.1f} MB stream"
        )


VIRTUAL = {
    "vhead": dict(mode=EF.MODE_HEAD, n1=4, idx1=1, n2=8, idx2=3),
    "vroot": dict(mode=EF.MODE_ROOT, n1=4, idx1=0, n2=8, idx2=0),
}


def read_list(st, head, coord, offset):
    """(keys [8, K], ids [8, K]) of one list in the hub's arena at ``offset``."""
    import numpy as np

    raw = st.a.arena_bytes(st.a.read_arena(coord), head.hub, offset, head.list_bytes)
    pairs = torch.from_numpy(np.frombuffer(raw, dtype=np.uint32).astype(np.int64)).reshape(8, head.K, 2)
    return pairs[:, :, 0], pairs[:, :, 1]


@galaxy
@pytest.mark.parametrize("form", list(VIRTUAL))
def test_head_virtual(mesh_device, form):
    """ONE chip as a head (vhead) and as the root (vroot) of the whole mesh, its partners' lists and arrival counts
    written by the host: every chip-local path of the two reduce stages without the fabric. Two launches: partners
    that win some rows by larger keys; then partners that tie with the chip's own best key (a lower id must win, a
    higher id must lose)."""
    mesh = mesh_device
    v = VIRTUAL[form]
    shard = random_shard(0)
    st, head, _, _ = build_head(mesh, [(0, 0)], shard=shard, virtual=v)
    root, Kc = (0, 0), head.K
    g = torch.Generator().manual_seed(9)
    st.set_streams(torch.randn(8, 4, C, generator=g))
    st.a.set_f(torch.zeros(8, C))
    ids, kept = EF.id_tensor(mesh, [7] * 8), EF.logits_tensor(mesh)
    key = lambda value: EF.sort_key(torch.full((8, Kc), float(value)))

    def partners(n, skip, winners, tie=None):
        """n slots but ``skip``: slot i wins rows winners[i] with a key above every logit and loses the others;
        tie: (own keys, own ids): slot `first` repeats the chip's key on row 5 with a LOWER id and on row 6 with a
        higher one."""
        out = {}
        first = min(i for i in range(n) if i != skip)
        for i in range(n):
            if i == skip:
                continue
            keys, tok = key(-1000.0 - i), torch.full((8, Kc), 100_000 + 1000 * i) + torch.arange(Kc)
            for r in winners.get(i, []):
                keys[r] = EF.sort_key(torch.full((Kc,), 500.0 + i)) - torch.arange(Kc)
            if tie is not None and i == first:
                keys[5, 0], tok[5, 0] = tie[0][5, 0], max(int(tie[1][5, 0]) - 1, 0)
                keys[6, 0], tok[6, 0] = tie[0][6, 0], int(tie[1][6, 0]) + 1
            out[i] = (keys, tok)
        return out

    def run(tie=None):
        land1 = partners(v["n1"], v["idx1"], {(v["idx1"] + 1) % v["n1"]: [0], (v["idx1"] + 2) % v["n1"]: [1]}, tie)
        land2 = partners(v["n2"], v["idx2"], {(v["idx2"] + 1) % v["n2"]: [2], (v["idx2"] + 5) % v["n2"]: [1, 3]}) if v["mode"] == EF.MODE_ROOT else {}
        head.write_partners(root, land1, land2)
        head.launch(ids, kept)
        return land1, land2

    land1, land2 = run()
    if is_mock():
        return
    ttnn.synchronize_device(mesh)

    def check(land1, land2, what):
        status = st.status()
        hub = head.read_hub(root)
        own = (hub["lists"][0][:, :, 0], hub["lists"][0][:, :, 1])
        logits = EF.read_logits(kept, [0])[0]
        keys, best = EF.host_best(logits, Kc)
        assert torch.equal(own[0], keys) and torch.equal(own[1], best), "the chip's own list"
        row = EF.host_merge([own] + [land1[i] for i in sorted(land1)], Kc)
        got_row = (hub["lists"][1][:, :, 0], hub["lists"][1][:, :, 1])
        ok_row = torch.equal(got_row[0], row[0]) and torch.equal(got_row[1], row[1])
        if v["mode"] == EF.MODE_HEAD:
            sent = read_list(st, head, root, head.a_land2 + v["idx2"] * head.list_bytes)
            ok_sent = torch.equal(sent[0], row[0]) and torch.equal(sent[1], row[1])
            logger.info(
                f"HY4_MK11 fused ends HEAD {form} {what}: row list = the host's merge of the chip's and 3 partners' {ok_row}; rows won by a "
                f"partner {[r for r in range(8) if int(row[1][r, 0]) >= 100_000 or int(row[1][r, 0]) != int(own[1][r, 0])]}; the list in the "
                f"chip's own stage-2 slot (through the sender) equal {ok_sent}; status {status}"
            )
            assert ok_row and ok_sent
            # (the one count the chip's own op left in its own stage-2 word: nobody takes it on a head)
            assert status and all(val == {EF.tp.W_S2: "0x1"} and k[-2:] == (root, head.hub) for k, val in status.items()), f"expected only the own stage-2 count: {status}"
            st.reset()
        else:
            final = EF.host_merge([row] + [land2[i] for i in sorted(land2)], Kc)
            got = (hub["lists"][2][:, :, 0], hub["lists"][2][:, :, 1])
            ok = torch.equal(got[0], final[0]) and torch.equal(got[1], final[1])
            tokens = EF.read_ids(ids)
            logger.info(
                f"HY4_MK11 fused ends HEAD {form} {what}: row list = the host's merge {ok_row}; final list = the host's merge with 7 heads "
                f"{ok}; ids {tokens} = the final list's first {tokens == [int(x) for x in final[1][:, 0]]}; status {status or 'empty'}"
            )
            assert ok_row and ok and tokens == [int(x) for x in final[1][:, 0]] and not status
        return own

    own = check(land1, land2, "partners winning rows")
    land1, land2 = run(tie=own)
    ttnn.synchronize_device(mesh)
    check(land1, land2, "ties on rows 5 (lower id) and 6 (higher id)")
    hub = head.read_hub(root)
    row = hub["lists"][1]
    logger.info(
        f"HY4_MK11 fused ends HEAD {form}: tie rows: row 5 own id {int(own[1][5, 0])} -> {int(row[5, 0, 1])} (the lower id), row 6 own id "
        f"{int(own[1][6, 0])} -> {int(row[6, 0, 1])} (kept)"
    )
    assert int(row[6, 0, 1]) == int(own[1][6, 0]) and (int(own[1][5, 0]) == 0 or int(row[5, 0, 1]) == int(own[1][5, 0]) - 1)


@galaxy
def test_head_parse(mesh_device):
    """32 chips, every sender parse-only (it writes its argument table as it read it to a page and opens no fabric
    connection): each chip's page against the table the host built. Nothing travels, so every hub runs into its
    bounded waits (short here) and leaves a status; the units still compute."""
    mesh = mesh_device
    fn, base, scale, norm_w = random_head()
    st = build_random(
        mesh, LAYERS, extra_sites=[EF.head_site(fn, base, scale)], extra_gammas=[norm_w], parse_only=True,
        attn_kwargs=dict(parse_only=True), wait_limit=2_000_000,
    )
    head = EF.EndsHead(st, 2 * LAYERS, EF.head_stream(mesh, random_shard(0)), K=K)
    ids = EF.id_tensor(mesh)
    head.launch(ids)
    if is_mock():
        return
    ttnn.synchronize_device(mesh)
    wrong = []
    for coord in st.topo.chips:
        page, want = head.read_parsed(coord)
        if page != want:
            wrong.append((coord, [(i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(page, want)) if a != b][:6]))
    status = st.status()
    logger.info(
        f"HY4_MK11 fused ends HEAD parse-only on {len(st.topo.chips)} chips: sender pages equal to the host's tables on "
        f"{len(st.topo.chips) - len(wrong)} chips; words left by the bounded waits on {len(status)} cores (expected: nothing travelled)"
    )
    assert not wrong, f"sender pages differ: {wrong[:3]}"
    # what the bounded waits must have left, and nothing else: on every hub the code of its LAST wait that ran out
    # (no x: 0xC1; a head then its row's lists: 0xD2; the root then the heads' lists: 0xD3), each with 0 seen; on
    # every sender core the ready bit of the one op that was handed over to a sender that had already returned
    expected = {}
    for coord in st.topo.chips:
        code = 0xD3 if coord == st.topo.root else (0xD2 if st.topo.is_head(coord) else 0xC1)
        expected[(coord, head.hub)] = {EF.tp.W_STATUS: hex(code << 24)}
        expected[(coord, tuple(head.sender_core))] = {EF.tp.W_READY: hex(EF.Sender.bit(0))}
    got = {k[-2:]: val for k, val in status.items()}
    extra = {k: val for k, val in got.items() if expected.get(k) != val}
    missing = {k: val for k, val in expected.items() if k not in got}
    logger.info(f"HY4_MK11 fused ends HEAD parse-only: statuses as expected on {len(expected) - len(missing)} of {len(expected)} cores; others {extra}; missing {missing}")
    assert not extra and not missing
    st.reset()
    head.reset()
    ttnn.synchronize_device(mesh)
    assert not st.status()


MESH_RUNGS = {"rowpair": [(0, 0), (0, 1)], "colpair": [(0, 0), (1, 0)], "square": [(0, 0), (0, 1), (1, 0), (1, 1)], "all": None}


@galaxy
@pytest.mark.parametrize("rung", list(MESH_RUNGS))
def test_head_mesh(mesh_device, rung):
    """The HEAD over the fabric on a part of the mesh and on all of it: every chip its own shard of a random head;
    x on the chips, every chip's logits, and the ids against the first maximum over all chips' own logits."""
    mesh = mesh_device
    coords = MESH_RUNGS[rung]
    st, head, (fn, base, scale, norm_w), seconds = build_head(mesh, coords, shard=random_shard)
    chips = [st.topo.chip(c) for c in st.topo.chips]
    logger.info(f"HY4_MK11 fused ends HEAD [{rung}]: {len(chips)} chips; 32 head streams made and written in {seconds:.1f} s")
    g = torch.Generator().manual_seed(3)
    streams = torch.randn(8, 4, C, generator=g)
    st.set_streams(streams)
    st.a.set_f(torch.zeros(8, C))
    ids, kept = EF.id_tensor(mesh, [7] * 8), EF.logits_tensor(mesh)
    head.launch(ids, kept)
    if is_mock():
        return
    ttnn.synchronize_device(mesh)
    status = st.status()
    logger.info(f"HY4_MK11 fused ends HEAD [{rung}]: status {status or 'empty'}")
    assert not status, f"words not at rest: {status}"

    def check(what):
        x = st.a.read_root()["x"]
        want_x = reference_x(streams, fn, base, scale, norm_w)
        probes = [st.topo.chips[0], st.topo.chips[-1]] + [c for c in st.topo.chips if st.topo.is_head(c)][1:2]
        same = [torch.equal(head.read_hub(c)["x"], x) for c in probes]
        logits = EF.read_logits(kept, chips)
        worst, rounds = (1.0, 0.0, None), {}
        for n, chip in enumerate(chips):
            want = (x.double() @ random_shard(chip).double().T).float()
            p, e = pcc(want, logits[n]), float((logits[n] - want).abs().max())
            if p < worst[0]:
                worst = (p, e, chip)
            for name, (count, pc, err) in column_rounds(head, logits[n], want).items():
                old = rounds.get(name, (1.0, 0.0))
                rounds[name] = (min(old[0], pc), max(old[1], err))
        whole = torch.cat([logits[n] for n in range(len(chips))], dim=-1)  # the chips' shards in the order of their ids
        offsets = torch.tensor([chip * EF.VOCAB_PER_CHIP for chip in chips]).repeat_interleave(EF.VOCAB_PER_CHIP)
        keys, best = EF.host_best(whole, head.K)
        want_ids = [int(offsets[int(b)] + int(b) % EF.VOCAB_PER_CHIP) for b in best[:, 0]]
        got = EF.read_ids(ids)
        logger.info(
            f"HY4_MK11 fused ends HEAD [{rung}] {what}: x against the reference pcc {pcc(want_x, x):.7f}; the hub's x equal to the root's on "
            f"chips {probes}: {same}; logits of {len(chips)} chips against float64 on x and their own shard: worst pcc {worst[0]:.8f} "
            f"(max abs {worst[1]:.3e}, chip {worst[2]}); by the unit's round (min pcc, max abs) {rounds}; ids {got} = the first maximum "
            f"over the chips' own logits {got == want_ids} (owner chips {[i // EF.VOCAB_PER_CHIP for i in got]})"
        )
        assert all(same) and worst[0] > 0.99999 and got == want_ids

    check("first launch")
    t0 = time.perf_counter()
    for _ in range(20):
        head.launch(ids, kept)
    ttnn.synchronize_device(mesh)
    logger.info(f"HY4_MK11 fused ends HEAD [{rung}]: 20 launches back to back, untraced: {(time.perf_counter() - t0) / 20 * 1e6:.0f} us each from the host")
    assert not st.status()
    check("after 20 more launches")
    log_stamps(st, head, rung)
