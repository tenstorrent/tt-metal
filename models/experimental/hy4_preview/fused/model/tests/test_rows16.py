# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fused/model/program.py Stack(rows16=True): the 16-row program sets and the 8-row sets on their layout, chosen per
pass. On the mock: every program of an 8-row step and of a 16-row pass of the shared-indexer MoE layers is
assembled and compiled, and its L1 need logged.

    HY4_MOCK=1 pytest <this file>

What a 16-row pass is today: per layer P1 (no leading post-mix), P2 and the MLP program without the attention's
contribution (Stack.layer_programs16; goal50/mlp/NEEDS_ATTN_16.md). Lines start with HY4_R16M."""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests.test_mock import galaxy, random_site
from models.experimental.hy4_preview.fused.moe import layout as ML
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections.tests.harness import random_reference, tables
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL
from models.experimental.hy4_preview.fused.sparse_mla.tests import harness as hs


def build(
    mesh_device,
    layers,
    crafted=False,
    extra_sites=(),
    extra_gammas=(),
    small_streams=None,
    pairs=False,
    moe_from=None,
    dense_first=False,
    **kw,
):
    """A Stack(rows16=True) of ``layers`` shared-indexer MoE layers with random parameters and zero expert weights
    (placeholder streams on the mock), a cache of 8 users for the 8-row sets and one of 16 users for the 16-row
    sets. extra_sites / extra_gammas: further entries of the site table (the head's). small_streams=True: the
    placeholder streams on the board too (a test that launches no MLP program).
    pairs: users 8 + u of the 16-user cache hold the rows of user u of the 8-user cache and select the same rows:
    token rows u and 8 + u of a 16-row pass read what token row u of an 8-row step reads (tests/test_chain16.py).
    moe_from: layer n's MLP half is checkpoint layer moe_from + n's (its prepared expert streams, its router weight
    and bias) in place of zero experts under a random router.
    dense_first: layer 0's MLP half is the dense FFN (on the board: checkpoint layer 0's prepared streams): in a
    16-row pass its 8-row program on each site in turn (Stack._dense2)."""
    g = torch.Generator().manual_seed(1)
    st = Stack(mesh_device, rows16=True, mlp_split="tp8g4", **kw)
    st.set_sites(
        [random_site(g) for _ in range(2 * layers)] + list(extra_sites),
        [torch.ones(A.HIDDEN) for _ in range(2 * layers)] + list(extra_gammas),
    )
    real = moe_from is not None and not is_mock()
    small_stream = lambda: ML.to_device_stream(mesh_device, torch.zeros(64, 256))
    if real:
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        small = zero = None
    elif is_mock() if small_streams is None else small_streams:
        small = lambda: ML.to_device_stream(mesh_device, torch.zeros(64, 256))
    else:  # (the board reads the picked experts: zero streams of the layout's size, one pair for all layers)
        from models.experimental.hy4_preview.fused.layer_mlp.tests import test_split as ts

        zero = ts.zero_streams(mesh_device, "tp8g4")
        small = None
    for n in range(layers):
        ref, _, _ = random_reference(n, False)
        router = torch.eye(256, A.HIDDEN) if crafted else torch.randn(256, A.HIDDEN, generator=g) * 0.01
        bias = torch.zeros(256)
        if real:
            name = f"model.layers.{moe_from + n}.mlp.gate."
            router, bias = PP.checkpoint_tensors([name + "weight", name + "e_score_correction_bias"])
        dense = dense_first and n == 0
        if dense:  # (the board streams checkpoint layer 0's dense FFN; the mock compiles on placeholders)
            mlp = dict(dense=True, streams=(small_stream(), small_stream()) if is_mock() else None, moe_layer=0)
        else:
            mlp = dict(
                # (crafted: expert e reads hidden channel e, so that crafted streams give the picks a test wants)
                router_weight=router,
                router_bias=bias,
                streams=None if real else ((small(), small()) if small is not None else zero),
                moe_layer=moe_from + n if real else None,
            )
        st.add_layer(
            n,
            L.layer_weights(ref.weights(), None),
            torch.randn(64, generator=g),
            2 * n,
            2 * n + 1,
            cache_layer=n,
            **mlp,
        )
        logger.info(f"HY4_R16M mock: layer {n} added, L1 tensors {st.l1_bytes()} B per core")
    for users, set_cache in ((ROWS, st.set_cache), (2 * ROWS, st.set_cache16)):
        cfg = SL.SparseMlaConfig(rows_per_slot=64, num_layers=layers, users=users)
        if pairs:  # (slot = user x layers + layer: the 8 users' slots, then the same again)
            latent, rope = hs.random_latents(ROWS * layers, cfg.rows_per_slot, cfg, seed=3)
            latent, rope = (torch.cat([v] * (users // ROWS)) for v in (latent, rope))
        else:
            latent, rope = hs.random_latents(cfg.users * layers, cfg.rows_per_slot, cfg, seed=3)
        packed = hs.pack_rows(mesh_device, latent[:, None], rope[:, None])
        kv = ttnn.to_memory_config(packed, hs.kv_memory_config(mesh_device, cfg))
        ttnn.deallocate(packed)
        user = (lambda u: u % ROWS) if pairs else (lambda u: u)
        sel = hs.make_selection(mesh_device, cfg, [hs.spread_ids(cfg, 8, seed=20 + user(u)) for u in range(cfg.users)])
        set_cache(cfg, kv, sel)
    _, _, cos, sin = tables(2 * ROWS)
    st.set_rope(cos[:ROWS], sin[:ROWS])
    st.set_rope(cos, sin)
    st.set_streams(torch.randn(2 * ROWS, 4, A.HIDDEN, generator=g))
    return st


def cb_sets(programs_desc, coords):
    """{coord: (largest circular buffer set of the chip's program, its core)}."""
    out = {}
    for coord in coords:
        desc = programs_desc(coord)
        per_core = {}
        for cb in desc.cbs:
            backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
            if backed:
                continue
            for c in ttnn.corerange_to_cores(cb.core_ranges):
                per_core[(c.x, c.y)] = per_core.get((c.x, c.y), 0) + cb.total_size
        worst = max(per_core, key=per_core.get)
        out[coord] = (per_core[worst], worst)
    return out


@galaxy
@pytest.mark.parametrize("layers", [1, 3], ids=["one", "three"])
def test_mock(mesh_device, layers):
    if not is_mock():
        pytest.skip("the mock's compile and size check")
    st = build(mesh_device, layers)
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    tensors, core = view.total_bytes_allocated_per_bank, view.total_bytes_per_bank
    logger.info(
        f"HY4_R16M mock {layers} layer(s): both program sets built; L1 tensors {tensors} of {core} B per core; arena "
        f"{st.arena_bytes} B; MLP ranges {st.mlp_ranges}, hub x / out at {st.hub_x} / {st.hub_out}"
    )
    # an 8-row step on the 16-row layout: every program, as today's step_programs
    programs = st.step_programs()
    Stack.launch(programs)
    logger.info(
        f"HY4_R16M mock {layers} layer(s): the 8-row step on the 16-row layout: {len(programs)} programs compiled"
    )
    # a 16-row pass: per layer P1, P2, MLP
    n16 = 0
    for state in st.layers:
        trio = st.layer_programs16(state)
        Stack.launch(trio)
        n16 += len(trio)
    logger.info(f"HY4_R16M mock {layers} layer(s): a 16-row pass: {n16} programs compiled")
    state = st.layers[-1]
    coords = [(0, 0), (1, 0), (0, 1)]
    st._use(state)
    a, a16 = st.a, st.a16
    rows = {
        "8-row P1": cb_sets(lambda c: a._p1_chip(c, True)[0], coords),
        "8-row P2": cb_sets(lambda c: st._p2_chip(c, "all")[0], coords),
        "8-row MLP": cb_sets(lambda c: st._mlp_chip(state.mlp, c, True)[0], coords),
    }
    st._use16(state)
    rows.update(
        {
            "16-row P1": cb_sets(lambda c: a16._p1_chip(c, False)[0], coords),
            "16-row P2": cb_sets(lambda c: a16._p2_chip(c, "all")[0], coords),
            "16-row MLP": cb_sets(lambda c: state.mlp16._chip_program(c, False)[0], coords),
        }
    )
    for name, by_chip in rows.items():
        worst = max(by_chip.values())
        logger.info(
            f"HY4_R16M mock {layers} layer(s) L1 {name}: largest circular buffer set (root, head, other) "
            f"{[by_chip[c] for c in coords]}; with the tensors {worst[0] + tensors} of {core} B "
            f"({core - worst[0] - tensors} free)"
        )
    a._programs, a16._programs = {}, {}


@galaxy
def test_turns(mesh_device):
    """The board: the two program sets in turn on one layout, untraced, the host reading between the passes: a
    16-row pass (per layer P1, P2, MLP), an 8-row step, a 16-row pass with 9 rows decoding, an 8-row step. Random
    attention weights and cache rows, zero expert weights. Checked after every pass: every hand-over word of both
    halves and both sets at rest; the MLP program's x bit-equal on all 32 chips and its picks the same on all of
    them (the last layer). What this does NOT check: any value against a reference (the 16-row pass is not a layer
    chain yet: Stack.layer_programs16)."""
    if is_mock():
        pytest.skip("needs the board")
    layers = 2
    st = build(mesh_device, layers, wait_limit=100_000_000)
    a16, m16 = st.a16, st.mlp16
    g = torch.Generator().manual_seed(7)
    # (the attention's mask stays at all rows: a row it masks must also have a zero count in the selection table,
    # which this random cache does not arrange; the MLP half's mask is its own word)
    a16.set_mask(0xFFFF)
    for turn, mask in enumerate((0xFFFF, 0x01FF)):
        m16.set_rows(mask)
        st.set_streams(torch.randn(2 * ROWS, 4, A.HIDDEN, generator=g))
        ttnn.synchronize_device(mesh_device)
        for state in st.layers:
            Stack.launch(st.layer_programs16(state))
        ttnn.synchronize_device(mesh_device)
        status = st.status()
        logger.info(f"HY4_R16M turn {turn}: after the 16-row pass: status {status or 'all at rest'}")
        chips = {c: st.read_mlp_chip(st.layers[-1], c, rows=2 * ROWS) for c in st.topo.chips}
        first = chips[st.topo.root]
        same_x = sum(torch.equal(v["x"], first["x"]) for v in chips.values())
        same_ids = sum(torch.equal(v["ids"], first["ids"]) for v in chips.values())
        live = bin(mask).count("1")
        logger.info(
            f"HY4_R16M turn {turn}: a 16-row pass of {layers} layers ({3 * layers} programs), {live} rows decoding: "
            f"status {status or 'all at rest'}; the last MLP program's x bit-equal on {same_x} of {len(chips)} "
            f"chips, picks identical on {same_ids}; x rms {first['x'].pow(2).mean().sqrt():.3f}; rows with picks "
            f"{int((first['ids'][:, 0] != 0xFFFF).sum())}"
        )
        assert not status, status
        assert same_x == len(chips) and same_ids == len(chips)
        assert int((first["ids"][:, 0] != 0xFFFF).sum()) == live
        # an 8-row step on the same layout
        st.mlps[False].set_rows((1 << ROWS) - 1)
        st.set_streams(torch.randn(ROWS, 4, A.HIDDEN, generator=g))
        ttnn.synchronize_device(mesh_device)
        Stack.launch(st.step_programs())
        ttnn.synchronize_device(mesh_device)
        status = st.status()
        chips = {c: st.read_mlp_chip(st.layers[-1], c) for c in st.topo.chips}
        first = chips[st.topo.root]
        same_x = sum(torch.equal(v["x"], first["x"]) for v in chips.values())
        logger.info(
            f"HY4_R16M turn {turn}: an 8-row step on the 16-row layout ({3 * layers + 1} programs): status "
            f"{status or 'all at rest'}; the last MLP program's x bit-equal on {same_x} of {len(chips)} chips; "
            f"canary {st.canary_summary()}"
        )
        assert not status, status
        assert same_x == len(chips)


@galaxy
def test_latency(mesh_device):
    """The board: a 16-row pass next to an 8-row pass on the same Stack(rows16=True), 6 shared-indexer MoE layers,
    each pass ONE trace (20 replays behind one synchronize). Both WITHOUT post-mixes (a 16-row pass has none yet:
    Stack.layer_programs16), so every layer sees the streams the host wrote and the crafted router replays the
    same picks in every layer: 16 rows of 8 users x 2 (union 83) and 8 rows of the half's case of record (union
    48), zero expert weights, random attention weights and cache rows, the attention sets without the fast
    switches. Not a step: no ends, no full-indexer layer, no dense layer 0."""
    if is_mock():
        pytest.skip("needs the board")
    from models.experimental.hy4_preview.fused.common import tracing
    from models.experimental.hy4_preview.fused.layer_mlp.tests import test_r16 as r16
    from models.experimental.hy4_preview.fused.layer_mlp.tests import test_split as ts

    layers = 6
    st = build(mesh_device, layers, crafted=True, wait_limit=100_000_000)
    wide, narrow = r16.block_cases()["8x2"][0], ts.recorded_cases()[48][0]
    st.a16.set_mask(0xFFFF)
    st.mlp16.set_rows(0xFFFF)
    st.mlps[False].set_rows((1 << ROWS) - 1)
    out = {}
    for rows, picks, programs in (
        (2 * ROWS, wide, lambda: [p for state in st.layers for p in st.layer_programs16(state)]),
        (
            ROWS,
            narrow,
            lambda: [p for state in st.layers for p in st.layer_programs(state, post=False, mlp_post=False)],
        ),
    ):
        st.set_streams(r16.crafted_streams(picks, rows))
        ttnn.synchronize_device(mesh_device)
        progs = programs()
        run = lambda: Stack.launch(progs)
        run()
        ttnn.synchronize_device(mesh_device)
        status = st.status()
        assert not status, status
        ms = tracing.traced_ms(mesh_device, run, calls=1)["replay_ms"]
        status = st.status()
        assert not status, status
        ids = st.read_mlp_chip(st.layers[-1], st.topo.root, rows=rows)["ids"]
        got = [sorted(ids[r].tolist()) for r in range(rows)]
        assert got == [sorted(r) for r in picks], f"{rows} rows: the last layer's picks {got}"
        out[rows] = ms
        logger.info(
            f"HY4_R16M latency: a pass of {rows} rows, {layers} shared MoE layers ({len(progs)} programs: P1, P2, MLP "
            f"a layer, no post-mixes), union {len({e for r in picks for e in r})} in every layer: {ms:.3f} ms a "
            f"replay = {1e3 * ms / layers:.1f} us a layer; the last layer's picks as crafted; status at rest"
        )
    logger.info(
        f"HY4_R16M latency summary: 16 rows {out[2 * ROWS]:.3f} ms, 8 rows on the same layout {out[ROWS]:.3f} ms: "
        f"ratio {out[2 * ROWS] / out[ROWS]:.2f}"
    )
