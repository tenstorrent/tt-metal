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


def build(mesh_device, layers, **kw):
    """A Stack(rows16=True) of ``layers`` shared-indexer MoE layers with random parameters and placeholder streams,
    a cache of 8 users for the 8-row sets and one of 16 users for the 16-row sets."""
    g = torch.Generator().manual_seed(1)
    st = Stack(mesh_device, rows16=True, mlp_split="tp8g4", **kw)
    st.set_sites([random_site(g) for _ in range(2 * layers)], [torch.ones(A.HIDDEN) for _ in range(2 * layers)])
    small = lambda: ML.to_device_stream(mesh_device, torch.zeros(64, 256))
    for n in range(layers):
        ref, _, _ = random_reference(n, False)
        st.add_layer(
            n,
            L.layer_weights(ref.weights(), None),
            torch.randn(64, generator=g),
            2 * n,
            2 * n + 1,
            cache_layer=n,
            router_weight=torch.randn(256, A.HIDDEN, generator=g) * 0.01,
            router_bias=torch.zeros(256),
            streams=(small(), small()),
        )
        logger.info(f"HY4_R16M mock: layer {n} added, L1 tensors {st.l1_bytes()} B per core")
    for users, set_cache in ((ROWS, st.set_cache), (2 * ROWS, st.set_cache16)):
        cfg = SL.SparseMlaConfig(rows_per_slot=64, num_layers=layers, users=users)
        latent, rope = hs.random_latents(cfg.users * layers, cfg.rows_per_slot, cfg, seed=3)
        packed = hs.pack_rows(mesh_device, latent[:, None], rope[:, None])
        kv = ttnn.to_memory_config(packed, hs.kv_memory_config(mesh_device, cfg))
        ttnn.deallocate(packed)
        sel = hs.make_selection(mesh_device, cfg, [hs.spread_ids(cfg, 8, seed=20 + u) for u in range(cfg.users)])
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
    logger.info(f"HY4_R16M mock {layers} layer(s): the 8-row step on the 16-row layout: {len(programs)} programs compiled")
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
