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
    EF.write_ids(ids, fed)
    host = [None] * 8
    host[2], host[5] = (tokens[2] + 1) % VOCAB, (tokens[5] + 7) % VOCAB
    EF.write_ids(force, host, forced=True)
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
