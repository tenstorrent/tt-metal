# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A12 e4m3 draft-chain zero on the MOCK device (real op validation + JIT of the real W2 kernel + the real program cache, a real ``MeshIO``; no kernel EXECUTES, so no value is checked here: the values are the L1 fakes' and the
ttsim rungs' R1-R5).  Gate: the zero of chain 10 (a second FP8 pool tensor of the trunk's spec) creates NO program that a full prefill-chunk W2 call (``tp = 4096``) of a trunk pool does not create, repeats for other lanes / pairs /
lengths add 0 programs and 0 DRAM bytes per bank (the per-call ids tensors are freed, the zero source is allocated once at attach), K-split is the one other program (row width 576).  Run from the repo root as every host test."""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero as dz_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_ids
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as kqr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

CTX, H, POOL_USERS = 8192 + 128, 2, 2
DRAM = ttnn.DRAM_MEMORY_CONFIG


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])  # kernel sources are repo-relative paths
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


@pytest.fixture(autouse=True)
def one_chip_flags_and_gate(monkeypatch):
    monkeypatch.setenv(
        sp4_dev.QSA_MASK_ENV, "1"
    )  # a one-chip mesh: flags [1.0] for pair 0's lanes, [0.0] for pair 1's (the non-owner case)
    monkeypatch.setitem(kv_pool.READY, "prefill", True)


def real_io(mesh):
    topo = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh
    ).tensor_topology()
    return sp4_dev.MeshIO(mesh, [0], topo, ttnn.Topology.Ring)


def dram_per_bank(mesh):
    return ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank


def build(mesh, ksplit):
    layout = kl.KvLayout("e4m3", ksplit)
    pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=CTX, shuffle_seeds=(3, 4))
    rows = pg.n_pages * PAGE
    s = SimpleNamespace(head_dim=256, ctx=CTX)
    mk = lambda: SimpleNamespace(  # noqa: E731
        kv=kv_pool.empty(mesh, rows, layout.row_cols), kv_cols=layout.row_cols, layout=layout, s=s
    )
    trunk, draft = mk(), mk()  # two tensors of one spec
    layer = lambda c: SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=c))  # noqa: E731
    model = SimpleNamespace(layers=[layer(trunk)], draft=SimpleNamespace(layer=layer(draft)), paged=pg)
    io = real_io(mesh)
    before = dram_per_bank(mesh)
    dz = dz_mod.DraftZero(model, io, lanes_per_pair=H)
    return pg, trunk, io, dz, dram_per_bank(mesh) - before


def p1_style_chunk_write(mesh, io, pg, trunk, lane, p0, t, own, tp=4096):
    """What the e4m3 PREFILL does for one chunk of a trunk layer: W2 with real-looking rows, ids of ``write_ids``, ``tp`` = 4096 for a full chunk."""
    pair, user = pg.where(lane)
    ids = kv_ids.write_ids(pg.rowmaps[pair], own, user, p0, t, tp, int(trunk.kv.shape[2]))
    src = ttnn.from_torch(
        torch.randn(1, 1, tp, 512), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM
    )
    pages = [torch.from_numpy(np.asarray(v, dtype=np.int64)).reshape(1, 1, -1, 256) for v in ids]
    dev_ids = io.shards(pages, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    kqr.kv_quant_rows(src, dev_ids, trunk.kv, t_real=t, lane=user)
    ttnn.deallocate(dev_ids)
    ttnn.deallocate(src)


def test_zero_creates_no_program_a_prefill_chunk_does_not_and_repeats_add_nothing(mesh):
    pg, trunk, io, dz, source_bytes = build(mesh, ksplit=False)
    mesh.enable_program_cache()
    assert source_bytes > 0  # the persistent zero source (4096 x 512 bf16) exists since attach
    assert dz.warm() == 0 and io._const == {}
    new0 = pg.reserve(0, 8190)  # pair 0 = the owner on this one chip
    p1_style_chunk_write(mesh, io, pg, trunk, 0, 0, 4096, [True])
    n_p1 = mesh.num_program_cache_entries()
    assert n_p1 > 0
    dz.zero_lane(0, new0)  # chunks of 4096 + a partial one + the draft page, all tp = 4096
    assert mesh.num_program_cache_entries() == n_p1, "the draft zero compiled a program a prefill chunk write does not"
    dram = dram_per_bank(mesh)
    for lane, tokens in (
        (1, 5000),
        (2, 130),
        (3, 8190),
        (2, 4200),
        (1, 300),
    ):  # both pairs (pair 1 = the non-owner case on this chip)
        pg.release(lane)
        dz.zero_lane(lane, pg.reserve(lane, tokens))
        assert mesh.num_program_cache_entries() == n_p1, f"lane {lane} n {tokens} added a program"
    assert dram_per_bank(mesh) == dram, "a repeated zero grew the DRAM bytes per bank (a leaked ids tensor or binary)"
    assert dz.calls > 8 and dz.rows_zeroed > 0
    # the counter has teeth: a W2 chunk of ANOTHER tp (a shorter last prompt chunk) is a new program (core set = cores_for(tp))
    p1_style_chunk_write(mesh, io, pg, trunk, 0, 0, 1024, [True], tp=1024)
    assert mesh.num_program_cache_entries() > n_p1


def test_the_ksplit_width_is_the_one_other_program(mesh):
    pg, trunk, io, dz, _ = build(mesh, ksplit=True)
    mesh.enable_program_cache()
    n0 = mesh.num_program_cache_entries()
    for lane in (0, 2):  # owner and non-owner on this chip
        dz.zero_lane(lane, pg.reserve(lane, 700))
        if lane == 0:
            n1 = mesh.num_program_cache_entries()
    assert n1 > n0 and mesh.num_program_cache_entries() == n1  # width 576: first use creates its program(s) once
