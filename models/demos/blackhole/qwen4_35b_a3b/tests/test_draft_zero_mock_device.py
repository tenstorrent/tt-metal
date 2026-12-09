# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A12 (D-551) draft-chain zero on the MOCK device (real op validation + the real program cache, a real ``MeshIO``; no kernel EXECUTES, so no value is checked here: the values are the L1 fakes' and the ttsim rung's).
Gate: the zero of chain 10 creates NO program that a P1 prefill chunk write of the same shapes does not create (the draft chain's pool is a second tensor of the trunk chains' spec), repeats for other lanes / pairs / lengths add
0 programs and 0 DRAM bytes per bank, and the real ``MeshIO`` finds the trunk's flag rows (``warm`` adds none).  Run through ``p1/run_mock_built.sh`` (the built tree's runtime: stock-op JIT needs matching headers)."""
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

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero as dz_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

CTX, H, POOL_USERS, HD = 8192 + 128, 2, 2, 256
DRAM = ttnn.DRAM_MEMORY_CONFIG


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


@pytest.fixture
def one_chip_flags(monkeypatch):
    monkeypatch.setenv(
        sp4_dev.QSA_MASK_ENV, "1"
    )  # a one-chip mesh: flags [1.0] for pair 0's lanes, [0.0] for pair 1's (the non-owner case)


def real_io(mesh):
    topo = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh
    ).tensor_topology()
    return sp4_dev.MeshIO(mesh, [0], topo, ttnn.Topology.Ring)


def pool_tensor(mesh, rows, wd):
    return ttnn.from_torch(
        torch.zeros(1, 1, rows, wd), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM
    )


def build(mesh, wd):
    pg = PagedKV(h=H, pool_users=POOL_USERS, ctx=CTX, shuffle_seeds=(3, 4))
    rows = pg.n_pages * PAGE
    s = SimpleNamespace(rm=pg.rowmaps[0], head_dim=HD, ctx=CTX)
    trunk = SimpleNamespace(kv=pool_tensor(mesh, rows, wd), kv_cols=wd, s=s)
    draft = SimpleNamespace(kv=pool_tensor(mesh, rows, wd), kv_cols=wd, s=s)  # a second tensor of the same spec
    layer = lambda c: SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=c))  # noqa: E731
    model = SimpleNamespace(layers=[layer(trunk)], draft=SimpleNamespace(layer=layer(draft)), paged=pg)
    return pg, trunk, draft, dz_mod.DraftZero(model, real_io(mesh))


def dram_per_bank(mesh):
    return ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank


def p1_chunk_write(mesh, dz, pg, trunk, wd, lane, p0, t):
    """What the P1 prefill does for one chunk of a trunk layer: ``QsaPrefill._write_kv`` with the pair's owner mask and random rows."""
    pair, user = pg.where(lane)
    qp = object.__new__(qpf.QsaPrefill)
    qp.dev, qp.kv_cols, qp.rm, qp.write_mask = mesh, wd, pg.rowmaps[pair], dz._mask(pair)
    qp.s = SimpleNamespace(rm=pg.rowmaps[pair])
    r = ttnn.from_torch(
        torch.randn(1, 1, t, wd), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM
    )
    ttnn.deallocate(qp._write_kv(r, trunk, user, p0, t, wd))


def test_zero_creates_no_program_a_prefill_chunk_write_does_not_and_repeats_add_nothing(mesh, one_chip_flags):
    wd = 512
    pg, trunk, draft, dz = build(mesh, wd)
    mesh.enable_program_cache()
    assert (
        dz.warm() == 4
    )  # both pairs' flag rows (the adapter's __init__ does this; in service the trunk's attach-time rows already exist): a LAZY first use would be a persistent allocation after a capture
    # the P1 prefill of a trunk layer: a full 4096 chunk (32 page pieces) and a lone 128-row page
    new0 = pg.reserve(0, 8190)  # pair 0 (the owner on this one chip)
    p1_chunk_write(mesh, dz, pg, trunk, wd, 0, 0, 4096)
    p1_chunk_write(mesh, dz, pg, trunk, wd, 0, 4096, PAGE)
    n_p1 = mesh.num_program_cache_entries()
    assert n_p1 > 0  # the cache counts
    # the zero of chain 10: the same shapes on a second pool tensor -> the same programs
    dz.zero_lane(0, new0)
    assert mesh.num_program_cache_entries() == n_p1, "the draft zero compiled a program a prefill chunk write does not"
    dram = dram_per_bank(mesh)
    # other lanes (both pairs: pair 1 is the non-owner case on this chip), other lengths (chunks + overlap, page calls), re-reservations on other pages
    for lane, tokens in ((1, 5000), (2, 130), (3, 8190), (2, 4200), (1, 300)):
        pair, user = pg.where(lane)
        pg.release(lane)
        dz.zero_lane(lane, pg.reserve(lane, tokens))
        assert mesh.num_program_cache_entries() == n_p1, f"lane {lane} n {tokens} added a program"
    assert dram_per_bank(mesh) == dram, "a repeated zero grew the DRAM bytes per bank (a leaked tensor or binary)"
    assert dz.calls > 8 and dz.rows_zeroed > 0


def test_the_ksplit_width_runs_through_the_same_ops(mesh, one_chip_flags):
    wd = ksp.KV_WIDTH
    pg, trunk, draft, dz = build(mesh, wd)
    mesh.enable_program_cache()
    for lane in (0, 2):  # owner and non-owner
        n = dz.zero_lane(lane, pg.reserve(lane, 700))
        assert n == 7 * PAGE


def test_warm_on_a_real_meshio_adds_no_row_when_the_trunk_rows_exist(mesh, one_chip_flags):
    wd = 512
    pg, trunk, draft, dz = build(mesh, wd)
    lp = object.__new__(sp4_dev.LayerPF)
    lp.io_getter = lambda: dz.io
    for pair in (0, 1):  # LayerPF.warm_consts: both pairs at the trunk's kv_cols
        lp._flag_rows(sp4_dev.qsa_own_flags("1", dz.io.chips, pair), wd)
    n = len(dz.io._const)
    assert n == 4 and dz.warm() == 0 and len(dz.io._const) == n
    own, keep = dz._mask(0)[wd]
    assert tuple(own.shape) == (1, 1, 1, wd) and own.layout == ttnn.TILE_LAYOUT
    assert dz._mask(0)[wd][0] is own  # the persistent tensor itself, not a copy
