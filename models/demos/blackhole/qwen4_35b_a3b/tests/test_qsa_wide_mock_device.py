# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-D (D-713) ``index_tail4(ring_pos=True)`` (the K2 lane-parallel, position-keyed index program) on the MOCK device: the descriptors build, the RING_POS kernels
JIT-compile at rpu 8 / 4 / 2 (16 lanes) and with the paged ``tile_ids`` writer, the argument checks refuse every inconsistent launch, and a launch without ``ring_pos`` carries no
RING_POS define (the flag-off programs are the base tree's).  Nothing EXECUTES on a mock device: bit-equality of the K2 program against K1 / the legacy programs is the ttsim rung
(``tests/perf/qsa/sim_k2_rungs.py``).  Run: ``env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>`` (mock cluster descriptor below)."""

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return t.to(torch.int64).to(torch.uint32)


def call(mesh, users, *, groups=qsa_q4.RING_GROUPS, paged=False, pool=None):
    """(args, tile_ids or None) of one index_tail4 launch over ``users`` ring / cache users."""
    pos = SimpleNamespace(
        kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), 100)), U32, RM),
        kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
    )
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g128 = up(mesh, torch.ones(1, 1, 1, 128).bfloat16(), BF, TILE)
    t64 = lambda: up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    ring = up(mesh, torch.zeros(1, users * groups, 32, 128).bfloat16(), BF, TILE)
    cache = up(
        mesh,
        torch.zeros(pool or 8, 1, 32, 128).bfloat16() if paged else torch.zeros(users, 1, 64, 128).bfloat16(),
        BF,
        TILE,
    )
    tid = up(mesh, u32t(torch.arange(32).reshape(1, 1, 1, 32)), U32, RM) if paged else None
    return (y, pos, g128, g128, t64(), t64(), t64(), t64(), ring, cache), tid


def lanes_of(users, rpu):
    return list(range(users * rpu)), [k // rpu for k in range(users * rpu)]


def refused(fn, match=""):
    """``fn`` must raise a ValueError whose text contains ``match`` (the repo hook bans the pytest context manager for this; the ``expect_error`` fixture needs the root conftest, which ``--noconftest`` runs lack)."""
    try:
        fn()
    except ValueError as e:
        assert match in str(e), str(e)
        return
    raise AssertionError(f"not refused (wanted {match!r})")


@pytest.mark.parametrize("users,rpu", [(2, 8), (4, 4), (8, 2), (3, 5), (1, 7), (2, 6)])
def test_k2_program_builds_and_compiles(mesh, users, rpu):
    """K2: all W * B lanes in ONE program (one core pair per lane); builds, passes the shape checks and JIT-compiles with the RING_POS kernels."""
    args, _ = call(mesh, users)
    lanes, user_of = lanes_of(users, rpu)
    parts = qsa_q4.index_tail4(*args, lanes=lanes, user_of=user_of, ring_pos=True, build_only=True)
    assert parts.top == 2 * -(
        -qsa_q4.index_pairs(len(lanes), 4, True) // 8
    )  # the plain program of that lane count (same core rows)
    out = qsa_q4.index_tail4(*args, lanes=lanes, user_of=user_of, ring_pos=True)
    assert tuple(out.shape) == (1, 4, 32, 128)


def test_k2_paged_tile_ids_compiles(mesh):
    """The paged index writer (IDX_PAGED) composes with RING_POS: the cache write goes through the host-fed ``tile_ids`` and is gated on P & 3 == 3."""
    args, tid = call(mesh, 2, paged=True)
    lanes, user_of = lanes_of(2, 8)
    out = qsa_q4.index_tail4(*args, lanes=lanes, user_of=user_of, ring_pos=True, tile_ids=tid)
    assert tuple(out.shape) == (1, 4, 32, 128)


def test_k2_program_count_and_cores_do_not_depend_on_w(mesh):
    """The program shape of 16 lanes is the same for rpu 8 / 4 / 2: one program, the same core rows (index time flat in W at a fixed lane count)."""
    tops = set()
    for users, rpu in ((2, 8), (4, 4), (8, 2)):
        args, _ = call(mesh, users)
        lanes, user_of = lanes_of(users, rpu)
        tops.add(qsa_q4.index_tail4(*args, lanes=lanes, user_of=user_of, ring_pos=True, build_only=True).top)
    assert len(tops) == 1


def test_k2_refusals(mesh):
    args, _ = call(mesh, 2)
    lanes, user_of = lanes_of(2, 8)
    it = lambda *a, **k: (lambda: qsa_q4.index_tail4(*a, build_only=True, **k))
    refused(
        it(*args, lanes=lanes, user_of=user_of, ring_pos=True, rows_per_user=2), "ring_pos"
    )  # K2 is one lane per core
    refused(it(*args, lanes=lanes, ring_pos=True), "ring_pos")  # explicit user_of
    # the kernel patches lanes user_first .. lane - 1: a user's lanes are consecutive tile rows
    refused(it(*args, lanes=lanes, user_of=[k % 2 for k in range(16)], ring_pos=True), "consecutive tile rows")
    old, _ = call(mesh, 2, groups=1)  # the legacy [1, users, 32, 128] ring has no snapshot groups
    refused(it(*old, lanes=lanes, user_of=user_of, ring_pos=True), "raw-key ring")
    refused(it(*args, lanes=lanes, user_of=user_of))  # without ring_pos, a repeated user is still the old error


def test_flag_off_program_has_no_ring_pos_define(mesh):
    """Without ``ring_pos`` no kernel carries RING_POS: the program is the base tree's (the kernels are byte-identical under #ifdef)."""
    args, _ = call(mesh, 4, groups=1)
    parts = qsa_q4.index_tail4(*args, lanes=[0, 1, 2, 3], build_only=True)
    assert not [k for k in parts.kernels if "RING_POS" in str(getattr(k, "defines", ""))]
    args, _ = call(mesh, 2)
    lanes, user_of = lanes_of(2, 8)
    parts = qsa_q4.index_tail4(*args, lanes=lanes, user_of=user_of, ring_pos=True, build_only=True)
    assert [k for k in parts.kernels if "RING_POS" in str(getattr(k, "defines", ""))]


def test_ring_groups_mirror():
    assert qsa_q4.RING_GROUPS == qsa_wide.RING_GROUPS == 16
