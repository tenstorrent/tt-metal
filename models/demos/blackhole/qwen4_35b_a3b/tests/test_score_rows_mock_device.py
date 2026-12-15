# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-759): ``score_rows.index_score_rows_paged`` on the MOCK device: the real program builds (kernels JIT-compile, CB budget accepted) and dispatches through op validation for the shapes of B = 4 W = 8, B = 8 W = 4, B = 16 W = 2 / 4 (the
query tile of rows x 4 heads, 32 / 64 lanes) at a 1M-class row width.  Values: ``sim_idx_score_rows.py`` (ttsim).  ``QWEN4_MOCK_BUILT=1`` + the built tree's runtime (``p1/run_mock_built.sh``); skipped otherwise."""
import os
from pathlib import Path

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4 import score_rows as sr

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN4_MOCK_BUILT") != "1", reason="needs the built tree's runtime (QWEN4_MOCK_BUILT=1)"
)
DRAM = ttnn.DRAM_MEMORY_CONFIG
HEADS, POOL = 4, 64


@pytest.fixture(scope="module")
def mesh():
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def t(mesh, x, dt, lay):
    return ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh, memory_config=DRAM)


@pytest.mark.parametrize("users,rows", [(4, 8), (8, 4), (16, 2), (4, 4), (1, 8)])
@pytest.mark.parametrize("width", [2048, 32768])
def test_program_builds_and_dispatches(mesh, users, rows, width):
    lanes = users * rows
    ts = width // 32
    n = -(-ts // 16) * 16
    out = sr.index_score_rows_paged(
        t(mesh, torch.zeros(1, HEADS, 32, 128).bfloat16(), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        t(mesh, torch.ones(1, 1, 32, HEADS).bfloat16(), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        t(mesh, torch.zeros(POOL, 1, 32, 128).bfloat16(), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        t(mesh, torch.zeros(1, 1, 32, n, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
        t(mesh, torch.full((lanes, 1), 100, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
        t(mesh, torch.zeros(lanes, 1, 1, width).bfloat16(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        users=users,
        rows=rows,
    )
    assert out is not None


def test_too_many_rows_for_the_query_tile_refuses(mesh, expect_error):
    with expect_error(ValueError, match="query tile"):
        sr.index_score_rows_paged(
            t(mesh, torch.zeros(1, HEADS, 32, 128).bfloat16(), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            t(mesh, torch.ones(1, 1, 32, HEADS).bfloat16(), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            t(mesh, torch.zeros(POOL, 1, 32, 128).bfloat16(), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            t(mesh, torch.zeros(1, 1, 32, 64, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            t(mesh, torch.full((9, 1), 100, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            t(mesh, torch.zeros(9, 1, 1, 2048).bfloat16(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            users=1,
            rows=9,
        )
