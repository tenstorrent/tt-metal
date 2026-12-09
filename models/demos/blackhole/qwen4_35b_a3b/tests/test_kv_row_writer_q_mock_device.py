# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P2 F1 M2: the e4m3 decode stage (``kv_row_stage(fmt="e4m3")`` + ``main_tail_live``) on the MOCK device: the program descriptors build for the FP8 pool (accessor of an FP8 RM tensor, the defines, the opt level, the flag tensor)
and ``kv_row_writer_q.cpp`` JIT-compiles with the real kernel build flags for plain / K-split / flag (no kernel EXECUTES on a mock device: the values are ``tests/perf/qsa/sim_kvq_rungs.py`` on ttsim).
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``)."""
import os
import subprocess
import sys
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256


@pytest.fixture(scope="module")
def mesh():
    # kernel sources are given as repo-relative paths: they resolve against the CWD (or TT_METAL_HOME), so run from the repo root
    os.chdir(Path(__file__).resolve().parents[5])
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return t.to(torch.int64).to(torch.uint32)


@pytest.mark.parametrize("lanes,k,flag", [(4, 0, False), (4, 8, False), (2, 16, True), (8, 8, True), (4, 0, True)])
def test_main_tail_and_the_e4m3_kv_stage_build_and_compile(mesh, lanes, k, flag):
    ks = ksp.KSplit(k, lanes) if k else None
    lay = kl.KvLayout("e4m3", ks is not None)
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    g = up(mesh, torch.ones(1, 1, 1, 256).bfloat16(), BF, TILE)
    cs = up(mesh, torch.randn(1, 1, 32, 64).bfloat16(), BF, TILE)
    sq = up(mesh, torch.zeros(1, 32, ks.rows if ks else 32, lay.q_cols).bfloat16(), BF, RM)
    pool = kv_pool.empty(mesh, lanes * 512, lay.row_cols)
    rows = up(mesh, u32t(torch.arange(32).reshape(1, 1, 1, 32)), U32, RM)
    nan_flag = kv_pool.nan_flag_create(mesh) if flag else None
    v_first, k_first = (640 + 4096 + 256) // 32, (640 + 4096) // 32
    stage = qsa_q4.kv_row_stage(
        y, rows, pool, lanes=range(lanes), v_first=v_first, ks=ks is not None, fmt="e4m3", nan_flag=nan_flag
    )
    out = qsa_q4.main_tail_live(
        y,
        y,
        y,
        g,
        g,
        cs,
        cs,
        sq,
        live=(0, lanes),
        kv_stage=stage,
        qg_first=20,
        k_first=k_first,
        v_first=v_first,
        ks=ks,
        q_cols=lay.q_cols,
    )
    assert tuple(out.shape) == (1, 32, ks.rows if ks else 32, lay.q_cols)


def test_the_e4m3_stage_refuses_a_bf16_pool_and_a_wrong_width_before_any_program_is_built(mesh, expect_error):
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH).bfloat16(), BF, TILE)
    rows = up(mesh, u32t(torch.arange(32).reshape(1, 1, 1, 32)), U32, RM)
    bf16_pool = up(mesh, torch.zeros(1, 1, 2048, 512).bfloat16(), BF, RM)
    with expect_error(ValueError, "agree"):
        qsa_q4.kv_row_stage(y, rows, bf16_pool, lanes=range(4), v_first=156, fmt="e4m3")
    with expect_error(ValueError, "row is"):
        qsa_q4.kv_row_stage(y, rows, kv_pool.empty(mesh, 2048, 544), lanes=range(4), v_first=156, ks=True, fmt="e4m3")


def test_the_kernel_is_built_at_O2_on_the_real_compile_and_link_lines(tmp_path):
    """P2 M2 audit F5: the instruction budget (16 per element) holds at -O2 only (-Os is 16.25), and the CPU tests assert the descriptor STRING.  Here the line the JIT really runs: one case in a subprocess with a FRESH ``TT_METAL_CACHE``
    (a warm cache would skip the compile) and ``TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1``; every compile and link command of ``kv_row_writer_q`` must carry ``-O2`` (and none ``-Os``), and there must be at least one of each.
    """
    repo = Path(__file__).resolve().parents[5]
    env = {
        **os.environ,
        "TT_METAL_CACHE": str(tmp_path / "jit"),
        "TT_METAL_LOG_KERNELS_COMPILE_COMMANDS": "1",
        "TT_LOGGER_LEVEL": "Info",
    }
    case = f"{Path(__file__)}::test_main_tail_and_the_e4m3_kv_stage_build_and_compile[4-0-False]"
    r = subprocess.run(
        [sys.executable, "-m", "pytest", f"--confcutdir={Path(__file__).parent}", "-q", "-s", "-p", "no:cacheprovider", case],
        cwd=repo, env=env, capture_output=True, text=True, timeout=3000,
    )  # fmt: skip
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    lines = [ln for ln in (r.stdout + r.stderr).splitlines() if "kv_row_writer_q" in ln]
    compiles = [ln for ln in lines if "g++ compile cmd" in ln]
    links = [ln for ln in lines if "g++ link cmd" in ln]
    assert (
        compiles and links
    ), f"no compile / link command of kv_row_writer_q was logged ({len(lines)} lines mention it)"
    for ln in compiles + links:
        flags = ln.split()
        assert "-O2" in flags and "-Os" not in flags, f"kv_row_writer_q is not built at -O2: {ln[:300]}"
