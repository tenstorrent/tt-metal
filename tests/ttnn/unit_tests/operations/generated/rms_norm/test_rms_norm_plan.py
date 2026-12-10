# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The thread plan, the regimes and the device session of rms_norm.

The tests of the op's arguments never reach four NEOs per cluster or the streamed regime (at most 64 tile-rows, every
row resident), so these tests pin them:
  * threads ran: inputs with >= 65 tile-rows (C_eff = 4), one of them with a padded last round; the op is called
    on input A, then on input B whose output is checked in full, so a NEO or a hart that did not run would leave
    A's stale rows (or hang: the kernels size their loops from the plan's counts);
  * each regime at C_eff = 1, 2, 4, with both DEST widths, and with several normalize blocks per row;
  * one device session: rms_norm after other programs, and a tt-metal program (to_layout) after rms_norm.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    assert_close,
    memory_config_for,
    reference,
)


def _inputs(device, shape, seed=0, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    width = shape[-1]
    tg = torch.randn(1, 1, -(-width // 32), 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    g = ttnn.from_torch(
        tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return tx, tg, x, g


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _run(device, shape, *, eps=1e-5, fp32=False, seed=0):
    tx, tg, x, g = _inputs(device, shape, seed)
    out = rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32))
    assert_close(ttnn.to_torch(out), reference(tx, eps, weight=tg))
    return out


@pytest.fixture
def plan(monkeypatch):
    """Force a thread plan, every bound (the env override is per process; this is the same knob)."""

    def set_plan(threads):
        monkeypatch.setattr(artifacts, "_FORCE_THREAD_PLAN", tuple(threads))

    return set_plan


@pytest.fixture
def regime(monkeypatch):
    def set_regime(name, max_k=None):
        monkeypatch.setattr(artifacts, "_FORCE_REGIME", name)
        if max_k is not None and max_k > artifacts.NORM_BLOCK_TILES_MAX:
            monkeypatch.setattr(artifacts, "NORM_BLOCK_TILES_MAX", max_k)  # a block coarser than the cap
        else:
            monkeypatch.setattr(artifacts, "_FORCE_NORM_BLOCK_TILES", max_k)

    return set_regime


# ---------------------------------------------------------------------------
# The plan the op builds
# ---------------------------------------------------------------------------


L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


# Every plan select_plan() can build: the bound's plan from THREAD_PLAN, C clamped to the tile-rows per
# cluster (32 clusters), and on the DRAM path C halved while Wt >= DRAM_FILL_RATIO * rows per cluster * 2 / C.
@pytest.mark.parametrize(
    "shape,memory,expected",
    [
        ((1, 1, 1024, 256), DRAM, (1, 1, 1)),  # dram, 1 row per cluster: C clamped to 1
        ((1, 1, 4096, 64), DRAM, (1, 2, 1)),  # dram, Wt 2 < 3 * 4: the dram plan as written
        ((1, 1, 4096, 256), DRAM, (1, 2, 1)),  # dram, Wt 8 < 3 * 4
        ((1, 1, 2048, 256), DRAM, (1, 1, 1)),  # dram, Wt 8 >= 3 * 2: C halved
        ((1, 1, 4096, 512), DRAM, (1, 1, 1)),  # dram, Wt 16 >= 3 * 4: C halved
        ((1, 1, 1024, 256), L1, (1, 1, 1)),  # compute, 1 row per cluster: clamped
        ((1, 1, 2048, 256), L1, (2, 2, 2)),  # compute, 2 rows per cluster: C 2, R and W clamped to it
        ((1, 1, 4096, 64), L1, (2, 4, 2)),  # compute: the compute plan as written
        ((1, 1, 2080, 64), L1, (2, 4, 2)),  # compute, 65 rows: 3 per cluster, C 4 (a padded round)
    ],
    ids=[
        "dram_1row",
        "dram_wt2",
        "dram_wt8",
        "dram_wt8_2rows",
        "dram_wt16",
        "l1_1row",
        "l1_64rows",
        "l1_128rows",
        "l1_65rows",
    ],
)
def test_built_plan(device, shape, memory, expected):
    """The ProgramSpec's thread counts are select_plan()'s, plus one weight-reader thread."""
    _, _, x, g = _inputs(device, shape, memory_config=memory)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False))
    )
    threads = {k.unique_id: k.num_threads for k in spec.kernels}
    R, C, W = expected
    assert threads == {"reader": R, "weight_reader": 1, "compute": C, "writer": W}


def test_plan_bound(device):
    """The bound is read off where the input and the result are: either in DRAM is the DRAM path."""
    _, _, xd, _ = _inputs(device, (1, 1, 64, 64), memory_config=DRAM)
    _, _, xl, _ = _inputs(device, (1, 1, 64, 64), memory_config=L1)
    assert artifacts.plan_bound(xd, xd) == "dram"
    assert artifacts.plan_bound(xl, xl) == "compute"
    assert artifacts.plan_bound(xl, xd) == "dram"
    assert artifacts.plan_bound(xd, xl) == "dram"


@pytest.mark.parametrize(
    "shape,memory",
    [
        ((1, 1, 4096, 64), DRAM),
        ((1, 1, 2080, 64), DRAM),
        ((1, 1, 4096, 512), DRAM),
        ((1, 1, 4096, 64), L1),
        ((1, 1, 2080, 64), L1),
    ],
    ids=["dram_121", "dram_121_padded", "dram_111", "l1_242", "l1_242_padded"],
)
def test_selected_plan_runs(device, shape, memory):
    """Each selected plan, unforced, on A then on B (see test_threads_ran): B's result is checked in full."""
    for seed in (11, 12):
        tx, tg, x, g = _inputs(device, shape, seed=seed, memory_config=memory)
        out = rms_norm(x, epsilon=1e-5, weight=g)
        assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))
        ttnn.deallocate(out)


@pytest.mark.parametrize("landings", [4, 2])
@pytest.mark.parametrize("placement", ["DRAM", "L1", "WIDTH"])
def test_stick_landings(device, monkeypatch, landings, placement):
    """Both settings of GAMMA_STICK_LANDINGS / ROWS_GAMMA_STICK_LANDINGS (row-major weight: each stick landed in every
    face, or in faces 0 and 1 only, which the row broadcast reads), interleaved and width-sharded. The DRAM case (8
    gamma tiles a core) runs the copy form, which lands in GAMMA_STICK_COPY_LANDINGS faces (test_rms_norm_gamma.py)."""
    monkeypatch.setattr(artifacts, "GAMMA_STICK_LANDINGS", landings)  # sharded
    monkeypatch.setattr(artifacts, "ROWS_GAMMA_STICK_LANDINGS", landings)  # the rows path
    shape = (1, 1, 64, 256)
    memory = memory_config_for(device, shape, placement if placement != "WIDTH" else "width")
    tx, tg, x, g = _inputs(device, shape, seed=13, memory_config=memory)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))


# ---------------------------------------------------------------------------
# Threads ran
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "threads", [(2, 4, 2), (1, 4, 1), (4, 4, 1), (1, 2, 1), (1, 1, 1)], ids=lambda p: "R%dC%dW%d" % p
)
@pytest.mark.parametrize("shape", [(1, 1, 4096, 64), (1, 1, 2080, 64)], ids=["128rows", "65rows_padded"])
def test_threads_ran(device, plan, shape, threads):
    """Call on A, free the result, call on B: B's result is checked in full, so a thread that did not run would
    leave A's rows in the reused output buffer (or hang the program)."""
    plan(threads)
    first = _run(device, shape, seed=1)
    ttnn.deallocate(first)
    _run(device, shape, seed=2)


# ---------------------------------------------------------------------------
# Regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,max_k",
    [
        ((1, 1, 32, 2048), None),  # C_eff 1, the default k (NORM_BLOCK_TILES_MAX: 8 blocks of 8)
        ((1, 1, 32, 2048), 64),  # C_eff 1, one block of 64 (cap lifted)
        ((1, 1, 32, 2048), 16),  # C_eff 1, 4 blocks of 16
        ((1, 1, 2048, 256), 4),  # C_eff 2, 2 blocks of 4
        ((1, 1, 4096, 64), 1),  # C_eff 4, blocks of 1 tile
        ((1, 1, 32, 8192), 256),  # C_eff 1, Wt 256, cap lifted: 2 blocks of 128 (the out ring cap)
    ],
    ids=["c1_default", "c1_k64", "c1_k16", "c2_k4", "c4_k1", "c1_wt256_ringcap"],
)
def test_resident(device, regime, shape, max_k, fp32):
    regime("resident", max_k)
    _run(device, shape, fp32=fp32)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,max_k",
    [
        ((1, 1, 128, 512), None),  # C_eff 1, 4 rows, k = 16
        ((1, 1, 128, 512), 4),  # several blocks per pass
        ((1, 1, 2080, 64), None),  # C_eff 4, padded last round
        ((1, 1, 32, 2048), 8),
    ],
    ids=["c1_k16", "c1_k4", "c4_padded", "c1_wt64_k8"],
)
def test_streamed(device, regime, shape, max_k, fp32):
    regime("streamed", max_k)
    _run(device, shape, fp32=fp32)


@pytest.mark.parametrize("dest_block", [1, 2, 3])
@pytest.mark.parametrize(
    "shape,memory,threads,max_k",
    [
        ((1, 1, 2048, 224), DRAM, None, None),  # C 1, 2 rows a NEO, one block of 7: windows 2, 2, 2, 1; early release
        ((1, 1, 1088, 192), DRAM, (1, 1, 1), 3),  # C 1, 2 rows on two clusters, 2 blocks of 3 a row; early release
        ((1, 1, 128, 640), L1, None, None),  # C 1, one row, 4 blocks of 5 (the cap): windows 2, 2, 1
        ((1, 1, 2080, 64), L1, None, None),  # C 4, padded round, Wt 2
    ],
    ids=["c1_2rows_ragged", "c1_2rows_blocks", "c1_blocks5", "c4_padded"],
)
def test_normalize_windows(device, monkeypatch, plan, regime, dest_block, shape, memory, threads, max_k):
    """The normalize passes' DEST window (NORM_DEST_BLOCK_TILES, ragged when it does not divide the
    block) and the early release of a resident row after its last x * gamma block (X_EARLY_RELEASE, one NEO running
    several rows), each on A then B with B checked in full."""
    monkeypatch.setattr(artifacts, "NORM_DEST_BLOCK_TILES", dest_block)
    if threads is not None:
        plan(threads)
    regime("resident", max_k)
    for seed in (21, 22):
        tx, tg, x, g = _inputs(device, shape, seed=seed, memory_config=memory)
        out = rms_norm(x, epsilon=1e-5, weight=g)
        assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))
    blocking = artifacts.select_blocking(x, g, out)
    assert artifacts.norm_dest_block(blocking.regime) == dest_block
    assert artifacts.x_early_release(blocking) == (shape[-2] > 1024 and memory is DRAM)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("on", [True, False], ids=["in_reduce", "chain"])
@pytest.mark.parametrize(
    "shape,memory",
    [
        ((1, 1, 32, 128), L1),
        ((1, 1, 64, 96), L1),
        ((1, 1, 32, 2048), DRAM),
        ((1, 1, 32, 2560), DRAM),
        ((1, 1, 128, 4096), DRAM),
    ],
    ids=["rows_pow2", "rows_w96", "split_pairwise", "split_2560", "split_column_partials"],
)
def test_rinv_in_reduce(device, monkeypatch, on, fp32, shape, memory):
    """The row statistic as the reduce's post_reduce_op (RINV_IN_REDUCE), on and off: the rows path with 1/W
    in the scaler (W a power of two) and in the post-op (W 96), the split path's pairwise combiner (the Llama and
    Qwen calls), and a split call with column partials, where the knob is gated off. A then B, B checked."""
    monkeypatch.setattr(artifacts, "RINV_IN_REDUCE", on)
    for seed in (31, 32):
        tx, tg, x, g = _inputs(device, shape, seed=seed, memory_config=memory)
        out = rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=_config(fp32))
        assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))
    blocking = artifacts.select_blocking(x, g, out)
    reduced = artifacts.partial_reduced(blocking.regime, blocking.Wt)
    assert reduced == (shape == (1, 1, 128, 4096))  # 8 tiles a core: column partials
    assert artifacts.rinv_in_reduce(blocking, artifacts.FUSED_NONE, reduced) == (on and not reduced)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize("on", [True, False], ids=["fused", "two_chains"])
@pytest.mark.parametrize(
    "shape,where",
    [
        ((1, 1, 32, 2048), "width"),
        ((1, 1, 32, 160), "width"),
        ((1, 1, 64, 2048), "block"),
        ((1, 1, 128, 4096), "DRAM"),
        ((1, 1, 32, 2048), "DRAM"),
    ],
    ids=["width_32cores", "width_odd5", "block_2rows", "split_column_partials", "split_tile_partials"],
)
def test_gather_rinv_fused(device, monkeypatch, on, fp32, shape, where):
    """The column-partial combiner's pairwise sum and statistic in one DEST window, packed once into rinv_out
    (GATHER_RINV_FUSED), on and off: width-sharded on the full grid (G 32) and an odd group (G 5, the gather's zero
    pad tile), block-sharded (two tile-rows, the lookahead), the split path with column partials (4 groups of
    8), and a split call with tile partials, where the knob is gated off. A then B, B checked."""
    monkeypatch.setattr(artifacts, "GATHER_RINV_FUSED", on)
    config = memory_config_for(device, shape, where)
    for seed in (41, 42):
        tx, tg, x, g = _inputs(device, shape, seed=seed, memory_config=config)
        out = rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=_config(fp32))
        assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))
    blocking = artifacts.select_blocking(x, g, out)
    reduced = artifacts.partial_reduced(blocking.regime, blocking.Wt)
    assert reduced == (where != "DRAM" or shape == (1, 1, 128, 4096))
    assert artifacts.gather_rinv_fused(artifacts.FUSED_NONE, reduced) == (on and reduced)


def test_regime_selection(device):
    """Many tile-rows are resident on the rows path; a few wide tile-rows are split across cores."""
    for shape, expected in [
        ((1, 1, 32, 8192), "split"),
        ((1, 1, 128, 4096), "split"),
        ((1, 1, 2048, 256), "resident"),
        ((1, 1, 1024, 4096), "resident"),
    ]:
        _, _, x, g = _inputs(device, shape)
        out = ttnn.allocate_tensor_on_device(x.spec, device)
        assert artifacts.select_blocking(x, g, out).regime == expected, shape


# ---------------------------------------------------------------------------
# One device session
# ---------------------------------------------------------------------------


def test_after_other_programs(device):
    """rms_norm after another rms_norm and after tt-metal programs, in one session: tt-metal's Quasar softmax
    (implicit sync: it leaves a ring's tag in its harts, the case an untagged transfer of ours would trip on) and
    a to_layout round trip (explicit sync, untagged)."""
    _run(device, (1, 1, 64, 128), seed=3)
    ta = torch.randn(1, 1, 64, 64, dtype=torch.bfloat16)
    a = ttnn.from_torch(ta, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.experimental.quasar.softmax(a)).float()
    assert torch.allclose(got, torch.softmax(ta.float(), dim=-1), atol=0.02)
    _run(device, (1, 1, 4096, 64), seed=4)
    b = ttnn.to_layout(ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(b), ta)
    _run(device, (1, 1, 2080, 64), seed=7)


@pytest.mark.parametrize("shape", [(1, 1, 64, 128), (1, 1, 4096, 64)], ids=["c1", "c4"])
def test_tt_metal_program_follows(device, shape):
    """A tt-metal program (to_layout to row-major: an untilize with untagged transfers) after rms_norm."""
    tx, tg, x, g = _inputs(device, shape, seed=5)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
    assert_close(got, reference(tx, 1e-5, weight=tg))
    _run(device, shape, seed=6)
