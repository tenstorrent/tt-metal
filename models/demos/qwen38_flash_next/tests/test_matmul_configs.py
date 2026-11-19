# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tt/matmul_configs.py: the serving-decode shapes, the config builders, check() and the cases
the decode matmul sweep runs. No device."""

import pytest

import ttnn
from models.demos.qwen38_flash_next.tt import matmul_configs as mc

BLACKHOLE_GRID = ttnn.CoreCoord(11, 10)  # Blackhole worker grid (qwen36 tp_common: 11 columns on P150)
GATE = mc.DECODE_MATMULS["routed_gate"]
DOWN = mc.DECODE_MATMULS["routed_down"]
HC_UP = mc.DECODE_MATMULS["hc_up"]


def test_serving_decode_shapes_and_bytes():
    """Per-chip shapes and weight bytes: 27.9 MB of bf8_b for each routed projection, i.e. 54 us at 512 GB/s."""
    assert GATE.tiles == (1, 80, 320)
    assert DOWN.tiles == (1, 20, 80) and DOWN.batch == 16
    assert HC_UP.tiles == (1, 10, 320)
    assert GATE.weight_bytes == DOWN.weight_bytes == 80 * 320 * 1088
    assert HC_UP.weight_bytes == 10 * 320 * 2048
    assert GATE.floor_us() == pytest.approx(54.4, abs=0.1)


@pytest.mark.parametrize("name", ["routed_gate", "routed_down"])
def test_m8_routed_matmuls_sweep_the_m32_variants(name):
    """m = 8 (1 token per row) pads to the one tile row of m = 32: same tiles, bytes and candidate configs."""
    m32, m8 = mc.DECODE_MATMULS[name], mc.DECODE_MATMULS[f"{name}_m8"]
    assert m8.m == 8 and m8.tiles == m32.tiles and m8.weight_bytes == m32.weight_bytes and m8.batch == m32.batch
    assert [v.name for v in mc.sweep_variants(m8, BLACKHOLE_GRID)] == [
        v.name for v in mc.sweep_variants(m32, BLACKHOLE_GRID)
    ]


@pytest.mark.parametrize("name", list(mc.DECODE_MATMULS))
def test_every_sweep_variant_passes_the_host_checks(name):
    mm = mc.DECODE_MATMULS[name]
    variants = mc.sweep_variants(mm, BLACKHOLE_GRID)
    assert variants[0] == mc.Variant("default") and len(variants) > 1
    names = [v.name for v in variants]
    assert len(names) == len(set(names)) and all(n.replace("_", "").isalnum() for n in names)
    for v in variants[1:]:
        assert mc.check(mm, v.config, BLACKHOLE_GRID, fp32_acc=v.fp32_acc) == [], v.name


def test_1d_config_covers_the_output_with_one_tile_row():
    config = mc.mcast_1d_config(GATE, (11, 4), 20)
    assert config.per_core_M == 1 and config.per_core_N == 8  # ceil(320 / 44)
    assert (config.out_subblock_h, config.out_subblock_w) == (1, 4)  # fp32 dest: at most 4 tiles
    assert config.fuse_batch and config.mcast_in0
    assert mc.mcast_1d_config(GATE, (11, 4), 20, fp32_acc=False).out_subblock_w == 8
    assert not mc.mcast_1d_config(DOWN, (10, 1), 20).fuse_batch  # one weight per expert


def test_hc_up_variants_fuse_the_sigmoid():
    config = mc.mcast_1d_config(HC_UP, (10, 8), 10)
    assert config.fused_activation is not None
    assert mc.mcast_1d_config(GATE, (10, 8), 10).fused_activation is None


def test_down_variants():
    """2D: one grid row (one tile row leaves the other rows idle). 1D: the full grid with one output tile per core and
    the widest K block, the case with the fewest steps."""
    variants = mc.sweep_variants(DOWN, BLACKHOLE_GRID)[1:]
    for v in variants:
        grid = v.config.compute_with_storage_grid_size
        if isinstance(v.config, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig):
            assert grid.y == 1 and v.config.per_core_N * grid.x == 80
        else:
            assert not v.config.fuse_batch
    assert "1d_g11x10_k20" in {v.name for v in variants}


@pytest.mark.parametrize(
    "config, fp32_acc, problem",
    [
        (mc.mcast_1d_config(GATE, (11, 4), 20), True, None),
        (mc.mcast_1d_config(GATE, (11, 4), 30), True, "does not divide kt"),
        (mc.mcast_1d_config(GATE, (12, 4), 20), True, "exceeds the device grid"),
        (mc.mcast_1d_config(GATE, (11, 4), 20, fp32_acc=False), True, "dest tiles"),
        (mc.mcast_1d_config(GATE, (10, 2), 80), True, "estimated L1"),
    ],
    ids=["fits", "k_block", "grid", "subblock", "l1"],
)
def test_check_names_each_problem(config, fp32_acc, problem):
    problems = mc.check(GATE, config, BLACKHOLE_GRID, fp32_acc=fp32_acc)
    if problem is None:
        assert problems == []
    else:
        assert any(problem in p for p in problems), problems


def test_a_smaller_device_grid_drops_the_large_grids():
    small = ttnn.CoreCoord(8, 8)
    for v in mc.sweep_variants(GATE, small)[1:]:
        grid = v.config.compute_with_storage_grid_size
        assert grid.x <= 8 and grid.y <= 8


def test_a_wider_device_grid_adds_its_full_grid():
    wide = ttnn.CoreCoord(12, 10)
    grids = {
        (v.config.compute_with_storage_grid_size.x, v.config.compute_with_storage_grid_size.y)
        for v in mc.sweep_variants(GATE, wide)[1:]
    }
    assert (12, 10) in grids and (11, 10) in grids


GALAXY_GRID = ttnn.CoreCoord(12, 10)  # compute_with_storage_grid_size() on the Galaxy with fabric on


def _grid(config):
    return config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y


@pytest.mark.parametrize("name", sorted(mc.DECODE_CONFIGS))
@pytest.mark.parametrize("m", [8, 32], ids=["decode1", "decode4"])
def test_decode_takes_the_tuned_config(name, m):
    """Decode (one tile row): every DECODE_CONFIGS entry builds its 1D config at the call shape and passes check()
    on the Galaxy grid and on a single chip."""
    mm = mc.DECODE_MATMULS[name]
    grid, in0_block_w = mc.DECODE_CONFIGS[name]
    for device_grid in (GALAXY_GRID, BLACKHOLE_GRID):
        config = mc.decode_program_config(name, m, mm.k, mm.n, mm.weight_dtype, device_grid, batch=mm.batch)
        assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
        assert _grid(config) == grid and config.in0_block_w == in0_block_w and config.per_core_M == 1
        assert config.fuse_batch == (mm.batch == 1)


@pytest.mark.parametrize("name", sorted(mc.DECODE_CONFIGS))
def test_prefill_and_small_grids_keep_the_callers_program(name):
    mm = mc.DECODE_MATMULS[name]
    assert mc.decode_program_config(name, 64, mm.k, mm.n, mm.weight_dtype, GALAXY_GRID, batch=mm.batch) is None
    assert mc.decode_program_config(name, 32, mm.k, mm.n, mm.weight_dtype, ttnn.CoreCoord(4, 1), batch=mm.batch) is None


def test_routed_down_config_is_the_measured_one():
    """40 cores x 2 output tiles of H, K in steps of 10 tiles, one weight per expert (no batch fold)."""
    config = mc.decode_program_config("routed_down", 32, 640, 2560, ttnn.bfloat8_b, GALAXY_GRID, batch=16)
    assert _grid(config) == (8, 5) and config.per_core_N == 2 and config.in0_block_w == 10 and not config.fuse_batch


def test_routed_gate_up_keeps_the_default_program():
    """The default program beat every swept config for the routed gate / up projection."""
    assert "routed_gate" not in mc.DECODE_CONFIGS
