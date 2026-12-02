# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""The geometry of ttnn.transformer.fused_recurrent_gated_delta_rule, checked on the host (no device): the unit map,
the program config's rules, and the op's helper against its Python mirror."""

import pytest

import ttnn
from ttnn.operations.transformer_golden import fused_recurrent_gated_delta_rule_geometry_golden as mirror

Config = ttnn.transformer.FusedRecurrentGdnProgramConfig
helper = ttnn.transformer.fused_recurrent_gated_delta_rule_geometry

GRIDS = [(x, y) for x in range(1, 14) for y in range(1, 11)]  # 1 x 1 to 13 x 10
HEADS = (1, 6, 12, 24, 32, 96, 192, 384)  # B * HV
SLICES = (1, 2, 4)
UNITS_PER_CORE = (None, 1, 2, 3, 4, 12)


def _geometry(heads, grid, num_slices, units_per_core):
    return helper(
        batch_size=1,
        num_value_heads=heads,
        value_dim=128,
        grid_size=ttnn.CoreCoord(*grid),
        program_config=Config(num_slices=num_slices, units_per_core=units_per_core),
    )


@pytest.mark.parametrize("grid", GRIDS, ids=lambda g: f"{g[0]}x{g[1]}")
def test_unit_map(grid):
    """On every grid, for N up to 1,536: every unit is on exactly one core, a core's units are one contiguous range, the
    ranges follow the core order, and the counts differ by at most one. The helper equals the mirror."""
    cores = grid[0] * grid[1]
    checked = 0
    for heads in HEADS:
        for num_slices in SLICES:
            for units_per_core in UNITS_PER_CORE:
                n = heads * num_slices
                c = min(n, cores) if units_per_core is None else -(-n // units_per_core)
                if c > cores:
                    continue  # rejected: test_rules
                geo = _geometry(heads, grid, num_slices, units_per_core)
                ref = mirror(
                    batch_size=1,
                    num_value_heads=heads,
                    value_dim=128,
                    grid_size=grid,
                    num_slices=num_slices,
                    units_per_core=units_per_core,
                )
                got = {
                    name: getattr(geo, name)
                    for name in ("num_slices", "units_per_core", "num_cores", "num_units", "predicted_time_ns")
                }
                assert got == {name: ref[name] for name in got}, (heads, num_slices, units_per_core)
                assert geo.grid_y == grid[1] and geo.num_units == n and geo.num_cores == c
                ranges = [geo.core_units(core) for core in range(c)]
                assert ranges == ref["core_units"]
                next_unit = 0
                for first, count in ranges:
                    assert first == next_unit and count >= 1
                    next_unit += count
                assert next_unit == n
                counts = [count for _, count in ranges]
                assert max(counts) - min(counts) <= 1 and max(counts) == geo.units_per_core
                if units_per_core is not None:
                    assert max(counts) <= units_per_core
                checked += 1
    assert checked > 0


@pytest.mark.parametrize("batch_size, num_value_heads, num_slices", [(1, 12, 4), (2, 12, 2), (8, 12, 1), (3, 32, 4)])
def test_unit_ids(batch_size, num_value_heads, num_slices):
    """Unit u = (b * HV + hv) * NV + s: the slices of a head are neighbours and the heads follow in order. The helper's
    units equal the mirror's."""
    kwargs = dict(batch_size=batch_size, num_value_heads=num_value_heads, value_dim=128)
    geo = helper(
        **kwargs, grid_size=ttnn.CoreCoord(13, 10), program_config=Config(num_slices=num_slices, units_per_core=4)
    )
    ref = mirror(**kwargs, grid_size=(13, 10), num_slices=num_slices, units_per_core=4)
    units = [geo.unit(u) for u in range(geo.num_units)]
    assert units == ref["units"]
    assert units == [(b, hv, s) for b in range(batch_size) for hv in range(num_value_heads) for s in range(num_slices)]
    assert repr(geo).startswith("FusedRecurrentGdnGeometry(num_slices=")


# (B, HV, V) -> the op's pick of NV on the 110-core grid of a p150: four slices up to 72 cores, two while they fit the
# grid, else whole heads; NV divides V / 32.
PICKS = [
    ((1, 12, 128), 4),  # Qwen3.6-27B TP 4: 48 cores
    ((1, 6, 128), 4),  # TP 8
    ((2, 8, 128), 4),  # 35B-A3B TP 4 at B 2: 64 cores
    ((3, 6, 128), 4),  # 72 cores
    ((1, 24, 128), 2),  # Kimi-K3: four slices would take 96 cores
    ((2, 12, 128), 2),
    ((1, 32, 128), 2),  # Qwen3.5-9B: 64 cores
    ((4, 12, 128), 2),  # 96 cores
    ((8, 12, 128), 1),  # two slices would take 192 cores
    ((1, 12, 64), 2),  # V / 32 = 2
    ((1, 12, 32), 1),
    ((1, 12, 96), 1),  # V / 32 = 3
]


@pytest.mark.parametrize("shape, num_slices", PICKS, ids=[f"B{s[0]}-HV{s[1]}-V{s[2]}" for s, _ in PICKS])
def test_default_num_slices(shape, num_slices):
    """The op's pick of NV when the program config leaves it out; the helper and the mirror agree on it."""
    batch_size, num_value_heads, value_dim = shape
    kwargs = dict(batch_size=batch_size, num_value_heads=num_value_heads, value_dim=value_dim)
    geo = helper(**kwargs, grid_size=ttnn.CoreCoord(11, 10))
    ref = mirror(**kwargs, grid_size=(11, 10))
    assert geo.num_slices == ref["num_slices"] == num_slices
    assert geo.num_units == geo.num_cores == batch_size * num_value_heads * num_slices and geo.units_per_core == 1


# Program device time measured on a P100 on 2026-12-02 (us, fp32 inputs, the state in DRAM) for (B, HV, T, num_slices,
# units_per_core); None is the op's pick. The cost model's estimate must be within 15 % of each.
MEASURED_US = [
    ((1, 12, 1, None, None), 13.09),
    ((1, 12, 1, 1, None), 18.23),
    ((1, 12, 1, 2, None), 14.10),
    ((1, 6, 1, None, None), 10.71),
    ((1, 24, 1, None, None), 17.86),
    ((1, 32, 1, None, None), 21.89),
    ((2, 12, 1, None, None), 17.22),
    ((4, 12, 1, None, None), 26.32),
    ((8, 12, 1, None, None), 41.46),
    ((16, 12, 1, None, None), 77.72),
    ((32, 12, 1, None, None), 152.28),
    ((1, 12, 4, None, None), 26.32),
    ((1, 12, 8, None, None), 42.77),
    ((1, 12, 12, None, None), 61.16),
    ((1, 12, 1, 1, 2), 24.24),
    ((1, 12, 1, 1, 12), 107.91),
    ((1, 12, 1, 4, 4), 23.22),
    ((8, 12, 1, 1, 2), 45.48),
    ((16, 12, 1, 1, 4), 85.23),
    ((32, 12, 1, 1, 8), 159.68),
]


@pytest.mark.parametrize("case, measured_us", MEASURED_US, ids=[str(c) for c, _ in MEASURED_US])
def test_cost_model_tracks_the_measurements(case, measured_us):
    """The cost model's estimate against the device times it was fitted on: within 15 %."""
    batch_size, num_value_heads, num_tokens, num_slices, units_per_core = case
    geo = helper(
        batch_size=batch_size,
        num_value_heads=num_value_heads,
        value_dim=128,
        key_dim=128,
        num_tokens=num_tokens,
        grid_size=ttnn.CoreCoord(11, 10),
        program_config=Config(num_slices=num_slices, units_per_core=units_per_core),
    )
    predicted_us = geo.predicted_time_ns / 1000.0
    assert abs(predicted_us - measured_us) <= 0.15 * measured_us, f"predicted {predicted_us:.2f} us"


RULES = [
    ("num_slices", dict(program_config=Config(num_slices=3)), r"num_slices must be 1, 2 or 4"),
    ("num_slices divides", dict(value_dim=96, program_config=Config(num_slices=2)), r"must divide V / 32"),
    ("units_per_core", dict(program_config=Config(units_per_core=0)), r"units_per_core must be at least 1"),
    (
        "too many cores",
        dict(batch_size=32, program_config=Config(units_per_core=3)),
        r"puts 384 units on 128 cores, and the grid has 110",
    ),
    ("value_dim", dict(value_dim=100), r"V must be a non-zero multiple of 32"),
    ("batch", dict(batch_size=0), r"must be at least 1"),
]


@pytest.mark.parametrize("case", RULES, ids=[c[0] for c in RULES])
def test_rules(case, expect_error):
    """Each rule of the program config fails on its own message."""
    _, kwargs, message = case
    args = dict(batch_size=1, num_value_heads=12, value_dim=128, grid_size=ttnn.CoreCoord(11, 10))
    with expect_error(RuntimeError, message):
        helper(**{**args, **kwargs})
