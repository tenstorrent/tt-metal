# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""The registered golden and the geometry of ttnn.transformer.fused_recurrent_gated_delta_rule, checked on the host
(no device)."""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.transformers.gdn_decode_test_utils import (
    SHAPES,
    chained_decode,
    fla_naive_recurrent_gated_delta_rule,
    make_inputs,
)
from ttnn.operations.transformer_golden import (
    fused_recurrent_gated_delta_rule_geometry_golden,
    l2_norm,
    recurrent_gated_delta_rule,
)

OP = ttnn.transformer.fused_recurrent_gated_delta_rule
K = V = 128


def _golden():
    return ttnn.get_golden_function(OP)


def test_fused_recurrent_gdn_has_registered_golden_function():
    assert callable(_golden())


@pytest.mark.parametrize("shape", ["qwen27b_tp4", "qwen9b_tp1"])
@pytest.mark.parametrize("B, T", [(1, 1), (2, 4)])
@pytest.mark.parametrize("with_state", [True, False])
def test_golden_matches_fla_naive(shape, B, T, with_state):
    """The op's argument order (q, k, v, g, beta) over FLA naive's (q, k, v, beta, g); q, k pre-normalised on the host
    as FLA naive expects; GQA expanded on the host for FLA. Bit-identical: the same statements in the same order."""
    sh = SHAPES[shape]
    x = make_inputs(B, T, sh.num_key_heads, sh.num_value_heads, K, V, seed=1, with_state=with_state)
    o, state = _golden()(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=x["initial_state"], output_final_state=True
    )
    groups = sh.num_value_heads // sh.num_key_heads
    o_ref, state_ref = fla_naive_recurrent_gated_delta_rule(
        x["q"].repeat_interleave(groups, dim=2),
        x["k"].repeat_interleave(groups, dim=2),
        x["v"],
        x["beta"],
        x["g"],
        initial_state=x["initial_state"],
        output_final_state=True,
    )
    assert o.shape == (B, T, sh.num_value_heads, V) and state.shape == (B, sh.num_value_heads, K, V)
    assert torch.equal(o, o_ref) and torch.equal(state, state_ref)


def test_golden_in_reference_l2norm_equals_host_l2norm():
    """use_qk_l2norm=True normalises q and k inside the golden with the module's l2_norm; the same values normalised
    on the host give the same result bit for bit."""
    x = make_inputs(2, 3, 4, 12, K, V, seed=2, normalize_qk=False)
    o_in, s_in = _golden()(
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        initial_state=x["initial_state"],
        output_final_state=True,
        use_qk_l2norm=True,
    )
    o_host, s_host = _golden()(
        l2_norm(x["q"]),
        l2_norm(x["k"]),
        x["v"],
        x["g"],
        x["beta"],
        initial_state=x["initial_state"],
        output_final_state=True,
    )
    assert torch.equal(o_in, o_host) and torch.equal(s_in, s_host)


def test_golden_gqa_is_repeat_interleave():
    x = make_inputs(2, 3, 4, 12, K, V, seed=3)
    got, got_state = _golden()(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=x["initial_state"], output_final_state=True
    )
    want, want_state = _golden()(
        x["q"].repeat_interleave(3, dim=2),
        x["k"].repeat_interleave(3, dim=2),
        x["v"],
        x["g"],
        x["beta"],
        initial_state=x["initial_state"],
        output_final_state=True,
    )
    assert torch.equal(got, want) and torch.equal(got_state, want_state)


@pytest.mark.parametrize("K_draft", [3, 7])
def test_golden_multi_token_equals_chained_single_token(K_draft):
    """One call with T = K + 1 and per-token states equals K + 1 chained T = 1 calls; the last per-token state is
    the final state."""
    T = K_draft + 1
    x = make_inputs(2, T, 4, 12, K, V, seed=4)
    o, states = _golden()(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=x["initial_state"], output_per_token_state=True
    )
    _, final = _golden()(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=x["initial_state"], output_final_state=True
    )
    o_chain, states_chain = chained_decode(_golden(), x["q"], x["k"], x["v"], x["g"], x["beta"], x["initial_state"])
    assert states.shape == (2, T, 12, K, V)
    assert torch.equal(o, o_chain) and torch.equal(states, states_chain)
    assert torch.equal(states[:, -1], final)


def test_golden_state_output_selection():
    x = make_inputs(1, 2, 4, 12, K, V, seed=5)
    args = (x["q"], x["k"], x["v"], x["g"], x["beta"])
    assert _golden()(*args)[1] is None
    assert _golden()(*args, output_final_state=True)[1].shape == (1, 12, K, V)
    assert _golden()(*args, output_per_token_state=True)[1].shape == (1, 2, 12, K, V)
    # per-token wins over final, as in the op
    assert _golden()(*args, output_final_state=True, output_per_token_state=True)[1].shape == (1, 2, 12, K, V)


def test_golden_per_key_decay_reduces_to_scalar_decay():
    """A rank-4 g whose rows are constant over K is the scalar-decay recurrence, bit for bit."""
    x = make_inputs(2, 3, 12, 12, K, V, seed=6)
    g4 = x["g"].unsqueeze(-1).expand(-1, -1, -1, K).contiguous()
    o3, s3 = _golden()(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=x["initial_state"], output_final_state=True
    )
    o4, s4 = _golden()(x["q"], x["k"], x["v"], g4, x["beta"], initial_state=x["initial_state"], output_final_state=True)
    assert torch.equal(o3, o4) and torch.equal(s3, s4)
    # and a genuinely per-key decay scales the state rows: row k of S decays by exp(g[k])
    g_rows = -torch.rand(2, 1, 12, K)
    _, s_rows = recurrent_gated_delta_rule(
        x["q"][:, :1],
        x["k"][:, :1],
        x["v"][:, :1],
        x["beta"][:, :1],
        g_rows,
        initial_state=x["initial_state"],
        output_final_state=True,
    )
    decayed = x["initial_state"] * g_rows[:, 0].exp()[..., :, None]
    k_hat = x["k"][:, 0]  # [B, H, K]
    v_read = (decayed * k_hat[..., None]).sum(-2)
    u = (x["v"][:, 0] - v_read) * x["beta"][:, 0][..., None]
    expected = decayed + k_hat.unsqueeze(-1) * u.unsqueeze(-2)
    torch.testing.assert_close(s_rows, expected)


def test_recurrence_fp64_agrees_with_fp32_to_fp32_precision():
    x = make_inputs(1, 8, 4, 12, K, V, seed=7)
    o32, s32 = recurrent_gated_delta_rule(
        x["q"], x["k"], x["v"], x["beta"], x["g"], initial_state=x["initial_state"], output_final_state=True
    )
    o64, s64 = recurrent_gated_delta_rule(
        x["q"],
        x["k"],
        x["v"],
        x["beta"],
        x["g"],
        initial_state=x["initial_state"],
        output_final_state=True,
        dtype=torch.float64,
    )
    assert o64.dtype == torch.float64 and s64.dtype == torch.float64
    torch.testing.assert_close(o32.double(), o64, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(s32.double(), s64, rtol=1e-4, atol=1e-5)


# The geometry: the unit map, the program config's rules, and the op's helper against its Python mirror.
Config = ttnn.transformer.FusedRecurrentGdnProgramConfig
helper = ttnn.transformer.fused_recurrent_gated_delta_rule_geometry
mirror = fused_recurrent_gated_delta_rule_geometry_golden

GRIDS = [(x, y) for x in range(1, 14) for y in range(1, 11)]  # 1 x 1 to 13 x 10
HEADS = (1, 6, 12, 24, 32, 96, 192, 384)  # B * HV
SLICES = (1, 2, 4)
UNITS_PER_CORE = (None, 1, 2, 3, 4, 12, 2**32 - 1)  # the last is above every N: one core


def _geometry(heads, grid, num_slices, units_per_core):
    return helper(
        batch_size=1,
        num_value_heads=heads,
        value_dim=128,
        grid_size=ttnn.CoreCoord(*grid),
        program_config=Config(num_slices=num_slices, units_per_core=units_per_core),
    )


@pytest.mark.parametrize("grid", GRIDS, ids=lambda g: f"{g[0]}x{g[1]}")
def test_geometry_unit_map(grid):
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
                    continue  # rejected: test_geometry_rules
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
def test_geometry_unit_ids(batch_size, num_value_heads, num_slices):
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


@pytest.mark.parametrize(
    "num_tokens, key_dim, expect",
    [(63_000_000, 32, "above int64"), (2**32 - 1, 2**32 - 32, "saturated")],
    ids=["above_int64", "saturated"],
)
def test_geometry_estimate_bounds(num_tokens, key_dim, expect):
    """The estimate is exact up to uint64's max and saturates there; the helper equals the mirror at both."""
    kwargs = dict(batch_size=1, num_value_heads=1, value_dim=2**32 - 32, num_tokens=num_tokens, key_dim=key_dim)
    geo = helper(**kwargs, grid_size=ttnn.CoreCoord(1, 1), program_config=Config(num_slices=1))
    ns = mirror(**kwargs, grid_size=(1, 1), num_slices=1)["predicted_time_ns"]
    assert geo.predicted_time_ns == ns
    assert (2**63 < ns < 2**64 - 1) if expect == "above int64" else ns == 2**64 - 1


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
def test_geometry_default_num_slices(shape, num_slices):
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
def test_geometry_cost_model_tracks_the_measurements(case, measured_us):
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


# Wide V: the first-unit term of the estimate is negative past Vs = 32, and the DRAM bound is the estimate. The helper
# and the mirror agree on it and on the pick (V 1088: whole heads, 34 V tiles a unit).
@pytest.mark.parametrize("value_dim, num_slices", [(1056, None), (1056, 1), (1088, None), (1088, 1), (1088, 2)])
def test_geometry_wide_value_dim(value_dim, num_slices):
    """The helper's estimate and pick equal the mirror's when the model's first-unit term is negative."""
    kwargs = dict(batch_size=1, num_value_heads=1, value_dim=value_dim, key_dim=32)
    geo = helper(**kwargs, grid_size=ttnn.CoreCoord(11, 10), program_config=Config(num_slices=num_slices))
    ref = mirror(**kwargs, grid_size=(11, 10), num_slices=num_slices)
    assert geo.num_slices == ref["num_slices"]
    assert geo.predicted_time_ns == ref["predicted_time_ns"] < 10**6
    if num_slices is None and value_dim == 1088:
        assert geo.num_slices == 1


# The pick and L1: (K, V, B * HV, l1_size) -> the pick. 1_400_000 B is about a Blackhole core's L1 for buffers. At K 512,
# HV 24 the estimates tie and a whole head's buffers (about 1.65 MB) do not fit. At K = V = 512 no count fits, and the
# pick is the most slices (the factory then reports the size).
L1_PICKS = [
    ((512, 128, 24, None), 1),
    ((512, 128, 24, 1_400_000), 2),
    ((512, 128, 24, 100_000), 4),
    ((128, 128, 12, 1_400_000), 4),
    ((128, 128, 384, 1_400_000), 1),
    ((256, 256, 12, 1_400_000), 4),
    ((512, 512, 12, 1_400_000), 4),
    ((1024, 128, 8, 1_400_000), 4),
    ((32, 1088, 1, 1_400_000), 1),
]


@pytest.mark.parametrize("case, num_slices", L1_PICKS, ids=[str(c) for c, _ in L1_PICKS])
def test_geometry_pick_fits_l1(case, num_slices):
    """The op's pick of NV skips a count whose buffers do not fit l1_size; the helper and the mirror agree."""
    key_dim, value_dim, heads, l1_size = case
    kwargs = dict(batch_size=1, num_value_heads=heads, value_dim=value_dim, key_dim=key_dim)
    geo = helper(**kwargs, grid_size=ttnn.CoreCoord(11, 10), l1_size=l1_size)
    ref = mirror(**kwargs, grid_size=(11, 10), l1_size=l1_size)
    assert geo.num_slices == ref["num_slices"] == num_slices
    assert geo.predicted_time_ns == ref["predicted_time_ns"]


RULES = [
    ("num_slices", dict(num_slices=3), r"num_slices must be 1, 2 or 4"),
    ("num_slices divides", dict(value_dim=96, num_slices=2), r"must divide V / 32"),
    ("units_per_core", dict(units_per_core=0), r"units_per_core must be at least 1"),
    (
        "too many cores",
        dict(batch_size=32, units_per_core=3),
        r"puts 384 units on 128 cores, and the grid has 110",
    ),
    ("value_dim", dict(value_dim=100), r"V must be a non-zero multiple of 32"),
    ("batch", dict(batch_size=0), r"must be at least 1"),
    ("units past 32 bits", dict(batch_size=65536, num_value_heads=65536), r"must fit 32 bits"),
    ("grid past 32 bits", dict(grid_size=(65536, 65536)), r"must fit 32 bits"),
    ("grid coordinate past 32 bits", dict(grid_size=(2**32 + 1, 1)), r"must fit 32 bits"),
]


@pytest.mark.parametrize("case", RULES, ids=[c[0] for c in RULES])
def test_geometry_rules(case, expect_error):
    """Each rule of the geometry fails on its own message, in the helper and in the mirror."""
    _, kwargs, message = case
    args = dict(
        batch_size=1, num_value_heads=12, value_dim=128, grid_size=(11, 10), num_slices=None, units_per_core=None
    )
    args.update(kwargs)
    with expect_error(ValueError, message):
        mirror(**args)
    config = Config(num_slices=args.pop("num_slices"), units_per_core=args.pop("units_per_core"))
    args["grid_size"] = ttnn.CoreCoord(*args["grid_size"])
    with expect_error(RuntimeError, message):
        helper(**args, program_config=config)
