# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only fuzz of the geometry of ttnn.transformer.fused_recurrent_gated_delta_rule: the op's helper
(ttnn.transformer.fused_recurrent_gated_delta_rule_geometry) against its Python mirror on random calls, and the
properties a geometry must have whatever the call: the units cover the call once, in order, balanced to within one over
at most the grid's cores; a units_per_core cap holds; the op's pick of the slices is the lowest estimate at one token
among the counts whose buffers fit the grid and L1, a tie to the fewer slices, and the most slices that fit the grid
when no count fits L1. No device is opened."""

import random

import pytest

import ttnn
from ttnn.operations.transformer_golden import (
    _fused_recurrent_gdn_unit_l1_bytes,
    fused_recurrent_gated_delta_rule_geometry_golden as mirror,
)

helper = ttnn.transformer.fused_recurrent_gated_delta_rule_geometry
Config = ttnn.transformer.FusedRecurrentGdnProgramConfig
FIELDS = ("num_slices", "units_per_core", "num_cores", "num_units", "grid_y", "predicted_time_ns")
GRIDS = ((1, 1), (1, 3), (2, 3), (8, 8), (11, 10), (13, 10), (14, 10), (16, 16), (1, 110), (110, 1))
L1_SIZES = (None, None, 64 * 1024, 300 * 1024, 700 * 1024, 1024 * 1024, 1310720, 1499136, 4 * 1024 * 1024)


def call_helper(c):
    cfg = None
    if c["num_slices"] is not None or c["units_per_core"] is not None:
        cfg = Config(num_slices=c["num_slices"], units_per_core=c["units_per_core"])
    return helper(
        batch_size=c["B"],
        num_value_heads=c["HV"],
        value_dim=c["V"],
        grid_size=ttnn.CoreCoord(*c["grid"]),
        num_tokens=c["T"],
        key_dim=c["K"],
        program_config=cfg,
        l1_size=c["l1"],
    )


def call_mirror(c):
    return mirror(
        batch_size=c["B"],
        num_value_heads=c["HV"],
        value_dim=c["V"],
        grid_size=c["grid"],
        num_tokens=c["T"],
        key_dim=c["K"],
        num_slices=c["num_slices"],
        units_per_core=c["units_per_core"],
        l1_size=c["l1"],
    )


def random_call(rng, wide):
    """A call inside the op's rules most of the time. `wide` draws K, V and grids far beyond any tensor, the state
    kept below 2^40 tiles (a thousand times a card's DRAM), where the helper's 64-bit estimate cannot wrap; the heads
    stay few, since the mirror lists every unit."""
    if wide:
        B = rng.choice((1, 2, 7, 16, (1 << 30) + 3))
        HV = rng.choice((1, 3, 12, 1 << 8))
        K = 32 * rng.choice((1, 4, 33, 1 << 10, 1 << 14))
        V = 32 * rng.choice((1, 4, 33, 34, 64, 1 << 10, (1 << 14) - 4, 1 << 14))
        grid = rng.choice(GRIDS + ((1 << 16, 1 << 15), ((1 << 32) - 1, 1), (1 << 32, 1), (1 << 20, 1 << 20)))
    else:
        B = rng.choice((1, 1, 2, 3, 4, 8, 10, 16, 32, 33, 64, 100))
        HV = rng.choice((1, 2, 3, 4, 6, 8, 12, 13, 24, 32, 40, 48))
        K = 32 * rng.choice((1, 2, 3, 4, 4, 4, 8, 16, 24, 32))
        V = 32 * rng.choice((1, 2, 3, 4, 4, 4, 5, 8, 14, 16, 32, 33, 34, 64))
        grid = rng.choice(GRIDS)
    return {
        "B": B,
        "HV": HV,
        "K": K,
        "V": V,
        "T": rng.choice((1, 1, 2, 4, 12, 32)),
        "grid": grid,
        "num_slices": rng.choice((None, None, None, 1, 2, 4, 3)),
        "units_per_core": rng.choice((None, None, None, 1, 2, 3, 7, 100, 0, (1 << 32) - 1)),
        "l1": rng.choice(L1_SIZES),
    }


def outcome(fn, c, error):
    try:
        return fn(c), None
    except error as e:
        return None, str(e)


def check_properties(c, geo):
    heads = c["B"] * c["HV"]
    Kt, Vt = c["K"] // 32, c["V"] // 32
    grid_cores = c["grid"][0] * c["grid"][1]
    NV, C, N = geo.num_slices, geo.num_cores, geo.num_units
    assert NV in (1, 2, 4) and Vt % NV == 0
    assert N == heads * NV
    assert 1 <= C <= min(N, grid_cores)
    assert geo.units_per_core == -(-N // C)
    if c["units_per_core"] is not None:
        assert geo.units_per_core <= c["units_per_core"]
        assert C == -(-N // c["units_per_core"])
    else:
        assert C == min(N, grid_cores)
    # The DRAM bound is a floor of the estimate, and more tokens never lower it.
    assert geo.predicted_time_ns >= 2000 + 25 * heads * Kt * Vt
    if c["T"] > 1:
        assert geo.predicted_time_ns >= call_helper({**c, "T": 1, "num_slices": NV}).predicted_time_ns
    # The unit map: the cores' ranges cover [0, N) in order, q or q + 1 units each, the larger ones first.
    if N <= 4096:
        nxt, counts = 0, []
        for core in range(C):
            first, count = geo.core_units(core)
            assert first == nxt and count >= 1
            nxt += count
            counts.append(count)
        assert nxt == N
        assert max(counts) - min(counts) <= 1 and counts == sorted(counts, reverse=True)
        assert max(counts) == geo.units_per_core
        for u in (0, N // 2, N - 1):
            assert geo.unit(u) == (u // NV // c["HV"], u // NV % c["HV"], u % NV)
    # The op's pick.
    if c["num_slices"] is None:
        on_grid, fit = [], []
        for nv in (1, 2, 4):
            if Vt % nv:
                continue
            g, err = outcome(call_helper, {**c, "T": 1, "num_slices": nv, "l1": None}, RuntimeError)
            if g is None:
                continue  # its cores do not fit the grid
            on_grid.append(nv)
            s_nbuf = 2 if g.units_per_core > 1 else 1
            blk = -(-(heads * 4) // 64) * 64
            if c["l1"] is None or _fused_recurrent_gdn_unit_l1_bytes(Kt, Vt // nv, s_nbuf, True, True, blk) <= c["l1"]:
                fit.append((g.predicted_time_ns, nv))
        assert on_grid, "a geometry came back although no slice count fits the grid"
        want = min(fit)[1] if fit else on_grid[-1]
        assert NV == want, f"picked {NV} slices; among {fit} (time at one token, slices) on the grid {on_grid}: {want}"


@pytest.mark.parametrize("seed", range(8))
def test_helper_equals_mirror_and_keeps_its_properties(seed):
    rng = random.Random(seed)
    ran = rejected = 0
    for _ in range(4000):
        c = random_call(rng, wide=False)
        geo, h_err = outcome(call_helper, c, RuntimeError)
        ref, m_err = outcome(call_mirror, c, ValueError)
        assert (geo is None) == (ref is None), f"{c}: helper {h_err!r}, mirror {m_err!r}"
        if geo is None:
            rejected += 1
            continue
        ran += 1
        got = {f: getattr(geo, f) for f in FIELDS}
        assert got == {f: ref[f] for f in FIELDS}, f"{c}: helper {got}, mirror { {f: ref[f] for f in FIELDS} }"
        if geo.num_units <= 4096:
            assert [geo.core_units(i) for i in range(geo.num_cores)] == ref["core_units"], f"{c}: core_units"
        check_properties(c, geo)
    assert ran > 1000 and rejected > 100, f"the draw is lopsided: {ran} geometries, {rejected} rejections"


@pytest.mark.parametrize("seed", range(4))
def test_helper_equals_mirror_far_beyond_any_tensor(seed):
    """Sizes no tensor has: the helper's 32- and 64-bit arithmetic against the mirror's unbounded integers. A wrap in
    the helper shows as a different number or as a geometry where the mirror rejects."""
    rng = random.Random(1000 + seed)
    for _ in range(4000):
        c = random_call(rng, wide=True)
        geo, h_err = outcome(call_helper, c, RuntimeError)
        ref, m_err = outcome(call_mirror, c, ValueError)
        assert (geo is None) == (ref is None), f"{c}: helper {h_err!r}, mirror {m_err!r}"
        if geo is None:
            continue
        got = {f: getattr(geo, f) for f in FIELDS}
        assert got == {f: ref[f] for f in FIELDS}, f"{c}: helper {got}, mirror { {f: ref[f] for f in FIELDS} }"


@pytest.mark.parametrize("num_slices", [1, 2, 4])
@pytest.mark.parametrize("units_per_core", [None, 1 << 22, (1 << 32) - 1])
def test_helper_at_the_32_bit_limit_of_the_units(num_slices, units_per_core):
    """The most heads the helper takes, (2^32 - 1) / 4: the unit count and the cores stay exact in 32 bits."""
    heads = ((1 << 32) - 1) // 4
    c = {
        "B": heads,
        "HV": 1,
        "K": 32,
        "V": 128,
        "T": 1,
        "grid": (11, 10),
        "num_slices": num_slices,
        "units_per_core": units_per_core,
        "l1": None,
    }
    geo, err = outcome(call_helper, c, RuntimeError)
    cores = 110 if units_per_core is None else -(-heads * num_slices // units_per_core)
    if cores > 110:
        assert geo is None and "cores" in err, f"{cores} cores on a 110-core grid: {geo} {err!r}"
        return
    assert geo is not None, err
    assert geo.num_units == heads * num_slices and geo.num_cores == cores
    assert geo.units_per_core == -(-heads * num_slices // cores)
    first, count = geo.core_units(cores - 1)
    assert first + count == geo.num_units
    assert geo.unit(geo.num_units - 1) == (heads - 1, 0, num_slices - 1)
