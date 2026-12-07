# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The k >= 2 near-tie gate (``tests/perf/mtp/near_tie_gate.py``): D-134's numbers pass, each way to fail fails."""
import math

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.mtp.near_tie_gate import Flip, binom_sf, verdict

BASE = [0.0] * 3 + [0.125] * 24 + [2.0] * 73  # 27 % <= 0.5 (the L40 ring's rate), 3 % exactly 0


def _flips(margins, rounds=20):
    return [Flip(m, rounds) for m in margins]


def test_binom_sf_against_the_closed_form():
    assert math.isclose(binom_sf(0, 5, 0.3), 1.0)
    assert math.isclose(binom_sf(5, 5, 0.3), 0.3**5)
    assert math.isclose(binom_sf(4, 5, 0.3), 5 * 0.3**4 * 0.7 + 0.3**5)


def test_d134_flips_pass():  # 69 distinct flips, 67 <= 0.5, max 1.0
    got = verdict(_flips([0.125] * 59 + [0.5] * 8 + [1.0, 1.0]), BASE)
    assert got["ok"] and got["near"] == 67 and got["p"] < 1e-3 and got["above_hard"] == 0


def test_no_flip_is_bit_equal():
    assert verdict([], [])["ok"]  # k = 1: nothing to explain, no base rate needed


def test_a_flip_above_8_ulp_fails():
    got = verdict(_flips([0.125] * 60 + [1.125]), BASE)
    assert not got["ok"] and "above margin" in got["why"]


def test_flips_at_the_base_rate_are_not_near_ties():
    got = verdict(_flips([0.125] * 18 + [0.75] * 50), BASE)  # 18/68 <= 0.5 ~ the 27 % of a random position
    assert not got["ok"] and "base rate" in got["why"]


def test_an_early_flip_fails_even_when_it_is_a_tie():
    got = verdict(_flips([0.125] * 60, rounds=3), BASE)
    assert not got["ok"] and "token-exact rounds" in got["why"]
    assert verdict(_flips([0.125] * 60, rounds=16), BASE)["ok"]  # 16 is enough


def test_few_flips_cannot_reach_the_p_threshold():
    assert not verdict(_flips([0.0, 0.125]), BASE)["ok"]  # 2 flips at 27 %: p ~ 0.07 (too little evidence, not a pass)


def test_the_base_rate_is_required_for_a_verdict_on_flips(expect_error):
    with expect_error(ValueError, match="base rate"):
        verdict(_flips([0.0]), [])
