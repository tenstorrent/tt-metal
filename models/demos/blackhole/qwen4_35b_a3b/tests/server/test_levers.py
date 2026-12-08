# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the lever ledger of the server (catalog env table + boot drift guard) against the frozen decode's ``apply_lever_defaults``."""

import os
import subprocess
import sys

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import levers


def test_expected_levers_follow_the_decode_table_and_leave_the_live_env_alone():
    before = dict(os.environ)
    e4, e8, e16 = (levers.expected_levers(b) for b in (4, 8, 16))
    assert dict(os.environ) == before  # scratch environment only
    assert (
        e4["QWEN4_QSA_KSPLIT"] == "1"
        and e4["QWEN4_QSA_KSPLIT_X"] == "50"
        and "QWEN4_QSA_KSPLIT" not in e8
        and "QWEN4_QSA_KSPLIT" not in e16
    )
    assert e4["QWEN4_GDN_FILL_UNROLL"] == e8["QWEN4_GDN_FILL_UNROLL"] == "1" and "QWEN4_GDN_FILL_UNROLL" not in e16
    assert all(
        e["QWEN4_PLE_TAP_L1"] == "1" and e["QWEN4_VERDICT_ADVANCE"] == "2" and e["QWEN4_V2_ABSORB"] == "1"
        for e in (e4, e8, e16)
    )


@pytest.mark.parametrize("B", [4, 8, 16])
def test_catalog_env_lists_every_lever_explicitly(B):
    names = set(levers.lever_names())
    for kw in (dict(), dict(va=True), dict(off=True)):
        env = levers.catalog_env(B, **kw)
        assert (
            set(env) <= names and names - set(env) <= levers.PARAMS
        )  # every toggle listed (1 or 0), only the pure parameter may be absent
    on = levers.expected_levers(B)
    va = levers.catalog_env(B, va=True)
    assert {n: v for n, v in va.items() if v != "0"} == on  # va=True = exactly what apply_lever_defaults sets for B
    s = levers.catalog_env(B)  # S1-S3 entries: VA = 0, nothing else changes
    assert s[M.VA_LEVER[0]] == "0" and {n: v for n, v in s.items() if n != M.VA_LEVER[0]} == {
        n: v for n, v in va.items() if n != M.VA_LEVER[0]
    }
    off = levers.catalog_env(B, off=True)
    assert set(off.values()) == {"0"} and "QWEN4_QSA_KSPLIT_X" not in off


@pytest.mark.parametrize("B", [4, 8, 16])
def test_drift_guard(B, expect_error):
    env = levers.catalog_env(B)
    assert levers.check_levers(B, env) == []
    assert (
        levers.check_levers(B, levers.catalog_env(B, off=True)) == []
    )  # the all-off bisect entry lists every lever too (value 0 is a choice, not drift)
    stale = {
        n: v for n, v in env.items() if n != "QWEN4_PLE_TAP_L1"
    }  # a lever the decode table sets that the catalog forgot
    with expect_error(levers.LeverDrift, "QWEN4_PLE_TAP_L1"):
        levers.check_levers(B, stale)
    assert levers.check_levers(B, stale, strict=False) == ["QWEN4_PLE_TAP_L1"]


def test_drift_guard_catches_a_lever_added_to_the_decode_table(monkeypatch, expect_error):
    monkeypatch.setattr(M, "LEVER_DEFAULTS", (*M.LEVER_DEFAULTS, ("QWEN4_NEW_LEVER", "1")))
    with expect_error(levers.LeverDrift, "QWEN4_NEW_LEVER"):
        levers.check_levers(
            4,
            {n: "1" for n in ("QWEN4_QSA_KSPLIT",)} | {n: "0" for n in levers.lever_names() if n != "QWEN4_NEW_LEVER"},
        )


def test_catalog_env_works_in_a_fresh_interpreter():
    """A launcher builds the catalog env before anything imported ttnn (a first import inside a cleared scratch environment segfaulted)."""
    code = (
        "from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import levers as L; "
        "e = L.catalog_env(4); print('N', len(e), e['QWEN4_VERDICT_ADVANCE'], e['QWEN4_QSA_KSPLIT'])"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.returncode, r.stderr[-500:])
    assert any(
        line.split()[2:] == ["0", "1"] for line in r.stdout.splitlines() if line.startswith("N ")
    )  # VA 0, K-split on at B=4
