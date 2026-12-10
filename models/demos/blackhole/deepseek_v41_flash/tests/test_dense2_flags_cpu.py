# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the dense2 decode switches: DSV41_ROUTER_LAYOUT core sets (tt/router_shared.router_cores) and the min-byte attention front
gating (DSV41_AF_MINBYTE / _BUILD / _FUSED / _FUSED_MAXT, tt/af_minbyte.py). No device."""
import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import af_minbyte as MB
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS

GRID_X, GRID_Y = 12, 10


@pytest.mark.parametrize("S", [1, 2, 3, 4, 5])
def test_router_layout_wide_lo_cores(monkeypatch, S):
    """wide_lo: 12 * S distinct cores, all in the 9 columns without a bank core, rows 3..9; core (n, s) at the same index as the default
    layout, so each core keeps its K slice, column tile and role."""
    monkeypatch.setenv("DSV41_ROUTER_LAYOUT", "")
    base = RS.router_cores(S)
    monkeypatch.setenv("DSV41_ROUTER_LAYOUT", "wide_lo")
    wl = RS.router_cores(S)
    assert len(wl) == len(base) == 12 * S
    xy = [(c.x, c.y) for c in wl]
    assert len(set(xy)) == 12 * S
    assert all(x in RS.COLS9 and 3 <= y <= 9 and x < GRID_X and y < GRID_Y for x, y in xy)


def test_router_layout_default_and_unknown(monkeypatch):
    """unset and "" are the stock 6 x 10 rectangle; an unknown value is refused."""
    monkeypatch.delenv("DSV41_ROUTER_LAYOUT", raising=False)
    unset = [(c.x, c.y) for c in RS.router_cores(5)]
    monkeypatch.setenv("DSV41_ROUTER_LAYOUT", "")
    assert [(c.x, c.y) for c in RS.router_cores(5)] == unset
    assert len(set(unset)) == 60
    monkeypatch.setenv("DSV41_ROUTER_LAYOUT", "wide_hi")
    # the rel CPU suites run pytest with --noconftest: the root conftest's expect_error fixture does not exist there
    with pytest.raises(AssertionError, match="DSV41_ROUTER_LAYOUT='wide_hi'"):  # allow-pytest.raises: --noconftest
        RS.router_cores(5)


def test_minbyte_gating(monkeypatch):
    """the weight copy is uploaded for DSV41_AF_MINBYTE or DSV41_AF_MINBYTE_BUILD; the path runs only with DSV41_AF_MINBYTE;
    the fused form needs DSV41_AF_MINBYTE_FUSED."""
    for k in ("DSV41_AF_MINBYTE", "DSV41_AF_MINBYTE_BUILD", "DSV41_AF_MINBYTE_FUSED", "DSV41_AF_MINBYTE_FUSED_MAXT"):
        monkeypatch.delenv(k, raising=False)
    assert not MB.enabled() and not MB.build() and not MB.fused_enabled(8)
    monkeypatch.setenv("DSV41_AF_MINBYTE_BUILD", "1")
    assert MB.build() and not MB.enabled()
    monkeypatch.delenv("DSV41_AF_MINBYTE_BUILD")
    monkeypatch.setenv("DSV41_AF_MINBYTE", "1")
    assert MB.build() and MB.enabled() and not MB.fused_enabled(8)
    monkeypatch.setenv("DSV41_AF_MINBYTE_FUSED", "1")
    assert MB.fused_enabled(8)


@pytest.mark.parametrize("maxt,on", [(None, (4, 6, 8, 12, 16)), ("8", (4, 6, 8)), ("12", (4, 6, 8, 12)), ("0", ())])
def test_minbyte_fused_maxt(monkeypatch, maxt, on):
    """DSV41_AF_MINBYTE_FUSED_MAXT caps the fused form to fronts of at most that many rows (default 16: every live front, T 4..16)."""
    monkeypatch.setenv("DSV41_AF_MINBYTE_FUSED", "1")
    if maxt is None:
        monkeypatch.delenv("DSV41_AF_MINBYTE_FUSED_MAXT", raising=False)
    else:
        monkeypatch.setenv("DSV41_AF_MINBYTE_FUSED_MAXT", maxt)
    assert tuple(T for T in (4, 6, 8, 12, 16) if MB.fused_enabled(T)) == on
    assert MB.fused_enabled(None)
