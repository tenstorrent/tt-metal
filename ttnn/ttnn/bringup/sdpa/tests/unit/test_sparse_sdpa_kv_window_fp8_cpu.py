# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""G0 (CPU, torch only, no ttnn / no device) for sparse_sdpa KV_WINDOW_FP8 (FP8_E4M3 history + bf16 kv_window; pone
kern D2). Run: python -m pytest --noconftest -p no:cacheprovider <this file>.

- fp8 values: the generator's values are fixed points of ttnn's host fp32 -> fp8 conversion (a port of float8.cpp) and of
  the device's E4M3FN reading (no subnormals), so the device holds exactly what the reference decodes; bf16 holds them
  exactly (the KV_WINDOW comparator's history table);
- the host conversion's corner rules (flush, saturation, the one NaN, RNE) as float8.cpp states them;
- index lists: [window k_chunk | top-k], each part its own sentinel tail, P's consecutive windows;
- the golden: split lists == one table with shifted ids and a compacted list == an independent loop;
- the CB plan [C]: KV_WINDOW_FP8 adds k_chunk * K_DIM bytes a core to KV_WINDOW and stays below ROW_BFP4."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "kv_window_fp8_reference", Path(__file__).parents[1] / "kv_window_fp8_reference.py"
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

K_DIM, WIN, TOPK, KC = 512, 128, 640, 128


# ------------------------------------------------------------------------------------------------------ fp8 values
def test_fp8_exact_is_a_fixed_point_of_host_and_device_reading():
    g = torch.Generator().manual_seed(0)
    v = R.fp8_rows(256, K_DIM, g)
    # every value is a fixed point of fp8_exact, in range, and no subnormal survives
    assert torch.equal(R.fp8_exact(v), v)
    nz = v[v != 0].abs()
    assert float(nz.min()) >= R.FP8_MIN_NORMAL and float(nz.max()) <= R.FP8_MAX
    # ttnn's host conversion (float8.cpp port) then the device reading give the same value back, for every distinct value
    for x in torch.unique(v).tolist():
        b = R.host_fp8_bits(x)
        assert R.fp8_bits_value(b) == x, (x, hex(b))
    # bf16 holds them exactly: the KV_WINDOW comparator's table equals the fp8 values
    assert torch.equal(v.to(torch.bfloat16).float(), v)


def test_fp8_bits_round_trip_all_finite_codes():
    for b in range(256):
        val = R.fp8_bits_value(b)
        if math.isnan(val):
            assert b & 0x7F == 0x7F
            continue
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0:  # the device has no subnormals: every exponent-0 code reads as zero
            assert val == 0.0
            continue
        assert R.host_fp8_bits(val) == b, (hex(b), val)
        # torch's E4M3FN agrees on every normal code
        assert float(torch.tensor(val).to(torch.float8_e4m3fn).float()) == val


def test_host_conversion_corner_rules():
    h = R.host_fp8_bits
    assert h(0.0) == 0 and h(-0.0) == 0x80
    assert h(2.0**-7) == 0 and h(-(2.0**-8)) == 0x80  # fp8 subnormal range: flushed
    assert h(1e-30) == 0  # tiny: flushed
    assert h(500.0) == 0x7E and h(-1e9) == 0xFE and h(float("inf")) == 0x7E  # saturate to 448
    assert h(float("nan")) == 0x7F
    assert h(1.0 + 1 / 16) == 0x38  # tie at 1.0625 -> even (1.0)
    assert h(1.0 + 3 / 16) == 0x3A  # tie at 1.1875 -> even (1.25)
    assert R.fp8_bits_value(0x7E) == 448.0
    # fp8_exact flushes what the host conversion flushes, for values that round to a subnormal
    x = torch.tensor([2.0**-7, -(2.0**-9), 3 * 2.0**-9])
    assert torch.equal(R.fp8_exact(x), torch.zeros(3))


# ------------------------------------------------------------------------------------------------------ index lists
@pytest.mark.parametrize("consecutive", [False, True])
def test_index_rows_contract(consecutive):
    g = torch.Generator().manual_seed(1)
    S, Tw, T = 40, 128 + 40, 4096
    nw = lambda s: [WIN, 1, 17, 100][s % 4]
    nt = lambda s: [0, 1, 31, 32, 200, 512][s % 6]
    idx = R.index_rows(S, WIN, TOPK - WIN, Tw, T, nw, nt, g, consecutive=consecutive)
    R.check_index_rows(idx, WIN, Tw, T)
    i = idx[0, 0]
    assert [int((i[s, :WIN] >= 0).sum()) for s in range(S)] == [nw(s) for s in range(S)]
    assert [int((i[s, WIN:] >= 0).sum()) for s in range(S)] == [nt(s) for s in range(S)]
    if consecutive:  # row s's window: the last n of s+1 .. s+128 (P's [carry 128 | own rows] table)
        for s in range(S):
            n = nw(s)
            assert i[s, :n].tolist() == list(range(s + 1 + WIN - n, s + 1 + WIN))


def _refused(idx, Tw, T) -> str:
    """check_index_rows' message for a bad list ('' if it passes). (A CPU test run with --noconftest: no expect_error.)"""
    try:
        R.check_index_rows(idx, WIN, Tw, T)
    except AssertionError as e:
        return str(e) or "refused"
    return ""


def test_check_index_rows_catches_bad_lists():
    g = torch.Generator().manual_seed(2)
    idx = R.index_rows(4, WIN, TOPK - WIN, 256, 1024, lambda s: 8, lambda s: 8, g)
    assert _refused(idx, 256, 1024) == ""
    bad = idx.clone()
    bad[0, 0, 1, WIN + 2] = R.MASKED  # a hole inside the top-k part
    assert "contiguous tail" in _refused(bad, 256, 1024)
    bad = idx.clone()
    bad[0, 0, 0, WIN] = 1024  # out of range
    assert "out of range" in _refused(bad, 256, 1024)
    bad = idx.clone()
    bad[0, 0, 3, :WIN] = R.MASKED  # no valid window key
    assert _refused(bad, 256, 1024) != ""


# ----------------------------------------------------------------------------------------------------------- golden
def _case(seed, H=32, S=12, Tw=200, T=700):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(1, H, S, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
    win = torch.randn(Tw, K_DIM, generator=g).to(torch.bfloat16)
    hist = R.fp8_rows(T, K_DIM, g)
    idx = R.index_rows(S, WIN, TOPK - WIN, Tw, T, lambda s: [WIN, 3, 60][s % 3], lambda s: [0, 1, 37, 512][s % 4], g)
    sink = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16)
    return q, win, hist, idx, sink


def test_golden_split_equals_one_table_and_loop():
    q, win, hist, idx, sink = _case(3)
    got = R.golden(q, win, hist, idx, sink, WIN)
    # one table [window; history], top-k ids shifted by Tw, the list compacted (the plain path's view of the same keys)
    Tw = win.shape[0]
    table = torch.cat([win.float(), hist])
    i = idx.clone()
    top = i[..., WIN:]
    i[..., WIN:] = torch.where(top >= 0, top + Tw, top)
    comp = torch.full_like(i, R.MASKED)
    for s in range(i.shape[2]):
        keep = i[0, 0, s][i[0, 0, s] >= 0]
        comp[0, 0, s, : len(keep)] = keep
    one = R.golden(q, table, table, comp, sink, 0)  # every id is a "history" id of the one table
    assert torch.allclose(got, one, rtol=0, atol=1e-12)
    loop = R.golden_loop(q, win, hist, idx, sink, WIN)
    assert torch.allclose(got, loop, rtol=1e-12, atol=1e-12)


def test_golden_sees_the_history_values():
    """A history value change moves the golden only where a row selects it (no accidental window/history mix-up)."""
    q, win, hist, idx, sink = _case(4)
    base = R.golden(q, win, hist, idx, sink, WIN)
    used = set(idx[0, 0, :, WIN:][idx[0, 0, :, WIN:] >= 0].tolist())
    unused = next(t for t in range(hist.shape[0]) if t not in used)
    h2 = hist.clone()
    h2[unused] += 1.0
    assert torch.equal(R.golden(q, win, h2, idx, sink, WIN), base)
    t = next(iter(used))
    h2 = hist.clone()
    h2[t] += 1.0
    moved = (R.golden(q, win, h2, idx, sink, WIN) != base).any(-1).any(1)[0]  # [S]
    rows = [s for s in range(idx.shape[2]) if t in idx[0, 0, s, WIN:].tolist()]
    assert sorted(moved.nonzero().flatten().tolist()) == rows


def test_pcc_and_rel():
    a = torch.randn(1000, dtype=torch.float64)
    assert abs(R.pcc(a, a) - 1) < 1e-12 and R.rel(a, a) == 0
    assert R.pcc(a, -a) < -0.999999


# ---------------------------------------------------------------------------------------------------------- CB plan
@pytest.mark.parametrize("H", [32, 64])
def test_cb_plan(H):
    tot = {m: sum(R.cb_plan(m, H=H).values()) for m in ("bf16", "fp8", "kv_window", "kv_window_fp8", "row_bfp4")}
    # KV_WINDOW_FP8 = KV_WINDOW + one fp8 row CB of k_chunk rows
    assert tot["kv_window_fp8"] - tot["kv_window"] == KC * K_DIM
    # below ROW_BFP4 + bf16 window (P's mode today): no new L1 pressure under rel7's persistent L1
    assert tot["kv_window_fp8"] < tot["row_bfp4"]
    print(
        f"H {H}: per-core CB bytes [C] "
        + ", ".join(f"{m} {v}" for m, v in tot.items())
        + f"; kv_window_fp8 - row_bfp4 = {tot['kv_window_fp8'] - tot['row_bfp4']}"
    )
