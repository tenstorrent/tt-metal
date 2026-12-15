# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-732): the stage-time model of the PLE stage P of the wide round, per-call (measured, G1 v4) and batched (``QWEN4_WIDE_PLE_BATCH=1``, predicted).  Pure python (no ttnn).

Per-call (``ple_vk``): W passes of ``PleDevice.step`` on a 32-row tile of which B rows are live, plus the two 9-op row shifts and the add of every call c >= 1:
    P0(W) = W A0 + R(W) T + (W - 1) X,        R(W) = ring taps over the W calls = sum_i min(W, 9 - 3 i)  (W = 4 / 5 / 6 / 8: 11 / 13 / 15 / 17)
with A0 = 205 us (the non-tap part of one pass: the kv linear over the 42 MB weight, the ZRMS pair, the gate, coef, gv, the conv's own tap, silu, the residual add), T = 43.5 us per ring tap (multiply by the one-hot mask, sum over the 9 slots, addcmul),
X = 128 us (two 9-op shifts + the merge add).  Least squares over the four measured points of the G1 v4 window (stage_us P at feed off: 1682 / 2102 / 2521 / 3274 us at W = 4 / 5 / 6 / 8): the residual is <= 1.5 us.
Batched: ONE pass (A0 + 3 T: three taps over all rows) plus the small ops of ``PleBatch``: the ring gather matmul (``rep``, 4 small-op units: it moves the 4.7 MB ring through a matmul), the 3 mask ``eq``, the stash (1 copy + W - 1 in-place
selection matmuls), 2 ops (matmul + add) per same-round tap (i = 2 from W = 4, i = 1 from W = 7) and the dead-row multiply when W B < 32.  A small op costs U = 6.7 us (the per-op cost the 9-op shifts imply: X / 19) .. 10 us (a 4-stream [32, 32] x [32, 2048]
matmul reads and writes 0.5 MB each).  That is the model's band; the window's table prints the measured P1 against it.
Dev feed (``QWEN4_WIDE_FEED=dev``) adds the in-trace rotation masks the COMMIT trace's write masks need: measured +85 / +105 / +96 / +114 us per-call at W = 4 / 5 / 6 / 8 (this part stays when batching: the 3 tap masks of the batched pass
are counted above, the 9 ``rot`` ``eq`` of the commit are not): +60 .. +90 us."""
from __future__ import annotations

A0, T, X = 205.0, 43.5, 128.0
U_LO, U_HI = 6.7, 10.0
DIL, SLOTS, ROWS = 3, 9, 32
MEASURED_P = {4: 1682.0, 5: 2102.0, 6: 2521.0, 8: 3274.0}  # G1 v4 window, feed off, stage_us[1]
MEASURED_P_DEV = {4: 1767.0, 5: 2207.0, 6: 2617.0, 8: 3388.0}  # feed dev
MEASURED_COMMIT = {4: 424.5, 5: 463.4, 6: 502.0, 8: 579.7}
DEV_EXTRA = (60.0, 90.0)


def ring_taps(w: int) -> int:
    """Ring taps summed over the w calls: tap i of call c reads x_{t-9+3i}, a ring slot while c + 3 i < 9."""
    return sum(min(w, SLOTS - DIL * i) for i in range(3))


def same_round_taps(w: int) -> tuple:
    return tuple(i for i in range(3) if SLOTS - DIL * i < w)


def p_per_call(w: int) -> float:
    return w * A0 + ring_taps(w) * T + (w - 1) * X


def small_ops(w: int, users: int = 4) -> float:
    """Small-op units of the batched pass beyond one ``PleDevice.step``."""
    return 4 + 3 + 1 + (w - 1) + 2 * len(same_round_taps(w)) + (1 if w * users < ROWS else 0)


def p_batched(w: int, u: float, users: int = 4) -> float:
    return A0 + 3 * T + small_ops(w, users) * u


def predict(w: int, users: int = 4, dev: bool = False) -> dict:
    """``p0`` (per-call, fitted), ``lo`` / ``mid`` / ``hi`` (batched, U_LO / mean / U_HI), the same plus the dev feed's commit masks, and the saving."""
    lo, hi = p_batched(w, U_LO, users), p_batched(w, U_HI, users)
    mid = p_batched(w, (U_LO + U_HI) / 2, users)
    p0 = p_per_call(w)
    if dev:
        p0 = MEASURED_P_DEV.get(w, p0 + (DEV_EXTRA[0] + DEV_EXTRA[1]) / 2 + 25)
        lo, mid, hi = lo + DEV_EXTRA[0], mid + sum(DEV_EXTRA) / 2, hi + DEV_EXTRA[1]
    return dict(w=w, p0=round(p0, 1), lo=round(lo, 1), mid=round(mid, 1), hi=round(hi, 1), saving_mid=round(p0 - mid, 1), saving_lo=round(p0 - hi, 1), saving_hi=round(p0 - lo, 1))  # fmt: skip


def table(widths=(4, 5, 6, 8)) -> list:
    lines = ["W  ring_taps  P0_fit  P0_meas   P1_lo  P1_mid  P1_hi   saving_mid (lo..hi) us   dev: P1_mid  saving_mid"]
    for w in widths:
        p, d = predict(w), predict(w, dev=True)
        lines.append(
            f"{w:<2} {ring_taps(w):9d} {p_per_call(w):7.1f} {MEASURED_P.get(w, float('nan')):8.1f} {p['lo']:7.1f} {p['mid']:7.1f} {p['hi']:6.1f}   {p['saving_mid']:8.1f} ({p['saving_lo']:.0f}..{p['saving_hi']:.0f})   {d['mid']:11.1f} {d['saving_mid']:11.1f}"
        )  # fmt: skip
    return lines


if __name__ == "__main__":
    print("\n".join(table()))
