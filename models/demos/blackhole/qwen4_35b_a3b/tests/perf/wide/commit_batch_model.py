# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-734): the commit-trace model of ``QWEN4_WIDE_COMMIT_BATCH`` (pure python, no ttnn).

Measured (G1 v5 window, ``replay_commit_us``): feed off 424.9 / 463.3 / 503.0 / 580.1 us at W = 4 / 5 / 6 / 8, feed dev 439.6 / 484.2 / 529.8 / 629.0.  Per-call chain: ``commit(W) = C0 + W S`` with S = 38.8 us per ``where(write_mask[c], stash_buf[c], ring)`` over the
4.7 MB ring (least squares over the four off points, residual <= 1 us) and C0 = 269.7 us (the GDN committer's launch, ``vk.derive_masks``, trace overhead).  Feed dev adds the in-trace ``derive_writes`` (``ge`` + ``multiply`` per call c >= 1: +14.7 / 20.9 / 26.8 / 48.9 us).
Batched: ``commit(W) = C0 + m + G + S'``: ``m`` the [9, 4, 32, 32] gather-matrix multiply (~5 us), ``G`` the gather matmul [9, 4, 32, 32] @ [1, 4, 32, 2048] writing 4.7 MB (25 .. 40 us), ``S'`` the one ``where`` (39 .. 45 us: the stash operand is now a full
[9, 4, 32, 2048] tensor instead of a broadcast [1, 4, 32, 2048]): 339 .. 360 us, FLAT in W.  Stage P also gets cheaper: the W - 1 stash matmuls (~6 us each, measured: P(W) of the batched pass grows 29 us from W = 4 to 8) are not run, and the dev feed's ``derive_taps`` (9 ``eq``, ~45 .. 60 us)
is not needed (the carrier slot row of the PLE pass is the only mask it feeds)."""
from __future__ import annotations

S_WHERE, C0 = 38.8, 269.7
DEV_DERIVE = {4: 14.7, 5: 20.9, 6: 26.8, 8: 48.9}  # measured feed dev - feed off, commit trace
MEASURED_OFF = {4: 424.9, 5: 463.3, 6: 503.0, 8: 580.1}
MEASURED_DEV = {4: 439.6, 5: 484.2, 6: 529.8, 8: 629.0}
M_MUL, G_LO, G_HI, S1_LO, S1_HI = 5.0, 25.0, 40.0, 39.0, 45.0
STASH_US, DERIVE_TAPS = 6.0, (45.0, 60.0)


def commit_per_call(w: int, dev: bool = False) -> float:
    return C0 + w * S_WHERE + (DEV_DERIVE.get(w, 6.0 * (w - 1)) if dev else 0.0)


def commit_batched(w: int) -> tuple:
    """(lo, hi) of the batched commit, flat in w (the same for both feeds: the derive ops are gone)."""
    return C0 + M_MUL + G_LO + S1_LO, C0 + M_MUL + G_HI + S1_HI


def predict(w: int, dev: bool = False) -> dict:
    lo, hi = commit_batched(w)
    c0 = MEASURED_DEV[w] if dev and w in MEASURED_DEV else MEASURED_OFF.get(w, commit_per_call(w, dev))
    p_save = (w - 1) * STASH_US + (sum(DERIVE_TAPS) / 2 if dev else 0.0)  # stage P, us
    return dict(w=w, c0=round(c0, 1), lo=round(lo, 1), hi=round(hi, 1), mid=round((lo + hi) / 2, 1), saving_mid=round(c0 - (lo + hi) / 2, 1), saving_lo=round(c0 - hi, 1), saving_hi=round(c0 - lo, 1), p_saving=round(p_save, 1))  # fmt: skip


def table(widths=(4, 5, 6, 8)) -> list:
    lines = [
        "W  commit0_meas  commit1 [lo..hi]   saving_mid (lo..hi)   +P saving    | dev: commit0_meas  saving_mid  +P saving"
    ]
    for w in widths:
        o, d = predict(w), predict(w, dev=True)
        lines.append(f"{w:<2} {o['c0']:11.1f}  [{o['lo']:.0f}..{o['hi']:.0f}]      {o['saving_mid']:7.1f} ({o['saving_lo']:.0f}..{o['saving_hi']:.0f})   {o['p_saving']:7.1f}      | {d['c0']:15.1f}  {d['saving_mid']:10.1f}  {d['p_saving']:9.1f}")  # fmt: skip
    return lines


if __name__ == "__main__":
    print("\n".join(table()))
