# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V (D-796), CPU only: QSA lane tiles (one 32-lane tile per pair), the wide_plan row maps and the spec_build guard at 64 / 128 rows.  ``QWEN4_K7_ROWS`` default OFF."""

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide as QW
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP


# ---------------------------------------------------------------- QSA lane tiles, wide_plan row maps
def test_qsa_lane_cap_and_vectors(monkeypatch, expect_error):
    monkeypatch.delenv(I.ENV_K7_ROWS, raising=False)
    assert QW.lanes_cap() == 16
    with expect_error(ValueError, "at most 16 lanes"):
        QW.check_rows(8, 4, cap=8, k2=True)  # 4 users x 8 rows = 32 lanes: refused with the flag off
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")
    assert QW.lanes_cap() == 32
    QW.check_rows(8, 4, cap=8, k2=True)
    with expect_error(ValueError, "at most 32 lanes"):
        QW.check_rows(8, 5, cap=8, k2=True)
    monkeypatch.setenv(I.ENV_K7_ROWS, "2")
    assert QW.lanes_cap() == 64
    QW.check_rows(8, 8, cap=8, k2=True)
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")
    c = I.Cfg(8, 7)
    vec = {n: np.arange(64, dtype=np.uint32) + 1000 * k for k, n in enumerate(QW.PACK_NAMES)}
    bufs = QW.lane_vector_tiles(c, vec)
    assert len(bufs) == 2 and all(b.shape == (8, 32) for b in bufs)  # one lane tile per pair at B = 8 K = 7
    for k, b in enumerate(bufs):
        un = QW.unpack_lane_vectors(b)
        for n in QW.PACK_NAMES:
            assert (un[n] == vec[n][32 * k : 32 * k + 32]).all()
    with expect_error(ValueError, "expected 64"):
        QW.lane_vector_tiles(c, {n: np.zeros(32, np.uint32) for n in QW.PACK_NAMES})
    monkeypatch.delenv(I.ENV_K7_ROWS)
    one = I.Cfg(4, 7)
    assert len(QW.lane_vector_tiles(one, {n: np.zeros(32, np.uint32) for n in QW.PACK_NAMES})) == 1
    # lanes_of_user keeps the lane rows of a user inside one tile at 64 rows
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")
    for pair in range(2):
        for i in range(c.h):
            lanes = QW.lanes_of_user(c, pair, i)
            assert len({r // 32 for r in lanes}) == 1 and lanes == sorted(lanes)


def test_wide_plan_shift_matrices_and_fill_at_64_rows(monkeypatch):
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")
    c = I.Cfg(8, 7)
    ups, downs, keep = WP.shift_matrices(c)
    assert len(ups) == 7 and ups[0].shape == (32, 64) and downs[0].shape == (64, 32) and keep.shape == (32, 1)
    x = torch.randn(64, 5)
    for j in range(1, 8):
        up = ups[j - 1] @ x  # compact rows j B .. j B + B - 1 -> lanes 0 .. B - 1
        assert torch.equal(up[:8], x[8 * j : 8 * j + 8]) and not up[8:].any()
        back = downs[j - 1] @ up
        assert (
            torch.equal(back[8 * j : 8 * j + 8], x[8 * j : 8 * j + 8])
            and not back[: 8 * j].any()
            and not back[8 * j + 8 :].any()
        )
    assert WP.dead_fill_matrix(c).shape == (64, 64) and torch.equal(
        WP.dead_fill_matrix(c), torch.eye(64)
    )  # no padded row at B W = 64
    p6 = I.Cfg(6, 7)  # 48 live rows: rows 48..63 take row 0
    f = WP.dead_fill_matrix(p6)
    assert f.shape == (64, 64) and (f[48:, 0] == 1).all() and torch.equal(f[:48, :48], torch.eye(48))
    # the canonical lane perm: pair-local rows, [lanes_per_pair, padded_rows]
    for pair in range(2):
        P = WP.lane_perm(c, pair, canonical=True)
        assert P.shape == (32, 64)
        for i, u in enumerate(I.users_of_pair(c, pair)):
            for j in range(8):
                assert P[8 * i + j, I.compact_row(c, u, j)] == 1
        assert P.sum() == 32
    # one-tile geometries keep their [32, 32] shapes with the flag ON
    o = I.Cfg(4, 7)
    assert WP.shift_matrices(o)[0][0].shape == (32, 32) and WP.lane_perm(o, 0, True).shape == (32, 32)
    assert WP.check_served(8, 8).tiles == 2


def test_spec_build_check_config_names_the_drafter_not_the_geometry(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb

    monkeypatch.delenv(I.ENV_K7_ROWS, raising=False)
    with expect_error(ValueError, "not a compiled verify geometry"):
        sb.check_config(8, 7)
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")
    with expect_error(ValueError, "drafter builds"):
        sb.check_config(8, 7)  # the verify geometry is open; the one-tile drafter (K-E) still refuses K > lane_rows - 1
    sb.check_config(4, 7)  # frozen geometries unchanged
