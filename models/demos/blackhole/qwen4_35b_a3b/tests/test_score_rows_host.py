# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-759): the multi-row index scorer's host side (no device): the flag, the work plan (the shared key stream: users x live chunks instead of lanes x live chunks; the max-live rule across a user's rows), the kernel sources'
contracts (compile-time arg order, the block-diagonal w tile / per-row mask / page lines) and the default-off wiring in ``qsa_stock``."""
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4 import score_rows as sr

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "ttnn/fused/qsa_q4/kernels"


def test_flag_default_off_and_parse():
    assert sr.score_rows_enabled({}) is False and sr.score_rows_enabled({sr.ENV: "0"}) is False
    assert sr.score_rows_enabled({sr.ENV: "1"}) is True and sr.score_rows_enabled({sr.ENV: " on "}) is True


def test_flag_refuses_other_values(expect_error):
    with expect_error(ValueError, match="QWEN4_QSA_SCORE_ROWS must be 0 or 1"):
        sr.score_rows_enabled({sr.ENV: "2"})


@pytest.mark.parametrize("users,rows", [(4, 8), (8, 4), (16, 2), (4, 1)])
def test_equal_lengths_stream_one_pass_per_user(users, rows):
    valid = [4000] * (users * rows)
    p = sr.rows_plan(users, rows, 128, 110, valid)
    assert p["unshared"] == p["streamed"] * rows  # the key stream is read once per user, not once per lane-row
    assert p["n_bands"] <= 110 // users and p["items"] == users * p["n_bands"] <= 110


def test_a_user_scores_the_max_live_chunks_of_its_rows():
    # rows at 255 / 256 / 257 / 511 tokens straddle the 256-column chunk edge: the user's item covers 2 chunks, the unshared plan 1 + 1 + 2 + 2
    p = sr.rows_plan(1, 4, 64, 110, [255, 256, 257, 511])
    assert p["live_chunks"] == [2] and p["unshared"] == 1 + 1 + 2 + 2 and p["streamed"] == 2


def test_idle_rows_cost_one_chunk_only_when_the_whole_user_is_idle():
    p = sr.rows_plan(2, 4, 64, 100, [0] * 4 + [3000] * 4)
    assert p["live_chunks"] == [1, 12]


def test_wrapper_refuses_rows_that_do_not_fit_the_query_tile():
    src = (ROOT / "ttnn/fused/qsa_q4/score_rows.py").read_text()
    assert "rows * heads > fp.TILE" in src and "1 <= rows <= 16" in src


def norm(t):
    return " ".join(t.split())


def test_kernel_contracts():
    r, w = norm((K / "idx_score_rows_reader.cpp").read_text()), norm((K / "idx_score_rows_writer.cpp").read_text())
    assert "static_assert(ROWS >= 1 && ROWS * heads <= 32" in r
    assert "const uint32_t qr = r * heads + h;" in r and "wh[h]" in r  # block-diagonal w, query row r * heads + h
    assert "live = l > live ? l : live;" in r and "live = l > live ? l : live;" in w  # the SAME max-live rule in both
    assert "const uint32_t valid = vw[r * valid_stride];" in w  # every row masked with its own bound
    assert "(u * ROWS + r) * segs_per_user" in w
    # the compute kernel is the unchanged S1.v2 one
    assert "IDX_SCORE_LANE_COMPUTE" in (ROOT / "ttnn/fused/qsa_q4/score_rows.py").read_text()


def test_wiring_is_default_off_and_needs_v2_and_rows():
    s = norm((ROOT / "ttnn/qsa_stock.py").read_text())
    assert (
        "self.rpu > 1 and self.nl % self.rpu == 0 and paged_idx.v2_enabled() and score_rows.score_rows_enabled()" in s
    )
