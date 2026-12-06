# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Short-tile (custom_mm, M = rows <= 8) layout arithmetic of experts_stream.cmm, host only: the two x pieces the gate|up writer gathers from a
standard 32 x 32 tile are exactly the dense [rows, 32] tile, and ``short_pages_to_rows`` inverts the short-tile page layout."""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm


def std_tile_elements(t32: torch.Tensor) -> torch.Tensor:
    """Standard 32 x 32 tile element order: face 0 (rows 0-15, cols 0-15), face 1 (rows 0-15, cols 16-31), face 2, face 3, row-major inside a face."""
    f = [t32[r0 : r0 + 16, c0 : c0 + 16].reshape(-1) for r0 in (0, 16) for c0 in (0, 16)]
    return torch.cat(f)


@pytest.mark.parametrize("rows", [2, 4, 8])
def test_two_piece_gather_is_the_dense_short_tile(rows):
    t32 = torch.randn(32, 32)
    el = std_tile_elements(t32)
    face = rows * 16  # elements per short-tile face
    piece0 = el[0:face]  # byte 0
    piece1 = el[256 : 256 + face]  # byte 512 = element 256: face 1 of the standard tile
    short = torch.cat([piece0, piece1])  # the cb_x page: face 0 | face 1
    page = short.reshape(1, rows * 32)
    assert torch.equal(cmm.short_pages_to_rows(page, rows), t32[:rows])


@pytest.mark.parametrize("rows", [2, 4, 8])
def test_pages_to_rows_roundtrip_many_pages(rows):
    P = 5
    m = torch.randn(rows, P * 32)
    pages = torch.stack(
        [
            torch.cat([m[:, c * 32 : c * 32 + 16].reshape(-1), m[:, c * 32 + 16 : c * 32 + 32].reshape(-1)])
            for c in range(P)
        ]
    )
    assert torch.equal(cmm.short_pages_to_rows(pages, rows), m)


def test_rows_one_is_refused():
    assert 1 not in cmm.ROWS_OK  # 32 B x-face pieces are not 64 B aligned (simulator UndefinedBehavior in noc_cmd_ctrl)
