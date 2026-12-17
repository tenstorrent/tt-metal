# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The form tables of llk_pack_block.h equal the tables generated from pack_form_tables.py.

pack_form_tables.py holds the form chosen for each cell of the tables (a decision table, not the timings that chose the cells). A header
that differs from it fails here, and a change to a table shows as a diff of that file. Nothing here checks that a chosen form is still the
fastest after a change to the pack code: that needs a new card sweep.

Skip in standalone tt-llk checkouts, where the metal headers are absent.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_form_tables as pft  # noqa: E402

HEADER_PRESENT = pft.HEADER.exists()
BLOCKS = [n for n, _ in pft.blocks()]


@pytest.mark.skipif(not HEADER_PRESENT, reason="the metal headers are absent")
@pytest.mark.parametrize("name", BLOCKS)
def test_header_block_equals_generated(name):
    src = pft.HEADER.read_text()
    a, b = pft.locate(src, name)
    assert src[a:b] == dict(pft.blocks())[name]


def test_check_reports_nothing():
    if not HEADER_PRESENT:
        pytest.skip("the metal headers are absent")
    assert pft.check() == []


@pytest.mark.parametrize("name", list(pft.TABLES))
def test_table_shape(name):
    rows = pft.TABLES[name]
    assert len(rows) == 12
    for cols, label in rows:
        assert len(cols) == 4 and label
        assert all(len(c) == 16 and set(c) <= set("TBW") for c in cols)


def test_cells_sorted_by_state_and_row():
    keys = [((c >> 16) & 3) * 12 + ((c >> 18) & 15) for c in pft.CELLS]
    assert keys == sorted(keys)
    assert all(0 <= (c >> 28) & 3 <= 2 for c in pft.CELLS)
