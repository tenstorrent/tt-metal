# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Ring harness helpers (``tests/perf/mtp/cells_util.py``, stdlib only): the reference-row mapping of G1' (pair-dup reference, with / without ``--dup-prompt``) and the ``--cells`` spec."""
import importlib.util
import re
from pathlib import Path

import pytest

MTP = Path(__file__).resolve().parent / "perf" / "mtp"
_spec = importlib.util.spec_from_file_location("cells_util", MTP / "cells_util.py")
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)


def test_ref_rows_are_the_old_formula_for_every_even_b():
    for B in (2, 4, 6, 8, 10, 12, 14, 16):
        h = B // 2
        assert U.ref_rows(B, h) == [16 * (u // h) + u for u in range(B)]
    assert U.ref_rows(4, 2) == [0, 1, 18, 19] and U.ref_rows(2, 1) == [0, 17]


def test_ref_rows_b1_and_dup_prompt():
    assert U.ref_rows(1, 1) == [0]  # B = 1: user 0 on pair 0 (the old formula divided by h = B // 2 = 0)
    assert U.ref_rows(2, 1, dup=True) == [
        0,
        16,
    ]  # B = 2 dup prompt: both users carry prompt 0, pair 1's reference row is 16
    assert U.ref_rows(4, 2, dup=True) == [0, 0, 16, 16]


def test_parse_cells():
    assert U.parse_cells("g1@2,g1@4", 4) == [("g1", 2, 0), ("g1", 4, 0)]
    assert U.parse_cells("g1@2, loop@2", 4) == [("g1", 2, 0), ("loop", 2, 0)]
    assert U.parse_cells("loop@1/1,g1", 8, 3) == [("loop", 1, 1), ("g1", 8, 3)]
    for bad in ("plain@2", "g1@x", ""):
        with pytest.raises(ValueError):  # allow-pytest.raises: noconftest
            U.parse_cells(bad, 4)


def test_harness_wiring():
    """The harness files use the helpers (the dispatch, the dup-prompt prompts and the reference mapping)."""
    ring = (MTP / "run_mtp_ring.py").read_text()
    v2 = (MTP / "run_mtp_v2.py").read_text()
    assert re.search(r'elif a\.mode == "cells":\s+run_cells\(mesh, a\)', ring) and "parse_cells(a.cells" in ring
    assert "ref_rows(B, h, dup)" in v2 and 'getattr(a, "dup_prompt", False)' in v2 and "[ps[0]] * a.live" in v2
