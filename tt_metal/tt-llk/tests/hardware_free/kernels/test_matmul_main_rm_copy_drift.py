# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""mm_main_rm, main's row MOP matmul math in its own namespace, against llk_math_matmul.h and llk_math_matmul_api.h.

Every difference between a copy and its original is recorded in matmul_main_rm_copy_hunks.json with its reason.
A change of an original that the copy does not follow, or a change of the copy, shows up here as a hunk that is
not recorded; a recorded hunk that no longer exists fails as well. See matmul_copy_drift.py.

No hardware needed: the test reads the headers.
"""

from pathlib import Path

import matmul_copy_drift as drift
import pytest

DATA = drift.load(Path(__file__).with_name("matmul_main_rm_copy_hunks.json"))


@pytest.mark.parametrize("name", sorted(DATA["pairs"]))
def test_copy_differs_only_as_recorded(name):
    pair = DATA["pairs"][name]
    assert all(h["reason"] for h in pair["hunks"]), "every recorded hunk needs a reason"
    new, gone = drift.diff_against_data(pair)
    assert (
        not new
    ), f"{pair['copy']} differs from {pair['original']} outside the recorded hunks: {new}"
    assert not gone, f"recorded hunks of {pair['copy']} are gone: {gone}"
