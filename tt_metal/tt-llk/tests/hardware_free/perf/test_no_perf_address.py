# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Guard: the perf tests address L1 through buffer_A/B/Res like the functional tests, not through a wrapped tile ring.

The retired ring helper names are assembled from parts so this file does not match its own search.
"""

import re
from pathlib import Path

TESTS = Path(__file__).resolve().parents[2]
_P = "PERF" + "_"
RING_NAMES = re.compile(rf"\b({_P}ADDRESS|{_P}RING_TILES|{_P}INPUT_[ABC]|{_P}OUTPUT)\b")
SCANNED = ("sources", "helpers/include", "python_tests")


def _wh_bh_files():
    for root in SCANNED:
        for path in (TESTS / root).rglob("*"):
            if (
                path.suffix in (".cpp", ".h", ".py")
                and "quasar" not in path.parts
                and path != Path(__file__)
            ):
                yield path


def test_no_wrapped_tile_ring_in_wh_bh_tests():
    hits = [
        f"{path.relative_to(TESTS)}:{n}: {line.strip()}"
        for path in _wh_bh_files()
        for n, line in enumerate(path.read_text(errors="ignore").splitlines(), 1)
        if RING_NAMES.search(line)
    ]
    assert not hits, (
        "the wrapped tile ring helpers are gone; use L1_ADDRESS(buffer_X[tile]):\n"
        + "\n".join(hits)
    )
