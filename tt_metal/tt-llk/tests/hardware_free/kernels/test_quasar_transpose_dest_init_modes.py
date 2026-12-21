# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Every Quasar transpose_dest init path writes the issue-from-RISC flags.

``_llk_math_transpose_dest_`` reads per-Neo flags (``transpose_dest_issue_from_risc`` on the 4-row arch,
``transpose_dest_faces_no_from_risc`` on the 8-row arch) that an init writes and execute only reads. An init that
records the replay buffer without writing them leaves the flags of an earlier init (for example topk's 32-bit
faces-No ``transpose_dest_init``) set, and execute then issues the wrong recording. The one writer is
``_llk_math_transpose_dest_set_issue_mode_``: every ``_llk_math_transpose_dest_init*`` function must call it.

No hardware needed: the test reads the header. Skip in checkouts without tt_llk_quasar.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

HEADER = (
    Path(__file__).resolve().parents[3]
    / "tt_llk_quasar"
    / "llk_lib"
    / "llk_math_transpose_dest.h"
)
WRITER = "_llk_math_transpose_dest_set_issue_mode_"
FLAGS = ("transpose_dest_issue_from_risc", "transpose_dest_faces_no_from_risc")

pytestmark = pytest.mark.skipif(
    not HEADER.exists(), reason="tt_llk_quasar header absent"
)


def _body(text: str, start: int) -> str:
    """Text of the brace block that opens at or after ``start``."""
    i = text.index("{", start)
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            return text[i : j + 1]
    raise AssertionError("unbalanced braces")


def _functions(text: str, pattern: str) -> dict[str, str]:
    return {
        m.group(1): _body(text, m.end())
        for m in re.finditer(r"inline[^(;{]*?\b(" + pattern + r")\(\)", text)
    }


def test_every_init_path_calls_the_one_writer():
    text = HEADER.read_text()
    inits = _functions(text, r"_llk_math_transpose_dest_init\w*_")
    assert "_llk_math_transpose_dest_init_" in inits, "the full init was not found"
    missing = [name for name, body in inits.items() if WRITER + "<" not in body]
    assert not missing, f"{missing} must call {WRITER}"


def test_only_the_writer_assigns_the_flags():
    text = HEADER.read_text()
    writer = _functions(text, WRITER)
    assert WRITER in writer, "the writer was not found"
    for flag in FLAGS:
        assigns = [m.start() for m in re.finditer(r"\b" + flag + r"\s*=[^=]", text)]
        inside = [
            a
            for a in assigns
            if text.index(writer[WRITER])
            <= a
            < text.index(writer[WRITER]) + len(writer[WRITER])
        ]
        outside = [a for a in assigns if a not in inside]
        # the declarations (`= false;`) sit outside the writer; any other assignment must be inside it
        stray = [
            text[a : a + 60].splitlines()[0]
            for a in outside
            if "false;" not in text[a : a + 60].splitlines()[0]
        ]
        assert inside, f"{flag} is never assigned by the writer"
        assert not stray, f"{flag} is assigned outside the writer: {stray}"
