# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Check is_unpack_A_row_acc_to_dest_supported over every shape, and that WH unpack A init asserts it."""

import re
import subprocess
from pathlib import Path

import pytest
from helpers.golden_generators import FACE_DIM

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_LLK = _TESTS_ROOT.parent
_COMPILER = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-g++"

# (face_r_dim, num_faces_r_dim, num_faces_c_dim) -> supported with ROW + acc_to_dest.
_CASES = {
    **{(r, 1, 1): True for r in (1, 2, 4, 8, FACE_DIM)},  # 1..16 x 16
    **{(r, 1, 2): True for r in (1, 2, 4, 8, FACE_DIM)},  # 1..16 x 32
    (FACE_DIM, 2, 1): False,  # 32x16
    (FACE_DIM, 2, 2): True,  # 32x32
}


def _probe_source() -> str:
    lines = ['#include "tensor_shape.h"', "using namespace ckernel;"]
    for (r, fr, fc), supported in _CASES.items():
        shape = f"TensorShape{{{r}, {FACE_DIM}, {fr}, {fc}}}"
        expect = "" if supported else "!"
        lines.append(
            f"static_assert({expect}is_unpack_A_row_acc_to_dest_supported(true /*row_broadcast*/, true /*acc_to_dest*/, {shape}));"
        )
        # Only ROW with acc_to_dest is limited.
        lines.append(
            f"static_assert(is_unpack_A_row_acc_to_dest_supported(false /*row_broadcast*/, true /*acc_to_dest*/, {shape}));"
        )
        lines.append(
            f"static_assert(is_unpack_A_row_acc_to_dest_supported(true /*row_broadcast*/, false /*acc_to_dest*/, {shape}));"
        )
    return "\n".join(lines) + "\n"


def test_predicate_rejects_only_32x16(tmp_path):
    if not _COMPILER.exists():
        pytest.skip(f"sfpi compiler not present at {_COMPILER}")
    source = tmp_path / "probe.cpp"
    source.write_text(_probe_source())
    result = subprocess.run(
        [
            str(_COMPILER),
            "-mcpu=tt-wh",
            "-std=c++17",
            "-fsyntax-only",
            f"-I{_LLK / 'common'}",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


_GUARD = re.compile(
    r"^\s*LLK_ASSERT\(\s*is_unpack_A_row_acc_to_dest_supported\(\s*BType == BroadcastType::ROW,\s*acc_to_dest,\s*tensor_shape\)",
    re.M,
)


def _live_source(text):
    """The source without comments and without `#if 0` branches."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    kept, stack = [], []  # one [is_if_0, dead] entry per open conditional
    for line in text.splitlines():
        directive = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if directive:
            kind, rest = directive.groups()
            if kind in ("if", "ifdef", "ifndef"):
                zero = kind == "if" and rest.strip() == "0"
                stack.append([zero, zero])
            elif kind == "else" and stack and stack[-1][0]:
                stack[-1][1] = not stack[-1][1]
            elif kind == "elif" and stack and stack[-1][0]:
                stack[-1][1] = False
            elif kind == "endif" and stack:
                stack.pop()
        elif not any(dead for _, dead in stack):
            kept.append(line)
    return "\n".join(kept)


def _init_asserts_guard(header):
    init = header[header.index("inline void _llk_unpack_A_init_(") :]
    init = _live_source(init[: init.index("\n}\n") + 2])
    return bool(_GUARD.search(init))


_ACTIVE = '    LLK_ASSERT(\n        is_unpack_A_row_acc_to_dest_supported(BType == BroadcastType::ROW, acc_to_dest, tensor_shape),\n        "msg");\n'


def _init_with(body):
    return f"inline void _llk_unpack_A_init_(\n    int x)\n{{\n{body}}}\n"


@pytest.mark.parametrize(
    "body, expected",
    [
        (_ACTIVE, True),
        ("    // " + _ACTIVE.replace("\n", "\n    // ", 2), False),
        ("    /*\n" + _ACTIVE + "    */\n", False),
        ("#if 0\n" + _ACTIVE + "#endif\n", False),
        ("#if 0\n#else\n" + _ACTIVE + "#endif\n", True),
        (
            '    const char* s = "LLK_ASSERT(is_unpack_A_row_acc_to_dest_supported(BType == BroadcastType::ROW, acc_to_dest, tensor_shape)";\n',
            False,
        ),
    ],
    ids=["active", "line_comment", "block_comment", "if_0", "if_0_else", "in_string"],
)
def test_guard_matcher_controls(body, expected):
    assert _init_asserts_guard(_init_with(body)) is expected


def test_wh_unpack_A_init_asserts_predicate():
    header = (_LLK / "tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h").read_text()
    assert _init_asserts_guard(
        header
    ), "WH _llk_unpack_A_init_ no longer asserts is_unpack_A_row_acc_to_dest_supported"
