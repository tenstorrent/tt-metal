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


def test_wh_unpack_A_init_asserts_predicate():
    header = (_LLK / "tt_llk_wormhole_b0/llk_lib/llk_unpack_A.h").read_text()
    init = header[header.index("inline void _llk_unpack_A_init_(") :]
    init = init[: init.index("\n}\n")]
    assert re.search(
        r"LLK_ASSERT\(\s*is_unpack_A_row_acc_to_dest_supported\(\s*BType == BroadcastType::ROW,\s*acc_to_dest,\s*tensor_shape\)",
        init,
    ), "WH _llk_unpack_A_init_ no longer asserts is_unpack_A_row_acc_to_dest_supported"
