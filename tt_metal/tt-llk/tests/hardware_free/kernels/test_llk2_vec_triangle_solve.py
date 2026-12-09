# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
vec_triangle_solve's accepts (``llk2/inc/blackhole/resolver/vec_triangle_solve.h``): the usage contract
(sfpu.triangle_solve) is accepted and each call outside it is refused by its own named part. The checks are
static_asserts in ``llk2/tests/host/vec_triangle_solve_test.cpp``; building it is the test (device compiler,
``-fsyntax-only``, no card), once with a 32-bit Dest and once with a 16-bit Dest.
"""

import subprocess
from pathlib import Path

import pytest

_TT_LLK = Path(__file__).resolve().parents[3]
_LLK2 = _TT_LLK / "llk2"
_SOURCE = _LLK2 / "tests/host/vec_triangle_solve_test.cpp"
_INCLUDES = [
    f"-I{_LLK2 / 'tests/host/stubs'}",
    f"-I{_LLK2 / 'inc/common'}",
    f"-I{_LLK2 / 'inc/blackhole'}",
    f"-I{_TT_LLK.parent / 'hw/inc/internal/tt-1xx/blackhole'}",
]
_FLAGS = ["-std=c++17", "-mcpu=tt-bh-tensix", "-ftt-nttp", "-ftt-constinit", "-ftt-consteval", "-ftt-no-dyninit",
          "-fno-exceptions", "-fno-rtti", "-Wall", "-Wextra", "-Werror", "-DTENSIX_FIRMWARE", "-DLLK2_MATH_FIDELITY=4"]
_DEVICE_COMPILER = _TT_LLK / "tests/sfpi/compiler/bin/riscv-tt-elf-g++"

needs_device_compiler = pytest.mark.skipif(not _DEVICE_COMPILER.exists(), reason="no sfpi compiler")


@needs_device_compiler
@pytest.mark.parametrize("dest_fp32", [1, 0])
def test_vec_triangle_solve_accepts(dest_fp32):
    cmd = [str(_DEVICE_COMPILER), *_FLAGS, f"-DLLK2_DEST_FP32={dest_fp32}", *_INCLUDES, "-fsyntax-only", str(_SOURCE)]
    built = subprocess.run(cmd, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
