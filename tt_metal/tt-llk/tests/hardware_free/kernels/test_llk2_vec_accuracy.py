# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
vec_modifiers::accuracy (ext.vec_accuracy_modifier): which vec_ calls the Blackhole
Resolver takes VecAccuracy::Bf16 on. The checks are static_asserts in
``llk2/tests/host/vec_accuracy_test.cpp``, built with a 32-bit and with a 16-bit
Dest: device compiler, ``-fsyntax-only``, no card, no simulator.
"""

import subprocess
from pathlib import Path

import pytest

_TT_LLK = Path(__file__).resolve().parents[3]
_LLK2 = _TT_LLK / "llk2"
_SOURCE = _LLK2 / "tests/host/vec_accuracy_test.cpp"
_INCLUDES = [
    f"-I{_LLK2 / 'tests/host/stubs'}",
    f"-I{_LLK2 / 'inc/common'}",
    f"-I{_LLK2 / 'inc/blackhole'}",
    f"-I{_TT_LLK.parent / 'hw/inc/internal/tt-1xx/blackhole'}",
]
_FLAGS = [
    "-std=c++17",
    "-mcpu=tt-bh-tensix",
    "-ftt-nttp",
    "-ftt-constinit",
    "-ftt-consteval",
    "-ftt-no-dyninit",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-DTENSIX_FIRMWARE",
    "-DLLK2_MATH_FIDELITY=0",
]
_DEVICE_COMPILER = _TT_LLK / "tests/sfpi/compiler/bin/riscv-tt-elf-g++"

needs_device_compiler = pytest.mark.skipif(not _DEVICE_COMPILER.exists(), reason="no sfpi compiler")


def _check(dest_fp32, *extra):
    cmd = [str(_DEVICE_COMPILER), *_FLAGS, f"-DLLK2_DEST_FP32={dest_fp32}", *_INCLUDES, *extra, "-fsyntax-only", str(_SOURCE)]
    return subprocess.run(cmd, capture_output=True, text=True)


@needs_device_compiler
@pytest.mark.parametrize("dest_fp32", [1, 0])
def test_bf16_accuracy_accepts(dest_fp32):
    built = _check(dest_fp32)
    assert built.returncode == 0, built.stderr


@needs_device_compiler
def test_a_refused_call_listed_as_accepted_fails_the_build():
    built = _check(1, "-DEXPECT_FAIL=1")
    assert built.returncode != 0, "EXPECT_FAIL=1 compiled"
    assert "accepted: vec_call {VecFunction::Sigmoid" in built.stderr, built.stderr
