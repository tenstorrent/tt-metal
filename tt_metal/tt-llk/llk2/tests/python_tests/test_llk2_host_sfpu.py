# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only must-not-compile tests for the OP-SFPU-* functions of CONTRACT.md §6 (ops 24-52 without the topk
family and typecast / rand / reduce / triangle_solve, D-12 style): the device compiler and the kernels' flags,
-fsyntax-only (no TRISC define: Thread::None). No card, no simulator.

  must_not_compile_sfpu.cpp   one refused vec_ call per CASE -> the contract's sentence; CASE=0 (the Qwen usages)
                              compiles in both Dest modes

build() / assert_builds() / assert_refused() are test_llk2_host.py's. Skipped until the LLK 2.0 headers exist.
"""

from __future__ import annotations

import subprocess

import pytest
from llk2_paths import (
    DEVICE_CXX,
    DEVICE_FLAGS,
    TESTS_ROOT,
    host_include_flags,
    llk2_header_present,
)

HOST = TESTS_ROOT / "host"
pytestmark = pytest.mark.host

needs_compiler = pytest.mark.skipif(
    not DEVICE_CXX.exists(), reason="no sfpi device compiler (tests/sfpi)"
)


def needs(*headers):
    return pytest.mark.skipif(
        not llk2_header_present(*headers),
        reason=f"LLK 2.0 headers not present yet: {', '.join(headers)}",
    )


def build(source: str, *defines: str) -> subprocess.CompletedProcess:
    cmd = [
        str(DEVICE_CXX),
        *DEVICE_FLAGS,
        *host_include_flags(),
        "-fsyntax-only",
        *[f"-D{d}" for d in defines],
        str(HOST / source),
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


def assert_builds(r: subprocess.CompletedProcess):
    assert r.returncode == 0, r.stderr[-6000:]


def assert_refused(r: subprocess.CompletedProcess, sentence: str):
    assert r.returncode != 0, "compiled, but must not"
    out = r.stderr.replace("\\'", "'")
    assert (
        sentence in out
    ), f"build failed, but not with the contract sentence {sentence!r}:\n{out[-6000:]}"


DEST = [pytest.param(0, id="dest16"), pytest.param(1, id="dest32")]

# ---- sentences (CONTRACT.md OP-VEC-*, §6) --------------------------------------------------------------------------

VEC_FORMATS = (
    "the SFPU functions (the vec_ calls) take a Dest tensor in Float16_b, or in Float32 with a 32-bit Dest, "
    "or in an integer format the function has a body for"
)
VEC_MODIFIERS = (
    "the SFPU functions (the vec_ calls) are driven from the math or the pack thread"
)
VEC_STORAGE = "the SFPU functions (the vec_ calls) take a Dest tensor and write it"
TWO_OPERAND = "a two-operand vec_ call takes other of acc's shape and format, in Dest"
THREE_OPERAND = "a three-operand vec_ call takes its other operands of acc's shape and format, in Dest"
SCALARS = "the SFPU functions (the vec_ calls) take the scalars of their signature, as std::uint32_t bit patterns or llk::ct<V>"
COMPARE = "vec_compare takes .compare = CompareOp::Eq, Ne, Lt, Gt, Le or Ge"
ROUND = "vec_round takes .round = RoundMode::Floor, Ceil, Trunc or Nearest"
ROUND_DECIMALS = "vec_round takes decimals with RoundMode::Nearest only"

# ---- must-not-compile: CASE -> (op, defines, sentence) ------------------------------------------------------------

D32 = ["LLK2_DEST_FP32=1"]
MUST_NOT_COMPILE = {
    1: ("OP-SFPU-MUL", D32, VEC_FORMATS),
    2: ("OP-SFPU-EXP", D32, VEC_FORMATS),
    3: ("OP-SFPU-RSQRT", D32, VEC_FORMATS),
    4: ("OP-SFPU-ADD", [], VEC_MODIFIERS),
    5: ("OP-SFPU-EXP", [], VEC_MODIFIERS),
    6: ("OP-SFPU-RECIP", [], VEC_MODIFIERS),
    7: ("OP-SFPU-COMPARE", [], COMPARE),
    8: ("OP-SFPU-ROUND", [], ROUND),
    9: ("OP-SFPU-ROUND", [], ROUND_DECIMALS),
    10: ("OP-SFPU-COMPARE", [], TWO_OPERAND),
    11: ("OP-SFPU-MAX", [], TWO_OPERAND),
    12: ("OP-SFPU-WHERE", [], THREE_OPERAND),
    13: ("OP-SFPU-MUL", [], SCALARS),
    14: ("OP-SFPU-FILL", [], SCALARS),
    15: ("OP-SFPU-SOFTPLUS", [], SCALARS),
    16: ("OP-SFPU-SIGMOID", [], VEC_MODIFIERS),
    17: ("OP-SFPU-ABS", [], VEC_STORAGE),
    18: ("OP-SFPU-SOFTPLUS", [], VEC_FORMATS),
    19: ("OP-SFPU-SQUARE", [], SCALARS),
    20: ("OP-SFPU-NEGATIVE", [], VEC_MODIFIERS),
}
MNC_HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)


@needs_compiler
@needs(*MNC_HEADERS)
@pytest.mark.parametrize("dest_fp32", DEST)
def test_must_not_compile_sfpu_positive_control(dest_fp32):
    assert_builds(
        build("must_not_compile_sfpu.cpp", "CASE=0", f"LLK2_DEST_FP32={dest_fp32}")
    )


@pytest.mark.negative_control
@needs_compiler
@needs(*MNC_HEADERS)
@pytest.mark.parametrize(
    "case",
    sorted(MUST_NOT_COMPILE),
    ids=[f"{MUST_NOT_COMPILE[c][0]}-case{c}" for c in sorted(MUST_NOT_COMPILE)],
)
def test_must_not_compile_sfpu(case):
    _, defines, sentence = MUST_NOT_COMPILE[case]
    if not any(d.startswith("LLK2_DEST_FP32") for d in defines):
        defines = [*defines, "LLK2_DEST_FP32=0"]
    assert_refused(
        build("must_not_compile_sfpu.cpp", f"CASE={case}", *defines), sentence
    )
