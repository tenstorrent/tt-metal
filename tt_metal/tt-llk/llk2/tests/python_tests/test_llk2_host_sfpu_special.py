# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only must-not-compile tests for the special vec_ functions (CONTRACT.md OP-SFPU-TYPECAST, -RAND, -REDUCE,
-TRIANGLE-SOLVE, D-12 style): the device compiler and the kernels' flags, -fsyntax-only (no TRISC define:
Thread::None). No card, no simulator.

  must_not_compile_sfpu_special.cpp   one refused vec_ call per CASE -> the contract's sentence; CASE=0 compiles in
                                      both Dest modes (the triangle solve only in a 32-bit Dest)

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

# ---- sentences (contract_special.md; the OP-VEC-* ones are CONTRACT.md's) -----------------------------------------

TYPECAST_TO = (
    "vec_typecast takes .to = Float16_b, Float32, Int32, UInt32 or UInt16, a format it has a conversion to from the "
    "tensor's format"
)
RAND_SCALARS = "vec_rand takes seed, from and scale as std::uint32_t bit patterns or llk::ct values"
REDUCE_MODS = "vec_reduce takes .reduce_kind (Sum, Max, Min) and .reduce_dim (Row, Col) on one 32x32 tile"
TRIANGLE = (
    "vec_triangle_solve takes L as one 32x32 tile in L1 in Float32 or Float16_b, and rhs and x as different 32x32 "
    "Dest tiles in Float32 with a 32-bit Dest"
)
VEC_FORMATS = (
    "the SFPU functions (the vec_ calls) take a Dest tensor in Float16_b, or in Float32 with a 32-bit Dest, "
    "or in an integer format the function has a body for"
)
VEC_MODIFIERS = (
    "the SFPU functions (the vec_ calls) are driven from the math or the pack thread"
)
VEC_STORAGE = "the SFPU functions (the vec_ calls) take a Dest tensor and write it"

# ---- must-not-compile: CASE -> (op, defines, sentence) ------------------------------------------------------------

D32 = ["LLK2_DEST_FP32=1"]
MUST_NOT_COMPILE = {
    1: ("OP-SFPU-TYPECAST", [], TYPECAST_TO),
    2: ("OP-SFPU-TYPECAST", D32, TYPECAST_TO),
    3: ("OP-SFPU-TYPECAST", [], TYPECAST_TO),
    4: ("OP-VEC-CORE", [], VEC_MODIFIERS),
    5: ("OP-SFPU-RAND", [], RAND_SCALARS),
    6: ("OP-VEC-FORMATS", [], VEC_FORMATS),
    7: ("OP-SFPU-RAND", [], VEC_MODIFIERS),
    8: ("OP-SFPU-REDUCE", [], REDUCE_MODS),
    9: ("OP-SFPU-REDUCE", [], REDUCE_MODS),
    10: ("OP-SFPU-REDUCE", [], VEC_STORAGE),
    11: ("OP-SFPU-TRIANGLE-SOLVE", [], TRIANGLE),
    12: ("OP-SFPU-TRIANGLE-SOLVE", D32, TRIANGLE),
    13: ("OP-SFPU-TRIANGLE-SOLVE", D32, TRIANGLE),
    14: ("OP-SFPU-TRIANGLE-SOLVE", D32, TRIANGLE),
    15: ("OP-VEC-CORE", [], VEC_MODIFIERS),
}
MNC_HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)
SOURCE = "must_not_compile_sfpu_special.cpp"


@needs_compiler
@needs(*MNC_HEADERS)
@pytest.mark.parametrize("dest_fp32", DEST)
def test_must_not_compile_sfpu_special_positive_control(dest_fp32):
    assert_builds(build(SOURCE, "CASE=0", f"LLK2_DEST_FP32={dest_fp32}"))


@pytest.mark.negative_control
@needs_compiler
@needs(*MNC_HEADERS)
@pytest.mark.parametrize(
    "case",
    sorted(MUST_NOT_COMPILE),
    ids=[f"{MUST_NOT_COMPILE[c][0]}-case{c}" for c in sorted(MUST_NOT_COMPILE)],
)
def test_must_not_compile_sfpu_special(case):
    _, defines, sentence = MUST_NOT_COMPILE[case]
    if not any(d.startswith("LLK2_DEST_FP32") for d in defines):
        defines = [*defines, "LLK2_DEST_FP32=0"]
    assert_refused(build(SOURCE, f"CASE={case}", *defines), sentence)
