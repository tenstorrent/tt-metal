# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only must-not-compile tests for the topk vec_ functions (CONTRACT.md OP-SFPU-TOPK-*, D-12 style): the
device compiler and the kernels' flags, -fsyntax-only (no TRISC define: Thread::None). No card, no simulator.

  must_not_compile_topk.cpp   one refused topk vec_ call per CASE -> the contract's sentence; CASE=0 compiles in
                              both Dest modes (bitonic family in a 16-bit Dest, TopK-XL family in a 32-bit Dest)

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

# ---- sentences (contract_topk.md; the OP-VEC-* ones are CONTRACT.md's) ---------------------------------------------

ORDER = "vec_topk_local_sort, vec_topk_merge and vec_topk_rebuild take .topk_order = TopkOrder::Descending"
BITONIC_OPERANDS = "vec_topk_local_sort, vec_topk_merge and vec_topk_rebuild take values [32, 64] and UInt16 indices [32, 64] in Dest"
XL_K = "vec_topk_add_lsb_indices, vec_topk_separate_indices and vec_topk_mark_neginf_indices take .topk_k = 512, 1024 or 2048"
XL_SHAPE = (
    "vec_topk_add_lsb_indices, vec_topk_separate_indices and vec_topk_mark_neginf_indices take Dest tensors of "
    "[32, 32] (K = 512, 1024) or [32, 64] (K = 2048)"
)
CHUNK_ID = "vec_topk_add_lsb_indices takes a chunk id below 32"
CHUNK_BASE = "vec_topk_separate_indices takes chunk_base as a std::uint32_t"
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
    1: ("OP-SFPU-TOPK-LOCAL-SORT", [], ORDER),
    2: ("OP-SFPU-TOPK-MERGE", [], ORDER),
    3: ("OP-SFPU-TOPK-REBUILD", [], BITONIC_OPERANDS),
    4: ("OP-SFPU-TOPK-LOCAL-SORT", [], BITONIC_OPERANDS),
    5: ("OP-VEC-FORMATS", D32, VEC_FORMATS),
    6: ("OP-SFPU-TOPK-MERGE", [], VEC_MODIFIERS),
    7: ("OP-SFPU-TOPK-CANONICALIZE-NEGZERO-VALUES", [], VEC_MODIFIERS),
    8: ("OP-VEC-CORE", [], VEC_MODIFIERS),
    9: ("OP-SFPU-TOPK-ADD-LSB-INDICES", D32, XL_K),
    10: ("OP-SFPU-TOPK-ADD-LSB-INDICES", D32, XL_K),
    11: ("OP-SFPU-TOPK-ADD-LSB-INDICES", D32, CHUNK_ID),
    12: ("OP-SFPU-TOPK-SEPARATE-INDICES", D32, XL_SHAPE),
    13: ("OP-VEC-FORMATS", [], VEC_FORMATS),
    14: ("OP-SFPU-TOPK-MARK-NEGINF-INDICES", D32, VEC_MODIFIERS),
    15: ("OP-SFPU-TOPK-LOCAL-SORT", [], VEC_STORAGE),
    16: ("OP-SFPU-TOPK-SEPARATE-INDICES", D32, CHUNK_BASE),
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
def test_must_not_compile_topk_positive_control(dest_fp32):
    assert_builds(
        build("must_not_compile_topk.cpp", "CASE=0", f"LLK2_DEST_FP32={dest_fp32}")
    )


@pytest.mark.negative_control
@needs_compiler
@needs(*MNC_HEADERS)
@pytest.mark.parametrize(
    "case",
    sorted(MUST_NOT_COMPILE),
    ids=[f"{MUST_NOT_COMPILE[c][0]}-case{c}" for c in sorted(MUST_NOT_COMPILE)],
)
def test_must_not_compile_topk(case):
    _, defines, sentence = MUST_NOT_COMPILE[case]
    if not any(d.startswith("LLK2_DEST_FP32") for d in defines):
        defines = [*defines, "LLK2_DEST_FP32=0"]
    assert_refused(
        build("must_not_compile_topk.cpp", f"CASE={case}", *defines), sentence
    )
