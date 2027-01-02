# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only LLK 2.0 tests (CONTRACT.md D-12): compile-time checks built with the device compiler and the kernels'
flags, -fsyntax-only (no TRISC define: Thread::None). No card, no simulator.

  driver_selfcheck.cpp   the driver itself: compiles; EXPECT_FAIL=1 must fail with its sentence (runnable now)
  settings_test.cpp      OP-INFRA-SETTINGS: defines read; invalid values refused with the contract's sentences
  tensor_test.cpp        OP-INFRA-TENSOR normative numbers
  accepts_test.cpp       every op's accepts: which part refuses (both Dest modes); EXPECT_FAIL=1 negative control
  resolver_test.cpp      R#formats, R-025 walks, plan fields (both Dest modes); EXPECT_FAIL=2 negative control
  kernel_args_test.cpp   OP-KERNEL-ARGS (LLK2_CB_FORMAT); EXPECT_FAIL=3 negative control
  must_not_compile.cpp   one refused Compute API call per CASE -> the contract's sentence; CASE=0 compiles

Everything but driver_selfcheck is skipped until the LLK 2.0 headers it includes exist.
"""

from __future__ import annotations

import subprocess

import pytest
from llk2_paths import (
    DEVICE_CXX,
    DEVICE_FLAGS,
    LLK2_ROOT,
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

# ---- the driver itself (runnable without LLK 2.0) ---------------------------------------------------------------


@needs_compiler
def test_driver_selfcheck_builds():
    assert_builds(build("driver_selfcheck.cpp"))


@pytest.mark.negative_control
@needs_compiler
def test_driver_selfcheck_negctl_must_fail():
    assert_refused(
        build("driver_selfcheck.cpp", "EXPECT_FAIL=1"),
        "driver self-check: this sentence must appear in the compiler output",
    )


# ---- OP-INFRA-SETTINGS ------------------------------------------------------------------------------------------

SETTINGS_OK = [
    ([], []),
    (["LLK2_DEST_FP32=1"], ["EXPECT_DEST_FP32=1"]),
    (["LLK2_MATH_FIDELITY=4"], ["EXPECT_FIDELITY=4"]),
    (
        ["LLK2_MATH_FIDELITY=2", "LLK2_DEST_SECTIONS=1"],
        ["EXPECT_FIDELITY=2", "EXPECT_SECTIONS=1"],
    ),
]
SETTINGS_REFUSED = [
    ("LLK2_DEST_FP32=2", "LLK2_DEST_FP32 is 0 or 1"),
    (
        "LLK2_MATH_FIDELITY=1",
        "LLK2_MATH_FIDELITY is 0 (LoFi), 2, 3 or 4 (HiFi2, HiFi3, HiFi4)",
    ),
    (
        "LLK2_MATH_FIDELITY=5",
        "LLK2_MATH_FIDELITY is 0 (LoFi), 2, 3 or 4 (HiFi2, HiFi3, HiFi4)",
    ),
    ("LLK2_DEST_SECTIONS=3", "LLK2_DEST_SECTIONS is 1 or 2"),
]


@needs_compiler
@needs("kernel_settings.h", "wrapper/wrapper.h")
@pytest.mark.parametrize(
    "defines,expect", SETTINGS_OK, ids=["default", "dest32", "hifi4", "hifi2_1section"]
)
def test_settings(defines, expect):
    assert_builds(build("settings_test.cpp", *defines, *expect))


@pytest.mark.negative_control
@needs_compiler
@needs("kernel_settings.h", "wrapper/wrapper.h")
@pytest.mark.parametrize(
    "define,sentence",
    SETTINGS_REFUSED,
    ids=[d.replace("=", "_") for d, _ in SETTINGS_REFUSED],
)
def test_settings_refused(define, sentence):
    assert_refused(build("settings_test.cpp", define), sentence)


# ---- OP-INFRA-TENSOR --------------------------------------------------------------------------------------------


@needs_compiler
@needs("tensor/tensor.h")
def test_tensor():
    assert_builds(build("tensor_test.cpp"))


# ---- OP-INFRA-RESOLVER + every op's accepts ---------------------------------------------------------------------

OP_HEADERS = tuple(
    f"compute_api/{h}.h"
    for h in ("copy", "eltwise_binary", "matmul", "pack", "reduce", "vec")
) + ("resolver/read_value.h",)


@needs_compiler
@needs(*OP_HEADERS)
@pytest.mark.parametrize("dest_fp32", DEST)
def test_accepts(dest_fp32):
    assert_builds(
        build("accepts_test.cpp", f"LLK2_DEST_FP32={dest_fp32}", "LLK2_MATH_FIDELITY=0")
    )


@pytest.mark.negative_control
@needs_compiler
@needs(*OP_HEADERS)
def test_accepts_negctl_wrong_part():
    assert_refused(
        build(
            "accepts_test.cpp",
            "LLK2_DEST_FP32=0",
            "LLK2_MATH_FIDELITY=0",
            "EXPECT_FAIL=1",
        ),
        "refused first by layout: matmul_op(a24, t11)",
    )


@needs_compiler
@needs(*OP_HEADERS)
@pytest.mark.parametrize("dest_fp32", DEST)
def test_resolver(dest_fp32):
    assert_builds(
        build(
            "resolver_test.cpp", f"LLK2_DEST_FP32={dest_fp32}", "LLK2_MATH_FIDELITY=4"
        )
    )


@pytest.mark.negative_control
@needs_compiler
@needs(*OP_HEADERS)
def test_resolver_negctl_wrong_walk():
    assert_refused(
        build("resolver_test.cpp", "LLK2_DEST_FP32=0", "EXPECT_FAIL=2"),
        "resolver_test negative control: this must not compile",
    )


# ---- OP-KERNEL-ARGS ---------------------------------------------------------------------------------------------

KERNEL_ARGS_H = LLK2_ROOT / "kernels" / "kernel_args.h"
needs_kernel_args = pytest.mark.skipif(
    not KERNEL_ARGS_H.is_file() or not llk2_header_present("tensor/tensor.h"),
    reason="kernels/kernel_args.h not present yet",
)


@needs_compiler
@needs_kernel_args
def test_kernel_args():
    assert_builds(build("kernel_args_test.cpp"))


@pytest.mark.negative_control
@needs_compiler
@needs_kernel_args
def test_kernel_args_negctl():
    assert_refused(
        build("kernel_args_test.cpp", "EXPECT_FAIL=3"),
        "kernel_args negative control: this must not compile",
    )


def test_kernel_args_compute_api_names_no_tt_metal():
    """OP-KERNEL-ARGS / R-006: the Compute API never calls get_named_compile_time_arg_val (only kernels do)."""
    inc = LLK2_ROOT / "inc"
    if not inc.is_dir():
        pytest.skip("llk2/inc not present yet")
    hits = [
        str(p)
        for p in inc.rglob("*.h")
        if "get_named_compile_time_arg_val" in p.read_text(errors="ignore")
    ]
    assert not hits, hits


# ---- must-not-compile: CASE -> (op, defines, sentence) ------------------------------------------------------------

MUST_NOT_COMPILE = {
    1: (
        "OP-INFRA-TENSOR",
        [],
        "the tensor is not a whole number of tiles: pad it first",
    ),
    2: ("OP-INFRA-TENSOR", [], "views are of L1 tensors"),
    3: ("OP-SYNC", [], "complete names the thread that waits"),
    4: (
        "OP-SYNC",
        [],
        "this hand-off has no semaphore yet: only math -> pack and pack -> math",
    ),
    5: ("OP-DEST-RING", [], "a Dest ring holds Dest tensors: use a dst_spec"),
    6: (
        "OP-DEST-RING",
        [],
        "the Dest tensor's format must be one of the kernel's Dest mode (LLK2_DEST_FP32)",
    ),
    7: ("OP-DEST-RING", [], "the tensor does not fit one Dest section"),
    8: (
        "OP-DATAFLOW",
        [],
        "wait_front<S>(buffer): S marks a run-time size: pass the count, wait_front<S>(buffer, count)",
    ),
    9: (
        "OP-READ-VALUE",
        [],
        "read_value reads an L1 tensor at a buffer's front (from wait_front or a peek)",
    ),
    10: (
        "OP-READ-VALUE",
        [],
        "read_value<T>: T is an unsigned integer of 1, 2 or 4 bytes",
    ),
    11: ("OP-PACK", [], "pack reads Dest and writes L1"),
    12: (
        "OP-PACK-UNTILIZE",
        [],
        "pack .untilize = true writes a row-major dst (l1_row_major_spec), a tiled dst takes .untilize = false",
    ),
    13: ("OP-PACK-UNTILIZE", [], "pack untilize does not add into L1 (not ported)"),
    14: (
        "OP-PACK",
        [],
        "pack adds into L1 (l1_acc On or Runtime, or sum_tiles) only in Float32, Float16_b or Float16",
    ),
    15: (
        "OP-COPY",
        [],
        "copy takes a contiguous tensor. Not ported: a window of a wider tensor",
    ),
    16: (
        "OP-COPY",
        [],
        "copy takes a format the unpacker can write to Src or Dest: a float format, or Int32 / UInt32 with a 32-bit Dest, or UInt16 with a 16-bit Dest",
    ),
    17: ("OP-COPY", [], "acc must have src's shape and the format copy writes to Dest"),
    18: (
        "OP-UNPACK-TILIZE",
        [],
        "copy of a row-major src does not transpose (not ported)",
    ),
    19: (
        "OP-COPY-BCAST",
        [],
        "copy with Broadcast::Row takes src one tile row of acc's width, with Broadcast::Col one tile column of acc's height, with Broadcast::Scalar one tile",
    ),
    20: ("OP-COPY-BCAST", [], "copy broadcasts or transposes, not both (not ported)"),
    21: (
        "OP-MATH-ELTWISE-BINARY",
        [],
        "add, sub and mul take float formats the unpacker can write to Src, with the same exponent width. Not ported: integer formats",
    ),
    22: (
        "OP-MATH-ELTWISE-BINARY",
        [],
        ".accumulate is mul's. Not ported: .accumulate for add and sub",
    ),
    23: (
        "OP-MATH-ELTWISE-BINARY",
        [],
        "in1 has in0's shape, or with Broadcast::Row one tile row of in0's width",
    ),
    24: (
        "OP-MATH-ELTWISE-BINARY-DEST-REUSE",
        [],
        "a Dest operand takes no broadcast and no .accumulate",
    ),
    25: ("OP-MATH-REDUCE", [], "reduce's scaler is one tile"),
    26: (
        "OP-MATH-REDUCE",
        [],
        "reduce reduces rows, to their max or their sum. Not ported: column and scalar reduce",
    ),
    27: (
        "OP-MATH-MATMUL",
        [],
        "matmul takes in0 [M, K] and in1 [K, N]: in0's tile columns are in1's tile rows",
    ),
    28: (
        "OP-MATH-MATMUL",
        [],
        "matmul adds into acc. Not ported: .accumulate = false, a matmul that overwrites acc",
    ),
    29: (
        "OP-VEC-CORE",
        [],
        "the SFPU functions (the vec_ calls) take a Dest tensor and write it",
    ),
    30: (
        "OP-VEC-CORE",
        [],
        "the SFPU functions (the vec_ calls) are driven from the math or the pack thread",
    ),
    31: (
        "OP-VEC-BINARY-CORE",
        [],
        "a two-operand vec_ call takes other of acc's shape and format, in Dest",
    ),
    32: (
        "OP-VEC-TERNARY-CORE",
        [],
        "a three-operand vec_ call takes its other operands of acc's shape and format, in Dest",
    ),
    33: (
        "OP-VEC-FORMATS",
        ["LLK2_DEST_FP32=1"],
        "the SFPU functions (the vec_ calls) take a Dest tensor in Float16_b, or in Float32 with a 32-bit Dest, or in an integer format the function has a body for",
    ),
    34: ("OP-DATAFLOW", [], "wait_front(buffer, count): the count is an integer"),
}
MNC_HEADERS = OP_HEADERS + (
    "compute_api/dataflow.h",
    "compute_api/dest.h",
    "compute_api/sync.h",
)


@needs_compiler
@needs(*MNC_HEADERS)
def test_must_not_compile_positive_control():
    assert_builds(build("must_not_compile.cpp", "CASE=0", "LLK2_DEST_FP32=0"))


@pytest.mark.negative_control
@needs_compiler
@needs(*MNC_HEADERS)
@pytest.mark.parametrize(
    "case",
    sorted(MUST_NOT_COMPILE),
    ids=[f"{MUST_NOT_COMPILE[c][0]}-case{c}" for c in sorted(MUST_NOT_COMPILE)],
)
def test_must_not_compile(case):
    _, defines, sentence = MUST_NOT_COMPILE[case]
    if not any(d.startswith("LLK2_DEST_FP32") for d in defines):
        defines = [*defines, "LLK2_DEST_FP32=0"]
    assert_refused(build("must_not_compile.cpp", f"CASE={case}", *defines), sentence)
