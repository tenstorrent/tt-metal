# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
LLK 2.0 Dest views (llk-regen extension llk2.ext.dest_views,
``llk2/inc/common/tensor/tensor.h``: ``tile``, ``tiles``, and ``narrow`` /
``rows`` / ``cols`` / ``row`` of Dest tensors).

What holds at compile time is static_asserts in
``llk2/tests/host/dest_views_test.cpp``; main() checks that a run-time first
tile past the tensor reaches LLK_ASSERT. This driver builds and runs it with the
host compiler (C++20), builds it for the device with the sfpi compiler and the
kernels' flags, and builds each ``-DEXPECT_FAIL=<n>`` case, checking that the
compiler refuses it with the message that says why.

Compile-only on the device side: no card, no simulator.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

_TT_LLK = Path(__file__).resolve().parents[3]
_HOST_TESTS = _TT_LLK / "llk2/tests/host"
_SOURCE = _HOST_TESTS / "dest_views_test.cpp"
_INCLUDES = [
    f"-I{_HOST_TESTS / 'stubs'}",  # llk_assert.h: counts failed LLK_ASSERTs
    f"-I{_TT_LLK / 'llk2/inc/common'}",
    f"-I{_TT_LLK.parent / 'hw/inc/internal/tt-1xx/blackhole'}",  # tensix_types.h: DataFormat
]
_FLAGS = ["-Wall", "-Wextra", "-Werror", "-DTENSIX_FIRMWARE"]
_HOST_FLAGS = ["-std=c++20"]
# What the harness and tt-metal's JIT compile kernels with (helpers/test_config.py, jit_build/build.cpp).
_DEVICE_FLAGS = [
    "-std=c++17",
    "-mcpu=tt-bh-tensix",
    "-ftt-nttp",
    "-ftt-constinit",
    "-ftt-consteval",
    "-ftt-no-dyninit",
    "-fno-exceptions",
    "-fno-rtti",
    "-fno-use-cxa-atexit",
]
_DEVICE_COMPILER = _TT_LLK / "tests/sfpi/compiler/bin/riscv-tt-elf-g++"
_HOST_COMPILER = shutil.which("g++")

# EXPECT_FAIL case -> a piece of the diagnostic that shows it failed for the right reason.
_MUST_NOT_COMPILE = {
    1: "Not ported: a window of a Dest tensor",
    2: "tiles<N>: N is from 1 to the tensor's tile count",
    3: "tiles<N, I0>(t): I0 + N is past the tensor's last tile",
    4: "tiles<N>(t, i) is a run of tiles of a Dest tensor",
    5: "Not ported: a run-time number of tile columns of several tile rows",
    6: "Not ported: several tile rows (the tiles it holds",
    7: "one run-time size per tensor",
    8: "Not ported: a view across the other dim",
    9: "narrow_up_to: the length's bound is from 1 to the tensor's size along the dim",
    10: "a view of a tensor with a run-time size: not ported",
}


def _host_has_cpp20():
    if _HOST_COMPILER is None:
        return False
    probe = subprocess.run(
        [_HOST_COMPILER, "-std=c++20", "-fsyntax-only", "-x", "c++", "-"],
        input="struct S { int v; }; template <S s> struct T {}; T<S {1}> t;",
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


needs_host_compiler = pytest.mark.skipif(
    not _host_has_cpp20(), reason="no host g++ with C++20 class-type template arguments"
)
needs_device_compiler = pytest.mark.skipif(
    not _DEVICE_COMPILER.exists(), reason="no sfpi compiler"
)


# Every command this file runs, built once from the constants above. A test picks one by its parameter and passes it
# to subprocess.run as it is; outputs get a fixed name and land in the test's tmp_path through cwd.
_HOST_BUILD = {
    opt: [
        str(_HOST_COMPILER),
        *_FLAGS,
        *_INCLUDES,
        *_HOST_FLAGS,
        opt,
        "-o",
        "dest_views_test",
        str(_SOURCE),
    ]
    for opt in ("-O0", "-O2")
}
_DEVICE_BUILD = {
    opt: [
        str(_DEVICE_COMPILER),
        *_FLAGS,
        *_INCLUDES,
        *_DEVICE_FLAGS,
        opt,
        "-c",
        "-o",
        "dest_views_test.o",
        str(_SOURCE),
    ]
    for opt in ("-O0", "-O3")
}
_HOST_REFUSE = {
    case: [
        str(_HOST_COMPILER),
        *_FLAGS,
        *_INCLUDES,
        *_HOST_FLAGS,
        "-fsyntax-only",
        f"-DEXPECT_FAIL={case}",
        str(_SOURCE),
    ]
    for case in _MUST_NOT_COMPILE
}
_DEVICE_REFUSE = {
    case: [
        str(_DEVICE_COMPILER),
        *_FLAGS,
        *_INCLUDES,
        *_DEVICE_FLAGS,
        "-fsyntax-only",
        f"-DEXPECT_FAIL={case}",
        str(_SOURCE),
    ]
    for case in _MUST_NOT_COMPILE
}


@needs_host_compiler
@pytest.mark.parametrize("opt", sorted(_HOST_BUILD))
def test_dest_views_on_host(tmp_path, opt):
    built = subprocess.run(
        _HOST_BUILD[opt], cwd=tmp_path, capture_output=True, text=True
    )
    assert built.returncode == 0, built.stderr
    assert subprocess.run(["./dest_views_test"], cwd=tmp_path).returncode == 0


@needs_device_compiler
@pytest.mark.parametrize("opt", sorted(_DEVICE_BUILD))
def test_dest_views_on_device_compiler(tmp_path, opt):
    built = subprocess.run(
        _DEVICE_BUILD[opt], cwd=tmp_path, capture_output=True, text=True
    )
    assert built.returncode == 0, built.stderr


def _assert_refused(built, case):
    assert built.returncode != 0, f"EXPECT_FAIL={case} compiled"
    assert _MUST_NOT_COMPILE[case] in built.stderr, built.stderr


@needs_host_compiler
@pytest.mark.parametrize("case", sorted(_MUST_NOT_COMPILE))
def test_dest_views_refuse_on_host(case):
    built = subprocess.run(_HOST_REFUSE[case], capture_output=True, text=True)
    _assert_refused(built, case)


@needs_device_compiler
@pytest.mark.parametrize("case", sorted(_MUST_NOT_COMPILE))
def test_dest_views_refuse_on_device_compiler(case):
    built = subprocess.run(_DEVICE_REFUSE[case], capture_output=True, text=True)
    _assert_refused(built, case)
