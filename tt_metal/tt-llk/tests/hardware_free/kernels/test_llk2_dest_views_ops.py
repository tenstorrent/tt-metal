# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
What the LLK 2.0 Compute API makes of Dest views (llk-regen extensions
llk2.ext.dest_views and llk2.ext.dest_views_rt): the type ``rejoin(t, parts...)``
returns (``compute_api/sync.h``: t, with its address and release, owned as the
last part; parts on two threads refused), and the result types of ops on Dest
views with a run-time length.

The checks are static_asserts in ``llk2/tests/host/dest_views_ops_test.cpp``:
building it is the test. Device compiler, the kernels' flags and include roots,
``-fsyntax-only``: no card, no simulator. Each ``-DEXPECT_FAIL=<n>`` case must be
refused with the message that says why.
"""

import subprocess
from pathlib import Path

import pytest

_TT_LLK = Path(__file__).resolve().parents[3]
_LLK2 = _TT_LLK / "llk2"
_TESTS = _TT_LLK / "tests"
_SOURCE = _LLK2 / "tests/host/dest_views_ops_test.cpp"
_BH = _TT_LLK / "tt_llk_blackhole"
_METAL = _TT_LLK.parent
# The roots the tt-llk harness compiles LLK 2.0 kernels with (helpers/test_config.py, include_dirs()), with tt-llk's
# own llk_assert.h (not the host stub: llk-lib's headers read its globals).
_INCLUDES = [
    f"-I{p}"
    for p in (
        _LLK2 / "inc/common",
        _LLK2 / "inc/blackhole",
        _TESTS / "sfpi/include",
        _BH / "llk_lib",
        _BH / "llk_lib/hal",
        _BH / "common/inc",
        _BH / "common/inc/sfpu",
        _TT_LLK / "common",
        _TT_LLK / "tools/include",
        _METAL / "hw/inc",
        _TESTS / "firmware/riscv/common",
        _TESTS / "helpers/include",
        _METAL / "hostdevcommon/api",
        _METAL / "hw/inc/internal/tt-1xx/blackhole",
        _METAL / "hw/ckernels/blackhole/metal/llk_api",
    )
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
    "-Werror",
    "-Wunused-parameter",
    "-DTENSIX_FIRMWARE",
    "-DARCH_BLACKHOLE",
    "-DLLK2_MATH_FIDELITY=0",
]
_DEVICE_COMPILER = _TESTS / "sfpi/compiler/bin/riscv-tt-elf-g++"

needs_device_compiler = pytest.mark.skipif(
    not _DEVICE_COMPILER.exists(), reason="no sfpi compiler"
)

# EXPECT_FAIL case -> a piece of the diagnostic that shows it failed for the right reason.
_MUST_NOT_COMPILE = {
    1: "rejoin: every part is written on one thread",  # acc math's, part pack's
    2: "rejoin: every part is written on one thread",  # parts on math and on pack
    3: "rejoin: the last part is one an op wrote",
    4: "rejoin(t, parts...): name at least the last part an op wrote",
    5: "rejoin joins the views of a Dest tensor",
    6: "an op of a compile-time size writes a Dest tensor of that size",
}


def _command(dest_fp32, case=None):
    return [
        str(_DEVICE_COMPILER),
        *_FLAGS,
        f"-DLLK2_DEST_FP32={dest_fp32}",
        *([f"-DEXPECT_FAIL={case}"] if case is not None else []),
        *_INCLUDES,
        "-fsyntax-only",
        str(_SOURCE),
    ]


@needs_device_compiler
@pytest.mark.parametrize("dest_fp32", [0, 1])
def test_dest_views_ops_types(dest_fp32):
    built = subprocess.run(_command(dest_fp32), capture_output=True, text=True)
    assert built.returncode == 0, built.stderr


@needs_device_compiler
@pytest.mark.parametrize("case", sorted(_MUST_NOT_COMPILE))
def test_dest_views_ops_refuse(case):
    built = subprocess.run(_command(0, case), capture_output=True, text=True)
    assert built.returncode != 0, f"EXPECT_FAIL={case} compiled"
    assert _MUST_NOT_COMPILE[case] in built.stderr, built.stderr
