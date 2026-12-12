# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Compile-only build of the Quasar SrcS float add tests with SFPLOADMACRO enabled.

The Quasar ttsim jobs run with ``TT_METAL_DISABLE_SFPLOADMACRO=1``, which defines ``DISABLE_SFPLOADMACRO``
and removes the ``SfpuImpl::LoadMacro`` add from ``ckernel_sfpu_add.h``. No other job builds that block, so
this test builds the SrcS add tests the way the macro path ships and checks that the SFPU thread ELF holds
the add's SFPLOADMACRO on sequence 1 (sequence 0 is also used by the exp macro, sequence 1 only by the add).
It builds only; nothing runs.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

from helpers.test_config import TestConfig

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_OBJDUMP = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-objdump"
# The parallel matmul test also takes the face transpose axis; No keeps this build on the plain matmul unpack.
_DIMS = (
    "add_input_dimensions:[32, 32]-input_A_dimensions:[32, 32]-input_B_dimensions:[32, 32]"
    "-unpack_transpose_faces:No"
)

# One 16-bit and one Float32 variant of each SrcS add test, so both layouts of the macro add are built.
NODE_IDS = [
    "quasar/test_sfpu_add_parallel_matmul_quasar.py::test_sfpu_add_parallel_matmul_quasar"
    f"[formats:Float16_b->Float16_b-dest_acc:No-dest_sync:Half-{_DIMS}]",
    "quasar/test_sfpu_add_parallel_matmul_quasar.py::test_sfpu_add_parallel_matmul_quasar"
    f"[formats:Float32->Float32-dest_acc:Yes-dest_sync:Half-{_DIMS}]",
    "quasar/test_isolate_sfpu_add_quasar.py::test_isolate_sfpu_add_quasar"
    "[formats:Float16_b->Float16_b-dest_acc:No-input_dimensions:[32, 32]]",
    "quasar/test_isolate_sfpu_add_quasar.py::test_isolate_sfpu_add_quasar"
    "[formats:Float32->Float32-dest_acc:Yes-input_dimensions:[32, 32]]",
]
_SOURCES = (
    "sfpu_add_parallel_matmul_quasar_test.cpp",
    "isolate_sfpu_add_quasar_test.cpp",
)
_SEQ1_MACRO = re.compile(r"\bsfploadmacro\s+1,")


def test_srcs_add_builds_with_sfploadmacro(tmp_path):
    """The SrcS add tests build without DISABLE_SFPLOADMACRO and their SFPU ELFs carry the macro add."""
    python_tests = TestConfig.LLK_ROOT / "tests" / "python_tests"
    env = dict(os.environ, CHIP_ARCH="quasar", RUNNER_TEMP=str(tmp_path))
    # The point is the build without the define; also an ordinary --compile-producer session in a private
    # build tree, not another hardware-free session.
    for name in (
        "TT_METAL_DISABLE_SFPLOADMACRO",
        "LLK_HARDWARE_FREE",
        "LLK_HARDWARE_FREE_RUN_ID",
    ):
        env.pop(name, None)
    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *NODE_IDS,
            "--compile-producer",
            "-p",
            "no:cacheprovider",
            "-q",
        ],
        cwd=python_tests,
        env=env,
        capture_output=True,
        text=True,
    )
    # pytest exit 4 = usage error, 5 = nothing collected: a node id no longer exists.
    assert build.returncode not in (4, 5), (
        f"stale node id in NODE_IDS; update it to the test's current parametrisation:\n"
        f"{build.stdout[-2000:]}\n{build.stderr[-1000:]}"
    )
    assert (
        build.returncode == 0
    ), f"the SrcS add tests do not build without DISABLE_SFPLOADMACRO:\n{build.stdout[-4000:]}\n{build.stderr[-2000:]}"

    for source in _SOURCES:
        elfs = sorted(
            (tmp_path / "tt-llk-build" / "sources" / "quasar" / source).glob(
                "*/elf/sfpu.elf"
            )
        )
        assert (
            len(elfs) == 2
        ), f"{source}: expected the 16-bit and Float32 ELFs, found {[str(e) for e in elfs]}"
        for elf in elfs:
            disassembly = subprocess.run(
                [str(_OBJDUMP), "-d", str(elf)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            assert _SEQ1_MACRO.search(disassembly), (
                f"{elf}: no SFPLOADMACRO on sequence 1; the macro add is not in the build, so this test "
                "is not covering it"
            )
