# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Compile-only build of Quasar SFPU typecast tests with SFPLOADMACRO enabled.

The Quasar ttsim jobs run with ``TT_METAL_DISABLE_SFPLOADMACRO=1``, which defines ``DISABLE_SFPLOADMACRO``
and compiles out ``_init_typecast_loadmacro_`` / ``_calculate_typecast_loadmacro_`` in
``ckernel_sfpu_typecast.h``. This hardware-free test builds Pipe1Cycle and Pipe2Cycle pairs (for both
16-bit and 32-bit Dest) without ``DISABLE_SFPLOADMACRO`` and verifies that every math thread ELF (where
``eltwise_unary_sfpu_quasar_test.cpp`` runs the SFPU kernel) carries ``SFPLOADMACRO`` on sequence 0.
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

# One Pipe1Cycle and one Pipe2Cycle pair in both 16-bit and 32-bit Dest.
NODE_IDS = [
    # Pipe1Cycle, 16-bit Dest
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:Float16_b->Int8-dest_acc:No-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe1Cycle, 32-bit Dest
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:UInt16->UInt8-dest_acc:Yes-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe2Cycle, 16-bit Dest
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:Int16->UInt8-dest_acc:No-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe2Cycle, 32-bit Dest
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_int32_quasar"
    "[formats:Float16_b->Int32-dest_sync:Half-input_dimensions:[32, 32]]",
]
_SOURCE = "eltwise_unary_sfpu_quasar_test.cpp"
_SEQ0_MACRO = re.compile(r"\bsfploadmacro\s+0,")


def test_typecast_builds_with_sfploadmacro(tmp_path):
    """Typecast tests build without DISABLE_SFPLOADMACRO and their math ELFs carry SFPLOADMACRO seq 0."""
    python_tests = TestConfig.LLK_ROOT / "tests" / "python_tests"
    env = dict(os.environ, CHIP_ARCH="quasar", RUNNER_TEMP=str(tmp_path))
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
    assert build.returncode == 0, (
        f"the typecast tests do not build without DISABLE_SFPLOADMACRO:\n"
        f"{build.stdout[-4000:]}\n{build.stderr[-2000:]}"
    )

    elfs = sorted(
        (tmp_path / "tt-llk-build" / "sources" / "quasar" / _SOURCE).glob(
            "*/elf/math.elf"
        )
    )
    assert len(elfs) == len(
        NODE_IDS
    ), f"{_SOURCE}: expected {len(NODE_IDS)} ELFs, found {[str(e) for e in elfs]}"
    for elf in elfs:
        disassembly = subprocess.run(
            [str(_OBJDUMP), "-d", str(elf)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert _SEQ0_MACRO.search(
            disassembly
        ), f"{elf}: no SFPLOADMACRO on sequence 0; the macro typecast path is not in the build"
