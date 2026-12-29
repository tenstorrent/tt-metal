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

import re

from loadmacro_build import build_and_grep_loadmacro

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
    build_and_grep_loadmacro(
        NODE_IDS,
        {source: 2 for source in _SOURCES},
        "*/elf/sfpu.elf",
        _SEQ1_MACRO,
        tmp_path,
    )
