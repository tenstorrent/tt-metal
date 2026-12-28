# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Compile-only build of Quasar SFPU typecast tests with SFPLOADMACRO enabled.

The Quasar ttsim jobs run with ``TT_METAL_DISABLE_SFPLOADMACRO=1``, which defines ``DISABLE_SFPLOADMACRO``
and compiles out ``_init_typecast_loadmacro_`` / ``_calculate_typecast_loadmacro_`` in
``ckernel_sfpu_typecast.h``. This hardware-free test builds one pair per
``(kind, has_simple, has_round, thread_simple)`` combination across 16-bit and 32-bit Dest without
``DISABLE_SFPLOADMACRO`` and verifies that every math thread ELF carries ``SFPLOADMACRO`` on sequence 0.
It builds only; nothing runs.
"""

import re

from loadmacro_build import build_and_grep_loadmacro

# One node per (kind, has_simple, has_round, thread_simple) schedule combination, plus Int32ToInt8 /
# Int32ToUInt8 round captures and both 16-bit and 32-bit Dest modes.
NODE_IDS = [
    # Pipe1Cycle, !has_simple && !has_round (Load -> Store, 16-bit Dest; Float16_b->Float32 skips SFPU as a no-op)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:UInt8->UInt16-dest_acc:No-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe1Cycle, has_simple && !has_round (CastSm32ToFp32, 32-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:UInt16->Float32-dest_acc:Yes-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe1Cycle, !has_simple && has_round (Fp32ToInt8, 16-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:Float16_b->Int8-dest_acc:No-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe1Cycle, !has_simple && has_round (Int32ToUInt8, 32-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:UInt16->UInt8-dest_acc:Yes-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe1Cycle, has_simple && has_round (ReluFp32 -> VD -> Fp32ToUInt8, 16-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:Float16_b->UInt8-dest_acc:No-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe1Cycle, has_simple && has_round (Cast2scToSm32 -> VD -> Int32ToInt8, 32-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_int32_quasar"
    "[formats:Int32->Int8-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe2Cycle, !has_round (macro CastFp32ToSm32, thread CastSm32To2sc, 32-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_int32_quasar"
    "[formats:Float16_b->Int32-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe2Cycle, has_round (macro CastSm32ToFp32, thread ReluFp32, round Fp32ToUInt8, 16-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_quasar"
    "[mathop:Typecast-formats:Int16->UInt8-dest_acc:No-approx_mode:No-dest_sync:Half-input_dimensions:[32, 32]]",
    # Pipe2Cycle, has_round (macro Cast2scToSm32, thread CastSm32ToFp32, round Fp32ToFp16b, 32-bit Dest)
    "quasar/test_eltwise_unary_typecast_quasar.py::test_eltwise_unary_typecast_int32_quasar"
    "[formats:Int32->Float16_b-dest_sync:Half-input_dimensions:[32, 32]]",
]
_SOURCE = "eltwise_unary_sfpu_quasar_test.cpp"
_SEQ0_MACRO = re.compile(r"\bsfploadmacro\s+0,")


def test_typecast_builds_with_sfploadmacro(tmp_path):
    """Typecast tests build without DISABLE_SFPLOADMACRO and their math ELFs carry SFPLOADMACRO seq 0."""
    build_and_grep_loadmacro(
        NODE_IDS,
        {_SOURCE: len(NODE_IDS)},
        "*/elf/math.elf",
        _SEQ0_MACRO,
        tmp_path,
    )
