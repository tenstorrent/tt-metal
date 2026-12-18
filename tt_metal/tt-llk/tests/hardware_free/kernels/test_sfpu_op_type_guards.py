# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
The compile-time guards of the Quasar SFPU model, on its two layers. The op types (``dest_op_t<OP, LAYOUT>``):
a wrong layout, a wrong value count, a float where the op takes fp32 bits, an unknown mode. The Compute API
(``SfpuOp<OP, REG, TILES...>``): wrong ``init()`` values, wrong ``tile()`` values, a Dest-only op on SrcS, a
``U32`` Dest layout, an Int32 L1 tile beside a Dest tile, an Int32 result into an Int8 DFB beside a Dest tile. Each
case is one call compiled against the Quasar headers with the sfpi compiler. A good call must compile; a bad call
must stop at the named ``static_assert``.

Compile-only (``-fsyntax-only``), so it needs no Quasar device.
"""

import subprocess
from pathlib import Path

import pytest
from helpers.chip_architecture import quasar_variant

_TESTS_ROOT = Path(__file__).resolve().parents[2]
_TT_METAL = Path(__file__).resolve().parents[4]
_COMPILER = _TESTS_ROOT / "sfpi/compiler/bin/riscv-tt-elf-g++"
_QUASAR_LLK = _TT_METAL / "tt-llk/tt_llk_quasar"
_LLK_SFPU = _TT_METAL / "hw/ckernels/quasar/metal/llk_api/llk_sfpu"

_PROBE_SOURCE = """
#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpu_operations_quasar.h"
#include "ckernel_sfpu_binop_with_unary.h"

using namespace ckernel;
using namespace ckernel::sfpu;

template <typename OP, sfpi::DataLayout LAYOUT, typename... VALUES>
void run_unary(VALUES... values) {{
    dest_op_t<OP, LAYOUT>::template run<DstSync::SyncHalf, true>(0, VectorMode::RC, values...);
}}

void probe() {{ {call}; }}
"""

# The flags of this probe alone: an LLK test build of the math thread.
_PROBE_FLAGS = ["-DENV_LLK_INFRA", "-DLLK_TRISC_MATH", "-DCOMPILE_FOR_TRISC=1"]

# (id, the call, the static_assert text it must stop at; None: it must compile)
_CASES = [
    ("abs_f32", "run_unary<op::Abs, sfpi::DataLayout::F32>()", None),
    (
        "clamp_bits",
        "run_unary<op::Clamp, sfpi::DataLayout::F32>(0xBF800000u, 0x3F800000u)",
        None,
    ),
    ("fill_float", "run_unary<op::Fill, sfpi::DataLayout::F32>(2.5f)", None),
    (
        "binop_add",
        "run_unary<op::BinopWithScalar<ADD>, sfpi::DataLayout::F32>(0x40000000u)",
        None,
    ),
    (
        "relu_on_int",
        "run_unary<op::Relu, sfpi::DataLayout::I32>()",
        "does not take tiles of this Dest layout",
    ),
    (
        "bitwise_not_on_float",
        "run_unary<op::BitwiseNot, sfpi::DataLayout::F32>()",
        "does not take tiles of this Dest layout",
    ),
    (
        "abs_stray_value",
        "run_unary<op::Abs, sfpi::DataLayout::F32>(1u)",
        "run-time values reach a math policy through its setup()",
    ),
    (
        "clamp_one_value",
        "run_unary<op::Clamp, sfpi::DataLayout::F32>(1u)",
        "the run-time values of this op",
    ),
    (
        "clamp_three_values",
        "run_unary<op::Clamp, sfpi::DataLayout::F32>(1u, 2u, 3u)",
        "the run-time values of this op",
    ),
    (
        "clamp_floats",
        "run_unary<op::Clamp, sfpi::DataLayout::F32>(1.0f, 2.5f)",
        "the run-time values of this op",
    ),
    (
        "clamp_bool",
        "run_unary<op::Clamp, sfpi::DataLayout::F32>(true, 1u)",
        "the run-time values of this op",
    ),
    (
        "fill_bits",
        "run_unary<op::Fill, sfpi::DataLayout::F32>(0x3f800000u)",
        "the run-time values of this op",
    ),
    (
        "binop_unknown_mode",
        "run_unary<op::BinopWithScalar<7>, sfpi::DataLayout::F32>(1u)",
        "BinopWithScalarMath supports ADD, SUB, MUL, DIV and RSUB",
    ),
    (
        "abs_two_inputs",
        "dest_op_t<op::Abs, sfpi::DataLayout::F32>::run<DstSync::SyncHalf, true>(0, 1, 2)",
        "no matching function for call",
    ),
]

# A kernel of the SFPU thread that includes the Compute API header. It states what a kernel build takes from
# generated headers: DFB 0 to 2 hold 32x32 bfloat16 tiles, DFB 3 to 5 Int32 tiles, DFB 6 Float32 tiles and DFB 7 Int8
# tiles; Dest is 16 bits wide.
_SFPU_OP_PROBE_SOURCE = """
#define TRISC_ISOLATE_SFPU
#include <cstdint>

#include "tensix_types.h"

constexpr std::uint8_t PROBE_BFLOAT16 = static_cast<std::uint8_t>(DataFormat::Float16_b);
constexpr std::uint8_t PROBE_INT32 = static_cast<std::uint8_t>(DataFormat::Int32);
constexpr std::uint8_t PROBE_FLOAT32 = static_cast<std::uint8_t>(DataFormat::Float32);
constexpr std::uint8_t PROBE_INT8 = static_cast<std::uint8_t>(DataFormat::Int8);
#define PROBE_DFBS(FLOAT_DFB, INT_DFB, FLOAT32_DFB, INT8_DFB) \\
    {{FLOAT_DFB, FLOAT_DFB, FLOAT_DFB, INT_DFB, INT_DFB, INT_DFB, FLOAT32_DFB, INT8_DFB}}

constexpr bool APPROX = false;
constexpr std::uint8_t unpack_src_format[32] = PROBE_DFBS(PROBE_BFLOAT16, PROBE_INT32, PROBE_FLOAT32, PROBE_INT8);
constexpr std::uint8_t unpack_dst_format[32] = PROBE_DFBS(PROBE_BFLOAT16, PROBE_INT32, PROBE_FLOAT32, PROBE_INT8);
constexpr std::uint8_t unpack_tile_r_dim[32] = PROBE_DFBS(32, 32, 32, 32);
constexpr std::uint8_t unpack_tile_c_dim[32] = PROBE_DFBS(32, 32, 32, 32);
constexpr std::uint8_t pack_dst_format[32] = PROBE_DFBS(PROBE_BFLOAT16, PROBE_INT32, PROBE_FLOAT32, PROBE_INT8);
constexpr std::uint8_t pack_tile_r_dim[32] = PROBE_DFBS(32, 32, 32, 32);
constexpr std::uint8_t pack_tile_c_dim[32] = PROBE_DFBS(32, 32, 32, 32);
constexpr bool DST_ACCUM_MODE = false;
#define DST_SYNC_MODE DstSync::SyncHalf

#include "api/compute/experimental/sfpu.h"

using namespace ckernel;

void probe() {{ {call}; }}
"""

# The flags of this probe alone: the SFPU thread, three constants the JIT defines for every kernel build and
# the headers of the Compute API need, and the include paths of those headers.
_SFPU_OP_PROBE_FLAGS = [
    "-DCOMPILE_FOR_TRISC=3",
    "-DPROGRAMMABLE_CORE_TYPE=0",
    "-DNUM_DRAM_BANKS=2",
    "-DNUM_L1_BANKS=2",
    f"-I{_TT_METAL / 'hw/ckernels/quasar/metal/llk_io'}",
    f"-I{_TT_METAL / 'hw/inc/internal/tt-2xx'}",
    f"-I{_TT_METAL / 'hw/inc/internal/tt-2xx/quasar/noc'}",
]

# (id, the call, the static_assert text it must stop at; None: it must compile)
_SFPU_OP_CASES = [
    (
        "sfpu_op_tile_values",
        "SfpuOp<op::Clamp, SfpuReg::Dest, Dest<0>>::tile(0, VectorMode::RC, 0xBF800000u, 0x3F800000u)",
        None,
    ),
    (
        "sfpu_op_init_values",
        "SfpuOp<op::Fmod, SfpuReg::Dest, Dest<0>>::init(0x3f37e282u, 0x3fb232d3u)",
        None,
    ),
    (
        "sfpu_op_init_stray_value",
        "SfpuOp<op::Abs, SfpuReg::Dest, Dest<0>>::init(1u)",
        "SfpuOp::init(): wrong number of values for this op tag",
    ),
    (
        "sfpu_op_init_floats",
        "SfpuOp<op::Fmod, SfpuReg::Dest, Dest<0>>::init(0.71f, 1.39f)",
        # The part of the text with no fixed-width type name: fix_cstdint.py rewrites those in this file.
        "a float as its fp32 bits",
    ),
    (
        "sfpu_op_tile_one_value",
        "SfpuOp<op::Clamp, SfpuReg::Dest, Dest<0>>::tile(0, VectorMode::RC, 1u)",
        "SfpuOp::tile(): wrong run-time values for this op tag",
    ),
    (
        "sfpu_op_requant_on_srcs",
        "SfpuOp<op::Requant, SfpuReg::SrcS, Unpack<3, 4>, Pack<5>>::init(0x40400000u, 0x40000000u)",
        "op::Requant and op::Dequant are Dest only",
    ),
    (
        "sfpu_op_dest_u32",
        "SfpuOp<op::Abs, SfpuReg::Dest, Dest<sfpi::DataLayout::U32>>::init()",
        "the SFPU model has no U32 layout",
    ),
    (
        "sfpu_op_int32_beside_dest",
        "SfpuOp<op::Add<>, SfpuReg::SrcS, Dest<0>, Unpack<3>, Pack<5>>::init()",
        "a Dest input takes float ops",
    ),
    (
        "sfpu_op_int8_beside_dest",
        "SfpuOp<op::Quant<sfpi::DataLayout::I32>, SfpuReg::SrcS, Dest<0>, Unpack<6>, Pack<7>>::init(0x40400000u)",
        "the packer narrows a sign-magnitude word to Int8",
    ),
]


def _variant_include():
    """The include path of the Quasar variant, taken from the directories that exist under ``arch``."""
    variant = quasar_variant()
    if not variant:
        return []
    arch_dirs = {p.name: p for p in (_QUASAR_LLK / "arch").iterdir() if p.is_dir()}
    return [f"-I{arch_dirs[variant]}"]


def _compile(source, flags):
    # The probe goes in on stdin: the command line holds fixed flags and repo paths only.
    return subprocess.run(
        [
            str(_COMPILER),
            "-mcpu=tt-qsr32-tensix",
            "-std=c++17",
            "-fsyntax-only",
            "-ftt-nttp",
            "-ftt-constinit",
            "-ftt-consteval",
            "-DTENSIX_FIRMWARE",
            "-DKERNEL_BUILD",
            "-DENABLE_LLK_ASSERT",
            "-DARCH_QUASAR",
            f"-I{_TESTS_ROOT / 'sfpi/include'}",
            *_variant_include(),
            f"-I{_QUASAR_LLK}",
            f"-I{_QUASAR_LLK / 'common/inc'}",
            f"-I{_QUASAR_LLK / 'llk_lib'}",
            f"-I{_QUASAR_LLK / 'llk_lib/hal'}",
            f"-I{_TT_METAL / 'tt-llk/common'}",
            f"-I{_TT_METAL / 'tt-llk/tools/include'}",
            f"-I{_TT_METAL / 'hw/inc'}",
            f"-I{_TESTS_ROOT / 'firmware/riscv/common'}",
            f"-I{_TESTS_ROOT / 'helpers/include'}",
            f"-I{_TT_METAL / 'hostdevcommon/api'}",
            f"-I{_TT_METAL / 'hw/inc/internal/tt-2xx/quasar'}",
            f"-I{_LLK_SFPU.parent}",
            f"-I{_LLK_SFPU}",
            f"-I{_TT_METAL / 'hw/inc/internal/tt-2xx/tt-2.0.0/meta'}",
            f"-I{_TT_METAL.parent / 'ttnn/cpp/ttnn/operations/experimental'}",
            *flags,
            "-x",
            "c++",
            "-",
        ],
        input=source,
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.parametrize(
    "source, flags, call, message",
    [pytest.param(_PROBE_SOURCE, _PROBE_FLAGS, c, m, id=i) for i, c, m in _CASES]
    + [
        pytest.param(_SFPU_OP_PROBE_SOURCE, _SFPU_OP_PROBE_FLAGS, c, m, id=i)
        for i, c, m in _SFPU_OP_CASES
    ],
)
def test_sfpu_op_type_guard(source, flags, call, message):
    if not _LLK_SFPU.is_dir():
        pytest.skip(
            "the tt-metal Quasar SFPU headers are absent; the probe includes them"
        )
    if not _COMPILER.exists():
        pytest.skip(f"sfpi compiler not present at {_COMPILER}")

    build = _compile(source.format(call=call), flags)
    if message is None:
        assert (
            build.returncode == 0
        ), f"a valid call no longer compiles:\n{build.stderr[-2000:]}"
    else:
        assert (
            build.returncode != 0
        ), f"`{call}` compiles: the guard `{message}` is gone"
        assert (
            message in build.stderr
        ), f"`{call}` fails, but not at `{message}`:\n{build.stderr[-2000:]}"
