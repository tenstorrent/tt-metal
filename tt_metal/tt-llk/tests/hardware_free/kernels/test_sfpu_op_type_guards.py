# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
The compile-time guards of the Quasar SFPU op types (``dest_op_t<OP, LAYOUT>``): a wrong layout, a wrong value
count, a float where the op takes fp32 bits, an unknown mode. Each case is one call compiled against the Quasar
headers with the sfpi compiler. A good call must compile; a bad call must stop at the named ``static_assert``.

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


def _variant_include():
    """The include path of the Quasar variant, taken from the directories that exist under ``arch``."""
    variant = quasar_variant()
    if not variant:
        return []
    arch_dirs = {p.name: p for p in (_QUASAR_LLK / "arch").iterdir() if p.is_dir()}
    return [f"-I{arch_dirs[variant]}"]


def _compile(call):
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
            "-DENV_LLK_INFRA",
            "-DKERNEL_BUILD",
            "-DENABLE_LLK_ASSERT",
            "-DARCH_QUASAR",
            "-DLLK_TRISC_MATH",
            "-DCOMPILE_FOR_TRISC=1",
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
            "-x",
            "c++",
            "-",
        ],
        input=_PROBE_SOURCE.format(call=call),
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.parametrize(
    "call, message", [pytest.param(c, m, id=i) for i, c, m in _CASES]
)
def test_sfpu_op_type_guard(call, message):
    if not _LLK_SFPU.is_dir():
        pytest.skip(
            "the tt-metal Quasar SFPU headers are absent; the probe includes them"
        )
    if not _COMPILER.exists():
        pytest.skip(f"sfpi compiler not present at {_COMPILER}")

    build = _compile(call)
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
