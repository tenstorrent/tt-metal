// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Isolated unary SFPU op on SrcS: UNPACK2 (UNP_S) -> SrcS -> SFPU -> PACK1 -> L1.
// All logic runs in LLK_TRISC_ISOLATE_SFPU; UNPACK, MATH, PACK are stubbed. SFPU_UNARY_OPERATION selects the op.

#include <cstdint>
#include <tuple>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"

#ifdef LLK_TRISC_UNPACK

#include "params.h"

void run_kernel(RUNTIME_PARAMETERS /*params*/)
{
}

#endif

#ifdef LLK_TRISC_MATH

#include "params.h"

void run_kernel(RUNTIME_PARAMETERS /*params*/)
{
}

#endif

#ifdef LLK_TRISC_ISOLATE_SFPU

#include "llk_sfpu_srcs_api.h"
#include "params.h"
#include "sfpu_srcs_operations_quasar.h"

using namespace ckernel;
using namespace ckernel::sfpu;

using TestOp      = test_utils::srcs_unary_op<SFPU_UNARY_OPERATION>::type;
using TestInt32Op = test_utils::srcs_unary_int32_op<SFPU_UNARY_OPERATION>::type;
static_assert(test_utils::is_op_tag<TestOp> || test_utils::is_op_tag<TestInt32Op>, "SFPU_UNARY_OPERATION has no SrcS op in sfpu_srcs_operations_quasar.h");

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const volatile FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT = params.TILE_CNT;
    const Operand& buffer_A      = params.buffer_A;
    const Operand& buffer_Res    = params.buffer_Res;
#endif

    const DataFormat srcs_format = static_cast<DataFormat>(formats.unpack_S_dst);

    // Init, the values the math is programmed with once, then the tiles with the op's run-time values.
    const auto run_op = [&](auto op, const auto& run_values)
    {
        using Op = decltype(op);
        Op::init(
            L1_ADDRESS(buffer_A[0]), static_cast<DataFormat>(formats.unpack_S_src), L1_ADDRESS(buffer_Res[0]), static_cast<DataFormat>(formats.pack_S_dst));
        std::apply(
            [](const auto... values) { test_utils::init_srcs_op_math<TestOp>(values...); }, test_utils::srcs_unary_op_init_values<SFPU_UNARY_OPERATION>());
        std::apply([&](const auto... values) { Op::run(TILE_CNT, values...); }, run_values);
    };

    // The SrcS layout is known only at runtime; one dispatch picks the op type for init and run. An Int32 SrcS takes
    // the op's Int32 tag when it has one.
    [[maybe_unused]] bool ran_int32_op = false;
    if constexpr (test_utils::is_op_tag<TestInt32Op>)
    {
        if (srcs_format == DataFormat::Int32)
        {
            dispatch_sfpu_srcs_op<TestInt32Op>(
                srcs_format,
                static_cast<DataFormat>(formats.pack_S_src),
                [&](auto op) { run_op(op, test_utils::srcs_unary_int32_op_values<SFPU_UNARY_OPERATION>()); });
            ran_int32_op = true;
        }
    }
    if constexpr (test_utils::is_op_tag<TestOp>)
    {
        if (!ran_int32_op)
        {
            dispatch_sfpu_srcs_op<TestOp>(
                srcs_format,
                static_cast<DataFormat>(formats.pack_S_src),
                [&](auto op) { run_op(op, test_utils::srcs_unary_op_values<SFPU_UNARY_OPERATION>()); });
        }
    }
    else
    {
        LLK_ASSERT(ran_int32_op, "this op runs on an Int32 SrcS only");
    }

    wait_sfpu_idle();
    wait_unpack_idle();
    wait_pack_idle();
}

#endif

#ifdef LLK_TRISC_PACK

#include "params.h"

void run_kernel(RUNTIME_PARAMETERS /*params*/)
{
}

#endif
