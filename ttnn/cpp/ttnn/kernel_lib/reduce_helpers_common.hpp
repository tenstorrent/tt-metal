// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_defs.h"

/**
 * @brief Float32 reduce precision mode.
 *
 * Fast keeps fp32 on the FPU/GMPOOL path (inputs truncated to tf32 — faster, lossy); Accurate
 * routes fp32 through the SFPU at full fp32. Only affects Float32; Int32, UInt32 and bf16 MIN use the SFPU
 * regardless of this mode.
 *
 * On Quasar the input reaches DEST at full fp32 only when the kernel unpacks its DataflowBuffer to Dest
 * (UnpackMode::UnpackToDest); unpacked to the source registers it is still truncated to tf32 on the way, and only
 * the accumulation is at full fp32.
 */
enum class ReduceFp32Mode : uint8_t { Fast, Accurate };

// True for the 32-bit integer formats that reduce on the SFPU.
// is_uint32_format() returns false on Quasar since it is not supported.
constexpr bool is_int_reduce_format(DataFormat data_format) {
    return data_format == DataFormat::Int32 || is_uint32_format(data_format);
}

/**
 * @brief Determines whether a reduce operation should use the SFPU path.
 *
 * Int32 and UInt32 MAX, MIN and SUM on REDUCE_ROW/COL use SFPU (GMPOOL/matmul have no integer support).
 * Integer REDUCE_SCALAR is unsupported (no SFPU scalar primitive); the host decomposes an
 * integer HW reduce into a W-then-H two-step (see reduce_op.cpp use_two_step_hw_sfpu_reduce).
 * Integer MIN drives the LLK MIN reduce directly, instead of the -MAX(-x) reduce_{h,w}_neg path that FPU MIN uses.
 *
 * Float16_b MIN does the same, with no fp32_mode opt-in: bf16 is not truncated into SrcA. bf16
 * SUM/MAX stay on the FPU.
 *
 * Float32 additionally opts into the SFPU path when the caller passes ReduceFp32Mode::Accurate;
 * the host threads that mode in from the kernel's compile-time args. Accurate Float32 MIN drives
 * the LLK MIN reduce directly, like Int32 MIN, so the host skips the -MAX(-x) lowering.
 */
template <
    ckernel::PoolType pool_type,
    ckernel::ReduceDim reduce_dim,
    DataFormat data_format,
    ReduceFp32Mode fp32_mode = ReduceFp32Mode::Fast>
constexpr bool is_sfpu_reduce_path() {
#ifdef ARCH_QUASAR
    // On Quasar bf16 MIN and accurate Float32 MAX, MIN and SUM take the SFPU path, as on WH/BH. The integer
    // reduces that need the SFPU on WH/BH are rejected at compile time rather than silently run on the FPU.
    constexpr bool row_or_col =
        reduce_dim == ckernel::ReduceDim::REDUCE_ROW || reduce_dim == ckernel::ReduceDim::REDUCE_COL;
    constexpr bool sfpu_pool = pool_type == ckernel::PoolType::MAX || pool_type == ckernel::PoolType::SUM ||
                               pool_type == ckernel::PoolType::MIN;
    static_assert(
        !(row_or_col && is_int_reduce_format(data_format) &&
          (pool_type == ckernel::PoolType::MAX || pool_type == ckernel::PoolType::SUM)),
        "Integer SFPU reduce is not supported on Quasar");
    return row_or_col && sfpu_pool &&
           ((data_format == DataFormat::Float16_b && pool_type == ckernel::PoolType::MIN) ||
            (data_format == DataFormat::Float32 && fp32_mode == ReduceFp32Mode::Accurate));
#else
    if constexpr (
        pool_type != ckernel::PoolType::MAX && pool_type != ckernel::PoolType::SUM &&
        pool_type != ckernel::PoolType::MIN) {
        return false;
    }
    if constexpr (!is_int_reduce_format(data_format)) {
        // pool_type is already narrowed to MAX/SUM/MIN above and all three have an SFPU fold.
        if constexpr (data_format == DataFormat::Float16_b) {
            if constexpr (pool_type != ckernel::PoolType::MIN) {
                return false;
            }
        } else if constexpr (fp32_mode != ReduceFp32Mode::Accurate || data_format != DataFormat::Float32) {
            // Float32 opts in via Accurate mode. Everything else non-integer stays on the FPU.
            return false;
        }
    }
    if constexpr (reduce_dim == ckernel::ReduceDim::REDUCE_SCALAR) {
        return false;
    }
    return reduce_dim == ckernel::ReduceDim::REDUCE_ROW || reduce_dim == ckernel::ReduceDim::REDUCE_COL;
#endif  // ARCH_QUASAR
}

/**
 * @brief Whether the FPU reduce path swaps SrcA/SrcB operands.
 *
 * REDUCE_ROW SUM/AVG uses matmul with scaler in SrcA and data in SrcB (the opposite of the
 * default data→SrcA, scaler→SrcB ordering). This does not apply to MAX (which uses GMPOOL)
 * or to the SFPU path (Int32, UInt32, bf16 MIN, and Accurate fp32), which bypasses matmul entirely.
 */
template <ckernel::PoolType pool_type, ckernel::ReduceDim reduce_dim, bool is_sfpu>
constexpr bool reduce_swaps_operands() {
    return (reduce_dim == ckernel::ReduceDim::REDUCE_ROW) && (pool_type != ckernel::PoolType::MAX) && !is_sfpu;
}
