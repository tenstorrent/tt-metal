// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: back-to-back ops whose unpack parameters differ only in a field of the unpack key that the other
// cache tests never change alone (llk_lib/unpack.h unpack_configure_once; verifier finding G-4), so that an unpack that
// wrongly reused the unpackers' configuration walks L1 as the previous call's configuration says.
//
// Call i of sequence SEQ writes slot i of the output (SLOT_TILES tiles from tile SLOT_TILES * i). SOLO < 0 runs every
// call; SOLO = i runs call i alone (the launch's first unpack, which configures): the oracle for slot i.
// x = buffer A, one row of 90 tiles; w = buffer B, two tiles. Sequences:
//   0 counter_step  row sums of x's first 4 tiles, of its first 86, of its first 4 (llk::reduce, scaler w's tile 0).
//                   Only the walk's tiles per run differ, and with them whether the walk steps by address counter
//                   (unpack_counter_step_walk: at most 85 tiles per run); a walk over more records per-tile replay
//                   bodies and sets the step GPRs, one over fewer does neither.
//   1 per_tile      [2x2]@[2x1] three times, in0 = x's first 4 tiles read as a 2x2 grid (tile rows 2 apart), then the
//                   2x2 window of a 2x3 grid (tile rows 3 apart), then the 2x2 grid again. in1 is the held operand,
//                   in0 streams down its column: only its per-tile step differs (in the step GPRs, set by configure).
// The third key field without a back-to-back test, the walk's held operand, never changes alone: see
// test_llk2_unpack_cache.py.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

// ckernel_globals.h declares these extern; unp_cfg_context is the unpack context unpack.h flips.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/dest.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"

constexpr DataFormat a_format   = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat b_format   = static_cast<DataFormat>(UNPACK_B_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t T       = llk::default_tile_dim;

using Ring11 = llk::DestRing<llk::dst_spec<T, T, llk::kernel_dest_format>>;
using Ring21 = llk::DestRing<llk::dst_spec<2 * T, T, llk::kernel_dest_format>>;

inline constexpr llk::reduce_modifiers row_sum {.kind = llk::ReduceKind::Sum};

/// Call I: a row sum of x's first K tiles, packed to slot I.
template <std::uint32_t I, std::uint32_t K, class Slot>
inline __attribute__((always_inline)) void reduce_call(std::uint32_t a, std::uint32_t b, const Slot& slot)
{
    if constexpr (SOLO < 0 || SOLO == static_cast<int>(I))
    {
        const auto y = llk::reduce<row_sum>(
            llk::l1_tensor<T, K * T, a_format>(a), llk::l1_tensor<T, T, a_format>(b), llk::reserve_back<Ring11>());
        llk::pack(y, llk::l1_tensor<T, T, out_format>(slot(I)));
        llk::release(y);
    }
}

/// Call I: in0 @ w, w = buffer B's two tiles as a [2x1] column, packed to slot I.
template <std::uint32_t I, class In0, class Slot>
inline __attribute__((always_inline)) void matmul_call(const In0& in0, std::uint32_t b, const Slot& slot)
{
    if constexpr (SOLO < 0 || SOLO == static_cast<int>(I))
    {
        const auto y = llk::matmul(in0, llk::l1_tensor<2 * T, T, b_format>(b), llk::reserve_back<Ring21>());
        llk::pack(y, llk::l1_tensor<2 * T, T, out_format>(slot(I)));
        llk::release(y);
    }
}

/// Sequence Seq. A template, so that only its branch is instantiated.
template <std::uint32_t Seq, class Slot>
inline __attribute__((always_inline)) void sequence(std::uint32_t a, std::uint32_t b, const Slot& slot)
{
    if constexpr (Seq == 0)
    {
        static_assert(a_format == b_format, "reduce: the scaler in x's format");
        reduce_call<0, 4>(a, b, slot);
        reduce_call<1, 86>(a, b, slot);
        reduce_call<2, 4>(a, b, slot);
    }
    else
    {
        const auto grid   = llk::l1_tensor<2 * T, 2 * T, a_format>(a);                  // tile rows 2 apart
        const auto window = llk::cols<2>(llk::l1_tensor<2 * T, 3 * T, a_format>(a), 0); // tile rows 3 apart
        matmul_call<0>(grid, b, slot);
        matmul_call<1>(window, b, slot);
        matmul_call<2>(grid, b, slot);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto slot = [&](std::uint32_t i) { return params.buffer_Res[SLOT_TILES * i]; };
    sequence<SEQ>(params.buffer_A[0], params.buffer_B[0], slot);
}
