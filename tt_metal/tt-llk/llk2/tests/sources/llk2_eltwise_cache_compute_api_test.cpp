// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: back-to-back eltwise binary ops whose Plans differ in one field of a configuration, in the tile
// count only, or not at all, so that an op that wrongly reused the math thread's, the unpackers' or the packer's
// configuration (llk_lib/eltwise_binary.h eltwise_binary_configure_once, llk_lib/unpack.h unpack_configure_once,
// llk_lib/pack.h pack_configure_once and its tile-count-only path) computes or writes what the previous call's
// configuration says.
//
// Call i of sequence SEQ writes slot i of the output (SLOT_TILES tiles from tile SLOT_TILES * i). SOLO < 0 runs every
// call of the sequence; SOLO = i runs call i alone, so it is the launch's first op and configures: the test's oracle
// for slot i. x = buffer A, w = buffer B, both one row of 5 tiles (formats UNPACK_A_IN and UNPACK_B_IN); x4 / w4 their
// first 4 tiles (llk::cols<4>), x1 / w1 their last tile. Sequences:
//   0 rounds     ql2's hub: 4-tile rounds and 1-tile tails alternating: x1+w1, x4+w4, x1+w1, x4*w4, x1*w1, x1+w1, x4+w4
//                (math, unpack and pack configurations shared but for the tile count). It starts with the 1-tile
//                call: a pack MOP left at one tile then packs too little for the 4-tile call behind it (one left at 4
//                tiles would only write past a 1-tile call, into a slot area the harness zeroes as Dest is zeroed).
//   1 broadcast  x4*w4, x4*w(scalar), x4*w4(row), x4*w(col), x4*w4, x4-w4
//   2 formats    x4+w4, w4+x4 (the two Src formats swapped), x4+x4, w4+w4, x4+w4 (needs UNPACK_A_IN != UNPACK_B_IN)
//   3 accumulate x4*w4, (x4+w4) + x4*w4 (mul .accumulate: the Dest walk instead of zeroing), x4*w4, x1*w1
//   4 mul_acc    Mul -> MulAcc -> Mul: x4*w4, (x4*w4) + x4*w4 (a mul, then a mul .accumulate into it), x4*w4. The
//                accumulate field alone separates the middle pair's configurations. With HiFi phases a stale walking
//                pass end happens to equal the zeroing clear; LoFi does not hide it (verifier finding G-1)
//   5 copy       x4+w4, copy of x4 (a non-eltwise math configure between two eltwise ops of one Plan), x4+w4
//                (verifier finding G-6)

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
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"

constexpr DataFormat a_format   = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat b_format   = static_cast<DataFormat>(UNPACK_B_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t T       = llk::default_tile_dim;
constexpr std::uint32_t N       = 5; // tiles of x and w

using Ring4 = llk::DestRing<llk::dst_spec<T, 4 * T, llk::kernel_dest_format>>;
using Ring1 = llk::DestRing<llk::dst_spec<T, T, llk::kernel_dest_format>>;

enum Op : std::uint32_t
{
    Add,
    Sub,
    Mul,
    MulScalar, ///< b's datum [0, 0] everywhere
    MulRow,    ///< b's row 0 down every row of a's matching tile column
    MulCol,    ///< b's column 0 across a's tile row (b one tile)
    AddThenMulAcc, ///< (a + b) + a * b: mul .accumulate into the add's result
    MulThenMulAcc, ///< a * b + a * b: mul .accumulate into a mul's result
    Copy,          ///< a, copied through SrcA (b unused)
};

/// y = a <O> b into acc.
template <Op O, class A, class B, class Acc>
inline __attribute__((always_inline)) auto compute(const A& a, const B& b, const Acc& acc)
{
    if constexpr (O == Add)
    {
        return llk::add(a, b, acc);
    }
    else if constexpr (O == Sub)
    {
        return llk::sub(a, b, acc);
    }
    else if constexpr (O == Mul)
    {
        return llk::mul(a, b, acc);
    }
    else if constexpr (O == MulScalar)
    {
        return llk::mul<llk::mul_modifiers {.bcast = llk::Broadcast::Scalar}>(a, b, acc);
    }
    else if constexpr (O == MulRow)
    {
        return llk::mul<llk::mul_modifiers {.bcast = llk::Broadcast::Row}>(a, b, acc);
    }
    else if constexpr (O == MulCol)
    {
        return llk::mul<llk::mul_modifiers {.bcast = llk::Broadcast::Col}>(a, b, acc);
    }
    else if constexpr (O == MulThenMulAcc)
    {
        const auto product = llk::mul(a, b, acc);
        return llk::mul<llk::mul_modifiers {.accumulate = true}>(a, b, product);
    }
    else if constexpr (O == Copy)
    {
        static_cast<void>(b);
        return llk::copy(a, acc);
    }
    else
    {
        const auto sum = llk::add(a, b, acc);
        return llk::mul<llk::mul_modifiers {.accumulate = true}>(a, b, sum);
    }
}

/// One call: y = a <O> b in a fresh Dest tensor of W tiles, packed to slot I. Runs when SOLO says so.
template <std::uint32_t I, Op O, std::uint32_t W, class A, class B, class Slot>
inline __attribute__((always_inline)) void call(const A& a, const B& b, const Slot& slot)
{
    if constexpr (SOLO < 0 || SOLO == static_cast<int>(I))
    {
        using Ring   = std::conditional_t<W == 4, Ring4, Ring1>;
        const auto y = compute<O>(a, b, llk::reserve_back<Ring>());
        llk::pack(y, llk::l1_tensor<T, W * T, out_format>(slot(I)));
        llk::release(y);
    }
}

/// Sequence Seq. A template, so that only its branch is instantiated.
template <std::uint32_t Seq, class Slot>
inline __attribute__((always_inline)) void sequence(std::uint32_t a, std::uint32_t b, const Slot& slot)
{
    const auto x  = llk::l1_tensor<T, N * T, a_format>(a);
    const auto w  = llk::l1_tensor<T, N * T, b_format>(b);
    const auto x4 = llk::cols<4>(x, 0);
    const auto w4 = llk::cols<4>(w, 0);
    const auto x1 = llk::tile(x, 4);
    const auto w1 = llk::tile(w, 4);
    if constexpr (Seq == 0)
    {
        call<0, Add, 1>(x1, w1, slot);
        call<1, Add, 4>(x4, w4, slot);
        call<2, Add, 1>(x1, w1, slot);
        call<3, Mul, 4>(x4, w4, slot);
        call<4, Mul, 1>(x1, w1, slot);
        call<5, Add, 1>(x1, w1, slot);
        call<6, Add, 4>(x4, w4, slot);
    }
    else if constexpr (Seq == 1)
    {
        const auto w0 = llk::tile(w, 0);
        call<0, Mul, 4>(x4, w4, slot);
        call<1, MulScalar, 4>(x4, w0, slot);
        call<2, MulRow, 4>(x4, w4, slot);
        call<3, MulCol, 4>(x4, w0, slot);
        call<4, Mul, 4>(x4, w4, slot);
        call<5, Sub, 4>(x4, w4, slot);
    }
    else if constexpr (Seq == 2)
    {
        call<0, Add, 4>(x4, w4, slot);
        call<1, Add, 4>(w4, x4, slot);
        call<2, Add, 4>(x4, x4, slot);
        call<3, Add, 4>(w4, w4, slot);
        call<4, Add, 4>(x4, w4, slot);
    }
    else if constexpr (Seq == 4)
    {
        call<0, Mul, 4>(x4, w4, slot);
        call<1, MulThenMulAcc, 4>(x4, w4, slot);
        call<2, Mul, 4>(x4, w4, slot);
    }
    else if constexpr (Seq == 5)
    {
        call<0, Add, 4>(x4, w4, slot);
        call<1, Copy, 4>(x4, w4, slot);
        call<2, Add, 4>(x4, w4, slot);
    }
    else
    {
        call<0, Mul, 4>(x4, w4, slot);
        call<1, AddThenMulAcc, 4>(x4, w4, slot);
        call<2, Mul, 4>(x4, w4, slot);
        call<3, Mul, 1>(x1, w1, slot);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto slot = [&](std::uint32_t i) { return params.buffer_Res[SLOT_TILES * i]; };
    sequence<SEQ>(params.buffer_A[0], params.buffer_B[0], slot);
}
