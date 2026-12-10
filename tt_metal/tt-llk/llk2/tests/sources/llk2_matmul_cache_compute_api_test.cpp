// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: back-to-back matmuls whose Plans differ in one field of the configuration, or not at all, so that a
// matmul that wrongly reused the math thread's or the unpackers' configuration (llk_lib/matmul.h matmul_configure_once,
// llk_lib/unpack.h unpack_configure_once) computes what the previous call's configuration says.
//
// Call i of sequence SEQ writes slot i of the output (SLOT_TILES tiles from tile SLOT_TILES * i). SOLO < 0 runs every
// call of the sequence; SOLO = i runs call i alone, so it is the launch's first matmul and configures: the test's
// oracle for slot i. Sequences (x = buffer A, w = buffer B, both [2 x 2] tiles; formats UNPACK_A_IN and UNPACK_B_IN):
//   0 transpose  x@w, x@w^T (transpose_in1), x@w, x@w^T, x@w^T (a reuse of the same Plan)
//   1 shape      [1x1]@[1x2], [2x1]@[1x1] (in1 held), [1x1]@[1x2], [1x2]@[2x2] (only K differs from the call before:
//                math's configuration is the same), [1x1]@[1x1] (one output column), [1x1]@[1x2], [2x1]@[1x1] as rows
//                of x taken as a window (a different in0 walk)
//   2 formats    x@w, w@x (the two Src formats swapped), x@x, w@w, x@w (needs UNPACK_A_IN != UNPACK_B_IN)
//   3 integers   the bytes of x as UInt8 and as Int8 (sign and magnitude): u@u, u@u, s@s, s@s, u@u, s@u
//   4 tiny       x@w, x0@w with x0 one row of 1x32 tiles (a tiny in0), x@w, x0@w, x0@w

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

constexpr DataFormat a_format   = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat b_format   = static_cast<DataFormat>(UNPACK_B_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t T       = llk::default_tile_dim;

// Dest rings of the output shapes the sequences use (namespace scope: a reference spec is not a template argument
// inside a template body).
using Ring11 = llk::DestRing<llk::dst_spec<T, T, llk::kernel_dest_format>>;
using Ring12 = llk::DestRing<llk::dst_spec<T, 2 * T, llk::kernel_dest_format>>;
using Ring21 = llk::DestRing<llk::dst_spec<2 * T, T, llk::kernel_dest_format>>;
using RingI  = llk::DestRing<llk::dst_spec<T, T, DataFormat::Int32>>; // integer matmuls accumulate in Int32

inline constexpr llk::matmul_modifiers plain {};
inline constexpr llk::matmul_modifiers transposed {.transpose_in1 = true};

/// One call: acc = in0 @ in1 in a fresh [Rows x Cols] Dest tensor of Ring, packed to slot I. Runs when SOLO says so.
template <std::uint32_t I, class Ring, std::uint32_t Rows, std::uint32_t Cols, llk::matmul_modifiers Mods = plain, class In0, class In1, class Slot>
inline __attribute__((always_inline)) void call(const In0& in0, const In1& in1, const Slot& slot)
{
    if constexpr (SOLO < 0 || SOLO == static_cast<int>(I))
    {
        const auto y = llk::matmul<Mods>(in0, in1, llk::reserve_back<Ring>());
        llk::pack(y, llk::l1_tensor<Rows, Cols, out_format>(slot(I)));
        llk::release(y);
    }
}

/// Sequence Seq. A template, so that only its branch is instantiated (the integer and tiny sequences do not compile
/// with every format). l1_tensor, not Tensor<spec>: inside a template body the SFPI compiler refuses a reference spec as
/// a template argument.
template <std::uint32_t Seq, class Slot>
inline __attribute__((always_inline)) void sequence(std::uint32_t a, std::uint32_t b, const Slot& slot)
{
    if constexpr (Seq == 0)
    {
        const auto x = llk::l1_tensor<T, T, a_format>(a);
        const auto w = llk::l1_tensor<T, T, b_format>(b);
        call<0, Ring11, T, T>(x, w, slot);
        call<1, Ring11, T, T, transposed>(x, w, slot);
        call<2, Ring11, T, T>(x, w, slot);
        call<3, Ring11, T, T, transposed>(x, w, slot);
        call<4, Ring11, T, T, transposed>(x, w, slot);
    }
    else if constexpr (Seq == 1)
    {
        const auto x11 = llk::l1_tensor<T, T, a_format>(a);
        const auto x21 = llk::l1_tensor<2 * T, T, a_format>(a);
        const auto x12 = llk::l1_tensor<T, 2 * T, a_format>(a);
        const auto x22 = llk::l1_tensor<2 * T, 2 * T, a_format>(a);
        const auto w11 = llk::l1_tensor<T, T, b_format>(b);
        const auto w12 = llk::l1_tensor<T, 2 * T, b_format>(b);
        const auto w22 = llk::l1_tensor<2 * T, 2 * T, b_format>(b);
        call<0, Ring12, T, 2 * T>(x11, w12, slot);
        call<1, Ring21, 2 * T, T>(x21, w11, slot);
        call<2, Ring12, T, 2 * T>(x11, w12, slot);
        call<3, Ring12, T, 2 * T>(x12, w22, slot);
        call<4, Ring11, T, T>(x11, w11, slot);
        call<5, Ring12, T, 2 * T>(x11, w12, slot);
        call<6, Ring21, 2 * T, T>(llk::cols<1>(x22, 0), w11, slot); // x's first tile column, a window of the 2 x 2 grid
    }
    else if constexpr (Seq == 2)
    {
        const auto x = llk::l1_tensor<T, T, a_format>(a);
        const auto w = llk::l1_tensor<T, T, b_format>(b);
        call<0, Ring11, T, T>(x, w, slot);
        call<1, Ring11, T, T>(w, x, slot);
        call<2, Ring11, T, T>(x, x, slot);
        call<3, Ring11, T, T>(w, w, slot);
        call<4, Ring11, T, T>(x, w, slot);
    }
    else if constexpr (Seq == 3)
    {
        static_assert(a_format == DataFormat::UInt8, "the integer sequence reads buffer A's bytes as UInt8 and as Int8");
        const auto u = llk::l1_tensor<T, T, DataFormat::UInt8>(a);
        const auto s = llk::l1_tensor<T, T, DataFormat::Int8>(a);
        call<0, RingI, T, T>(u, u, slot);
        call<1, RingI, T, T>(u, u, slot);
        call<2, RingI, T, T>(s, s, slot);
        call<3, RingI, T, T>(s, s, slot);
        call<4, RingI, T, T>(u, u, slot);
        call<5, RingI, T, T>(s, u, slot);
    }
    else
    {
        const auto x  = llk::l1_tensor<T, T, a_format>(a);
        const auto x0 = llk::l1_tensor<1, T, a_format, 1, T>(a); // one 1x32 tile: x's first row (tiny in0)
        const auto w  = llk::l1_tensor<T, T, b_format>(b);
        call<0, Ring11, T, T>(x, w, slot);
        call<1, Ring11, T, T>(x0, w, slot);
        call<2, Ring11, T, T>(x, w, slot);
        call<3, Ring11, T, T>(x0, w, slot);
        call<4, Ring11, T, T>(x0, w, slot);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto slot = [&](std::uint32_t i) { return params.buffer_Res[SLOT_TILES * i]; };
    sequence<SEQ>(params.buffer_A[0], params.buffer_B[0], slot);
}
