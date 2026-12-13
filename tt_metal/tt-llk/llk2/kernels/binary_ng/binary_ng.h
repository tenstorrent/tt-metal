// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the LLK 2.0 twins of the binary_ng compute kernels share (ttnn/.../binary_ng/device/kernels/compute/
// eltwise_binary{_no_bcast,_scalar,_sfpu_no_bcast,_sfpu_scalar,_sfpu}.cpp). BinaryNgDeviceOperation's factory
// (binary_ng_program_factory.cpp, select_llk2_compute) selects them behind the LLK 2.0 switch for the forms they
// support and adds:
//   LLK2_DEST_FP32, LLK2_MATH_FIDELITY   the program's Dest mode and fidelity
//   LLK2_BINARY_OP                       0 add, 1 sub, 2 mul (1.0's BINARY_OP / BINARY_SFPU_OP define)
//   named args a_format, b_format, c_format   the formats of c_0 (a), c_1 (b, or the scalar tile), c_2 (out)
// The 1.0 defines stay; only BCAST_INPUT is read (eltwise_binary_sfpu.cpp). Compile-time arg 0 is
// num_tiles_per_cycle, 1 for every form the factory selects (interleaved; sharded batches keep 1.0).
//
// Per output tile, as 1.0:
//   FPU   y = a OP b by the FPU into one Dest tile (1.0 add_tiles / sub_tiles / mul_tiles), pack.
//   SFPU  copy a into Dest tile 0 and b into Dest tile 1 of one ring section (1.0 copy_tile to 2i and 2i + 1), a OP b
//         on the SFPU into tile 0 (add/sub with NearestEven rounding, 1.0's DstRoundingMode::NearestEven), pack tile 0.

// Configured state between calls (spec draft A1): an op skips its configure when its thread still holds the
// configuration of the op's plan (llk2 compute_api/configured.h).
#define LLK2_KEEP_CONFIGURED 1

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/circular_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "compute_api/vec_binary.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifndef LLK2_BINARY_OP
#error "binary_ng 2.0: the factory sets LLK2_BINARY_OP (0 add, 1 sub, 2 mul)"
#endif

namespace llk2_binary_ng
{

constexpr std::uint32_t num_tiles_per_cycle = get_compile_time_arg_val(0);
static_assert(num_tiles_per_cycle == 1, "binary_ng 2.0: one tile per cycle (the factory keeps 1.0 for sharded batches)");

constexpr int op_add = 0;
constexpr int op_sub = 1;
constexpr int op_mul = 2;
constexpr int op     = LLK2_BINARY_OP;
static_assert(op == op_add || op == op_sub || op == op_mul, "binary_ng 2.0: LLK2_BINARY_OP is 0 (add), 1 (sub) or 2 (mul)");

constexpr llk::DataFormat a_format = LLK2_FORMAT_ARG("a_format");
constexpr llk::DataFormat b_format = LLK2_FORMAT_ARG("b_format");
constexpr llk::DataFormat c_format = LLK2_FORMAT_ARG("c_format");

constexpr const llk::Spec& a_spec = llk::l1_spec<32, 32, a_format>;
constexpr const llk::Spec& b_spec = llk::l1_spec<32, 32, b_format>;
constexpr const llk::Spec& c_spec = llk::l1_spec<32, 32, c_format>;

// ---- FPU: one Dest tile per output tile ----
constexpr llk::DataFormat fpu_dest_format = llk::dest_float_format(a_format, llk::kernel_settings.dest_fp32);
constexpr const llk::Spec& fpu_acc_spec   = llk::dst_spec<32, 32, fpu_dest_format>;
using FpuRing                             = llk::DestRing<fpu_acc_spec>;

// y = xa OP xb into a fresh Dest tile, packed into cb_out (reserved, pushed).
template <class A, class B, class Out>
inline __attribute__((always_inline)) void fpu_tile(const A& xa, const B& xb, Out& cb_out)
{
    auto acc = llk::reserve_back<FpuRing>();
    auto o   = llk::reserve_back<c_spec>(cb_out);
    if constexpr (op == op_add)
    {
        llk::pack(llk::add(xa, xb, acc), o);
    }
    else if constexpr (op == op_sub)
    {
        llk::pack(llk::sub(xa, xb, acc), o);
    }
    else
    {
        llk::pack(llk::mul(xa, xb, acc), o);
    }
    llk::release(acc); // waits for the packer, gives the section back
    llk::release(o);   // then pushes the tile
}

// ---- SFPU: a and b in tiles 0 and 1 of one Dest ring section ----
// Both copies leave the kernel's Dest format (Float32 straight to Dest with a 32-bit Dest, as 1.0's UnpackToDestFp32;
// bf16 through SrcA into a 16-bit Dest); the SFPU op takes both operands in it.
constexpr llk::copy_modifiers plain {};
constexpr llk::DataFormat sfpu_dest_format = llk::copy_dest_format(a_spec, plain, llk::kernel_settings);
static_assert(sfpu_dest_format == llk::copy_dest_format(b_spec, plain, llk::kernel_settings), "binary_ng 2.0: a and b land in one Dest format");
constexpr const llk::Spec& pair_spec = llk::dst_spec<32, 32 * 2, sfpu_dest_format>; // Dest tiles 0 (a), 1 (b)
using PairRing                       = llk::DestRing<pair_spec>;

constexpr llk::vec_binary_modifiers nearest_even = llk::vec_binary_modifiers {llk::Broadcast::None, llk::Thread::Math, llk::Rounding::NearestEven};

// a OP b on the SFPU, a and b copied from xa and xb, the result packed into cb_out (reserved, pushed).
template <class A, class B, class Out>
inline __attribute__((always_inline)) void sfpu_tile(const A& xa, const B& xb, Out& cb_out)
{
    auto acc = llk::reserve_back<PairRing>();
    auto ya  = llk::copy(xa, llk::tile(acc, 0));
    auto yb  = llk::copy(xb, llk::tile(acc, 1));
    auto o   = llk::reserve_back<c_spec>(cb_out);
    if constexpr (op == op_add)
    {
        llk::pack(llk::vec_add<nearest_even>(ya, yb), o);
    }
    else if constexpr (op == op_sub)
    {
        llk::pack(llk::vec_sub<nearest_even>(ya, yb), o);
    }
    else
    {
        llk::pack(llk::vec_mul(ya, yb), o);
    }
    llk::release(acc); // waits for the packer, gives the section back
    llk::release(o);   // then pushes the tile
}

} // namespace llk2_binary_ng
