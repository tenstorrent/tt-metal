// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 SFPU ops (api/compute/experimental/2_0/sfpu.h), one route per mode. Every DFB holds 32x32 tiles, one per entry.
// Compile-time args: num_tiles (output tiles), mode, unary (the one-input op: its index in UnaryOps below; the
// two-input op is op::Add<>), init_values / tile_values (how many values the one-input op takes on its init / on every
// tile call), and the shape the Dest ops walk: face_r_dim, faces_r, faces_c.
// Runtime args: v0, v1, v2, the values of the one-input op (the first init_values or tile_values of them are passed).
//
// mode | route                                    | out0[i]
// -----|------------------------------------------|----------------------------------------------------------
//  0   | Dest, one input, MATH lends Dest         | unary(in0[i]) on the rows of the shape, in0[i] elsewhere
//  1   | Dest, one input, PACK lends Dest         | as mode 0
//  2   | Dest, two inputs                         | in0[2i] + in0[2i+1] on the rows of the shape
//  3   | SrcS, one L1 input (no Dest)             | unary(in0[i])
//  4   | SrcS, two L1 inputs (no Dest)            | in0[i] + in1[i]
//  5   | mixed: Dest tile + L1 tile -> L1         | in0[i] + in1[i]
//  6   | Dest op, then mixed op, in one Dest loan | in0[i]^2 + in1[i] (the mixed op is re-inited per tile)
//
// Host: modes 3 and 4 hand in0 / in1 and out0 to the SFPU pipeline; modes 5 and 6 hand it in1 and out0.

#include <cstdint>
#include <tuple>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/compute/experimental/2_0/sfpu.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/compute_api_2_0_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/llk_operand_from_tokens.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;
namespace op = ckernel::op;
using ckernel::DstClient;

constexpr std::uint32_t MODE = get_arg(args::mode);
constexpr std::uint32_t TILES = get_arg(args::num_tiles);
constexpr std::uint32_t UNARY = get_arg(args::unary);
constexpr std::uint32_t INIT_VALUES = get_arg(args::init_values);
constexpr std::uint32_t TILE_VALUES = get_arg(args::tile_values);
constexpr ckernel::TensorShape SHAPE = {get_arg(args::face_r_dim), 16, get_arg(args::faces_r), get_arg(args::faces_c)};

// The one-input ops, by index (compile-time arg unary), with the values each takes.
using UnaryOps = std::tuple<
    op::Exp<true>,     // 0
    op::Exp<false>,    // 1
    op::Square,        // 2
    op::Silu,          // 3
    op::Tanh,          // 4
    op::Gelu<false>,   // 5
    op::ReluMax,       // 6, values: threshold
    op::Sigmoid,       // 7
    op::Hardsigmoid,   // 8
    op::Clamp,         // 9, values: min, max
    op::Selu,          // 10, values: scale, alpha
    op::Softplus,      // 11, values: beta, 1 / beta, threshold
    op::Fmod,          // 12, init values: divisor, 1 / divisor
    op::FillBitcast>;  // 13, no input; values: the fill value
using Unary = std::tuple_element_t<UNARY, UnaryOps>;
using Add = op::Add<>;

// Calls f with the first COUNT of the kernel's run-time values.
template <std::uint32_t COUNT, typename F>
ALWI void with_values(F f) {
    [[maybe_unused]] const std::uint32_t v0 = get_arg(args::v0);
    [[maybe_unused]] const std::uint32_t v1 = get_arg(args::v1);
    [[maybe_unused]] const std::uint32_t v2 = get_arg(args::v2);
    if constexpr (COUNT == 0) {
        f();
    } else if constexpr (COUNT == 1) {
        f(v0);
    } else if constexpr (COUNT == 2) {
        f(v0, v1);
    } else {
        f(v0, v1, v2);
    }
}

void kernel_main() {
    using In0 = LLKOperandFrom<dfb::in0>;
    using Out0 = LLKOperandFrom<dfb::out0>;
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer out0(dfb::out0);
#if NUM_IN == 2
    using In1 = LLKOperandFrom<dfb::in1>;
    DataflowBuffer in1(dfb::in1);
#endif

    if constexpr (MODE == 0 || MODE == 1) {
        ckernel::compute_kernel_hw_startup(in0.front<In0>(), out0.back<Out0>());
        copy_init(in0.front<In0>());
        ex::pack_init(out0.back<Out0>());
        with_values<INIT_VALUES>([](auto... values) { ex::sfpu_dest_init<Unary, SHAPE>(values...); });
        const auto unary_tile = [](auto... values) { ex::sfpu_dest_tile<Unary, SHAPE>(0, values...); };
        for (std::uint32_t i = 0; i < TILES; ++i) {
            in0.wait_front(1);
            out0.reserve_back(1);
            ckernel::tile_regs_acquire();
            copy_block<1>(in0.front<In0>());
            if constexpr (MODE == 0) {
                ex::tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
                with_values<TILE_VALUES>(unary_tile);
                ex::tile_regs_return<DstClient::MATH, DstClient::SFPU>();
            }
            ckernel::tile_regs_commit();
            ckernel::tile_regs_wait();
            if constexpr (MODE == 1) {
                ex::tile_regs_borrow<DstClient::PACK, DstClient::SFPU>();
                with_values<TILE_VALUES>(unary_tile);
                ex::tile_regs_return<DstClient::PACK, DstClient::SFPU>();
            }
            ex::pack_block<1, 1>(out0.back<Out0>(), 0);
            ckernel::tile_regs_release();
            out0.push_back(1);
            in0.pop_front(1);
        }
    } else if constexpr (MODE == 2) {
        ckernel::compute_kernel_hw_startup(in0.front<In0>(), out0.back<Out0>());
        copy_init(in0.front<In0>());
        ex::pack_init(out0.back<Out0>());
        ex::sfpu_dest_init<Add, SHAPE>();
        for (std::uint32_t i = 0; i < TILES; ++i) {
            in0.wait_front(2);
            out0.reserve_back(1);
            ckernel::tile_regs_acquire();
            copy_block<2>(in0.front<In0>());
            ex::tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
            ex::sfpu_dest_tiles<Add, SHAPE>(0, 1, 2);
            ex::tile_regs_return<DstClient::MATH, DstClient::SFPU>();
            ckernel::tile_regs_commit();
            ckernel::tile_regs_wait();
            ex::pack_tile(out0.back<Out0>(), 0 /*itile*/, 2 /*ifrom_dst*/);
            ckernel::tile_regs_release();
            out0.push_back(1);
            in0.pop_front(2);
        }
    }
#if NUM_IN == 1
    else if constexpr (MODE == 3) {
        // No FPU engine and no Dest: no hardware startup.
        with_values<INIT_VALUES>(
            [&](auto... values) { ex::sfpu_srcs_init<Unary>(in0.front<In0>(), out0.back<Out0>(), values...); });
        for (std::uint32_t i = 0; i < TILES; ++i) {
            in0.wait_front(1);
            out0.reserve_back(1);
            with_values<TILE_VALUES>([&](auto... values) {
                ex::sfpu_srcs_tile<Unary>(in0.front<In0>(), 0, out0.back<Out0>(), 0, values...);
            });
            in0.pop_front(1);
            out0.push_back(1);
        }
    }
#else
    else if constexpr (MODE == 4) {
        ex::sfpu_srcs_init<Add>(in0.front<In0>(), in1.front<In1>(), out0.back<Out0>());
        for (std::uint32_t i = 0; i < TILES; ++i) {
            in0.wait_front(1);
            in1.wait_front(1);
            out0.reserve_back(1);
            ex::sfpu_srcs_tiles<Add>(in0.front<In0>(), in1.front<In1>(), 0, 0, out0.back<Out0>(), 0);
            in0.pop_front(1);
            in1.pop_front(1);
            out0.push_back(1);
        }
    } else {
        // Packer 0 packs nothing here; the startup sets it for the output format only.
        ckernel::compute_kernel_hw_startup(in0.front<In0>(), out0.back<Out0>());
        ex::copy_src_to_dest_init(in0.front<In0>());
        ex::sfpu_dest_srcs_init<Add>(in1.front<In1>(), out0.back<Out0>());
        for (std::uint32_t i = 0; i < TILES; ++i) {
            in0.wait_front(1);
            in1.wait_front(1);
            out0.reserve_back(1);
            ckernel::tile_regs_acquire();
            // Dest tile 1, so the op's Dest tile offset is used.
            ex::copy_src_to_dest_tile(in0.front<In0>(), 0, 1);
            ex::tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
            if constexpr (MODE == 6) {
                ex::sfpu_dest_init<op::Square, SHAPE>();
                ex::sfpu_dest_tile<op::Square, SHAPE>(1);
                // Another SFPU init ran; a Dest op's init leaves the SFPU thread's unpacker and packer as they were.
                ex::sfpu_dest_srcs_reinit<Add>(in1.front<In1>(), out0.back<Out0>());
            }
            ex::sfpu_dest_srcs_tile<Add>(1, in1.front<In1>(), 0, out0.back<Out0>(), 0);
            ex::tile_regs_return<DstClient::MATH, DstClient::SFPU>();
            ckernel::tile_regs_commit();
            ckernel::tile_regs_wait();
            ckernel::tile_regs_release();
            in0.pop_front(1);
            in1.pop_front(1);
            out0.push_back(1);
        }
    }
#endif
}
