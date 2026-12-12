// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/compute/eltwise_sfpu_metal2.cpp (one SFPU op
// per tile: copy into Dest, the op, pack), selected by UnaryDeviceOperation's factory (unary_program_factory.cpp)
// behind the LLK 2.0 switch. Same DFBs (in, out), named compile-time arg (input_data_format), runtime arg num_tiles,
// common runtime args (packed_scalar1/2, sfpu_scalar<i>) and defines as the 1.0 kernel; 1.0 expands the op from the
// SFPU_OP_CHAIN_0 define, which names 1.0 calls, so the factory adds LLK2_UNARY_OP for the op of the chain (and
// LLK2_DEST_FP32, LLK2_MATH_FIDELITY). Formats come from the DFB binding tokens.
//
// LLK2_UNARY_OP (the traced one-op chains):
//   1  fill_tile_bitcast(0, sfpu_scalar0)            vec_fill(d, sfpu_scalar0)
//   2  clamp_tile(0, sfpu_scalar0, sfpu_scalar1)     vec_hardtanh(d, sfpu_scalar0, sfpu_scalar1)
//   3  silu_tile(0)                                  vec_silu(d)
//   4  sin_tile(0)                                   vec_sin(d)
//   5  cos_tile(0)                                   vec_cos(d)
// The copy follows the factory's unpack mode: a Float32 input with a 32-bit Dest goes straight to Dest
// (UnpackToDest, copy's default), anything else through SrcA. Not ported: PACK_RELU_CONFIG and the work queue
// (WORK_QUEUE); the factory keeps 1.0 for them and for every other chain.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if !defined(LLK2_UNARY_OP) || LLK2_UNARY_OP < 1 || LLK2_UNARY_OP > 5
#error "eltwise_sfpu 2.0: LLK2_UNARY_OP must name one of the ported ops (1..5)"
#endif
#if defined(PACK_RELU_CONFIG) || WORK_QUEUE
#error "eltwise_sfpu 2.0: PACK_RELU_CONFIG and the work queue are not ported (the factory keeps 1.0)"
#endif

namespace
{

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr llk::DataFormat in_format  = format_of(dfb::in);
constexpr llk::DataFormat out_format = format_of(dfb::out);

constexpr const llk::Spec& in_tile  = llk::l1_spec<32, 32, in_format>;
constexpr const llk::Spec& out_tile = llk::l1_spec<32, 32, out_format>;

constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_tile, llk::copy_modifiers {}, llk::kernel_settings);
using Ring                            = llk::DestRing<llk::dst_spec<32, 32, dest_format>>;

template <class D>
inline auto unary_op(const D& d)
{
#if LLK2_UNARY_OP == 1
    return llk::vec_fill(d, static_cast<std::uint32_t>(get_arg(args::sfpu_scalar0)));
#elif LLK2_UNARY_OP == 2
    return llk::vec_hardtanh(d, static_cast<std::uint32_t>(get_arg(args::sfpu_scalar0)), static_cast<std::uint32_t>(get_arg(args::sfpu_scalar1)));
#elif LLK2_UNARY_OP == 3
    return llk::vec_silu(d);
#elif LLK2_UNARY_OP == 4
    return llk::vec_sin(d);
#else
    return llk::vec_cos(d);
#endif
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);

    for (std::uint32_t i = 0; i < num_tiles; ++i)
    {
        auto x = llk::wait_front<in_tile>(in);
        auto d = llk::reserve_back<Ring>();
        auto y = unary_op(llk::copy(x, d));
        auto o = llk::reserve_back<out_tile>(out);
        llk::pack(y, o);
        llk::release(o);
        llk::release(d);
        llk::release(x);
    }
}
