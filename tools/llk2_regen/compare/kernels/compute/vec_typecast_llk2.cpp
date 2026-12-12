// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 typecast kernel for the llk2::vec_typecast tests (pattern "eltwise", 1 input): wait_front -> copy into a
// Dest ring tensor -> vec_typecast<{.to = out_format}> -> pack. Twin of vec_typecast.cpp (1.0).
//   TC_TO           .to = TC_TO (a DataFormat value) instead of out_format (pack then converts to out_format)
//   VEC_PACK        .thread = Pack
//   VEC_PER_TILE    one call per tile view (tile(y, i)), as 1.0 calls typecast_tile per Dest index
//   NEG_SKIP        (negative control) no vec_typecast: pack the copy as it is
//   NEG_DOUBLE      (negative control) vec_mul_scalar by 2 before the typecast
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must be 1: typecast needs a 32-bit Dest); COPY_VIA_SRCA: copy .straight = false.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"
#include "compute_api/vec_typecast.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

constexpr llk::copy_modifiers copy_mods() {
    llk::copy_modifiers m{};
#ifdef COPY_VIA_SRCA
    m.straight = false;
#endif
    return m;
}
constexpr llk::copy_modifiers cmods = copy_mods();

constexpr llk::typecast_modifiers typecast_mods() {
    llk::typecast_modifiers m{};
#ifdef TC_TO
    m.to = static_cast<llk::DataFormat>(TC_TO);
#else
    m.to = out_format;
#endif
#ifdef VEC_PACK
    m.thread = llk::Thread::Pack;
#endif
    return m;
}
constexpr llk::typecast_modifiers tmods = typecast_mods();

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * block, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, cmods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * block, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * block, out_format>;
using AccRing = llk::DestRing<acc_spec>;

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
        auto y0 = llk::copy<cmods>(x, acc);
        llk::release(x);
#if defined(NEG_DOUBLE)
        auto y = llk::vec_mul_scalar(y0, 0x40000000u);  // x * 2
#else
        auto& y = y0;
#endif
#if defined(NEG_SKIP)
        auto& z = y;
#elif defined(VEC_PER_TILE)
        for (std::uint32_t i = 0; i < block; ++i) {
            llk::vec_typecast<tmods>(llk::tile(y, i));
        }
        auto z = llk::as_format<tmods.to>(llk::as_owned<tmods.thread, llk::Exu::Sfpu>(y));
#else
        auto z = llk::vec_typecast<tmods>(y);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto p = llk::pack<llk::pack_modifiers{}>(z, o);
        (void)p;
        llk::release(o);
        llk::release(z);
    }
}
