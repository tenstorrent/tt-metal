// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/compute/eltwise_typecast.cpp, selected behind
// the LLK 2.0 switch by the typecast program factories (llk2_datamove_select.hpp). Same DFB bindings (dfb::in,
// dfb::out), named compile-time args (per_core_block_cnt, per_core_block_dim, in_data_format, out_data_format),
// runtime args and data movement; the factory adds LLK2_DEST_FP32, LLK2_MATH_FIDELITY and LLK2_SRC_UNPACK_TO_DEST.
//
// As 1.0's ckl::unary<Typecast<in, out>, input(PerTile wait / pop), output(PerOuter reserve / push)> over
// grid(per_core_block_cnt, per_core_block_dim): per block reserve per_core_block_dim output tiles; per tile wait one
// input tile, copy it into a Dest section (1.0 copy_tile: a Float32 input with UnpackToDestFp32 straight to Dest,
// otherwise through SrcA), vec_typecast<{.to = out_data_format}> (1.0 typecast_tile<in, out>), pack it into its slot,
// give the section back, pop the input tile; push the block.
// Ported pairs (1.0 needs a 32-bit Dest for these): Float32 -> Float16_b, Float16_b -> Float32, Float16_b -> UInt8.
// Not ported: OUT_SELF_LOOP (sharded output without a writer; not traced), which the factory keeps on 1.0.

#include <cstdint>
#include <utility>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/configured.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec_typecast.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifdef OUT_SELF_LOOP
#error "eltwise_typecast 2.0: OUT_SELF_LOOP is not ported (the factory keeps 1.0)"
#endif
#ifndef LLK2_SRC_UNPACK_TO_DEST
#error "eltwise_typecast 2.0: the factory sets LLK2_SRC_UNPACK_TO_DEST"
#endif

namespace
{

constexpr std::uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
constexpr std::uint32_t per_core_block_dim = get_arg(args::per_core_block_dim);
constexpr llk::DataFormat to_format        = static_cast<llk::DataFormat>(get_arg(args::out_data_format));
constexpr llk::DataFormat in_format        = llk2_datamove::format_of(dfb::in);
constexpr llk::DataFormat out_format       = llk2_datamove::format_of(dfb::out);
static_assert(static_cast<std::uint32_t>(in_format) == get_arg(args::in_data_format), "eltwise_typecast 2.0: the input buffer carries in_data_format");

constexpr llk::copy_modifiers copy_mods {false, llk::Broadcast::None, LLK2_SRC_UNPACK_TO_DEST != 0};
constexpr llk::typecast_modifiers typecast_mods {to_format, llk::Thread::Math};
// The same ops with the configuration kept (spec A1, scope form): every thread configures its ops once, up front.
constexpr llk::copy_modifiers copy_kept {false, llk::Broadcast::None, LLK2_SRC_UNPACK_TO_DEST != 0, false, true};
constexpr llk::typecast_modifiers typecast_kept {to_format, llk::Thread::Math, true};
constexpr llk::pack_modifiers pack_kept {.kept = true};

constexpr const llk::Spec& in_spec    = llk::l1_spec<32, 32, in_format>;
constexpr const llk::Spec& out_spec   = llk::l1_spec<32, 32 * per_core_block_dim, out_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, copy_mods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec   = llk::dst_spec<32, 32, dest_format>;
using AccRing                         = llk::DestRing<acc_spec>;
constexpr const llk::Spec& z_spec     = llk::spec_object<llk::with_format(acc_spec, to_format)>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);

    // 1.0's init order: each thread configures its ops before it waits for any data (copy: unpack and math; the
    // typecast's SFPU set-up keeps copy's configuration; pack), and the loop's calls keep that configuration.
    using OutRow = decltype(llk::reserve_back<out_spec>(out));
    llk::prepare_copy<copy_mods, in_spec, acc_spec>();
    llk::prepare_vec_typecast<typecast_mods, acc_spec>();
    llk::prepare_pack<llk::pack_modifiers {}, z_spec, llk::spec_of<decltype(llk::cols<1>(std::declval<const OutRow&>(), 0u))>>();

    for (std::uint32_t blk = 0; blk < per_core_block_cnt; ++blk)
    {
        auto o = llk::reserve_back<out_spec>(out);
        for (std::uint32_t i = 0; i < per_core_block_dim; ++i)
        {
            auto x   = llk::wait_front<in_spec>(in);
            auto acc = llk::reserve_back<AccRing>();
            auto y   = llk::copy<copy_kept>(x, acc);
            auto z   = llk::vec_typecast<typecast_kept>(y);
            auto p   = llk::pack<pack_kept>(z, llk::cols<1>(o, i));
            (void)p;
            llk::release(z);
            llk::release(x);
        }
        llk::release(o);
    }
}
