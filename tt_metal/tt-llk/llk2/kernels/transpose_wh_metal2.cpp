// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/kernel/compute/transpose_wh_metal2.cpp (width-height transpose of each tile), selected
// behind the LLK 2.0 switch by nlp_create_qkv_heads' program factory (llk2_datamove_select.hpp). Same DFB bindings
// (dfb::in, dfb::out), named compile-time arg NHtWt, runtime args and data movement; the factory adds LLK2_DEST_FP32
// and LLK2_MATH_FIDELITY.
//
// As 1.0: per tile wait one input tile, reserve one output tile, copy<{.transpose = true}> into a Dest section (1.0
// transpose_wh_init / transpose_tile: the faces transposed and swapped in the unpacker, an A2D copy in math), pack,
// give the section back, push, pop.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace
{

constexpr llk::DataFormat in_format  = llk2_datamove::format_of(dfb::in);
constexpr llk::DataFormat out_format = llk2_datamove::format_of(dfb::out);

constexpr llk::copy_modifiers transpose_mods {true, llk::Broadcast::None, true};
constexpr const llk::Spec& in_spec    = llk::l1_spec<32, 32, in_format>;
constexpr const llk::Spec& out_spec   = llk::l1_spec<32, 32, out_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, transpose_mods, llk::kernel_settings);
using AccRing                         = llk::DestRing<llk::dst_spec<32, 32, dest_format>>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    constexpr std::uint32_t NHtWt = get_arg(args::NHtWt);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    for (std::uint32_t n = 0; n < NHtWt; n++)
    {
        auto x   = llk::wait_front<in_spec>(dfb_in);
        auto o   = llk::reserve_back<out_spec>(dfb_out);
        auto acc = llk::reserve_back<AccRing>();
        auto y   = llk::copy<transpose_mods>(x, acc);
        auto p   = llk::pack(y, o);
        (void)p;
        llk::release(y);
        llk::release(o);
        llk::release(x);
    }
}
