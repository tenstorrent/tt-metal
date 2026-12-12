// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 untilize kernel for the llk2::untilize tests (pattern "untilize"): each tile row of in0 (block tiles)
// becomes 32 row-major rows in c_16. Twin of untilize_op.cpp (1.0). One of:
//   (default)         llk::untilize<mods> of the whole tile row into a row-major tensor
//   block_ct < block  per row, block / block_ct calls on block_ct tiles each, into a column window of the row tensor
//   UNTILIZE_DEST     llk::copy of the row into a Dest ring tensor, then llk::pack<{.untilize = true}>
// Named args: num_blocks, block (harness), in0_format, out_format, block_ct (default block).
// Defines: LLK2_DEST_FP32; UNTILIZE_PLAIN (.fast = false); UNTILIZE_VIA_SRCA (.straight = false).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/untilize.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
#if defined(BLOCK_CT_ARG)
constexpr std::uint32_t block_ct = get_named_compile_time_arg_val("block_ct");
#else
constexpr std::uint32_t block_ct = block;
#endif
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

constexpr llk::untilize_modifiers make_mods() {
    llk::untilize_modifiers m{};
#ifdef UNTILIZE_PLAIN
    m.fast = false;
#endif
#ifdef UNTILIZE_VIA_SRCA
    m.straight = false;
#endif
    return m;
}
constexpr llk::untilize_modifiers mods = make_mods();

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * block_ct, in_format>;
constexpr const llk::Spec& out_spec = llk::l1_rows_spec<32, 32 * block, out_format>;

#ifdef UNTILIZE_DEST
constexpr llk::copy_modifiers copy_mods{};
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, copy_mods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * block, dest_format>;
using AccRing = llk::DestRing<acc_spec>;
#endif

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);
    static_assert(block % block_ct == 0, "block_ct divides block");

    for (std::uint32_t r = 0; r < num_blocks; ++r) {
#ifdef UNTILIZE_DEST
        auto x = llk::wait_front<in_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
        auto y = llk::copy<copy_mods>(x, acc);
        llk::release(x);
        auto o = llk::reserve_back<out_spec>(out);
        auto z = llk::pack<llk::pack_modifiers{.untilize = true}>(y, o);
        (void)z;
        llk::release(o);
        llk::release(y);
#else
        auto o = llk::reserve_back<out_spec>(out);
        for (std::uint32_t b = 0; b < block / block_ct; ++b) {
            auto x = llk::wait_front<in_spec>(in0);
            auto z = llk::untilize<mods>(x, llk::cols<block_ct>(o, b * block_ct));
            (void)z;
            llk::release(x);
        }
        llk::release(o);
#endif
    }
}
