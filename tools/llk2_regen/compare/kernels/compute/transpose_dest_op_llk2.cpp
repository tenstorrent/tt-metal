// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 transpose_dest kernel for the llk2::transpose_dest tests (pattern "eltwise", 1 input): wait_front ->
// copy of the block into a Dest ring tensor -> transpose_dest of that tensor (every tile in place) -> pack.
// Twin of transpose_dest_op.cpp (1.0).
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); COPY_VIA_SRCA (copy .straight = false: Float32 through
// SrcA as Tf32, 1.0's Default mode); NO_TRANSPOSE (copy only); L1_TRANSPOSE (copy<{.transpose = true}> from L1
// instead of transpose_dest: a negative control for 32-bit data).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/transpose.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

constexpr llk::copy_modifiers make_mods() {
    llk::copy_modifiers m{};
#ifdef COPY_VIA_SRCA
    m.straight = false;
#endif
#ifdef L1_TRANSPOSE
    m.transpose = true;
#endif
    return m;
}
constexpr llk::copy_modifiers mods = make_mods();

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * block, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, mods, llk::kernel_settings);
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
        auto y = llk::copy<mods>(x, acc);
        llk::release(x);
#if defined(NO_TRANSPOSE) || defined(L1_TRANSPOSE)
        auto t = y;
#else
        auto t = llk::transpose_dest(y);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto z = llk::pack<llk::pack_modifiers{}>(t, o);
        (void)z;
        llk::release(o);
        llk::release(t);
    }
}
