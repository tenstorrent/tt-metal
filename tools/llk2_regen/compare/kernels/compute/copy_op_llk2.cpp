// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 copy-op kernel for the llk2::copy tests (pattern "eltwise", 1 input): wait_front -> copy<mods> of the
// block into a Dest ring tensor -> pack. Twin of copy_op.cpp (1.0).
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); COPY_TRANSPOSE (.transpose); BCAST_ROW / BCAST_COL /
// BCAST_SCALAR (.bcast); COPY_VIA_SRCA (.straight = false: a 32-bit input through SrcA as Tf32, 1.0's Default
// mode); SEED_WITHIN_FACE (copy's plan with the unpacker's within-face transpose and no face swap: the stream
// SDPA's reduce seed needs; no Compute API modifier, the plan is edited here).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

constexpr llk::copy_modifiers make_mods() {
    llk::copy_modifiers m{};
#ifdef COPY_TRANSPOSE
    m.transpose = true;
#endif
#if defined(BCAST_ROW)
    m.bcast = llk::Broadcast::Row;
#elif defined(BCAST_COL)
    m.bcast = llk::Broadcast::Col;
#elif defined(BCAST_SCALAR)
    m.bcast = llk::Broadcast::Scalar;
#endif
#ifdef COPY_VIA_SRCA
    m.straight = false;
#endif
    return m;
}
constexpr llk::copy_modifiers mods = make_mods();

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * block, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, mods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * block, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * block, out_format>;
using AccRing = llk::DestRing<acc_spec>;

#ifdef SEED_WITHIN_FACE
constexpr llk::Plan make_seed_plan() {
    llk::Plan p = llk::resolved<llk::copy_op, in_spec, acc_spec, mods>.plan;
    p.in0.transpose_faces = true;
    return p;
}
constexpr llk::Plan seed_plan = make_seed_plan();
constexpr llk::Work seed_work = llk::resolved<llk::copy_op, in_spec, acc_spec, mods>.work;
#endif

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
#ifdef SEED_WITHIN_FACE
        const auto counts = llk::work_counts<seed_work>(x, acc);
        llk::llk_lib::unpack<llk::Thread::Unpack, seed_plan>(counts, x.address);
        llk::llk_lib::copy<llk::Thread::Math, seed_plan>(counts, acc.address);
        auto y = llk::as_owned<llk::Thread::Math, llk::Exu::Fpu>(acc);
#else
        auto y = llk::copy<mods>(x, acc);
#endif
        llk::release(x);
        auto o = llk::reserve_back<out_spec>(out);
        auto z = llk::pack<llk::pack_modifiers{}>(y, o);
        (void)z;
        llk::release(o);
        llk::release(y);
    }
}
