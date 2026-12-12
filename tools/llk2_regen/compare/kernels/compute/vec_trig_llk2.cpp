// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 sin / cos kernel for the llk2::vec_trig tests (pattern "eltwise", 1 input): wait_front -> copy into a Dest
// ring tensor -> vec_sin (or vec_cos) -> pack. Twin of vec_trig.cpp (1.0).
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en);
//   VEC_COS         vec_cos instead of vec_sin
//   VEC_LEFT_FACES  .region = LeftFaces
//   VEC_PACK        .thread = Pack (the SFPU on the pack thread)
//   VEC_PER_TILE    one call per tile view (tile(y, i)), as 1.0 kernels call per Dest index
//   COPY_VIA_SRCA   copy .straight = false (a Float32 input through SrcA, 1.0's Default unpack mode)

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"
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

constexpr llk::vec_modifiers vec_mods() {
    llk::vec_modifiers m{};
#ifdef VEC_LEFT_FACES
    m.region = llk::VecRegion::LeftFaces;
#endif
#ifdef VEC_PACK
    m.thread = llk::Thread::Pack;
#endif
    return m;
}
constexpr llk::vec_modifiers vmods = vec_mods();

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * block, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, cmods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * block, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * block, out_format>;
using AccRing = llk::DestRing<acc_spec>;

template <const auto& D, class RD>
auto trig(const llk::Tensor<D, RD>& acc) {
#ifdef VEC_COS
    return llk::vec_cos<vmods>(acc);
#else
    return llk::vec_sin<vmods>(acc);
#endif
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
        auto y = llk::copy<cmods>(x, acc);
        llk::release(x);
#if defined(VEC_PER_TILE)
        for (std::uint32_t i = 0; i < block; ++i) {
            trig(llk::tile(y, i));
        }
        // The tile views' results are the SFPU's on the vec thread: y is too.
        auto z = llk::as_owned<vmods.thread, llk::Exu::Sfpu>(y);
#else
        auto z = trig(y);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto p = llk::pack<llk::pack_modifiers{}>(z, o);
        (void)p;
        llk::release(o);
        llk::release(z);
    }
}
