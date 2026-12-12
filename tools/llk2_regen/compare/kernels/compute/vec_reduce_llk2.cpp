// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 SFPU row reduce kernel for the llk2::vec_reduce tests (pattern "eltwise", 1 input): wait_front -> copy into
// a Dest ring tensor -> vec_reduce -> pack. Twin of vec_reduce.cpp (1.0); the same defines pick the kind:
//   REDUCE_SUM       .kind = Sum (else Max)
//   VEC_PER_TILE     the block as one tile row [1, block], one vec_reduce per tile view (tile(y, i)), as 1.0 and SDPA
//                    call per Dest index; else the block as one tile column [block, 1] and one vec_reduce call
//   NO_REDUCE        (negative control) no vec_reduce: the copy is packed as is
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); COPY_VIA_SRCA: copy .straight = false (1.0 Default unpack).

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

#ifdef REDUCE_SUM
constexpr auto rmods = llk::reduce_modifiers{llk::ReduceKind::Sum};
#else
constexpr auto rmods = llk::reduce_modifiers{llk::ReduceKind::Max};
#endif

#ifdef VEC_PER_TILE
constexpr std::uint32_t rows = 32;
constexpr std::uint32_t cols = 32 * block;
#else
constexpr std::uint32_t rows = 32 * block;
constexpr std::uint32_t cols = 32;
#endif

constexpr const llk::Spec& in_spec = llk::l1_spec<rows, cols, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, cmods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<rows, cols, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<rows, cols, out_format>;
using AccRing = llk::DestRing<acc_spec>;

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
#if defined(NO_REDUCE)
        auto z = y;
#elif defined(VEC_PER_TILE)
        for (std::uint32_t i = 0; i < block; ++i) {
            llk::vec_reduce<rmods>(llk::tile(y, i));
        }
        auto z = llk::as_owned<llk::Thread::Math, llk::Exu::Sfpu>(y);
#else
        auto z = llk::vec_reduce<rmods>(y);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto p = llk::pack<llk::pack_modifiers{}>(z, o);
        (void)p;
        llk::release(o);
        llk::release(z);
    }
}
