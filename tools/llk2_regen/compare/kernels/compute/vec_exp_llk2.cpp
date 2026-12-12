// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 exp kernel for the llk2::vec_exp tests (pattern "eltwise", 1 input): wait_front -> copy into a Dest ring
// tensor -> vec_exp -> pack. Twin of vec_exp.cpp (1.0); the same defines pick the form:
//   EXP_EXACT          .form = Exact; EXP_SCALE_EN=1: .input_scale = s; EXP_LEFT_FACES: .region = LeftFaces
//   EXP_FAST           .form = Fast, .clamp_input = false, .input_scale = s (math)
//   EXP_FAST_PACK      the same with .thread = Pack
//   EXP_FIRST_COLUMN   .form = Polynomial, .region = LeftFacesEvenColumns, .input_scale = s
//   EXP_ON_PACK        (with EXP_FIRST_COLUMN) .thread = Pack
//   VEC_PER_TILE       one call per tile view (tile(y, i)), as 1.0 kernels call per Dest index
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values), s (FP32 bits).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); COPY_VIA_SRCA: copy .straight = false.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifndef EXP_SCALE_EN
#define EXP_SCALE_EN 0
#endif

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr std::uint32_t s = get_named_compile_time_arg_val("s");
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

constexpr llk::vec_modifiers exp_mods() {
    llk::vec_modifiers m{};
#if defined(EXP_EXACT)
    m.form = llk::VecForm::Exact;
    if (EXP_SCALE_EN != 0) {
        m.input_scale = s;
    }
#ifdef EXP_LEFT_FACES
    m.region = llk::VecRegion::LeftFaces;
#endif
#elif defined(EXP_FAST) || defined(EXP_FAST_PACK)
    m.form = llk::VecForm::Fast;
    m.clamp_input = false;
    m.input_scale = s;
#ifdef EXP_FAST_PACK
    m.thread = llk::Thread::Pack;
#endif
#elif defined(EXP_FIRST_COLUMN)
    m.form = llk::VecForm::Polynomial;
    m.region = llk::VecRegion::LeftFacesEvenColumns;
    m.input_scale = s;
#ifdef EXP_ON_PACK
    m.thread = llk::Thread::Pack;
#endif
#endif
    return m;
}
constexpr llk::vec_modifiers emods = exp_mods();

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
        auto y = llk::copy<cmods>(x, acc);
        llk::release(x);
#if defined(VEC_PER_TILE)
        for (std::uint32_t i = 0; i < block; ++i) {
            llk::vec_exp<emods>(llk::tile(y, i));
        }
        auto z = llk::as_owned<emods.thread, llk::Exu::Sfpu>(y);
#else
        auto z = llk::vec_exp<emods>(y);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto p = llk::pack<llk::pack_modifiers{}>(z, o);
        (void)p;
        llk::release(o);
        llk::release(z);
    }
}
