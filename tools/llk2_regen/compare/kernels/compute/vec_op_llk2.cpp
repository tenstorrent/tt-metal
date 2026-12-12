// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 vec-op kernel for the llk2::vec tests (pattern "eltwise", 1 input): wait_front -> copy into a Dest ring
// tensor -> a vec_ call -> pack. Twin of vec_op.cpp (1.0).
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values), s0, s1 (FP32 bits).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); the function, one of VEC_SQUARE, VEC_FILL (and
// VEC_FILL_BITCAST, the same 2.0 call), VEC_CLAMP, VEC_ADD, VEC_MUL, VEC_GELU_TANH, VEC_RECIP, VEC_SILU;
//   VEC_LEFT_FACES  .region = LeftFaces
//   VEC_EVEN_COLUMNS .region = LeftFacesEvenColumns
//   VEC_RECIP_FAST  .form = Fast
//   VEC_PACK        .thread = Pack (the SFPU on the pack thread)
//   VEC_PER_TILE    one call per tile view (tile(y, i)), as 1.0 kernels call per Dest index
//   VEC_RUNTIME     one call on cols_up_to(y, 0, n), n the block size as a run-time value
//   COPY_VIA_SRCA   copy .straight = false (a Float32 input through SrcA, 1.0's Default unpack mode)
// The scalars go through an empty asm so the compiler sees run-time values, as the model's kernels pass them.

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
#ifdef VEC_EVEN_COLUMNS
    m.region = llk::VecRegion::LeftFacesEvenColumns;
#endif
#ifdef VEC_RECIP_FAST
    m.form = llk::VecForm::Fast;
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

inline std::uint32_t runtime(std::uint32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}

template <class T>
inline auto apply(const T& y, const std::uint32_t s0, const std::uint32_t s1) {
#if defined(VEC_SQUARE)
    (void)s0;
    (void)s1;
    return llk::vec_square<vmods>(y);
#elif defined(VEC_FILL) || defined(VEC_FILL_BITCAST)
    (void)s1;
    return llk::vec_fill<vmods>(y, s0);
#elif defined(VEC_CLAMP)
    return llk::vec_hardtanh<vmods>(y, s0, s1);
#elif defined(VEC_ADD)
    (void)s1;
    return llk::vec_add_scalar<vmods>(y, s0);
#elif defined(VEC_MUL)
    (void)s1;
    return llk::vec_mul_scalar<vmods>(y, s0);
#elif defined(VEC_GELU_TANH)
    (void)s0;
    (void)s1;
    return llk::vec_gelu_tanh<vmods>(y);
#elif defined(VEC_RECIP)
    (void)s0;
    (void)s1;
    return llk::vec_recip<vmods>(y);
#elif defined(VEC_SILU)
    (void)s0;
    (void)s1;
    return llk::vec_silu<vmods>(y);
#endif
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);
    const std::uint32_t s0 = runtime(get_named_compile_time_arg_val("s0"));
    const std::uint32_t s1 = runtime(get_named_compile_time_arg_val("s1"));

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
        auto y = llk::copy<cmods>(x, acc);
        llk::release(x);
#if defined(VEC_PER_TILE)
        for (std::uint32_t i = 0; i < block; ++i) {
            apply(llk::tile(y, i), s0, s1);
        }
        // The tile views' results are the SFPU's on the vec thread: y is too.
        auto z = llk::as_owned<vmods.thread, llk::Exu::Sfpu>(y);
#elif defined(VEC_RUNTIME)
        apply(llk::cols_up_to<block>(y, 0, runtime(block)), s0, s1);
        auto z = llk::as_owned<vmods.thread, llk::Exu::Sfpu>(y);
#else
        auto z = apply(y, s0, s1);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto p = llk::pack<llk::pack_modifiers{}>(z, o);
        (void)p;
        llk::release(o);
        llk::release(z);
    }
}
