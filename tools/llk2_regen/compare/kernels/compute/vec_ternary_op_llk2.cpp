// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 three-operand SFPU kernel for the llk2::vec_ternary tests (pattern "eltwise", 3 inputs). Per chunk: copy
// the in0, in1 and in2 tiles into three views of one Dest ring tensor, one vec_ call, pack the in0 view. Twin of
// vec_ternary_op.cpp (1.0).
// Named args: num_tiles (harness), chunk, value (addcmul's FP32 bits, laundered to a run-time value), in0_format,
// out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); the op, VT_ADDCMUL or VT_LERP;
//   VT_W_TILE     in2 is one tile (peeked once, never popped), copied into every tile of the third view
//   VT_PERMUTED   the views at in1 0.., in2 chunk.., in0 2*chunk.. (a above b and c)
//   VT_PACK       .thread = Pack
//   VT_SWAP_AB    2.0 computes f(in1, in0, in2) (a negative control)
//   VT_SWAP_AC    2.0 computes f(in2, in1, in0) (a negative control)
//   VT_SKIP_OP    no op: the copies and the pack only (timing attribution)
//   COPY_VIA_SRCA copy .straight = false (a Float32 input through SrcA, 1.0's Default unpack mode)

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec_ternary.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_tiles = get_named_compile_time_arg_val("num_tiles");
constexpr std::uint32_t chunk = get_named_compile_time_arg_val("chunk");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");
static_assert(num_tiles % chunk == 0, "the chunk divides the core's tiles");

constexpr llk::copy_modifiers copy_mods() {
    llk::copy_modifiers m{};
#ifdef COPY_VIA_SRCA
    m.straight = false;
#endif
    return m;
}
constexpr llk::copy_modifiers cmods = copy_mods();

constexpr llk::vec_modifiers vt_mods() {
    llk::vec_modifiers m{};
#ifdef VT_PACK
    m.thread = llk::Thread::Pack;
#endif
    return m;
}
constexpr llk::vec_modifiers vmods = vt_mods();

#ifdef VT_PERMUTED
constexpr std::uint32_t a0 = 2 * chunk, b0 = 0, c0 = chunk;
#else
constexpr std::uint32_t a0 = 0, b0 = chunk, c0 = 2 * chunk;
#endif

constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * chunk, in_format>;
constexpr const llk::Spec& w_spec = llk::l1_spec<32, 32, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, cmods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * 3 * chunk, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * chunk, out_format>;
using AccRing = llk::DestRing<acc_spec>;

template <class A, class B, class C>
inline auto apply(const A& a, const B& b, const C& c, const std::uint32_t value) {
#if defined(VT_SKIP_OP)
    (void)b, (void)c, (void)value;
    return a;
#else
#if defined(VT_SWAP_AB)
#define VT_ARGS b, a, c
#elif defined(VT_SWAP_AC)
#define VT_ARGS c, b, a
#else
#define VT_ARGS a, b, c
#endif
#if defined(VT_ADDCMUL)
    return llk::vec_addcmul<vmods>(VT_ARGS, value);
#elif defined(VT_LERP)
    (void)value;
    return llk::vec_lerp<vmods>(VT_ARGS);
#endif
#undef VT_ARGS
#endif
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    std::uint32_t value = get_named_compile_time_arg_val("value");
    asm volatile("" : "+r"(value));
    DataflowBuffer in0(0);
    DataflowBuffer in1(1);
    DataflowBuffer in2(2);
    DataflowBuffer out(16);
#ifdef VT_W_TILE
    const auto w = llk::peek_front<w_spec>(in2);
#endif

    for (std::uint32_t n = 0; n < num_tiles / chunk; ++n) {
        auto acc = llk::reserve_back<AccRing>();
        auto o = llk::reserve_back<out_spec>(out);
        auto x0 = llk::wait_front<in_spec>(in0);
        auto x1 = llk::wait_front<in_spec>(in1);
        auto ya = llk::copy<cmods>(x0, llk::cols<chunk>(acc, a0));
        auto yb = llk::copy<cmods>(x1, llk::cols<chunk>(acc, b0));
#ifdef VT_W_TILE
        static_assert(chunk == 1, "VT_W_TILE: one triple per chunk");
        auto yc = llk::copy<cmods>(w, llk::cols<chunk>(acc, c0));
#else
        auto x2 = llk::wait_front<in_spec>(in2);
        auto yc = llk::copy<cmods>(x2, llk::cols<chunk>(acc, c0));
        llk::release(x2);
#endif
        llk::release(x0);
        llk::release(x1);
        auto z = apply(ya, yb, yc, value);  // with VT_SWAP_*: the first argument's view, rewritten
        llk::pack<llk::pack_modifiers{}>(z, o);
        llk::release(o);
        llk::release(acc);
    }
}
