// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 two-operand SFPU kernel for the llk2::vec_binary tests (pattern "eltwise", 2 inputs). Per chunk: copy the
// in0 tiles and the in1 tiles into two views of one Dest ring tensor, one vec_ call, pack the in0 view. Twin of
// vec_binary_op.cpp (1.0).
// Named args: num_tiles (harness), chunk, in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); the op, one of VB_ADD, VB_SUB, VB_MUL, VB_MAX;
//   VB_ROUND_NE     .round = NearestEven
//   VB_BCAST_COL    .bcast = Col: in1 is one tile (peeked once, never popped) copied after the chunk's in0 tiles,
//                   one call on cols<chunk>(acc, 0) and the column tile
//   VB_INTERLEAVED  pair j at tiles 2j (in0) and 2j+1 (in1), one call per pair on tile views
//   VB_B_FIRST      in1's view before in0's (b at lower Dest rows than a)
//   VB_PACK         .thread = Pack
//   VB_SWAP         2.0 computes in1 OP in0 (a negative control)
//   VB_COL_AS_FULL  with VB_BCAST_COL: no broadcast, the column tile used as a full tile (a negative control)
//   COPY_VIA_SRCA   copy .straight = false (a Float32 input through SrcA, 1.0's Default unpack mode)

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec_binary.h"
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

constexpr llk::vec_binary_modifiers vb_mods() {
    llk::vec_binary_modifiers m{};
#if defined(VB_BCAST_COL) && !defined(VB_COL_AS_FULL)
    m.bcast = llk::Broadcast::Col;
#endif
#ifdef VB_PACK
    m.thread = llk::Thread::Pack;
#endif
#ifdef VB_ROUND_NE
    m.round = llk::Rounding::NearestEven;
#endif
    return m;
}
constexpr llk::vec_binary_modifiers vmods = vb_mods();

#ifdef VB_BCAST_COL
constexpr std::uint32_t ring_tiles = chunk + 1;
#else
constexpr std::uint32_t ring_tiles = 2 * chunk;
#endif
constexpr const llk::Spec& in_spec = llk::l1_spec<32, 32 * chunk, in_format>;
constexpr const llk::Spec& col_spec = llk::l1_spec<32, 32, in_format>;
constexpr llk::DataFormat dest_format = llk::copy_dest_format(in_spec, cmods, llk::kernel_settings);
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * ring_tiles, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * chunk, out_format>;
using AccRing = llk::DestRing<acc_spec>;

template <class A, class B>
inline auto apply(const A& a, const B& b) {
#ifdef VB_SWAP
#define VB_ARGS b, a
#else
#define VB_ARGS a, b
#endif
#if defined(VB_ADD)
    return llk::vec_add<vmods>(VB_ARGS);
#elif defined(VB_SUB)
    return llk::vec_sub<vmods>(VB_ARGS);
#elif defined(VB_MUL)
    return llk::vec_mul<vmods>(VB_ARGS);
#elif defined(VB_MAX)
    return llk::vec_max<vmods>(VB_ARGS);
#endif
#undef VB_ARGS
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer in1(1);
    DataflowBuffer out(16);
#ifdef VB_BCAST_COL
    const auto col = llk::peek_front<col_spec>(in1);
#endif

    for (std::uint32_t n = 0; n < num_tiles / chunk; ++n) {
        auto acc = llk::reserve_back<AccRing>();
        auto o = llk::reserve_back<out_spec>(out);
        auto x0 = llk::wait_front<in_spec>(in0);
#if defined(VB_BCAST_COL)
        auto ya = llk::copy<cmods>(x0, llk::cols<chunk>(acc, 0));
        llk::release(x0);
        auto yb = llk::copy<cmods>(col, llk::tile(acc, chunk));
#ifdef VB_COL_AS_FULL
        for (std::uint32_t j = 0; j < chunk; ++j) {
            apply(llk::tile(ya, j), yb);
        }
        auto z = llk::as_owned<vmods.thread, llk::Exu::Sfpu>(ya);
#else
        auto z = apply(ya, yb);
#endif
        llk::pack<llk::pack_modifiers{}>(z, o);
#elif defined(VB_INTERLEAVED)
        auto x1 = llk::wait_front<in_spec>(in1);
        for (std::uint32_t j = 0; j < chunk; ++j) {
            llk::copy<cmods>(llk::tile(x0, j), llk::tile(acc, 2 * j));
            llk::copy<cmods>(llk::tile(x1, j), llk::tile(acc, 2 * j + 1));
        }
        llk::release(x0);
        llk::release(x1);
        auto y = llk::as_owned<llk::Thread::Math, llk::Exu::Fpu>(acc);
        for (std::uint32_t j = 0; j < chunk; ++j) {
            apply(llk::tile(y, 2 * j), llk::tile(y, 2 * j + 1));
        }
        // The tile views' results are the SFPU's on the vec thread: the tensor is too.
        auto z = llk::as_owned<vmods.thread, llk::Exu::Sfpu>(y);
        for (std::uint32_t j = 0; j < chunk; ++j) {
            llk::pack<llk::pack_modifiers{}>(llk::tile(z, 2 * j), llk::tile(o, j));
        }
#else
#ifdef VB_B_FIRST
        constexpr std::uint32_t a0 = chunk, b0 = 0;
#else
        constexpr std::uint32_t a0 = 0, b0 = chunk;
#endif
        auto x1 = llk::wait_front<in_spec>(in1);
        auto ya = llk::copy<cmods>(x0, llk::cols<chunk>(acc, a0));
        auto yb = llk::copy<cmods>(x1, llk::cols<chunk>(acc, b0));
        llk::release(x0);
        llk::release(x1);
        auto z = apply(ya, yb);  // with VB_SWAP: yb = yb OP ya, packed
        llk::pack<llk::pack_modifiers{}>(z, o);
#endif
        llk::release(o);
        llk::release(acc);
    }
}
