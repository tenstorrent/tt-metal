// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 add / sub / mul with broadcast for the op:llk2::eltwise_binary tests: twin of eltwise_binary_bcast.cpp.
// Each block of `block` tiles is an [rt, ct] tile grid (ct = block / rt). in1's operand per broadcast is a view of
// its block: none the block, Row its tile row 0, Col its tile column 0 (a window: tile rows ct apart), Scalar tile 0.
// Named args: num_blocks, block (harness), rt, in0_format, in1_format, out_format (tt-metal DataFormat values).
// Defines: OP_ADD (default) | OP_SUB | OP_MUL; BCAST_ROW | BCAST_COL | BCAST_SCALAR; LLK2_DEST_FP32 and
// LLK2_MATH_FIDELITY (the program's Dest mode and fidelity). Negative controls: NEG_SWAP (in1 OP in0),
// NEG_NO_BCAST (the whole in1 block, no broadcast, whatever BCAST_* says).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if defined(OP_SUB)
#define LLK2_OP llk::sub
#elif defined(OP_MUL)
#define LLK2_OP llk::mul
#else
#define LLK2_OP llk::add
#endif

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr std::uint32_t rt = get_named_compile_time_arg_val("rt");
constexpr std::uint32_t ct = block / rt;
static_assert(rt * ct == block, "rt must divide the block");

constexpr llk::DataFormat in0_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat in1_format = LLK2_FORMAT_ARG("in1_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");
constexpr llk::DataFormat dest_format = llk::dest_float_format(in0_format, llk::kernel_settings.dest_fp32);

constexpr const llk::Spec& in0_spec = llk::l1_spec<32 * rt, 32 * ct, in0_format>;
constexpr const llk::Spec& in1_spec = llk::l1_spec<32 * rt, 32 * ct, in1_format>;
constexpr const llk::Spec& acc_spec = llk::dst_spec<32 * rt, 32 * ct, dest_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32 * rt, 32 * ct, out_format>;
using AccRing = llk::DestRing<acc_spec>;

#if defined(NEG_NO_BCAST)
constexpr llk::Broadcast bcast = llk::Broadcast::None;
#elif defined(BCAST_ROW)
constexpr llk::Broadcast bcast = llk::Broadcast::Row;
#elif defined(BCAST_COL)
constexpr llk::Broadcast bcast = llk::Broadcast::Col;
#elif defined(BCAST_SCALAR)
constexpr llk::Broadcast bcast = llk::Broadcast::Scalar;
#else
constexpr llk::Broadcast bcast = llk::Broadcast::None;
#endif
constexpr llk::eltwise_binary_modifiers mods{bcast};

// in1's operand: the view its broadcast takes.
template <class T>
auto operand(const T& w) {
    if constexpr (bcast == llk::Broadcast::Row) {
        return llk::rows<1>(w, 0);
    } else if constexpr (bcast == llk::Broadcast::Col) {
        return llk::cols<1>(w, 0);
    } else if constexpr (bcast == llk::Broadcast::Scalar) {
        return llk::tile(w, 0);
    } else {
        return w;
    }
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer in1(1);
    DataflowBuffer out(16);

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in0_spec>(in0);
        auto w = llk::wait_front<in1_spec>(in1);
        auto acc = llk::reserve_back<AccRing>();
#if defined(NEG_SWAP)
        auto y = LLK2_OP<mods>(w, x, acc);
#else
        auto y = LLK2_OP<mods>(x, operand(w), acc);
#endif
        llk::release(x);
        llk::release(w);
        auto o = llk::reserve_back<out_spec>(out);
        llk::pack(y, o);
        llk::release(o);
        llk::release(y);
    }
}
