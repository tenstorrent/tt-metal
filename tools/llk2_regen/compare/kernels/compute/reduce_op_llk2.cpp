// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of reduce_op.cpp (pattern "reduce_row"): per group of rows, wait_front -> llk::reduce into a Dest
// ring tensor -> pack.
// Named args: Ht, Wt, group, n_skip (as reduce_op.cpp), in0_format, scaler_format, prev_format, out_format
// (tt-metal DataFormat values). Defines: LLK2_DEST_FP32, LLK2_MATH_FIDELITY (must match the config); REDUCE_MAX or
// REDUCE_SUM (.kind); SEED (Max: the running max from in2 = c_2, reduce's seed form); RUNTIME_N (the row length
// Wt - n_skip as a run-time count: cols_up_to<Wt>; without it n_skip must be 0).

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t Ht = get_named_compile_time_arg_val("Ht");
constexpr std::uint32_t Wt = get_named_compile_time_arg_val("Wt");
constexpr std::uint32_t group = get_named_compile_time_arg_val("group");
constexpr std::uint32_t n_skip = get_named_compile_time_arg_val("n_skip");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat scaler_format = LLK2_FORMAT_ARG("scaler_format");
constexpr llk::DataFormat prev_format = LLK2_FORMAT_ARG("prev_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");
static_assert(Ht % group == 0, "group divides the rows per core");

#if defined(REDUCE_MAX)
constexpr llk::reduce_modifiers mods{llk::ReduceKind::Max};
#elif defined(REDUCE_SUM)
constexpr llk::reduce_modifiers mods{llk::ReduceKind::Sum};
#else
#error "define REDUCE_MAX or REDUCE_SUM"
#endif

constexpr const llk::Spec& in_spec = llk::l1_spec<32 * group, 32 * Wt, in_format>;
constexpr const llk::Spec& scaler_spec = llk::l1_spec<32, 32, scaler_format>;
constexpr const llk::Spec& prev_spec = llk::l1_spec<32 * group, 32, prev_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32 * group, 32, out_format>;
using AccRing = llk::DestRing<llk::dst_spec<32 * group, 32, llk::kernel_dest_format>>;

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer scaler_buf(1);
    DataflowBuffer out(16);
#ifdef SEED
    DataflowBuffer prev_buf(2);
#endif
    const std::uint32_t n = get_arg_val<std::uint32_t>(1) - n_skip;  // the row length, at run time
#ifndef RUNTIME_N
    static_assert(n_skip == 0, "a shorter row needs RUNTIME_N");
    (void)n;
#endif

    auto scaler = llk::peek_front<scaler_spec>(scaler_buf);  // the scaler stays for the whole kernel
    for (std::uint32_t g = 0; g < Ht / group; ++g) {
#ifdef SEED
        auto prev = llk::wait_front<prev_spec>(prev_buf);
#endif
        auto x = llk::wait_front<in_spec>(in0);
#ifdef RUNTIME_N
        const auto row = llk::cols_up_to<Wt>(x, 0, n);
#else
        const auto& row = x;
#endif
#ifdef SEED
        auto y = llk::reduce<mods>(row, scaler, prev, llk::reserve_back<AccRing>());
        llk::release(prev);
#else
        auto y = llk::reduce<mods>(row, scaler, llk::reserve_back<AccRing>());
#endif
        llk::release(x);
        auto o = llk::reserve_back<out_spec>(out);
        llk::pack(y, o);
        llk::release(o);
        llk::release(y);
    }
}
