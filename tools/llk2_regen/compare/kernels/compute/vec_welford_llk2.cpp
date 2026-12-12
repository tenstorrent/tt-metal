// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 Welford kernel for the llk2::vec_welford tests (pattern "row_stats"). Twin of vec_welford.cpp (1.0): per
// tile row of in0, every tile transposed into a Dest ring tensor and folded into the statistics with vec_welford,
// then vec_welford_finalize; the two Float32 statistics tiles are packed.
// Dest: one ring tensor of block + 2 tiles: x (block tiles) then the stats (mean, M2).
// Named args: Ht, Wt (harness); in0_format, out_format; lut_words (WELFORD_LUT); start0; block (tiles per
// vec_welford call, divides Wt); start_skew, count_skew (added to the update starts and the finalize count; 0, the
// negative controls set them).
// Defines: LLK2_DEST_FP32 (must be 1); WELFORD_LUT, WELFORD_NO_TRANSPOSE, WELFORD_RESTORE, WELFORD_SAVE_STATE as in
// the 1.0 twin; WELFORD_NO_ACCUMULATE (negative control: every call starts from zero).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/sync.h"
#include "compute_api/vec_welford.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t Ht = get_named_compile_time_arg_val("Ht");
constexpr std::uint32_t Wt = get_named_compile_time_arg_val("Wt");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr std::uint32_t start0 = get_named_compile_time_arg_val("start0");
constexpr std::uint32_t start_skew = get_named_compile_time_arg_val("start_skew");
constexpr std::uint32_t count_skew = get_named_compile_time_arg_val("count_skew");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");
static_assert(Wt % block == 0, "block divides Wt");

#ifdef WELFORD_LUT
constexpr std::uint32_t lut_words = get_named_compile_time_arg_val("lut_words");
constexpr std::uint32_t cb_state = 2;
constexpr const llk::Spec& lut_spec = llk::l1_spec<32, lut_words / 32, llk::DataFormat::Float32>;
#else
constexpr std::uint32_t cb_state = 1;
#endif

constexpr llk::copy_modifiers x_mods() {
    llk::copy_modifiers m{};
#ifndef WELFORD_NO_TRANSPOSE
    m.transpose = true;
#endif
    m.straight = false;
    return m;
}
constexpr llk::copy_modifiers xmods = x_mods();
constexpr llk::copy_modifiers state_mods{.straight = false};  // 1.0's copy_tile of Float32: Default, through SrcA

constexpr const llk::Spec& row_spec = llk::l1_spec<32, 32 * Wt, in_format>;
constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * (block + 2), llk::DataFormat::Float32>;
constexpr const llk::Spec& state_spec = llk::l1_spec<32, 64, llk::DataFormat::Float32>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 64, out_format>;
using AccRing = llk::DestRing<acc_spec>;

#ifdef WELFORD_RESTORE
constexpr bool restore = true;
#else
constexpr bool restore = false;
#endif
#ifdef WELFORD_NO_ACCUMULATE
constexpr bool later_accumulate = false;
#else
constexpr bool later_accumulate = true;
#endif

// One vec_welford call, with the table or by division.
template <llk::vec_welford_modifiers M, class X, class S, class L>
inline auto update(const X& x, const S& stats, const L& lut, const std::uint32_t start) {
#ifdef WELFORD_LUT
    return llk::vec_welford<M>(x, stats, lut, start);
#else
    (void)lut;
    return llk::vec_welford<M>(x, stats, start);
#endif
}

template <class S, class L>
inline auto finalize(const S& stats, const L& lut, const std::uint32_t n) {
#ifdef WELFORD_LUT
    return llk::vec_welford_finalize(stats, lut, n);
#else
    (void)lut;
    return llk::vec_welford_finalize(stats, n);
#endif
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);
#ifdef WELFORD_LUT
    DataflowBuffer lut_buf(1);
    // Resident for the kernel, never popped; math reads it through the address unpack shares.
    const auto lut = llk::share_l1_address(llk::peek_front<lut_spec>(lut_buf));
#else
    const int lut = 0;
#endif
#ifdef WELFORD_RESTORE
    DataflowBuffer state_buf(cb_state);
    const auto state = llk::peek_front<state_spec>(state_buf);
#endif

    for (std::uint32_t r = 0; r < Ht; ++r) {
        auto row = llk::wait_front<row_spec>(in0);
        auto acc = llk::reserve_back<AccRing>();
        auto x = llk::cols<block>(acc, 0);
        auto stats0 = llk::cols<2>(acc, block);
#ifdef WELFORD_RESTORE
        auto stats_in = llk::copy<state_mods>(state, stats0);
#else
        auto stats_in = stats0;
#endif
        auto x0 = llk::copy<xmods>(llk::cols<block>(row, 0), x);
        auto stats = update<llk::vec_welford_modifiers{restore}>(x0, stats_in, lut, start0 + start_skew);
        for (std::uint32_t c = block; c < Wt; c += block) {
            // The SFPU is done reading x before the next copy overwrites it.
            llk::complete<llk::Thread::Math>(llk::as_owned<llk::Thread::Math, llk::Exu::Sfpu>(x));
            auto xc = llk::copy<xmods>(llk::cols<block>(row, c), x);
            stats = update<llk::vec_welford_modifiers{later_accumulate}>(xc, stats, lut, start0 + start_skew + 32 * c);
        }
#ifdef WELFORD_SAVE_STATE
        auto result = stats;
#else
        auto result = finalize(stats, lut, start0 + 32 * Wt + count_skew);
#endif
        auto o = llk::reserve_back<out_spec>(out);
        auto p = llk::pack<llk::pack_modifiers{}>(result, o);
        (void)p;
        llk::release(o);
        llk::release(acc);
        llk::release(row);
    }
}
