// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 tilize-op kernel for the llk2::tilize tests (pattern "eltwise", 1 input, block = the row's width in
// tiles): wait_front of one row-major tile row -> per chunk, tilize<mods>(cols<N>(rows, c0), acc) into a Dest ring
// tensor -> pack into the chunk's tiles of the output. Twin of tilize_op.cpp (1.0).
// Chunks: the fast plan (bf16, not TILIZE_EXACT) as 1.0's fast_tilize_block splits a row (4s, then 2 + 3 for 5);
// the exact plan as many tiles as a Dest section holds.
// Named args: num_blocks, block (harness), in0_format, out_format (tt-metal DataFormat values).
// Defines: LLK2_DEST_FP32 (must match fp32_dest_acc_en); TILIZE_EXACT (.exact: 1.0's tilize_block for bf16).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/tilize.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace {

constexpr std::uint32_t num_blocks = get_named_compile_time_arg_val("num_blocks");
constexpr std::uint32_t block = get_named_compile_time_arg_val("block");
constexpr llk::DataFormat in_format = LLK2_FORMAT_ARG("in0_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

#ifdef TILIZE_EXACT
constexpr llk::tilize_modifiers mods{true};
#else
constexpr llk::tilize_modifiers mods{};
#endif

constexpr const llk::Spec& in_spec = llk::l1_rows_spec<32, 32 * block, in_format>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32 * block, out_format>;

constexpr bool fast = !mods.exact && in_format == llk::DataFormat::Float16_b && block > 1;
constexpr std::uint32_t section_tiles = llk::llk_lib::dest_section_space / 64;

// One chunk of N tiles from tile column c0.
template <std::uint32_t N, class X, class O>
inline void chunk(const X& x, const O& o, const std::uint32_t c0) {
    constexpr llk::Spec view = llk::narrowed(X::spec, llk::Cols, N);
    constexpr llk::DataFormat dest_format = llk::tilize_dest_format(view, mods, llk::kernel_settings);
    using Ring = llk::DestRing<llk::dst_spec<32, 32 * N, dest_format>>;
    auto acc = llk::reserve_back<Ring>();
    auto t = llk::tilize<mods>(llk::cols<N>(x, c0), acc);
    auto z = llk::pack<llk::pack_modifiers{}>(t, llk::cols<N>(o, c0));
    (void)z;
    llk::release(t);
}

template <class X, class O>
inline void tilize_row(const X& x, const O& o) {
    if constexpr (fast) {
        // 1.0's fast_tilize_block: chunks of 4 while more than 5 remain, then 2 + 3 for 5, else the rest.
        constexpr std::uint32_t fours = block > 5 ? (block - 5 + 3) / 4 : 0;
        constexpr std::uint32_t tail = block - 4 * fours;
        if constexpr (fours != 0) {  // (a plain loop would instantiate chunk<4> on a 2- or 3-tile row)
            for (std::uint32_t k = 0; k < fours; k++) {
                chunk<4>(x, o, 4 * k);
            }
        }
        if constexpr (tail == 5) {
            chunk<2>(x, o, 4 * fours);
            chunk<3>(x, o, 4 * fours + 2);
        } else {
            chunk<tail>(x, o, 4 * fours);
        }
    } else {
        constexpr std::uint32_t n = block < section_tiles ? block : section_tiles;
        constexpr std::uint32_t full = block / n;
        constexpr std::uint32_t tail = block % n;
        for (std::uint32_t k = 0; k < full; k++) {
            chunk<n>(x, o, n * k);
        }
        if constexpr (tail != 0) {
            chunk<tail>(x, o, n * full);
        }
    }
}

}  // namespace

void kernel_main() {
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer in0(0);
    DataflowBuffer out(16);

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        auto x = llk::wait_front<in_spec>(in0);
        auto o = llk::reserve_back<out_spec>(out);
        tilize_row(x, o);
        llk::release(o);
        llk::release(x);
    }
}
