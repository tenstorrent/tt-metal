// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's untilize_metal2.cpp (data_movement/untilize/device/kernels/compute/): the same named args
// (per_core_block_cnt, per_core_block_tile_cnt), bindings (dfb::src, dfb::out), no run-time args, and the same CB
// traffic: per block, wait for and pop per_core_block_tile_cnt pages of src, reserve and push as many of out (R-12).
//
// The 1.0 kernel runs compute_kernel_lib::untilize, which on Blackhole takes fast_untilize for BF16 blocks of 2 or more
// 32x32 tiles. Those blocks of 2, 3 or 4 tiles (bert_tiny: 2 and 4) run here on llk::untilize (compute_api/untilize.h,
// the same Dest layout, moves and PACRs, bit for bit); every other variant (one tile, wider rows, other formats, a
// 32-bit Dest) is the original kernel, included below. One body for the three threads: no init, uninit or reconfig
// (R-05), one untilize call per block (its pack is the block's whole page group, R-06), src waited for inside the op
// after its unpack configure (R-07), and the Dest section packed and released every block (R-08).

#include <cstdint>

#include "experimental/kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/llk2_kernel_args.h"  // LLK2_CB_ID_FORMAT

namespace untilize_overlay {

constexpr std::uint32_t src_id = static_cast<std::uint32_t>(dfb::src);
constexpr std::uint32_t out_id = static_cast<std::uint32_t>(dfb::out);

#if defined(UCK_CHLKC_PACK)
constexpr bool tiles_32x32 = pack_tile_r_dim[src_id] == 32 && pack_tile_c_dim[src_id] == 32 &&
                             pack_tile_r_dim[out_id] == 32 && pack_tile_c_dim[out_id] == 32;
#else
constexpr bool tiles_32x32 = unpack_tile_r_dim[src_id] == 32 && unpack_tile_c_dim[src_id] == 32 &&
                             unpack_tile_r_dim[out_id] == 32 && unpack_tile_c_dim[out_id] == 32;
#endif

}  // namespace untilize_overlay

// The original, for the variants the port does not cover: its kernel_main under another name.
#define kernel_main untilize_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp"
#undef kernel_main

#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/untilize.h"

namespace untilize_overlay {

constexpr std::uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
constexpr std::uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);

constexpr llk::L1Format src_format = LLK2_CB_ID_FORMAT(src_id);
constexpr llk::L1Format out_format = LLK2_CB_ID_FORMAT(out_id);

// What llk::untilize takes (compute_api/untilize.h); 1.0 takes fast_untilize for the same blocks.
constexpr bool ported = per_core_block_tile_cnt >= 2 && per_core_block_tile_cnt <= 4 && tiles_32x32 &&
                        src_format.format == DataFormat::Float16_b && !src_format.unpack_to_dest &&
                        out_format.format == DataFormat::Float16_b && !llk::kernel_settings.dest_fp32;

// A block of Tiles tiles of one tile row, in L1, BF16; templates, so that a variant that is not ported never builds them.
template <std::uint32_t Tiles>
inline constexpr const auto& block_spec =
    llk::l1_spec<llk::default_tile_dim, Tiles * llk::default_tile_dim, DataFormat::Float16_b>;
using UntilizeRing = llk::DestRing<llk::untilize_dest_spec>;

template <std::uint32_t Tiles>
inline __attribute__((always_inline)) void run() {
    DataflowBuffer src(dfb::src);
    DataflowBuffer out(dfb::out);
    for (std::uint32_t block = 0; block < per_core_block_cnt; ++block) {
        const auto x = llk::wait_front_deferred<block_spec<Tiles>>(src);
        const auto acc = llk::reserve_back<UntilizeRing>();
        llk::release(llk::untilize(x, acc, llk::reserve_back<block_spec<Tiles>>(out)));  // pushes the block's rows
        llk::release(x);                                                                  // pops its tiles
        llk::release(acc);
    }
}

}  // namespace untilize_overlay

void kernel_main() {
    if constexpr (untilize_overlay::ported) {
        untilize_overlay::run<untilize_overlay::per_core_block_tile_cnt>();
    } else {
        untilize_llk1_kernel_main();
    }
}
