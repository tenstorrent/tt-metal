// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// lean_pack_compute — raw-LLK gen_typecast compute (bake-off candidate, Perf round 3).
//
// Helper bypassed: compute_kernel_lib::eltwise_chain (CopyTile -> TypecastNF -> PackTile, Upfront wait / AtEnd pop,
// Upfront reserve / AtEnd push). Same LLK calls per tile (copy_tile, element exec, pack_tile); only the ORDER of the
// pack-thread tail and the dead inits change. Mechanisms (selected by the including kernel's macros):
//   LPC_PUSH_EARLY      : cb_push_back(cb_out) is issued BEFORE tile_regs_release. The push's STOREREG of
//                         tiles_received sits behind STALLWAIT(PACK) in the pack thread's Tensix queue; with the
//                         chain's AtEnd push it also sits behind the release's STALLWAIT(MATH,PACK) + ZEROACC
//                         (dest half clear) + SEMGET, so the writer sees the tile later. The block is always one
//                         DEST window here (block_tiles <= 4 <= DEST half capacity), so pushing after the window's
//                         pack is exactly AtEnd semantics for the CB.
//   LPC_SKIP_NOOP_INIT  : packer-only arms (typecast_tile emits nothing) skip typecast_tile_init (dead SFPU
//                         config / addr-mod programming on TRISC1).
//   LPC_POP_EARLY       : cb_pop_front(cb_in) right after tile_regs_commit (frees input slot earlier; not on the
//                         critical path of 1-block cells).
// Precision contract untouched: same compute config (fp32_dest_acc_en, bfp8_pack_precise, approx), same CB formats,
// same conversion calls; output is bit-identical by construction (only instruction order / dead inits differ).
#pragma once

#include <cstdint>
#include <type_traits>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "gen_typecast_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "gen_typecast_sfpu_elements.hpp"

#ifndef LPC_PUSH_EARLY
#define LPC_PUSH_EARLY 0
#endif
#ifndef LPC_SKIP_NOOP_INIT
#define LPC_SKIP_NOOP_INIT 0
#endif
// Ablations (timing only, output NOT correct): LPC_ABL_NOCOPY skips copy_tile, LPC_ABL_NOPACK skips pack_tile,
// LPC_ABL_NOTILE skips the whole DEST window (compute only does the CB handshakes).
#ifndef LPC_ABL_NOCOPY
#define LPC_ABL_NOCOPY 0
#endif
#ifndef LPC_ABL_NOPACK
#define LPC_ABL_NOPACK 0
#endif
#ifndef LPC_ABL_NOTILE
#define LPC_ABL_NOTILE 0
#endif
#ifndef LPC_POP_EARLY
#define LPC_POP_EARLY 0
#endif

namespace lpc {
constexpr uint32_t df_bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t df_fp32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t df_bf8b = static_cast<uint32_t>(DataFormat::Bfp8_b);
// Pairs for which typecast_tile<in,out> (WH/BH) emits no instruction: the unpacker / packer converts.
constexpr bool sfpu_noop(uint32_t i, uint32_t o) {
    return (i == df_bf16 && o == df_fp32) || (i == df_bf16 && o == df_bf8b) || (i == df_fp32 && o == df_bf8b) ||
           (i == df_bf8b && (o == df_bf16 || o == df_fp32));
}
}  // namespace lpc

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t NF = get_compile_time_arg_val(3);
    const uint32_t core_tiles = get_arg_val<uint32_t>(0);

    using namespace compute_kernel_lib;
#if defined(G6_IN_DF)
    constexpr uint32_t in_df = static_cast<uint32_t>(G6_IN_DF);
#else
    constexpr uint32_t in_df = static_cast<uint32_t>(dfb_l1_format<cb_in>());
#endif
#if defined(G6_OUT_DF)
    constexpr uint32_t out_df = static_cast<uint32_t>(G6_OUT_DF);
#else
    constexpr uint32_t out_df = static_cast<uint32_t>(dfb_l1_format<cb_out>());
#endif
    constexpr bool int32_to_bf16 =
        in_df == static_cast<uint32_t>(DataFormat::Int32) && out_df == static_cast<uint32_t>(DataFormat::Float16_b);
    using Element = std::conditional_t<int32_to_bf16, Int32ToBf16Rne<NF>, TypecastNF<in_df, out_df, NF>>;
    constexpr bool noop = !int32_to_bf16 && lpc::sfpu_noop(in_df, out_df);
    // DEST half capacity (SyncHalf): 4 tiles with 32-bit DEST, 8 with 16-bit.
    constexpr uint32_t dest_cap = DST_ACCUM_MODE ? 4 : 8;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    if constexpr (!(LPC_SKIP_NOOP_INIT && noop)) {
        Element::init();
    }

    G6_ZONE("CONVERT");
    for (uint32_t done = 0; done < core_tiles; done += block_tiles) {
        const uint32_t n = (core_tiles - done < block_tiles) ? (core_tiles - done) : block_tiles;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_out, n);
        for (uint32_t s = 0; s < n && !LPC_ABL_NOTILE; s += dest_cap) {
            const uint32_t m = (n - s < dest_cap) ? (n - s) : dest_cap;
            const bool last_window = s + m == n;
            tile_regs_acquire();
            for (uint32_t i = 0; i < m; ++i) {
                if constexpr (!LPC_ABL_NOCOPY) {
                    copy_tile(cb_in, s + i, i);
                }
                if constexpr (!noop) {
                    Element::exec_impl(i);
                }
            }
            tile_regs_commit();
            if constexpr (LPC_POP_EARLY) {
                if (last_window) {
                    cb_pop_front(cb_in, n);
                }
            }
            tile_regs_wait();
            for (uint32_t i = 0; i < m && !LPC_ABL_NOPACK; ++i) {
                pack_tile(i, cb_out);
            }
            if constexpr (LPC_PUSH_EARLY) {
                if (last_window) {
                    cb_push_back(cb_out, n);
                }
            }
            tile_regs_release();
        }
        if constexpr (!LPC_POP_EARLY) {
            cb_pop_front(cb_in, n);
        }
        if constexpr (!LPC_PUSH_EARLY || LPC_ABL_NOTILE) {
            cb_push_back(cb_out, n);
        }
    }
}
