// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// all_to_all_matmul converse (in_dim=2 -> out_dim=1) worker compute.
//
// Per head, per mt block:
//   tilize_attn_block : cb_attn_rm (mt_rows x Kt bf16 RM tile-pages) -> cb_attn_tiled
//   matmul_head_block : [mt_rows x Kt] @ W[h] [Kt x Nt] -> cb_out (mt_rows x Nt bf8_b), K in one
//                       block (accumulated in DEST); W retained across the head's blocks
// After the head's last block: release_weight_block (cb_pop_front of W).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "api/compute/matmul.h"
#ifdef ARCH_BLACKHOLE
#include "api/compute/experimental/matmul_specialized.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/zones.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/converse_args.hpp"

namespace args = all_to_all_matmul_converse;

// One mt block of a head: A [mt_rows x Kt] (cb_attn_tiled, waited and popped here) times W [Kt x Nt] (cb_weight,
// waited, RETAINED: the caller pops it after the head's last block), K in one block (summed in DEST). One output
// subblock per tile row (1 x Nt <= DEST, checked on the host), packed in order: cb_out gets the block row-major,
// which the writer / fabric_tx rely on.
template <uint32_t Kt, uint32_t Nt>
ALWI void matmul_head_block(uint32_t cb_a, uint32_t cb_w, uint32_t cb_out, uint32_t mt_rows) {
    static_assert(Nt <= compute_kernel_lib::DEST_AUTO_LIMIT, "one tile row of output fits DEST");
    reconfig_data_format(cb_w, cb_a);  // matmul: srcA = in1 (W), srcB = in0 (A)
    PACK((pack_reconfig_data_format(cb_out)));
#ifdef ARCH_BLACKHOLE
    ckernel::experimental::matmul_block_init<Nt, 1, Kt, false, false, (Kt > 1)>(cb_a, cb_w);
#else
    matmul_block_init(cb_a, cb_w, /*transpose=*/false, Nt, /*rt_dim=*/1, Kt);
#endif

    cb_wait_front(cb_a, mt_rows * Kt);
    cb_wait_front(cb_w, Kt * Nt);
    for (uint32_t m = 0; m < mt_rows; ++m) {
        tile_regs_acquire();
#ifdef ARCH_BLACKHOLE
        ckernel::experimental::matmul_block_k<Nt, 1, Kt, false, false, (Kt > 1)>(cb_a, cb_w, m * Kt, 0, 0, Kt, Nt);
#else
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_block(cb_a, cb_w, (m * Kt) + k, k * Nt, 0, /*transpose=*/false, Nt, /*rt_dim=*/1, Kt);
        }
#endif
        tile_regs_commit();
        cb_reserve_back(cb_out, Nt);
        tile_regs_wait();
        if constexpr (compute_kernel_lib::get_fp32_dest_acc_enabled()) {
            PACK((pack_reconfig_data_format(cb_out)));
        }
        pack_block(0, cb_out, Nt);
        tile_regs_release();
        cb_push_back(cb_out, Nt);
    }
    cb_pop_front(cb_a, mt_rows * Kt);
}

void kernel_main() {
    constexpr uint32_t cb_attn_rm = get_compile_time_arg_val(args::compute_ct::CB_ATTN_RM);
    constexpr uint32_t cb_attn_tiled = get_compile_time_arg_val(args::compute_ct::CB_ATTN_TILED);
    constexpr uint32_t cb_weight = get_compile_time_arg_val(args::compute_ct::CB_WEIGHT);
    constexpr uint32_t cb_out = get_compile_time_arg_val(args::compute_ct::CB_OUT);
    constexpr uint32_t Kt = get_compile_time_arg_val(args::compute_ct::KT);
    constexpr uint32_t Nt = get_compile_time_arg_val(args::compute_ct::NT);
    constexpr uint32_t Mt = get_compile_time_arg_val(args::compute_ct::MT);
    constexpr uint32_t mt_block = get_compile_time_arg_val(args::compute_ct::MT_BLOCK);

    // Row blocks: block rb is tile rows [rb * MtB, (rb + 1) * MtB) of every head of this core; with more than one,
    // cb_out is a ring of two row blocks of heads_per_core heads, so a core with fewer heads pads each block to its
    // slot.
    constexpr uint32_t row_blocks = get_compile_time_arg_val(args::compute_ct::ROW_BLOCKS);
    constexpr uint32_t heads_per_core = get_compile_time_arg_val(args::compute_ct::HEADS_PER_CORE);
    constexpr uint32_t MtB = Mt / row_blocks;
    constexpr uint32_t blocks_per_rb = (MtB + mt_block - 1) / mt_block;

    // Common runtime args only (no per-core args): [grid_x, per logical core index: head_start | num_heads << 8]
    const uint32_t num_heads =
        (get_common_arg_val<uint32_t>(
             args::compute_common::TABLE +
             get_relative_logical_y() * get_common_arg_val<uint32_t>(args::compute_common::GRID_X) +
             get_relative_logical_x()) >>
         args::table_word::NUM_HEADS_SHIFT) &
        args::table_word::FIELD_MASK;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_attn_tiled, cb_weight, cb_out);

    for (uint32_t rb = 0; rb < row_blocks; ++rb) {
        for (uint32_t head_idx = 0; head_idx < num_heads; ++head_idx) {
            for (uint32_t mb = 0; mb < blocks_per_rb; ++mb) {
                const uint32_t mt_rows = (MtB - mb * mt_block) < mt_block ? (MtB - mb * mt_block) : mt_block;

                {
                    // unpack: waits on the reader (cb_attn_rm); pack: on cb_attn_tiled space
                    MaybeDeviceZoneScope("compute_tilize");
                    compute_kernel_lib::tilize<Kt, cb_attn_rm, cb_attn_tiled>(mt_rows);
                }
                {
                    // unpack: waits on W (first block of a head) + the tiled block; pack: cb_out space
                    MaybeDeviceZoneScope("compute_matmul");
                    matmul_head_block<Kt, Nt>(cb_attn_tiled, cb_weight, cb_out, mt_rows);
                }
            }
            // release_weight_block
            cb_pop_front(cb_weight, Kt * Nt);
        }
        if constexpr (row_blocks > 1) {
            const uint32_t pad = (heads_per_core - num_heads) * MtB * Nt;
            if (pad > 0) {
                cb_reserve_back(cb_out, pad);
                cb_push_back(cb_out, pad);
            }
        }
    }  // row blocks
}
