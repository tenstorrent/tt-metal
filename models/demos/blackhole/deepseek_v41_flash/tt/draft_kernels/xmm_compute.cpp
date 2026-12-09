// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact skinny matmul (DSV41_XMM), compute. out [32 rows, NT tiles of this core] = in0 [32, KT tiles] x in1 [KT, NT].
// Every output tile sees the accumulation sequence of the stock 1D-multicast matmul
// (bmm_large_block_zm_fused_bias_activation.cpp, no bias / activation / transpose, per_core_M = 1) with the same
// in0_block_w BW: K blocks of BW tiles accumulated in DST by matmul_block; between blocks either
//   PACKER_L1_ACC (L1ACC = 1): block 0 packed plain, blocks 1 .. NB-2 packed with L1 accumulation, the partial reloaded
//                              (UnpackToDestFp32 when fp32) before the last block, the last block packed to the output;
//   spill (L1ACC = 0):         the partial packed after every block and reloaded before the next one.
// Only the loop order differs from the stock kernel: in0 is resident (all KT tiles), in1 arrives in chunks of KC K
// tiles x NT columns ([k][n] order), the blocks of a chunk are run for every subblock of SW columns.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t BW = get_compile_time_arg_val(4);     // in0_block_w of the stock op
    constexpr uint32_t KT = get_compile_time_arg_val(5);     // K tiles
    constexpr uint32_t KC = get_compile_time_arg_val(6);     // K tiles per in1 chunk (multiple of BW, divides KT)
    constexpr uint32_t NT = get_compile_time_arg_val(7);     // output tiles per core
    constexpr uint32_t SW = get_compile_time_arg_val(8);     // subblock width (divides NT, <= DST capacity)
    constexpr uint32_t L1ACC = get_compile_time_arg_val(9);  // the stock PACKER_L1_ACC define
    constexpr uint32_t NB = KT / BW;
    constexpr uint32_t NSUB = NT / SW;
    constexpr uint32_t CH = KC * NT;
    static_assert(KT % KC == 0 && KC % BW == 0 && NT % SW == 0);
    if (get_arg_val<uint32_t>(0) == 0) {
        return;  // idle core of the multicast rectangle
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_part);  // in0 -> SrcB, in1 -> SrcA
    matmul_block_init(cb_in0, cb_in1, 0, SW, 1, BW);
    CircularBuffer in0(cb_in0), in1(cb_in1), part(cb_part), out(cb_out);
    in0.wait_front(KT);
    bool reload = false;
    for (uint32_t c = 0; c < KT / KC; ++c) {
        in1.wait_front(CH);
        for (uint32_t bb = 0; bb < KC / BW; ++bb) {
            const uint32_t block = c * (KC / BW) + bb;
            const bool last = block == NB - 1;
            for (uint32_t s = 0; s < NSUB; ++s) {
                tile_regs_acquire();
                if (reload) {  // the stock reload_from_cb_to_dst
                    reconfig_data_format_srca(cb_in1, cb_part);
                    copy_init(cb_part);
                    part.wait_front(SW);
                    copy_block(cb_part, 0, 0, SW);
                    part.pop_front(SW);
                    reconfig_data_format_srca(cb_part, cb_in1);
                    matmul_block_init(cb_in0, cb_in1, 0, SW, 1, BW);
                }
                uint32_t i0 = block * BW;
                uint32_t i1 = bb * BW * NT + s * SW;
                for (uint32_t k = 0; k < BW; ++k) {
                    matmul_block(cb_in0, cb_in1, i0, i1, 0, 0, SW, 1, BW);
                    ++i0;
                    i1 += NT;
                }
                tile_regs_commit();
                if (last) {
                    out.reserve_back(SW);
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_out);
                    if constexpr (L1ACC) {
                        pack_reconfig_l1_acc(0);
                    }
                    pack_block(0, cb_out, SW);
                    tile_regs_release();
                    out.push_back(SW);
                } else {
                    part.reserve_back(SW);
                    tile_regs_wait();
                    if constexpr (L1ACC) {
                        if (block == 0) {
                            pack_reconfig_l1_acc(0);
                        } else if (block == 1) {
                            pack_reconfig_l1_acc(1);
                        }
                    }
                    pack_block(0, cb_part, SW);
                    tile_regs_release();
                    part.push_back(SW);
                }
            }
            if constexpr (L1ACC) {
                if (block + 2 < NB) {  // the partials stay in place: pop so the next block packs onto the same tiles
                    for (uint32_t s = 0; s < NSUB; ++s) {
                        part.wait_front(SW);
                        part.pop_front(SW);
                    }
                }
                if (block + 2 == NB) {
                    reload = true;
                }
            } else {
                if constexpr (NB > 1) {
                    reload = true;
                }
            }
        }
        in1.pop_front(CH);
    }
    in0.pop_front(KT);
}
