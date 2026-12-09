// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Split-K expert down matmul: compute. Accumulates the Mt output tiles of column j over this group's KG k tiles in
// fp32 DST (in0 source-major, see down_reader.cpp: tile (r, kl) at (kl / SC) * Mt * SC + r * SC + kl % SC, so the
// row stride for matmul_block is SC). A final core then adds the other groups' fp32
// partials into DST and packs the result into the output shard; the others pack their partial (fp32) for the writer.
// Compile-time args: Mt, KG, NG, SC
// Runtime args: is_final
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t KG = get_compile_time_arg_val(1);
    constexpr uint32_t NG = get_compile_time_arg_val(2);
    constexpr uint32_t SC = get_compile_time_arg_val(3);
    const uint32_t is_final = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_in0 = 0, cb_w = 1, cb_p = 3, cb_part = 4, cb_out = 16;
    const uint32_t cb_dst = is_final ? cb_out : cb_part;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w, cb_dst);
    matmul_block_init(cb_in0, cb_w, 0, 1, Mt, SC);
    cb_wait_front(cb_in0, Mt * KG);
    cb_wait_front(cb_w, KG);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KG; ++k) {
        matmul_block(cb_in0, cb_w, (k / SC) * Mt * SC + k % SC, k, 0, 0, 1, Mt, SC);
    }
    if (is_final) {
        reconfig_data_format(cb_p, cb_p);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_p);
        cb_wait_front(cb_p, (NG - 1) * Mt);
        for (uint32_t s = 0; s < NG - 1; ++s) {
            for (uint32_t r = 0; r < Mt; ++r) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_p, s * Mt + r, r);
            }
        }
        cb_pop_front(cb_p, (NG - 1) * Mt);
    }
    tile_regs_commit();
    pack_reconfig_data_format(cb_dst);
    cb_reserve_back(cb_dst, Mt);
    tile_regs_wait();
    for (uint32_t r = 0; r < Mt; ++r) {
        pack_tile(r, cb_dst);
    }
    tile_regs_release();
    cb_push_back(cb_dst, Mt);
    cb_pop_front(cb_in0, Mt * KG);
    cb_pop_front(cb_w, KG);
}
