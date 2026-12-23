// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <optional>
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = dfb::reduction;
    constexpr uint32_t cb_out0 = dfb::out;
    constexpr uint32_t cb_in1 = cb_in0;
    // Fused residual: out = residual + sum. The residual CB holds this core's residual shard (same tile order as
    // the output shard) and is added onto the reduced tile in DST before packing. With a bf16 DST the sum in DST is
    // already bf16, so this is the same FPU add a separate eltwise add of the packed sum performs, and the result is
    // bit-identical to it. With fp32_dest_acc the sum is not rounded to bf16 before the add, so the result can differ.
    constexpr bool fuse_residual = get_arg(args::fuse_residual) != 0;
    constexpr uint32_t cb_residual = fuse_residual ? uint32_t{*dfb::get_token_if_present<"residual">()} : 0u;
    constexpr bool mixed_res_df = get_arg(args::mixed_res_df) != 0;

    const uint32_t has_work = get_arg(args::has_work);
    if (has_work == 0) {
        return;
    }

    const uint32_t num_blocks = get_arg(args::num_blocks);
    const uint32_t block_num_tiles = get_arg(args::block_num_tiles);
    const uint32_t copy_first_block = num_blocks % 2 != 0;

    constexpr uint32_t max_dst_tiles = 8;  // TODO: Make general

    DataflowBuffer cb_in(dfb::reduction);
    DataflowBuffer cb_out(dfb::out);
    std::optional<DataflowBufferAnyPattern> cb_res;

    cb_in.wait_front(num_blocks * block_num_tiles);
    if constexpr (fuse_residual) {
        cb_res.emplace(*dfb::get_token_if_present<"residual">());
        cb_res->wait_front(block_num_tiles);
    }
    cb_out.reserve_back(block_num_tiles);

    compute_kernel_hw_startup(cb_in0, cb_in1, cb_out0);
    add_init(cb_in0, cb_in1, true);

    uint32_t num_pack_iters = (block_num_tiles + max_dst_tiles - 1) / max_dst_tiles;
    uint32_t block_num_tiles_cnt = 0;

    for (uint32_t p = 0; p < num_pack_iters; ++p) {
        uint32_t num_tiles_to_pack = std::min(max_dst_tiles, block_num_tiles - block_num_tiles_cnt);
        if constexpr (fuse_residual) {
            if (p > 0) {
                if constexpr (mixed_res_df) {
                    reconfig_data_format_srca(cb_residual, cb_in0);
                }
                add_init(cb_in0, cb_in1, true);  // the residual add below reprogrammed unpack/math
            }
        }
        tile_regs_acquire();
        for (uint32_t block = 0; block < num_blocks; block += 2) {
            if (copy_first_block && block == 0) {
                // TODO: Future support
            } else {
                for (uint32_t i = 0; i < num_tiles_to_pack; ++i) {
                    add_tiles(
                        cb_in0,
                        cb_in1,
                        block * block_num_tiles + p * max_dst_tiles + i,
                        (block + 1) * block_num_tiles + p * max_dst_tiles + i,
                        i);
                }
            }
        }
        if constexpr (fuse_residual) {
            // DEST_TO_SRCB: sum (DST) -> SrcB, residual (CB) -> SrcA, i.e. residual + sum, the same
            // operand order as the unfused ttnn.add(residual, all_reduce_out).
            if constexpr (mixed_res_df) {
                reconfig_data_format_srca(cb_in0, cb_residual);
            }
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_residual);
            for (uint32_t i = 0; i < num_tiles_to_pack; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_residual, p * max_dst_tiles + i, i);
            }
        }
        tile_regs_commit();

        // Pack output tiles
        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_to_pack; ++i) {
            pack_tile(i, cb_out0, p * max_dst_tiles + i);
        }
        tile_regs_release();

        block_num_tiles_cnt += num_tiles_to_pack;
    }

    cb_in.pop_front(num_blocks * block_num_tiles);
    if constexpr (fuse_residual) {
        cb_res->pop_front(block_num_tiles);
    }
    cb_out.push_back(block_num_tiles);
}
