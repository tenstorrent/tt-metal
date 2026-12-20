// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of matmul_large_block_zm.cpp: named compile-time args and DataflowBuffer bindings "in0" / "in1"
// (consumer), "out" (producer) and the partial-result buffer, which this kernel both fills and drains (a self-loop:
// bound as producer "interm" and as consumer "interm_in"). As in dfb_t6_intra_2_0.cpp the two self-loop bindings have
// distinct accessor names and the kernel refers to the buffer through the producer one only.

#include <cstdint>

#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // inner block size in tiles
    uint32_t in0_block_w = get_arg(args::in0_block_w);
    // outer row block size (in inner row blocks)
    uint32_t in0_num_subblocks = get_arg(args::in0_num_subblocks);
    // out_subblock_h*in0_block_w*in0_num_subblocks
    uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);
    // out_subblock_h*in0_block_w
    uint32_t in0_subblock_num_tiles = get_arg(args::in0_subblock_num_tiles);
    // outer column block size (in inner column blocks)
    uint32_t in1_num_subblocks = get_arg(args::in1_num_subblocks);
    // out_subblock_w*in0_block_w*in1_num_subblocks
    uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);
    // out_subblock_w*in1_num_subblocks
    uint32_t in1_per_core_w = get_arg(args::in1_per_core_w);
    // outer inner dim (in inner dim blocks)
    uint32_t num_blocks = get_arg(args::num_blocks);
    // inner row block size in tiles
    uint32_t out_subblock_h = get_arg(args::out_subblock_h);
    // inner column block size in tiles
    uint32_t out_subblock_w = get_arg(args::out_subblock_w);
    // out_subblock_h * out_subblock_w
    uint32_t out_subblock_num_tiles = get_arg(args::out_subblock_num_tiles);

    bool spill = num_blocks > uint32_t(1);

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_interm(dfb::interm);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    matmul_init(dfb::in0, dfb::in1);
    bool enable_reload = false;
#ifdef ARCH_QUASAR
    // The packer is initialised for one output buffer at a time. hw_startup above set it up for "out"; on Quasar
    // "interm" is a separate buffer (on Wormhole/Blackhole the two alias the same memory), so re-initialise the
    // packer whenever the pack destination changes, as multi_block_compute.cpp does.
    uint32_t pack_dst = dfb::out;
#endif

    for (uint32_t block = 0; block < num_blocks; block++) {
        bool last_out = block == (num_blocks - 1);

        dfb_in0.wait_front(in0_block_num_tiles);
        dfb_in1.wait_front(in1_block_num_tiles);
        int in0_index_subblock_offset = 0;
        for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; in0_subblock++) {
            int in1_index_subblock_offset = 0;
            for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; in1_subblock++) {
                tile_regs_acquire();

                if (enable_reload) {
                    copy_init(dfb::interm);
                    dfb_interm.wait_front(out_subblock_num_tiles);
                    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                        copy_tile(dfb::interm, i, i);
                    }
                    dfb_interm.pop_front(out_subblock_num_tiles);
                    matmul_init(dfb::in0, dfb::in1);
                }

                // Compute output sub-block from in0_subblock x in1_subblock
                int dst_index = 0;
                int in0_index_h_offset = 0;
                for (uint32_t h = 0; h < out_subblock_h; h++) {
                    for (uint32_t w = 0; w < out_subblock_w; w++) {
                        int in1_index_inner_dim_offset = 0;
                        for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                            int in0_index = in0_index_subblock_offset + in0_index_h_offset + inner_dim;
                            int in1_index = in1_index_subblock_offset + in1_index_inner_dim_offset + w;
                            matmul_tiles(dfb::in0, dfb::in1, in0_index, in1_index, dst_index);
                            in1_index_inner_dim_offset += in1_per_core_w;
                        }
                        dst_index++;
                    }
                    in0_index_h_offset += in0_block_w;
                }

                tile_regs_commit();
                tile_regs_wait();

#ifdef ARCH_QUASAR
                {
                    const uint32_t dst = last_out ? uint32_t(dfb::out) : uint32_t(dfb::interm);
                    if (dst != pack_dst) {
                        pack_init(dst);
                        pack_dst = dst;
                    }
                }
#endif
                if (last_out) {
                    // Pack out to output buffer
                    dfb_out.reserve_back(out_subblock_num_tiles);
                    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                        pack_tile(i, dfb::out);
                    }
                    dfb_out.push_back(out_subblock_num_tiles);
                } else {
                    // Move partial result to interm buffer
                    dfb_interm.reserve_back(out_subblock_num_tiles);
                    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                        pack_tile(i, dfb::interm);
                    }
                    dfb_interm.push_back(out_subblock_num_tiles);
                }

                tile_regs_release();
                in1_index_subblock_offset += out_subblock_w;
            }
            in0_index_subblock_offset += in0_subblock_num_tiles;
        }

        if (spill) {
            enable_reload = true;
        }

        dfb_in0.pop_front(in0_block_num_tiles);
        dfb_in1.pop_front(in1_block_num_tiles);
    }
}
