// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DataflowBuffer bindings: "in0" / "in1" / "in2" (consumer; "in2" is the bias), "out" (producer) and the buffer that
// holds the matmul result while the bias is added, which this kernel both fills and drains (a self-loop: bound as
// producer "interm" and as consumer "interm_in"; the kernel refers to it through the producer name only).

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWADD
#define BCAST_DIM BroadcastType::ROW

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t block_tile_dim = get_arg(args::block_tile_dim);
    uint32_t dst_tile_rows = get_arg(args::dst_tile_rows);
    uint32_t dst_tile_cols = get_arg(args::dst_tile_cols);
    uint32_t block_cnt = get_arg(args::block_cnt);
    uint32_t in0_block_tile_cnt = get_arg(args::in0_block_tile_cnt);
    uint32_t in1_block_tile_cnt = get_arg(args::in1_block_tile_cnt);
    uint32_t out_block_tile_cnt = get_arg(args::out_block_tile_cnt);
    uint32_t with_bias = get_arg(args::with_bias);

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    matmul_init(dfb::in0, dfb::in1);

    tile_regs_acquire();
    for (uint32_t b = 0; b < block_cnt; ++b) {
        dfb0.wait_front(in0_block_tile_cnt);
        dfb1.wait_front(in1_block_tile_cnt);
        int dst_tile_index = 0;
        int in0_block_tile_index = 0;
        for (uint32_t r = 0; r < dst_tile_rows; ++r) {
            for (uint32_t c = 0; c < dst_tile_cols; ++c) {
                int in1_block_tile_index = 0;
                for (uint32_t i = 0; i < block_tile_dim; ++i) {
                    matmul_tiles(
                        dfb::in0, dfb::in1, in0_block_tile_index + i, in1_block_tile_index + c, dst_tile_index);
                    in1_block_tile_index += dst_tile_cols;
                }
                dst_tile_index++;
            }
            in0_block_tile_index += block_tile_dim;
        }
        dfb0.pop_front(in0_block_tile_cnt);
        dfb1.pop_front(in1_block_tile_cnt);
    }

    // add bias in2 to interm and load to dst
    if (with_bias) {
        DataflowBuffer dfb_interm(dfb::interm);
        DataflowBuffer dfb2(dfb::in2);
        // Pack out to intermediate
        tile_regs_commit();
        tile_regs_wait();
#ifdef ARCH_QUASAR
        // The packer is initialised for one output buffer at a time. hw_startup above set it up for "out"; on Quasar
        // "interm" is a separate buffer (on Wormhole/Blackhole the two alias the same memory), so re-initialise the
        // packer whenever the pack destination changes.
        pack_init(dfb::interm);
#endif
        dfb_interm.reserve_back(out_block_tile_cnt);
        for (uint32_t i = 0; i < out_block_tile_cnt; ++i) {
            pack_tile(i, dfb::interm);
        }
        dfb_interm.push_back(out_block_tile_cnt);
        tile_regs_release();

        tile_regs_acquire();

        // The unpacker is still set up for the matmul inputs. "interm" has the output's data format, which is
        // Float32 when the result is kept in 32 bits, so tell the unpacker what it reads now.
        reconfig_data_format(dfb::interm, dfb::in2);
        add_bcast_rows_init(dfb::interm, dfb::in2);
        dfb_interm.wait_front(out_block_tile_cnt);
        dfb2.wait_front(dst_tile_cols);
        int dst_tile_index = 0;
        for (uint32_t r = 0; r < dst_tile_rows; ++r) {
            for (uint32_t c = 0; c < dst_tile_cols; ++c) {
                add_tiles_bcast<BCAST_DIM>(dfb::interm, dfb::in2, dst_tile_index, c, dst_tile_index);
                dst_tile_index++;
            }
        }
        dfb_interm.pop_front(out_block_tile_cnt);
        dfb2.pop_front(dst_tile_cols);
#ifdef ARCH_QUASAR
        pack_init(dfb::out);
#endif
    }

    tile_regs_commit();
    tile_regs_wait();

    // Pack to out
    dfb_out.reserve_back(out_block_tile_cnt);
    for (uint32_t i = 0; i < out_block_tile_cnt; ++i) {
        pack_tile(i, dfb::out);
    }

    dfb_out.push_back(out_block_tile_cnt);
    tile_regs_release();
}
