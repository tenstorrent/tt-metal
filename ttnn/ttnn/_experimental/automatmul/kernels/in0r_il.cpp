// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 1D, ILNOC1 (DESIGN.md 2.33 round 12; default since INT4, 1D_ILNOC1=0: off): the in0 receiver on RISCV_1 (NoC1) of a
// receiver core, plus this core's cross-door bank reads of each in1 block on NoC1. On NoC0 (X then Y) the responses of
// the two DRAM doors that share a row cross each other's first link, and each door's DOOR_RD accepted reads stay held
// behind the other door's packets; read on NoC1 (Y then X, from the bank's NoC1 endpoint: the accessor's NoC1 bank
// coordinates, i.e. the runtime DRAM view), those responses leave the shared row.
// K1: this RISC owns NoC1 (RISCV_0, the in1 reader, owns NoC0). K2: a receiver opens no linked multicast; the sender
// core never runs this kernel. The in0 receiver loop is tt_mm2d_in0_receiver.cpp's (1D: one batch, no sparsity).
// Per block: the in0 slot and the credit (as the receiver), then this block's cross-door tiles into the in1 block whose
// address RISCV_0 posts (sem AMM_IL_SEM + 1) with its count (sem AMM_IL_SEM), then the in0 data, then the read barrier
// and this RISC's count (sem AMM_IL_SEM + 2), which RISCV_0 waits for before it pushes the in1 block.
// With AMM_OUT_R1 the output writes (amm_out_r1.h) follow the loop as in0r_wr.cpp's: every read of this RISC has
// landed (barrier per block) before the first write.
// Compile-time args: tt_mm2d_in0_receiver's 8, then the in1 accessor's, then in1 row stride (tiles), block height,
// block width, next-block stride, num DRAM banks. Runtime args: sender NoC x, y; (AMM_OUT_R1: the writer's 9);
// from AMM_IL_ARG: cross-door bank (>= 8: none), in1 address, first tile, active block width.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#ifdef AMM_OUT_R1
#include "amm_out_r1.h"
#endif

void kernel_main() {
    const uint32_t in0_mcast_sender_noc_x = get_arg_val<uint32_t>(0);
    const uint32_t in0_mcast_sender_noc_y = get_arg_val<uint32_t>(1);
    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t num_blocks_inner_dim = get_compile_time_arg_val(1);
    static_assert(get_compile_time_arg_val(2) == 1 && get_compile_time_arg_val(3) == 1, "ILNOC1: 1D, one output block");
    static_assert(get_compile_time_arg_val(6) == 1 && get_compile_time_arg_val(7) == 0, "ILNOC1: one batch, dense");
    constexpr auto in1_args = TensorAccessorArgs<8>();
    constexpr uint32_t o = decltype(in1_args)::next_compile_time_args_offset();
    constexpr uint32_t in1_stride_h = get_compile_time_arg_val(o + 0);
    constexpr uint32_t in1_block_h = get_compile_time_arg_val(o + 1);
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(o + 2);
    constexpr uint32_t in1_next_block = get_compile_time_arg_val(o + 3);
    constexpr uint32_t nbanks = get_compile_time_arg_val(o + 4);

    const uint32_t xbank = get_arg_val<uint32_t>(AMM_IL_ARG + 0);
    const uint32_t in1_addr = get_arg_val<uint32_t>(AMM_IL_ARG + 1);
    const uint32_t tile0 = get_arg_val<uint32_t>(AMM_IL_ARG + 2);
    const uint32_t active_w = get_arg_val<uint32_t>(AMM_IL_ARG + 3);

    constexpr uint32_t dfb_id_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t dfb_id_in1 = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t in1_tile_bytes = get_tile_size(dfb_id_in1);
    constexpr uint32_t in1_aligned = (in1_tile_bytes + (DRAM_ALIGNMENT - 1)) & ~(DRAM_ALIGNMENT - 1);

    const Noc noc;
    DataflowBuffer dfb_in0(dfb_id_in0);
    Semaphore<> sender_sem(get_compile_time_arg_val(4));
    Semaphore<> receiver_sem(get_compile_time_arg_val(5));
    const auto s1 = TensorAccessor(in1_args, in1_addr);
    volatile tt_l1_ptr uint32_t* il_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* il_baddr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* il_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));

    uint32_t blk_tile0 = tile0;
    for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
        // in0, as the receiver: the slot, then the credit to the sender
        dfb_in0.reserve_back(in0_block_num_tiles);
        receiver_sem.set(INVALID);
        sender_sem.up(noc, in0_mcast_sender_noc_x, in0_mcast_sender_noc_y, 1);
        if (xbank < nbanks) {
            // this block's cross-door tiles, once RISCV_0 has reserved the block and posted its address
            while (*il_go < block + 1) {
                invalidate_l1_cache();
            }
            const uint32_t l1_base = *il_baddr;
            uint32_t row = blk_tile0;
            for (uint32_t h = 0; h < in1_block_h; ++h) {
                // the first column of this row whose tile sits in xbank, then every nbanks-th
                const uint32_t w0 = (xbank + nbanks - row % nbanks) % nbanks;
                for (uint32_t w = w0; w < active_w; w += nbanks) {
                    noc_async_read(s1.get_noc_addr(row + w), l1_base + (h * in1_block_w + w) * in1_aligned,
                                   in1_tile_bytes);
                }
                row += in1_stride_h;
            }
        }
        receiver_sem.wait(VALID);
        dfb_in0.push_back(in0_block_num_tiles);
        if (xbank < nbanks) {
            noc_async_read_barrier();
            *il_done = block + 1;
        }
        blk_tile0 += in1_next_block;
    }
    noc.async_atomic_barrier();
#ifdef AMM_OUT_R1
    amm_out_r1(2);
#endif
}
