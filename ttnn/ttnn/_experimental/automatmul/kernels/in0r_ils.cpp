// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 2D, NAT28 ILS (DESIGN.md 2.112): the in0 receiver on RISCV_1 of an in1 sender core (grid row 0, not the
// corner), plus this core's share of each in1 block's natural-order DRAM weight read on this RISC's NoC: block columns
// [w1, we) (mm2d_in1_sender_writer.cpp AMM_ILS reads [0, w1) on the other NoC). The in0 receiver loop is
// tt_mm2d_in0_receiver.cpp's (one batch, one output block, no sparsity). Per K block: the in0 slot and the credit (as
// the receiver), then this block's tiles into the in1 slot whose address RISCV_0 posts (sem AMM_IL_SEM + 1) with its
// count (sem AMM_IL_SEM), then (polling both) this RISC's count once its reads have landed (sem AMM_IL_SEM + 2, which
// RISCV_0 waits for before it multicasts and pushes the block) and the in0 block's push once its flag is VALID.
// The count: 1 once block 0's rows [0, ibw / 2) have landed (transaction id 1; RISCV_0 multicasts them ahead, the
// fill), b + 2 once block b has (block 0's other rows under id 2).
// No deadlock: RISCV_0 posts block k's slot once compute has popped in1 block k - 2, which needs in0 block k - 2 only
// (pushed by this RISC in iteration k - 2); the count of block k needs only this RISC's own reads.
// K1: this RISC owns its NoC (RISCV_0 the other). K2: a receiver opens no multicast. Door rule: the accessor builds each
// bank's address for this RISC's NoC (noc_index), so NoC0 reads go to the MRISC doors and NoC1 reads to the NoC1 doors,
// the same doors this NoC's other DRAM traffic uses. Under AMM_RD1 (fabric bit, NoC1) each tile read goes through
// amm_dram_read (<= 1 KiB per command, DESIGN 2.41 item 4); the planner splits only without the bit.
// Compile-time args: tt_mm2d_in0_receiver's 8, then the in1 accessor's, then in1 row stride (tiles, along K), column
// stride (along N), next-block stride, block height (ibw), block width (pcn). Runtime args: sender NoC x, y; w1, we
// (this RISC's columns), in1 address, this core's first in1 tile.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#ifdef AMM_RD1
#include "amm_rd1.h"
#define AMM_ILS_RD(src, dst, n) amm_dram_read(src, dst, n)
#else
#define AMM_ILS_RD(src, dst, n) noc_async_read(src, dst, n)
#endif

void kernel_main() {
    const uint32_t in0_mcast_sender_noc_x = get_arg_val<uint32_t>(0);
    const uint32_t in0_mcast_sender_noc_y = get_arg_val<uint32_t>(1);
    const uint32_t w1 = get_arg_val<uint32_t>(2);
    const uint32_t we = get_arg_val<uint32_t>(3);
    const uint32_t in1_addr = get_arg_val<uint32_t>(4);
    const uint32_t tile0 = get_arg_val<uint32_t>(5);
    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t num_blocks_inner_dim = get_compile_time_arg_val(1);
    static_assert(get_compile_time_arg_val(2) == 1 && get_compile_time_arg_val(3) == 1, "ILS: one output block");
    static_assert(get_compile_time_arg_val(6) == 1 && get_compile_time_arg_val(7) == 0, "ILS: one batch, dense");
    constexpr auto in1_args = TensorAccessorArgs<8>();
    constexpr uint32_t o = decltype(in1_args)::next_compile_time_args_offset();
    constexpr uint32_t in1_stride_h = get_compile_time_arg_val(o + 0);
    constexpr uint32_t in1_stride_w = get_compile_time_arg_val(o + 1);
    constexpr uint32_t in1_next_block = get_compile_time_arg_val(o + 2);
    constexpr uint32_t in1_block_h = get_compile_time_arg_val(o + 3);
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(o + 4);

    constexpr uint32_t dfb_id_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t dfb_id_in1 = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t in1_tile_bytes = get_tile_size(dfb_id_in1);
    constexpr uint32_t in1_aligned = (in1_tile_bytes + (DRAM_ALIGNMENT - 1)) & ~(DRAM_ALIGNMENT - 1);

    const Noc noc;
    DataflowBuffer dfb_in0(dfb_id_in0);
    Semaphore<> sender_sem(get_compile_time_arg_val(4));
    Semaphore<> receiver_sem(get_compile_time_arg_val(5));
    volatile tt_l1_ptr uint32_t* rsem =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_compile_time_arg_val(5)));
    const auto s1 = TensorAccessor(in1_args, in1_addr);
    volatile tt_l1_ptr uint32_t* il_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* il_baddr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* il_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));

    uint32_t blk_tile0 = tile0;
    for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
        // in0, as the receiver: the slot (reserved), then the credit to the sender (tt_mm2d_in0_receiver's order)
        dfb_in0.reserve_back(in0_block_num_tiles);
        receiver_sem.set(INVALID);
        sender_sem.up(noc, in0_mcast_sender_noc_x, in0_mcast_sender_noc_y, 1);
        // in1: this RISC's columns of block `block`, once RISCV_0 has reserved the slot and posted its address
        while (*il_go < block + 1) {
            invalidate_l1_cache();
        }
        constexpr uint32_t h1 = in1_block_h / 2;
        const bool b0 = block == 0 && h1 > 0;  // block 0: its two parts under ids 1 / 2
        {
            const uint32_t l1_base = *il_baddr;
            uint32_t row = blk_tile0 + w1 * in1_stride_w;
            uint32_t l1r = l1_base + w1 * in1_aligned;
            if (b0) {
                noc_async_read_set_trid(1);
            }
            for (uint32_t h = 0; h < in1_block_h; ++h) {
                if (b0 && h == h1) {
                    noc_async_read_set_trid(2);
                }
                uint32_t tid = row, l1 = l1r;
                for (uint32_t w = w1; w < we; ++w) {
                    AMM_ILS_RD(s1.get_noc_addr(tid), l1, in1_tile_bytes);
                    tid += in1_stride_w;
                    l1 += in1_aligned;
                }
                row += in1_stride_h;
                l1r += in1_block_w * in1_aligned;
            }
            if (b0) {
                noc_async_read_set_trid(0);
            }
        }
        // the count once the reads have landed, the in0 push once its flag is VALID (either order)
        bool h_done = !b0, x_done = false, got = false;
        while (!(x_done && got)) {
            invalidate_l1_cache();
            if (!h_done && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1)) {
                *il_done = 1;
                h_done = true;
            }
            if (h_done && !x_done && ncrisc_noc_reads_flushed(noc_index)) {
                *il_done = block + 2;
                x_done = true;
            }
            if (!got && *rsem == VALID) {
                dfb_in0.push_back(in0_block_num_tiles);
                got = true;
            }
        }
        blk_tile0 += in1_next_block;
    }
    noc.async_atomic_barrier();
}
