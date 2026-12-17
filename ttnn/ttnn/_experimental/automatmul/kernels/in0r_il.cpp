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
// DBK (DESIGN.md 2.33 round 17), AMM_IL_ORDER (the factory sets it; 1-3 need a second in0 slot):
// 0 (the default): the order above (round 12).
// 1 (debug hook 1D_ILCRED=1, A / B only; slower at il_q27 m128 2 / 16, 273809): per block the cross reads, the in0
//    data and its push, then the next block's slot and credit, then the read barrier and this RISC's count. No
//    deadlock: the slot of block k + 1 frees when compute pops block k + 1 - nslot0 <= k - 1, which needs in1 block
//    k - 1 only (pushed once this RISC's count reached k, in iteration k - 1).
// 2 (debug hook 1D_ILPOLL=1, A / B only): as 1, but the count is posted as soon as the cross reads land and the credit
//    as soon as the in0 data has landed and the slot is free (one polling loop).
// 3 (debug hook 1D_ILEVT=1, A / B only): one event loop with no blocking wait at all: the cross reads go out when
//    RISCV_0 posts block k's address, the count when they land, the credit for k + 1 when block k's in0 data has
//    landed and the slot is free. Orders 0-2 block on that address first, and RISCV_0 posts it only after its own NoC0
//    barrier of block k - 1 (its push): their credit for k + 1 waits for this core's NoC0 reads of k - 1 (273809: the
//    multicast stalls end 0.5 us after the slowest core's barrier two blocks earlier). Deadlock-free as 1; the address
//    needs compute k - 2 only.
#ifndef AMM_IL_ORDER
#define AMM_IL_ORDER 0
#endif
// With AMM_OUT_R1 the output writes (amm_out_r1.h) follow the loop as in0r_wr.cpp's: every read of this RISC has
// landed (barrier per block) before the first write.
// Compile-time args: tt_mm2d_in0_receiver's 8, then the in1 accessor's, then in1 row stride (tiles), block height,
// block width, next-block stride, num DRAM banks. Runtime args: sender NoC x, y; (AMM_OUT_R1: the writer's 9);
// from AMM_IL_ARG: cross-door bank (>= 8: none), in1 address, first tile, active block width.
// BLK (DESIGN.md 2.46) AMM_IL_TRB8 = q, AMM_IL_KT = Kt: an [N, K] weight read in K strips (mm2d_in1_sender_writer's
// AMM_IN1_TRB8): per column w and r < 8, pages tile0 + w Kt + k0 + r + 8 j (j < q) are q consecutive pages of bank
// (tile0 + w Kt + k0 + r) % nbanks; this RISC reads the strips of its cross bank into w ibw + r q. Compile-time args
// then: row stride 1, block height ibw, block width, next block ibw, banks. Under AMM_RD1 (fabric) each read goes
// through amm_dram_read (<= 1 KiB per command on NoC1, DESIGN 2.41 item 4); else one read of q tiles.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#ifdef AMM_OUT_R1
#include "amm_out_r1.h"
#endif
#ifdef AMM_RD1
#include "amm_rd1.h"
// ICACHE (DESIGN.md 2.51): DRAM reads split to <= 1 KiB per command (amm_read<true>: amm_dram_read); an L1 weight's
// reads are not DRAM reads and go whole (amm_read<false>), one call site each
#define AMM_IL_RD(src, dst, n) amm_read<in1_dram>(src, dst, n)
#else
#define AMM_IL_RD(src, dst, n) noc_async_read(src, dst, n)
#endif

// ICACHE (DESIGN.md 2.51): the receiver loop is its own out-of-line function, apart from the writer (amm_out_r1, also
// out of line), so the block loop's code is contiguous and not interleaved with once-per-program code.
__attribute__((noinline)) static void amm_il_recv() {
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
    constexpr bool in1_dram = in1_args.is_dram;
    volatile tt_l1_ptr uint32_t* il_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* il_baddr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* il_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));

    uint32_t blk_tile0 = tile0;
    auto send_cross = [&]() {
        const uint32_t l1_base = *il_baddr;
#ifdef AMM_IL_TRB8
        static_assert(in1_block_h == 8 * AMM_IL_TRB8 && in1_aligned == in1_tile_bytes, "AMM_IL_TRB8: ibw = 8 q, packed");
        static_assert(in1_stride_h == 1 && in1_block_w >= 1, "AMM_IL_TRB8: K rows are consecutive pages");
        for (uint32_t w = 0; w < active_w; ++w) {
            const uint32_t tid = blk_tile0 + w * AMM_IL_KT;
            // the r < 8 with (tid + r) % nbanks == xbank, in increasing order (ICACHE: no test per r)
            for (uint32_t r = (xbank + nbanks - tid % nbanks) % nbanks; r < 8; r += nbanks) {
                AMM_IL_RD(s1.get_noc_addr(tid + r), l1_base + (w * in1_block_h + r * AMM_IL_TRB8) * in1_aligned,
                          AMM_IL_TRB8 * in1_tile_bytes);
            }
        }
#else
        uint32_t row = blk_tile0, dst_row = l1_base;
        for (uint32_t h = 0; h < in1_block_h; ++h) {
            // the first column of this row whose tile sits in xbank, then every nbanks-th (ICACHE: the L1 address by
            // increments, l1_base + (h * in1_block_w + w) * in1_aligned as before)
            const uint32_t w0 = (xbank + nbanks - row % nbanks) % nbanks;
            uint32_t dst = dst_row + w0 * in1_aligned;
            for (uint32_t w = w0; w < active_w; w += nbanks) {
                AMM_IL_RD(s1.get_noc_addr(row + w), dst, in1_tile_bytes);
                dst += nbanks * in1_aligned;
            }
            row += in1_stride_h;
            dst_row += in1_block_w * in1_aligned;
        }
#endif
    };
    auto issue_cross = [&](uint32_t block) {
        // this block's cross-door tiles, once RISCV_0 has reserved the block and posted its address
        while (*il_go < block + 1) {
            invalidate_l1_cache();
        }
        send_cross();
    };
    auto credit = [&]() {  // in0, as the receiver: the slot (reserved), then the credit to the sender
        receiver_sem.set(INVALID);
        sender_sem.up(noc, in0_mcast_sender_noc_x, in0_mcast_sender_noc_y, 1);
    };
#if AMM_IL_ORDER == 0
    // ICACHE (DESIGN.md 2.51): one loop per role, the same operations in the same order as before; each loop holds only
    // its own path (the cross-bank core's per-block code fits RISCV NC's 512 B instruction cache).
    if (xbank >= nbanks) {
        for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
            dfb_in0.reserve_back(in0_block_num_tiles);
            credit();
            receiver_sem.wait(VALID);
            dfb_in0.push_back(in0_block_num_tiles);
        }
    } else {
        for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
            dfb_in0.reserve_back(in0_block_num_tiles);
            credit();
            issue_cross(block);
            receiver_sem.wait(VALID);
            dfb_in0.push_back(in0_block_num_tiles);
            noc_async_read_barrier();
            *il_done = block + 1;
            blk_tile0 += in1_next_block;
        }
    }
#else
    dfb_in0.reserve_back(in0_block_num_tiles);
    credit();
    for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
        const bool next = block + 1 < num_blocks_inner_dim;
#if AMM_IL_ORDER == 3
        volatile tt_l1_ptr uint32_t* rsem3 =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_compile_time_arg_val(5)));
        bool issued = xbank >= nbanks, x_done = issued, got = false, cred = !next;
        while (!(x_done && got && cred)) {
            invalidate_l1_cache();
            if (!issued && *il_go >= block + 1) {
                send_cross();
                issued = true;
            }
            if (issued && !x_done && ncrisc_noc_reads_flushed(noc_index)) {
                *il_done = block + 1;
                x_done = true;
            }
            if (!got && *rsem3 == VALID) {
                dfb_in0.push_back(in0_block_num_tiles);
                got = true;
            }
            if (got && !cred && dfb_in0.pages_reservable_at_back(in0_block_num_tiles)) {
                dfb_in0.reserve_back(in0_block_num_tiles);
                credit();
                cred = true;
            }
        }
#else
        if (xbank < nbanks) {
            issue_cross(block);
        }
#endif
#if AMM_IL_ORDER == 3
#elif AMM_IL_ORDER == 1
        receiver_sem.wait(VALID);
        dfb_in0.push_back(in0_block_num_tiles);
        if (next) {
            dfb_in0.reserve_back(in0_block_num_tiles);
            credit();
        }
        if (xbank < nbanks) {
            noc_async_read_barrier();
            *il_done = block + 1;
        }
#else
        volatile tt_l1_ptr uint32_t* rsem =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_compile_time_arg_val(5)));
        bool x_done = xbank >= nbanks, got = false, cred = !next;
        while (!(x_done && got && cred)) {
            invalidate_l1_cache();
            if (!x_done && ncrisc_noc_reads_flushed(noc_index)) {
                *il_done = block + 1;
                x_done = true;
            }
            if (!got && *rsem == VALID) {
                dfb_in0.push_back(in0_block_num_tiles);
                got = true;
            }
            if (got && !cred && dfb_in0.pages_reservable_at_back(in0_block_num_tiles)) {
                dfb_in0.reserve_back(in0_block_num_tiles);
                credit();
                cred = true;
            }
        }
#endif
        blk_tile0 += in1_next_block;
    }
#endif
    noc.async_atomic_barrier();
}

void kernel_main() {
    amm_il_recv();
#ifdef AMM_OUT_R1
    amm_out_r1(2);
#endif
}
