// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 1D, the dedicated in0 sender's reader (FAB, DESIGN.md 2.41 item 4: the fabric bit). Under the fabric bit
// every NoC1 DRAM read must be <= 1 KiB per command; the 1D in0 sender reads its activation pages on NoC1 and would
// split each 2 KiB page into two commands (the issue then binds il_q27_inproj_m128). The dedicated sender is one extra
// core (one row below the slices' box, no weight columns, no compute, no output): this kernel (RISCV_0, NoC0) reads the
// pages whole through the MRISC doors (bank-id addresses built for NoC0), the multicaster in0d_mc.cpp (RISCV_1, NoC1)
// sends them into the box. Each RISC keeps one NoC (K1); no DRAM read on NoC1 at all on this core.
// Slots: block g lands in slot g % IN0_NSLOT of the in0 CB (the receivers' CB layout: CB base + slot x block bytes).
// Handshake in L1 (semaphores AMM_DED_SEM = blocks landed, written here; AMM_DED_SEM + 1 = blocks sent, written by the
// multicaster): block g is read once block g - IN0_NSLOT has been sent (its slot left L1); the landed count follows each
// block's transaction-id barrier, one block behind its issue (two blocks in flight).
// Compile-time args: as mm2d_in0_sender.cpp (1 Kt, 4 ibw, 5 block height, 6 block tiles, 12 K blocks), 28 IN0_DRAM.
// Runtime args: 0 in0 address, 1 first tile, 6 rows of the block inside the tensor.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

#include "amm_icpf.h"  // ICACHE: the kernel-scoped I$ prefetcher experiment (off unless AMM_IC_PREFETCH)
void kernel_main() {
    AMM_IC_PREFETCH_SCOPE;
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t ibw = get_compile_time_arg_val(4);
    constexpr uint32_t bh = get_compile_time_arg_val(5);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t nblocks = get_compile_time_arg_val(12);
    constexpr uint32_t IN0_DRAM = get_compile_time_arg_val(28);
    static_assert(IN0_DRAM == 1, "in0d_rd: a DRAM activation (the planner offers the dedicated sender only then)");
    constexpr uint32_t cb_in0 = 0;
#ifndef IN0_NSLOT
#define IN0_NSLOT 2
#endif
    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile0 = get_arg_val<uint32_t>(1);
    const uint32_t rows = get_arg_val<uint32_t>(6);
    const uint32_t tb = get_tile_size(cb_in0);
    const uint32_t block_bytes = block_tiles * tb;
    const uint32_t cb_base = get_write_ptr(cb_in0);  // the CB's first slot (fresh program: write pointer at base)
    volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_DED_SEM));
    volatile tt_l1_ptr uint32_t* sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_DED_SEM + 1));
    const uint32_t npages = (rows < bh ? rows : bh) * ibw;
    // pages of K block g in page order (bank and offset by counters), as mm2d_in0_sender.cpp's read_pages
    auto read_block = [&](uint32_t g) {
        noc_async_read_set_trid((g % 15) + 1);
        uint32_t prow = tile0 + g * ibw;
        uint32_t dst = cb_base + (g % IN0_NSLOT) * block_bytes;
        for (uint32_t h = 0; h * ibw < npages; ++h) {
            uint32_t bank = prow % NUM_DRAM_BANKS, off = in0_addr + (prow / NUM_DRAM_BANKS) * tb;
            for (uint32_t w = 0; w < ibw; ++w) {
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, off), dst, tb);
                dst += tb;
                if (++bank == NUM_DRAM_BANKS) {
                    bank = 0;
                    off += tb;
                }
            }
            prow += Kt;
        }
        noc_async_read_set_trid(0);
    };
    for (uint32_t g = 0; g < nblocks; ++g) {
        {
            DeviceZoneScopedN("D0_SLOT");
            while (g >= *sent + IN0_NSLOT) {  // slot g % IN0_NSLOT: block g - IN0_NSLOT has left L1
                invalidate_l1_cache();
            }
        }
        read_block(g);
        if (g > 0) {
            DeviceZoneScopedN("D0_LAND");
            noc_async_read_barrier_with_trid(((g - 1) % 15) + 1);
            *landed = g;  // blocks 0 .. g - 1 have landed
        }
    }
    noc_async_read_barrier();
    *landed = nblocks;
}
