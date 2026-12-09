// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The restore of D-in, the DFly2 draft section's input (fused/dfly2/d_in.py DraftIn; spec
// hy4_specs/dfly2_device_spec.md 3.4 row D-in, WP6): the root site's F := for each token row r the KEPT ROW of its
// source row src[r] when r is the first row of a block with a source (start[r] == position[r], src[r] < 8, the row
// live), else zeros. Draft layer 0's P1 then adds F to stream 0 (its leading post-mix, post = 1 on stream 0), where
// D-in's spread and post-mix left T'[id]: x = T'[t_a] + r(h) (h H''^T) of the source row on a first row, T'[mask] =
// E[mask] on a DRAFT row.
//
// One instance on each of the K site cores of the root chip. Core k:
//   1. reads the BLOCK page (16 words: src | start; written by this chip's IN hub in the same pass, embed_hub.cpp
//      HY4_IN_WALK == 3) and the positions page (16 words; the appends' page, which the step kernel wrote in that
//      program), both one 64-byte page in bank 0 of the root's DRAM;
//   2. reads its PY rows pages of the kept rows (fused/dfly2/state.py Keep: an interleaved DRAM tensor of rows pages
//      of the site's layout, BF16; pages k PY .. k PY + PY - 1, what RS-scale wrote from this core's F);
//   3. writes its F shard: piece (t, h, r) at byte t * 512 + (8 h + r) * 32 (16 BF16 values: half h of a face row of
//      the shard's 32-column tile t, fused/ihc_site layout.rows_to_pages) is the kept page's piece (t, h, src[r]), or
//      zeros. Word stores inside this core's L1.
// Data movement only: DRAM reads into this core's L1 and word stores in it. No circular buffer wait, no semaphore, no
// other core: it cannot stall on a peer. Rows are permuted and masked, never computed: F is the kept rows' bits.
//
// Compile-time args: the kept tensor's TensorAccessorArgs, then scratch CB, PY (rows pages a core), PAGE (bytes of a
//   rows page: 2048, BF16)
// Runtime args (per core): 0 the kept tensor's address  1 its first page here (k PY)  2 the BLOCK page's address
//   3 the positions page's address  4 F's address (this core's L1)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto kept_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = kept_args.next_compile_time_args_offset();
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(base + 0);
    constexpr uint32_t py = get_compile_time_arg_val(base + 1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(base + 2);
    constexpr uint32_t ROWS = 8;
    constexpr uint32_t IDS = 64;         // a page of 16 uint32
    constexpr uint32_t FACE = 512;       // a 16 x 16 BF16 face: 16 rows of 32 bytes
    constexpr uint32_t PIECE_WORDS = 8;  // 32 bytes
    constexpr uint32_t IDLE_FROM = 1u << 27;
    static_assert(page_bytes == 4 * FACE, "a rows page is a BF16 32 x 32 tile: four faces");

    const uint32_t kept_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_page = get_arg_val<uint32_t>(1);
    const uint32_t block_addr = get_arg_val<uint32_t>(2);
    const uint32_t positions_addr = get_arg_val<uint32_t>(3);
    const uint32_t f_addr = get_arg_val<uint32_t>(4);

    // scratch: [the BLOCK page | the positions page | PY kept pages], on a 64-byte boundary
    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63u) & ~63u;
    const uint32_t kept_l1 = scratch + 2 * IDS;
    noc_async_read(get_noc_addr_from_bank_id<true>(0, block_addr), scratch, IDS);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, positions_addr), scratch + IDS, IDS);
    const auto kept = TensorAccessor(kept_args, kept_addr, page_bytes);
    for (uint32_t q = 0; q < py; ++q) {
        noc_async_read(kept.get_noc_addr(first_page + q), kept_l1 + q * page_bytes, page_bytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    uint32_t take[ROWS];  // the kept row a token row gets, or ROWS: zeros
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t src = words[r];
        const uint32_t start = words[ROWS + r];
        const uint32_t position = words[16 + r];
        take[r] = (src < ROWS && position < IDLE_FROM && start == position) ? src : ROWS;
    }
    for (uint32_t t = 0; t < 4 * py; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                volatile tt_l1_ptr uint32_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f_addr + t * FACE + (8 * h + r) * 32);
                if (take[r] < ROWS) {
                    const volatile tt_l1_ptr uint32_t* src =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kept_l1 + t * FACE + (8 * h + take[r]) * 32);
                    for (uint32_t w = 0; w < PIECE_WORDS; ++w) {
                        dst[w] = src[w];
                    }
                } else {
                    for (uint32_t w = 0; w < PIECE_WORDS; ++w) {
                        dst[w] = 0;
                    }
                }
            }
        }
    }
}
