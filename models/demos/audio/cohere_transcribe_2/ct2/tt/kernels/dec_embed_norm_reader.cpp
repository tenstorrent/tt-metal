// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Decoder Token Embedding + Layer-0 RMSNorm Reader + X-Scatter (NCRISC, NOC0)
// B is a multiple of the 110 cores (BPC = B / 110 rows per core).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t tok_addr  = get_arg_val<uint32_t>(0);
    const uint32_t emb_addr  = get_arg_val<uint32_t>(1);
    const uint32_t w0_addr   = get_arg_val<uint32_t>(2);
    const uint32_t xout_addr = get_arg_val<uint32_t>(3);
    const uint32_t base_b    = get_arg_val<uint32_t>(4); // 0..N_CORES-1

    constexpr uint32_t scaler_pack = get_compile_time_arg_val(0); // packed 2x bf16(1/32 = 1/sqrt(1024))
    constexpr uint32_t B_DIM       = get_compile_time_arg_val(1); // B
    constexpr uint32_t B_PAD       = get_compile_time_arg_val(2); // B rounded up to a multiple of 32
    constexpr uint32_t BPC         = get_compile_time_arg_val(3); // batches per core (1 or 2)
    constexpr uint32_t N_CORES     = get_compile_time_arg_val(4); // 110
    constexpr auto tok_args  = TensorAccessorArgs<5>();
    constexpr auto emb_args  = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
    constexpr auto w0_args   = TensorAccessorArgs<emb_args.next_compile_time_args_offset()>();
    constexpr auto xout_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x      = 0; // 2 tiles (double-buffered)
    constexpr uint32_t cb_w      = 1; // 1 tile (2048B = 1024 bf16)
    constexpr uint32_t cb_scaler = 2; // 1 tile (1/32)
    constexpr uint32_t cb_rscr   = 6; // scratch: [0..4095]=tok_buf, [4096..4127]=32B zeros
    constexpr uint32_t TILE_BYTES = 2048;

    const auto tok_acc  = TensorAccessor(tok_args, tok_addr);
    const auto emb_acc  = TensorAccessor(emb_args, emb_addr);
    const auto w0_acc   = TensorAccessor(w0_args, w0_addr);
    const auto xout_acc = TensorAccessor(xout_args, xout_addr);

    cb_reserve_back(cb_w, 1);
    cb_reserve_back(cb_rscr, 1);
    uint32_t w_l1   = get_write_ptr(cb_w);
    uint32_t scr_l1 = get_write_ptr(cb_rscr);
    uint32_t tok_l1 = scr_l1;
    uint32_t z_l1   = scr_l1 + 4096u;

    // 1. Read in_tokens and w0_rm ONCE in parallel
    noc_async_read_page(0, tok_acc, tok_l1);
    noc_async_read_page(0, w0_acc, w_l1);

    // Fill cb_scaler (1/32) and 32B zero strip while reads are in flight
    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            sp[i] = scaler_pack;
        }
    }
    cb_push_back(cb_scaler, 1);

    if (B_DIM + base_b < B_PAD) {
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_l1);
        for (uint32_t i = 0; i < 8; ++i) zp[i] = 0;
    }

    noc_async_read_barrier();
    cb_push_back(cb_w, 1);

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* tok_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok_l1);

    // 2. Process all BPC batches assigned to this core
    for (uint32_t bi = 0; bi < BPC; ++bi) {
        const uint32_t b = base_b + bi * N_CORES;
        uint32_t tok = tok_ptr[b];
        cb_reserve_back(cb_x, 1);
        uint32_t x_l1 = get_write_ptr(cb_x);
        noc_async_read_page(tok, emb_acc, x_l1);
        noc_async_read_barrier();
        cb_push_back(cb_x, 1); // TRISC immediately starts 1-tile RMSNorm!

        // Concurrently scatter x_l1 (32 tiles x 2 halves of 32B) into tiled L1 x_out[tr, 0..31] row ri!
        uint32_t tr = b >> 5;
        uint32_t ri = b & 31u;
        uint32_t off0 = (ri < 16u) ? (ri * 32u) : (1024u + (ri - 16u) * 32u);
        uint32_t row_tile_base = tr * 32u;
        for (uint32_t k = 0; k < 32; ++k) {
            uint64_t a0 = xout_acc.get_noc_addr(row_tile_base + k, off0);
            uint32_t src = x_l1 + k * 64u;
            noc_async_write(src, a0, 32u);
            noc_async_write(src + 32u, a0 + 512u, 32u);
        }
        if constexpr (BPC > 1u) {
            // Ensure scatter from x_l1 finishes before cb_x slot could wrap around
            noc_async_writes_flushed();
        }
    }

    // Cores 0..(B_PAD-B_DIM-1) also zero padding row (B_DIM + base_b) in x_out
    if (B_DIM + base_b < B_PAD) {
        uint32_t bp = B_DIM + base_b;
        uint32_t trp = bp >> 5;
        uint32_t rip = bp & 31u;
        uint32_t offp = (rip < 16u) ? (rip * 32u) : (1024u + (rip - 16u) * 32u);
        uint32_t basep = trp * 32u;
        for (uint32_t k = 0; k < 32; ++k) {
            uint64_t a0 = xout_acc.get_noc_addr(basep + k, offp);
            noc_async_write(z_l1, a0, 32u);
            noc_async_write(z_l1, a0 + 512u, 32u);
        }
    }
    noc_async_write_barrier();
}
