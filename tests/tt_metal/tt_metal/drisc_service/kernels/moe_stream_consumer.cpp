// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Standalone CMD_STREAM consumer + Lead Tensix issuer kernel for correctness testing.
//
// All 4 Tensix cores per DRISC seat receive weight chunks over drisc_service's CMD_STREAM scatter
// path (supports both window == 0 cumulative GRANT mode and window > 0 ring-ACK mode).
//
// Core r == 0 on each seat also acts as the Lead Tensix: for each call it writes loads[],
// a 64 B StreamDesc, a 24 B CMD_STREAM KernelCommand, and rings the seat doorbell in DRISC L1.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t blk_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t window_blocks = get_compile_time_arg_val(1);  // 0 = direct cumulative GRANT mode
    constexpr uint32_t per_e = get_compile_time_arg_val(2);
    constexpr uint32_t n_load = get_compile_time_arg_val(3);
    constexpr uint32_t num_calls = get_compile_time_arg_val(4);
    constexpr uint32_t fan = get_compile_time_arg_val(5);
    constexpr uint32_t verify = get_compile_time_arg_val(6);
    constexpr uint32_t ring_l1_base = get_compile_time_arg_val(7);
    constexpr uint32_t sent_l1_addr = get_compile_time_arg_val(8);
    constexpr uint32_t staging_l1_addr = get_compile_time_arg_val(9);
    constexpr uint32_t results_l1_addr = get_compile_time_arg_val(10);
    constexpr uint32_t dma_read_cap = get_compile_time_arg_val(11);
    constexpr uint32_t num_receivers = get_compile_time_arg_val(12);

    const uint32_t drisc_ack_addr = get_arg_val<uint32_t>(0);
    const uint32_t drisc_x = get_arg_val<uint32_t>(1);
    const uint32_t drisc_y = get_arg_val<uint32_t>(2);
    const uint32_t is_lead = get_arg_val<uint32_t>(3);
    const uint32_t bank_recv_idx = get_arg_val<uint32_t>(4);  // 0..7 within bank (for tag verification)
    const uint32_t grant_window = get_arg_val<uint32_t>(5);   // effective buffer depth in blocks for GRANT mode

    const uint32_t chunks_per_call = n_load * per_e;
    const uint32_t total_blocks = num_calls * chunks_per_call;
    const uint32_t words_per_blk = blk_bytes >> 2;

    volatile tt_l1_ptr uint32_t* sent_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sent_l1_addr);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(results_l1_addr);
    const uint64_t drisc_ack_noc = get_noc_addr(drisc_x, drisc_y, drisc_ack_addr);

    // Lead Tensix runtime args (valid only when is_lead != 0).
    uint32_t dram_src_base = 0;
    uint32_t chunk_stride = 0;
    uint32_t desc_l1 = 0;
    uint32_t loads_l1 = 0;
    uint32_t queue_l1 = 0;
    uint32_t bell_l1 = 0;
    uint32_t init_doorbell = 0;
    uint16_t recv_xy[4] = {0, 0, 0, 0};
    if (is_lead) {
        dram_src_base = get_arg_val<uint32_t>(6);
        chunk_stride = get_arg_val<uint32_t>(7);
        desc_l1 = get_arg_val<uint32_t>(8);
        loads_l1 = get_arg_val<uint32_t>(9);
        queue_l1 = get_arg_val<uint32_t>(10);
        bell_l1 = get_arg_val<uint32_t>(11);
        init_doorbell = get_arg_val<uint32_t>(12);
        for (uint32_t r = 0; r < 4u; ++r) {
            recv_xy[r] = static_cast<uint16_t>(get_arg_val<uint32_t>(13u + r));
        }
    }

    // Loads list lives at rt arg offset 17 (shared by lead for posting and all cores for verification).
    uint32_t loads[32];
    for (uint32_t l = 0; l < n_load; ++l) {
        loads[l] = get_arg_val<uint32_t>(17u + l);
    }

    // Initial credit for window == 0 (direct cumulative GRANT mode): grant initial buffer window upfront.
    uint32_t cur_grant = 0u;
    if constexpr (window_blocks == 0u) {
        cur_grant = grant_window;
        noc_inline_dw_write(drisc_ack_noc, cur_grant);
    }

    auto post_call = [&](uint32_t call_idx, uint32_t call_base_seq) {
        const uint32_t seq = init_doorbell + call_idx;
        const uint32_t desc_slot_off = (seq & 3u) * 64u;
        const uint32_t q_off = (seq & 7u) * 24u;

        // 1. 64 B StreamDesc at staging_l1_addr + 0
        volatile tt_l1_ptr uint32_t* sd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging_l1_addr);
        sd[0] = dram_src_base;
        sd[1] = 0u;
        sd[2] = chunk_stride;
        sd[3] = loads_l1;
        sd[4] = ring_l1_base;
        sd[5] = sent_l1_addr;
        sd[6] = blk_bytes;
        sd[7] = window_blocks;
        sd[8] = chunks_per_call;
        sd[9] = num_receivers;  // num_receivers (1..4), max_coalesce = 0
        volatile tt_l1_ptr uint16_t* xy16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging_l1_addr + 40u);
        for (uint32_t r = 0; r < num_receivers; ++r) {
            xy16[r] = recv_xy[r];
        }
        for (uint32_t r = num_receivers; r < 8u; ++r) {
            xy16[r] = 0u;
        }
        sd[14] = (per_e & 0xFFFFu) | ((n_load & 0xFFFFu) << 16);
        // scatter_fan=fan, pipe_flags=0, stream_opts=0, dma_read_cap=dma_read_cap (0 -> DRISC default 4)
        sd[15] = (fan & 0xFFu) | ((dma_read_cap & 0xFFu) << 24);

        // 2. 24 B KernelCommand (CMD_STREAM = 3) aligned mod 16 to destination q_off.
        const uint32_t kc_l1 = staging_l1_addr + 64u + (q_off & 15u);
        volatile tt_l1_ptr uint32_t* kc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kc_l1);
        kc[0] = desc_l1 + desc_slot_off;
        kc[1] = 0u;
        kc[2] = call_base_seq;
        kc[3] = 0u;
        kc[4] = 0u;
        kc[5] = (3u << 12) << 16;  // CMD_STREAM in dst_noc_xy_addr top 4 bits

        // 3. Copy loads[] to 16B-aligned staging_l1_addr + 128.
        volatile tt_l1_ptr uint32_t* ld = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging_l1_addr + 128u);
        for (uint32_t i = 0; i < n_load; ++i) {
            ld[i] = loads[i];
        }
        (void)ld[0];
        asm volatile("fence" ::: "memory");

        const uint32_t loads_bytes = ((n_load * 4u) + 15u) & ~15u;
        noc_async_write(staging_l1_addr + 128u, get_noc_addr(drisc_x, drisc_y, loads_l1), loads_bytes);
        noc_async_write(staging_l1_addr, get_noc_addr(drisc_x, drisc_y, desc_l1 + desc_slot_off), 64u);
        noc_async_write(kc_l1, get_noc_addr(drisc_x, drisc_y, queue_l1 + q_off), 24u);
        noc_async_write_barrier();
        noc_inline_dw_write(get_noc_addr(drisc_x, drisc_y, bell_l1), seq + 1u);
    };

    uint32_t errs = 0u;
    uint32_t consumed = 0u;

    for (uint32_t call = 0; call < num_calls; ++call) {
        if (is_lead) {
            post_call(call, call * chunks_per_call);
        }
        for (uint32_t l = 0; l < n_load; ++l) {
            const uint32_t exp_id = loads[l] & 0xFFu;
            const uint32_t reg = (loads[l] >> 8) & 0xFFu;
            const uint32_t reg_base = ring_l1_base + reg * per_e * blk_bytes;
            for (uint32_t ce = 0; ce < per_e; ++ce) {
                const uint32_t target = consumed + 1u;
                while (static_cast<int32_t>(*sent_ptr - target) < 0) {
                }
                if constexpr (verify != 0u) {
                    const volatile tt_l1_ptr uint32_t* blk =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(reg_base + ce * blk_bytes);
                    const uint32_t tag =
                        0xA0000000u | ((exp_id & 0x3Fu) << 22) | ((ce & 0x1Fu) << 17) | ((bank_recv_idx & 0x7u) << 14);
                    const uint32_t w0 = blk[0];
                    const uint32_t wm = blk[words_per_blk >> 1];
                    const uint32_t wl = blk[words_per_blk - 1u];
                    if (w0 != (tag | 0u) || wm != (tag | ((words_per_blk >> 1) & 0x3FFFu)) ||
                        wl != (tag | ((words_per_blk - 1u) & 0x3FFFu))) {
                        ++errs;
                    }
                }
                consumed = target;
                // Release credit in batches of per_e (one expert region freed) or every 4 blocks.
                if constexpr (window_blocks == 0u) {
                    if (((ce + 1u) == per_e) || ((ce & 3u) == 3u)) {
                        cur_grant = consumed + grant_window;
                        noc_inline_dw_write(drisc_ack_noc, cur_grant);
                    }
                } else {
                    if (((ce + 1u) == per_e) || ((ce & 3u) == 3u)) {
                        noc_inline_dw_write(drisc_ack_noc, consumed);
                    }
                }
            }
        }
    }

    noc_async_write_barrier();
    res[0] = 0u;
    res[1] = 0u;
    res[2] = errs;
    res[3] = consumed;
    (void)total_blocks;
}
