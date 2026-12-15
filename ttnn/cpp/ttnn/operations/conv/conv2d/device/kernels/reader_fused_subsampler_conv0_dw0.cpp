// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Stage 0+1 Reader (v2):
// - Pre-zeros cb_p (4 tiles) ONCE at startup (cols 10..31 stay permanently zero -> eliminates ~380k volatile L1 stores!)
// - Non-volatile uint32_t mel patch packing (2 bf16 per store) after noc.async_read_barrier()!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t mel_addr = get_arg_val<uint32_t>(0);
    const uint32_t w0_addr = get_arg_val<uint32_t>(1);
    const uint32_t dw0_w_addr = get_arg_val<uint32_t>(2);
    const uint32_t dw0_b_addr = get_arg_val<uint32_t>(3);
    const uint32_t shift_addr = get_arg_val<uint32_t>(4);
    const uint32_t lens_addr = get_arg_val<uint32_t>(5);
    const uint32_t start_row = get_arg_val<uint32_t>(6);
    const uint32_t num_rows = get_arg_val<uint32_t>(7);
    const uint32_t is_sender = get_arg_val<uint32_t>(8);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Hin = get_compile_time_arg_val(1);   // 3584
    constexpr uint32_t H2 = get_compile_time_arg_val(2);    // 896
    constexpr uint32_t do_mcast = get_compile_time_arg_val(3);
    constexpr uint32_t ready_sem_id = get_compile_time_arg_val(4);
    constexpr uint32_t valid_sem_id = get_compile_time_arg_val(5);
    constexpr uint32_t mcast_x0 = get_compile_time_arg_val(6);
    constexpr uint32_t mcast_y0 = get_compile_time_arg_val(7);
    constexpr uint32_t mcast_x1 = get_compile_time_arg_val(8);
    constexpr uint32_t mcast_y1 = get_compile_time_arg_val(9);
    constexpr uint32_t mcast_num_dests = get_compile_time_arg_val(10);
    constexpr uint32_t sender_x = get_compile_time_arg_val(11);
    constexpr uint32_t sender_y = get_compile_time_arg_val(12);
    constexpr auto mel_args = TensorAccessorArgs<13>();
    constexpr auto w0_args = TensorAccessorArgs<mel_args.next_compile_time_args_offset()>();
    constexpr auto dw0_w_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto dw0_b_args = TensorAccessorArgs<dw0_w_args.next_compile_time_args_offset()>();
    constexpr auto shift_args = TensorAccessorArgs<dw0_b_args.next_compile_time_args_offset()>();
    constexpr auto lens_args = TensorAccessorArgs<shift_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_p = tt::CBIndex::c_0;
    constexpr uint32_t cb_id_w0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_id_dw0_w = tt::CBIndex::c_2;
    constexpr uint32_t cb_id_dw0_b = tt::CBIndex::c_3;
    constexpr uint32_t cb_id_shift = tt::CBIndex::c_4;
    constexpr uint32_t cb_id_scratch = tt::CBIndex::c_5;

    const uint32_t tile_bytes = get_tile_size(cb_id_p);  // 2048
    constexpr uint32_t mel_row_bytes = 256;              // 128 bf16 values
    constexpr uint32_t lens_row_bytes = 64;              // 16 int32 values (64B DRAM aligned)

    const auto s_mel = TensorAccessor(mel_args, mel_addr);
    const auto s_w0 = TensorAccessor(w0_args, w0_addr);
    const auto s_dw0_w = TensorAccessor(dw0_w_args, dw0_w_addr);
    const auto s_dw0_b = TensorAccessor(dw0_b_args, dw0_b_addr);
    const auto s_shift = TensorAccessor(shift_args, shift_addr);
    const auto s_lens = TensorAccessor(lens_args, lens_addr);

    CircularBuffer cb_p(cb_id_p);
    CircularBuffer cb_w0(cb_id_w0);
    CircularBuffer cb_dw0_w(cb_id_dw0_w);
    CircularBuffer cb_dw0_b(cb_id_dw0_b);
    CircularBuffer cb_shift(cb_id_shift);
    CircularBuffer cb_scratch(cb_id_scratch);

    // Load constant weights & shift matrices once (1-to-110 NoC multicast when full grid!)
    cb_w0.reserve_back(8);
    cb_dw0_w.reserve_back(72);
    cb_dw0_b.reserve_back(8);
    cb_shift.reserve_back(6);
    cb_scratch.reserve_back(3);
    cb_p.reserve_back(4);

    const uint32_t w0_l1 = cb_w0.get_write_ptr();
    const uint32_t dw0_w_l1 = cb_dw0_w.get_write_ptr();
    const uint32_t dw0_b_l1 = cb_dw0_b.get_write_ptr();
    const uint32_t shift_l1 = cb_shift.get_write_ptr();
    const uint32_t scratch_l1 = cb_scratch.get_write_ptr();
    const uint32_t lens_l1 = scratch_l1 + 1024;

    if constexpr (do_mcast == 1) {
        const uint32_t ready_sem_addr = get_semaphore(ready_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
        volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_sem_addr);

        if (is_sender) {
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(s_w0, CoreLocalMem<uint32_t>(w0_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t i = 0; i < 72; ++i) {
                noc.async_read(s_dw0_w, CoreLocalMem<uint32_t>(dw0_w_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(s_dw0_b, CoreLocalMem<uint32_t>(dw0_b_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t i = 0; i < 6; ++i) {
                noc.async_read(s_shift, CoreLocalMem<uint32_t>(shift_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t b = 0; b < B; ++b) {
                noc.async_read(s_lens, CoreLocalMem<uint32_t>(lens_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
            }
            volatile tt_l1_ptr uint32_t* p_init = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_p.get_write_ptr());
            for (uint32_t k = 0; k < 2048; ++k) {
                p_init[k] = 0;
            }
            noc.async_read_barrier();
            noc_semaphore_wait(ready_ptr, mcast_num_dests);
            *ready_ptr = 0;

            // Linked multicast: data + semaphore guaranteed ordered on Blackhole with zero barrier stalls!
            noc_async_write_multicast(
                w0_l1, get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, w0_l1), 8 * tile_bytes, mcast_num_dests, true);
            noc_async_write_multicast(
                dw0_w_l1, get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, dw0_w_l1), 72 * tile_bytes, mcast_num_dests, true);
            noc_async_write_multicast(
                dw0_b_l1, get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, dw0_b_l1), 8 * tile_bytes, mcast_num_dests, true);
            noc_async_write_multicast(
                shift_l1, get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, shift_l1), 6 * tile_bytes, mcast_num_dests, true);

            *valid_ptr = 1;
            uint64_t mcast_sem_addr = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, valid_sem_addr);
            noc_semaphore_set_multicast(valid_sem_addr, mcast_sem_addr, mcast_num_dests, false);
            noc_async_writes_flushed();
            *valid_ptr = 0;
        } else {
            uint64_t sender_ready_addr = get_noc_addr(sender_x, sender_y, ready_sem_addr);
            noc_semaphore_inc(sender_ready_addr, 1);
            for (uint32_t b = 0; b < B; ++b) {
                noc.async_read(s_lens, CoreLocalMem<uint32_t>(lens_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
            }
            volatile tt_l1_ptr uint32_t* p_init = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_p.get_write_ptr());
            for (uint32_t k = 0; k < 2048; ++k) {
                p_init[k] = 0;
            }
            noc.async_read_barrier();
            noc_semaphore_wait(valid_ptr, 1);
            *valid_ptr = 0;
        }
    } else {
        for (uint32_t i = 0; i < 8; ++i) {
            noc.async_read(s_w0, CoreLocalMem<uint32_t>(w0_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t i = 0; i < 72; ++i) {
            noc.async_read(s_dw0_w, CoreLocalMem<uint32_t>(dw0_w_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t i = 0; i < 8; ++i) {
            noc.async_read(s_dw0_b, CoreLocalMem<uint32_t>(dw0_b_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t i = 0; i < 6; ++i) {
            noc.async_read(s_shift, CoreLocalMem<uint32_t>(shift_l1 + i * tile_bytes), tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t b = 0; b < B; ++b) {
            noc.async_read(s_lens, CoreLocalMem<uint32_t>(lens_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
        }
        volatile tt_l1_ptr uint32_t* p_init = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_p.get_write_ptr());
        for (uint32_t k = 0; k < 2048; ++k) {
            p_init[k] = 0;
        }
        noc.async_read_barrier();
    }

    cb_w0.push_back(8);
    cb_dw0_w.push_back(72);
    cb_dw0_b.push_back(8);
    cb_shift.push_back(6);

    volatile tt_l1_ptr uint32_t* lens_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lens_l1);
    uint32_t L1_arr[64];
    uint32_t L2_arr[64];
    for (uint32_t b = 0; b < B; ++b) {
        L1_arr[b] = lens_ptr[b * 16 + 1];
        L2_arr[b] = lens_ptr[b * 16 + 2];
    }

    // 3 mel row buffers at scratch_l1 + 0, +256, +512
    const uint32_t mel_buf_addrs[3] = {scratch_l1, scratch_l1 + 256, scratch_l1 + 512};
    const uint16_t* m0 = reinterpret_cast<const uint16_t*>(mel_buf_addrs[0]);
    const uint16_t* m1 = reinterpret_cast<const uint16_t*>(mel_buf_addrs[1]);
    const uint16_t* m2 = reinterpret_cast<const uint16_t*>(mel_buf_addrs[2]);

    auto emit_conv0_row = [&](uint32_t b, int32_t h1, bool skip_all) {
        cb_p.reserve_back(2);
        const uint32_t p_l1 = cb_p.get_write_ptr();
        if (!skip_all && h1 >= 0 && static_cast<uint32_t>(h1) < L1_arr[b]) {
            const int32_t r_base = 2 * h1 - 1;
            const uint32_t mel_b_off = b * Hin;
            bool need_read = false;
            for (int32_t kr = 0; kr < 3; ++kr) {
                int32_t h0 = r_base + kr;
                if (h0 >= 0 && static_cast<uint32_t>(h0) < Hin) {
                    noc.async_read(
                        s_mel,
                        CoreLocalMem<uint32_t>(mel_buf_addrs[kr]),
                        mel_row_bytes,
                        {.page_id = mel_b_off + static_cast<uint32_t>(h0)},
                        {});
                    need_read = true;
                } else {
                    volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mel_buf_addrs[kr]);
                    for (uint32_t k = 0; k < 64; ++k) {
                        mb[k] = 0;
                    }
                }
            }
            if (need_read) {
                noc.async_read_barrier();
            }

            // Pack 64 rows into 2 tiles (Face 0 & Face 2, cols 0..9 only, 5 uint32_t stores/row!)
            volatile tt_l1_ptr uint32_t* p_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_l1);
            for (uint32_t t = 0; t < 2; ++t) {
                volatile tt_l1_ptr uint32_t* tile = p_u32 + t * 512;
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* face = tile + f * 256;
                    const uint32_t w1_start = t * 32 + f * 16;
                    for (uint32_t r = 0; r < 16; ++r) {
                        const uint32_t w0_c = (w1_start + r) << 1;
                        volatile tt_l1_ptr uint32_t* dst = face + (r << 3);
                        const uint32_t a0 = (w0_c > 0) ? m0[w0_c - 1] : 0u;
                        const uint32_t a1 = m0[w0_c];
                        const uint32_t a2 = m0[w0_c + 1];
                        const uint32_t b0 = (w0_c > 0) ? m1[w0_c - 1] : 0u;
                        const uint32_t b1 = m1[w0_c];
                        const uint32_t b2 = m1[w0_c + 1];
                        const uint32_t c0 = (w0_c > 0) ? m2[w0_c - 1] : 0u;
                        const uint32_t c1 = m2[w0_c];
                        const uint32_t c2 = m2[w0_c + 1];
                        dst[0] = a0 | (a1 << 16);
                        dst[1] = a2 | (b0 << 16);
                        dst[2] = b1 | (b2 << 16);
                        dst[3] = c0 | (c1 << 16);
                        dst[4] = c2 | (0x3F80u << 16);
                    }
                }
            }
        } else {
            // Zero only cols 0..9 of Face 0 & Face 2 (320 uint32_t stores instead of 1024!)
            volatile tt_l1_ptr uint32_t* p_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_l1);
            for (uint32_t t = 0; t < 2; ++t) {
                volatile tt_l1_ptr uint32_t* tile = p_u32 + t * 512;
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* face = tile + f * 256;
                    for (uint32_t r = 0; r < 16; ++r) {
                        volatile tt_l1_ptr uint32_t* dst = face + (r << 3);
                        dst[0] = 0;
                        dst[1] = 0;
                        dst[2] = 0;
                        dst[3] = 0;
                        dst[4] = 0;
                    }
                }
            }
        }
        cb_p.push_back(2);
    };

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t row_id = start_row + i;
        const uint32_t b = row_id / H2;
        const uint32_t h2 = row_id - b * H2;
        const bool skip_all = (h2 >= L2_arr[b]);
        const int32_t h1_mid = static_cast<int32_t>(2 * h2);

        if (i == 0 || h2 == 0) {
            emit_conv0_row(b, h1_mid - 1, skip_all);
        }
        emit_conv0_row(b, h1_mid, skip_all);
        emit_conv0_row(b, h1_mid + 1, skip_all);
    }
}
