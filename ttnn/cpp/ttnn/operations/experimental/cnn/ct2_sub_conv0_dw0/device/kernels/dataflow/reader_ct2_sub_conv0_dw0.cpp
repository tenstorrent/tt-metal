// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t MEL_W = 128;
constexpr uint32_t MEL_ROW_BYTES = MEL_W * 2;  // 256 bytes
constexpr uint32_t BF16_ONE_HI = 0x3F800000u;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t len_addr = get_arg_val<uint32_t>(1);
    const uint32_t w0_addr = get_arg_val<uint32_t>(2);
    const uint32_t w1_addr = get_arg_val<uint32_t>(3);
    const uint32_t e_addr = get_arg_val<uint32_t>(4);
    const uint32_t pw0_w_addr = get_arg_val<uint32_t>(5);
    const uint32_t pw0_b_addr = get_arg_val<uint32_t>(6);
    const uint32_t n_strips = get_arg_val<uint32_t>(7);
    const uint32_t sb[2] = {get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(11)};
    const uint32_t sh_s[2] = {get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(12)};
    const uint32_t sh_n[2] = {get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(13)};
    const uint32_t is_sender = get_arg_val<uint32_t>(14);

    constexpr uint32_t cb_w0_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w1_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_e_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_patch_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_r_scratch_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_pw0_w_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_pw0_b_id = get_compile_time_arg_val(6);
    constexpr uint32_t B = get_compile_time_arg_val(7);
    constexpr uint32_t H0 = get_compile_time_arg_val(8);
    constexpr uint32_t H2 = get_compile_time_arg_val(9);
    constexpr uint32_t ROWS_PER_PAGE = get_compile_time_arg_val(10);
    constexpr uint32_t use_w_mcast = get_compile_time_arg_val(11);
    constexpr uint32_t w0_sem_id = get_compile_time_arg_val(12);
    constexpr uint32_t w1_sem_id = get_compile_time_arg_val(13);
    constexpr uint32_t mcast_x0 = get_compile_time_arg_val(14);
    constexpr uint32_t mcast_y0 = get_compile_time_arg_val(15);
    constexpr uint32_t mcast_x1 = get_compile_time_arg_val(16);
    constexpr uint32_t mcast_y1 = get_compile_time_arg_val(17);
    constexpr uint32_t num_mcast_dests = get_compile_time_arg_val(18);
    (void)H2;

    constexpr auto x_args = TensorAccessorArgs<19>();
    constexpr auto len_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w0_args = TensorAccessorArgs<len_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto e_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto pw0_w_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    constexpr auto pw0_b_args = TensorAccessorArgs<pw0_w_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto slen = TensorAccessor(len_args, len_addr);
    const auto sw0 = TensorAccessor(w0_args, w0_addr);
    const auto sw1 = TensorAccessor(w1_args, w1_addr);
    const auto se = TensorAccessor(e_args, e_addr);
    const auto spw0_w = TensorAccessor(pw0_w_args, pw0_w_addr);
    const auto spw0_b = TensorAccessor(pw0_b_args, pw0_b_addr);
    const Noc noc;

    CircularBuffer cb_w0(cb_w0_id);
    CircularBuffer cb_w1(cb_w1_id);
    CircularBuffer cb_e(cb_e_id);
    CircularBuffer cb_patch(cb_patch_id);
    CircularBuffer cb_r_scratch(cb_r_scratch_id);
    CircularBuffer cb_pw0_w(cb_pw0_w_id);
    CircularBuffer cb_pw0_b(cb_pw0_b_id);

    // 1. Zero ALL 4 tiles of cb_patch ONCE at startup (cols 10..31 stay 0.0 forever!)
    //    AND load cb_w0 (8 tiles) + lengths FIRST so Compute can start conv0 rows 0..1 immediately!
    const uint32_t patch_ring_base = cb_patch.get_write_ptr();
    for (uint32_t off = 0; off < 4 * TILE_BYTES; off += FACE_BYTES) {
        noc.async_read(
            UnicastEndpoint{},
            UnicastEndpoint{},
            FACE_BYTES,
            {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
            {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = patch_ring_base + off});
    }
    cb_w0.reserve_back(8);
    noc.async_read(slen, cb_r_scratch, 2 * B * 4, {.page_id = 0}, {.offset_bytes = 0});
    if constexpr (use_w_mcast != 0) {
        cb_e.reserve_back(6);
        cb_w1.reserve_back(80);
        cb_pw0_w.reserve_back(64);
        cb_pw0_b.reserve_back(8);
        if (is_sender) {
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(sw0, cb_w0, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            noc.async_read_barrier();
            auto mcast_cb = [&](uint32_t l1_addr, uint32_t nbytes) {
                const uint64_t dst = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, l1_addr);
                noc_async_write_multicast(l1_addr, dst, nbytes, num_mcast_dests);
            };
            mcast_cb(cb_w0.get_write_ptr(), 8 * TILE_BYTES);
            noc_async_write_barrier();
            {
                const uint32_t sem0_l1 = get_semaphore(w0_sem_id);
                volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_l1);
                *s0 = 1;
                const uint64_t m0 = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sem0_l1);
                noc_semaphore_set_multicast(sem0_l1, m0, num_mcast_dests);
                noc_async_write_barrier();
                *s0 = 0;
            }
            // Immediately read & multicast dw0/pw0 weights while the 109 peers run conv0 rows 0..1!
            for (uint32_t i = 0; i < 6; ++i) {
                noc.async_read(se, cb_e, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            for (uint32_t i = 0; i < 80; ++i) {
                noc.async_read(sw1, cb_w1, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            for (uint32_t i = 0; i < 64; ++i) {
                noc.async_read(spw0_w, cb_pw0_w, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(spw0_b, cb_pw0_b, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            noc.async_read_barrier();
            mcast_cb(cb_e.get_write_ptr(), 6 * TILE_BYTES);
            mcast_cb(cb_w1.get_write_ptr(), 80 * TILE_BYTES);
            mcast_cb(cb_pw0_w.get_write_ptr(), 64 * TILE_BYTES);
            mcast_cb(cb_pw0_b.get_write_ptr(), 8 * TILE_BYTES);
            noc_async_write_barrier();
            {
                const uint32_t sem1_l1 = get_semaphore(w1_sem_id);
                volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_l1);
                *s1 = 1;
                const uint64_t m1 = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sem1_l1);
                noc_semaphore_set_multicast(sem1_l1, m1, num_mcast_dests);
                noc_async_write_barrier();
                *s1 = 0;
            }
        } else {
            noc.async_read_barrier();
            volatile tt_l1_ptr uint32_t* s0 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w0_sem_id));
            noc_semaphore_wait(s0, 1);
            *s0 = 0;
        }
    } else {
        for (uint32_t i = 0; i < 8; ++i) {
            noc.async_read(sw0, cb_w0, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
        }
        noc.async_read_barrier();
    }
    invalidate_l1_cache();
    cb_w0.push_back(8);

    const uint32_t scratch_base = cb_r_scratch.get_write_ptr();
    const volatile tt_l1_ptr int32_t* len_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_base);
    int32_t L1[16];
    for (uint32_t b = 0; b < B; ++b) {
        L1[b] = len_ptr[b];
    }

    // Scratch layout:
    // [0..127]: lengths (B<=16)
    // [128..383]: zero_row (256B, 64B aligned)
    // [384..]: if ROWS_PER_PAGE==16: 2 x 4096B direct-mapped page cache (slot = pid & 1)
    //          else: 3 x 256B row slots (64B aligned)
    constexpr uint32_t ZERO_ROW_OFF = 128;
    constexpr uint32_t CACHE_BASE_OFF = 384;
    constexpr uint32_t PAGE_BYTES = ROWS_PER_PAGE * MEL_ROW_BYTES;
    {
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_base + ZERO_ROW_OFF);
        for (uint32_t i = 0; i < MEL_ROW_BYTES / 4; ++i) zp[i] = 0;
    }
    const uint16_t* const zero_row_ptr = reinterpret_cast<const uint16_t*>(scratch_base + ZERO_ROW_OFF);
    uint32_t cached_pid[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};

    auto load_dw_pw_weights = [&]() {
        if constexpr (use_w_mcast != 0) {
            if (!is_sender) {
                volatile tt_l1_ptr uint32_t* s1 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w1_sem_id));
                noc_semaphore_wait(s1, 1);
                *s1 = 0;
            }
        } else {
            cb_e.reserve_back(6);
            for (uint32_t i = 0; i < 6; ++i) {
                noc.async_read(se, cb_e, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            cb_w1.reserve_back(80);
            for (uint32_t i = 0; i < 80; ++i) {
                noc.async_read(sw1, cb_w1, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            cb_pw0_w.reserve_back(64);
            for (uint32_t i = 0; i < 64; ++i) {
                noc.async_read(spw0_w, cb_pw0_w, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            cb_pw0_b.reserve_back(8);
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(spw0_b, cb_pw0_b, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            noc.async_read_barrier();
        }
        cb_e.push_back(6);
        cb_w1.push_back(80);
        cb_pw0_w.push_back(64);
        cb_pw0_b.push_back(8);
    };

    if (n_strips == 0) {
        load_dw_pw_weights();
        return;
    }

    auto emit_conv0_row = [&](int32_t h1, int32_t l1_b, uint32_t batch_mel_base) {
        cb_patch.reserve_back(2);
        const uint32_t patch_base = cb_patch.get_write_ptr();
        if (h1 >= 0 && h1 < l1_b) {
            const int32_t ih0 = 2 * h1 - 1;
            const uint16_t* r_ptr[3];
            if constexpr (ROWS_PER_PAGE == 16) {
                bool need_barrier = false;
                for (uint32_t kh = 0; kh < 3; ++kh) {
                    const int32_t ih = ih0 + static_cast<int32_t>(kh);
                    if (ih >= 0 && ih < static_cast<int32_t>(H0)) {
                        const uint32_t g_row = batch_mel_base + static_cast<uint32_t>(ih);
                        const uint32_t pid = g_row >> 4;
                        const uint32_t slot = pid & 1u;
                        const uint32_t page_off = CACHE_BASE_OFF + slot * PAGE_BYTES;
                        if (cached_pid[slot] != pid) {
                            noc.async_read(sx, cb_r_scratch, PAGE_BYTES, {.page_id = pid}, {.offset_bytes = page_off});
                            cached_pid[slot] = pid;
                            need_barrier = true;
                        }
                        r_ptr[kh] = reinterpret_cast<const uint16_t*>(
                            scratch_base + page_off + (g_row & 15u) * MEL_ROW_BYTES);
                    } else {
                        r_ptr[kh] = zero_row_ptr;
                    }
                }
                if (need_barrier) {
                    noc.async_read_barrier();
                    invalidate_l1_cache();
                }
            } else {
                for (uint32_t kh = 0; kh < 3; ++kh) {
                    const int32_t ih = ih0 + static_cast<int32_t>(kh);
                    const uint32_t dst_off = CACHE_BASE_OFF + kh * MEL_ROW_BYTES;
                    if (ih >= 0 && ih < static_cast<int32_t>(H0)) {
                        noc.async_read(
                            sx,
                            cb_r_scratch,
                            MEL_ROW_BYTES,
                            {.page_id = batch_mel_base + static_cast<uint32_t>(ih)},
                            {.offset_bytes = dst_off});
                        r_ptr[kh] = reinterpret_cast<const uint16_t*>(scratch_base + dst_off);
                    } else {
                        r_ptr[kh] = zero_row_ptr;
                    }
                }
                noc.async_read_barrier();
                invalidate_l1_cache();
            }

            // Pack 64 pixels (w1=0..63) into Face 0 & Face 2 of 2 tiles using 32-bit packed stores
            // and register carry-over (left pad at w1=0 is 0; no padded row copy needed!).
            const uint16_t* r0 = r_ptr[0];
            const uint16_t* r1 = r_ptr[1];
            const uint16_t* r2 = r_ptr[2];
            uint32_t a0 = 0;
            uint32_t b0 = 0;
            uint32_t c0 = 0;
            uint32_t p = 0;
            for (uint32_t t = 0; t < 2; ++t) {
                const uint32_t t_addr = patch_base + t * TILE_BYTES;
                for (uint32_t f = 0; f < 2; ++f) {
                    uint32_t f_addr = t_addr + f * (2 * FACE_BYTES);
                    for (uint32_t r = 0; r < 16; ++r) {
                        const uint32_t a1 = r0[p];
                        const uint32_t a2 = r0[p + 1];
                        const uint32_t b1 = r1[p];
                        const uint32_t b2 = r1[p + 1];
                        const uint32_t c1 = r2[p];
                        const uint32_t c2 = r2[p + 1];
                        volatile tt_l1_ptr uint32_t* dst =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f_addr + r * 32);
                        dst[0] = a0 | (a1 << 16);
                        dst[1] = a2 | (b0 << 16);
                        dst[2] = b1 | (b2 << 16);
                        dst[3] = c0 | (c1 << 16);
                        dst[4] = c2 | BF16_ONE_HI;
                        a0 = a2;
                        b0 = b2;
                        c0 = c2;
                        p += 2;
                    }
                }
            }
        } else {
            // Masked/out-of-bounds h1 row: zero only columns 0..9 (5 uint32_t stores/row; cols 10..31 already 0!)
            for (uint32_t t = 0; t < 2; ++t) {
                const uint32_t t_addr = patch_base + t * TILE_BYTES;
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t f_addr = t_addr + f * (2 * FACE_BYTES);
                    for (uint32_t r = 0; r < 16; ++r) {
                        volatile tt_l1_ptr uint32_t* dst =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f_addr + r * 32);
                        dst[0] = 0;
                        dst[1] = 0;
                        dst[2] = 0;
                        dst[3] = 0;
                        dst[4] = 0;
                    }
                }
            }
        }
        cb_patch.push_back(2);
    };

    // 2. Process 1 or 2 contiguous strips; after pushing the first 2 conv0 rows into 4-tile cb_patch,
    //    load cb_e/w1/pw0_w/pw0_b overlapped with Compute running conv0 rows 0 & 1!
    bool dw_weights_loaded = false;
    for (uint32_t si = 0; si < n_strips; ++si) {
        const uint32_t b = sb[si];
        const int32_t h1_base = 2 * static_cast<int32_t>(sh_s[si]) - 1;
        const int32_t l1_b = L1[b];
        const uint32_t batch_mel_base = b * H0;
        const uint32_t conv0_rows = 2 * sh_n[si] + 1;
        for (uint32_t ri = 0; ri < conv0_rows; ++ri) {
            emit_conv0_row(h1_base + static_cast<int32_t>(ri), l1_b, batch_mel_base);
            if (!dw_weights_loaded && ri == 1) {
                load_dw_pw_weights();
                dw_weights_loaded = true;
            }
        }
    }
    if (!dw_weights_loaded) {
        load_dw_pw_weights();
    }
}
