// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for gdn_conv_decode. Per work unit (tile column t of [1, B, C]) it reads the K window taps, x and the K
// weight taps of the column, shifts the window in place (tap j <- tap j + 1, tap K-1 <- x) and hands the conv
// inputs to compute. With a mask, only the rows (users) whose mask value is nonzero shift; the others keep their
// window. The column is this core's alone, so the in-place shift never races another core.
//
// Runtime args:
//   0  x_addr   1  start_unit   2  num_units   3  mask_addr (0 without a mask)
//   4 .. 4+K-1  window tap addrs   4+K .. 4+2K-1  weight tap addrs
//
// Compile-time args: K, has_mask, then TensorAccessorArgs for x, the window taps, the weight taps (and mask, with a
// mask). Every window tap shares tap 0's accessor args, and so does every weight tap.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_in = tt::CBIndex::c_0;    // window taps 0 .. K-1, then x
constexpr uint32_t cb_w = tt::CBIndex::c_1;     // weight taps 0 .. K-1
constexpr uint32_t cb_next = tt::CBIndex::c_2;  // scratch: the shifted window
constexpr uint32_t cb_mask = tt::CBIndex::c_3;  // scratch: the mask tile

// bf16 tile: four 16x16 faces of 512 bytes, a face row is 32 bytes.
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t FACE_ROW_BYTES = 32;
constexpr uint32_t ALL_ROWS = 0xffffffff;

// Byte offset of row r (0..31) inside the left face pair of a tile; the right half of the row is FACE_BYTES later.
inline uint32_t row_offset(uint32_t r) { return (r / 16) * 2 * FACE_BYTES + (r % 16) * FACE_ROW_BYTES; }

// The rows (users) that take the step, one bit per row: those whose mask value (element [r, 0] of the [1, B, 1]
// mask) is nonzero; every row without a mask. A template, so that without a mask the mask's accessor args (which
// then do not exist) are never instantiated: if constexpr discards only inside a template.
template <bool has_mask, uint32_t mask_args_offset>
inline uint32_t taking_rows(const Noc& noc, uint32_t tile_bytes) {
    if constexpr (!has_mask) {
        return ALL_ROWS;
    } else {
        constexpr auto mask_args = TensorAccessorArgs<mask_args_offset>();
        const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(3), tile_bytes);
        CircularBuffer mask_cb(cb_mask);
        noc.async_read(mask, mask_cb, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        const auto base = mask_cb.get_write_ptr();
        uint32_t rows = 0;
        for (uint32_t r = 0; r < 32; r++) {
            const uint16_t v = *reinterpret_cast<volatile uint16_t*>(base + row_offset(r));
            if ((v & 0x7fff) != 0) {  // bf16 bits: +0 and -0 hold
                rows |= 1u << r;
            }
        }
        return rows;
    }
}

// dst := src, one tile.
inline void copy_tile_l1(uint32_t dst, uint32_t src, uint32_t tile_bytes) {
    auto* d = reinterpret_cast<volatile uint32_t*>(dst);
    auto* s = reinterpret_cast<volatile uint32_t*>(src);
    for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); i++) {
        d[i] = s[i];
    }
}

// Row r of dst := row r of src, both halves.
inline void copy_row_l1(uint32_t dst, uint32_t src, uint32_t r) {
    for (uint32_t half = 0; half < 2; half++) {
        const uint32_t off = row_offset(r) + half * FACE_BYTES;
        auto* d = reinterpret_cast<volatile uint32_t*>(dst + off);
        auto* s = reinterpret_cast<volatile uint32_t*>(src + off);
        for (uint32_t i = 0; i < FACE_ROW_BYTES / sizeof(uint32_t); i++) {
            d[i] = s[i];
        }
    }
}

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr bool has_mask = get_compile_time_arg_val(1) == 1;

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    constexpr uint32_t window_arg = 4;
    constexpr uint32_t weight_arg = 4 + K;

    constexpr uint32_t tile_bytes = get_tile_size(cb_in);

    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto win_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);

    Noc noc;
    CircularBuffer in_cb(cb_in), w_cb(cb_w), next_cb(cb_next);

    const uint32_t rows = taking_rows<has_mask, w_args.next_compile_time_args_offset()>(noc, tile_bytes);

    for (uint32_t t = start_unit; t < start_unit + num_units; t++) {
        in_cb.reserve_back(K + 1);
        w_cb.reserve_back(K);
        for (uint32_t j = 0; j < K; j++) {
            const auto tap = TensorAccessor(win_args, get_arg_val<uint32_t>(window_arg + j), tile_bytes);
            noc.async_read(tap, in_cb, tile_bytes, {.page_id = t}, {.offset_bytes = j * tile_bytes});
            const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(weight_arg + j), tile_bytes);
            noc.async_read(w, w_cb, tile_bytes, {.page_id = t}, {.offset_bytes = j * tile_bytes});
        }
        noc.async_read(x, in_cb, tile_bytes, {.page_id = t}, {.offset_bytes = K * tile_bytes});
        noc.async_read_barrier();

        // The shifted window: tap j takes tap j + 1 (tap K-1 takes x) on the rows that take the step, and keeps its
        // own rows elsewhere. Built in cb_next, so the conv inputs in cb_in stay as read.
        const uint32_t in_base = in_cb.get_write_ptr();
        const uint32_t next_base = next_cb.get_write_ptr();
        for (uint32_t j = 0; j < K; j++) {
            const uint32_t old_tile = in_base + j * tile_bytes;
            const uint32_t new_tile = in_base + (j + 1) * tile_bytes;
            const uint32_t dst = next_base + j * tile_bytes;
            if (rows == ALL_ROWS) {
                copy_tile_l1(dst, new_tile, tile_bytes);
            } else {
                copy_tile_l1(dst, old_tile, tile_bytes);
                for (uint32_t r = 0; r < 32; r++) {
                    if (rows & (1u << r)) {
                        copy_row_l1(dst, new_tile, r);
                    }
                }
            }
            const auto tap = TensorAccessor(win_args, get_arg_val<uint32_t>(window_arg + j), tile_bytes);
            noc.async_write(
                use<CircularBuffer::AddrSelector::WRITE_PTR>(next_cb),
                tap,
                tile_bytes,
                {.offset_bytes = j * tile_bytes},
                {.page_id = t});
        }
        noc.async_write_barrier();

        in_cb.push_back(K + 1);
        w_cb.push_back(K);
    }
}
