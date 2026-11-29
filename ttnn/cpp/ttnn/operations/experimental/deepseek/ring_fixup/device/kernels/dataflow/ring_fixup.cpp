// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// spec_ring_fixup (see ring_fixup.hpp). Each worker owns tiles [begin, end) of the layers' shadow-sized tile grids
// (layer-major, then tile row, then tile column) and handles the ones whose tile row is in the span: a tile with no
// rejected row is copied ring -> shadow; one with rejected rows gets those rows from the shadow, then is written to
// both. BFLOAT16 32 x 32 tiles: row r is 32 bytes in face (r / 16) * 2 and 32 bytes in the next face.
//
// Compile-time args: cb, tile_bytes, tile columns, tiles per layer, info words, info slot bytes, batch, then
// TensorAccessorArgs of a ring, a shadow and the info tensor.
// Runtime args: info_addr, begin, end, n_layers, ring addresses, shadow addresses.

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t dt = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_layer = get_compile_time_arg_val(3);
    constexpr uint32_t info_words = get_compile_time_arg_val(4);
    constexpr uint32_t info_slot = get_compile_time_arg_val(5);
    constexpr uint32_t batch = get_compile_time_arg_val(6);
    constexpr auto ring_args = TensorAccessorArgs<7>();
    constexpr auto shadow_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
    constexpr auto info_args = TensorAccessorArgs<shadow_args.next_compile_time_args_offset()>();

    const uint32_t info_addr = get_arg_val<uint32_t>(0);
    const uint32_t begin = get_arg_val<uint32_t>(1);
    const uint32_t end = get_arg_val<uint32_t>(2);
    const uint32_t n_layers = get_arg_val<uint32_t>(3);
    if (begin >= end) {
        return;
    }

    const uint32_t base = get_write_ptr(cb);
    const uint32_t ring_l1 = base + info_slot;
    const uint32_t shadow_l1 = ring_l1 + batch * tile_bytes;

    const auto info = TensorAccessor(info_args, info_addr, info_words * sizeof(int32_t));
    noc_async_read_page(0, info, base);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* w = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base);
    const int32_t span_lo = w[0] / 32;
    const int32_t span_hi = (w[0] + w[1]) / 32;
    int32_t rejected[64];
    uint32_t n_rej = 0;
    for (uint32_t k = 2; k < info_words; ++k) {
        if (w[k] >= 0) {
            rejected[n_rej++] = w[k];
        }
    }

    uint32_t layer_of[batch], page_of[batch], mask_of[batch];
    uint32_t t = begin;
    while (t < end) {
        uint32_t n = 0;
        while (t < end && n < batch) {
            const uint32_t layer = t / tiles_per_layer;
            const uint32_t rem = t - layer * tiles_per_layer;
            const int32_t tr = static_cast<int32_t>(rem / dt);
            ++t;
            if (tr < span_lo || tr >= span_hi) {
                continue;
            }
            uint32_t mask = 0;
            for (uint32_t k = 0; k < n_rej; ++k) {
                if (rejected[k] / 32 == tr) {
                    mask |= 1u << (rejected[k] % 32);
                }
            }
            layer_of[n] = layer;
            page_of[n] = rem;
            mask_of[n] = mask;
            ++n;
        }
        if (n == 0) {
            continue;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const auto ring = TensorAccessor(ring_args, get_arg_val<uint32_t>(4 + layer_of[i]), tile_bytes);
            noc_async_read_page(page_of[i], ring, ring_l1 + i * tile_bytes);
            if (mask_of[i]) {
                const auto shadow =
                    TensorAccessor(shadow_args, get_arg_val<uint32_t>(4 + n_layers + layer_of[i]), tile_bytes);
                noc_async_read_page(page_of[i], shadow, shadow_l1 + i * tile_bytes);
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t mask = mask_of[i];
            if (!mask) {
                continue;
            }
            for (uint32_t r = 0; r < 32; ++r) {
                if (!(mask & (1u << r))) {
                    continue;
                }
                const uint32_t off = (r / 16) * 2 * 512 + (r % 16) * 32;
                for (uint32_t f = 0; f < 2; ++f) {
                    volatile tt_l1_ptr uint32_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring_l1 + i * tile_bytes + off + f * 512);
                    volatile tt_l1_ptr uint32_t* src =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(shadow_l1 + i * tile_bytes + off + f * 512);
                    for (uint32_t q = 0; q < 8; ++q) {
                        dst[q] = src[q];
                    }
                }
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            const auto shadow =
                TensorAccessor(shadow_args, get_arg_val<uint32_t>(4 + n_layers + layer_of[i]), tile_bytes);
            noc_async_write_page(page_of[i], shadow, ring_l1 + i * tile_bytes);
            if (mask_of[i]) {
                const auto ring = TensorAccessor(ring_args, get_arg_val<uint32_t>(4 + layer_of[i]), tile_bytes);
                noc_async_write_page(page_of[i], ring, ring_l1 + i * tile_bytes);
            }
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
