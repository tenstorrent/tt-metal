// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// layer_kernels.embed_rows, reader. Per position p = r * Ct + c (row-tile r, column-tile c):
//   CB_IN: v, a, text tiles (fp32 page p of each), CB_RV: row 0 of the keep / e_t / e_0 vector tiles (page c; the
//   compute kernel broadcasts row 0 exactly), and per row-tile (before its first position) CB_MB: the masks m0, m1,
//   m2 and the noisy mask (fp32 [.., R, 1], column 0) broadcast over the 32 columns.
// TEXT_MAP: text holds only some row-tiles (each device its own: the rows holding text there); tensor 10 is a uint32
//   row-major [1, 1, 1, RT] per device, row-tile r -> its tile row in text, or 0xFFFF (a zero tile instead).
// fp32 tile layout: datum (t, c) at word ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;
}  // namespace

void kernel_main() {
    const auto [start_pos, num_pos] = core_work();

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mb = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rv = get_compile_time_arg_val(2);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(3);
    constexpr uint32_t Ct = get_compile_time_arg_val(4);
    // tensors: 0 v, 1 a, 2 text, 3 m0, 4 m1, 5 m2, 6 noisy, 7 keep, 8 e_t, 9 e_0 (common args in this order)
    constexpr auto a0 = TensorAccessorArgs<5>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
    constexpr auto a7 = TensorAccessorArgs<a6.next_compile_time_args_offset()>();
    constexpr auto a8 = TensorAccessorArgs<a7.next_compile_time_args_offset()>();
    constexpr auto a9 = TensorAccessorArgs<a8.next_compile_time_args_offset()>();
    const auto s_v = TensorAccessor(a0, get_common_arg_val<uint32_t>(0));
    const auto s_a = TensorAccessor(a1, get_common_arg_val<uint32_t>(1));
    const auto s_t = TensorAccessor(a2, get_common_arg_val<uint32_t>(2));
    const auto s_m0 = TensorAccessor(a3, get_common_arg_val<uint32_t>(3));
    const auto s_m1 = TensorAccessor(a4, get_common_arg_val<uint32_t>(4));
    const auto s_m2 = TensorAccessor(a5, get_common_arg_val<uint32_t>(5));
    const auto s_nm = TensorAccessor(a6, get_common_arg_val<uint32_t>(6));
    const auto s_keep = TensorAccessor(a7, get_common_arg_val<uint32_t>(7));
    const auto s_et = TensorAccessor(a8, get_common_arg_val<uint32_t>(8));
    const auto s_e0 = TensorAccessor(a9, get_common_arg_val<uint32_t>(9));

    Noc noc;
    CircularBuffer cbin(cb_in), cbmb(cb_mb), cbrv(cb_rv), cbraw(cb_raw);
#ifdef TEXT_MAP
    // raw pages 0-3: the masks; 4: the text row-tile map; 5: a zero tile
    cbraw.reserve_back(6);
    const uint32_t raw = get_write_ptr(cb_raw);
    constexpr auto a10 = TensorAccessorArgs<a9.next_compile_time_args_offset()>();
    const auto s_map = TensorAccessor(a10, get_common_arg_val<uint32_t>(10));
    noc_async_read(s_map.get_noc_addr(0), raw + 4 * FP, TEXT_MAP_BYTES);
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + 5 * FP);
        for (uint32_t i = 0; i < FP / 4; ++i) {
            z[i] = 0;
        }
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* text_map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + 4 * FP);
    const uint64_t zero_tile = get_noc_addr(raw + 5 * FP);
#else
    cbraw.reserve_back(4);
    const uint32_t raw = get_write_ptr(cb_raw);
#endif

    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;
        if (r != cur_r) {
            noc.async_read(s_m0, cbraw, FP, {.page_id = r}, {.offset_bytes = 0 * FP});
            noc.async_read(s_m1, cbraw, FP, {.page_id = r}, {.offset_bytes = 1 * FP});
            noc.async_read(s_m2, cbraw, FP, {.page_id = r}, {.offset_bytes = 2 * FP});
            noc.async_read(s_nm, cbraw, FP, {.page_id = r}, {.offset_bytes = 3 * FP});
            noc.async_read_barrier();
            cbmb.reserve_back(4);
            const uint32_t mb = get_write_ptr(cb_mb);
            for (uint32_t k = 0; k < 4; ++k) {
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + k * FP);
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mb + k * FP);
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t v = src[tile_word(t, 0)];
                    const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                    for (uint32_t j = 0; j < 16; ++j) {
                        dst[b0 + j] = v;
                        dst[b0 + 256 + j] = v;
                    }
                }
            }
            cbmb.push_back(4);
            cur_r = r;
        }
        cbin.reserve_back(3);
        noc.async_read(s_v, cbin, FP, {.page_id = p}, {.offset_bytes = 0 * FP});
        noc.async_read(s_a, cbin, FP, {.page_id = p}, {.offset_bytes = 1 * FP});
#ifdef TEXT_MAP
        const uint32_t tr = text_map[r];
        if (tr == 0xFFFFu) {
            noc_async_read(zero_tile, get_write_ptr(cb_in) + 2 * FP, FP);
        } else {
            noc.async_read(s_t, cbin, FP, {.page_id = tr * Ct + c}, {.offset_bytes = 2 * FP});
        }
#else
        noc.async_read(s_t, cbin, FP, {.page_id = p}, {.offset_bytes = 2 * FP});
#endif
        cbrv.reserve_back(3);
        const uint32_t rv = get_write_ptr(cb_rv);
        // row 0 of faces 0 and 1 (64 bytes each) of each vector's column tile c
        noc_async_read(s_keep.get_noc_addr(c, 0), rv + 0 * FP, 64);
        noc_async_read(s_keep.get_noc_addr(c, 1024), rv + 0 * FP + 1024, 64);
        noc_async_read(s_et.get_noc_addr(c, 0), rv + 1 * FP, 64);
        noc_async_read(s_et.get_noc_addr(c, 1024), rv + 1 * FP + 1024, 64);
        noc_async_read(s_e0.get_noc_addr(c, 0), rv + 2 * FP, 64);
        noc_async_read(s_e0.get_noc_addr(c, 1024), rv + 2 * FP + 1024, 64);
        noc.async_read_barrier();
        noc_async_read_barrier();
        cbin.push_back(3);
        cbrv.push_back(3);
    }
}
