// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC half of ct2_argmax_feedback: scans tiles [half_Vt .. Vt-1] of row `row_idx`
// using 64-byte-aligned double-buffered 8-tile row-slice reads (DRAM & L1 safe)
// and fast BF16 integer comparison, then pushes (best_key, best_idx) to cb_ncrisc_res.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t SLOT_BYTES = 2048;

static inline int16_t bf16_to_key(uint16_t raw) {
    int16_t v = static_cast<int16_t>(raw);
    return (v < 0) ? static_cast<int16_t>(v ^ 0x7FFF) : v;
}

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_idx_buf_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_start = get_arg_val<uint32_t>(2);
    const uint32_t b_count = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_buf_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_res_id = get_compile_time_arg_val(1);
    constexpr uint32_t V_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t use_row_indices = get_compile_time_arg_val(3);
    constexpr uint32_t B_max = get_compile_time_arg_val(4);
    constexpr uint32_t is_dram = get_compile_time_arg_val(5);

    constexpr auto logits_args = TensorAccessorArgs<6>();
    constexpr auto rowidx_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();

    const auto slogits = TensorAccessor(logits_args, logits_addr);
    const Noc noc;
    CircularBuffer cb_buf(cb_buf_id);
    CircularBuffer cb_res(cb_res_id);

    uint32_t row_idxs[4];
    if constexpr (use_row_indices != 0) {
        const auto sri = TensorAccessor(rowidx_args, row_idx_buf_addr);
        noc.async_read(sri, cb_res, B_max * 4, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr int32_t* rip = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_res.get_write_ptr());
        for (uint32_t bi = 0; bi < b_count; ++bi) {
            row_idxs[bi] = static_cast<uint32_t>(rip[b_start + bi]);
        }
    }

    constexpr uint32_t start_t = V_tiles / 2;
    const uint32_t buf_base = cb_buf.get_write_ptr();

    uint32_t bi = 0;
    while (bi < b_count) {
        const uint32_t row0 = (use_row_indices != 0) ? row_idxs[bi] : (b_start + bi);
        const uint32_t tile_row = row0 >> 5;
        const uint32_t in_tile_r0 = row0 & 31;
        const uint32_t half0 = in_tile_r0 >> 4;
        uint32_t grp_cnt = 1;
        if constexpr (use_row_indices == 0) {
            while (bi + grp_cnt < b_count) {
                const uint32_t rn = b_start + bi + grp_cnt;
                if ((rn >> 5) != tile_row || ((rn & 31) >> 4) != half0) {
                    break;
                }
                ++grp_cnt;
            }
        }
        const uint32_t row_tile_base = tile_row * V_tiles;
        const uint32_t raw_f0 = ((in_tile_r0 >= 16) ? 1024u : 0u) + ((in_tile_r0 & 15u) << 5);
        const uint32_t raw_end = raw_f0 + (grp_cnt << 5);
        const uint32_t f_off0 = (is_dram != 0) ? (raw_f0 & ~63u) : raw_f0;
        const uint32_t read_bytes = (is_dram != 0) ? (((raw_end + 63u) & ~63u) - f_off0) : (grp_cnt << 5);
        const uint32_t f_off1 = f_off0 + 512u;
        const uint32_t base_u32 = (raw_f0 - f_off0) >> 2;
        const uint32_t tile_slot_bytes = 2u * read_bytes;
        const uint32_t blk_tiles = SLOT_BYTES / tile_slot_bytes;
        const uint32_t tile_stride_u32 = tile_slot_bytes >> 2;
        const uint32_t face1_u32 = read_bytes >> 2;

        auto issue_chunk = [&](uint32_t t0, uint32_t n_t, uint32_t slot) {
            const uint32_t off_base = slot * SLOT_BYTES;
            for (uint32_t i = 0; i < n_t; ++i) {
                const uint32_t pid = row_tile_base + t0 + i;
                const uint32_t dst_off = off_base + i * tile_slot_bytes;
                noc.async_read(slogits, cb_buf, read_bytes, {.page_id = pid, .offset_bytes = f_off0}, {.offset_bytes = dst_off});
                noc.async_read(slogits, cb_buf, read_bytes, {.page_id = pid, .offset_bytes = f_off1}, {.offset_bytes = dst_off + read_bytes});
            }
        };

        int32_t best_key[4] = {-32768, -32768, -32768, -32768};
        uint32_t best_idx[4] = {start_t * 32, start_t * 32, start_t * 32, start_t * 32};

        if (start_t < V_tiles) {
            uint32_t cur_slot = 0;
            uint32_t t = start_t;
            uint32_t cur_n = (V_tiles - t < blk_tiles) ? (V_tiles - t) : blk_tiles;
            issue_chunk(t, cur_n, cur_slot);

            while (t < V_tiles) {
                const uint32_t next_t = t + cur_n;
                const uint32_t next_slot = cur_slot ^ 1;
                const uint32_t next_n = (next_t < V_tiles) ? ((V_tiles - next_t < blk_tiles) ? (V_tiles - next_t) : blk_tiles) : 0;

                noc.async_read_barrier();
                if (next_n > 0) {
                    issue_chunk(next_t, next_n, next_slot);
                }
                invalidate_l1_cache();

                const uint32_t* base_p =
                    reinterpret_cast<const uint32_t*>(buf_base + cur_slot * SLOT_BYTES);
                for (uint32_t j = 0; j < grp_cnt; ++j) {
                    const uint32_t row_off = base_u32 + (j << 3);
                    int32_t bk = best_key[j];
                    uint32_t bx = best_idx[j];
                    uint32_t idx = t * 32;
                    for (uint32_t ti = 0; ti < cur_n; ++ti) {
                        const uint32_t* p0 = base_p + ti * tile_stride_u32 + row_off;
                        const uint32_t* p1 = p0 + face1_u32;
                        if (bk >= 0) {
                            for (uint32_t k = 0; k < 8; ++k) {
                                const uint32_t w = p0[k];
                                const int16_t v0 = static_cast<int16_t>(w & 0xFFFFu);
                                if (v0 > bk) { bk = v0; bx = idx; }
                                const int16_t v1 = static_cast<int16_t>(w >> 16);
                                if (v1 > bk) { bk = v1; bx = idx + 1; }
                                idx += 2;
                            }
                            for (uint32_t k = 0; k < 8; ++k) {
                                const uint32_t w = p1[k];
                                const int16_t v0 = static_cast<int16_t>(w & 0xFFFFu);
                                if (v0 > bk) { bk = v0; bx = idx; }
                                const int16_t v1 = static_cast<int16_t>(w >> 16);
                                if (v1 > bk) { bk = v1; bx = idx + 1; }
                                idx += 2;
                            }
                        } else {
                            for (uint32_t k = 0; k < 8; ++k) {
                                const uint32_t w = p0[k];
                                const int32_t v0 = bf16_to_key(static_cast<uint16_t>(w & 0xFFFFu));
                                if (v0 > bk) { bk = v0; bx = idx; }
                                const int32_t v1 = bf16_to_key(static_cast<uint16_t>(w >> 16));
                                if (v1 > bk) { bk = v1; bx = idx + 1; }
                                idx += 2;
                            }
                            for (uint32_t k = 0; k < 8; ++k) {
                                const uint32_t w = p1[k];
                                const int32_t v0 = bf16_to_key(static_cast<uint16_t>(w & 0xFFFFu));
                                if (v0 > bk) { bk = v0; bx = idx; }
                                const int32_t v1 = bf16_to_key(static_cast<uint16_t>(w >> 16));
                                if (v1 > bk) { bk = v1; bx = idx + 1; }
                                idx += 2;
                            }
                        }
                    }
                    best_key[j] = bk;
                    best_idx[j] = bx;
                }

                t = next_t;
                cur_n = next_n;
                cur_slot = next_slot;
            }
        }

        for (uint32_t j = 0; j < grp_cnt; ++j) {
            cb_res.reserve_back(1);
            volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_res.get_write_ptr());
            out[0] = static_cast<uint32_t>(best_key[j]);
            out[1] = best_idx[j];
            cb_res.push_back(1);
        }
        bi += grp_cnt;
    }
}
