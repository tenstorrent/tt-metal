// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// BRISC half of ct2_argmax_feedback: scans tiles [0 .. half_Vt-1] in parallel with NCRISC
// using 64B-aligned DRAM/L1-safe reads, merges winners, gathers B token IDs onto core 0,
// writes toks_out (and optionally increments cur_pos & rope_idx in-place!).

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
    const uint32_t toks_out_addr = get_arg_val<uint32_t>(1);
    const uint32_t cur_pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t rope_idx_addr = get_arg_val<uint32_t>(3);
    const uint32_t row_idx_buf_addr = get_arg_val<uint32_t>(4);
    const uint32_t b_start = get_arg_val<uint32_t>(5);
    const uint32_t b_count = get_arg_val<uint32_t>(6);
    const uint32_t is_core0 = get_arg_val<uint32_t>(7);
    const uint32_t num_active_cores = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_buf_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_res_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_gather_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_pos_id = get_compile_time_arg_val(3);
    constexpr uint32_t V_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t B_total = get_compile_time_arg_val(5);
    constexpr uint32_t update_pos = get_compile_time_arg_val(6);
    constexpr uint32_t use_row_indices = get_compile_time_arg_val(7);
    constexpr uint32_t core0_noc_x = get_compile_time_arg_val(8);
    constexpr uint32_t core0_noc_y = get_compile_time_arg_val(9);
    constexpr uint32_t sem_id = get_compile_time_arg_val(10);
    constexpr uint32_t is_dram = get_compile_time_arg_val(11);

    constexpr auto logits_args = TensorAccessorArgs<12>();
    constexpr auto toks_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto curpos_args = TensorAccessorArgs<toks_args.next_compile_time_args_offset()>();
    constexpr auto rope_args = TensorAccessorArgs<curpos_args.next_compile_time_args_offset()>();
    constexpr auto rowidx_args = TensorAccessorArgs<rope_args.next_compile_time_args_offset()>();

    const auto slogits = TensorAccessor(logits_args, logits_addr);
    const Noc noc;
    CircularBuffer cb_buf(cb_buf_id);
    CircularBuffer cb_res(cb_res_id);
    CircularBuffer cb_gather(cb_gather_id);
    CircularBuffer cb_pos(cb_pos_id);

    uint32_t row_idxs[4];
    if constexpr (use_row_indices != 0) {
        const auto sri = TensorAccessor(rowidx_args, row_idx_buf_addr);
        noc.async_read(sri, cb_pos, B_total * 4, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr int32_t* rip = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_pos.get_write_ptr());
        for (uint32_t bi = 0; bi < b_count; ++bi) {
            row_idxs[bi] = static_cast<uint32_t>(rip[b_start + bi]);
        }
    }

    if (is_core0 && update_pos != 0) {
        const auto scpos = TensorAccessor(curpos_args, cur_pos_addr);
        const auto srope = TensorAccessor(rope_args, rope_idx_addr);
        noc.async_read(scpos, cb_pos, B_total * 4, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read(srope, cb_pos, B_total * 4, {.page_id = 0}, {.offset_bytes = 2048});
        if constexpr (use_row_indices == 0) {
            const auto sepos = TensorAccessor(rowidx_args, row_idx_buf_addr);
            noc.async_read(sepos, cb_pos, B_total * 4, {.page_id = 0}, {.offset_bytes = 4096});
        }
    }

    constexpr uint32_t end_t = V_tiles / 2;
    const uint32_t buf_base = cb_buf.get_write_ptr();
    const uint32_t gather_l1_addr = cb_gather.get_write_ptr();
    volatile tt_l1_ptr uint32_t* gptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_l1_addr);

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
        uint32_t best_idx[4] = {0, 0, 0, 0};

        if (end_t > 0) {
            uint32_t cur_slot = 0;
            uint32_t t = 0;
            uint32_t cur_n = (end_t < blk_tiles) ? end_t : blk_tiles;
            issue_chunk(t, cur_n, cur_slot);

            while (t < end_t) {
                const uint32_t next_t = t + cur_n;
                const uint32_t next_slot = cur_slot ^ 1;
                const uint32_t next_n = (next_t < end_t) ? ((end_t - next_t < blk_tiles) ? (end_t - next_t) : blk_tiles) : 0;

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

        // Merge with NCRISC's upper half (strict '>' preserves lower-index tie-breaking!)
        for (uint32_t j = 0; j < grp_cnt; ++j) {
            cb_res.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint32_t* rptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_res.get_read_ptr());
            const int32_t hi_key = static_cast<int32_t>(rptr[0]);
            const uint32_t hi_idx = rptr[1];
            cb_res.pop_front(1);
            uint32_t win = best_idx[j];
            if (hi_key > best_key[j]) {
                win = hi_idx;
            }
            gptr[b_start + bi + j] = win;
        }
        bi += grp_cnt;
    }

    // Gather all B_total token IDs to core 0's cb_gather[b_start .. b_start + b_count - 1]
    const uint32_t sem_l1_addr = get_semaphore(sem_id);
    if (is_core0) {
        if constexpr (update_pos != 0) {
            noc.async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr int32_t* cpos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_pos.get_write_ptr());
            volatile tt_l1_ptr uint32_t* ridx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_pos.get_write_ptr() + 2048);
            if constexpr (use_row_indices == 0) {
                const volatile tt_l1_ptr int32_t* epos = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(cb_pos.get_write_ptr() + 4096);
                for (uint32_t i = 0; i < B_total; ++i) {
                    if (epos[i] < 0) {
                        cpos[i] = -1;
                    } else if (cpos[i] >= 0) {
                        cpos[i] = cpos[i] + 1;
                        ridx[i] = ridx[i] + 1;
                    }
                }
            } else {
                for (uint32_t i = 0; i < B_total; ++i) {
                    if (cpos[i] >= 0) {
                        cpos[i] = cpos[i] + 1;
                        ridx[i] = ridx[i] + 1;
                    }
                }
            }
            const auto scpos = TensorAccessor(curpos_args, cur_pos_addr);
            const auto srope = TensorAccessor(rope_args, rope_idx_addr);
            noc.async_write(cb_pos, scpos, B_total * 4, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
            noc.async_write(cb_pos, srope, B_total * 4, {.offset_bytes = 2048}, {.page_id = 0, .offset_bytes = 0});
        }

        if (num_active_cores > 1) {
            volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1_addr);
            noc_semaphore_wait(sem_ptr, num_active_cores - 1);
            *sem_ptr = 0;
        }
        invalidate_l1_cache();
        const auto stoks = TensorAccessor(toks_args, toks_out_addr);
        noc.async_write(cb_gather, stoks, B_total * 4, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
        noc.async_write_barrier();
    } else {
        // Store locally at cb_gather[b_start..b_start+b_count-1] so src_addr % 16 == dst_addr % 16 on Blackhole NoC!
        const uint32_t off = b_start * 4;
        const uint64_t dst_noc = get_noc_addr(core0_noc_x, core0_noc_y, gather_l1_addr + off);
        noc_async_write(gather_l1_addr + off, dst_noc, b_count * 4);
        noc_async_write_barrier();
        const uint64_t sem_noc = get_noc_addr(core0_noc_x, core0_noc_y, sem_l1_addr);
        noc_semaphore_inc(sem_noc, 1);
        noc_async_atomic_barrier();
    }
}
