// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Cross/Self-Attention SDPA Writer + V-Reader + Fused Concat-Heads v3 (NCRISC / NOC1):
// - Supports U users per core (B_dec = n_cores * U)
// - Empty-slot zero-DRAM skip (when int32(valid_pos[b_idx]) < 0 -> zeroes row b_idx, skips all V reads!)
// - Directly scatters each head's row h into [1, 1, B_dec, H*hd] L1 TILE output!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t v_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot_addr = get_arg_val<uint32_t>(1);
    const uint32_t valid_addr = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    const uint32_t b_start = get_arg_val<uint32_t>(4);
    const uint32_t core_id = get_arg_val<uint32_t>(5);

    constexpr uint32_t B_dec = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);                 // 8
    constexpr uint32_t KV = get_compile_time_arg_val(2);                // 8 (cross) or 4 (self GQA)
    constexpr uint32_t DHt = get_compile_time_arg_val(3);               // 4
    constexpr uint32_t blocks_per_chunk = get_compile_time_arg_val(4);  // 7 (cross) or 8 (self)
    constexpr uint32_t blk_tiles = get_compile_time_arg_val(5);         // 2 (blk_sz=64)
    constexpr uint32_t Sk = get_compile_time_arg_val(6);                // 7 (cross) or 2 (self)
    constexpr uint32_t U = get_compile_time_arg_val(7);                 // users per core

    constexpr auto v_args = TensorAccessorArgs<8>();
    constexpr auto slot_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto valid_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<valid_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_v = tt::CBIndex::c_2;           // 2 * Sk * DHt KV tiles
    constexpr uint32_t cb_id_out_final = tt::CBIndex::c_16;  // KV * DHt BF16 tiles from TRISC
    constexpr uint32_t cb_id_scratch = tt::CBIndex::c_7;     // 2 * vec_stride + 64 bytes (NCRISC private)

    const uint32_t v_tile_bytes = get_tile_size(cb_id_v);
    const uint32_t out_tile_bytes = get_tile_size(cb_id_out_final);
    const uint32_t v_chunk_tiles = Sk * DHt;

    const auto s_v = TensorAccessor(v_args, v_addr);
    const auto s_slot = TensorAccessor(slot_args, slot_addr);
    const auto s_valid = TensorAccessor(valid_args, valid_addr);
    const auto s_out = TensorAccessor(out_args, out_addr);

    CircularBuffer cb_v(cb_id_v);
    CircularBuffer cb_out_final(cb_id_out_final);
    CircularBuffer cb_scratch(cb_id_scratch);

    // Read slot_idx and valid_pos ONCE independently on NOC1
    const uint32_t scratch_l1 = cb_scratch.get_write_ptr();
    const uint32_t vec_bytes = B_dec * 4;
    const uint32_t vec_stride = (vec_bytes + 63u) & ~63u;
    const uint32_t zero_l1 = scratch_l1 + 2u * vec_stride;  // 64B private zero buffer
    noc_async_read(s_slot.get_noc_addr(0), scratch_l1, vec_bytes);
    noc_async_read(s_valid.get_noc_addr(0), scratch_l1 + vec_stride, vec_bytes);

    // Zero 32B scratch buffer while reads are in flight (used for empty slots + padded tail!)
    uint32_t* z = reinterpret_cast<uint32_t*>(zero_l1);
    for (uint32_t k = 0; k < 8; ++k) {
        z[k] = 0u;
    }

    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* slot_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_l1);
    const volatile tt_l1_ptr int32_t* valid_arr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch_l1 + vec_stride);

    constexpr uint32_t GQA = H / KV;
    constexpr uint32_t Wt = H * DHt;

    struct PendingOut {
        uint32_t b_idx;
        uint32_t mt_base;
        uint32_t dst_f0;
        uint32_t dst_f1;
        uint32_t cur_hh;
    };
    PendingOut q_out[U];
    uint32_t q_head = 0u;
    uint32_t q_tail = 0u;
    constexpr uint32_t FLUSH_BATCH = (KV >= 2u) ? (KV >> 1) : 1u;  // 4 for cross (KV=8), 2 for self (KV=4)
    const uint32_t cb_out_base = cb_out_final.get_read_ptr();
    uint32_t cb_out_slot = 0u;
    uint32_t unpopped_heads = 0u;

    auto drain_next_head = [&]() {
        PendingOut& p = q_out[q_head];
        const uint32_t kv_h = (p.b_idx + p.cur_hh) & (KV - 1u);
        const uint32_t src_base = cb_out_base + cb_out_slot * DHt * out_tile_bytes;
        for (uint32_t g = 0; g < GQA; ++g) {
            const uint32_t h = kv_h * GQA + g;
            const uint32_t h_off = h << 5;
            const uint32_t h_page_base = p.mt_base + h * DHt;
            for (uint32_t d = 0; d < DHt; ++d) {
                const uint32_t src_tile = src_base + d * out_tile_bytes;
                const uint32_t out_page = h_page_base + d;
                noc_async_write(src_tile + h_off, s_out.get_noc_addr(out_page, p.dst_f0), 32);
                noc_async_write(src_tile + 512u + h_off, s_out.get_noc_addr(out_page, p.dst_f1), 32);
            }
        }
        cb_out_slot = (cb_out_slot + 1u) & (KV - 1u);
        if (++unpopped_heads == FLUSH_BATCH) {
            noc_async_writes_flushed();
            cb_out_final.pop_front(FLUSH_BATCH * DHt);
            unpopped_heads = 0u;
        }
        if (++p.cur_hh == KV) {
            ++q_head;
        }
    };

    uint32_t chunk_iter = 0;
    for (uint32_t lu = 0; lu < U; ++lu) {
        const uint32_t b_idx = b_start + lu;
        const int32_t raw_pos = valid_arr[b_idx];

        const uint32_t mt = b_idx >> 5;
        const uint32_t r = b_idx & 31u;
        const uint32_t dst_f0 = (r < 16u) ? (r << 5) : (1024u + ((r - 16u) << 5));
        const uint32_t dst_f1 = dst_f0 + 512u;
        const uint32_t mt_base = mt * Wt;

        if (raw_pos < 0) {
            // Empty slot: zero output row b_idx directly, skip all V DRAM reads!
            for (uint32_t wt = 0; wt < Wt; ++wt) {
                const uint32_t out_page = mt_base + wt;
                noc_async_write(zero_l1, s_out.get_noc_addr(out_page, dst_f0), 32);
                noc_async_write(zero_l1, s_out.get_noc_addr(out_page, dst_f1), 32);
            }
            continue;
        }

        q_out[q_tail++] = {b_idx, mt_base, dst_f0, dst_f1, 0u};

        const uint32_t slot = slot_arr[b_idx];
        const uint32_t cur_pos = static_cast<uint32_t>(raw_pos);
        const uint32_t valid_tokens = cur_pos + 1u;
        const uint32_t n_tiles = (valid_tokens + 31u) >> 5;
        const uint32_t n_chunks = (n_tiles + Sk - 1u) / Sk;
        const uint32_t eff_Sk = (n_chunks == 1u) ? n_tiles : Sk;

        // Stream V non-stop across ALL users & KV heads while interleaving ready cb_out_final drains!
        const uint32_t slot_blk_base = slot * blocks_per_chunk;
        const uint32_t s_off = b_idx % eff_Sk;

        for (uint32_t hh = 0; hh < KV; ++hh) {
            const uint32_t kv_h = (b_idx + hh) & (KV - 1u);
            for (uint32_t c = 0; c < n_chunks; ++c, ++chunk_iter) {
                // Drain ready output heads BEFORE reserving cb_v (keeps cb_out_final free, 100% deadlock-free!)
                while (q_head < q_tail && cb_out_final.pages_available_at_front((unpopped_heads + 1u) * DHt)) {
                    drain_next_head();
                }
                cb_v.reserve_back(v_chunk_tiles);
                const uint32_t v_l1_base = cb_v.get_write_ptr();
                const uint32_t ti_base = c * Sk;
                for (uint32_t ss = 0; ss < eff_Sk; ++ss) {
                    uint32_t s = s_off + ss;
                    if (s >= eff_Sk) {
                        s -= eff_Sk;
                    }
                    if (ti_base + s >= n_tiles) {
                        // Zero DRAM reads for padding tile: zero full BFP4/BFP8 tile (exact 0.0)
                        const uint32_t tile_u32 = v_tile_bytes >> 2;
                        for (uint32_t d = 0; d < DHt; ++d) {
                            volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                v_l1_base + (s * DHt + d) * v_tile_bytes);
                            for (uint32_t i = 0; i < tile_u32; ++i) {
                                ep[i] = 0u;
                            }
                        }
                        continue;
                    }
                    const uint32_t ti = ti_base + s;
                    const uint32_t blk = ti / blk_tiles;
                    const uint32_t in_blk = ti - blk * blk_tiles;
                    const uint32_t page_base = (((slot_blk_base + blk) * KV + kv_h) * blk_tiles + in_blk) * DHt;
                    for (uint32_t dd = 0; dd < DHt; ++dd) {
                        const uint32_t d = (b_idx + dd) & 3u;
                        noc_async_read(
                            s_v.get_noc_addr(page_base + d), v_l1_base + (s * DHt + d) * v_tile_bytes, v_tile_bytes);
                    }
                }
                // Overlap draining completed heads into L1 output while V DRAM reads are in flight!
                while (q_head < q_tail && cb_out_final.pages_available_at_front((unpopped_heads + 1u) * DHt)) {
                    drain_next_head();
                }
                noc_async_read_barrier();
                cb_v.push_back(v_chunk_tiles);
            }
        }
    }

    // Drain any remaining heads across all U users ONCE at the very end!
    while (q_head < q_tail) {
        cb_out_final.wait_front((unpopped_heads + 1u) * DHt);
        drain_next_head();
    }
    if (unpopped_heads > 0u) {
        noc_async_writes_flushed();
        cb_out_final.pop_front(unpopped_heads * DHt);
    }

    // Zero padded tail rows [B_dec .. Mt*32-1] cleanly (1 core per padded row, 0.1 us)
    constexpr uint32_t Mt = (B_dec + 31u) >> 5;
    constexpr uint32_t pad_rows = Mt * 32u - B_dec;
    if (core_id < pad_rows) {
        const uint32_t pr = (B_dec + core_id) & 31u;
        const uint32_t pf0 = (pr < 16u) ? (pr << 5) : (1024u + ((pr - 16u) << 5));
        const uint32_t pf1 = pf0 + 512u;
        const uint32_t last_mt_base = (Mt - 1u) * Wt;
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            const uint32_t out_page = last_mt_base + wt;
            noc_async_write(zero_l1, s_out.get_noc_addr(out_page, pf0), 32);
            noc_async_write(zero_l1, s_out.get_noc_addr(out_page, pf1), 32);
        }
    }

    noc_async_write_barrier();
}
