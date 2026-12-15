// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Cross/Self-Attention SDPA Reader v3 (BRISC / NOC0 - Multi-User U + Empty-Slot Skip!):
// Streams K directly from contiguous k_pool[slot] across KV heads for U users per core!
// When int32(valid_pos[b_idx]) < 0 (empty slot): pushes n_chunks = 0 and skips ALL K DRAM reads!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot_addr = get_arg_val<uint32_t>(1);
    const uint32_t valid_addr = get_arg_val<uint32_t>(2);
    const uint32_t b_start = get_arg_val<uint32_t>(3);

    constexpr uint32_t B_dec = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);                 // 8
    constexpr uint32_t KV = get_compile_time_arg_val(2);                // 8 (cross) or 4 (self GQA)
    constexpr uint32_t DHt = get_compile_time_arg_val(3);               // 4
    constexpr uint32_t blocks_per_chunk = get_compile_time_arg_val(4);  // 7 (cross) or 8 (self)
    constexpr uint32_t blk_tiles = get_compile_time_arg_val(5);         // 2 (blk_sz=64)
    constexpr uint32_t Sk = get_compile_time_arg_val(6);                // 7 (cross) or 2 (self)
    constexpr uint32_t U = get_compile_time_arg_val(7);                 // users per core

    constexpr auto k_args = TensorAccessorArgs<8>();
    constexpr auto slot_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto valid_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_q = tt::CBIndex::c_0;        // locally-sharded Q (U * DHt BF16 tiles)
    constexpr uint32_t cb_id_k = tt::CBIndex::c_1;        // 2 * Sk * DHt KV tiles
    constexpr uint32_t cb_id_mask = tt::CBIndex::c_3;     // 2 * Sk BF16 tiles
    constexpr uint32_t cb_id_scale = tt::CBIndex::c_5;    // 1 BF16 tile of 1.0f (reduce scaler)
    constexpr uint32_t cb_id_meta = tt::CBIndex::c_15;    // 2 pages uint32 (n_chunks for TRISC)
    constexpr uint32_t cb_id_scratch = tt::CBIndex::c_6;  // 2 * vec_stride bytes (slot + valid_pos)

    // Notify TRISC that all U users' locally-sharded Q are already resident in cb_q!
    CircularBuffer cb_q(cb_id_q);
    cb_q.reserve_back(U * DHt);
    cb_q.push_back(U * DHt);

    const uint32_t k_tile_bytes = get_tile_size(cb_id_k);
    const uint32_t bf16_tile_bytes = get_tile_size(cb_id_mask);
    const uint32_t k_chunk_tiles = Sk * DHt;

    const auto s_k = TensorAccessor(k_args, k_addr);
    const auto s_slot = TensorAccessor(slot_args, slot_addr);
    const auto s_valid = TensorAccessor(valid_args, valid_addr);

    CircularBuffer cb_k(cb_id_k);
    CircularBuffer cb_mask(cb_id_mask);
    CircularBuffer cb_scale(cb_id_scale);
    CircularBuffer cb_meta(cb_id_meta);
    CircularBuffer cb_scratch(cb_id_scratch);

    // Read slot_idx[0..B_dec-1] and valid_pos[0..B_dec-1] ONCE for all U users!
    const uint32_t scratch_l1 = cb_scratch.get_write_ptr();
    const uint32_t vec_bytes = B_dec * 4;
    const uint32_t vec_stride = (vec_bytes + 63u) & ~63u;
    noc_async_read(s_slot.get_noc_addr(0), scratch_l1, vec_bytes);
    noc_async_read(s_valid.get_noc_addr(0), scratch_l1 + vec_stride, vec_bytes);

    // Fill cb_scale (1.0f BF16 = 0x3F80) ONCE while slot/valid read is in flight
    cb_scale.reserve_back(1);
    uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(cb_scale.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        sc_u32[i] = 0x3F803F80u;
    }
    cb_scale.push_back(1);

    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* slot_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_l1);
    const volatile tt_l1_ptr int32_t* valid_arr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch_l1 + vec_stride);

    uint32_t chunk_iter = 0;
    for (uint32_t lu = 0; lu < U; ++lu) {
        const uint32_t b_idx = b_start + lu;
        const int32_t raw_pos = valid_arr[b_idx];
        if (raw_pos < 0) {
            cb_meta.reserve_back(1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_meta.get_write_ptr())[0] = 0u;
            cb_meta.push_back(1);
            continue;
        }

        const uint32_t slot = slot_arr[b_idx];
        const uint32_t cur_pos = static_cast<uint32_t>(raw_pos);
        const uint32_t valid_tokens = cur_pos + 1u;
        const uint32_t n_tiles = (valid_tokens + 31u) >> 5;
        const uint32_t n_chunks = (n_tiles + Sk - 1u) / Sk;
        const uint32_t valid_in_last = valid_tokens - (n_chunks - 1u) * (Sk * 32u);
        const uint32_t valid_full_tiles = valid_in_last >> 5;
        const uint32_t eff_Sk = (n_chunks == 1u) ? n_tiles : Sk;

        // Push {n_chunks, valid_full_tiles, eff_Sk} to TRISC via cb_meta
        cb_meta.reserve_back(1);
        volatile tt_l1_ptr uint32_t* meta_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_meta.get_write_ptr());
        meta_ptr[0] = n_chunks;
        meta_ptr[1] = valid_full_tiles;
        meta_ptr[2] = eff_Sk;
        cb_meta.push_back(1);

        // Stream K non-stop across all KV heads (staggered by b_idx across all 8 DRAM banks!) on NOC0!
        // Overlap sparse mask generation (ONLY tiles valid_full_tiles..eff_Sk-1) with head-0 chunk-0 K DRAM reads!
        const uint32_t slot_blk_base = slot * blocks_per_chunk;
        const uint32_t s_off = b_idx % eff_Sk;
        for (uint32_t hh = 0; hh < KV; ++hh) {
            const uint32_t kv_h = (b_idx + hh) & (KV - 1u);
            for (uint32_t c = 0; c < n_chunks; ++c, ++chunk_iter) {
                cb_k.reserve_back(k_chunk_tiles);
                const uint32_t k_l1_base = cb_k.get_write_ptr();
                const uint32_t ti_base = c * Sk;
                for (uint32_t ss = 0; ss < eff_Sk; ++ss) {
                    uint32_t s = s_off + ss;
                    if (s >= eff_Sk) {
                        s -= eff_Sk;
                    }
                    if (ti_base + s >= n_tiles) {
                        // Zero DRAM reads for padding tile: zero full BFP4/BFP8 tile (exact 0.0)
                        const uint32_t tile_u32 = k_tile_bytes >> 2;
                        for (uint32_t d = 0; d < DHt; ++d) {
                            volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                k_l1_base + (d * eff_Sk + s) * k_tile_bytes);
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
                            s_k.get_noc_addr(page_base + d), k_l1_base + (d * eff_Sk + s) * k_tile_bytes, k_tile_bytes);
                    }
                }
                if (hh == 0u && c == 0u) {
                    // Build ONLY non-zero tail mask tiles [valid_full_tiles..eff_Sk-1] while head-0 K reads are in flight!
                    cb_mask.reserve_back(Sk);
                    const uint32_t mask_base = cb_mask.get_write_ptr();
                    for (uint32_t j = valid_full_tiles; j < eff_Sk; ++j) {
                        const uint32_t col0 = j * 32u;
                        uint16_t* tile16 = reinterpret_cast<uint16_t*>(mask_base + j * bf16_tile_bytes);
                        uint32_t* tile32 = reinterpret_cast<uint32_t*>(tile16);
                        if (col0 >= valid_in_last) {
                            volatile tt_l1_ptr uint32_t* t32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile16);
                            for (uint32_t i = 0; i < 512u; ++i) {
                                t32[i] = 0xC61CC61Cu;
                            }
                        } else {
                            const uint32_t vc = valid_in_last - col0;  // 1..31
                            for (uint32_t r = 0; r < 16; ++r) {
                                uint16_t* f0 = tile16 + r * 16;
                                uint16_t* f1 = tile16 + 256 + r * 16;
                                for (uint32_t c_i = 0; c_i < 16; ++c_i) {
                                    f0[c_i] = (c_i < vc) ? 0x0000u : 0xC61Cu;
                                    f1[c_i] = (c_i + 16u < vc) ? 0x0000u : 0xC61Cu;
                                }
                            }
                        }
                    }
                    cb_mask.push_back(Sk);
                }
                noc_async_read_barrier();
                cb_k.push_back(k_chunk_tiles);
            }
        }
    }
}
