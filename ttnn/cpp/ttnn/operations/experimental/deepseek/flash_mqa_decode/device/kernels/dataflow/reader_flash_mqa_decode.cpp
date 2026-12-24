// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/experimental/deepseek/flash_mqa_decode/device/kernels/flash_mqa_decode_common.hpp"
#ifdef VALUE_PROJ_TOKEN_TILES  // value_proj_decode follows in this program
#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/value_proj_reader.hpp"

// The root's [heads, 32] tiles of its token to every core of the projections, as the token's row of their input.
inline void multicast_token(uint32_t src, uint32_t token, uint32_t bytes, uint32_t word) {
    value_proj_decode::multicast_flagged(
        src,
        get_write_ptr(get_named_compile_time_arg_val("cb_a")) + token * bytes,
        bytes,
        get_named_compile_time_arg_val("proj_start_x"),
        get_named_compile_time_arg_val("proj_start_y"),
        get_named_compile_time_arg_val("proj_end_x"),
        get_named_compile_time_arg_val("proj_end_y"),
        get_named_compile_time_arg_val("num_cores"),
        word,
        get_semaphore(get_named_compile_time_arg_val("token_sem") + token));
    noc_async_write_barrier();
}
#endif

static void attend() {
    constexpr uint32_t DHt = get_named_compile_time_arg_val("DHt");
    constexpr uint32_t Sk_chunk_t = get_named_compile_time_arg_val("Sk_chunk_t");
    constexpr uint32_t k_chunk_size = get_named_compile_time_arg_val("k_chunk_size");
    constexpr uint32_t num_s_blocks = get_named_compile_time_arg_val("num_s_blocks");
    constexpr uint32_t heads_per_core = get_named_compile_time_arg_val("heads_per_core");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");  // per token
    constexpr uint32_t q_row_bytes = get_named_compile_time_arg_val("q_row_bytes");
    constexpr uint32_t ring_capacity = get_named_compile_time_arg_val("ring_capacity");
    constexpr uint32_t has_ring_offset = get_named_compile_time_arg_val("has_ring_offset");
    constexpr uint32_t max_ring_first_tile_row = get_named_compile_time_arg_val("max_ring_first_tile_row");
    constexpr uint32_t selected_capacity = get_named_compile_time_arg_val("selected_capacity");
    constexpr uint32_t selected_first_tile_row = get_named_compile_time_arg_val("selected_first_tile_row");
    constexpr uint32_t has_selected_first_row = get_named_compile_time_arg_val("has_selected_first_row");
    constexpr uint32_t max_selected_first_tile_row = get_named_compile_time_arg_val("max_selected_first_tile_row");
    constexpr bool has_rope = get_named_compile_time_arg_val("has_rope") == 1;
    constexpr uint32_t rope_tiles = get_named_compile_time_arg_val("rope_tiles");
    constexpr uint32_t cb_q_rm = get_named_compile_time_arg_val("cb_q_rm");
    constexpr uint32_t cb_k_in = get_named_compile_time_arg_val("cb_k_in");
    constexpr bool kv_rm = get_named_compile_time_arg_val("kv_rm") == 1;  // kv's rows ROW_MAJOR: compute tilizes them
    constexpr uint32_t kv_row_bytes = get_named_compile_time_arg_val("kv_row_bytes");
    constexpr uint32_t cb_k_rm = get_named_compile_time_arg_val("cb_k_rm");
    constexpr uint32_t cb_mask = get_named_compile_time_arg_val("cb_mask");
    constexpr uint32_t cb_lengths = get_named_compile_time_arg_val("cb_lengths");
    constexpr uint32_t cb_lengths_scratch = get_named_compile_time_arg_val("cb_lengths_scratch");
    constexpr uint32_t cb_cs = get_named_compile_time_arg_val("cb_cs");
    constexpr uint32_t cb_cs_raw = get_named_compile_time_arg_val("cb_cs_raw");
    constexpr bool io_tile = get_named_compile_time_arg_val("io_tile") == 1;  // q (and the output) in 32x32 tiles
    constexpr uint32_t cb_q_in = get_named_compile_time_arg_val("cb_q_in");
    // kv is a paged cache: this core's replica of the picks names the keys each token attends, in order.
    constexpr bool has_picks = get_named_compile_time_arg_val("has_picks") == 1;
    constexpr uint32_t picks_row_words = get_named_compile_time_arg_val("picks_row_words");
    constexpr uint32_t picks_header_words = get_named_compile_time_arg_val("picks_header_words");
    constexpr uint32_t kv_block_size = get_named_compile_time_arg_val("kv_block_size");
    constexpr uint32_t page_table_bytes = get_named_compile_time_arg_val("page_table_bytes");
    constexpr uint32_t cb_page_table = get_named_compile_time_arg_val("cb_page_table");

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto kv_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto selected_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto lengths_args = TensorAccessorArgs<selected_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<lengths_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto page_table_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<page_table_args.next_compile_time_args_offset()>();
    constexpr uint32_t num_tokens = get_named_compile_time_arg_val("num_tokens");  // > 1: token rows

    uint32_t arg_idx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t kv_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t selected_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t lengths_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cos_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sin_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t s_block = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t head_group = get_arg_val<uint32_t>(arg_idx++);
    // Token rows: this core's token (its [ring_valid, selected_valid] pair, its q rows) and its kv block's first tile
    // row.
    const uint32_t token = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t token_base_tile_row = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t picks_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t page_table_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg_idx++);
    // q_mcast: the head group's cores are a rectangle; S-block 0 reads the group's q rows for all of them
    constexpr bool q_mcast = get_named_compile_time_arg_val("q_mcast") == 1;
    const uint32_t group_start_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t group_start_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t group_end_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t group_end_y = get_arg_val<uint32_t>(arg_idx++);
    const bool reads_q = !q_mcast || s_block == 0;

    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;

    // kv_rows: the core's chunks are in cb_k_in already, tilized, this step's own rows included
    constexpr bool has_kv_rows = get_named_compile_time_arg_val("has_kv_rows") == 1;
    const uint32_t lengths_l1 = get_write_ptr(cb_lengths_scratch);
    flash_mqa_decode::Lengths lengths{0, 0};
    if constexpr (has_kv_rows) {
        lengths = flash_mqa_decode::picked_lengths(picks_addr, token * picks_row_words, ring_capacity);
    } else {
        const auto lengths_reader = TensorAccessor(lengths_args, lengths_addr);
        constexpr uint32_t num_lengths = has_selected_first_row ? 4 : (has_ring_offset ? 3 : 2);
        // the page's first 2 * (token + 1) words (a 16 B-aligned read from the page start)
        noc_async_read(lengths_reader.get_noc_addr(0), lengths_l1, (num_lengths + 2 * token) * sizeof(uint32_t));
    }
    uint32_t table_l1 = 0;
    if constexpr (has_picks && !has_kv_rows) {
        table_l1 = get_write_ptr(cb_page_table);
        noc_async_read(TensorAccessor(page_table_args, page_table_addr).get_noc_addr(0), table_l1, page_table_bytes);
    }
    // q, waited for with the lengths (a core without a chunk reads it for nothing)
    const auto q_reader = TensorAccessor(q_args, q_addr);
    if constexpr (io_tile) {
        // q is [1, 1, heads, head_dim] in 32x32 tiles: this group's heads_per_core rows of each tile, faces 0 / 1 (or
        // 2 / 3), are the [heads_per_core, 32] tile compute reads, already tilized.
        constexpr uint32_t face_bytes = 16 * 16 * 2;
        constexpr uint32_t half_tile_bytes = heads_per_core * 16 * 2;
        const uint32_t first_row = token * heads + head_group * heads_per_core;
        const uint32_t row_tile = first_row / 32;
        const uint32_t row = first_row % 32;
        const uint32_t off0 = (row / 16) * 2 * face_bytes + (row % 16) * 16 * 2;
        cb_reserve_back(cb_q_in, DHt);
        uint32_t q_l1 = get_write_ptr(cb_q_in);
        constexpr bool q_one_core = get_named_compile_time_arg_val("q_one_core") == 1;
        if (q_one_core && reads_q) {
            const uint64_t first = q_reader.get_noc_addr(row_tile * DHt, off0);
            uint32_t from = static_cast<uint32_t>(first);
            noc_async_read_one_packet_set_state(first, half_tile_bytes);
            for (uint32_t t = 0; t < DHt; ++t) {
                noc_async_read_one_packet_with_state(from, q_l1);
                noc_async_read_one_packet_with_state(from + face_bytes, q_l1 + half_tile_bytes);
                from += 4 * face_bytes;
                q_l1 += 2 * half_tile_bytes;
            }
        }
        for (uint32_t t = 0; t < (reads_q && !q_one_core ? DHt : 0u); ++t) {
            const uint64_t src = q_reader.get_noc_addr(row_tile * DHt + t, off0);
            noc_async_read<half_tile_bytes>(src, q_l1, half_tile_bytes);
            noc_async_read<half_tile_bytes>(src + face_bytes, q_l1 + half_tile_bytes, half_tile_bytes);
            q_l1 += 2 * half_tile_bytes;
        }
    } else {
        cb_reserve_back(cb_q_rm, DHt);
        uint32_t q_l1 = get_write_ptr(cb_q_rm);
        for (uint32_t h = 0; h < heads_per_core; ++h) {
            noc_async_read(q_reader.get_noc_addr(token * heads + head_group * heads_per_core + h), q_l1, q_row_bytes);
            q_l1 += q_row_bytes;
        }
    }
    noc_async_read_barrier();
    if constexpr (q_mcast) {
        const uint32_t q_sem = get_semaphore(get_named_compile_time_arg_val("q_semaphore_id"));
        if (reads_q) {
            const auto to = [&](uint32_t addr) {
                return noc_index == 0
                           ? get_noc_multicast_addr(group_start_x, group_start_y, group_end_x, group_end_y, addr)
                           : get_noc_multicast_addr(group_end_x, group_end_y, group_start_x, group_start_y, addr);
            };
            const uint32_t q_l1 = get_write_ptr(cb_q_in);
            noc_async_write_multicast(q_l1, to(q_l1), DHt * get_tile_size(cb_q_in), num_s_blocks - 1);
            noc_async_writes_flushed();
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q_sem), 1);
            noc_semaphore_set_multicast(q_sem, to(q_sem), num_s_blocks - 1);
            noc_async_write_barrier();
        } else {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q_sem), 1);
        }
    }
    volatile tt_l1_ptr uint32_t* lengths_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lengths_l1) + 2 * token;
    if constexpr (!has_kv_rows) {
        lengths = flash_mqa_decode::clamp_lengths(lengths_ptr[0], lengths_ptr[1], ring_capacity, selected_capacity);
    }
    const uint32_t ring_first_tile_row =
        token_base_tile_row +
        (has_ring_offset ? flash_mqa_decode::min_u32(lengths_ptr[2] / 32, max_ring_first_tile_row) : 0);
    const uint32_t selected_base_tile_row =
        selected_first_tile_row +
        (has_selected_first_row ? flash_mqa_decode::min_u32(lengths_ptr[3] / 32, max_selected_first_tile_row) : 0);
    cb_reserve_back(cb_lengths, 1);
    volatile tt_l1_ptr uint32_t* compute_lengths =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_lengths));
    compute_lengths[0] = lengths.ring;
    compute_lengths[1] = lengths.selected;
    cb_push_back(cb_lengths, 1);

    const uint32_t total_chunks = flash_mqa_decode::num_chunks(lengths, k_chunk_size);
    const uint32_t block_chunks = flash_mqa_decode::num_block_chunks(s_block, total_chunks, num_s_blocks);
    if (block_chunks == 0) {
        return;
    }

    if constexpr (io_tile) {
        cb_push_back(cb_q_in, DHt);  // in with the lengths
    } else {
        cb_push_back(cb_q_rm, DHt);
    }

    const auto kv_reader = TensorAccessor(kv_args, kv_addr);
    const auto selected_reader = TensorAccessor(selected_args, selected_addr);
    for (uint32_t j = 0; j < block_chunks; ++j) {
        const flash_mqa_decode::Chunk chunk =
            flash_mqa_decode::chunk_at(s_block + j * num_s_blocks, lengths, k_chunk_size);
        if (chunk.valid_rows < k_chunk_size) {
            // One bf16 per key, 0 for valid keys and -inf past them.
            cb_reserve_back(cb_mask, 1);
            volatile tt_l1_ptr uint32_t* mask_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mask));
            uint32_t i = 0;
            for (; i < chunk.valid_rows / 2; ++i) {
                mask_ptr[i] = 0x00000000;
            }
            if (chunk.valid_rows % 2 == 1) {
                mask_ptr[i++] = 0xFF800000;
            }
            for (; i < k_chunk_size / 2; ++i) {
                mask_ptr[i] = 0xFF80FF80;
            }
            cb_push_back(cb_mask, 1);
        }

        if constexpr (has_kv_rows) {
            cb_push_back(cb_k_in, k_chunk_tiles);
            continue;
        } else if constexpr (kv_rm) {
            uint32_t page = ring_first_tile_row * 32 + chunk.first_row;
            cb_reserve_back(cb_k_rm, k_chunk_tiles);
            uint32_t rm_l1 = get_write_ptr(cb_k_rm);
            if constexpr (has_picks) {
                invalidate_l1_cache();
                const uint32_t* const table = reinterpret_cast<const uint32_t*>(table_l1);
                const uint32_t* const keys = reinterpret_cast<const uint32_t*>(picks_addr) + token * picks_row_words +
                                             picks_header_words + chunk.first_row;
                for (uint32_t r = 0; r < k_chunk_size; ++r) {
                    // the rows past the valid ones are masked: any finite row does
                    const uint32_t key = keys[r < chunk.valid_rows ? r : chunk.valid_rows - 1];
                    page = table[key / kv_block_size] * kv_block_size + key % kv_block_size;
                    noc_async_read(kv_reader.get_noc_addr(page), rm_l1, kv_row_bytes);
                    rm_l1 += kv_row_bytes;
                }
            } else {
                for (uint32_t r = 0; r < k_chunk_size; ++r) {
                    noc_async_read(kv_reader.get_noc_addr(page++), rm_l1, kv_row_bytes);
                    rm_l1 += kv_row_bytes;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_k_rm, k_chunk_tiles);
            continue;
        }
        cb_reserve_back(cb_k_in, k_chunk_tiles);
        uint32_t k_l1 = get_write_ptr(cb_k_in);
        const uint32_t k_tile_bytes = get_tile_size(cb_k_in);
        const uint32_t first_tile_row = chunk.first_row / 32;
        if (chunk.segment == 0) {
            const uint32_t first_page = (ring_first_tile_row + first_tile_row) * DHt;
            for (uint32_t t = 0; t < k_chunk_tiles; ++t) {
                noc_async_read_page(first_page + t, kv_reader, k_l1);
                k_l1 += k_tile_bytes;
            }
        } else {
            const uint32_t first_page = (selected_base_tile_row + first_tile_row) * DHt;
            for (uint32_t t = 0; t < k_chunk_tiles; ++t) {
                noc_async_read_page(first_page + t, selected_reader, k_l1);
                k_l1 += k_tile_bytes;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k_in, k_chunk_tiles);
    }

    if constexpr (has_rope) {
        if (s_block == 0) {
            constexpr uint32_t face_bytes = 16 * 16 * 2;
            constexpr uint32_t cs_raw_chunk_bytes = 64;
            constexpr uint32_t words_per_chunk = cs_raw_chunk_bytes / sizeof(uint32_t);
            const auto cos_reader = TensorAccessor(cos_args, cos_addr);
            const auto sin_reader = TensorAccessor(sin_args, sin_addr);
            const uint32_t raw_addr = get_write_ptr(cb_cs_raw);
            uint32_t chunk = 0;
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(
                        cos_reader.get_noc_addr(t, f * face_bytes),
                        raw_addr + chunk * cs_raw_chunk_bytes,
                        cs_raw_chunk_bytes);
                    ++chunk;
                }
            }
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(
                        sin_reader.get_noc_addr(t, f * face_bytes),
                        raw_addr + chunk * cs_raw_chunk_bytes,
                        cs_raw_chunk_bytes);
                    ++chunk;
                }
            }
            noc_async_read_barrier();

            cb_reserve_back(cb_cs, rope_tiles);
            const volatile tt_l1_ptr uint32_t* raw_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_addr);
            volatile tt_l1_ptr uint32_t* cs_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cs));
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t cos_off = (t * 2 + f) * words_per_chunk;
                    const uint32_t sin_off = (2 * rope_tiles + t * 2 + f) * words_per_chunk;
                    const uint32_t dst_face_off = (t * 2 + f) * (heads_per_core * 8);
                    for (uint32_t k = 0; k < 8; ++k) {
                        const uint32_t w = (raw_ptr[cos_off + k] & 0xFFFFu) | ((raw_ptr[sin_off + k] & 0xFFFFu) << 16);
                        for (uint32_t r = 0; r < heads_per_core; ++r) {
                            cs_ptr[dst_face_off + r * 8 + k] = w;
                        }
                    }
                }
            }
            cb_push_back(cb_cs, rope_tiles);
        }
    }

    if constexpr (io_tile && num_tokens > 1) {
        if (s_block == 0) {  // the second half of the output's tiles (the first: the writer)
            constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
            constexpr uint32_t cb_out_rm = get_named_compile_time_arg_val("cb_out_rm");
            cb_wait_front(cb_out_rm, vDHt);
#ifdef VALUE_PROJ_TOKEN_TILES
            // One multicast per NoC at a time: token 0's root sends from its writer, token 1's from here.
            if (token == 1) {
                multicast_token(
                    get_read_ptr(cb_out_rm),
                    token,
                    vDHt * get_tile_size(cb_out_rm),
                    get_semaphore(get_named_compile_time_arg_val("reducer_semaphore_id")));
            }
            return;
#endif
            flash_mqa_decode::write_token_rows<vDHt, heads_per_core, num_tokens>(
                get_read_ptr(cb_out_rm),
                TensorAccessor(out_args, out_addr),
                head_group * heads_per_core,
                token,
                vDHt / 2,
                vDHt,
                [](uint64_t dst) { noc_async_write_one_packet_set_state(dst, 32); },
                [](uint32_t src, uint32_t dst) { noc_async_write_one_packet_with_state(src, dst); });
            noc_async_write_barrier();
        }
    }
}

void kernel_main() {
    attend();
#ifdef VALUE_PROJ_TOKEN_TILES
    value_proj_decode::run_reader(get_named_compile_time_arg_val("value_proj_first_arg"));
#endif
}
