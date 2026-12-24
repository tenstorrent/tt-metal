// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/experimental/deepseek/flash_mqa_decode/device/kernels/flash_mqa_decode_common.hpp"
#ifdef VALUE_PROJ_TOKEN_TILES  // value_proj_decode follows in this program
#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/value_proj_writer.hpp"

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
    constexpr uint32_t vDHt = get_named_compile_time_arg_val("vDHt");
    constexpr uint32_t k_chunk_size = get_named_compile_time_arg_val("k_chunk_size");
    constexpr uint32_t num_s_blocks = get_named_compile_time_arg_val("num_s_blocks");
    constexpr uint32_t num_tree_steps = get_named_compile_time_arg_val("num_tree_steps");
    constexpr uint32_t heads_per_core = get_named_compile_time_arg_val("heads_per_core");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");            // per token
    constexpr uint32_t num_tokens = get_named_compile_time_arg_val("num_tokens");  // > 1: token rows
    constexpr bool io_tile = get_named_compile_time_arg_val("io_tile") == 1;       // output in 32x32 tiles
    constexpr uint32_t out_row_bytes = get_named_compile_time_arg_val("out_row_bytes");
    constexpr uint32_t ring_capacity = get_named_compile_time_arg_val("ring_capacity");
    constexpr uint32_t selected_capacity = get_named_compile_time_arg_val("selected_capacity");
    constexpr bool has_sink = get_named_compile_time_arg_val("has_sink") == 1;
    constexpr uint32_t reducer_semaphore_id = get_named_compile_time_arg_val("reducer_semaphore_id");
    constexpr uint32_t cb_ms_in = get_named_compile_time_arg_val("cb_ms_in");
    constexpr uint32_t cb_out_in = get_named_compile_time_arg_val("cb_out_in");
    constexpr uint32_t cb_out_o = get_named_compile_time_arg_val("cb_out_o");
    constexpr uint32_t cb_out_ms = get_named_compile_time_arg_val("cb_out_ms");
    constexpr uint32_t cb_out_rm = get_named_compile_time_arg_val("cb_out_rm");
    constexpr uint32_t cb_lengths_scratch = get_named_compile_time_arg_val("cb_lengths_scratch");
    constexpr uint32_t cb_sink_scratch = get_named_compile_time_arg_val("cb_sink_scratch");

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto lengths_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto sink_args = TensorAccessorArgs<lengths_args.next_compile_time_args_offset()>();

    uint32_t arg_idx = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t lengths_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sink_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t s_block = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t head_group = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t token = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t picks_addr = get_arg_val<uint32_t>(arg_idx++);
    // NoC (x, y) of the S-blocks of this head group, in S-block order.
    const uint32_t block_noc_xy_idx = arg_idx;

    flash_mqa_decode::Lengths lengths;
    if constexpr (get_named_compile_time_arg_val("has_kv_rows") == 1) {
        lengths = flash_mqa_decode::picked_lengths(
            picks_addr, token * get_named_compile_time_arg_val("picks_row_words"), ring_capacity);
    } else {
        const auto lengths_reader = TensorAccessor(lengths_args, lengths_addr);
        const uint32_t lengths_l1 = get_write_ptr(cb_lengths_scratch);
        noc_async_read(lengths_reader.get_noc_addr(0), lengths_l1, 2 * (token + 1) * sizeof(uint32_t));
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* lengths_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lengths_l1) + 2 * token;
        lengths = flash_mqa_decode::clamp_lengths(lengths_ptr[0], lengths_ptr[1], ring_capacity, selected_capacity);
    }
    const uint32_t total_chunks = flash_mqa_decode::num_chunks(lengths, k_chunk_size);
    if (s_block >= total_chunks) {
        return;
    }
    const uint32_t num_active = total_chunks < num_s_blocks ? total_chunks : num_s_blocks;
    const uint32_t num_received = flash_mqa_decode::num_received(s_block, num_active, num_tree_steps);

    constexpr uint32_t out_chunk_tiles = vDHt;
    const uint32_t ms_tile_bytes = get_tile_size(cb_ms_in);
    const uint32_t out_step_bytes = out_chunk_tiles * get_tile_size(cb_out_in);
    // Receive slots: one per tree step, then one for the sink, at the same L1 address on every core.
    const uint32_t ms_in_base = get_write_ptr(cb_ms_in);
    const uint32_t out_in_base = get_write_ptr(cb_out_in);

    if (s_block == 0) {
        // The sink joins the reduction as one more peer: max = sink / scale, sum = 1, O = 0. Without a
        // sink the peer is neutral (max = -1e30, sum = 0). Prepared now and pushed after the tree slots.
        const uint32_t sink_ms_l1 = ms_in_base + num_received * ms_tile_bytes;
        const uint32_t sink_out_l1 = out_in_base + num_received * out_step_bytes;
        const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
        noc_async_read(zeros_noc_addr, sink_ms_l1, ms_tile_bytes);
        for (uint32_t offset = 0; offset < out_step_bytes; offset += MEM_ZEROS_SIZE) {
            noc_async_read(zeros_noc_addr, sink_out_l1 + offset, MEM_ZEROS_SIZE);
        }
        if constexpr (has_sink) {
            // The sink tile is TILE [heads, 32] bf16 with sink / scale in column 0.
            const auto sink_reader = TensorAccessor(sink_args, sink_addr);
            const uint32_t sink_l1 = get_write_ptr(cb_sink_scratch);
            const uint32_t first_head = head_group * heads_per_core;
            noc_async_read_page(first_head / 32, sink_reader, sink_l1);
        }
        noc_async_read_barrier();
        // ms tile is (heads_per_core, 32) in two faces of 16 columns: (h, c) sits at h * 16 + c.
        volatile tt_l1_ptr uint16_t* ms_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sink_ms_l1);
        if constexpr (has_sink) {
            volatile tt_l1_ptr uint16_t* sink_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_sink_scratch));
            const uint32_t first_row = (head_group * heads_per_core) % 32;
            for (uint32_t h = 0; h < heads_per_core; ++h) {
                const uint32_t row = first_row + h;
                // 32x32 tile: rows 16..31 live in faces 2 and 3; column 0 is in the even face.
                const uint32_t sink_idx = (row / 16) * 512 + (row % 16) * 16;
                ms_ptr[h * 16 + 0] = sink_ptr[sink_idx];
                ms_ptr[h * 16 + 1] = 0x3F80;
            }
        } else {
            for (uint32_t h = 0; h < heads_per_core; ++h) {
                ms_ptr[h * 16 + 0] = 0xF14A;
            }
        }
    }

    const uint32_t reducer_semaphore_addr = get_semaphore(reducer_semaphore_id);
    volatile tt_l1_ptr uint32_t* reducer_semaphore_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reducer_semaphore_addr);

    // A partial moves up the tree in pieces -- its max / sum tile, then its out tiles a merge block at a time -- each
    // sent as soon as compute has packed it and handed to the parent's compute as it lands, so a level costs the first
    // piece's latency and not the whole partial's. The semaphore counts the pieces of step s in bits [4 * s, 4 * s +
    // 4).
    constexpr uint32_t merge_block = get_named_compile_time_arg_val("dst_size");
    constexpr uint32_t num_pieces = 1 + out_chunk_tiles / merge_block;
    static_assert(out_chunk_tiles % merge_block == 0 && num_pieces < 16 && num_tree_steps <= 8);
    const uint32_t block_bytes = merge_block * get_tile_size(cb_out_in);
    const uint32_t step = s_block != 0 ? flash_mqa_decode::send_step(s_block) : 0;
    const uint32_t parent = s_block - (s_block != 0 ? 1u << step : 0u);
    const uint32_t parent_x = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * parent);
    const uint32_t parent_y = get_arg_val<uint32_t>(block_noc_xy_idx + 2 * parent + 1);
    const uint32_t to_send = s_block != 0 ? num_pieces : 0;
    uint32_t received = 0, sent = 0;  // pieces
    while (received < num_received * num_pieces || sent < to_send) {
        if (received < num_received * num_pieces) {
            const uint32_t from = received / num_pieces, piece = received % num_pieces;
            invalidate_l1_cache();
            if (((*reducer_semaphore_ptr >> (4 * from)) & 15u) > piece) {
                // the slots are as many as the steps: always free
                const uint32_t cb = piece == 0 ? cb_ms_in : cb_out_in;
                const uint32_t tiles = piece == 0 ? 1 : merge_block;
                cb_reserve_back(cb, tiles);
                cb_push_back(cb, tiles);
                ++received;
            }
        }
        if (sent < to_send && (sent == 0 ? cb_pages_available_at_front(cb_out_ms, 1)
                                         : cb_pages_available_at_front(cb_out_o, sent * merge_block))) {
            if (sent == 0) {
                noc_async_write(
                    get_read_ptr(cb_out_ms),
                    get_noc_addr(parent_x, parent_y, ms_in_base + step * ms_tile_bytes),
                    ms_tile_bytes);
            } else {
                const uint32_t offset = (sent - 1) * block_bytes;
                noc_async_write(
                    get_read_ptr(cb_out_o) + offset,
                    get_noc_addr(parent_x, parent_y, out_in_base + step * out_step_bytes + offset),
                    block_bytes);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(parent_x, parent_y, reducer_semaphore_addr), 1u << (4 * step));
            ++sent;
        }
    }
    if (num_received > 0) {
        noc_semaphore_set(reducer_semaphore_ptr, 0);
    }
    if (s_block != 0) {
        noc_async_atomic_barrier();
        cb_pop_front(cb_out_ms, 1);
        cb_pop_front(cb_out_o, out_chunk_tiles);
        return;
    }

    cb_reserve_back(cb_ms_in, 1);
    cb_reserve_back(cb_out_in, out_chunk_tiles);
    cb_push_back(cb_ms_in, 1);
    cb_push_back(cb_out_in, out_chunk_tiles);

    const auto out_writer = TensorAccessor(out_args, out_addr);
    cb_wait_front(cb_out_rm, out_chunk_tiles);
    uint32_t out_l1 = get_read_ptr(cb_out_rm);
#ifdef VALUE_PROJ_TOKEN_TILES
    if (token == 0) {  // token 1's root sends from its reader, on the other NoC
        multicast_token(out_l1, token, out_chunk_tiles * get_tile_size(cb_out_rm), reducer_semaphore_addr);
    }
    return;
#endif
    if constexpr (io_tile && num_tokens > 1) {
        // Token rows: this RISC writes the first half of the tiles, the reader's the rest (neither pops them)
        flash_mqa_decode::write_token_rows<vDHt, heads_per_core, num_tokens>(
            out_l1,
            out_writer,
            head_group * heads_per_core,
            token,
            0,
            vDHt / 2,
            [](uint64_t dst) { noc_async_write_one_packet_set_state(dst, 32); },
            [](uint32_t src, uint32_t dst) { noc_async_write_one_packet_with_state(src, dst); });
        noc_async_write_barrier();
        return;
    } else if constexpr (io_tile) {
        // Each [heads_per_core, 32] tile goes to this group's rows of the matching 32x32 output tile (faces 0 / 1 or
        // 2 / 3); the tile's other rows are not written.
        constexpr uint32_t face_bytes = 16 * 16 * 2;
        constexpr uint32_t half_tile_bytes = heads_per_core * 16 * 2;
        const uint32_t first_row = head_group * heads_per_core;
        const uint32_t row_tile = first_row / 32;
        const uint32_t row = first_row % 32;
        const uint32_t off0 = (row / 16) * 2 * face_bytes + (row % 16) * 16 * 2;
        for (uint32_t t = 0; t < out_chunk_tiles; ++t) {
            const uint32_t page = row_tile * out_chunk_tiles + t;
            noc_async_write(out_l1, out_writer.get_noc_addr(page, off0), half_tile_bytes);
            noc_async_write(
                out_l1 + half_tile_bytes, out_writer.get_noc_addr(page, off0 + face_bytes), half_tile_bytes);
            out_l1 += 2 * half_tile_bytes;
        }
    } else {
        for (uint32_t h = 0; h < heads_per_core; ++h) {
            noc_async_write(
                out_l1, out_writer.get_noc_addr(token * heads + head_group * heads_per_core + h), out_row_bytes);
            out_l1 += out_row_bytes;
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out_rm, out_chunk_tiles);
}

void kernel_main() {
    attend();
#ifdef VALUE_PROJ_TOKEN_TILES
    value_proj_decode::run_writer(get_named_compile_time_arg_val("value_proj_first_arg"));
#endif
}
