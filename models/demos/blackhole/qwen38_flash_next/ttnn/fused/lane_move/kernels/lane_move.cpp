// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_move (data movement only): whole pages of DRAM-interleaved tensors to pages of others, and at most one tile row
// whose rows 0 .. 2 are rows of three other tile rows (the rest zero).  Every run names its own buffers.
// Compile-time args: 0 CB of the staging buffer, 1 staging bytes, 2 the runs the argument list has room for.
// Runtime args: 0 runs, then 6 per run (source address, target address, first source page, first target page, pages,
// page bytes), and after the room for all runs the tile row: tiles (0: none), target address, first target page, then
// (source address, source row) for each of the three rows.  Its sources' tiles start at page 0 and their rows are among
// 0 .. 3.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB = get_compile_time_arg_val(0), STAGE = get_compile_time_arg_val(1);
constexpr uint32_t ROOM = get_compile_time_arg_val(2);
constexpr uint32_t TILE = 2048, FACE = 512, ROW = 32, KEPT = 3, HEAD = 4 * ROW;  // BF16; HEAD: a face's rows 0 .. 3

static void copy_pages(uint32_t stage, uint32_t arg) {
    const InterleavedAddrGen<true> source{
        .bank_base_address = get_arg_val<uint32_t>(arg), .page_size = get_arg_val<uint32_t>(arg + 5)};
    const InterleavedAddrGen<true> target{
        .bank_base_address = get_arg_val<uint32_t>(arg + 1), .page_size = get_arg_val<uint32_t>(arg + 5)};
    uint32_t from = get_arg_val<uint32_t>(arg + 2), to = get_arg_val<uint32_t>(arg + 3);
    uint32_t left = get_arg_val<uint32_t>(arg + 4);
    const uint32_t bytes = get_arg_val<uint32_t>(arg + 5), most = STAGE / bytes;
    while (left) {
        const uint32_t pages = left < most ? left : most;
        for (uint32_t i = 0; i < pages; ++i) {
            noc_async_read(source.get_noc_addr(from + i), stage + i * bytes, bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < pages; ++i) {
            noc_async_write(stage + i * bytes, target.get_noc_addr(to + i), bytes);
        }
        noc_async_write_barrier();
        from += pages, to += pages, left -= pages;
    }
}

static void gather_rows(uint32_t stage, uint32_t arg) {
    // the stage: BATCH target tiles, then per tile the heads of the upper faces of its three sources
    constexpr uint32_t HEADS = KEPT * 2 * HEAD, BATCH = STAGE / (TILE + HEADS);
    const uint32_t tiles = get_arg_val<uint32_t>(arg), heads = stage + BATCH * TILE;
    const InterleavedAddrGen<true> target{.bank_base_address = get_arg_val<uint32_t>(arg + 1), .page_size = TILE};
    const uint32_t to = get_arg_val<uint32_t>(arg + 2);
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    for (uint32_t i = 0; i < BATCH * TILE / 4; ++i) {
        words[i] = 0;
    }
    for (uint32_t first = 0; first < tiles; first += BATCH) {
        const uint32_t count = tiles - first < BATCH ? tiles - first : BATCH;
        for (uint32_t k = 0; k < KEPT; ++k) {
            const InterleavedAddrGen<true> source{
                .bank_base_address = get_arg_val<uint32_t>(arg + 3 + 2 * k), .page_size = TILE};
            for (uint32_t t = 0; t < count; ++t) {
                for (uint32_t face = 0; face < 2; ++face) {
                    noc_async_read(
                        source.get_noc_addr(first + t, face * FACE), heads + t * HEADS + (2 * k + face) * HEAD, HEAD);
                }
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t t = 0; t < count; ++t) {
            for (uint32_t k = 0; k < KEPT; ++k) {
                const uint32_t row = get_arg_val<uint32_t>(arg + 4 + 2 * k);
                for (uint32_t face = 0; face < 2; ++face) {
                    const auto* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        heads + t * HEADS + (2 * k + face) * HEAD + row * ROW);
                    auto* out =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + t * TILE + face * FACE + k * ROW);
                    for (uint32_t w = 0; w < ROW / 4; ++w) {
                        out[w] = in[w];
                    }
                }
            }
            noc_async_write(stage + t * TILE, target.get_noc_addr(to + first + t), TILE);
        }
        noc_async_write_barrier();
    }
}

void kernel_main() {
    const uint32_t stage = (get_write_ptr(CB) + 63) & ~63u;
    const uint32_t runs = get_arg_val<uint32_t>(0);
    for (uint32_t r = 0; r < runs; ++r) {
        copy_pages(stage, 1 + 6 * r);
    }
    constexpr uint32_t rows = 1 + 6 * ROOM;
    if (get_arg_val<uint32_t>(rows)) {
        gather_rows(stage, rows);
    }
}
