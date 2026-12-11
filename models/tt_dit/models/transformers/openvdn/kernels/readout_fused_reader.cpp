// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for readout_fused_compute.cpp. Unit u = (f h + head) RT + rt: q rows 32 rt .. of frame f, head `head`.
//
// q: the raw projection rows `[1, 1, R, h 128]` bf16 tiled, frame f's rows from tile row `row_tile0 + f stride_tiles`,
//    read in place (4 column tiles a unit).
// state: `[F, h, 128, 128]` fp32 tiled; each (frame, head) group's 16 tiles are sent (4 at a time) before the
//    group's first unit on this core, in page order (row tile v, column tile k: page 16 group + 4 v + k).
// w: the norm weight rows `[1, 1, 32, 128]` fp32 tiled (every row the weight), read once and rearranged here into
//    one "w face" tile for the compute's SFPU: tile row r < 16, column c holds w[64 (c / 16) + 32 (r / 8) +
//    16 ((r / 4) % 2) + c % 16], so the SFPU load of vector 4 t + 2 fc + p (face t / 2, row group 2 (t % 2) + fc,
//    parity p) gives the weights of columns 32 t + 16 fc + 2 l + p in lane l of every row.
//
// Compile-time args: Q_BATCH (units of q per read barrier), then the tensor accessor args of q, state, w.
// Runtime args: q, state, w addresses, first unit, number of units, heads, RT, row_tile0, stride_tiles.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"

namespace {
constexpr uint32_t cb_q = 0;
constexpr uint32_t cb_s = 1;
constexpr uint32_t cb_w = 2;
constexpr uint32_t cb_wrows = 6;
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t STATE_TILES = 16;
constexpr uint32_t FACE_WORDS = 256;
constexpr uint32_t FACE_COLS = 16;
}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t heads = get_arg_val<uint32_t>(5);
    const uint32_t rt_count = get_arg_val<uint32_t>(6);
    const uint32_t row_tile0 = get_arg_val<uint32_t>(7);
    const uint32_t stride_tiles = get_arg_val<uint32_t>(8);

    constexpr uint32_t Q_BATCH = get_compile_time_arg_val(0);
    constexpr auto q_args = TensorAccessorArgs<1>();
    constexpr auto s_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer q_buf(cb_q);
    DataflowBuffer s_buf(cb_s);
    DataflowBuffer w_buf(cb_w);
    DataflowBuffer wrows_buf(cb_wrows);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto s = TensorAccessor(s_args, s_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const uint32_t q_bytes = q_buf.get_entry_size();
    const uint32_t s_bytes = s_buf.get_entry_size();
    const uint32_t col_tiles = heads * HEAD_TILES;

    const auto read_state = [&](uint32_t group) {
        s_buf.reserve_back(STATE_TILES);
        for (uint32_t t = 0; t < STATE_TILES; ++t) {
            noc.async_read(s, s_buf, s_bytes, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * s_bytes});
        }
    };
    const auto read_q = [&](uint32_t u0, uint32_t n) {
        {
            DeviceZoneScopedN("RD-QWAIT");
            q_buf.reserve_back(n * HEAD_TILES);
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t u = u0 + i;
            const uint32_t group = u / rt_count;
            const uint32_t f = group / heads;
            const uint32_t head = group % heads;
            const uint32_t row_tile = row_tile0 + f * stride_tiles + u % rt_count;
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                noc.async_read(
                    q,
                    q_buf,
                    q_bytes,
                    {.page_id = row_tile * col_tiles + head * HEAD_TILES + c},
                    {.offset_bytes = (i * HEAD_TILES + c) * q_bytes});
            }
        }
    };
    const uint32_t end = first + count;
    const auto batch = [&](uint32_t u0) { return (end - u0) < Q_BATCH ? (end - u0) : Q_BATCH; };

    // First: the weight rows (cb_wrows is scratch, reserved and never pushed), the first group's state and the first
    // q batch under one barrier. The compute's first unit needs q, then the state (its split runs after the q
    // features), then the w face, which is built here last.
    {
        DeviceZoneScopedN("RD-FIRST");
        wrows_buf.reserve_back(HEAD_TILES);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            noc.async_read(w, wrows_buf, s_bytes, {.page_id = c}, {.offset_bytes = c * s_bytes});
        }
        read_state(first / rt_count);
        read_q(first, batch(first));
        noc.async_read_barrier();
        q_buf.push_back(batch(first) * HEAD_TILES);
        s_buf.push_back(STATE_TILES);
    }
    {
        DeviceZoneScopedN("RD-W");
        // Row 0 of tile t holds w[32 t ..]: columns 0..15 in face 0, 16..31 in face 1 (words 256 ..).
        auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrows_buf.get_write_ptr());
        w_buf.reserve_back(1);
        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_buf.get_write_ptr());
        for (uint32_t face = 0; face < 2; ++face) {
            for (uint32_t r = 0; r < 16; ++r) {
                // Columns 16 face + j of row r: w[64 face + 32 (r / 8) + 16 ((r / 4) % 2) + j].
                const uint32_t base = 64 * face + 32 * (r / 8) + 16 * ((r / 4) % 2);
                const uint32_t tile = base / 32;
                const uint32_t src_face = (base % 32) / FACE_COLS;
                auto* from = src + tile * (s_bytes / 4) + src_face * FACE_WORDS;
                auto* to = dst + face * FACE_WORDS + r * FACE_COLS;
                for (uint32_t j = 0; j < FACE_COLS; ++j) {
                    to[j] = from[j];
                }
            }
        }
        w_buf.push_back(1);  // rows 16..31 of the tile are never read
    }

    // Then Q_BATCH units of q per barrier. The next group's state is read ahead, with the first batch at least one
    // unit into the current group: by then the compute's split of the current group (after the group's first q
    // features) has started and frees cb_s without waiting on this reader, and the state still lands no later than
    // the batch holding the next group's first unit.
    uint32_t next_group = (first / rt_count + 1) * rt_count;
    for (uint32_t u0 = first + batch(first); u0 < end; u0 += Q_BATCH) {
        const uint32_t n = batch(u0);
        DeviceZoneScopedN("RD-Q");
        const uint32_t current = next_group - rt_count > first ? next_group - rt_count : first;
        const bool prefetch = next_group < end && u0 >= current + 1;
        read_q(u0, n);
        if (prefetch) {
            read_state(next_group / rt_count);
        }
        noc.async_read_barrier();
        q_buf.push_back(n * HEAD_TILES);
        if (prefetch) {
            s_buf.push_back(STATE_TILES);
            next_group += rt_count;
        }
    }
}
