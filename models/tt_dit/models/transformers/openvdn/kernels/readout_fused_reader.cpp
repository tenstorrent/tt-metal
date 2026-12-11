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
// GATE: also the output gate `[1, 1, R, h 128]` bf16 (the rows and columns of q), 4 tiles a unit into cb_g.
//
// Compile-time args: Q_BATCH (units of q per read barrier), GATE, then the tensor accessor args of q, state, w
// (and gate).
// Runtime args: q, state, w addresses, first unit, number of units, heads, RT, row_tile0, stride_tiles, gate address.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"

namespace {
constexpr uint32_t cb_q = 0;
constexpr uint32_t cb_s = 1;
constexpr uint32_t cb_hi = 3;
constexpr uint32_t cb_lo = 4;
constexpr uint32_t cb_w = 2;
constexpr uint32_t cb_wrows = 6;
constexpr uint32_t cb_g = 7;
constexpr uint32_t cb_d = 10;
constexpr uint32_t cb_wg = 11;
constexpr uint32_t cb_bg = 12;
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
    const uint32_t g_addr = get_arg_val<uint32_t>(9);
    const uint32_t frames = get_arg_val<uint32_t>(10);
    // GATE_ROWS: instead of the gate, the gate_down rows `[1, 1, R, 128]` bf16 (4 tiles a unit, into cb_d) and,
    // once, gate_up's weight `[128, h 128]` and bias `[1, h 128]` for this device's heads (bf16).
    const uint32_t wg_addr = get_arg_val<uint32_t>(11);
    const uint32_t bg_addr = get_arg_val<uint32_t>(12);
    // PRE_SPLIT: the state comes as bf16 hi (s_addr) and lo (lo_addr) parts, read straight into cb_hi / cb_lo.
    const uint32_t lo_addr = get_arg_val<uint32_t>(13);

    constexpr uint32_t Q_BATCH = get_compile_time_arg_val(0);
    constexpr bool GATE = get_compile_time_arg_val(1) != 0;
    // HEAD_MAJOR: unit u = (head F + f) RT + rt instead of (f h + head) RT + rt.
    constexpr bool HEAD_MAJOR = get_compile_time_arg_val(2) != 0;
    constexpr bool GATE_ROWS = get_compile_time_arg_val(3) != 0;
    constexpr bool PRE_SPLIT = get_compile_time_arg_val(4) != 0;
    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto s_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto bg_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto lo_args = TensorAccessorArgs<bg_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer q_buf(cb_q);
    DataflowBuffer s_buf(cb_s);
    DataflowBuffer w_buf(cb_w);
    DataflowBuffer wrows_buf(cb_wrows);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto s = TensorAccessor(s_args, s_addr);
    const auto gate = TensorAccessor(g_args, g_addr);
    DataflowBuffer g_buf(GATE_ROWS ? cb_d : cb_g);
    if constexpr (GATE_ROWS) {
        DataflowBuffer wg_buf(cb_wg);
        DataflowBuffer bg_buf(cb_bg);
        const auto wg = TensorAccessor(wg_args, wg_addr);
        const auto bg = TensorAccessor(bg_args, bg_addr);
        const uint32_t n_w = 2 * HEAD_TILES * HEAD_TILES;
        wg_buf.reserve_back(n_w);
        bg_buf.reserve_back(2 * HEAD_TILES);
        for (uint32_t t = 0; t < n_w; ++t) {
            noc.async_read(wg, wg_buf, q_buf.get_entry_size(), {.page_id = t}, {.offset_bytes = t * q_buf.get_entry_size()});
        }
        for (uint32_t t = 0; t < 2 * HEAD_TILES; ++t) {
            noc.async_read(bg, bg_buf, q_buf.get_entry_size(), {.page_id = t}, {.offset_bytes = t * q_buf.get_entry_size()});
        }
        noc.async_read_barrier();
        // The bias tiles hold the bias in row 0: copy it to every row (the row-broadcast add reads row 0 only; the
        // fast gate adds the tiles as they are). Faces 0, 1 hold rows 0-15, faces 2, 3 rows 16-31, 16 x 16 bf16 each.
        for (uint32_t t = 0; t < 2 * HEAD_TILES; ++t) {
            auto* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bg_buf.get_write_ptr() + t * q_buf.get_entry_size());
            for (uint32_t fc = 0; fc < 2; ++fc) {
                for (uint32_t f = fc; f < 4; f += 2) {
                    for (uint32_t r = (f == fc ? 1 : 0); r < 16; ++r) {
                        for (uint32_t j = 0; j < 16; ++j) {
                            tile[f * 256 + r * 16 + j] = tile[fc * 256 + j];
                        }
                    }
                }
            }
        }
        wg_buf.push_back(n_w);
        bg_buf.push_back(2 * HEAD_TILES);
    }
    const auto w = TensorAccessor(w_args, w_addr);
    const uint32_t q_bytes = q_buf.get_entry_size();
    const uint32_t s_bytes = s_buf.get_entry_size();
    const uint32_t col_tiles = heads * HEAD_TILES;

    // The w face, first: the compute needs it only after its first split and q features. cb_wrows is scratch
    // (reserved, never pushed).
    {
    DeviceZoneScopedN("RD-W");
    wrows_buf.reserve_back(HEAD_TILES);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        noc.async_read(w, wrows_buf, w_buf.get_entry_size(), {.page_id = c}, {.offset_bytes = c * w_buf.get_entry_size()});
    }
    noc.async_read_barrier();
    {
        // Row 0 of tile t holds w[32 t ..]: columns 0..15 in face 0, 16..31 in face 1 (words 256 ..).
        auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrows_buf.get_write_ptr());
        w_buf.reserve_back(1);
        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_buf.get_write_ptr());
        const uint32_t tile_words = w_buf.get_entry_size() / 4;
        for (uint32_t i = 0; i < tile_words; ++i) {
            dst[i] = 0;
        }
        for (uint32_t face = 0; face < 2; ++face) {
            for (uint32_t r = 0; r < 16; ++r) {
                // Columns 16 face + j of row r: w[64 face + 32 (r / 8) + 16 ((r / 4) % 2) + j].
                const uint32_t base = 64 * face + 32 * (r / 8) + 16 * ((r / 4) % 2);
                const uint32_t tile = base / 32;
                const uint32_t src_face = (base % 32) / FACE_COLS;
                auto* from = src + tile * tile_words + src_face * FACE_WORDS;
                auto* to = dst + face * FACE_WORDS + r * FACE_COLS;
                for (uint32_t j = 0; j < FACE_COLS; ++j) {
                    to[j] = from[j];
                }
            }
        }
        w_buf.push_back(1);
    }
    }

    // Q_BATCH units of q (and the state of a group starting among them, first) per read barrier. A batch holds at
    // most one group start (Q_BATCH <= RT); the state goes first so the compute's split never waits on q.
    for (uint32_t u0 = first; u0 < first + count; u0 += Q_BATCH) {
        const uint32_t n = (first + count - u0) < Q_BATCH ? (first + count - u0) : Q_BATCH;
        for (uint32_t u = u0; u < u0 + n; ++u) {
            if (u == first || u % rt_count == 0) {
                DeviceZoneScopedN("RD-S");
                const uint32_t g = u / rt_count;
                const uint32_t group = HEAD_MAJOR ? (g % frames) * heads + g / frames : g;
                if constexpr (PRE_SPLIT) {
                    DataflowBuffer hi_buf(cb_hi);
                    DataflowBuffer lo_buf(cb_lo);
                    const auto lo = TensorAccessor(lo_args, lo_addr);
                    const uint32_t b = hi_buf.get_entry_size();
                    hi_buf.reserve_back(STATE_TILES);
                    lo_buf.reserve_back(STATE_TILES);
                    for (uint32_t t = 0; t < STATE_TILES; ++t) {
                        noc.async_read(s, hi_buf, b, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * b});
                        noc.async_read(lo, lo_buf, b, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * b});
                    }
                    noc.async_read_barrier();
                    hi_buf.push_back(STATE_TILES);
                    lo_buf.push_back(STATE_TILES);
                } else {
                    s_buf.reserve_back(STATE_TILES);
                    for (uint32_t t = 0; t < STATE_TILES; ++t) {
                        noc.async_read(
                            s, s_buf, s_bytes, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * s_bytes});
                    }
                    noc.async_read_barrier();
                    s_buf.push_back(STATE_TILES);
                }
            }
        }
        {
            DeviceZoneScopedN("RD-QWAIT");
            q_buf.reserve_back(n * HEAD_TILES);
            if constexpr (GATE) {
                g_buf.reserve_back(n * HEAD_TILES);
            }
        }
        DeviceZoneScopedN("RD-Q");
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t u = u0 + i;
            const uint32_t g = u / rt_count;
            const uint32_t f = HEAD_MAJOR ? g % frames : g / heads;
            const uint32_t head = HEAD_MAJOR ? g / frames : g % heads;
            const uint32_t row_tile = row_tile0 + f * stride_tiles + u % rt_count;
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                noc.async_read(
                    q,
                    q_buf,
                    q_bytes,
                    {.page_id = row_tile * col_tiles + head * HEAD_TILES + c},
                    {.offset_bytes = (i * HEAD_TILES + c) * q_bytes});
                if constexpr (GATE) {
                    noc.async_read(
                        gate,
                        g_buf,
                        q_bytes,
                        {.page_id = GATE_ROWS ? row_tile * HEAD_TILES + c : row_tile * col_tiles + head * HEAD_TILES + c},
                        {.offset_bytes = (i * HEAD_TILES + c) * q_bytes});
                }
            }
        }
        noc.async_read_barrier();
        q_buf.push_back(n * HEAD_TILES);
        if constexpr (GATE) {
            g_buf.push_back(n * HEAD_TILES);
        }
    }
}
