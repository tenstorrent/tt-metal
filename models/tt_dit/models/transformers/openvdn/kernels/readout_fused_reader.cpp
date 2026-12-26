// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for readout_fused_compute.cpp. Unit u = (f h + head) RT + rt: q rows 32 rt .. of frame f, head `head`.
//
// q: the raw projection rows `[1, 1, R, h 128]` bf16 tiled, frame f's rows from tile row `row_tile0 + f stride_tiles`,
//    read in place (4 column tiles a unit).
// state: `[F, h, 128, 128]` tiled, sent before each (frame, head) group's first unit on this core, in page order
//    (row tile v, column tile k: page 16 group + 4 v + k): fp32 into cb_s, or (PRE_SPLIT) its bf16 hi and lo parts
//    straight into cb_hi / cb_lo.
// w: the norm weight rows `[1, 1, 32, 128]` fp32 tiled (every row the weight), read once and rearranged here into
//    one "w face" tile for the compute's SFPU: tile row r < 16, column c holds w[64 (c / 16) + 32 (r / 8) +
//    16 ((r / 4) % 2) + c % 16], so the SFPU load of vector 4 t + 2 fc + p (face t / 2, row group 2 (t % 2) + fc,
//    parity p) gives the weights of columns 32 t + 16 fc + 2 l + p in lane l of every row.
// GATE 1: the output gate `[1, 1, R, h 128]` bf16 (q's rows and columns), 4 tiles a unit into cb_g.
// GATE 2: the gate_down rows `[1, 1, R, 128]` bf16, 4 tiles a unit into cb_d, and once gate_up's weight
//    `[128, h 128]` and bias `[1, h 128]` (bias in row 0 of each tile) for this device's heads, bf16.
// FEATURES 2: the same from this core's L1, where readout_prep wrote them (slot u - first, 8 tiles each).
// FEATURES 1: instead of q (and the gate), the q features and the gate from readout_prep (unit-major
//    `[1, 1, 32 units, 128]` bf16, pages 4 u ..), 4 tiles a unit into cb_qn (and cb_g).
//
// Compile-time args: GATE, PRE_SPLIT, FEATURES, then the tensor accessor args of q, state (hi), w, gate (or gate_down), gate_up
// weight, bias, state lo.
// Runtime args: q, state, w addresses, first unit, number of units, heads, RT, row_tile0, stride_tiles, gate (or
// gate_down), gate_up weight, bias, state lo addresses.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_q = 0;
constexpr uint32_t cb_s = 1;
constexpr uint32_t cb_w = 2;
constexpr uint32_t cb_hi = 3;
constexpr uint32_t cb_lo = 4;
constexpr uint32_t cb_qn = 5;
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
    const uint32_t wg_addr = get_arg_val<uint32_t>(10);
    const uint32_t bg_addr = get_arg_val<uint32_t>(11);
    const uint32_t lo_addr = get_arg_val<uint32_t>(12);

    constexpr uint32_t GATE = get_compile_time_arg_val(0);
    constexpr bool PRE_SPLIT = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t FEATURES = get_compile_time_arg_val(2);
    constexpr auto q_args = TensorAccessorArgs<3>();
    constexpr auto s_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto bg_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto lo_args = TensorAccessorArgs<bg_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer q_buf(FEATURES ? cb_qn : cb_q);
    DataflowBuffer w_buf(cb_w);
    DataflowBuffer wrows_buf(cb_wrows);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto s = TensorAccessor(s_args, s_addr);
    const auto gate = TensorAccessor(g_args, g_addr);
    const uint32_t q_bytes = q_buf.get_entry_size();
    DataflowBuffer g_buf(GATE == 2 ? cb_d : cb_g);
    if constexpr (GATE == 2) {
        DataflowBuffer wg_buf(cb_wg);
        DataflowBuffer bg_buf(cb_bg);
        const auto wg = TensorAccessor(wg_args, wg_addr);
        const auto bg = TensorAccessor(bg_args, bg_addr);
        const uint32_t n_w = 2 * HEAD_TILES * HEAD_TILES;
        wg_buf.reserve_back(n_w);
        bg_buf.reserve_back(2 * HEAD_TILES);
        for (uint32_t t = 0; t < n_w; ++t) {
            noc.async_read(wg, wg_buf, q_bytes, {.page_id = t}, {.offset_bytes = t * q_bytes});
        }
        for (uint32_t t = 0; t < 2 * HEAD_TILES; ++t) {
            noc.async_read(bg, bg_buf, q_bytes, {.page_id = t}, {.offset_bytes = t * q_bytes});
        }
        noc.async_read_barrier();
        wg_buf.push_back(n_w);
        bg_buf.push_back(2 * HEAD_TILES);
    }
    const auto w = TensorAccessor(w_args, w_addr);
    const uint32_t col_tiles = heads * HEAD_TILES;

    // The w face, first: the compute needs it only after its first split and q features. cb_wrows is scratch
    // (reserved, never pushed).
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

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t group = u / rt_count;
        if (u == first || u % rt_count == 0) {
            // The state first, so the compute's split never waits on q.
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
                DataflowBuffer s_buf(cb_s);
                const uint32_t s_bytes = s_buf.get_entry_size();
                s_buf.reserve_back(STATE_TILES);
                for (uint32_t t = 0; t < STATE_TILES; ++t) {
                    noc.async_read(s, s_buf, s_bytes, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * s_bytes});
                }
                noc.async_read_barrier();
                s_buf.push_back(STATE_TILES);
            }
        }
        const uint32_t f = group / heads;
        const uint32_t head = group % heads;
        const uint32_t row_tile = row_tile0 + f * stride_tiles + u % rt_count;
        q_buf.reserve_back(HEAD_TILES);
        if constexpr (GATE != 0) {
            g_buf.reserve_back(HEAD_TILES);
        }
        if constexpr (FEATURES == 2) {
            // This core's slot u - first of the prep's L1 buffer (q_addr): features, then the gate.
            const uint64_t src = get_noc_addr(q_addr + (u - first) * 2 * HEAD_TILES * q_bytes);
            noc_async_read(src, q_buf.get_write_ptr(), HEAD_TILES * q_bytes);
            if constexpr (GATE != 0) {
                noc_async_read(src + HEAD_TILES * q_bytes, g_buf.get_write_ptr(), HEAD_TILES * q_bytes);
            }
            noc_async_read_barrier();
        }
        for (uint32_t c = 0; c < HEAD_TILES && FEATURES != 2; ++c) {
            noc.async_read(
                q,
                q_buf,
                q_bytes,
                {.page_id = FEATURES ? u * HEAD_TILES + c : row_tile * col_tiles + head * HEAD_TILES + c},
                {.offset_bytes = c * q_bytes});
            if constexpr (GATE != 0) {
                noc.async_read(
                    gate,
                    g_buf,
                    q_bytes,
                    {.page_id = FEATURES  ? u * HEAD_TILES + c
                                : GATE == 2 ? row_tile * HEAD_TILES + c
                                            : row_tile * col_tiles + head * HEAD_TILES + c},
                    {.offset_bytes = c * q_bytes});
            }
        }
        noc.async_read_barrier();
        q_buf.push_back(HEAD_TILES);
        if constexpr (GATE != 0) {
            g_buf.push_back(HEAD_TILES);
        }
    }
}
