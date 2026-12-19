// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for readout_compute.cpp. Unit u = (f h + head) RT + rt: q rows 32 rt .. of frame f, head `head`.
//
// q features and gate: from this core's L1, where readout_prep wrote them (slot u - first, 8 tiles each: 4 feature
//    tiles, then 4 gate tiles), into cb_qn and cb_g.
// state: its bf16 hi and lo parts `[F, h, 128, 128]` tiled, sent before each (frame, head) group's first unit on
//    this core, in page order (row tile v, column tile k: page 16 group + 4 v + k), into cb_hi / cb_lo.
// w: the norm weight rows `[1, 1, 32, 128]` fp32 tiled (every row the weight), read once and rearranged here into
//    one "w face" tile for the compute's SFPU: tile row r < 16, column c holds w[64 (c / 16) + 32 (r / 8) +
//    16 ((r / 4) % 2) + c % 16], so the SFPU load of vector 4 t + 2 fc + p (face t / 2, row group 2 (t % 2) + fc,
//    parity p) gives the weights of columns 32 t + 16 fc + 2 l + p in lane l of every row.
//
// Compile-time args: the tensor accessor args of state hi, state lo, w.
// Runtime args: prep L1 buffer, state hi, state lo, w addresses, first unit, number of units, RT.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_w = 2;
constexpr uint32_t cb_hi = 3;
constexpr uint32_t cb_lo = 4;
constexpr uint32_t cb_qn = 5;
constexpr uint32_t cb_wrows = 6;
constexpr uint32_t cb_g = 7;
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t STATE_TILES = 16;
constexpr uint32_t FACE_WORDS = 256;
constexpr uint32_t FACE_COLS = 16;
}  // namespace

void kernel_main() {
    const uint32_t prep_addr = get_arg_val<uint32_t>(0);
    const uint32_t hi_addr = get_arg_val<uint32_t>(1);
    const uint32_t lo_addr = get_arg_val<uint32_t>(2);
    const uint32_t w_addr = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    const uint32_t rt_count = get_arg_val<uint32_t>(6);

    constexpr auto hi_args = TensorAccessorArgs<0>();
    constexpr auto lo_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer qn_buf(cb_qn);
    DataflowBuffer g_buf(cb_g);
    DataflowBuffer hi_buf(cb_hi);
    DataflowBuffer lo_buf(cb_lo);
    DataflowBuffer w_buf(cb_w);
    DataflowBuffer wrows_buf(cb_wrows);
    const auto hi = TensorAccessor(hi_args, hi_addr);
    const auto lo = TensorAccessor(lo_args, lo_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const uint32_t bytes = qn_buf.get_entry_size();

    // The w face, first: the compute needs it only after its first matmuls. cb_wrows is scratch (reserved, never
    // pushed).
    wrows_buf.reserve_back(HEAD_TILES);
    for (uint32_t c = 0; c < HEAD_TILES; ++c) {
        noc.async_read(
            w, wrows_buf, w_buf.get_entry_size(), {.page_id = c}, {.offset_bytes = c * w_buf.get_entry_size()});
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
        if (u == first || u % rt_count == 0) {
            const uint32_t group = u / rt_count;
            hi_buf.reserve_back(STATE_TILES);
            lo_buf.reserve_back(STATE_TILES);
            for (uint32_t t = 0; t < STATE_TILES; ++t) {
                noc.async_read(hi, hi_buf, bytes, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * bytes});
                noc.async_read(lo, lo_buf, bytes, {.page_id = group * STATE_TILES + t}, {.offset_bytes = t * bytes});
            }
            noc.async_read_barrier();
            hi_buf.push_back(STATE_TILES);
            lo_buf.push_back(STATE_TILES);
        }
        qn_buf.reserve_back(HEAD_TILES);
        g_buf.reserve_back(HEAD_TILES);
        const uint64_t src = get_noc_addr(prep_addr + (u - first) * 2 * HEAD_TILES * bytes);
        noc_async_read(src, qn_buf.get_write_ptr(), HEAD_TILES * bytes);
        noc_async_read(src + HEAD_TILES * bytes, g_buf.get_write_ptr(), HEAD_TILES * bytes);
        noc_async_read_barrier();
        qn_buf.push_back(HEAD_TILES);
        g_buf.push_back(HEAD_TILES);
    }
}
