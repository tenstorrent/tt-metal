// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// vis_bias_vl: image tokens rank their experts with the gate's bias_vl (DeepSeek-V4.1 image input, checkpoint Gate:
// rank = score + where(image, bias_vl, bias)). Used by router_input_feeder.cpp right after it read the router bias.
//
// The stock router bias is [E, 32] fp32 TILE: the bias of expert e in all 32 token lanes, pages 0 .. T-1 (T = E / 32,
// the expert tiles). The model's vision layer (models/demos/deepseek_v41_flash_d_p/tt/vision_p.py, P_VIS=1) replaces
// it per layer with an EXTENDED tensor of 1 + 2 T pages (32-bit TILE, raw words):
//   page 0          the control tile: words [0] / [1] = kMarker0 / kMarker1, [2] = the selector tensor's DRAM address,
//                   [3] = T, words [16 .. 31] the landing area of the selector read (64 B), [256 + e] = the bias_vl of
//                   expert e (fp32 bits)
//   pages 1 .. T    the text bias, lane-replicated (the stock tensor)
//   pages T+1 .. 2T bias_vl, lane-replicated
// and keeps ONE selector tensor (one 4 KB page a chip, DRAM interleaved: its mesh row's words, rewritten per chunk):
// words [2 g], [2 g + 1] = (kind, lane mask) of the mesh row's row tile g (natural rows 32 g .. 32 g + 31 of the
// chip's SP row): kind 0 = text, 1 = every lane an image token, 2 = mixed (lane j an image token iff bit j).
// Detection: the stock tensor's words 0 / 1 are expert 0's bias in lanes 0 / 1 (a finite value of a few units), never
// the marker, so the stock path reads exactly the pages it read before and only compares two words.
// Valid with one row block and one router iteration (the bias is read once a call); vision_p.py checks the plan.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace vis_bias_vl {

constexpr uint32_t kMarker0 = 0x56495331u;  // "VIS1"
constexpr uint32_t kMarker1 = 0x4C425631u;  // "LBV1"
constexpr uint32_t kSelectorAddressWord = 2;
constexpr uint32_t kLandingWord = 16;  // words 16 .. 31: 64 B
constexpr uint32_t kVlWord = 256;      // words 256 .. 256 + E - 1
constexpr uint32_t kKindText = 0, kKindImage = 1, kKindMixed = 2;

// word of element (row, column) of a 32 x 32 tile of 32-bit values: four 16 x 16 faces, row-major in each
FORCE_INLINE uint32_t tile_word(uint32_t row, uint32_t column) {
    return ((row >> 4) * 2 + (column >> 4)) * 256 + (row & 15) * 16 + (column & 15);
}

// the lanes of ``lanes`` of one bias tile (experts 32 t .. 32 t + 31 as rows) take ``values`` (one a row)
template <typename Values>
FORCE_INLINE void patch_lanes(uint32_t tile_l1, Values values, uint32_t lanes) {
    volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
    for (uint32_t row = 0; row < 32; ++row) {
        const uint32_t v = values[row];
        for (uint32_t lane = 0; lane < 32; ++lane) {  // (a plain bit test: no Zbb on the RISCs, ctz is a library loop)
            if ((lanes >> lane) & 1) {
                tile[tile_word(row, lane)] = v;
            }
        }
    }
}

// After the stock read of pages 0 .. tiles - 1 into ``cb_l1`` (and its barrier): nothing for a stock bias; for an
// extended one, the bias of my row tile ``row_tile`` (pages 1 .. T, T+1 .. 2T and the per-lane patch) in its place.
// ``make_accessor(address)``: a TensorAccessor of the bias's kind at another base (the selector tensor: same page
// size).
template <typename Accessor, typename MakeAccessor>
FORCE_INLINE void select(
    const Accessor& bias,
    MakeAccessor make_accessor,
    uint32_t cb_l1,
    uint32_t tiles,
    uint32_t tile_bytes,
    uint32_t row_tile) {
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* control = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_l1);
    if (control[0] != kMarker0 || control[1] != kMarker1) {
        return;  // the stock bias
    }
    {  // my row tile's (kind, lanes): the 64 B of the selector page that hold them, into the control tile's landing
       // area
        const auto selector = make_accessor(control[kSelectorAddressWord]);
        const uint32_t byte = 8 * row_tile;
        noc_async_read(selector.get_noc_addr(0, byte & ~63u), cb_l1 + 4 * kLandingWord, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t at = kLandingWord + ((2 * row_tile) & 15);
    const uint32_t kind = control[at], lanes = control[at + 1];
    if (kind == kKindImage) {  // every lane: the bias_vl pages
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            noc_async_read(bias.get_noc_addr(1 + tiles + tile), cb_l1 + tile * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        return;
    }
    // text (or mixed): the text pages; slot 0 (the control tile, which holds bias_vl) last
    const bool mixed = kind == kKindMixed && lanes != 0;
    uint32_t vl_head[32];  // (bias_vl of experts 0 .. 31: slot 0's own patch, after slot 0 is overwritten)
    if (mixed) {
        for (uint32_t row = 0; row < 32; ++row) {
            vl_head[row] = control[kVlWord + row];
        }
    }
    for (uint32_t tile = 1; tile < tiles; ++tile) {
        noc_async_read(bias.get_noc_addr(1 + tile), cb_l1 + tile * tile_bytes, tile_bytes);
    }
    noc_async_read_barrier();
    if (mixed) {
        for (uint32_t tile = 1; tile < tiles; ++tile) {
            patch_lanes(cb_l1 + tile * tile_bytes, control + kVlWord + 32 * tile, lanes);
        }
    }
    noc_async_read(bias.get_noc_addr(1), cb_l1, tile_bytes);
    noc_async_read_barrier();
    if (mixed) {
        patch_lanes(cb_l1, static_cast<const uint32_t*>(vl_head), lanes);
    }
}

}  // namespace vis_bias_vl
