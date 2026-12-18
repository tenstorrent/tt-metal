// SPDX-License-Identifier: Apache-2.0
// Shared definitions for the M-core (weight streaming) kernels of the fused Gemma-4 decode layer.
#pragma once
#include <cstdint>

namespace g4 {

// Circular buffer ids on M cores (A cores use their own ids; the core sets are disjoint).
constexpr uint32_t CB_IN = 0;    // xn / hn, owner-major, 16 x 8 tiles (tensor-backed: persists between layers)
constexpr uint32_t CB_W = 1;     // weight ring
constexpr uint32_t CB_ATTN = 2;  // attention output, logical order (tensor-backed, shares memory with CB_ACT)
constexpr uint32_t CB_ACT = 3;   // gelu(g)*u, owner-major, 16 x 30 tiles (tensor-backed)
constexpr uint32_t CB_QKV = 4;   // q/k/v output tiles to send to the attention cores
constexpr uint32_t CB_SL = 5;    // matmul output slice (o, y), NSL tiles
constexpr uint32_t CB_X = 6;     // residual slice (tensor-backed: persists between layers)
constexpr uint32_t CB_H = 7;     // h slice
constexpr uint32_t CB_SQ = 8;    // squares scratch
constexpr uint32_t CB_PART = 9;  // own partial sum of squares (1 tile) -> gathered
// gathered partials (16 fp32 tiles), two buffers used alternately: P0->A, PO->B, PH->A, PY->B, PX->A. A sender can
// only reach gather n+1 after every owner sent its gather-n partial, which each owner sends after consuming gather n-1.
constexpr uint32_t CB_PA = 10;
constexpr uint32_t CB_PB = 11;
constexpr uint32_t CB_S = 15;     // rsqrt row scale (1 tile)
constexpr uint32_t CB_ONES = 16;  // 32x32 ones (bf16) for row sums by matmul
constexpr uint32_t CB_WV = 17;    // post_attn (NSL tiles) then post_ff (NSL tiles), all rows equal
constexpr uint32_t CB_XS = 18;    // own xn/hn slice (bf16) -> gathered into CB_IN
constexpr uint32_t CB_ACTS = 19;  // own act tiles -> gathered into CB_ACT
constexpr uint32_t CB_LOG = 20;   // LM head output tiles
constexpr uint32_t CB_TS = 22;    // timestamps (debug): words 0..31 reader, 32..127 writer
constexpr uint32_t CB_XIN = 21;   // residual input view of CB_X's memory (producer: reader; CB_X producer: compute)

constexpr uint32_t N_OWNERS = 16;
constexpr uint32_t NSL = 8;        // hidden slice tiles per owner (half-1 owners use 7 + 1 dummy)
constexpr uint32_t ACT_PB = 60;    // act tiles per bank; owner-major slot of act tile n = bank * 60 + n / 8
constexpr uint32_t ACT_H0 = 32;    // act tiles of the half-0 owner (half-1 streams ~10% slower: 32 / 28 split)
constexpr uint32_t ACT_SL = ACT_H0;  // max act tiles per owner (CB_ACTS capacity)
inline uint32_t act_cols(uint32_t half) { return half ? ACT_PB - ACT_H0 : ACT_H0; }
constexpr uint32_t HID_T = 120;    // hidden tiles
constexpr uint32_t INTER_T = 480;  // intermediate tiles

// Semaphore ids (program-local, all M cores). A cores (disjoint) use their own ids 0..15; the M writer increments
// SEM_QKV = 8 on A cores.
constexpr uint32_t SEM_ATTN = 0;
constexpr uint32_t SEM_P0 = 1;
constexpr uint32_t SEM_PO = 2;
constexpr uint32_t SEM_PH = 3;
constexpr uint32_t SEM_XN = 4;  // hn gather
constexpr uint32_t SEM_ACT = 5;
constexpr uint32_t SEM_PY = 6;
constexpr uint32_t SEM_PX = 7;
constexpr uint32_t SEM_XN0 = 8;  // prologue xn gather (ids are per core: A cores reuse 0..15 freely)
constexpr uint32_t SEM_XN2 = 9;  // next-layer xn gather

// Segment descriptor (runtime args, 8 words): kind, addr_a, addr_b, Nt, Kt, j0, ncols, ct
// kind 0: plain [K, N] weight; kind 1: paired (gate addr_a, up addr_b; block = ct gate cols then ct up cols).
struct Seg {
    uint32_t kind, addr_a, addr_b, nt, kt, j0, ncols, ct;
};

// Rows (K tiles) per ring group so that a group is >= 4 tiles; ct * rpg tiles per group.
inline uint32_t rows_per_group(uint32_t tiles_per_row) {
    return tiles_per_row >= 4 ? 1 : (4 + tiles_per_row - 1) / tiles_per_row;
}

// Owner-major slot of logical tile n of a dimension with per_bank tiles per bank (bank-strided ownership):
// n = b + 8*jj, half h = jj >= half0, owner = 2b + h, slot = owner*half0 + (jj - h*half0).
inline uint32_t owner_slot(uint32_t n, uint32_t half0) {
    uint32_t b = n & 7, jj = n >> 3;
    uint32_t h = jj >= half0 ? 1 : 0;
    return ((b << 1) + h) * half0 + (jj - h * half0);
}

}  // namespace g4
