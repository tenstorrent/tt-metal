// Chunked GDP prefill: data-movement helpers (DRAM interleaved tensors, runtime addresses).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "chunk_cbs.h"

namespace gcd {
constexpr uint32_t BF = 2048, FP = 4096;
// items: item = h * nch + c (head-major); conv outputs [1, T, W] bf16 TILE: tile (c, col) = c * (W / 32) + col
constexpr uint32_t K_TILES_ROW = 72, V_TILES_ROW = 36, Q_TILES_ROW = 24;
constexpr uint32_t WY_TILES = 42, WY_A = 0, WY_B = 16, WY_W = 24, WY_U = 36;  // per item in the wy tensor
constexpr uint32_t SC_TILES = 8;                                             // per item in the Sc tensor

template <typename A>
FORCE_INLINE void read_tiles(const A& acc, uint32_t cb, uint32_t first, uint32_t n, uint32_t tb) {
    cb_reserve_back(cb, n);
    const uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_read_page(first + i, acc, l1 + i * tb);
    }
    noc_async_read_barrier();
    cb_push_back(cb, n);
}
template <typename A>
FORCE_INLINE void write_tiles(const A& acc, uint32_t cb, uint32_t first, uint32_t n, uint32_t tb) {
    cb_wait_front(cb, n);
    const uint32_t l1 = get_read_ptr(cb);
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_write_page(first + i, acc, l1 + i * tb);
    }
    noc_async_write_barrier();
    cb_pop_front(cb, n);
}
// K tiles of (head h, chunk c) in j-major order (j*4+kt)
template <typename A>
FORCE_INLINE void read_k(const A& k, uint32_t h, uint32_t c) {
    using namespace gcb;
    cb_reserve_back(cb_k, 12);
    const uint32_t l1 = get_write_ptr(cb_k);
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t kt = 0; kt < 4; ++kt) {
            noc_async_read_page(c * K_TILES_ROW + (6 * j + h) * 4 + kt, k, l1 + (j * 4 + kt) * BF);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_k, 12);
}
// ---- gates on the reader (RISC-V, double precision): exact fp32 log-decay tiles for the compute's SFPU passes.
// The matrix engine would see G through srcA / srcB as tf32: |G| reaches 32 x 4e4 on real data (decay spikes), and
// G_t - G_t' of nearby tokens then loses everything (exp(+-50) errors). The per-token log decay is clamped at
// G_CLAMP (exp(-60) = 9e-27: the state is wiped either way), which bounds |G| <= 1920 and the fp32 error of
// G_t - G_t' to ~1e-4.
constexpr double G_CLAMP = -60.0;
FORCE_INLINE uint32_t tix(uint32_t r, uint32_t c) {  // word offset of element (r, c) in a 32x32 fp32 tile
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}
FORCE_INLINE float as_f(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
FORCE_INLINE uint32_t as_u(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}
// g tile (fp32, L1) column h -> out tiles: [0] GC[t, *] = G_t, [1] GR[*, t'] = G_t', [2] GL[*, *] = G_31, with
// G_t = sum_{s <= t} max(g_s, G_CLAMP) (accumulated in double, rounded once).
FORCE_INLINE void gate_tiles(uint32_t g_l1, uint32_t h, uint32_t out) {
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g_l1);
    volatile tt_l1_ptr uint32_t* gc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    volatile tt_l1_ptr uint32_t* gr = gc + 1024;
    volatile tt_l1_ptr uint32_t* gl = gc + 2048;
    uint32_t G[32];
    double acc = 0.0;
    for (uint32_t t = 0; t < 32; ++t) {
        double x = as_f(g[tix(t, h)]);
        acc += x < G_CLAMP ? G_CLAMP : x;
        G[t] = as_u(static_cast<float>(acc));
    }
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t i = tix(r, c);
            gc[i] = G[r];
            gr[i] = G[c];
            gl[i] = G[31];
        }
    }
}
// beta tile (fp32, L1) -> 3 tiles B_j[t, *] = beta[t, 8 + 6j + h], rounded to the nearest tf32 (they are srcA / srcB
// operands: exact after the unpacker's truncation)
FORCE_INLINE void beta_tiles(uint32_t b_l1, uint32_t h, uint32_t out) {
    volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_l1);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t u = (b[tix(r, 8 + 6 * j + h)] + 0x1000u) & 0xFFFFE000u;
            for (uint32_t c = 0; c < 32; ++c) {
                o[j * 1024 + tix(r, c)] = u;
            }
        }
    }
}
}  // namespace gcd
