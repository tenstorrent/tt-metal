// Chunked GDP prefill: data-movement helpers (DRAM interleaved tensors, runtime addresses).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "chunk_cbs.h"

namespace gcd {
constexpr uint32_t BF = 2048, FP = 4096;
// items: item = h * nch + c (head-major); conv outputs [1, T, W] bf16 TILE: tile (c, col) = c * (W / 32) + col
constexpr uint32_t K_TILES_ROW = 72, V_TILES_ROW = 36, Q_TILES_ROW = 24;
constexpr uint32_t WY_TILES = 42, WY_A = 0, WY_B = 16, WY_W = 24, WY_U = 36;  // per item in the wy tensor
#ifdef GC_LO_BF16
constexpr uint32_t SC_TILES = 8;  // per item in the Sc (fp32 hi) and Scl (bf16 lo) tensors: tile kt*2+vt
#else
constexpr uint32_t SC_TILES = 16;  // per item in the Sc tensor: S^T_c as hi (kt*2+vt) and lo (8 + kt*2+vt)
#endif
constexpr uint32_t gc_n_const = 12;  // constant tiles (chunk_compute.h N_CONST)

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
// rows of (head h, chunk c) in t-major order (row r = 3 t + j of row tile r / 32): the j-major source tiles
// (col tile (6 j + h) * per + ct of chunk row c) read into the scratch, then each 32 B face row moved into place by
// a local NoC read (one-packet reads with a preset state: ~10 cycles each; 32 B DRAM reads straight into place are
// not 64 B aligned, and RISC-V word copies took ~70 us per item, the P1 bound).
// per = column tiles per (j, h): 4 for K, 2 for V.
template <typename A>
FORCE_INLINE void read_rows_t(const A& acc, uint32_t tiles_row, uint32_t per, uint32_t h, uint32_t c, uint32_t scratch,
                              uint32_t cb) {
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t ct = 0; ct < per; ++ct) {
            noc_async_read_page(c * tiles_row + (6 * j + h) * per + ct, acc, scratch + (j * per + ct) * BF);
        }
    }
    cb_reserve_back(cb, 3 * per);
    const uint32_t out = get_write_ptr(cb);
    noc_async_read_barrier();
    noc_async_read_one_packet_set_state(get_noc_addr(scratch), 32);
    for (uint32_t j = 0; j < 3; ++j) {
        for (uint32_t ct = 0; ct < per; ++ct) {
            const uint32_t src = scratch + (j * per + ct) * BF;
            for (uint32_t t = 0, r = j; t < 32; ++t, r += 3) {  // row r = 3 t + j
                const uint32_t ri = r & 31;
                const uint32_t d = out + ((r >> 5) * per + ct) * BF + (ri >> 4) * 1024 + (ri & 15) * 32;
                const uint32_t sp = src + (t >> 4) * 1024 + (t & 15) * 32;
                noc_async_read_one_packet_with_state(sp, d);              // columns 0..15 (face 0 / 2)
                noc_async_read_one_packet_with_state(sp + 512, d + 512);  // columns 16..31 (face 1 / 3)
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb, 3 * per);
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
// G_t = sum_{s <= t} max(g_s, G_CLAMP) of the g tile (fp32, L1) column h, accumulated in double, rounded once
FORCE_INLINE void cum_decay(uint32_t g_l1, uint32_t h, uint32_t* G) {
    volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g_l1);
    double acc = 0.0;
    for (uint32_t t = 0; t < 32; ++t) {
        double x = as_f(g[tix(t, h)]);
        acc += x < G_CLAMP ? G_CLAMP : x;
        G[t] = as_u(static_cast<float>(acc));
    }
}
// Broadcast tiles: RISC-V stores to L1 cost ~8 cycles each (a 1024-word tile ~6 us); the first words are stored and
// the rest replicated by local one-packet NoC reads.
// tile with every element of row r = rv[r] (column broadcast): 4 words per face-0/2 row, doubled to 16 by two
// NoC passes, then faces 0 / 2 copied to faces 1 / 3
FORCE_INLINE void fill_rows(uint32_t l1, const uint32_t* rv) {
    uint32_t* o = reinterpret_cast<uint32_t*>(l1);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t u = rv[r];
        uint32_t* p0 = o + (r >> 4) * 512 + (r & 15) * 16;
        p0[0] = u;
        p0[1] = u;
        p0[2] = u;
        p0[3] = u;
    }
    __asm__ volatile("" ::: "memory");
    for (uint32_t w = 16; w <= 32; w *= 2) {
        noc_async_read_one_packet_set_state(get_noc_addr(l1), w);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t a = l1 + (r >> 4) * 2048 + (r & 15) * 64;
            noc_async_read_one_packet_with_state(a, a + w);
        }
        noc_async_read_barrier();
    }
    noc_async_read(get_noc_addr(l1), l1 + 1024, 1024);
    noc_async_read(get_noc_addr(l1 + 2048), l1 + 3072, 1024);
    noc_async_read_barrier();
}
// tile with every row = cv (row broadcast): row 0 of faces 0 / 1 stored, copied to rows 1..15, then faces 0 / 1 to
// faces 2 / 3
FORCE_INLINE void fill_cols(uint32_t l1, const uint32_t* cv) {
    uint32_t* o = reinterpret_cast<uint32_t*>(l1);
    for (uint32_t c = 0; c < 16; ++c) {
        o[c] = cv[c];
        o[256 + c] = cv[16 + c];
    }
    __asm__ volatile("" ::: "memory");
    noc_async_read_one_packet_set_state(get_noc_addr(l1), 64);
    for (uint32_t r = 1; r < 16; ++r) {
        noc_async_read_one_packet_with_state(l1, l1 + r * 64);
        noc_async_read_one_packet_with_state(l1 + 1024, l1 + 1024 + r * 64);
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(l1), l1 + 2048, 2048);
    noc_async_read_barrier();
}
// p1 (chunk_cbs.h GX_*): GC_i[x, *] = G of row 32 i + x (token (32 i + x) / 3), GR_s[*, c] = G of row 32 s + c, GL
FORCE_INLINE void gate_tiles_p1(uint32_t g_l1, uint32_t h, uint32_t out) {
    uint32_t G[32], v[32];
    cum_decay(g_l1, h, G);
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t x = 0, r = 32 * i, t = r / 3, j = r - 3 * t; x < 32; ++x) {
            v[x] = G[t];
            if (++j == 3) {
                j = 0;
                ++t;
            }
        }
        fill_rows(out + (gcb::GX_GC + i) * FP, v);
        fill_cols(out + (gcb::GX_GR + i) * FP, v);
    }
    for (uint32_t x = 0; x < 32; ++x) {
        v[x] = G[31];
    }
    fill_rows(out + gcb::GX_GL * FP, v);
}
// p3: GCt[t, *] = G_t, GR_s[*, c] = G of row 32 s + c
FORCE_INLINE void gate_tiles_p3(uint32_t g_l1, uint32_t h, uint32_t out) {
    uint32_t G[32], v[32];
    cum_decay(g_l1, h, G);
    fill_rows(out + gcb::GX3_GC * FP, G);
    for (uint32_t s = 0; s < 3; ++s) {
        for (uint32_t x = 0, r = 32 * s, t = r / 3, j = r - 3 * t; x < 32; ++x) {
            v[x] = G[t];
            if (++j == 3) {
                j = 0;
                ++t;
            }
        }
        fill_cols(out + (gcb::GX3_GR + s) * FP, v);
    }
}
// beta tile (fp32, L1) -> 3 tiles B_i[x, *] = beta of row r = 32 i + x (token r / 3, sub-step r % 3: column
// 8 + 6 j + h), rounded to the nearest tf32 (srcA / srcB operands: exact after the unpacker's truncation)
FORCE_INLINE void beta_tiles(uint32_t b_l1, uint32_t h, uint32_t out) {
    volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_l1);
    uint32_t v[32];
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t x = 0, r = 32 * i, t = r / 3, j = r - 3 * t; x < 32; ++x) {
            v[x] = (b[tix(t, 8 + 6 * j + h)] + 0x1000u) & 0xFFFFE000u;
            if (++j == 3) {
                j = 0;
                ++t;
            }
        }
        fill_rows(out + i * FP, v);
    }
}
// the gate CBs of one item (p1: cb_gx 7 + cb_b 3; p3: cb_gx 4), built by the writer one item ahead of the compute
// rows nv..31 of a 32x32 fp32 tile <- 0 (padding tokens: decay 1, no update)
FORCE_INLINE void zero_rows_fp32(uint32_t tile, uint32_t nv) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    for (uint32_t r = nv; r < 32; ++r) {
        volatile tt_l1_ptr uint32_t* q = p + (r >> 4) * 512 + (r & 15) * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            q[c] = 0;
            q[256 + c] = 0;
        }
    }
}
// valid rows of chunk c (tokens c * 32 .. c * 32 + 31) for n_valid valid tokens
FORCE_INLINE uint32_t chunk_valid(uint32_t c, uint32_t n_valid) {
    const uint32_t r0 = c * 32;
    return n_valid <= r0 ? 0 : (n_valid - r0 >= 32 ? 32 : n_valid - r0);
}
template <bool P1, typename A>
FORCE_INLINE void push_gates(const A& g, const A& b, uint32_t raw, uint32_t h, uint32_t c, uint32_t nv = 32) {
    using namespace gcb;
    noc_async_read_page(c, g, raw);
    if constexpr (P1) {
        noc_async_read_page(c, b, raw + FP);
    }
    noc_async_read_barrier();
    if (nv < 32) {  // tokens >= n_valid (bucket padding): g = 0, beta = 0 (as gdp_prefill's row mask)
        zero_rows_fp32(raw, nv);
        if constexpr (P1) {
            zero_rows_fp32(raw + FP, nv);
        }
    }
    if constexpr (P1) {
        cb_reserve_back(cb_gx, GX_P1);
        gate_tiles_p1(raw, h, get_write_ptr(cb_gx));
        __asm__ volatile("" ::: "memory");
        cb_push_back(cb_gx, GX_P1);
        cb_reserve_back(cb_b, 3);
        beta_tiles(raw + FP, h, get_write_ptr(cb_b));
        __asm__ volatile("" ::: "memory");
        cb_push_back(cb_b, 3);
    } else {
        cb_reserve_back(cb_gx, GX_P3);
        gate_tiles_p3(raw, h, get_write_ptr(cb_gx));
        __asm__ volatile("" ::: "memory");
        cb_push_back(cb_gx, GX_P3);
    }
}
}  // namespace gcd
