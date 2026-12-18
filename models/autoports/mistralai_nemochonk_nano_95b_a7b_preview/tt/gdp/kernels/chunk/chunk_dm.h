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
}  // namespace gcd
