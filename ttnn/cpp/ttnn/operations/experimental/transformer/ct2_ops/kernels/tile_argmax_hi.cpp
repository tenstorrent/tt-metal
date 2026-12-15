// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fast NCRISC (NOC0) upper-half worker for ct2_tile_argmax:
// Uses signed int16_t hot-loop with exact fallback if all elements are negative.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t bf16_to_ord(uint32_t u) {
    return (u & 0x8000u) ? ((~u) & 0xffffu) : (u ^ 0x8000u);
}

void kernel_main() {
    constexpr uint32_t V  = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr auto in_args = TensorAccessorArgs<2>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t b       = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_hi  = tt::CBIndex::c_1;
    constexpr uint32_t cb_buf = tt::CBIndex::c_2;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t CHUNK = 12;

    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);

    cb_reserve_back(cb_buf, 1);
    const uint32_t base_l1 = get_write_ptr(cb_buf);
    const uint32_t ping_l1[2] = {base_l1, base_l1 + 768};

    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31;
    const uint32_t src_off0 = (r < 16) ? (r * 32) : (1024 + (r - 16) * 32);
    const uint32_t src_off1 = src_off0 + 512;
    const uint32_t row_base = tr * WT;
    const uint32_t wt_valid = (V + 31) >> 5;
    const uint32_t wt_mid   = wt_valid >> 1;
    const uint32_t n_hi     = wt_valid - wt_mid;
    const uint32_t stagger  = (n_hi > 0) ? ((b * 17) % n_hi) : 0;

    auto issue_chunk = [&](uint32_t s0, uint32_t dst_l1) {
        uint32_t cnt = (s0 + CHUNK <= n_hi) ? CHUNK : (n_hi - s0);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t off = s0 + i + stagger;
            if (off >= n_hi) off -= n_hi;
            uint32_t tc = wt_mid + off;
            uint64_t src_noc = in_acc.get_noc_addr(row_base + tc);
            uint32_t d = dst_l1 + i * 64;
            noc_async_read(src_noc + src_off0, d, 32);
            noc_async_read(src_noc + src_off1, d + 32, 32);
        }
    };

    int32_t best_raw = 0;
    uint32_t best_col = 0xFFFFu;
    bool found_nonneg = false;

    if (n_hi > 0) {
        issue_chunk(0, ping_l1[0]);
        uint32_t cur = 0;
        for (uint32_t s0 = 0; s0 < n_hi; s0 += CHUNK) {
            noc_async_read_barrier();
            uint32_t next_s = s0 + CHUNK;
            uint32_t nxt = cur ^ 1;
            if (next_s < n_hi) {
                issue_chunk(next_s, ping_l1[nxt]);
            }
            uint32_t cnt = (s0 + CHUNK <= n_hi) ? CHUNK : (n_hi - s0);
            const tt_l1_ptr int16_t* p16 = reinterpret_cast<const tt_l1_ptr int16_t*>(ping_l1[cur]);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t off = s0 + i + stagger;
                if (off >= n_hi) off -= n_hi;
                uint32_t tc = wt_mid + off;
                uint32_t col0 = tc << 5;
                const tt_l1_ptr int16_t* tp = p16 + (i << 5);
                if constexpr ((V & 31u) == 0u) {
                    #pragma GCC unroll 8
                    for (uint32_t j = 0; j < 32; ++j) {
                        int32_t v = tp[j];
                        if (__builtin_expect(v >= best_raw, 0)) {
                            uint32_t c = col0 + j;
                            if (!found_nonneg || v > best_raw || c < best_col) {
                                best_raw = v;
                                best_col = c;
                                found_nonneg = true;
                            }
                        }
                    }
                } else {
                    uint32_t n_elems = (col0 + 32 <= V) ? 32 : (V - col0);
                    for (uint32_t j = 0; j < n_elems; ++j) {
                        int32_t v = tp[j];
                        if (__builtin_expect(v >= best_raw, 0)) {
                            uint32_t c = col0 + j;
                            if (!found_nonneg || v > best_raw || c < best_col) {
                                best_raw = v;
                                best_col = c;
                                found_nonneg = true;
                            }
                        }
                    }
                }
            }
            cur = nxt;
        }
    }

    uint32_t best_score = 0;
    if (__builtin_expect(found_nonneg, 1)) {
        best_score = ((static_cast<uint32_t>(best_raw) ^ 0x8000u) << 16) | (0xffffu - best_col);
    } else if (n_hi > 0) {
        issue_chunk(0, ping_l1[0]);
        uint32_t cur = 0;
        for (uint32_t s0 = 0; s0 < n_hi; s0 += CHUNK) {
            noc_async_read_barrier();
            uint32_t next_s = s0 + CHUNK;
            uint32_t nxt = cur ^ 1;
            if (next_s < n_hi) {
                issue_chunk(next_s, ping_l1[nxt]);
            }
            uint32_t cnt = (s0 + CHUNK <= n_hi) ? CHUNK : (n_hi - s0);
            const tt_l1_ptr uint16_t* p16 = reinterpret_cast<const tt_l1_ptr uint16_t*>(ping_l1[cur]);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t off = s0 + i + stagger;
                if (off >= n_hi) off -= n_hi;
                uint32_t tc = wt_mid + off;
                uint32_t col0 = tc << 5;
                uint32_t n_elems = (col0 + 32 <= V) ? 32 : (V - col0);
                const tt_l1_ptr uint16_t* tp = p16 + (i << 5);
                for (uint32_t j = 0; j < n_elems; ++j) {
                    uint32_t sc = (bf16_to_ord(tp[j]) << 16) | (0xffffu - (col0 + j));
                    if (sc > best_score) best_score = sc;
                }
            }
            cur = nxt;
        }
    }

    cb_reserve_back(cb_hi, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hi)) = best_score;
    cb_push_back(cb_hi, 1);
}
