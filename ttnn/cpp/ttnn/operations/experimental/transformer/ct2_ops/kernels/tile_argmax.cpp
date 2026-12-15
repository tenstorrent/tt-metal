// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fast BRISC (NOC1) lower-half + merge worker for ct2_tile_argmax:
// Uses signed int16_t hot-loop (positive BF16 is strictly monotonic as int16_t; negative BF16
// is < 0 <= best_raw) so 99.9%+ of elements execute a single compare/branch with zero bit
// manipulation or tie-break arithmetic, with an exact fallback if all elements are negative.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t bf16_to_ord(uint32_t u) {
    return (u & 0x8000u) ? ((~u) & 0xffffu) : (u ^ 0x8000u);
}

void kernel_main() {
    constexpr uint32_t B_DEC = get_compile_time_arg_val(0);
    constexpr uint32_t B_PAD = get_compile_time_arg_val(1);
    constexpr uint32_t V = get_compile_time_arg_val(2);
    constexpr uint32_t WT = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_PAGE_BYTES = get_compile_time_arg_val(4);

    constexpr auto in_args  = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t b        = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_buf = tt::CBIndex::c_0;
    constexpr uint32_t cb_hi  = tt::CBIndex::c_1;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t CHUNK = 12;

    const auto in_acc  = TensorAccessor(in_args,  in_addr,  tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, OUT_PAGE_BYTES);

    cb_reserve_back(cb_buf, 1);
    const uint32_t base_l1 = get_write_ptr(cb_buf);
    const uint32_t ping_l1[2] = {base_l1, base_l1 + 768};
    const uint32_t stage_l1 = base_l1 + 1536;

    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31;
    const uint32_t src_off0 = (r < 16) ? (r * 32) : (1024 + (r - 16) * 32);
    const uint32_t src_off1 = src_off0 + 512;
    const uint32_t row_base = tr * WT;
    const uint32_t wt_valid = (V + 31) >> 5;
    const uint32_t n_lo     = wt_valid >> 1;
    const uint32_t stagger  = (n_lo > 0) ? ((b * 17) % n_lo) : 0;

    auto issue_chunk = [&](uint32_t s0, uint32_t dst_l1) {
        uint32_t cnt = (s0 + CHUNK <= n_lo) ? CHUNK : (n_lo - s0);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t tc = s0 + i + stagger;
            if (tc >= n_lo) tc -= n_lo;
            uint64_t src_noc = in_acc.get_noc_addr(row_base + tc);
            uint32_t d = dst_l1 + i * 64;
            noc_async_read(src_noc + src_off0, d, 32);
            noc_async_read(src_noc + src_off1, d + 32, 32);
        }
    };

    int32_t best_raw = 0;       // +0.0 in BF16; any negative BF16 has int16_t < 0
    uint32_t best_col = 0xFFFFu;
    bool found_nonneg = false;

    if (n_lo > 0) {
        issue_chunk(0, ping_l1[0]);
        uint32_t cur = 0;
        for (uint32_t s0 = 0; s0 < n_lo; s0 += CHUNK) {
            noc_async_read_barrier();
            uint32_t next_s = s0 + CHUNK;
            uint32_t nxt = cur ^ 1;
            if (next_s < n_lo) {
                issue_chunk(next_s, ping_l1[nxt]);
            }
            uint32_t cnt = (s0 + CHUNK <= n_lo) ? CHUNK : (n_lo - s0);
            const tt_l1_ptr int16_t* p16 = reinterpret_cast<const tt_l1_ptr int16_t*>(ping_l1[cur]);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t tc = s0 + i + stagger;
                if (tc >= n_lo) tc -= n_lo;
                uint32_t col0 = tc << 5;
                const tt_l1_ptr int16_t* tp = p16 + (i << 5);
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
            }
            cur = nxt;
        }
    }

    uint32_t best_score = 0;
    if (__builtin_expect(found_nonneg, 1)) {
        best_score = ((static_cast<uint32_t>(best_raw) ^ 0x8000u) << 16) | (0xffffu - best_col);
    } else if (n_lo > 0) {
        // Rare fallback: all elements in lower half were strictly negative
        issue_chunk(0, ping_l1[0]);
        uint32_t cur = 0;
        for (uint32_t s0 = 0; s0 < n_lo; s0 += CHUNK) {
            noc_async_read_barrier();
            uint32_t next_s = s0 + CHUNK;
            uint32_t nxt = cur ^ 1;
            if (next_s < n_lo) {
                issue_chunk(next_s, ping_l1[nxt]);
            }
            uint32_t cnt = (s0 + CHUNK <= n_lo) ? CHUNK : (n_lo - s0);
            const tt_l1_ptr uint16_t* p16 = reinterpret_cast<const tt_l1_ptr uint16_t*>(ping_l1[cur]);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t tc = s0 + i + stagger;
                if (tc >= n_lo) tc -= n_lo;
                uint32_t col0 = tc << 5;
                const tt_l1_ptr uint16_t* tp = p16 + (i << 5);
                for (uint32_t j = 0; j < 32; ++j) {
                    uint32_t sc = (bf16_to_ord(tp[j]) << 16) | (0xffffu - (col0 + j));
                    if (sc > best_score) best_score = sc;
                }
            }
            cur = nxt;
        }
    }

    cb_wait_front(cb_hi, 1);
    uint32_t hi_score = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hi));
    cb_pop_front(cb_hi, 1);
    if (hi_score > best_score) {
        best_score = hi_score;
    }
    const uint32_t best_idx = 0xffffu - (best_score & 0xffffu);

    const uint64_t out_base_noc = out_acc.get_noc_addr(0);
    const uint32_t dst_off = b * 4;
    const uint32_t align_off = (static_cast<uint32_t>(out_base_noc) + dst_off) & 15u;
    const uint32_t res_l1 = stage_l1 + align_off;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res_l1) = best_idx;
    noc_async_write(res_l1, out_base_noc + dst_off, 4);

    if (b == 0 && B_PAD > B_DEC) {
        const uint32_t n_pad = B_PAD - B_DEC;
        const uint32_t pad_dst_off = B_DEC * 4;
        const uint32_t pad_align = (static_cast<uint32_t>(out_base_noc) + pad_dst_off) & 15u;
        const uint32_t pad_l1 = stage_l1 + 32 + pad_align;
        volatile tt_l1_ptr uint32_t* pad_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pad_l1);
        for (uint32_t i = 0; i < n_pad; ++i) {
            pad_p[i] = 0;
        }
        noc_async_write(pad_l1, out_base_noc + pad_dst_off, n_pad * 4);
    }
    noc_async_write_barrier();
}
