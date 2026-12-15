// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 3-TRISC parallel L1 argmax scanner for ct2_tile_argmax (sharded):
// - TRISC0 (UNPACK) scans chunks 4, 5 -> cb_t0 (c_3) -> mailbox -> TRISC2 pushes cb_t0 to BRISC.
// - TRISC1 (MATH)   scans chunks 6, 7 -> cb_t12[0..1] (c_4) -> mailbox -> TRISC2 pushes cb_t12 to NCRISC.
// - TRISC2 (PACK)   scans chunks 8, 9 -> cb_t12[2..3] (c_4) -> pushes cb_t0 & cb_t12.
// Together with BRISC (chunks 0, 1) and NCRISC (chunks 2, 3), all 5 RISC-V CPUs on every core scan
// in parallel (~110 rows/CPU at B=550 instead of 275 rows/CPU!).

#include <cstdint>
#include "api/compute/common.h"

#define T_CHECK_PAIR(W, COL)                                                \
    do {                                                                    \
        int32_t _w = (W);                                                   \
        if ((static_cast<uint32_t>(_w) & 0x80008000u) != 0x80008000u) {     \
            int32_t _v0 = static_cast<int16_t>(_w);                         \
            if (__builtin_expect(_v0 > best_raw, 0)) {                      \
                best_raw = _v0;                                             \
                best_col = (COL);                                           \
            }                                                               \
            int32_t _v1 = _w >> 16;                                         \
            if (__builtin_expect(_v1 > best_raw, 0)) {                      \
                best_raw = _v1;                                             \
                best_col = (COL) + 1u;                                      \
            }                                                               \
        }                                                                   \
    } while (0)

#define T_CHECK_QUAD(W0, W1, W2, W3, COL)                                   \
    do {                                                                    \
        if ((static_cast<uint32_t>((W0) & (W1) & (W2) & (W3)) & 0x80008000u) != 0x80008000u) { \
            T_CHECK_PAIR((W0), (COL) + 0u);                                 \
            T_CHECK_PAIR((W1), (COL) + 2u);                                 \
            T_CHECK_PAIR((W2), (COL) + 4u);                                 \
            T_CHECK_PAIR((W3), (COL) + 6u);                                 \
        }                                                                   \
    } while (0)

template <uint32_t V, uint32_t SHARD_WT>
static FORCE_INLINE uint32_t trisc_scan_local_row(
    const uint32_t in_addr,
    const uint32_t b,
    const uint32_t valid_wt,
    const uint32_t col_base) {
    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31u;
    const uint32_t row_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
    const uint32_t row_off1 = row_off0 + 512u;
    const uint32_t tr_base = in_addr + (tr * SHARD_WT) * 2048u;

    int32_t best_raw = -1;
    uint32_t best_col = 0xffffu;

    for (uint32_t tc = 0; tc < valid_wt; ++tc) {
        const uint32_t t_addr = tr_base + tc * 2048u;
        const uint32_t col0 = col_base + (tc << 5);
        if constexpr ((V & 31u) == 0u) {
            const tt_l1_ptr int32_t* p0 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off0);
            int32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
            T_CHECK_QUAD(a0, a1, a2, a3, col0 + 0u);
            int32_t a4 = p0[4], a5 = p0[5], a6 = p0[6], a7 = p0[7];
            T_CHECK_QUAD(a4, a5, a6, a7, col0 + 8u);

            const tt_l1_ptr int32_t* p1 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off1);
            int32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
            T_CHECK_QUAD(b0, b1, b2, b3, col0 + 16u);
            int32_t b4 = p1[4], b5 = p1[5], b6 = p1[6], b7 = p1[7];
            T_CHECK_QUAD(b4, b5, b6, b7, col0 + 24u);
        } else {
            if (col0 + 32u <= V) {
                const tt_l1_ptr int32_t* p0 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off0);
                int32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
                T_CHECK_QUAD(a0, a1, a2, a3, col0 + 0u);
                int32_t a4 = p0[4], a5 = p0[5], a6 = p0[6], a7 = p0[7];
                T_CHECK_QUAD(a4, a5, a6, a7, col0 + 8u);

                const tt_l1_ptr int32_t* p1 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off1);
                int32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
                T_CHECK_QUAD(b0, b1, b2, b3, col0 + 16u);
                int32_t b4 = p1[4], b5 = p1[5], b6 = p1[6], b7 = p1[7];
                T_CHECK_QUAD(b4, b5, b6, b7, col0 + 24u);
            } else {
                const tt_l1_ptr int16_t* p0 = reinterpret_cast<const tt_l1_ptr int16_t*>(t_addr + row_off0);
                const tt_l1_ptr int16_t* p1 = reinterpret_cast<const tt_l1_ptr int16_t*>(t_addr + row_off1);
                const uint32_t n_elems = (col0 < V) ? (V - col0) : 0u;
                const uint32_t n0 = (n_elems > 16u) ? 16u : n_elems;
                for (uint32_t j = 0; j < n0; ++j) {
                    int32_t v = p0[j];
                    if (__builtin_expect(v > best_raw, 0)) {
                        best_raw = v;
                        best_col = col0 + j;
                    }
                }
                if (n_elems > 16u) {
                    const uint32_t n1 = (n_elems > 32u) ? 16u : (n_elems - 16u);
                    for (uint32_t j = 0; j < n1; ++j) {
                        int32_t v = p1[j];
                        if (__builtin_expect(v > best_raw, 0)) {
                            best_raw = v;
                            best_col = col0 + 16u + j;
                        }
                    }
                }
            }
        }
    }

    if (best_raw >= 0) {
        return ((static_cast<uint32_t>(best_raw) ^ 0x8000u) << 16) | (0xffffu - best_col);
    }
    return 0u;
}

void kernel_main() {
    constexpr uint32_t V        = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD_WT = get_compile_time_arg_val(1);
    constexpr uint32_t B4_S     = get_compile_time_arg_val(2);
    constexpr uint32_t B4_E     = get_compile_time_arg_val(3);
    constexpr uint32_t B5_S     = get_compile_time_arg_val(4);
    constexpr uint32_t B5_E     = get_compile_time_arg_val(5);
    constexpr uint32_t B6_S     = get_compile_time_arg_val(6);
    constexpr uint32_t B6_E     = get_compile_time_arg_val(7);
    constexpr uint32_t B7_S     = get_compile_time_arg_val(8);
    constexpr uint32_t B7_E     = get_compile_time_arg_val(9);
    constexpr uint32_t B8_S     = get_compile_time_arg_val(10);
    constexpr uint32_t B8_E     = get_compile_time_arg_val(11);
    constexpr uint32_t B9_S     = get_compile_time_arg_val(12);
    constexpr uint32_t B9_E     = get_compile_time_arg_val(13);

    const uint32_t in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t cid      = get_arg_val<uint32_t>(1);
    const uint32_t valid_wt = get_arg_val<uint32_t>(2);
    const uint32_t col_base = cid * SHARD_WT * 32u;

    constexpr uint32_t cb_t0  = tt::CBIndex::c_3;
    constexpr uint32_t cb_t12 = tt::CBIndex::c_4;
    constexpr uint32_t ROW_STRIDE_BYTES = 128u * 4u;

    constexpr uint32_t n4 = (B4_E > B4_S) ? (B4_E - B4_S) : 0u;
    constexpr uint32_t n5 = (B5_E > B5_S) ? (B5_E - B5_S) : 0u;
    constexpr uint32_t n6 = (B6_E > B6_S) ? (B6_E - B6_S) : 0u;
    constexpr uint32_t n7 = (B7_E > B7_S) ? (B7_E - B7_S) : 0u;
    constexpr uint32_t n8 = (B8_E > B8_S) ? (B8_E - B8_S) : 0u;
    constexpr uint32_t n9 = (B9_E > B9_S) ? (B9_E - B9_S) : 0u;

    if constexpr ((n4 + n5) > 0u) {
        cb_reserve_back(cb_t0, 1);
    }
    if constexpr ((n6 + n7 + n8 + n9) > 0u) {
        cb_reserve_back(cb_t12, 1);
    }

    const uint32_t t0_addr  = ((n4 + n5) > 0u) ? get_tile_address(cb_t0, 0) : 0u;
    const uint32_t t12_addr = ((n6 + n7 + n8 + n9) > 0u) ? get_tile_address(cb_t12, 0) : 0u;

    UNPACK({
        if constexpr (n4 > 0u) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t0_addr);
            for (uint32_t u = 0; u < n4; ++u) p[u] = trisc_scan_local_row<V, SHARD_WT>(in_addr, B4_S + u, valid_wt, col_base);
        }
        if constexpr (n5 > 0u) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t0_addr + ROW_STRIDE_BYTES);
            for (uint32_t u = 0; u < n5; ++u) p[u] = trisc_scan_local_row<V, SHARD_WT>(in_addr, B5_S + u, valid_wt, col_base);
        }
        if constexpr ((n4 + n5) > 0u) {
            asm volatile("" ::: "memory");
            mailbox_write(ckernel::ThreadId::PackThreadId, 1u);
        }
    })

    MATH({
        if constexpr (n6 > 0u) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t12_addr);
            for (uint32_t u = 0; u < n6; ++u) p[u] = trisc_scan_local_row<V, SHARD_WT>(in_addr, B6_S + u, valid_wt, col_base);
        }
        if constexpr (n7 > 0u) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t12_addr + ROW_STRIDE_BYTES);
            for (uint32_t u = 0; u < n7; ++u) p[u] = trisc_scan_local_row<V, SHARD_WT>(in_addr, B7_S + u, valid_wt, col_base);
        }
        if constexpr ((n6 + n7) > 0u) {
            asm volatile("" ::: "memory");
            mailbox_write(ckernel::ThreadId::PackThreadId, 1u);
        }
    })

    PACK({
        if constexpr (n8 > 0u) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t12_addr + 2u * ROW_STRIDE_BYTES);
            for (uint32_t u = 0; u < n8; ++u) p[u] = trisc_scan_local_row<V, SHARD_WT>(in_addr, B8_S + u, valid_wt, col_base);
        }
        if constexpr (n9 > 0u) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t12_addr + 3u * ROW_STRIDE_BYTES);
            for (uint32_t u = 0; u < n9; ++u) p[u] = trisc_scan_local_row<V, SHARD_WT>(in_addr, B9_S + u, valid_wt, col_base);
        }
        if constexpr ((n4 + n5) > 0u) {
            (void)mailbox_read(ckernel::ThreadId::UnpackThreadId);
            cb_push_back(cb_t0, 1);
        }
        if constexpr ((n6 + n7 + n8 + n9) > 0u) {
            if constexpr ((n6 + n7) > 0u) {
                (void)mailbox_read(ckernel::ThreadId::MathThreadId);
            }
            asm volatile("" ::: "memory");
            cb_push_back(cb_t12, 1);
        }
    })
}
