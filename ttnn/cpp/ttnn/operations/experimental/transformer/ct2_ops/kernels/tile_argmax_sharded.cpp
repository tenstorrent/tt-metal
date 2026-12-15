// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 5-CPU parallel local-L1 sharded argmax for WIDTH_SHARDED logits [1, 1, B_pad, V]:
// - BRISC (IS_HI==0) scans chunks 0, 1 + relays TRISC0's chunks 4, 5 via NOC0 + reduces cores 0, 1, 4, 5.
// - NCRISC (IS_HI==1) scans chunks 2, 3 + relays TRISC1/2's chunks 6, 7, 8, 9 via NOC1 + reduces cores 2, 3, 6, 7, 8, 9.
// - 10 parallel reducers (<= 56 rows/reducer at B=550) with 100% bit-exact all-negative fallback.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t bf16_to_ord(uint32_t u) {
    return (u & 0x8000u) ? ((~u) & 0xffffu) : (u ^ 0x8000u);
}

#define CHECK_PAIR(W, COL)                                                  \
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

#define CHECK_QUAD(W0, W1, W2, W3, COL)                                     \
    do {                                                                    \
        if ((static_cast<uint32_t>((W0) & (W1) & (W2) & (W3)) & 0x80008000u) != 0x80008000u) { \
            CHECK_PAIR((W0), (COL) + 0u);                                   \
            CHECK_PAIR((W1), (COL) + 2u);                                   \
            CHECK_PAIR((W2), (COL) + 4u);                                   \
            CHECK_PAIR((W3), (COL) + 6u);                                   \
        }                                                                   \
    } while (0)

template <uint32_t V, uint32_t SHARD_WT>
FORCE_INLINE uint32_t scan_local_row(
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
            CHECK_QUAD(a0, a1, a2, a3, col0 + 0u);
            int32_t a4 = p0[4], a5 = p0[5], a6 = p0[6], a7 = p0[7];
            CHECK_QUAD(a4, a5, a6, a7, col0 + 8u);

            const tt_l1_ptr int32_t* p1 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off1);
            int32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
            CHECK_QUAD(b0, b1, b2, b3, col0 + 16u);
            int32_t b4 = p1[4], b5 = p1[5], b6 = p1[6], b7 = p1[7];
            CHECK_QUAD(b4, b5, b6, b7, col0 + 24u);
        } else {
            if (col0 + 32u <= V) {
                const tt_l1_ptr int32_t* p0 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off0);
                int32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
                CHECK_QUAD(a0, a1, a2, a3, col0 + 0u);
                int32_t a4 = p0[4], a5 = p0[5], a6 = p0[6], a7 = p0[7];
                CHECK_QUAD(a4, a5, a6, a7, col0 + 8u);

                const tt_l1_ptr int32_t* p1 = reinterpret_cast<const tt_l1_ptr int32_t*>(t_addr + row_off1);
                int32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
                CHECK_QUAD(b0, b1, b2, b3, col0 + 16u);
                int32_t b4 = p1[4], b5 = p1[5], b6 = p1[6], b7 = p1[7];
                CHECK_QUAD(b4, b5, b6, b7, col0 + 24u);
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

template <uint32_t V, uint32_t SHARD_WT, uint32_t NUM_CORES>
static uint32_t exact_all_neg_fallback(
    const uint32_t in_addr,
    const uint32_t b,
    const uint32_t fb_l1) {
    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31u;
    const uint32_t row_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
    const uint32_t row_off1 = row_off0 + 512u;
    const uint32_t tr_off = (tr * SHARD_WT) * 2048u;
    uint32_t best_score = 0u;
    for (uint32_t c = 0; c < NUM_CORES; ++c) {
        const uint32_t col_base = c * SHARD_WT * 32u;
        if (col_base >= V) {
            break;
        }
        const uint32_t rem_wt = (V - col_base + 31u) >> 5;
        const uint32_t v_wt = (rem_wt < SHARD_WT) ? rem_wt : SHARD_WT;
        const uint32_t packed_xy = get_arg_val<uint32_t>(6u + c);
        const uint32_t cx = packed_xy >> 8;
        const uint32_t cy = packed_xy & 0xffu;
        for (uint32_t tc = 0; tc < v_wt; ++tc) {
            const uint32_t t_addr = in_addr + tr_off + tc * 2048u;
            noc_async_read(get_noc_addr(cx, cy, t_addr + row_off0), fb_l1 + tc * 64u, 32u);
            noc_async_read(get_noc_addr(cx, cy, t_addr + row_off1), fb_l1 + tc * 64u + 32u, 32u);
        }
        noc_async_read_barrier();
        const tt_l1_ptr uint16_t* fp = reinterpret_cast<const tt_l1_ptr uint16_t*>(fb_l1);
        for (uint32_t tc = 0; tc < v_wt; ++tc) {
            const uint32_t col0 = col_base + (tc << 5);
            const uint32_t n_elems = (col0 + 32u <= V) ? 32u : (V - col0);
            const tt_l1_ptr uint16_t* tp = fp + (tc << 5);
            for (uint32_t j = 0; j < n_elems; ++j) {
                uint32_t sc = (bf16_to_ord(tp[j]) << 16) | (0xffffu - (col0 + j));
                if (sc > best_score) {
                    best_score = sc;
                }
            }
        }
    }
    return best_score;
}

void kernel_main() {
    // Up to 6 chunks per RISC (BRISC uses 4: local 0,1 + TRISC0 2,3; NCRISC uses 6: local 0,1 + TRISC1/2 2,3,4,5)
    constexpr uint32_t IS_HI          = get_compile_time_arg_val(0);
    constexpr uint32_t B_DEC          = get_compile_time_arg_val(1);
    constexpr uint32_t B_PAD          = get_compile_time_arg_val(2);
    constexpr uint32_t V              = get_compile_time_arg_val(3);
    constexpr uint32_t SHARD_WT       = get_compile_time_arg_val(4);
    constexpr uint32_t NUM_CORES      = get_compile_time_arg_val(5);
    constexpr uint32_t OUT_PAGE_BYTES = get_compile_time_arg_val(6);
    constexpr uint32_t SEM_ID         = get_compile_time_arg_val(7);

    constexpr uint32_t R0_X = get_compile_time_arg_val(8);
    constexpr uint32_t R0_Y = get_compile_time_arg_val(9);
    constexpr uint32_t R1_X = get_compile_time_arg_val(10);
    constexpr uint32_t R1_Y = get_compile_time_arg_val(11);
    constexpr uint32_t R2_X = get_compile_time_arg_val(12);
    constexpr uint32_t R2_Y = get_compile_time_arg_val(13);
    constexpr uint32_t R3_X = get_compile_time_arg_val(14);
    constexpr uint32_t R3_Y = get_compile_time_arg_val(15);
    constexpr uint32_t R4_X = get_compile_time_arg_val(16);
    constexpr uint32_t R4_Y = get_compile_time_arg_val(17);
    constexpr uint32_t R5_X = get_compile_time_arg_val(18);
    constexpr uint32_t R5_Y = get_compile_time_arg_val(19);

    constexpr uint32_t R0_CID = get_compile_time_arg_val(20);
    constexpr uint32_t R1_CID = get_compile_time_arg_val(21);
    constexpr uint32_t R2_CID = get_compile_time_arg_val(22);
    constexpr uint32_t R3_CID = get_compile_time_arg_val(23);
    constexpr uint32_t R4_CID = get_compile_time_arg_val(24);
    constexpr uint32_t R5_CID = get_compile_time_arg_val(25);

    constexpr uint32_t B0_S = get_compile_time_arg_val(26);
    constexpr uint32_t B0_E = get_compile_time_arg_val(27);
    constexpr uint32_t B1_S = get_compile_time_arg_val(28);
    constexpr uint32_t B1_E = get_compile_time_arg_val(29);
    constexpr uint32_t B2_S = get_compile_time_arg_val(30);
    constexpr uint32_t B2_E = get_compile_time_arg_val(31);
    constexpr uint32_t B3_S = get_compile_time_arg_val(32);
    constexpr uint32_t B3_E = get_compile_time_arg_val(33);
    constexpr uint32_t B4_S = get_compile_time_arg_val(34);
    constexpr uint32_t B4_E = get_compile_time_arg_val(35);
    constexpr uint32_t B5_S = get_compile_time_arg_val(36);
    constexpr uint32_t B5_E = get_compile_time_arg_val(37);

    constexpr uint32_t UPDATE_STATE   = get_compile_time_arg_val(38);
    constexpr uint32_t EOS_ID         = get_compile_time_arg_val(39);
    constexpr uint32_t MAX_POS        = get_compile_time_arg_val(40);
    constexpr uint32_t POS_PAGE_BYTES = get_compile_time_arg_val(41);

    constexpr auto out_args = TensorAccessorArgs<42>();
    constexpr uint32_t POS_OFF  = (UPDATE_STATE != 0u) ? out_args.next_compile_time_args_offset() : 42u;
    constexpr auto pos_args     = TensorAccessorArgs<POS_OFF>();
    constexpr uint32_t CPOS_OFF = (UPDATE_STATE != 0u) ? pos_args.next_compile_time_args_offset() : 42u;
    constexpr auto cpos_args    = TensorAccessorArgs<CPOS_OFF>();

    const uint32_t in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t cid       = get_arg_val<uint32_t>(2);
    const uint32_t valid_wt  = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr  = get_arg_val<uint32_t>(4);
    const uint32_t cpos_addr = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_local  = (IS_HI == 0u) ? tt::CBIndex::c_0 : tt::CBIndex::c_2;
    constexpr uint32_t cb_reduce = tt::CBIndex::c_1;
    constexpr uint32_t cb_trisc  = (IS_HI == 0u) ? tt::CBIndex::c_3 : tt::CBIndex::c_4;
    constexpr uint32_t ROW_STRIDE_U32   = 128u;
    constexpr uint32_t ROW_STRIDE_BYTES = ROW_STRIDE_U32 * 4u;

    const uint32_t local_l1  = get_write_ptr(cb_local);
    const uint32_t reduce_l1 = get_write_ptr(cb_reduce);
    const uint32_t col_base  = cid * SHARD_WT * 32u;

    constexpr uint32_t n0 = (B0_E > B0_S) ? (B0_E - B0_S) : 0u;
    constexpr uint32_t n1 = (B1_E > B1_S) ? (B1_E - B1_S) : 0u;
    constexpr uint32_t n2 = (B2_E > B2_S) ? (B2_E - B2_S) : 0u;
    constexpr uint32_t n3 = (B3_E > B3_S) ? (B3_E - B3_S) : 0u;
    constexpr uint32_t n4 = (B4_E > B4_S) ? (B4_E - B4_S) : 0u;
    constexpr uint32_t n5 = (B5_E > B5_S) ? (B5_E - B5_S) : 0u;
    constexpr uint32_t n_trisc = n2 + n3 + n4 + n5;

    const uint32_t s0_l1 = local_l1;
    const uint32_t s1_l1 = local_l1 + ROW_STRIDE_BYTES;
    const uint32_t dst_off = cid * ROW_STRIDE_BYTES;

    // 1. Scan our 2 local chunks in parallel with TRISC0/1/2 and the other dataflow RISC!
    if constexpr (n0 > 0u) {
        tt_l1_ptr uint32_t* p = reinterpret_cast<tt_l1_ptr uint32_t*>(s0_l1);
        for (uint32_t u = 0; u < n0; ++u) p[u] = scan_local_row<V, SHARD_WT>(in_addr, B0_S + u, valid_wt, col_base);
        noc_async_write(s0_l1, get_noc_addr(R0_X, R0_Y, reduce_l1 + dst_off), n0 * 4u);
    }
    if constexpr (n1 > 0u) {
        tt_l1_ptr uint32_t* p = reinterpret_cast<tt_l1_ptr uint32_t*>(s1_l1);
        for (uint32_t u = 0; u < n1; ++u) p[u] = scan_local_row<V, SHARD_WT>(in_addr, B1_S + u, valid_wt, col_base);
        noc_async_write(s1_l1, get_noc_addr(R1_X, R1_Y, reduce_l1 + dst_off), n1 * 4u);
    }

    // 2. Receive TRISC-scanned chunks via hardware CB and relay over NOC!
    if constexpr (n_trisc > 0u) {
        cb_wait_front(cb_trisc, 1);
        const uint32_t tr_l1 = get_read_ptr(cb_trisc);
        if constexpr (n2 > 0u) noc_async_write(tr_l1 + 0u * ROW_STRIDE_BYTES, get_noc_addr(R2_X, R2_Y, reduce_l1 + dst_off), n2 * 4u);
        if constexpr (n3 > 0u) noc_async_write(tr_l1 + 1u * ROW_STRIDE_BYTES, get_noc_addr(R3_X, R3_Y, reduce_l1 + dst_off), n3 * 4u);
        if constexpr (n4 > 0u) noc_async_write(tr_l1 + 2u * ROW_STRIDE_BYTES, get_noc_addr(R4_X, R4_Y, reduce_l1 + dst_off), n4 * 4u);
        if constexpr (n5 > 0u) noc_async_write(tr_l1 + 3u * ROW_STRIDE_BYTES, get_noc_addr(R5_X, R5_Y, reduce_l1 + dst_off), n5 * 4u);
        noc_async_write_barrier();
        cb_pop_front(cb_trisc, 1);
    } else {
        noc_async_write_barrier();
    }

    const uint32_t sem_addr = get_semaphore(SEM_ID);
    if constexpr (n0 > 0u) noc_semaphore_inc(get_noc_addr(R0_X, R0_Y, sem_addr), 1);
    if constexpr (n1 > 0u) noc_semaphore_inc(get_noc_addr(R1_X, R1_Y, sem_addr), 1);
    if constexpr (n2 > 0u) noc_semaphore_inc(get_noc_addr(R2_X, R2_Y, sem_addr), 1);
    if constexpr (n3 > 0u) noc_semaphore_inc(get_noc_addr(R3_X, R3_Y, sem_addr), 1);
    if constexpr (n4 > 0u) noc_semaphore_inc(get_noc_addr(R4_X, R4_Y, sem_addr), 1);
    if constexpr (n5 > 0u) noc_semaphore_inc(get_noc_addr(R5_X, R5_Y, sem_addr), 1);
    noc_async_atomic_barrier();

    const bool is_r0 = (n0 > 0u) && (cid == R0_CID);
    const bool is_r1 = (n1 > 0u) && (cid == R1_CID);
    const bool is_r2 = (n2 > 0u) && (cid == R2_CID);
    const bool is_r3 = (n3 > 0u) && (cid == R3_CID);
    const bool is_r4 = (n4 > 0u) && (cid == R4_CID);
    const bool is_r5 = (n5 > 0u) && (cid == R5_CID);
    if (is_r0 || is_r1 || is_r2 || is_r3 || is_r4 || is_r5) {
        uint32_t b_start = B0_S, cnt = n0;
        if (is_r1) { b_start = B1_S; cnt = n1; }
        else if (is_r2) { b_start = B2_S; cnt = n2; }
        else if (is_r3) { b_start = B3_S; cnt = n3; }
        else if (is_r4) { b_start = B4_S; cnt = n4; }
        else if (is_r5) { b_start = B5_S; cnt = n5; }
        const bool write_pad = (b_start + cnt == B_DEC) && (B_PAD > B_DEC);
        const uint32_t n_pad = write_pad ? (B_PAD - B_DEC) : 0u;
        const uint32_t out_off = b_start * 4u;

        // Overlap 64B-aligned pos_dev & cpos_dev DRAM reads with noc_semaphore_wait (0 us latency)!
        uint64_t pos_base_noc = 0, cpos_base_noc = 0;
        uint32_t pos_buf_l1 = 0, cpos_buf_l1 = 0;
        uint32_t pos_sub = 0, cpos_sub = 0;
        if constexpr (UPDATE_STATE != 0u) {
            const auto pos_acc  = TensorAccessor(pos_args,  pos_addr,  POS_PAGE_BYTES);
            const auto cpos_acc = TensorAccessor(cpos_args, cpos_addr, POS_PAGE_BYTES);
            pos_base_noc  = pos_acc.get_noc_addr(0);
            cpos_base_noc = cpos_acc.get_noc_addr(0);
            pos_sub  = (static_cast<uint32_t>(pos_base_noc)  + out_off) & 63u;
            cpos_sub = (static_cast<uint32_t>(cpos_base_noc) + out_off) & 63u;
            pos_buf_l1  = (local_l1 + 2048u + 63u) & ~63u;
            cpos_buf_l1 = pos_buf_l1 + 640u;
            noc_async_read(pos_base_noc  + out_off - pos_sub,  pos_buf_l1,  pos_sub  + cnt * 4u);
            noc_async_read(cpos_base_noc + out_off - cpos_sub, cpos_buf_l1, cpos_sub + cnt * 4u);
        }

        volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sem_ptr, NUM_CORES);
        *sem_ptr = 0;
        asm volatile("" ::: "memory");

        const auto out_acc = TensorAccessor(out_args, out_addr, OUT_PAGE_BYTES);
        const uint64_t out_base_noc = out_acc.get_noc_addr(0);
        const uint32_t align_off = (static_cast<uint32_t>(out_base_noc) + out_off) & 15u;
        const uint32_t out_stage_l1 = local_l1 + 1024u + align_off;
        const uint32_t fb_l1 = local_l1 + 1664u;
        tt_l1_ptr uint32_t* out_p = reinterpret_cast<tt_l1_ptr uint32_t*>(out_stage_l1);

        const tt_l1_ptr uint32_t* red_p = reinterpret_cast<const tt_l1_ptr uint32_t*>(reduce_l1);
        uint32_t u = 0;
        for (; u + 4u <= cnt; u += 4u) {
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            const tt_l1_ptr uint32_t* p = red_p + u;
            for (uint32_t c = 0; c < NUM_CORES; ++c) {
                uint32_t s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];
                if (s0 > b0) b0 = s0;
                if (s1 > b1) b1 = s1;
                if (s2 > b2) b2 = s2;
                if (s3 > b3) b3 = s3;
                p += ROW_STRIDE_U32;
            }
            if (__builtin_expect(b0 == 0u, 0)) b0 = exact_all_neg_fallback<V, SHARD_WT, NUM_CORES>(in_addr, b_start + u + 0u, fb_l1);
            if (__builtin_expect(b1 == 0u, 0)) b1 = exact_all_neg_fallback<V, SHARD_WT, NUM_CORES>(in_addr, b_start + u + 1u, fb_l1);
            if (__builtin_expect(b2 == 0u, 0)) b2 = exact_all_neg_fallback<V, SHARD_WT, NUM_CORES>(in_addr, b_start + u + 2u, fb_l1);
            if (__builtin_expect(b3 == 0u, 0)) b3 = exact_all_neg_fallback<V, SHARD_WT, NUM_CORES>(in_addr, b_start + u + 3u, fb_l1);
            out_p[u + 0u] = 0xffffu - (b0 & 0xffffu);
            out_p[u + 1u] = 0xffffu - (b1 & 0xffffu);
            out_p[u + 2u] = 0xffffu - (b2 & 0xffffu);
            out_p[u + 3u] = 0xffffu - (b3 & 0xffffu);
        }
        for (; u < cnt; ++u) {
            uint32_t best_sc = 0u;
            const tt_l1_ptr uint32_t* p = red_p + u;
            for (uint32_t c = 0; c < NUM_CORES; ++c) {
                uint32_t sc = *p;
                if (sc > best_sc) best_sc = sc;
                p += ROW_STRIDE_U32;
            }
            if (__builtin_expect(best_sc == 0u, 0)) {
                best_sc = exact_all_neg_fallback<V, SHARD_WT, NUM_CORES>(in_addr, b_start + u, fb_l1);
            }
            out_p[u] = 0xffffu - (best_sc & 0xffffu);
        }
        for (uint32_t p = 0; p < n_pad; ++p) {
            out_p[cnt + p] = 0u;
        }
        noc_async_write(out_stage_l1, out_base_noc + out_off, (cnt + n_pad) * 4u);
        if constexpr (UPDATE_STATE != 0u) {
            noc_async_read_barrier();
            tt_l1_ptr int32_t* pos_p  = reinterpret_cast<tt_l1_ptr int32_t*>(pos_buf_l1  + pos_sub);
            tt_l1_ptr int32_t* cpos_p = reinterpret_cast<tt_l1_ptr int32_t*>(cpos_buf_l1 + cpos_sub);
            for (uint32_t u = 0; u < cnt; ++u) {
                const int32_t pv = pos_p[u];
                if (pv >= 0) {
                    const uint32_t next_p = static_cast<uint32_t>(pv) + 1u;
                    if (out_p[u] == EOS_ID || next_p >= MAX_POS) {
                        pos_p[u] = -1;
                        cpos_p[u] = -1;
                    } else {
                        pos_p[u] = static_cast<int32_t>(next_p);
                    }
                }
            }
            noc_async_write(pos_buf_l1  + pos_sub,  pos_base_noc  + out_off, cnt * 4u);
            noc_async_write(cpos_buf_l1 + cpos_sub, cpos_base_noc + out_off, cnt * 4u);
        }
        noc_async_write_barrier();
    }
}
