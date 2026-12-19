// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_KVSTEP_SPLIT=<NPART> (default off): paged_kv_step.cpp with every query row served by NPART cores instead of one
// (core id = row * NPART + part). The single-core kernel is RISC-bound (software bf16 -> fp8 conversion of the
// 512-element ring row + a 640-entry index build, 29.5 us per row at 8k); here each part
//   * converts and writes 1/NPART of the ring row (chunks [part * 16 / NPART, (part + 1) * 16 / NPART) of the 16 x
//   32-element chunks, i.e. a 512 / NPART byte slice of the fp8 pool row),
//   * the same for the compressed latent row (HAS_LAT),
//   * builds a contiguous aligned slice [lo, hi) of the TOPK index row from a closed form: o < nr: ring row of the
//   window, else the entry o - nr of the selection translated through the page table, else the
//     0xFFFFFFFF sentinel. This equals the compaction loop of the single-core kernel whenever no selected entry is
//     skipped in the middle (the selection is sorted valid entries followed by a sentinel tail, the precondition of
//     sparse_sdpa itself); bit-identical rows are checked by tests/test_fusedec_kvstep.py.
// Compile-time args as paged_kv_step.cpp plus NPART at index 15 (accessors start at 16). Pool rows are written in
// slices; the fp8 pool is the supported split format (a bf16 pool uses the same slicing without conversion).
//
// KVS_QKH (DSV41_QKH_KVFUSE, tt/paged_ops.qkh_kv_step): this kernel runs in the qk_heads program (tt/attn_pre.qk_heads,
// attn_kernels/qkh_*.cpp) on cores of its own or next to a qk_heads copy core. kv is then q_rot (KV_MODE 0, written by
// the same program) and one more accessor (after out) is the normed kv [1,1,T,512] that qk_heads copies into q_rot
// row 0: the chunks c < 14 (copied bits) are read from it at the start, the chunks 14 and 15 (RoPE'd by the qk_heads
// rope cores) from q_rot once both rope cores of the row have written their tiles and incremented semaphore 0 (the
// last part only). The index build and the latent write run first, the ring write last; same values in every write.
//
// KVS_S2 (with KVS_QKH; DSV41_KF_ATTN_QKS, tt/kf_attn_qks.py): the sparse SDPA (sdpa2_kernels/s2_reader.cpp, S2_QKS)
// runs in the same program on other cores (row-major layout of width KVS_S2_W from core (0, 0), KVS_S2_G cores per row)
// and reads what this kernel writes. Once its index slice has landed, each core counts it on the row's SDPA cores
// (semaphore KVS_S2_SEM_IDX); once all its writes have landed, it counts at the hub (KV core KVS_S2_HUB, semaphore
// KVS_S2_SEM_HUB), which waits for the other KVS_S2_NKV - 1 cores and then sets every SDPA core's KVS_S2_SEM_POOL (one
// multicast per rectangle of the layout; common args 9.. = hub x, y, rectangle count, then x0, y0, x1, y1, cores per
// rectangle).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#ifdef KVS_S2
#include "internal/firmware_common.h"
#endif

// KVS_FAST: the scratch rows are plain (not volatile) pointers, so the copy / convert / index loops keep values in
// registers; KVS_SYNC is a compiler barrier after every NoC read barrier and before every NoC write of that data.
#ifdef KVS_FAST
#define KVS_V
#define KVS_SYNC() asm volatile("" ::: "memory")
#else
#define KVS_V volatile
#define KVS_SYNC()
#endif

static inline uint32_t bf16_to_e4m3(uint32_t b) {
    const uint32_t sign = (b >> 8) & 0x80;
    const uint32_t e = (b >> 7) & 0xFF, m = b & 0x7F;
    if (e == 0xFF) {
        return sign | ((m != 0) ? 0x7F : 0x7E);
    }
    if (e == 0) {
        return sign;
    }
    const int32_t ef = (int32_t)e - 127 + 7;
    if (ef >= 1) {
        const uint32_t mant = m >> 4, rem = m & 0xF;
        uint32_t v = ((uint32_t)ef << 3) | mant;
        if (rem > 8 || (rem == 8 && (mant & 1))) {
            v += 1;
        }
        return sign | (v > 0x7E ? 0x7E : v);
    }
    const int32_t sh = 125 - (int32_t)e;
    if (sh > 9) {
        return sign;
    }
    const uint32_t M = 128 | m;
    uint32_t v = M >> sh;
    const uint32_t rem = M & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (v & 1))) {
        v += 1;
    }
    return sign | v;
}

#ifdef KVS_FAST
// bf16 exponents 121..254 (e4m3 normals and the saturating range) round to nearest even with one add over the 4
// dropped mantissa bits; zeros, subnormals, inf / nan take the general path. Equal to bf16_to_e4m3 on all 65536 inputs.
static inline uint32_t bf16_to_e4m3_fast(uint32_t b) {
    const uint32_t e = (b >> 7) & 0xFF;
    if (__builtin_expect(e - 121u < 134u, 1)) {
        const uint32_t x = ((e - 120u) << 7) | (b & 0x7F);
        const uint32_t v = (x + 7u + ((x >> 4) & 1u)) >> 4;
        return ((b >> 8) & 0x80) | (v > 0x7E ? 0x7Eu : v);
    }
    return bf16_to_e4m3(b);
}
#define KVS_E4M3 bf16_to_e4m3_fast
#else
#define KVS_E4M3 bf16_to_e4m3
#endif

// dest words [i0, i1) of the fp8 row (4 e4m3 bytes per word) from source words [2 * i0, 2 * i1) of the bf16 row, in
// place (disjoint regions for i0 > 0, ascending for i0 = 0)
template <typename WP>
static inline void part_to_fp8(WP w, uint32_t i0, uint32_t i1) {
    for (uint32_t i = i0; i < i1; ++i) {
        const uint32_t a = w[2 * i], b = w[2 * i + 1];
        w[i] =
            KVS_E4M3(a & 0xFFFF) | (KVS_E4M3(a >> 16) << 8) | (KVS_E4M3(b & 0xFFFF) << 16) | (KVS_E4M3(b >> 16) << 24);
    }
}

void kernel_main() {
    constexpr uint32_t ROWS = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t RING = get_compile_time_arg_val(2);
    constexpr uint32_t WIN = get_compile_time_arg_val(3);
    constexpr uint32_t RATIO = get_compile_time_arg_val(4);
    constexpr uint32_t SRC_OFF = get_compile_time_arg_val(5);
    constexpr uint32_t PAGE_TOK = get_compile_time_arg_val(6);
    constexpr uint32_t PAGE_ROWS = get_compile_time_arg_val(7);
    constexpr uint32_t TOPK = get_compile_time_arg_val(8);
    constexpr uint32_t MAXP = get_compile_time_arg_val(9);
    constexpr uint32_t HAS_LAT = get_compile_time_arg_val(10);
    constexpr uint32_t KV_MODE = get_compile_time_arg_val(11);
    constexpr uint32_t WRITE_KV = get_compile_time_arg_val(12);
    constexpr uint32_t cb_id = get_compile_time_arg_val(13);
    constexpr uint32_t POOL_FP8 = get_compile_time_arg_val(14);
    constexpr uint32_t NPART = get_compile_time_arg_val(15);
    constexpr uint32_t ROW_B = POOL_FP8 ? 512 : 1024;
    constexpr auto kv_args = TensorAccessorArgs<16>();
    constexpr auto lat_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<lat_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto pool_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
#ifdef KVS_QKH
    constexpr auto kvn_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROPE_C = 14;  // first chunk the qk_heads rope cores write (dims 448..511)
#endif

    constexpr uint32_t NCOMP = TOPK - WIN;
    constexpr uint32_t CH = 16 / NPART;                           // 32-element chunks of the row per part
    constexpr uint32_t SLICE_B = ROW_B / NPART;                   // bytes of the pool row per part
    constexpr uint32_t SLICE_W = (POOL_FP8 ? 128 : 256) / NPART;  // destination words per part
    constexpr uint32_t OUT_PER = TOPK / NPART;                    // index entries per part (multiple of 16)
    constexpr uint32_t POS_B = ((ROWS * 4 + 63) / 64) * 64;
    constexpr uint32_t B_POS = 0, B_KV = B_POS + POS_B, B_LAT = B_KV + 16 * 1024, B_PT = B_LAT + 16 * 1024,
                       B_IDS = B_PT + ((MAXP * 4 + 63) / 64) * 64, B_ROW = B_IDS + 2048, B_ROW2 = B_ROW + 1024,
                       B_OUT = B_ROW2 + 1024;

    const uint32_t id = get_arg_val<uint32_t>(0);
    const uint32_t row = id / NPART, part = id % NPART;
    [[maybe_unused]] const uint32_t a_kv = get_common_arg_val<uint32_t>(0), a_lat = get_common_arg_val<uint32_t>(1),
                                    a_pos = get_common_arg_val<uint32_t>(2), a_pt = get_common_arg_val<uint32_t>(3),
                                    a_ids = get_common_arg_val<uint32_t>(4), a_pool = get_common_arg_val<uint32_t>(5),
                                    a_out = get_common_arg_val<uint32_t>(6),
                                    ring_base = get_common_arg_val<uint32_t>(7);

    Noc noc;
    const auto kv_acc = TensorAccessor(kv_args, a_kv, 2048);
    const auto lat_acc = TensorAccessor(lat_args, a_lat, 2048);
    const auto pos_acc = TensorAccessor(pos_args, a_pos, ROWS * 4);
    const auto pt_acc = TensorAccessor(pt_args, a_pt, MAXP * 4);
    const auto ids_acc = TensorAccessor(ids_args, a_ids, 2048);
    const auto pool_acc = TensorAccessor(pool_args, a_pool, ROW_B);
    const auto out_acc = TensorAccessor(out_args, a_out, TOPK * 4);
#ifdef KVS_QKH
    const auto kvn_acc = TensorAccessor(kvn_args, get_common_arg_val<uint32_t>(8), 2048);
#endif
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr int32_t* posb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(base + B_POS);
    [[maybe_unused]] KVS_V tt_l1_ptr uint32_t* kvb = reinterpret_cast<KVS_V tt_l1_ptr uint32_t*>(base + B_KV);
    [[maybe_unused]] KVS_V tt_l1_ptr uint32_t* latb = reinterpret_cast<KVS_V tt_l1_ptr uint32_t*>(base + B_LAT);
    [[maybe_unused]] KVS_V tt_l1_ptr int32_t* ptb = reinterpret_cast<KVS_V tt_l1_ptr int32_t*>(base + B_PT);
    [[maybe_unused]] KVS_V tt_l1_ptr uint32_t* idsb = reinterpret_cast<KVS_V tt_l1_ptr uint32_t*>(base + B_IDS);
    [[maybe_unused]] KVS_V tt_l1_ptr uint32_t* rowb = reinterpret_cast<KVS_V tt_l1_ptr uint32_t*>(base + B_ROW);
    [[maybe_unused]] KVS_V tt_l1_ptr uint32_t* row2b = reinterpret_cast<KVS_V tt_l1_ptr uint32_t*>(base + B_ROW2);
    KVS_V tt_l1_ptr uint32_t* outb = reinterpret_cast<KVS_V tt_l1_ptr uint32_t*>(base + B_OUT);

    const uint32_t user = row / NQ;

    noc.async_read(pos_acc, cb, ROWS * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = B_POS});
#ifndef KVS_PT_PREFIX
    if constexpr (RATIO > 0) {
        noc.async_read(pt_acc, cb, MAXP * 4, {.page_id = user, .offset_bytes = 0}, {.offset_bytes = B_PT});
    }
#endif
    [[maybe_unused]] const uint32_t kv_r = (KV_MODE == 0) ? 0 : (row % 32);
    [[maybe_unused]] const uint32_t kv_page0 = (KV_MODE == 0) ? row * 16 : (row / 32) * 16;
    [[maybe_unused]] const uint32_t kv_off = (kv_r >= 16) ? 1024 : 0;
    if constexpr (WRITE_KV) {
        for (uint32_t c = part * CH; c < (part + 1) * CH; ++c) {
#ifdef KVS_QKH
            // the bits qk_heads copies into q_rot row 0, read from its source kvn ([1,1,T,512]: tile row row / 32)
            if (c < ROPE_C) {
                noc.async_read(
                    kvn_acc,
                    cb,
                    1024,
                    {.page_id = (row / 32) * 16 + c, .offset_bytes = ((row % 32) >= 16) ? 1024u : 0u},
                    {.offset_bytes = B_KV + c * 1024});
            }
#else
            noc.async_read(
                kv_acc, cb, 1024, {.page_id = kv_page0 + c, .offset_bytes = kv_off}, {.offset_bytes = B_KV + c * 1024});
#endif
        }
    }
    [[maybe_unused]] const uint32_t lat_r = row % 32;
    if constexpr (HAS_LAT) {
        const uint32_t lat_off = (lat_r >= 16) ? 1024 : 0;
        for (uint32_t c = part * CH; c < (part + 1) * CH; ++c) {
            noc.async_read(
                lat_acc,
                cb,
                1024,
                {.page_id = (row / 32) * 16 + c, .offset_bytes = lat_off},
                {.offset_bytes = B_LAT + c * 1024});
        }
    }
    constexpr bool NEED_IDS = RATIO > 0;
    // ids row (only read when the selection is the indexer's: N > NCOMP, decided after pos is known)
    noc.async_read_barrier();
    KVS_SYNC();

    const int32_t pos = posb[row];
    const bool active = pos >= 0;
    const uint32_t p = active ? (uint32_t)pos : 0;
    const uint32_t pos_u = p;
    const uint32_t ring_user = ring_base + user * RING;

    uint32_t N = 0;
    if constexpr (NEED_IDS) {
        N = (p + 1) / RATIO;
        if (N > NCOMP) {
            noc.async_read(ids_acc, cb, 2048, {.page_id = row, .offset_bytes = 0}, {.offset_bytes = B_IDS});
        }
    }
#ifdef KVS_PT_PREFIX
    // The full table row is 32 KiB at a 1M max context and all cores of a user read it from one DRAM bank. Every page
    // this row translates holds a token <= p, so a short prefix [0, p / PAGE_TOK] is read whole; past KVS_PT_SMALL_B
    // bytes each core reads only the pages of its own entries [c0, c1) of the compressed list (one span, ids ascending
    // after ids_sort) and the latent row's page. Same lookups either way, so the output is unchanged.
    constexpr uint32_t KVS_PT_SMALL_B = 1024;
    [[maybe_unused]] const uint32_t nr_e = (p + 1 < WIN) ? (p + 1) : WIN;
    [[maybe_unused]] const uint32_t lo_e = part * OUT_PER, hi_e = lo_e + OUT_PER;
    [[maybe_unused]] const uint32_t cnt_e = (N > NCOMP) ? NCOMP : N;
    [[maybe_unused]] const uint32_t c0 = lo_e > nr_e ? lo_e - nr_e : 0;
    [[maybe_unused]] const uint32_t c1 = hi_e > nr_e ? ((hi_e - nr_e) < cnt_e ? (hi_e - nr_e) : cnt_e) : 0;
    [[maybe_unused]] const bool pt_small = (p / PAGE_TOK + 1) * 4 <= KVS_PT_SMALL_B;
    [[maybe_unused]] auto pt_read = [&](uint32_t pg_lo, uint32_t pg_hi) {
        const uint32_t b0 = (pg_lo * 4) & ~63u;
        uint32_t b1 = ((pg_hi + 1) * 4 + 63) & ~63u;
        if (b1 > MAXP * 4) {
            b1 = MAXP * 4;
        }
        noc.async_read(pt_acc, cb, b1 - b0, {.page_id = user, .offset_bytes = b0}, {.offset_bytes = B_PT + b0});
    };
    if constexpr (RATIO > 0) {
        if (pt_small) {
            pt_read(0, p / PAGE_TOK);
        } else {
            if constexpr (HAS_LAT) {
                if (active && ((p + 1) % RATIO == 0)) {
                    const uint32_t g = ((p / RATIO) * RATIO) / PAGE_TOK;
                    pt_read(g, g);
                }
            }
            if (c1 > c0 && N <= NCOMP) {
                pt_read((c0 * RATIO) / PAGE_TOK, ((c1 - 1) * RATIO) / PAGE_TOK);
            }
        }
    }
#endif

    // ---- 1. slice of the ring row (KVS_QKH: after the index row, see the end)
#ifndef KVS_QKH
    if constexpr (WRITE_KV) {
        if (active) {
            const uint32_t rr = kv_r & 15;
            for (uint32_t c = part * CH; c < (part + 1) * CH; ++c) {
                for (uint32_t w = 0; w < 8; ++w) {
                    rowb[c * 16 + w] = kvb[c * 256 + rr * 8 + w];
                    rowb[c * 16 + 8 + w] = kvb[c * 256 + 128 + rr * 8 + w];
                }
            }
            if constexpr (POOL_FP8) {
                part_to_fp8(rowb, part * SLICE_W, (part + 1) * SLICE_W);
            }
            KVS_SYNC();
            noc.async_write(
                cb,
                pool_acc,
                SLICE_B,
                {.offset_bytes = B_ROW + part * SLICE_B},
                {.page_id = ring_user + (p % RING), .offset_bytes = part * SLICE_B});
        }
    }
#endif
#ifdef KVS_PT_PREFIX
    if constexpr (RATIO > 0) {
        if (!pt_small && c1 > c0 && N > NCOMP) {
            noc.async_read_barrier();  // the ids row: the span of this core's entries
            KVS_SYNC();
            uint32_t e_lo = 0xFFFFFFFFu, e_hi = 0;
            for (uint32_t i = c0; i < c1; ++i) {
                const uint32_t e = idsb[i];
                if (e < N) {
                    e_lo = e < e_lo ? e : e_lo;
                    e_hi = e > e_hi ? e : e_hi;
                }
            }
            if (e_lo <= e_hi) {
                pt_read((e_lo * RATIO) / PAGE_TOK, (e_hi * RATIO) / PAGE_TOK);
            }
        }
        noc.async_read_barrier();
        KVS_SYNC();
    }
#endif
    // ---- 2. slice of the compressed latent row (the group-completing position only)
#ifdef KVS_S2
    [[maybe_unused]] int32_t lat_dst = -1;  // pool page of the latent slice written below (read back before the count)
#endif
    if constexpr (HAS_LAT) {
        if (active && ((pos_u + 1) % RATIO == 0)) {
            const uint32_t rr = lat_r & 15;
            for (uint32_t c = part * CH; c < (part + 1) * CH; ++c) {
                for (uint32_t w = 0; w < 8; ++w) {
                    row2b[c * 16 + w] = latb[c * 256 + rr * 8 + w];
                    row2b[c * 16 + 8 + w] = latb[c * 256 + 128 + rr * 8 + w];
                }
            }
            const uint32_t j = p / RATIO;
            const uint32_t tok = j * RATIO;
            const int32_t page = ptb[tok / PAGE_TOK];
            if (page >= 0) {
                const uint32_t dst = (uint32_t)page * PAGE_ROWS + SRC_OFF + (tok % PAGE_TOK) / RATIO;
#ifdef KVS_S2
                lat_dst = (int32_t)dst;
#endif
                if constexpr (POOL_FP8) {
                    part_to_fp8(row2b, part * SLICE_W, (part + 1) * SLICE_W);
                }
                KVS_SYNC();
                noc.async_write(
                    cb,
                    pool_acc,
                    SLICE_B,
                    {.offset_bytes = B_ROW2 + part * SLICE_B},
                    {.page_id = dst, .offset_bytes = part * SLICE_B});
            }
        }
    }

    // ---- 3. this part's slice of the index row
    if constexpr (NEED_IDS) {
        if (N > NCOMP) {
            noc.async_read_barrier();
            KVS_SYNC();
        }
    }
    const uint32_t nr = (p + 1 < WIN) ? (p + 1) : WIN;
    const uint32_t lo = part * OUT_PER, hi = lo + OUT_PER;
    uint32_t cnt = 0;
    if constexpr (NEED_IDS) {
        cnt = (N > NCOMP) ? NCOMP : N;
    }
    for (uint32_t o = lo; o < hi; ++o) {
        uint32_t v = 0xFFFFFFFFu;
        if (o < nr) {
            const uint32_t q = p - (nr - 1) + o;
            v = ring_user + (q % RING);
        } else if constexpr (NEED_IDS) {
            const uint32_t i = o - nr;
            if (i < cnt) {
                const uint32_t e = (N > NCOMP) ? idsb[i] : i;
                if (e < N) {
                    const uint32_t tok = e * RATIO;
                    const int32_t page = ptb[tok / PAGE_TOK];
                    if (page >= 0) {
                        v = (uint32_t)page * PAGE_ROWS + SRC_OFF + (tok % PAGE_TOK) / RATIO;
                    }
                }
            }
        }
        outb[o] = v;
    }
    KVS_SYNC();
    noc.async_write(
        cb, out_acc, OUT_PER * 4, {.offset_bytes = B_OUT + lo * 4}, {.page_id = row, .offset_bytes = lo * 4});
#ifdef KVS_S2
    noc.async_write_barrier();
    // The SDPA cores read this slice over the other NoC right after the count below, and a write barrier alone (acks
    // received) does not make the DRAM write visible to them: they can still read the previous call's entries, and
    // cores of one query row that disagree on the key count deadlock in the merge. A read-back on this NoC returns
    // only once the written bytes are in the bank. Same bytes into the same L1 (outb is not read again).
    noc.async_read(
        out_acc, cb, OUT_PER * 4, {.page_id = row, .offset_bytes = lo * 4}, {.offset_bytes = B_OUT + lo * 4});
    noc.async_read_barrier();
    for (uint32_t g = 0; g < KVS_S2_G; ++g) {
        const uint32_t j = row * KVS_S2_G + g;
        const coord_t c = get_virtual_coord_from_worker_logical_coord(j % KVS_S2_W, j / KVS_S2_W);
        noc_semaphore_inc(get_noc_addr(c.x, c.y, get_semaphore(KVS_S2_SEM_IDX)), 1);
    }
#endif
#ifdef KVS_QKH
    // ---- 1. (deferred) slice of the ring row; the rope chunks come from q_rot once both rope cores of the row
    // are done
    if constexpr (WRITE_KV) {
        if ((part + 1) * CH > ROPE_C) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 2);
            if (active) {
                for (uint32_t c = (part * CH > ROPE_C ? part * CH : ROPE_C); c < (part + 1) * CH; ++c) {
                    noc.async_read(
                        kv_acc,
                        cb,
                        1024,
                        {.page_id = row * 16 + c, .offset_bytes = 0},
                        {.offset_bytes = B_KV + c * 1024});
                }
                noc.async_read_barrier();
                KVS_SYNC();
            }
        }
        if (active) {
            for (uint32_t c = part * CH; c < (part + 1) * CH; ++c) {
                const uint32_t rr = c < ROPE_C ? (row % 32) & 15 : 0;  // kvn row (row % 32) / q_rot row 0
                for (uint32_t w = 0; w < 8; ++w) {
                    rowb[c * 16 + w] = kvb[c * 256 + rr * 8 + w];
                    rowb[c * 16 + 8 + w] = kvb[c * 256 + 128 + rr * 8 + w];
                }
            }
            if constexpr (POOL_FP8) {
                part_to_fp8(rowb, part * SLICE_W, (part + 1) * SLICE_W);
            }
            KVS_SYNC();
            noc.async_write(
                cb,
                pool_acc,
                SLICE_B,
                {.offset_bytes = B_ROW + part * SLICE_B},
                {.page_id = ring_user + (p % RING), .offset_bytes = part * SLICE_B});
        }
    }
#endif
    noc.async_write_barrier();
#ifdef KVS_S2
    // the pool slices of this core, read back before they are counted at the hub (see the index slice above)
    if constexpr (WRITE_KV) {
        if (active) {
            noc.async_read(
                pool_acc,
                cb,
                SLICE_B,
                {.page_id = ring_user + (p % RING), .offset_bytes = part * SLICE_B},
                {.offset_bytes = B_ROW + part * SLICE_B});
        }
    }
    if constexpr (HAS_LAT) {
        if (lat_dst >= 0) {
            noc.async_read(
                pool_acc,
                cb,
                SLICE_B,
                {.page_id = (uint32_t)lat_dst, .offset_bytes = part * SLICE_B},
                {.offset_bytes = B_ROW2 + part * SLICE_B});
        }
    }
    noc.async_read_barrier();
    if (id == KVS_S2_HUB) {
        noc_semaphore_wait(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KVS_S2_SEM_HUB)), KVS_S2_NKV - 1);
        const uint32_t nrect = get_common_arg_val<uint32_t>(11);
        for (uint32_t r = 0; r < nrect; ++r) {
            const uint32_t x0 = get_common_arg_val<uint32_t>(12 + 5 * r), y0 = get_common_arg_val<uint32_t>(13 + 5 * r);
            const uint32_t x1 = get_common_arg_val<uint32_t>(14 + 5 * r), y1 = get_common_arg_val<uint32_t>(15 + 5 * r);
            const uint32_t sem = get_semaphore(KVS_S2_SEM_POOL);
            const uint64_t dst = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, sem)
                                                : get_noc_multicast_addr(x1, y1, x0, y0, sem);
            noc_semaphore_set_multicast(get_semaphore(KVS_S2_SEM_ONE), dst, get_common_arg_val<uint32_t>(16 + 5 * r));
        }
        noc_async_write_barrier();
    } else {
        noc_semaphore_inc(
            get_noc_addr(
                get_common_arg_val<uint32_t>(9), get_common_arg_val<uint32_t>(10), get_semaphore(KVS_S2_SEM_HUB)),
            1);
        noc_async_atomic_barrier();
    }
#endif
}
