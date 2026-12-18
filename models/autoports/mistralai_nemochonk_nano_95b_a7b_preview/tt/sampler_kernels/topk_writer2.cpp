// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK), writer + merge (BRISC), version 2 (NEMOCHONK_SAMPLER_TOPK_WRITER=2).
// Same contract, outputs and exactness argument as topk_writer.cpp (see there); faster merge (job prof3 zones of
// version 1: stage 19 us, group select 49 us, top-32 of 1024 values 54 us, all serial RISC loops on 16-bit volatile
// loads):
//   stage   keys of each 8-tile group as soon as the compute pushes it (overlaps the FPU), plain loads after the CB
//           wait (it invalidates Blackhole's L1 cache; a compiler barrier keeps the loads after it)
//   select  the 2048 group keys of the row read as 32-bit pairs, a pair below the current 32nd best skipped with one
//           compare; one packed array (key << 16 | 0xFFFF - tile: equal keys keep the lower tile, as version 1)
//   top-32  T = key of the 32nd best group maximum. Every top-32 value is >= T (version 1's argument), so only the
//           values with key >= T are inserted (packed key << 16 | 0xFFFF - index); the 1024 values read as 32-bit
//           pairs from the two contiguous 32 B runs of each group's row
// Common args: n, G, logits address, out values address, out indices address. Per-core args: core index, then the
// NoC x, y of the merge cores of rows 0..31.
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t A = 64, TILE = 2048, K = 32;
constexpr uint32_t CB_OUT = 2, CB_STAGE = 3, CB_LAND = 4, CB_MSCR = 5;

FORCE_INLINE uint32_t key(uint32_t b) {
    if ((b & 0x7FFFu) == 0) {
        return 0x8000u;
    }
    return (b & 0x8000u) ? (0xFFFFu - b) : (b | 0x8000u);
}
// inverse of key (zero -> +0)
FORCE_INLINE uint32_t unkey(uint32_t k) {
    if (k == 0x8000u) {
        return 0;
    }
    return (k & 0x8000u) ? (k & 0x7FFFu) : (0xFFFFu - k);
}
FORCE_INLINE uint32_t elem_off(uint32_t r, uint32_t c) {  // bf16 / uint16 tile
    return ((((r >> 4) * 2 + (c >> 4)) * 256) + (r & 15) * 16 + (c & 15)) * 2;
}
FORCE_INLINE void barrier() { asm volatile("fence" ::: "memory"); }

// sorted descending insert of a packed value into best[0..cnt) (capacity K)
FORCE_INLINE void insert(uint32_t* best, uint32_t& cnt, uint32_t v) {
    if (cnt == K && v <= best[K - 1]) {
        return;
    }
    uint32_t i = cnt < K ? cnt++ : K - 1;
    while (i > 0 && best[i - 1] < v) {
        best[i] = best[i - 1];
        --i;
    }
    best[i] = v;
}
}  // namespace

void kernel_main() {
    const uint32_t n = get_common_arg_val<uint32_t>(0);
    const uint32_t G = get_common_arg_val<uint32_t>(1);
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_i_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(0);

    // ---- group maxima -> keys, staged per row: stage[r * n + j], as the compute pushes groups of 8 tiles
    const uint32_t land = get_write_ptr(CB_LAND);
    const uint32_t stage_addr = get_write_ptr(CB_STAGE);
    {
        DeviceZoneScopedN("TK-STAGE");
        uint16_t* stage = reinterpret_cast<uint16_t*>(stage_addr);
        for (uint32_t b = 0; b < n; b += 8) {
            cb_wait_front(CB_OUT, 8);
            barrier();
            const uint32_t outs = get_read_ptr(CB_OUT);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint16_t* t = reinterpret_cast<const uint16_t*>(outs + j * TILE);
                uint16_t* s = stage + b + j;
                for (uint32_t r = 0; r < 16; ++r) {  // column 0: face 0 rows 0..15, face 2 rows 16..31
                    s[r * n] = uint16_t(key(t[r * 16]));
                    s[(r + 16) * n] = uint16_t(key(t[512 + r * 16]));
                }
            }
            barrier();
            cb_pop_front(CB_OUT, 8);
        }
        barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t x = get_arg_val<uint32_t>(1 + 2 * r), y = get_arg_val<uint32_t>(2 + 2 * r);
            noc_async_write(stage_addr + r * n * 2, get_noc_addr(x, y, land + me * n * 2), n * 2);
        }
        noc_async_write_barrier();
    }
    const uint32_t sem = get_semaphore(0);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t x = get_arg_val<uint32_t>(1 + 2 * r), y = get_arg_val<uint32_t>(2 + 2 * r);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    }
    if (me >= 32) {
        noc_async_atomic_barrier();
        return;
    }

    // ---- merge: row r = me
    const uint32_t r = me;
    volatile tt_l1_ptr uint32_t* semp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    {
        DeviceZoneScopedN("TK-WAITS");
        noc_semaphore_wait_min(semp, G);
    }
    barrier();
    const uint32_t total = G * n;  // even
    uint32_t best[K];              // key << 16 | 0xFFFF - tile, descending
    uint32_t cnt = 0;
    {
        DeviceZoneScopedN("TK-SEL");
        const uint32_t* kw = reinterpret_cast<const uint32_t*>(land);
        uint32_t thr_key = 0;  // key of the current 32nd best (valid once cnt == K)
        for (uint32_t q = 0; q < total / 2; ++q) {
            const uint32_t w = kw[q];
            const uint32_t k0 = w & 0xFFFFu, k1 = w >> 16;
            if (cnt == K && k0 < thr_key && k1 < thr_key) {
                continue;
            }
            insert(best, cnt, (k0 << 16) | (0xFFFFu - 2 * q));
            insert(best, cnt, (k1 << 16) | (0xFFFFu - (2 * q + 1)));
            if (cnt == K) {
                thr_key = best[K - 1] >> 16;
            }
        }
    }

    // the 32 groups' row r from DRAM: two 64 B chunks per group
    const uint32_t scr = get_write_ptr(CB_MSCR);
    const InterleavedAddrGen<true> lg = {.bank_base_address = logits_addr, .page_size = TILE};
    uint32_t tile[K];
    {
        DeviceZoneScopedN("TK-GRD");
        for (uint32_t q = 0; q < K; ++q) {
            tile[q] = 0xFFFFu - (best[q] & 0xFFFFu);
            for (uint32_t h = 0; h < 2; ++h) {
                noc_async_read(lg.get_noc_addr(tile[q], elem_off(r, 16 * h) & ~(A - 1)), scr + (q * 2 + h) * A, A);
            }
        }
        noc_async_read_barrier();
    }
    barrier();

    // top-32 of the values with key >= T (key << 16 | 0xFFFF - shard index)
    const uint32_t T = best[K - 1] >> 16;
    uint32_t top[K];
    uint32_t tc = 0;
    {
        DeviceZoneScopedN("TK-TOP");
        const uint32_t ro = elem_off(r, 0) & (A - 1);  // the row's 32 B run inside each 64 B chunk
        for (uint32_t q = 0; q < K; ++q) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t* run = reinterpret_cast<const uint32_t*>(scr + (q * 2 + h) * A + ro);
                const uint32_t base = tile[q] * 32 + 16 * h;
                for (uint32_t e = 0; e < 8; ++e) {
                    const uint32_t w = run[e];
                    const uint32_t k0 = key(w & 0xFFFFu), k1 = key(w >> 16);
                    if (k0 >= T) {
                        insert(top, tc, (k0 << 16) | (0xFFFFu - (base + 2 * e)));
                    }
                    if (k1 >= T) {
                        insert(top, tc, (k1 << 16) | (0xFFFFu - (base + 2 * e + 1)));
                    }
                }
            }
        }
    }

    // row r of the outputs: rank c at column c
    const uint32_t ov = scr + 2 * K * A;  // 2 halves x 32 B values, then 2 halves x 32 B indices
    volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ov);
    for (uint32_t c = 0; c < K; ++c) {
        o[c] = uint16_t(unkey(top[c] >> 16));
        o[32 + c] = uint16_t(0xFFFFu - (top[c] & 0xFFFFu));
    }
    const InterleavedAddrGen<true> gv = {.bank_base_address = out_v_addr, .page_size = TILE};
    const InterleavedAddrGen<true> gi = {.bank_base_address = out_i_addr, .page_size = TILE};
    for (uint32_t h = 0; h < 2; ++h) {
        noc_async_write(ov + h * 32, gv.get_noc_addr(0, elem_off(r, 16 * h)), 32);
        noc_async_write(ov + 64 + h * 32, gi.get_noc_addr(0, elem_off(r, 16 * h)), 32);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *semp = 0;
}
