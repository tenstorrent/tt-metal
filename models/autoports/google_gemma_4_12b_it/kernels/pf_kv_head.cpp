// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Traced prefill (tt/prefill_trace.py): before the paged fill of a segment's new K or V, the rows of its first tiles
// that sit below the segment's real start take their cached values, so the fill leaves those cache rows unchanged
// (the rows Gemma4Prefill._restore_fill restores after an eager fill). The start comes from a device tensor, so one
// program (and one trace) serves every start.
//
// src: K or V [1, NKV, PT * 32, HT * 32], tile layout, the cache dtype; the segment starts at tile row OFF; patched in
// place. PT and OFF are common runtime args, so one program serves every pass length and segment offset (an eager
// prefill uses it too: its old restore sliced the cache at each block id, a new program per block).
// cache: the 32-token cache view [blocks, NKV, 32, HT * 32]; segment tile row j is block table[j].
// params: int32 [1, 8], params[0] = keep = start - c0: row r of tile row j is kept from the cache when 32 j + r < keep.
// Each core owns units (h, j); a unit is the HT tiles of KV head h, tile row j. Units with no kept row return at once.
//
// Tile byte layouts. bf16: four 16 x 16 faces (top-left, top-right, bottom-left, bottom-right), a face row is 32
// contiguous bytes. bfloat8_b: 64 exponent bytes (one per face row, face-major), then the four faces of one-byte
// mantissas (a face row is 16 bytes). Either way row r is a few contiguous byte runs, so a row copy is exact.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB = get_named_compile_time_arg_val("tile_bytes");
constexpr uint32_t BFP8 = get_named_compile_time_arg_val("bfp8");
constexpr uint32_t NKV = get_named_compile_time_arg_val("nkv");
constexpr uint32_t HT = get_named_compile_time_arg_val("ht");
constexpr uint32_t TABLE_RD = get_named_compile_time_arg_val("table_rd");  // table bytes read (64-byte multiple)
constexpr uint32_t TB_AL = (TB + 63) & ~63u;

static inline void copy_bytes(uint32_t dst, uint32_t src, uint32_t n) {
    volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    volatile tt_l1_ptr uint8_t* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    for (uint32_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
}

static inline void copy_words(uint32_t dst, uint32_t src, uint32_t n_bytes) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < n_bytes / 4; ++i) {
        d[i] = s[i];
    }
}

// rows 0..k-1 of tile `c` replace those of tile `s` (both in L1)
static inline void keep_rows(uint32_t s, uint32_t c, uint32_t k) {
    const uint32_t k1 = k < 16 ? k : 16;
    const uint32_t k2 = k > 16 ? k - 16 : 0;
    if constexpr (BFP8) {
        copy_bytes(s + 0, c + 0, k1);
        copy_bytes(s + 16, c + 16, k1);
        copy_words(s + 64, c + 64, k1 * 16);
        copy_words(s + 64 + 256, c + 64 + 256, k1 * 16);
        if (k2) {
            copy_bytes(s + 32, c + 32, k2);
            copy_bytes(s + 48, c + 48, k2);
            copy_words(s + 64 + 512, c + 64 + 512, k2 * 16);
            copy_words(s + 64 + 768, c + 64 + 768, k2 * 16);
        }
    } else {
        copy_words(s + 0, c + 0, k1 * 32);
        copy_words(s + 512, c + 512, k1 * 32);
        if (k2) {
            copy_words(s + 1024, c + 1024, k2 * 32);
            copy_words(s + 1536, c + 1536, k2 * 32);
        }
    }
}

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t table_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t params_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t PT = get_common_arg_val<uint32_t>(4);   // tile rows of src
    const uint32_t OFF = get_common_arg_val<uint32_t>(5);  // the segment's first tile row in src
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    if (n_units == 0) {
        return;
    }
    // CB 0 is plain L1 scratch: params (64 B) | table (TABLE_RD) | src tile | cache tile
    const uint32_t prm = get_write_ptr(0);
    const uint32_t tbl = prm + 64;
    const uint32_t bs = tbl + TABLE_RD;
    const uint32_t bc = bs + TB_AL;
    InterleavedAddrGen<true> pg{.bank_base_address = params_addr, .page_size = 64};
    noc_async_read(pg.get_noc_addr(0), prm, 64);
    noc_async_read_barrier();
    const int32_t keep = reinterpret_cast<volatile tt_l1_ptr int32_t*>(prm)[0];
    if (keep <= 0) {
        return;
    }
    InterleavedAddrGen<true> tg{.bank_base_address = table_addr, .page_size = TABLE_RD};
    noc_async_read(tg.get_noc_addr(0), tbl, TABLE_RD);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* table = reinterpret_cast<volatile tt_l1_ptr int32_t*>(tbl);
    InterleavedAddrGen<true> sg{.bank_base_address = src_addr, .page_size = TB};
    InterleavedAddrGen<true> cg{.bank_base_address = cache_addr, .page_size = TB};
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t hj = get_arg_val<uint32_t>(1 + u);
        const uint32_t h = hj >> 16;
        const uint32_t j = hj & 0xFFFF;
        int32_t k = keep - static_cast<int32_t>(32 * j);
        if (k <= 0) {
            continue;
        }
        if (k > 32) {
            k = 32;
        }
        const uint32_t block = static_cast<uint32_t>(table[j]);
        for (uint32_t dt = 0; dt < HT; ++dt) {
            const uint32_t sp = (h * PT + OFF + j) * HT + dt;
            const uint32_t cp = (block * NKV + h) * HT + dt;
            noc_async_read(cg.get_noc_addr(cp), bc, TB);
            if (k < 32) {
                noc_async_read(sg.get_noc_addr(sp), bs, TB);
            }
            noc_async_read_barrier();
            uint32_t out = bc;
            if (k < 32) {
                keep_rows(bs, bc, static_cast<uint32_t>(k));
                out = bs;
            }
            noc_async_write(out, sg.get_noc_addr(sp), TB);
            noc_async_write_barrier();
        }
    }
}
