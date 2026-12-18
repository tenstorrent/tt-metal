// SPDX-License-Identifier: Apache-2.0
// Device grammar mask (sampler_fast.GrammarMask): logits[r, 32 t + c] = -inf wherever bit c of mask word [r, t] is 0,
// in place, touching only the logits tiles that some row restricts. Same result as TTSampling._apply_grammar_bitmask
// (logits + where(bit, 0, -inf)) for every finite logit.
//
// logits: bf16 [1, 1, 32, W] TILE, DRAM interleaved (page t = tile t = tokens 32 t .. 32 t + 31 of this vocab shard).
// mask:   int32 [32, W / 32] ROW_MAJOR, DRAM interleaved (page r = row r), LSB-first, -1 = all allowed.
// One worker per (core, RISC): BRISC and NCRISC each take n consecutive tiles starting at tile t0 (per-RISC args).
// Common args: logits address, mask address, mask page bytes, n. Per-RISC args: t0, byte offset of this RISC's
// scratch (mask words, then n tiles) in CB 0.
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t ROWS = 32;
constexpr uint32_t TILE = 2048;
constexpr uint32_t NEG_INF = 0xFF80u;  // bf16 -inf
constexpr uint32_t ALL = 0xFFFFFFFFu;

// One 16-token half row (8 words of 2 bf16, little-endian: the lower column in the low half) under 16 mask bits.
FORCE_INLINE void mask_half(volatile tt_l1_ptr uint32_t* h, uint32_t bits) {
    if (bits == 0xFFFFu) {
        return;
    }
    if (bits == 0) {
        for (uint32_t i = 0; i < 8; ++i) {
            h[i] = (NEG_INF << 16) | NEG_INF;
        }
        return;
    }
    for (uint32_t i = 0; i < 8; ++i, bits >>= 2) {
        const uint32_t b = bits & 3u;
        if (b == 3u) {
            continue;
        }
        uint32_t v = h[i];
        if (!(b & 1u)) {
            v = (v & 0xFFFF0000u) | NEG_INF;
        }
        if (!(b & 2u)) {
            v = (v & 0x0000FFFFu) | (NEG_INF << 16);
        }
        h[i] = v;
    }
}
}  // namespace

void kernel_main() {
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mask_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mask_page = get_common_arg_val<uint32_t>(2);
    const uint32_t n = get_common_arg_val<uint32_t>(3);
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t words_l1 = get_write_ptr(0) + get_arg_val<uint32_t>(1);
    const uint32_t tiles_l1 = words_l1 + ROWS * n * 4;

    const InterleavedAddrGen<true> mgen = {.bank_base_address = mask_addr, .page_size = mask_page};
    const InterleavedAddrGen<true> lgen = {.bank_base_address = logits_addr, .page_size = TILE};

    // words[r * n + j] = mask word of row r for tile t0 + j
    for (uint32_t r = 0; r < ROWS; ++r) {
        noc_async_read(mgen.get_noc_addr(r, t0 * 4), words_l1 + r * n * 4, n * 4);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words_l1);

    // read the tiles some row restricts (slot j = tile t0 + j)
    uint32_t dirty = 0;  // n <= 32
    for (uint32_t j = 0; j < n; ++j) {
        uint32_t all = ALL;
        for (uint32_t r = 0; r < ROWS; ++r) {
            all &= words[r * n + j];
        }
        if (all != ALL) {
            dirty |= 1u << j;
            noc_async_read(lgen.get_noc_addr(t0 + j), tiles_l1 + j * TILE, TILE);
        }
    }
    if (dirty == 0) {
        return;
    }
    noc_async_read_barrier();

    for (uint32_t j = 0; j < n; ++j) {
        if (!(dirty & (1u << j))) {
            continue;
        }
        const uint32_t tile = tiles_l1 + j * TILE;
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t w = words[r * n + j];
            if (w == ALL) {
                continue;
            }
            // row r: columns 0..15 in face 2 (r >> 4), columns 16..31 in the next face (+512 bytes)
            const uint32_t row = tile + (r >> 4) * 1024 + (r & 15) * 32;
            mask_half(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row), w & 0xFFFFu);
            mask_half(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row + 512), w >> 16);
        }
        noc_async_write(tile, lgen.get_noc_addr(t0 + j), TILE);
    }
    noc_async_write_barrier();
}
