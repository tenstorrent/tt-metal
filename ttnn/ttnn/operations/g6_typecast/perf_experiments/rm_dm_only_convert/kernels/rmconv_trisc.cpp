// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rm_dm_only_convert, variant `trisc`: the three TRISCs used as plain RISC-V integer cores (no FPU, no SFPU, no
// unpack/pack, no pseudo-tiles, no LLK call). Each converts one third of every staged block in place with the
// 64 KiB L1 LUT (same table and in-place scheme as rmconv.cpp), synchronized with the reader / writer through
// token-stamped L1 flags (flag page address and launch token are common runtime args):
//   flags[0]           landed  (reader)      token<<16 | blocks landed
//   flags[4 + 4*t]     done_t  (TRISC t)     token<<16 | blocks converted
//   flags[16]          freed   (writer)      (read by the reader only)
// Bypassed helpers: none exist for a RISC-V integer pass over L1; this is raw by construction.

#include <cstdint>

#include "api/compute/common.h"

namespace {
FORCE_INLINE void l1_fence() { asm volatile("fence" ::: "memory"); }
// Exact integer bf16 -> uint8 (proved equal to the current op over all 65536 patterns, see rmconv.cpp).
FORCE_INLINE uint32_t cvt_int(uint32_t h) {
    const uint32_t e = (h >> 7) & 0xff;
    const uint32_t m = (h & 0x7f) | 0x80;
    uint32_t k = e - 127;
    k = k < 15 ? k : 15;
    const uint32_t mag = (m << k) >> 7;
    const uint32_t s = 0u - (h >> 15);
    return ((mag ^ s) - s) & 0xff;
}
// Window LUT (4 KiB): only exponents 127..141 give a non-zero byte; idx = (h & 0x7fff) - 0x3f80 < 1920 selects
// W[sign * 2048 + idx] (the full table's entries, host-extracted), everything else is 0.
FORCE_INLINE uint32_t cvt_win(const uint8_t* w, uint32_t h) {
    const uint32_t idx = (h & 0x7fff) - 0x3f80;
    if (idx >= 1920) {
        return 0;
    }
    return w[idx + ((h >> 15) << 11)];
}
template <uint32_t use_int>
FORCE_INLINE uint32_t cvt(const uint8_t* lut, uint32_t h) {
    if constexpr (use_int == 2) {
        return cvt_win(lut, h);
    } else if constexpr (use_int == 1) {
        return cvt_int(h);
    } else {
        return lut[h];
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t in_slot = get_compile_time_arg_val(0);
    constexpr uint32_t out_slot = get_compile_time_arg_val(1);
    constexpr uint32_t rows_per_block = get_compile_time_arg_val(2);
    constexpr uint32_t nbuf = get_compile_time_arg_val(3);
    constexpr uint32_t skip_convert = get_compile_time_arg_val(4);  // ablation only: output wrong
    constexpr uint32_t use_int = get_compile_time_arg_val(5);       // 1: integer convert, no LUT

    const uint32_t ring0 = get_common_arg_val<uint32_t>(0);
    const uint32_t lut_addr = get_common_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* flags =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(2));
    const uint32_t token = get_common_arg_val<uint32_t>(3) << 16;
    const uint32_t num_rows = get_arg_val<uint32_t>(0);

#if defined(TRISC_UNPACK)
    constexpr uint32_t t = 0;
#elif defined(TRISC_MATH)
    constexpr uint32_t t = 1;
#else
    constexpr uint32_t t = 2;
#endif
    const uint8_t* lut = reinterpret_cast<const uint8_t*>(lut_addr);
    const uint32_t nblocks = (num_rows + rows_per_block - 1) / rows_per_block;
    uint32_t stage = 0;
    for (uint32_t b = 0; b < nblocks; ++b) {
        uint32_t v;
        do {
            l1_fence();
            v = flags[0];
        } while ((v & 0xffff0000u) != token || (v & 0xffffu) < b + 1);
        const uint32_t start = b * rows_per_block;
        const uint32_t rows = (num_rows - start < rows_per_block) ? (num_rows - start) : rows_per_block;
        const uint32_t r0 = rows * t / 3;
        const uint32_t r1 = rows * (t + 1) / 3;
        uint32_t src = ring0 + stage * rows_per_block * in_slot + r0 * in_slot;
        uint32_t dst = ring0 + stage * rows_per_block * in_slot + r0 * out_slot;
        if constexpr (skip_convert == 2) {
            riscv_wait((r1 - r0) * 38);  // ablation: busy as long as the LUT convert, no L1 traffic
        }
        for (uint32_t i = r0; i < (skip_convert ? r0 : r1); ++i) {
            const uint32_t w0 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[0];
            const uint32_t w1 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[1];
            reinterpret_cast<tt_l1_ptr uint32_t*>(dst)[0] = cvt<use_int>(lut, w0 & 0xffff) |
                                                            (cvt<use_int>(lut, w0 >> 16) << 8) |
                                                            (cvt<use_int>(lut, w1 & 0xffff) << 16);
            src += in_slot;
            dst += out_slot;
        }
        l1_fence();
        flags[4 + 4 * t] = token | (b + 1);
        stage = (stage + 1 == nbuf) ? 0 : stage + 1;
    }
}
