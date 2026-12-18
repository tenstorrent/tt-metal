// SPDX-License-Identifier: Apache-2.0
// Writes one row of a bfp8_b tile in L1 from 32 bf16 values (the decode step's new K or V row), as the stock paged
// cache update does through untilize / replace row / tilize / pack, but without touching the other 31 rows.
// bfp8_b tile: 64 exponent bytes (face f, face row rr at byte f*16 + rr), then per face 16 rows x 16 sign|mantissa
// bytes (face f row rr at 64 + f*256 + rr*16). Each 16-value face row has its own shared exponent, so the other rows
// of the tile keep their encoding. Conversion as tt-metal's convert_u32_to_bfp<Bfp8_b>: shared exponent = largest
// exponent of the 16, mantissa (hidden 1 included) shifted by the exponent difference, rounded to 7 bits to nearest
// with ties to even, saturated at 127; zero and denormal inputs encode as 0.
#pragma once
#include <stdint.h>

// row: 32 bf16 values (column order) in L1; tile: L1 address of the bfp8_b tile; r: tile row 0..31
inline void bfp8_put_row(uint32_t tile, uint32_t row, uint32_t r) {
    volatile tt_l1_ptr uint16_t* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row);
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    const uint32_t f0 = (r >> 4) * 2, rr = r & 15;
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t f = f0 + h;
        uint32_t x[16];
        uint32_t se = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            x[i] = v[h * 16 + i];
            const uint32_t e = (x[i] >> 7) & 0xFF;
            se = e > se ? e : se;
        }
        // exponent byte (word read-modify-write)
        const uint32_t eb = f * 16 + rr;
        const uint32_t sh = (eb & 3) * 8;
        t[eb >> 2] = (t[eb >> 2] & ~(0xFFu << sh)) | (se << sh);
        // 16 sign|mantissa bytes = 4 words
        const uint32_t mw = (64 + f * 256 + rr * 16) >> 2;
        for (uint32_t q = 0; q < 4; ++q) {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t xv = x[q * 4 + b];
                const uint32_t e = (xv >> 7) & 0xFF;
                uint32_t m = 0;
                if (e != 0) {
                    uint32_t mant = (1u << 23) | ((xv & 0x7F) << 16);
                    const uint32_t diff = se - e;
                    mant = diff > 31 ? 0 : (mant >> diff);
                    const uint32_t rv = mant & 0x1FFFF;
                    m = mant >> 17;
                    if (rv > 0x10000 || (rv == 0x10000 && (m & 1))) {
                        m += 1;
                    }
                    m = m > 127 ? 127 : m;
                    if (m != 0) {
                        m |= (xv >> 15) << 7;
                    }
                }
                word |= m << (8 * b);
            }
            t[mw + q] = word;
        }
    }
}

// Copies row b of a [16, 32] bfp8_b tile (src: 32 exponent bytes, face f row b at f*16 + b, then face f row b's 16
// sign|mantissa bytes at 32 + f*256 + b*16) into row r of a [32, 32] bfp8_b tile. The source is the packer's encoding
// of the same bf16 values the stock update packs, so the cache row comes out bit-identical to paged_update_cache.
inline void bfp8_copy_row(uint32_t tile, uint32_t src, uint32_t b, uint32_t r) {
    volatile tt_l1_ptr uint8_t* s8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    const uint32_t f0 = (r >> 4) * 2, rr = r & 15;
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t f = f0 + h;
        const uint32_t se = s8[h * 16 + b];
        const uint32_t eb = f * 16 + rr;
        const uint32_t sh = (eb & 3) * 8;
        t[eb >> 2] = (t[eb >> 2] & ~(0xFFu << sh)) | (se << sh);
        const uint32_t sw = (32 + h * 256 + b * 16) >> 2, dw = (64 + f * 256 + rr * 16) >> 2;
        for (uint32_t i = 0; i < 4; ++i) {
            t[dw + i] = s32[sw + i];
        }
    }
}
