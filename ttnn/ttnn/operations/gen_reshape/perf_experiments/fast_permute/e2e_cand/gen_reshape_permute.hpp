// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The permute block operation shared by every gen_reshape regime: RISC-V copies from staging into the output
// image. Two realizations share the copy primitive and the image fences below:
//  - permute_block: execute a move plan of copy entries {src L1 addr, (image offset << 8) | bytes} recorded by
//    a gather walk (tile regimes, rm bank fold);
//  - plan-free (rm linear fold, in gen_reshape_rm_mover.cpp): the copy sources are closed-form in the staged
//    stream range, so the copies run straight off the fold cursor with no plan written or read back.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"

namespace gen_reshape {

// Before the CPU writes a block's image: the previous block's writes may still source the image, and staging
// lines the RISC-V cached for an earlier block are stale after the NoC refilled them.
FORCE_INLINE void begin_image(uint8_t noc) {
    noc_async_writes_flushed(noc);
    invalidate_l1_cache();
}

// Before the NoC sends image bytes the CPU stored: CPU stores can retire before they land in L1, and the NoC
// reads the image as a separate client. `last_byte` is the last image byte written.
FORCE_INLINE void fence_image(uint32_t last_byte) {
    (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(last_byte & ~3u));
}

// Copy `words` 32-bit words L1 -> L1 with the CPU. Each batch of 4 loads issues before its 4 stores, so the loads'
// L1 latency overlaps instead of serializing load -> store per word (fast_permute bench: ~2.2x on 8-word runs).
FORCE_INLINE void copy_words(volatile tt_l1_ptr uint32_t* s, volatile tt_l1_ptr uint32_t* d, uint32_t words) {
    while (words >= 4) {
        const uint32_t a = s[0], b = s[1], c = s[2], e = s[3];
        d[0] = a;
        d[1] = b;
        d[2] = c;
        d[3] = e;
        s += 4;
        d += 4;
        words -= 4;
    }
    if (words >= 2) {
        const uint32_t a = s[0], b = s[1];
        d[0] = a;
        d[1] = b;
        s += 2;
        d += 2;
        words -= 2;
    }
    if (words) {
        d[0] = s[0];
    }
}

// Copy `bytes` from L1 `src` to L1 `dst` with the CPU. kFixedWords > 0: exactly kFixedWords 32-bit words
// (word-aligned by construction). kFixedWords == 0: 32-bit words when src, dst and length allow, else 16-bit halves
// (kElem == 2 only), batched the same way.
template <uint32_t kElem, uint32_t kFixedWords = 0>
FORCE_INLINE void copy_run(uint32_t src, uint32_t dst, uint32_t bytes) {
    if (kFixedWords > 0 || kElem == 4 || ((src | dst | bytes) & 3) == 0) {
        copy_words(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst),
            kFixedWords > 0 ? kFixedWords : bytes >> 2);
    } else {
        volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        uint32_t halves = bytes >> 1;
        while (halves >= 4) {
            const uint16_t a = s[0], b = s[1], c = s[2], e = s[3];
            d[0] = a;
            d[1] = b;
            d[2] = c;
            d[3] = e;
            s += 4;
            d += 4;
            halves -= 4;
        }
        while (halves) {
            d[0] = s[0];
            ++s;
            ++d;
            --halves;
        }
    }
}

// Execute a move plan: copies {src L1 addr, (image offset << 8) | bytes}. Each iteration loads the NEXT entry's pair
// before acting on the current one (reads one entry past the last: still the plan CB, value unused), so the list
// loads' L1 latency overlaps the copy.
//  - kFixedWords > 0 (face-row entries: 16/32/64 B, 16-B aligned at both ends): one local NoC L1->L1 write per
//    entry. The CPU only issues (no data loads/stores), so the cost is per entry, not per word: ~17 ns/entry for any
//    face-row size vs ~63 (bf16) / ~117 (fp32) ns for the word-by-word CPU copy. The issue is the internal
//    ncrisc_noc_write_with_state without the per-issue software counter update; the write counters advance once by
//    num_copies afterwards, so noc_async_write_barrier still waits for every ack (-> the image has landed before the
//    pad fill / exponent stores / store list run). Bypasses noc_async_write_one_packet_with_state: its per-issue
//    counter RMW (2 volatile L1 load+store) costs ~5 ns/entry (798 -> 616 ns on 37 bf16 entries).
//    noc_async_writes_flushed first: the previous block's writes may still source the image. No cache invalidate:
//    the CPU reads no staging bytes.
//  - kFixedWords == 0 (element runs): CPU copy_run, image fences as before.
template <uint32_t kElem, uint32_t kFixedWords>
FORCE_INLINE void permute_block(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    if constexpr (kFixedWords > 0) {
        noc_async_writes_flushed(noc);
        noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kFixedWords * 4, noc);
        uint32_t src = copies[0];
        uint32_t packed = copies[1];
        for (uint32_t i = 0; i < num_copies; ++i) {
            const uint32_t nsrc = copies[2 * i + 2];
            const uint32_t npacked = copies[2 * i + 3];
            if constexpr (noc_mode == DM_DEDICATED_NOC) {
                ncrisc_noc_write_with_state<noc_mode, false /*posted*/, false /*update_counter*/, true /*one_packet*/>(
                    noc, write_cmd_buf, src, image_base + (packed >> 8));
            } else {
                noc_async_write_one_packet_with_state(src, image_base + (packed >> 8), noc);
            }
            src = nsrc;
            packed = npacked;
        }
        if constexpr (noc_mode == DM_DEDICATED_NOC) {
            noc_nonposted_writes_num_issued[noc] += num_copies;
            noc_nonposted_writes_acked[noc] += num_copies;
        }
        noc_async_write_barrier(noc);
    } else {
        begin_image(noc);
        uint32_t last_byte = image_base;
        uint32_t src = copies[0];
        uint32_t packed = copies[1];
        for (uint32_t i = 0; i < num_copies; ++i) {
            const uint32_t nsrc = copies[2 * i + 2];
            const uint32_t npacked = copies[2 * i + 3];
            const uint32_t dst = image_base + (packed >> 8);
            const uint32_t bytes = packed & 0xFF;
            copy_run<kElem>(src, dst, bytes);
            last_byte = dst + bytes - 1;
            src = nsrc;
            packed = npacked;
        }
        fence_image(last_byte);
    }
}

// Refinement 6c: bfloat8_b element-run permute with re-quantization. Native serves a bfloat8_b reshape whose output
// face-rows gather pieces of several input face-rows as typecast -> reshape -> fill pad -> typecast, so each output
// face-row gets a new shared exponent and re-rounded mantissas. This reproduces the packer bit for bit (probed against
// native, probe_028/029): the shared exponent is the largest exponent of the row's nonzero values (tile padding is 0);
// each mantissa is the exact value scaled to that exponent, rounded half-up on the magnitude; a mantissa that rounds
// to 0 is stored as byte 0 (sign cleared). A source element (sign | 7-bit mantissa m, shared exponent es) is worth
// m * 2^(es - 133); its own exponent is es - (6 - msb(m)).
// copies: {src L1 addr, (image offset << 8) | bytes} per piece; a piece whose image offset is face-row aligned opens a
// new output face-row. ecopies: {src exponent byte addr, dst exponent byte addr} per piece (parallel to copies).
// Four packed bfloat8_b elements (sign | 7-bit mantissa; bytes not in use are 0) rescaled from their shared exponent to
// one d larger: d > 0 shifts right rounding half-up (a byte never carries into its neighbour: 127 + 64 < 256),
// d <= 0 shifts left (exact: a value's own exponent never exceeds the new shared one, so every byte stays < 128).
// A byte whose mantissa becomes 0 is 0 (sign cleared).
FORCE_INLINE uint32_t rescale_bfp8x4(uint32_t v, int32_t d) {
    const uint32_t m = v & 0x7F7F7F7Fu;
    uint32_t q;
    if (d <= 0) {
        q = m << (-d);
    } else if (d >= 8) {
        return 0;
    } else {
        q = ((m + (0x01010101u << (d - 1))) >> d) & ((0xFFu >> d) * 0x01010101u);
    }
    return q | (v & (q + 0x7F7F7F7Fu) & 0x80808080u);
}

// Mask of the bytes [lo, hi) of a 16-byte row inside its 32-bit word w (the range overlaps the word).
FORCE_INLINE uint32_t row_word_mask(uint32_t lo, uint32_t hi, uint32_t w) {
    const uint32_t base = 4 * w;
    uint32_t m = ~0u;
    if (lo > base) {
        m <<= 8 * (lo - base);
    }
    if (hi < base + 4) {
        m &= (1u << (8 * (hi - base))) - 1;
    }
    return m;
}

template <uint32_t kFaceRowBytes>
FORCE_INLINE void requant_bfp8_block(
    volatile tt_l1_ptr uint32_t* copies,
    const uint32_t* ecopies,
    uint32_t num_copies,
    uint32_t image_base,
    uint8_t noc) {
    static_assert(kFaceRowBytes == 16, "bfloat8_b face-row: 16 mantissa bytes");
    constexpr uint32_t kWords = kFaceRowBytes / 4;
    begin_image(noc);
    // Every piece lies in one source face-row, staged 16-byte aligned (staging keeps the DRAM address phase), so it is
    // read as aligned words. The DM RISC-V runs ~0.6 IPC with ~11-cycle L1 loads, so the work is word-wide (SWAR) and
    // touches only the words a piece overlaps: pass 1 ORs a piece's source words for the row's shared exponent; pass 2
    // assembles each output word the piece covers from its source words, masks it to the piece and rescales it.
    const uint32_t* const cp = const_cast<const uint32_t*>(copies);
    uint32_t last_byte = image_base;
    uint32_t i = 0;
    while (i < num_copies) {
        const uint32_t row_off = cp[2 * i + 1] >> 8;
        int32_t pes[kFaceRowBytes];  // each piece's source shared exponent (<= 16 pieces per face-row)
        uint32_t np = 0;
        int32_t e_out = 0;
        uint32_t p = i;
        // Pass 1: the shared exponent is that of the row's largest nonzero magnitude.
        do {
            const uint32_t src = cp[2 * p];
            const uint32_t lo = src & (kFaceRowBytes - 1);
            const uint32_t hi = lo + (cp[2 * p + 1] & 0xFF);
            const uint32_t* row = reinterpret_cast<const uint32_t*>(src - lo);
            const int32_t es = *reinterpret_cast<const uint8_t*>(ecopies[2 * p]);
            uint32_t mag_or = 0;
            if (hi - lo < 4) {  // a few elements (e.g. W_out == 1): bytes
                const uint8_t* sb = reinterpret_cast<const uint8_t*>(src);
                for (uint32_t n = 0; n < hi - lo; ++n) {
                    mag_or |= sb[n];
                }
            } else if (((lo | hi) & 3) == 0) {  // whole words: no edge masks
                for (uint32_t w = lo >> 2; w < hi >> 2; ++w) {
                    mag_or |= row[w];
                }
            } else {
                for (uint32_t w = lo >> 2; w <= (hi - 1) >> 2; ++w) {
                    mag_or |= row[w] & row_word_mask(lo, hi, w);
                }
            }
            mag_or &= 0x7F7F7F7Fu;
            mag_or |= mag_or >> 16;
            mag_or |= mag_or >> 8;
            mag_or &= 0x7F;
            if (mag_or != 0) {
                const int32_t e = es - static_cast<int32_t>(__builtin_clz(mag_or) - 25);
                e_out = e > e_out ? e : e_out;
            }
            pes[np++] = es;
            ++p;
        } while (p < num_copies && ((cp[2 * p + 1] >> 8) & (kFaceRowBytes - 1)) != 0);
        // Pass 2: each piece's output words, rescaled to e_out; the row's tail stays 0 (tile padding).
        uint32_t out[kWords] = {0, 0, 0, 0};
        for (uint32_t q = 0; q < np; ++q) {
            const uint32_t src = cp[2 * (i + q)];
            const uint32_t packed = cp[2 * (i + q) + 1];
            const uint32_t lo = src & (kFaceRowBytes - 1);
            const uint32_t len = packed & 0xFF;
            const uint32_t k = (packed >> 8) & (kFaceRowBytes - 1);
            const int32_t d = e_out - pes[q];
            // Output byte k + n is source byte lo + n: output word j starts at source byte 4j + lo - k, so with
            // b = (lo - k) mod 4 it straddles source words at a constant word offset.
            const uint32_t b = (lo - k) & 3;
            const uint32_t* srcw =
                reinterpret_cast<const uint32_t*>((src - k) & ~3u);  // source word under output word 0
            if (len < 4) {                                           // a few elements: bytes
                const uint8_t* sb = reinterpret_cast<const uint8_t*>(src);
                for (uint32_t n = 0; n < len; ++n) {
                    out[(k + n) >> 2] |= rescale_bfp8x4(sb[n], d) << (8 * ((k + n) & 3));
                }
                continue;
            }
            if (((lo | k | len) & 3) == 0) {  // whole words in, whole words out: no funnel, no masks
                for (uint32_t j = k >> 2; j < (k + len) >> 2; ++j) {
                    out[j] = rescale_bfp8x4(srcw[j], d);
                }
                continue;
            }
            for (uint32_t j = k >> 2; j <= (k + len - 1) >> 2; ++j) {
                const uint32_t lw = srcw[j];
                const uint32_t v = b == 0 ? lw : (lw >> (8 * b)) | (srcw[j + 1] << (32 - 8 * b));
                out[j] |= rescale_bfp8x4(v & row_word_mask(k, k + len, j), d);
            }
        }
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image_base + row_off);
        for (uint32_t w = 0; w < kWords; ++w) {
            dst[w] = out[w];
        }
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(ecopies[2 * i + 1]) = static_cast<uint8_t>(e_out);
        last_byte = image_base + row_off + kFaceRowBytes - 1;
        i = p;
    }
    fence_image(last_byte);
}

// Refinement 13: bfloat4_b element-run permute with re-quantization. Native serves these reshapes as the same bfloat16
// round trip as bfloat8_b (probed: typecast -> reshape -> typecast is bit-equal to it), but its bfloat4_b packer
// TRUNCATES: the shared exponent is the largest exponent of the row's nonzero values; each 3-bit mantissa is the exact
// value scaled to it, truncated toward 0; a mantissa that becomes 0 is stored with the sign cleared. A source element
// (sign | 3-bit mantissa m, shared exponent es) has its own exponent es - (2 - msb(m)).
// A face-row is 16 nibbles = 8 bytes, handled as one 64-bit word. copies: {src nibble addr, (image nibble offset << 8)
// | nibbles} per piece (a piece whose image offset is face-row aligned opens a new output face-row); ecopies as for
// bfloat8_b.
// Packed bfloat4_b nibbles (sign | 3-bit mantissa; nibbles not in use are 0) rescaled from their shared exponent to one
// d larger: d > 0 shifts right truncating, d <= 0 shifts left (exact: no value's own exponent exceeds the new shared
// one, so every mantissa stays < 8). A nibble whose mantissa becomes 0 is 0 (sign cleared).
FORCE_INLINE uint64_t rescale_bfp4x16(uint64_t v, int32_t d) {
    constexpr uint64_t kMant = 0x7777777777777777ull;
    const uint64_t m = v & kMant;
    uint64_t q;
    if (d <= 0) {
        q = m << (-d);
    } else if (d >= 3) {
        return 0;
    } else {
        q = (m >> d) & ((0xFull >> d) * 0x1111111111111111ull);
    }
    return q | (v & (q + kMant) & 0x8888888888888888ull);
}

FORCE_INLINE void requant_bfp4_block(
    volatile tt_l1_ptr uint32_t* copies,
    const uint32_t* ecopies,
    uint32_t num_copies,
    uint32_t image_base,
    uint8_t noc) {
    constexpr uint32_t kRowNibbles = 16;
    begin_image(noc);
    const uint32_t* const cp = const_cast<const uint32_t*>(copies);
    // A piece's source face-row (8 bytes, 8-byte aligned in staging: staging keeps the DRAM address phase), shifted so
    // the piece starts at nibble 0 and masked to it.
    auto piece = [&](uint32_t q) __attribute__((always_inline)) -> uint64_t {
        const uint32_t src = cp[2 * q];
        const uint32_t lo = src & (kRowNibbles - 1);
        const uint32_t len = cp[2 * q + 1] & 0xFF;
        const uint32_t* row = reinterpret_cast<const uint32_t*>((src >> 1) & ~7u);
        const uint64_t v = (static_cast<uint64_t>(row[1]) << 32 | row[0]) >> (4 * lo);
        return len >= kRowNibbles ? v : v & ((1ull << (4 * len)) - 1);
    };
    uint32_t last_byte = image_base;
    uint32_t i = 0;
    while (i < num_copies) {
        const uint32_t row_off = (cp[2 * i + 1] >> 8) >> 1;
        int32_t pes[kRowNibbles];  // each piece's source shared exponent (<= 16 pieces per face-row)
        uint64_t pv[kRowNibbles];  // each piece's nibbles
        uint32_t np = 0;
        int32_t e_out = 0;
        uint32_t p = i;
        // Pass 1: the shared exponent is that of the row's largest nonzero magnitude.
        do {
            const uint64_t v = piece(p);
            const int32_t es = *reinterpret_cast<const uint8_t*>(ecopies[2 * p]);
            uint32_t mag = static_cast<uint32_t>(v | (v >> 32)) & 0x77777777u;
            mag |= mag >> 16;
            mag |= mag >> 8;
            mag |= mag >> 4;
            mag &= 0x7;
            if (mag != 0) {
                const int32_t e = es - static_cast<int32_t>(__builtin_clz(mag) - 29);
                e_out = e > e_out ? e : e_out;
            }
            pes[np] = es;
            pv[np++] = v;
            ++p;
        } while (p < num_copies && ((cp[2 * p + 1] >> 8) & (kRowNibbles - 1)) != 0);
        // Pass 2: each piece rescaled to e_out at its output nibbles; the row's tail stays 0 (tile padding).
        uint64_t out = 0;
        for (uint32_t q = 0; q < np; ++q) {
            const uint32_t k = (cp[2 * (i + q) + 1] >> 8) & (kRowNibbles - 1);
            out |= rescale_bfp4x16(pv[q], e_out - pes[q]) << (4 * k);
        }
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image_base + row_off);
        dst[0] = static_cast<uint32_t>(out);
        dst[1] = static_cast<uint32_t>(out >> 32);
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(ecopies[2 * i + 1]) = static_cast<uint8_t>(e_out);
        last_byte = image_base + row_off + 7;
        i = p;
    }
    fence_image(last_byte);
}

}  // namespace gen_reshape
