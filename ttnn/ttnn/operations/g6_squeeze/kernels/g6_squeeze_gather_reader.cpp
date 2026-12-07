// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_squeeze gather reader (Refinement 4): builds one output page ("unit") at a time in cb_out_units
// for the squeeze calls whose output pages are NOT the input's pages (the view path covers the rest).
//
//   MODE_RM_GATHER (ROW_MAJOR, input last dim 1 squeezed): output stick j = input pages
//       j*OUT_W .. j*OUT_W + OUT_W - 1 (one element each). Unit = CHUNK elements of one stick.
//   MODE_TILE_ROWS (TILE, W kept, H == 1 squeezed): output row g = input row g, and input row g is
//       row 0 of input tile (g*Wt + tc). Unit = one output tile; per valid row, 2 face-row copies.
//   MODE_TILE_COL  (TILE, input W == 1 squeezed): output element p = input element (row p, col 0).
//       Unit = one output tile; per valid element, one element copy (bfp: decoded to a bfloat16
//       tile in cb_gathered that the compute kernel packs back to the bfp format).
//
// No kernel_lib helper covers a sub-page gather (helpers move whole pages / tiles through compute);
// this is pure data movement: NoC reads of the needed bytes into 64 B-aligned scratch slots (BH DRAM
// reads need src/dst equal mod 64), one barrier per unit, then a RISC copy into the unit. Padding of
// a tile that has any (rows >= H_out or cols >= W_out) is zeroed from MEM_ZEROS first.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t MODE_RM_GATHER = 0;
constexpr uint32_t MODE_TILE_ROWS = 1;
constexpr uint32_t MODE_TILE_COL = 2;

constexpr uint32_t FMT_PLAIN = 0;
constexpr uint32_t FMT_BFP8 = 1;
constexpr uint32_t FMT_BFP4 = 2;

constexpr uint32_t SLOT = 64;  // scratch slot stride = BH DRAM read alignment

constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t FMT = get_compile_time_arg_val(1);
constexpr uint32_t ESIZE = get_compile_time_arg_val(2);       // bytes per element (plain formats)
constexpr uint32_t UNIT_BYTES = get_compile_time_arg_val(3);  // output page (tile) / chunk bytes
constexpr uint32_t P0 = get_compile_time_arg_val(4);
constexpr uint32_t P1 = get_compile_time_arg_val(5);
constexpr uint32_t P2 = get_compile_time_arg_val(6);
constexpr uint32_t P3 = get_compile_time_arg_val(7);
constexpr uint32_t P4 = get_compile_time_arg_val(8);
constexpr uint32_t P5 = get_compile_time_arg_val(9);
constexpr uint32_t BATCH = get_compile_time_arg_val(10);  // scratch slots (reads in flight per barrier)
constexpr auto in_args = TensorAccessorArgs<11>();

// MODE_TILE_COL parameters
constexpr uint32_t W_out_c = P0;
constexpr uint32_t Wt_out_c = P1;
constexpr uint32_t H_out_c = P2;
constexpr uint32_t Ht_out_c = P3;
constexpr uint32_t H_in_c = P4;   // input rows per batch (input W == 1)
constexpr uint32_t Ht_in_c = P5;  // input tile rows per batch

constexpr uint32_t cb_out_units = 0;
constexpr uint32_t cb_scratch = 1;
constexpr uint32_t cb_gathered = 2;  // bfp column gather: bfloat16 tiles for the compute pack
constexpr uint32_t GATHERED_TILE_BYTES = 32 * 32 * 2;

// Tile geometry (32x32 tile, four 16x16 faces).
constexpr uint32_t FACE_ROW_BYTES = 16 * ESIZE;
constexpr uint32_t FACE_BYTES = 256 * ESIZE;
constexpr uint32_t BFP_MROW = (FMT == FMT_BFP4) ? 8 : 16;  // mantissa bytes per face row
constexpr uint32_t BFP_MFACE = 16 * BFP_MROW;
constexpr uint32_t BFP_EXP_BYTES = 64;  // 4 faces x 16 rows, one shared exponent per face row

FORCE_INLINE void copy_bytes(uint32_t dst, uint32_t src, uint32_t n) {
    // n, dst and src are multiples of 4 on every call site below
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < n / 4; ++i) {
        d[i] = s[i];
    }
}

FORCE_INLINE void copy_elem(uint32_t dst, uint32_t src) {
    if constexpr (ESIZE == 4) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    } else if constexpr (ESIZE == 2) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    } else {
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    }
}

FORCE_INLINE void zero_bytes(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off) < MEM_ZEROS_SIZE ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(zeros, dst + off, n);
    }
}

// One bfp element (shared exponent byte e, element bits in the low bits of m) -> bfloat16 bits.
// bfp8: sign bit 7, 7-bit magnitude = significand (leading 1 explicit) scaled by 2^(e - 127 - 6).
// bfp4: element 0 of a face row is the low nibble; sign bit 3, 3-bit magnitude, scale 2^(e - 127 - 2).
FORCE_INLINE uint16_t bfp_to_bf16(uint32_t e, uint32_t m) {
    constexpr uint32_t MBITS = (FMT == FMT_BFP4) ? 3 : 7;
    if constexpr (FMT == FMT_BFP4) {
        m &= 0xF;
    }
    const uint32_t sign = (m >> MBITS) & 1;
    const uint32_t mag = m & ((1u << MBITS) - 1);
    if (mag == 0) {
        return static_cast<uint16_t>(sign << 15);
    }
    const uint32_t k = 31 - __builtin_clz(mag);  // leading-one position
    const int32_t exp = static_cast<int32_t>(e) + static_cast<int32_t>(k) - static_cast<int32_t>(MBITS - 1);
    if (exp <= 0) {
        return static_cast<uint16_t>(sign << 15);
    }
    const uint32_t frac = ((mag ^ (1u << k)) << (7 - k)) & 0x7F;
    return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp) << 7) | frac);
}

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto src = TensorAccessor(in_args, src_addr);
    // 64 B-aligned scratch base (the CB holds BATCH slots plus one slot of alignment slack).
    const uint32_t scratch = (get_write_ptr(cb_scratch) + SLOT - 1) & ~(SLOT - 1);

    if constexpr (MODE == MODE_RM_GATHER) {
        constexpr uint32_t OUT_W = P0;  // output stick length (elements)
        constexpr uint32_t CHUNK = P1;  // elements per unit
        constexpr uint32_t CPS = P2;    // units per stick
        for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
            const uint32_t j = u / CPS;
            const uint32_t e0 = (u % CPS) * CHUNK;
            const uint32_t cnt = (OUT_W - e0) < CHUNK ? (OUT_W - e0) : CHUNK;
            const uint32_t p0 = j * OUT_W + e0;
            cb_reserve_back(cb_out_units, 1);
            const uint32_t dst = get_write_ptr(cb_out_units);
            for (uint32_t b = 0; b < cnt; b += BATCH) {
                const uint32_t nb = (cnt - b) < BATCH ? (cnt - b) : BATCH;
                for (uint32_t i = 0; i < nb; ++i) {
                    noc_async_read(src.get_noc_addr(p0 + b + i), scratch + i * SLOT, ESIZE);
                }
                noc_async_read_barrier();
                for (uint32_t i = 0; i < nb; ++i) {
                    copy_elem(dst + (b + i) * ESIZE, scratch + i * SLOT);
                }
            }
            cb_push_back(cb_out_units, 1);
        }
    } else if constexpr (MODE == MODE_TILE_ROWS) {
        constexpr uint32_t Wt = P0;      // tiles per row (same for input and output)
        constexpr uint32_t Ht_out = P1;  // output tile rows per batch
        constexpr uint32_t H_out = P2;   // output rows per batch (logical)
        for (uint32_t t = start_unit; t < start_unit + num_units; ++t) {
            const uint32_t bo = t / (Ht_out * Wt);
            const uint32_t rem = t % (Ht_out * Wt);
            const uint32_t tr = rem / Wt;
            const uint32_t tc = rem % Wt;
            const uint32_t h0 = tr * 32;
            const uint32_t nr = (H_out - h0) < 32 ? (H_out - h0) : 32;
            const uint32_t g0 = bo * H_out + h0;  // global row of the unit's first row
            cb_reserve_back(cb_out_units, 1);
            const uint32_t dst = get_write_ptr(cb_out_units);
            if (nr < 32) {
                zero_bytes(dst, UNIT_BYTES);
            }
            // Row i of the unit = row 0 of input tile (g0 + i) * Wt + tc: face 0 / face 1, row 0.
            for (uint32_t i = 0; i < nr; ++i) {
                const uint64_t base = src.get_noc_addr((g0 + i) * Wt + tc);
                const uint32_t slot = scratch + i * 3 * SLOT;
                if constexpr (FMT == FMT_PLAIN) {
                    noc_async_read(base, slot, FACE_ROW_BYTES);
                    noc_async_read(base + FACE_BYTES, slot + SLOT, FACE_ROW_BYTES);
                } else {
                    noc_async_read(base, slot, 32);  // exponents of face 0 row 0 (byte 0), face 1 row 0 (byte 16)
                    noc_async_read(base + BFP_EXP_BYTES, slot + SLOT, BFP_MROW);
                    noc_async_read(base + BFP_EXP_BYTES + BFP_MFACE, slot + 2 * SLOT, BFP_MROW);
                }
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < nr; ++i) {
                const uint32_t slot = scratch + i * 3 * SLOT;
                const uint32_t face = (i >> 4) << 1;  // output face of the left half
                const uint32_t fr = i & 15;
                if constexpr (FMT == FMT_PLAIN) {
                    copy_bytes(dst + face * FACE_BYTES + fr * FACE_ROW_BYTES, slot, FACE_ROW_BYTES);
                    copy_bytes(dst + (face + 1) * FACE_BYTES + fr * FACE_ROW_BYTES, slot + SLOT, FACE_ROW_BYTES);
                } else {
                    volatile tt_l1_ptr uint8_t* e = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
                    volatile tt_l1_ptr uint8_t* se = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(slot);
                    e[face * 16 + fr] = se[0];
                    e[(face + 1) * 16 + fr] = se[16];
                    copy_bytes(dst + BFP_EXP_BYTES + face * BFP_MFACE + fr * BFP_MROW, slot + SLOT, BFP_MROW);
                    copy_bytes(dst + BFP_EXP_BYTES + (face + 1) * BFP_MFACE + fr * BFP_MROW, slot + 2 * SLOT, BFP_MROW);
                }
            }
            cb_push_back(cb_out_units, 1);
        }
    } else {  // MODE_TILE_COL
        // Output row i of the unit holds input rows g .. g + nc - 1 (column 0 of the input tiles).
        // Those rows come in runs that are contiguous inside one face of one source tile; each run
        // is ONE NoC read of its face rows (bfp: one read of its exponents + one of its mantissas)
        // into the scratch, then a RISC copy of column 0 of each row. Rows are batched until the
        // scratch is full; one barrier per batch.
        // Plain formats: the elements are copied as is into the output tile (cb_out_units).
        // bfp formats: each element is decoded (shared exponent + sign/magnitude) to bfloat16 into a
        // bfloat16 tile (cb_gathered); the compute kernel's pack re-blocks it into the bfp output
        // format, exactly as stock's page-rebuilding path does (measured bit-equal).
        constexpr bool BFP = FMT != FMT_PLAIN;
        constexpr uint32_t cb_unit = BFP ? cb_gathered : cb_out_units;
        constexpr uint32_t SCRATCH_BYTES = BATCH * SLOT;
        constexpr uint32_t SRC_ROW_BYTES = BFP ? BFP_MROW : FACE_ROW_BYTES;
        // Worst-case scratch of one output row: 32 runs, each up to 2 reads with 64 B alignment slack.
        constexpr uint32_t ROW_WORST = 32 * (SRC_ROW_BYTES + 4 * SLOT);
        static_assert(SCRATCH_BYTES >= ROW_WORST, "scratch must hold one output row of runs");
        const uint32_t scratch_end = scratch + SCRATCH_BYTES;
        for (uint32_t t = start_unit; t < start_unit + num_units; ++t) {
            const uint32_t bo = t / (Ht_out_c * Wt_out_c);
            const uint32_t rem = t % (Ht_out_c * Wt_out_c);
            const uint32_t h0 = (rem / Wt_out_c) * 32;
            const uint32_t c0 = (rem % Wt_out_c) * 32;
            const uint32_t nr = (H_out_c - h0) < 32 ? (H_out_c - h0) : 32;
            const uint32_t nc = (W_out_c - c0) < 32 ? (W_out_c - c0) : 32;
            cb_reserve_back(cb_unit, 1);
            const uint32_t dst = get_write_ptr(cb_unit);
            if (nr < 32 || nc < 32) {
                zero_bytes(dst, BFP ? GATHERED_TILE_BYTES : UNIT_BYTES);
            }
            uint32_t i0 = 0;
            while (i0 < nr) {
                uint32_t i1 = i0;
                uint32_t cursor = scratch;
                for (uint32_t pass = 0; pass < 2; ++pass) {  // pass 0: issue reads, pass 1: copy
                    if (pass == 1) {
                        noc_async_read_barrier();
                        cursor = scratch;
                    }
                    for (uint32_t i = i0; pass == 0 ? (i < nr && cursor + ROW_WORST <= scratch_end) : (i < i1); ++i) {
                        const uint32_t g = (bo * H_out_c + h0 + i) * W_out_c + c0;  // input row of col c0
                        uint32_t bi = g / H_in_c;
                        uint32_t h = g % H_in_c;
                        uint32_t c = 0;
                        while (c < nc) {
                            const uint32_t r = h & 31;
                            // Run: rows r .. r + n - 1 of one face of source tile (bi, h / 32).
                            uint32_t n = nc - c;
                            const uint32_t face_left = 16 - (r & 15);
                            n = n < face_left ? n : face_left;
                            n = n < (H_in_c - h) ? n : (H_in_c - h);
                            const uint32_t sface = (r >> 4) << 1;  // face holding column 0 of row r
                            const uint32_t a = r & 15;
                            if constexpr (!BFP) {
                                const uint32_t lo = sface * FACE_BYTES + a * FACE_ROW_BYTES;
                                const uint32_t lo_al = lo & ~(SLOT - 1);
                                const uint32_t len = lo + n * FACE_ROW_BYTES - lo_al;
                                if (pass == 0) {
                                    noc_async_read(src.get_noc_addr(bi * Ht_in_c + (h >> 5)) + lo_al, cursor, len);
                                } else {
                                    uint32_t from = cursor + (lo - lo_al);
                                    for (uint32_t k = 0; k < n; ++k, from += FACE_ROW_BYTES) {
                                        const uint32_t cc = c + k;
                                        copy_elem(
                                            dst + (((i >> 4) << 1) + (cc >> 4)) * FACE_BYTES +
                                                (i & 15) * FACE_ROW_BYTES + (cc & 15) * ESIZE,
                                            from);
                                    }
                                }
                                cursor += (len + SLOT - 1) & ~(SLOT - 1);
                            } else {
                                const uint32_t e_lo = sface * 16 + a;  // < 64: one read from tile byte 0
                                const uint32_t e_len = e_lo + n;
                                const uint32_t m_lo = BFP_EXP_BYTES + sface * BFP_MFACE + a * BFP_MROW;
                                const uint32_t m_lo_al = m_lo & ~(SLOT - 1);
                                const uint32_t m_len = m_lo + n * BFP_MROW - m_lo_al;
                                const uint32_t m_cursor = cursor + SLOT;
                                if (pass == 0) {
                                    const uint64_t base = src.get_noc_addr(bi * Ht_in_c + (h >> 5));
                                    noc_async_read(base, cursor, e_len);
                                    noc_async_read(base + m_lo_al, m_cursor, m_len);
                                } else {
                                    for (uint32_t k = 0; k < n; ++k) {
                                        const uint32_t cc = c + k;
                                        const uint32_t e =
                                            *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(cursor + e_lo + k);
                                        const uint32_t m = *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                                            m_cursor + (m_lo - m_lo_al) + k * BFP_MROW);
                                        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                                            dst + (((i >> 4) << 1) + (cc >> 4)) * FACE_BYTES +
                                            (i & 15) * FACE_ROW_BYTES + (cc & 15) * ESIZE) = bfp_to_bf16(e, m);
                                    }
                                }
                                cursor = m_cursor + ((m_len + SLOT - 1) & ~(SLOT - 1));
                            }
                            c += n;
                            h += n;
                            if (h == H_in_c) {
                                h = 0;
                                ++bi;
                            }
                        }
                        if (pass == 0) {
                            i1 = i + 1;
                        }
                    }
                }
                i0 = i1;
            }
            noc_async_read_barrier();  // the zero fill (an all-padding unit issues no other read)
            cb_push_back(cb_unit, 1);
        }
    }
}
