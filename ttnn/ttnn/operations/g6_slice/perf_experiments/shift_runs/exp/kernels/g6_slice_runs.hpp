// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Byte-run geometry of g6_slice, shared by reader and writer.
//
// A 32x32 tile is four 16x16 faces stored face by face (0: rows 0-15 / cols 0-15, 1: rows 0-15 /
// cols 16-31, 2: rows 16-31 / cols 0-15, 3: rows 16-31 / cols 16-31), row-major inside a face.
// A band of whole rows is therefore at most 4 contiguous runs of whole face-rows; contiguous
// pieces are merged, so a whole tile is one run.
//
// The staging page in cb_slice_pages holds every input row at its natural in-tile position
// (DRAM reads need dst == src mod 64), so staging row s holds output row (s - off) mod 32. The
// writer applies the rotation (DRAM writes need only src == dst mod 16; face-rows are 32 B or 64 B).
//
// Run lists depend only on (off, rows of the output tile), so each kernel builds them once per
// row class (full tile row, last tile row of an image) and replays them for every page.

#pragma once

#include <stdint.h>

// Stage zones (G6_SETUP, G6_FETCH_ISSUE, G6_READ_BARRIER, ...). PERMANENT instrumentation, compiled in
// only when the host passes G6_ZONES (g6_slice.ZONES / env G6_SLICE_ZONES=1): a profiled launch is how
// both this op and stock ttnn.slice are timed, and one scoped zone costs ~51 cycles per execution
// (Perf 1 measured the default-on zones at a visible share of a 1-page launch). Turn them on for a
// per-stage breakdown; never for an A/B against stock.
#if defined(G6_ZONES)
#define G6_ZONE(name) DeviceZoneScopedN(name)
#else
#define G6_ZONE(name)
#endif

namespace g6_slice {

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t MAX_RUNS = 8;  // 2 row bands (or 4 rotated pieces) x 2 face halves x 2 face columns, merged

constexpr uint32_t COL_HALF_LEFT = 1;   // faces 0 and 2
constexpr uint32_t COL_HALF_RIGHT = 2;  // faces 1 and 3
constexpr uint32_t COL_HALF_BOTH = COL_HALF_LEFT | COL_HALF_RIGHT;

struct ByteRun {
    uint32_t src_offset;  // byte offset in the source page
    uint32_t dst_offset;  // byte offset in the destination page
    uint32_t bytes;
    uint32_t src_tile;  // reader: 0 = upper input tile, 1 = the tile below it
};

struct RunList {
    ByteRun runs[MAX_RUNS]{};
    uint32_t count = 0;

    constexpr void append(uint32_t src_tile, uint32_t src_offset, uint32_t dst_offset, uint32_t bytes) {
        if (count > 0) {
            ByteRun& last = runs[count - 1];
            if (last.src_tile == src_tile && last.src_offset + last.bytes == src_offset &&
                last.dst_offset + last.bytes == dst_offset) {
                last.bytes += bytes;
                return;
            }
        }
        runs[count++] = ByteRun{src_offset, dst_offset, bytes, src_tile};
    }
};

// shift_runs (perf experiment): merge runs i and i+1 into one span when they read the same tile with the
// same src->dst shift and the bytes between them (the gap) land on no other run's destination. The gap's
// bytes are junk: in the staging page they sit where no logical row lands (the writer never reads them as
// data), in the output page they fall on padding rows (no run writes logical bytes there). Fewer, larger
// NoC transactions per page; `max_gap` bounds the extra bytes moved per merge.
constexpr bool dst_overlaps(const RunList& list, uint32_t skip_a, uint32_t skip_b, uint32_t lo, uint32_t hi) {
    for (uint32_t k = 0; k < list.count; ++k) {
        if (k == skip_a || k == skip_b) {
            continue;
        }
        const uint32_t a = list.runs[k].dst_offset;
        const uint32_t b = a + list.runs[k].bytes;
        if (a < hi && lo < b) {
            return true;
        }
    }
    return false;
}

constexpr RunList coalesce_spans(RunList list, uint32_t max_gap) {
    if (max_gap == 0) {
        return list;
    }
    bool merged = true;
    while (merged) {
        merged = false;
        for (uint32_t i = 0; i + 1 < list.count && !merged; ++i) {
            for (uint32_t j = 0; j < list.count && !merged; ++j) {
                if (i == j) {
                    continue;
                }
                ByteRun& a = list.runs[i];
                const ByteRun& b = list.runs[j];
                if (a.src_tile != b.src_tile || b.src_offset < a.src_offset + a.bytes ||
                    b.dst_offset - b.src_offset != a.dst_offset - a.src_offset || b.dst_offset < a.dst_offset) {
                    continue;
                }
                const uint32_t gap_lo = a.dst_offset + a.bytes;
                const uint32_t gap_hi = b.dst_offset;
                if (gap_hi - gap_lo > max_gap || dst_overlaps(list, i, j, gap_lo, gap_hi)) {
                    continue;
                }
                a.bytes = b.dst_offset + b.bytes - a.dst_offset;
                for (uint32_t k = j; k + 1 < list.count; ++k) {
                    list.runs[k] = list.runs[k + 1];
                }
                --list.count;
                merged = true;
            }
        }
    }
    return list;
}

// shift_runs: widen every run outward to `align`-byte boundaries of its destination when the added bytes
// fall on no other run's destination (they are junk / padding, as for coalesce_spans) and the source stays
// inside its page. Whole DRAM atoms per transaction instead of partial ones. align == 0: unchanged.
constexpr RunList align_spans(RunList list, uint32_t align, uint32_t page_bytes) {
    if (align == 0) {
        return list;
    }
    const RunList orig = list;
    for (uint32_t i = 0; i < list.count; ++i) {
        ByteRun& r = list.runs[i];
        const uint32_t lo = r.dst_offset / align * align;
        const uint32_t hi = (r.dst_offset + r.bytes + align - 1) / align * align;
        const uint32_t grow_lo = r.dst_offset - lo;
        const uint32_t grow_hi = hi - (r.dst_offset + r.bytes);
        if (grow_lo && r.src_offset >= grow_lo && !dst_overlaps(orig, i, i, lo, r.dst_offset)) {
            r.src_offset -= grow_lo;
            r.dst_offset -= grow_lo;
            r.bytes += grow_lo;
        }
        if (grow_hi && r.src_offset + r.bytes + grow_hi <= page_bytes && hi <= page_bytes &&
            !dst_overlaps(orig, i, i, hi - grow_hi, hi)) {
            r.bytes += grow_hi;
        }
    }
    return list;
}

// shift_runs RT mode: a list packed by the host into RUN_LIST_WORDS common-arg words:
// count, then per run (src_offset | dst_offset << 16), (bytes | src_tile << 16).
constexpr uint32_t RUN_LIST_WORDS = 1 + 2 * MAX_RUNS;
// Read in place (no copy): `count` once, then two words per run when it is issued.
struct PackedRuns {
    struct View {
        const tt_l1_ptr uint32_t* w;
        ByteRun operator[](uint32_t r) const {
            const uint32_t a = w[2 * r];
            const uint32_t b = w[2 * r + 1];
            return ByteRun{a & 0xFFFFu, a >> 16, b & 0xFFFFu, b >> 16};
        }
    };
    uint32_t count;
    View runs;
    explicit PackedRuns(uint32_t addr) :
        count(reinterpret_cast<const tt_l1_ptr uint32_t*>(addr)[0]),
        runs{reinterpret_cast<const tt_l1_ptr uint32_t*>(addr) + 1} {}
};

template <uint32_t page_bytes>
struct TileGeometry {
    static_assert(page_bytes % (TILE_DIM * TILE_DIM) == 0, "row runs need 16- or 32-bit elements");
    static constexpr uint32_t face_row_bytes = page_bytes / (4 * FACE_DIM);
    static constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;

    static constexpr uint32_t offset(uint32_t row, uint32_t col_half) {
        return ((row / FACE_DIM) * 2 + col_half) * face_bytes + (row % FACE_DIM) * face_row_bytes;
    }

    // Rows [r0, r1) of a tile, at their natural positions in source and destination.
    static constexpr void add_row_band(
        RunList& list, uint32_t src_tile, uint32_t r0, uint32_t r1, uint32_t col_halves) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t a = r0 > half * FACE_DIM ? r0 : half * FACE_DIM;
            const uint32_t b = r1 < (half + 1) * FACE_DIM ? r1 : (half + 1) * FACE_DIM;
            if (a >= b) {
                continue;
            }
            for (uint32_t col_half = 0; col_half < 2; ++col_half) {
                if (col_halves & (1u << col_half)) {
                    const uint32_t at = offset(a, col_half);
                    list.append(src_tile, at, at, (b - a) * face_row_bytes);
                }
            }
        }
    }

    // Reader: the bands of input rows that output rows [0, rv) draw from, at natural positions.
    static constexpr RunList fetch_runs(uint32_t off, uint32_t rv, uint32_t col_halves) {
        RunList list;
        const uint32_t upper_rows = (TILE_DIM - off) < rv ? (TILE_DIM - off) : rv;
        add_row_band(list, 0, off, off + upper_rows, col_halves);
        add_row_band(list, 1, 0, rv - upper_rows, col_halves);
        return list;
    }

    // Writer: output rows [0, rv) from staging rows (i + off) mod 32, split where either side
    // crosses a face boundary (16 rows) or the staging rows wrap.
    static constexpr RunList store_runs(uint32_t off, uint32_t rv, uint32_t col_halves) {
        RunList list;
        uint32_t i = 0;
        while (i < rv) {
            const uint32_t s = (i + off) % TILE_DIM;
            uint32_t rows = rv - i;
            if (FACE_DIM - i % FACE_DIM < rows) {
                rows = FACE_DIM - i % FACE_DIM;
            }
            if (FACE_DIM - s % FACE_DIM < rows) {
                rows = FACE_DIM - s % FACE_DIM;
            }
            for (uint32_t col_half = 0; col_half < 2; ++col_half) {
                if (col_halves & (1u << col_half)) {
                    list.append(0, offset(s, col_half), offset(i, col_half), rows * face_row_bytes);
                }
            }
            i += rows;
        }
        return list;
    }
};

// block_rows (bfloat8_b / bfloat4_b): a block-float tile is BLOCK_EXP_BYTES exponent bytes (one per
// 16-element face row, face by face) followed by the mantissa bytes (face_row_bytes per face row, face
// by face). A row moves as two face rows (one per column half), each with its own exponent byte, so a
// row shift never requantizes.
constexpr uint32_t BLOCK_EXP_BYTES = 4 * FACE_DIM;

template <uint32_t page_bytes>
struct BlockTileRows {
    static_assert((page_bytes - BLOCK_EXP_BYTES) % (4 * FACE_DIM * 4) == 0, "block-float face rows of 4-B words");
    static constexpr uint32_t face_row_bytes = (page_bytes - BLOCK_EXP_BYTES) / (4 * FACE_DIM);
    static constexpr uint32_t face_row_words = face_row_bytes / 4;

    static constexpr uint32_t face_row(uint32_t row, uint32_t col_half) {
        return ((row / FACE_DIM) * 2 + col_half) * FACE_DIM + row % FACE_DIM;
    }

    // Row `src_row` of the tile at `src` into row `dst_row` of the tile at `dst` (both column halves).
    static void copy_row(uint32_t src, uint32_t src_row, uint32_t dst, uint32_t dst_row) {
        for (uint32_t col_half = 0; col_half < 2; ++col_half) {
            const uint32_t fs = face_row(src_row, col_half);
            const uint32_t fd = face_row(dst_row, col_half);
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst)[fd] =
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src)[fs];
            auto* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + BLOCK_EXP_BYTES + fs * face_row_bytes);
            auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + BLOCK_EXP_BYTES + fd * face_row_bytes);
            for (uint32_t w = 0; w < face_row_words; ++w) {
                to[w] = from[w];
            }
        }
    }

    // In place: output row i <- upper row i + off (i + off < 32) or lower row i + off - 32, i in [0, rows).
    // Ascending, so upper row i + off >= i is read before it is overwritten.
    static void realign(uint32_t upper, uint32_t lower, uint32_t off, uint32_t rows) {
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t s = i + off;
            if (s < TILE_DIM) {
                copy_row(upper, s, upper, i);
            } else {
                copy_row(lower, s - TILE_DIM, upper, i);
            }
        }
    }
};

// Output-page walk (o1, th, tw) with carries tw -> th -> o1; o0 needs no counter. `in_page` is the
// upper input tile of the current output page, kept incrementally.
template <
    uint32_t tensor_in_ht_tiles,
    uint32_t tensor_in_wt_tiles,
    uint32_t in_lead1_extent,
    uint32_t tensor_out_ht_tiles,
    uint32_t tensor_out_wt_tiles,
    uint32_t out_lead1_extent>
struct OutPageWalk {
    uint32_t o1;
    uint32_t th;
    uint32_t tw;
    uint32_t in_page;

    bool last_tile_row() const { return th == tensor_out_ht_tiles - 1; }
    bool last_tile_col() const { return tw == tensor_out_wt_tiles - 1; }

    void advance() {
        ++in_page;
        if (++tw == tensor_out_wt_tiles) {
            tw = 0;
            in_page += tensor_in_wt_tiles - tensor_out_wt_tiles;
            if (++th == tensor_out_ht_tiles) {
                th = 0;
                in_page += (tensor_in_ht_tiles - tensor_out_ht_tiles) * tensor_in_wt_tiles;
                if (++o1 == out_lead1_extent) {
                    o1 = 0;
                    in_page += (in_lead1_extent - out_lead1_extent) * tensor_in_ht_tiles * tensor_in_wt_tiles;
                }
            }
        }
    }
};

// stick_copy (ROW_MAJOR): one staging slot per output stick, a multiple of STICK_SLOT_ALIGN bytes
// (host: STICK_SLOT_ALIGN_BYTES, with one alignment of slack). A stick's selection lands at
// `stick_read_land` — the slot address agrees with its source address mod the NoC read alignment.
// The writer sends it from `stick_write_land` (the read land rounded down to the write alignment);
// the reader realigns it there with the RISC when the two differ.
constexpr uint32_t STICK_SLOT_ALIGN = 64;
constexpr uint32_t STICK_READ_ALIGN = NOC_DRAM_READ_ALIGNMENT_BYTES > NOC_L1_READ_ALIGNMENT_BYTES
                                          ? NOC_DRAM_READ_ALIGNMENT_BYTES
                                          : NOC_L1_READ_ALIGNMENT_BYTES;
constexpr uint32_t STICK_WRITE_ALIGN = NOC_DRAM_WRITE_ALIGNMENT_BYTES > NOC_L1_WRITE_ALIGNMENT_BYTES
                                           ? NOC_DRAM_WRITE_ALIGNMENT_BYTES
                                           : NOC_L1_WRITE_ALIGNMENT_BYTES;
static_assert(STICK_SLOT_ALIGN % STICK_READ_ALIGN == 0 && STICK_READ_ALIGN % STICK_WRITE_ALIGN == 0);

// Source sticks start STICK_READ_ALIGN-aligned (interleaved bank base + aligned page multiples), so the
// source address of the selection is `src_byte_offset` mod STICK_READ_ALIGN; slots all share cb_base's.
inline uint32_t stick_read_land(uint32_t src_byte_offset, uint32_t cb_base) {
    return (src_byte_offset - cb_base) & (STICK_READ_ALIGN - 1);
}
inline uint32_t stick_write_land(uint32_t src_byte_offset, uint32_t cb_base) {
    return stick_read_land(src_byte_offset, cb_base) & ~(STICK_WRITE_ALIGN - 1);
}

// Slides `bytes` bytes at L1 address `src` down to `src - shift`, ascending (dst < src, so each unit is
// read before it is overwritten). Widest unit both addresses and the length allow.
template <typename unit_t>
inline void shift_units_down(uint32_t src, uint32_t shift, uint32_t bytes) {
    volatile unit_t* from = reinterpret_cast<volatile unit_t*>(src);
    volatile unit_t* to = reinterpret_cast<volatile unit_t*>(src - shift);
    const uint32_t n = bytes / sizeof(unit_t);
    for (uint32_t i = 0; i < n; ++i) {
        to[i] = from[i];
    }
}
inline void shift_bytes_down(uint32_t src, uint32_t shift, uint32_t bytes) {
    const uint32_t misalign = src | shift | bytes;
    if ((misalign & 3) == 0) {
        shift_units_down<uint32_t>(src, shift, bytes);
    } else if ((misalign & 1) == 0) {
        shift_units_down<uint16_t>(src, shift, bytes);
    } else {
        shift_units_down<uint8_t>(src, shift, bytes);
    }
}

// bank_affinity: a page walk `W` (anything with advance()) that visits every STRIDE-th page, i.e. only
// the pages of one DRAM bank, in up to two segments (a core's range in bank-major order can cross from the
// tail of bank b into the head of bank b + 1). `seg_left` counts the pages of the current segment still
// to visit (the current one included); after its last page the walk jumps to `next`, the second
// segment's start, which the host decomposed (the kernels never divide).
template <class W, uint32_t STRIDE>
struct SegmentedWalk : W {
    uint32_t seg_left;
    W next;

    void advance() {
        if (--seg_left == 0) {
            static_cast<W&>(*this) = next;
            seg_left = 0xFFFFFFFFu;  // the last segment runs to the end of the core's range
        } else {
            for (uint32_t s = 0; s < STRIDE; ++s) {
                W::advance();
            }
        }
    }
};

// bank_affinity off: the plain walk (advance() is W's). The segment fields exist only so the compiled-out
// AFFINE branches stay well formed (kernel_main is not a template); they are never read.
template <class W>
struct UnsegmentedWalk : W {
    uint32_t seg_left;
    W next;
};

}  // namespace g6_slice
