// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d_nhwc — block-schedule arithmetic shared by the reader and the compute kernel.
//
// Single source for the m-block decode and the R1 window-fill extent. With TILE-layout input
// (design regime R12) the compute kernel untilizes exactly the input tile-blocks the reader
// fetches for a window fill, so both sides must derive that count from the same function.

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

// Stage zones (permanent, Perf 1). Per-unit / per-fill zones are always on (MaybeDeviceZoneScope).
// Per-K-block zones sit in a loop that runs up to hundreds of times per core and, under the device
// profiler, each execution costs markers + cycles (measured: conv2d-031 6.93 -> 7.64 us, conv2d-012
// 20.3 -> 24.7 us with them always on), so they are opt-in: the host defines CONV2D_NHWC_KB_ZONES when
// TT_CONV2D_NHWC_KB_ZONES=1 is set. Free either way when the profiler is off.
#ifdef CONV2D_NHWC_KB_ZONES
#define ConvKBlockZone(name) MaybeDeviceZoneScope(name)
#else
#define ConvKBlockZone(name)
#endif

namespace conv2d_nhwc {

// The reader's and the writer's common runtime args (the buffer addresses) are aten_conv2d::common_arg in
// aten_conv2d_args.hpp, shared with the program factory.

constexpr uint32_t c_img_h = get_named_compile_time_arg_val("img_h");
constexpr uint32_t c_img_w = get_named_compile_time_arg_val("img_w");
constexpr uint32_t c_out_h = get_named_compile_time_arg_val("out_h");
constexpr uint32_t c_out_w = get_named_compile_time_arg_val("out_w");
constexpr uint32_t c_k_h = get_named_compile_time_arg_val("k_h");
constexpr uint32_t c_k_w = get_named_compile_time_arg_val("k_w");
constexpr uint32_t c_s_h = get_named_compile_time_arg_val("s_h");
constexpr uint32_t c_s_w = get_named_compile_time_arg_val("s_w");
constexpr int32_t c_pad_t = get_named_compile_time_arg_val("pad_t");
constexpr int32_t c_pad_l = get_named_compile_time_arg_val("pad_l");
constexpr uint32_t c_d_h = get_named_compile_time_arg_val("d_h");
constexpr uint32_t c_d_w = get_named_compile_time_arg_val("d_w");
// Refinement 7 (aten_conv2d: dilated windows that do not fit L1; host Formats.win_sparse / win_chunk, fallback plans
// only — every other plan has c_win_d_h == c_d_h and !c_chunk_major, and compiles to the code it had before).
// Sparse window rows: tap row i of output row r reads window row r * s_h + i * c_win_d_h, c_win_d_h = min(d_h, the rows
// one tap row of the block reads); window row rho holds image row ih_base + win_row_off(rho).
constexpr uint32_t c_win_d_h = get_named_compile_time_arg_val("win_d_h");
constexpr bool c_win_sparse = c_win_d_h != c_d_h;
static_assert(c_win_d_h <= c_d_h, "sparse window rows never sit further apart than the taps");
// Channel-chunked window (K order (chunk, tap)): a window slot holds one chunk of k_block_chunk_tiles channel tiles;
// main K-block kb = chunk * num_tap_groups + tap_group, and the window is refilled (the chunk's channel tiles) at the
// first K-block of every chunk: c_fills_per_unit fills per unit, every unit refills.
constexpr bool c_chunk_major = get_named_compile_time_arg_val("chunk_major") != 0;
constexpr uint32_t c_num_tap_groups = get_named_compile_time_arg_val("num_tap_groups");
constexpr uint32_t c_chunks_per_tap = get_named_compile_time_arg_val("chunks_per_tap");
constexpr uint32_t c_fills_per_unit = c_chunk_major ? c_chunks_per_tap : 1;
// Channels (elements) of one window slot: tap_stride, or one chunk (chunk-major).
constexpr uint32_t c_win_slot = get_named_compile_time_arg_val("win_slot");

inline uint32_t win_row_off(uint32_t rho) {
    if constexpr (c_win_sparse) {
        const uint32_t i = rho / c_win_d_h;
        return i * c_d_h + (rho - i * c_win_d_h);
    } else {
        return rho;
    }
}

// (tap group, chunk) of main K-block kb: tap-major (the chunk fastest), or chunk-major.
struct KBlockPos {
    uint32_t tap_group, chunk;
};

inline KBlockPos kblock_pos(uint32_t kb) {
    KBlockPos p;
    if constexpr (c_chunk_major) {
        p.chunk = kb / c_num_tap_groups;
        p.tap_group = kb - p.chunk * c_num_tap_groups;
    } else {
        p.tap_group = kb / c_chunks_per_tap;
        p.chunk = kb - p.tap_group * c_chunks_per_tap;
    }
    return p;
}

// Chunk-major: the main K-block kb opens window fill kb / num_tap_groups (its chunk) / closes it (its last tap group).
inline bool kblock_opens_fill(uint32_t kb) {
    return kb < c_num_tap_groups * c_chunks_per_tap && kb % c_num_tap_groups == 0;
}
inline bool kblock_closes_fill(uint32_t kb) {
    return kb < c_num_tap_groups * c_chunks_per_tap && kb % c_num_tap_groups == c_num_tap_groups - 1;
}
constexpr uint32_t c_block_h_out = get_named_compile_time_arg_val("block_h_out");
constexpr uint32_t c_block_w_out = get_named_compile_time_arg_val("block_w_out");
constexpr uint32_t c_num_h_blks = get_named_compile_time_arg_val("num_h_blks");
constexpr uint32_t c_num_w_blks = get_named_compile_time_arg_val("num_w_blks");
constexpr uint32_t c_num_bands = get_named_compile_time_arg_val("num_bands");
constexpr uint32_t c_num_n_blocks = get_named_compile_time_arg_val("num_n_blocks");
// Padding mode (op padding_mode): 0 zeros, 1 reflect, 2 replicate, 3 circular. Non-zero modes read
// the mapped in-bounds coordinate instead of a zero copy, in every gather path.
constexpr uint32_t PAD_ZEROS = 0, PAD_REFLECT = 1, PAD_REPLICATE = 2, PAD_CIRCULAR = 3;
constexpr uint32_t c_pad_mode = get_named_compile_time_arg_val("pad_mode");

// Out-of-bounds image coordinate x (in [-pad, dim + pad)) -> the in-bounds coordinate it reads
// under c_pad_mode (torch semantics: reflect excludes the edge, circular wraps once). Identity for
// in-bounds x; never called with PAD_ZEROS for an out-of-bounds x.
// Bank-run pointwise gather (host knob BANK_RUN_GATHER, CT bank_run). For a 1x1 / stride-1 / unpadded
// conv over a DRAM-interleaved RM tensor, an m-block's pixels are consecutive pages P0 .. P0+valid_px-1,
// and pages P0+g, P0+g+B, P0+g+2B, ... (B = DRAM banks) are contiguous in one bank. The block's matmul
// rows are therefore laid out bank-major: group g (local pixels j = g + k*B) occupies rows
// [row0, row0 + count) in k order. The reader fetches each group with ONE DRAM read and the writer
// stores each group's output rows with one write per tile-row segment. Rows are independent in the
// matmul, so the permutation is invisible to compute; reader and writer share this one map.
constexpr bool c_bank_run = get_named_compile_time_arg_val("bank_run") != 0;

struct BankGroup {
    uint32_t row0, count;
};

template <uint32_t banks>
inline BankGroup bank_group(uint32_t valid_px, uint32_t g) {
    const uint32_t full = valid_px / banks;
    const uint32_t rem = valid_px - full * banks;
    return {g * full + (g < rem ? g : rem), full + (g < rem ? 1u : 0u)};
}

inline uint32_t map_coord(int32_t x, uint32_t dim) {
    const int32_t d = static_cast<int32_t>(dim);
    if (x >= 0 && x < d) {
        return static_cast<uint32_t>(x);
    }
    if constexpr (c_pad_mode == PAD_REFLECT) {
        return static_cast<uint32_t>(x < 0 ? -x : 2 * (d - 1) - x);
    } else if constexpr (c_pad_mode == PAD_CIRCULAR) {
        return static_cast<uint32_t>(x < 0 ? x + d : x - d);
    } else {  // replicate (clamp)
        return x < 0 ? 0u : static_cast<uint32_t>(d - 1);
    }
}

struct MBlock {
    uint32_t n, h0, w0, valid_h, valid_w;
};

inline MBlock decode_m_block(uint32_t m_block) {
    const uint32_t h_blk = m_block % c_num_h_blks;
    const uint32_t rest = m_block / c_num_h_blks;
    const uint32_t w_blk = rest % c_num_w_blks;
    MBlock mb;
    mb.n = rest / c_num_w_blks;
    mb.h0 = h_blk * c_block_h_out;
    mb.w0 = w_blk * c_block_w_out;
    mb.valid_h = (c_out_h - mb.h0) < c_block_h_out ? (c_out_h - mb.h0) : c_block_h_out;
    mb.valid_w = (c_out_w - mb.w0) < c_block_w_out ? (c_out_w - mb.w0) : c_block_w_out;
    return mb;
}

inline uint32_t unit_m_block(uint32_t unit) { return unit / c_num_n_blocks / c_num_bands; }

// A core's units (host assignment, CT unit_stride): local unit u is flat unit first_unit + u * c_unit_stride.
// 1: consecutive units (an m-block's n-blocks back to back). num_n_blocks: the n-grouped weight multicast (host
// Plan.n_grouped) -- every core of group g owns n-block g, so its units are n-block g of consecutive m-blocks.
constexpr uint32_t c_unit_stride = get_named_compile_time_arg_val("unit_stride");
inline uint32_t unit_at(uint32_t first_unit, uint32_t local) { return first_unit + local * c_unit_stride; }

// A unit refills the window iff its (m_block, band) differs from the previous unit's on this
// core: the first unit, or whenever the (m_block, band) of the flat index changes (units are n-block fastest;
// with stride num_n_blocks every unit is a new m-block).
inline bool unit_fills_window(uint32_t unit, uint32_t local_index) {
    if constexpr (c_chunk_major && c_chunks_per_tap > 1) {
        return true;  // the window ends a unit holding its last chunk
    }
    return local_index == 0 || (unit / c_num_n_blocks) != ((unit - c_unit_stride) / c_num_n_blocks);
}

// R1 window extent of an m-block: window rows [0, need_rows) map to image rows ih_base + r, of
// which [r_a, r_b) are inside the image; window cols [c_a, c_b) are the in-image columns.
struct FillExtent {
    int32_t ih_base, iw_base;
    uint32_t need_rows, need_cols;
    uint32_t r_a, r_b, c_a, c_b;
};

inline FillExtent fill_extent(const MBlock& mb) {
    FillExtent f;
    f.ih_base = static_cast<int32_t>(mb.h0 * c_s_h) - c_pad_t;
    f.iw_base = static_cast<int32_t>(mb.w0 * c_s_w) - c_pad_l;
    f.need_rows = (mb.valid_h - 1) * c_s_h + (c_k_h - 1) * c_win_d_h + 1;
    f.need_cols = (mb.valid_w - 1) * c_s_w + (c_k_w - 1) * c_d_w + 1;
    f.c_a = f.iw_base < 0 ? static_cast<uint32_t>(-f.iw_base) : 0;
    const int32_t c_b_s = static_cast<int32_t>(c_img_w) - f.iw_base;
    f.c_b = c_b_s < 0 ? 0 : static_cast<uint32_t>(c_b_s);
    if (f.c_b > f.need_cols) {
        f.c_b = f.need_cols;
    }
    f.r_a = f.ih_base < 0 ? static_cast<uint32_t>(-f.ih_base) : 0;
    const int32_t r_b_s = static_cast<int32_t>(c_img_h) - f.ih_base;
    f.r_b = r_b_s < 0 ? 0 : static_cast<uint32_t>(r_b_s);
    if (f.r_b > f.need_rows) {
        f.r_b = f.need_rows;
    }
    if (f.r_a > f.r_b) {
        f.r_a = f.r_b;
    }
    return f;
}

// Image row of window row r (sparse rows: win_row_off), and whether it is inside the image (zeros padding: every
// window row outside the image, or with no in-image column, is a zero row the fill reads nothing for).
inline int32_t win_row_ih(const FillExtent& f, uint32_t r) { return f.ih_base + static_cast<int32_t>(win_row_off(r)); }
inline bool win_row_in(const FillExtent& f, uint32_t r) {
    if constexpr (c_win_sparse) {
        const int32_t ih = win_row_ih(f, r);
        return ih >= 0 && ih < static_cast<int32_t>(c_img_h) && f.c_a < f.c_b;
    } else {
        return r >= f.r_a && r < f.r_b && f.c_a < f.c_b;
    }
}

// TILE input (R12): the window fill fetches, per in-image window row, the input tile-rows (32
// image columns each) overlapping the in-image columns: [wt_lo, wt_hi].
struct FillTiles {
    uint32_t wt_lo, wt_hi;  // inclusive; empty when count == 0
    uint32_t count;         // untilize blocks of this fill
};

// With a non-zero padding mode every window row and column reads a (mapped) image pixel: all
// need_rows rows are fetched, and the tile range also covers the mapped out-of-bounds columns.
inline FillTiles fill_tiles(const FillExtent& f) {
    FillTiles t{0, 0, 0};
    if constexpr (c_pad_mode == PAD_ZEROS) {
        uint32_t rows_in = f.r_b - f.r_a;
        if constexpr (c_win_sparse) {
            rows_in = 0;
            for (uint32_t r = 0; r < f.need_rows; ++r) {
                rows_in += win_row_in(f, r) ? 1u : 0u;
            }
        }
        if (f.c_a < f.c_b && rows_in > 0) {
            t.wt_lo = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_a)) / 32;
            t.wt_hi = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_b) - 1) / 32;
            t.count = rows_in * (t.wt_hi - t.wt_lo + 1);
        }
    } else {
        uint32_t lo = 0xFFFFFFFFu, hi = 0;
        for (uint32_t c = 0; c < f.need_cols; ++c) {
            if (c == f.c_a && f.c_a < f.c_b) {
                c = f.c_b - 1;  // in-image run: only its ends matter
                const uint32_t a = static_cast<uint32_t>(f.iw_base + static_cast<int32_t>(f.c_a));
                lo = a < lo ? a : lo;
                hi = (a + f.c_b - f.c_a - 1) > hi ? (a + f.c_b - f.c_a - 1) : hi;
                continue;
            }
            const uint32_t m = map_coord(f.iw_base + static_cast<int32_t>(c), c_img_w);
            lo = m < lo ? m : lo;
            hi = m > hi ? m : hi;
        }
        t.wt_lo = lo / 32;
        t.wt_hi = hi / 32;
        t.count = f.need_rows * (t.wt_hi - t.wt_lo + 1);
    }
    return t;
}

// First-fill split (TILE-input window fills, host _fill_split_applies): a core's FIRST fill is read by
// both data-movement RISCs, each on its own NoC. The writer reads blocks [0, half) and the reader -- idle
// until compute untilizes that fill -- reads [half, count) into the same cb_input_tiles slots and hands
// each batch to the writer (still the sole cb_input_tiles producer) through a token page in
// cb_split_token. half is a multiple of the writer batch, so both sides cut batches at the same block
// indices. Only when the fill fits the ring (it then starts at slot 0 with no wrap).
constexpr bool c_fill_split = get_named_compile_time_arg_val("fill_split") != 0;
inline uint32_t split_half(uint32_t count, uint32_t batch) { return (count / 2 / batch) * batch; }

// ---- aten_conv2d NCHW entry (Refinement 1, host ConvGeometry.nchw, CT nchw): three phases in one program ----------
// x / out are torch's NCHW TILE tensors (tile ((n * C + c) * Ht + h / 32) * Wt + w / 32 = one channel's 32 x 32 (h, w)
// block); the core (phase B) runs unchanged on NHWC TILE scratch tensors xs [N, H, W, C] / ys [N, H_out, W_out, C_out]
// (tile ((n * H + h) * Wt + w / 32) * Ct + c / 32 = 32 pixels w of image row h x 32 channels).
//   A  x -> xs, per unit (a half / whole cube, below): the reader reads the 32 channels' slices of (n, tc * 32 + p,
//      th, tw) into one page each (zero past C); compute untilizes the 32-tile row (row h = channel x pixel block G_h),
//      tilizes each G_h and transposes it into xs tile (n, h, tw, tc); the writer writes it (Refinement 5: no RISC
//      face-row gather, conv2d_nhwc_compute.cpp nchw_phase_a).
//   B  the core: xs -> ys.
//   C  ys -> out, per unit: the reader reads the unit's ys tiles (n, ho, tw, tc) (zeros past H_out / W_out); compute
//      transposes each into DEST and pack-untilizes it as column block ho of a 32-tile-wide row-major block (page o =
//      output channel tc * 32 + o's rows), then tilizes each page into the output tile; the writer writes the unit's
//      half-tile(s) of it (one 1 KB / 2 KB transfer).
// Every DRAM transfer is a whole half-tile or tile. Units are taken dynamically (a counter semaphore per phase on the
// grid-barrier core, NCHW_UNIT_END ends a phase); the phases are separated by grid barriers (atomic increments of a
// semaphore on the first core, polled): xs is complete before any core's window fill reads it, ys before any core's
// phase C reads it.
constexpr bool c_nchw = get_named_compile_time_arg_val("nchw") != 0;

// fill_on_reader (EXPERIMENT, define FILL_ON_READER): on a reader-idle window plan (TILE input, untilize_into_window +
// tilize_from_window, no weight multicast steps, no shared fill, no first-fill split, interleaved input, one fill per
// unit) the reader (NoC0) reads every window fill's band tiles instead of the writer (NoC1), which then only stores.
// Split every fill (EXPERIMENT, define SPLIT_EVERY_FILL): on a reader-idle plan with the first-fill split the reader
// reads the second half of every fill, not only the first (the writer reads the first half and pushes, as for the first).
#ifdef SPLIT_EVERY_FILL
constexpr bool c_split_every =
    c_fill_split && get_named_compile_time_arg_val("weight_mcast") == 0 &&
    get_named_compile_time_arg_val("weight_wl") == 0 && get_named_compile_time_arg_val("untilize_into_window") != 0 &&
    get_named_compile_time_arg_val("tilize_from_window") != 0 && get_named_compile_time_arg_val("is_sharded") == 0 &&
    !c_nchw && c_fills_per_unit == 1;
#else
constexpr bool c_split_every = false;
#endif

#ifdef FILL_ON_READER
constexpr bool c_fill_on_reader =
    get_named_compile_time_arg_val("in_tiled") != 0 && get_named_compile_time_arg_val("is_window") != 0 &&
    get_named_compile_time_arg_val("untilize_into_window") != 0 &&
    get_named_compile_time_arg_val("tilize_from_window") != 0 && get_named_compile_time_arg_val("weight_mcast") == 0 &&
    get_named_compile_time_arg_val("weight_wl") == 0 && get_named_compile_time_arg_val("fill_share") == 0 &&
    !c_fill_split && get_named_compile_time_arg_val("is_sharded") == 0 && !c_nchw && c_fills_per_unit == 1;
#else
constexpr bool c_fill_on_reader = false;
#endif

// Work unit = (n, th, hf, tw, tc): image rows th * 32 + hf * 16 * k + [0, 16 * k) x 32 columns x 32 channels, k = 1
// (a half cube: faces 2 hf, 2 hf + 1 of a tile, one contiguous half-tile) or 2 (a whole cube, hf = 0: whole tiles);
// unit index over the grid [N, Ht, 2 / k, Wt, Ct] (tc fastest). k per phase is a host knob (CT nchw_k_in / nchw_k_out).
struct NchwUnit {
    uint32_t n, th, hf, tw, tc;
};

inline NchwUnit nchw_unit(uint32_t k, uint32_t ht, uint32_t wt, uint32_t ct, uint32_t halves) {
    NchwUnit u;
    u.tc = k % ct;
    k /= ct;
    u.tw = k % wt;
    k /= wt;
    u.hf = k % (2 / halves);
    k /= 2 / halves;
    u.th = k % ht;
    u.n = k / ht;
    return u;
}

// Phase-end token (Refinement 5): the reader takes units from a counter semaphore (dynamic, not round-robin) and passes
// each taken unit index to compute and to the writer in a token page; this value ends the phase.
constexpr uint32_t NCHW_UNIT_END = 0xFFFFFFFFu;

inline uint32_t nchw_units(uint32_t n, uint32_t ht, uint32_t wt, uint32_t ct, uint32_t halves) {
    return n * ht * (2 / halves) * wt * ct;
}

// Rows of the unit inside an image of h rows (0 for a half past the image's last row).
inline uint32_t nchw_unit_rows(const NchwUnit& u, uint32_t h, uint32_t halves) {
    const uint32_t r0 = u.th * 32 + u.hf * 16 * halves;
    const uint32_t cap = 16 * halves;
    return r0 >= h ? 0 : ((h - r0) < cap ? (h - r0) : cap);
}

// Byte offset of row r of a unit inside its staged / gathered slot (the slot holds the unit's half-tiles in DRAM
// order).
inline uint32_t nchw_row_off(uint32_t r, uint32_t face_row_bytes, uint32_t face_bytes) {
    return (r >> 4) * 2 * face_bytes + (r & 15) * face_row_bytes;
}

}  // namespace conv2d_nhwc
