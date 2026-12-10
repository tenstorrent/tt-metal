// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm, NCHW path (Refinement 3): compute kernel. One source for every core; runtime args (start, count):
// the core's run [start, start + count) of x's flat tile order (aten_group_norm_nchw.py).
//
// Block schedule (op_design.md, *NCHW path*). A group is a run of group_tiles tiles and a channel a run of
// plane_tiles tiles of the flat order, so the core's run splits into GROUP SEGMENTS (statistics) and CHANNEL
// SEGMENTS (normalize):
//
//   moments_block    per group segment: S1 = sum(x - p), S2 = sum((x - p)^2) over the segment's tiles (p: the
//                    group's pivot from cb_pivots): a tile's 32 SFPU rows summed lane by lane in two SFPU
//                    registers, added into row 0 of two fp32 DEST accumulator tiles (Refinement 6), collapsed to
//                    element [0][0] by the SFPU column and row sums, packed as two float32 tiles -> cb_partials
//                    (the reader gathers them to the group's root)
//   normalize_block  y = (x - p) * a + c, a = rstd * w, c = b - e * a (formed once per tile, on the SFPU) in fp32,
//                    rounded once by the packer -> cb_out. Perf 1: ONE chain over the run's held tiles (and one over
//                    its streamed tiles), its element following the channel as the tiles advance: the math thread
//                    reads the group's [p, e, rstd] from its record (cb_segs, the reader's own combine records) and
//                    the channel's [w, b] (cb_coefs) in L1 when the channel changes (the two addresses handed over
//                    once), and the SFPU routine interleaves 4 rows (load / subtract / multiply-add / store of
//                    independent rows, so no row waits on the previous one's result latency)
//
// Residency (prefix_tiles, compile-time; held = min(prefix_tiles, count) per core): the run's first `held` tiles are
// in cb_x for both passes; moments_block waits for them tile by tile (cumulative) and nothing of cb_x is popped
// until normalize_block is done with the run (resident regime: held = count). The rest of the run (streamed regime)
// arrives through the ring cb_x_ring twice, pass 1 for the moments and pass 2 for normalize, every tile popped once
// used. Every walk is split at `held`: indices below it address cb_x, the rest take the ring's front tile.
//
// Tile padding (Refinement 4): when H or W is not a multiple of 32 (compile-time last_rows / last_cols < 32), the
// tiles of a plane's last tile row / column carry padding (garbage, NaN in the goldens). Their moment update selects
// d = 0 on the padded lanes (selection, never a multiply: NaN * 0 is NaN) and their affine stores 0 there, so no
// padding enters a statistic and out's padding is zero. Lane positions come from the SFPU lane id (see
// lane_rows_left / lane_cols_left). Aligned planes compile none of it.
//
// RAW LLK, two places (helper limitations):
// - moments_block's DEST window. The two statistics are SFPU accumulators that must stay in DEST across every
//   tile of a group segment (one copy_tile + one SFPU pass per tile, one collapse + pack per segment). The chain
//   owns its dst-sync window per iteration (DestAccumulation keeps DEST only for FPU binaries) and the reduce
//   helper's accurate fp32 path reduces a float32 CB, which would put a packed d and d^2 tile per x tile through
//   L1. So this one loop calls tile_regs_* / copy_tile / sfpu_reduce / pack_tile itself.
// - Two RAW SFPI routines (below), each called as ONE SFPU pass per tile: the centred moment update and the centred
//   affine. kernel_lib has no element for either (AddUnary / SubUnary / MulUnary are one scalar op per pass, so the
//   affine alone would be four passes over every tile; there is no SFPU accumulate-into-DEST element at all). The
//   affine routine is wrapped as a chain element (the chain owns its init, DEST window, CB operations and
//   reconfig), like the engine's own raw elements; the element carries a cursor over the coefficient table, so one
//   chain covers every channel segment of the run (Perf 1: a chain per channel segment paid its init / reconfig and
//   five read_tile_value hand-overs per segment, i.e. per TILE at a one-tile plane: (2, 1280, 32, 32) normalize
//   354 -> 158 ns/tile with the interleaved routine, perf_experiments/normalize_small_planes).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;

namespace {
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_partials = get_named_compile_time_arg_val("cb_partials");
constexpr uint32_t cb_pivots = get_named_compile_time_arg_val("cb_pivots");
constexpr uint32_t cb_coefs = get_named_compile_time_arg_val("cb_coefs");
constexpr uint32_t plane_tiles = get_named_compile_time_arg_val("plane_tiles");
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr uint32_t cb_x_ring = get_named_compile_time_arg_val("cb_x_ring");
constexpr uint32_t prefix_tiles = get_named_compile_time_arg_val("prefix_tiles");
constexpr uint32_t coef_words = get_named_compile_time_arg_val("coef_words");
constexpr uint32_t cb_segs = get_named_compile_time_arg_val("cb_segs");
constexpr uint32_t seg_words = get_named_compile_time_arg_val("seg_words");
constexpr uint32_t h_tiles = get_named_compile_time_arg_val("h_tiles");
constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");
constexpr uint32_t last_rows = get_named_compile_time_arg_val("last_rows");
constexpr uint32_t last_cols = get_named_compile_time_arg_val("last_cols");
constexpr bool plane_padded = last_rows < 32 || last_cols < 32;
constexpr uint32_t plane_area = h_tiles * w_tiles;  // tiles of one (H, W) plane
// Perf ablation only (ABLATE bit 3 in aten_group_norm_nchw.py; wrong output by design): moments_block skips its
// copy / SFPU / collapse payload (every CB wait / pop, tile_regs step and pack of the partials stays); the normalize
// chains are stubbed by the same knob through CKL_ELTWISE_CHAIN_SKIP_COMPUTE (a kernel define set by the host).
constexpr bool ablate_compute = (get_named_compile_time_arg_val("ablate") & 8) != 0;

// DEST slots of moments_block: the two accumulators and the x tile.
constexpr uint32_t DST_S1 = 0;
constexpr uint32_t DST_S2 = 1;
constexpr uint32_t DST_X = 2;
}  // namespace

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
// RAW SFPI (see the file header). A tile in DEST is 32 SFPU rows of 32 lanes (dst_reg[slot * 32 + r]); one call
// walks the whole tile (VectorMode::None, as addcmul's Blackhole routine does).
constexpr uint32_t DST_TILE_SFPI_ROWS = 32;

// One tile's moments: S1 += sum(x - p), S2 += sum((x - p)^2) over its 32 SFPU rows. The rows are summed in two
// SFPU registers lane by lane (4 SFPU operations a row: load, subtract, add, multiply-add) and added once into SFPU
// row 0 of the two accumulator tiles (Refinement 6; it was a load / add / store of both accumulators per row). FIRST
// writes row 0 and zeroes rows 1..31, so DEST needs no other zeroing; the collapse (sfpu_reduce) sums every lane of
// the tile. x and p are bfloat16 values, so x - p is exact in fp32; the square and the sums round in fp32.
template <bool APPROXIMATION_MODE, bool FIRST>
inline void calculate_nchw_moments(
    const uint32_t dst_x,
    const uint32_t dst_s1,
    const uint32_t dst_s2,
    const uint32_t /*dst_out*/,
    const uint32_t p_bits) {
    const sfpi::vFloat p = Converter::as_float(p_bits);
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t o1 = dst_s1 * DST_TILE_SFPI_ROWS;
    const uint32_t o2 = dst_s2 * DST_TILE_SFPI_ROWS;
    sfpi::vFloat a1 = sfpi::dst_reg[ox] - p;
    sfpi::vFloat a2 = a1 * a1;
#pragma GCC unroll 31
    for (uint32_t r = 1; r < DST_TILE_SFPI_ROWS; ++r) {
        const sfpi::vFloat d = sfpi::dst_reg[ox + r] - p;
        a1 = a1 + d;
        a2 = d * d + a2;
    }
    if constexpr (FIRST) {
        sfpi::dst_reg[o1] = a1;
        sfpi::dst_reg[o2] = a2;
#pragma GCC unroll 31
        for (uint32_t r = 1; r < DST_TILE_SFPI_ROWS; ++r) {
            sfpi::dst_reg[o1 + r] = 0.0f;
            sfpi::dst_reg[o2 + r] = 0.0f;
        }
    } else {
        sfpi::dst_reg[o1] = sfpi::dst_reg[o1] + a1;
        sfpi::dst_reg[o2] = sfpi::dst_reg[o2] + a2;
    }
}

// Lane geometry of one SFPU row of a tile (index k = 0..31, dst_reg[slot * 32 + k]): face f = k / 8 and q = k % 8;
// its 32 lanes are 4 tile rows from (f / 2) * 16 + (q / 2) * 4 by 8 tile columns (f % 2) * 16 + (q % 2) + 2 m,
// m = 0..7, and the lane id vConstTileId = 16 * (row - first row) + 2 m.
// Rows / columns of the SFPU row k still inside a tile whose first `valid_rows` rows and `valid_cols` columns hold
// data (<= 0: none of its lanes).
inline int32_t lane_rows_left(uint32_t k, uint32_t valid_rows) {
    return static_cast<int32_t>(valid_rows) - static_cast<int32_t>(((k >> 3) >> 1) * 16 + ((k & 7) >> 1) * 4);
}
inline int32_t lane_cols_left(uint32_t k, uint32_t valid_cols) {
    return static_cast<int32_t>(valid_cols) - static_cast<int32_t>(((k >> 3) & 1) * 16 + (k & 1));
}

// v = 0 on the lanes of SFPU row k outside the valid rectangle (rows_left in 1..3: the band's lower rows; cols_left
// in 1..15: the band's right columns). Selection, so a NaN never survives.
inline void zero_padded_lanes(sfpi::vFloat& v, int32_t rows_left, int32_t cols_left) {
    if (rows_left < 4) {
        v_if(sfpi::vConstTileId >= 16 * rows_left) { v = 0.0f; }
        v_endif;
    }
    if (cols_left < 15) {  // 2 m <= 14: from 15 on every lane of the SFPU row is a valid column
        const sfpi::vInt col2 = sfpi::vConstTileId & 0xE;
        v_if(col2 >= cols_left) { v = 0.0f; }
        v_endif;
    }
}

// The moment update of a tile with padding: d = x - p on the valid lanes, 0 elsewhere (FIRST stores zeros on the
// SFPU rows without data, the accumulating form skips them).
template <bool APPROXIMATION_MODE, bool FIRST>
inline void calculate_nchw_moments_padded(
    const uint32_t dst_x,
    const uint32_t dst_s1,
    const uint32_t dst_s2,
    const uint32_t /*dst_out*/,
    const uint32_t p_bits,
    const uint32_t valid_rows,
    const uint32_t valid_cols) {
    const sfpi::vFloat p = Converter::as_float(p_bits);
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t o1 = dst_s1 * DST_TILE_SFPI_ROWS;
    const uint32_t o2 = dst_s2 * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const int32_t rows_left = lane_rows_left(k, valid_rows);
        const int32_t cols_left = lane_cols_left(k, valid_cols);
        if (rows_left > 0 && cols_left > 0) {
            sfpi::vFloat d = sfpi::dst_reg[ox] - p;
            zero_padded_lanes(d, rows_left, cols_left);
            if constexpr (FIRST) {
                sfpi::dst_reg[o1] = d;
                sfpi::dst_reg[o2] = d * d;
            } else {
                sfpi::dst_reg[o1] = sfpi::dst_reg[o1] + d;
                sfpi::dst_reg[o2] = d * d + sfpi::dst_reg[o2];
            }
        } else if constexpr (FIRST) {
            sfpi::dst_reg[o1] = 0.0f;
            sfpi::dst_reg[o2] = 0.0f;
        }
        sfpi::dst_reg++;
    }
}

// The centred affine of a tile with padding: as calculate_nchw_affine on the valid lanes, 0 on the padding.
template <bool APPROXIMATION_MODE>
inline void calculate_nchw_affine_padded(
    const uint32_t dst_in,
    const uint32_t /*dst_in1*/,
    const uint32_t /*dst_in2*/,
    const uint32_t dst_out,
    const uint32_t p_bits,
    const uint32_t e_bits,
    const uint32_t r_bits,
    const uint32_t w_bits,
    const uint32_t b_bits,
    const uint32_t valid_rows,
    const uint32_t valid_cols) {
    const sfpi::vFloat p = Converter::as_float(p_bits);
    const sfpi::vFloat e = Converter::as_float(e_bits);
    const sfpi::vFloat a = Converter::as_float(r_bits) * Converter::as_float(w_bits);
    const sfpi::vFloat c = Converter::as_float(b_bits) - e * a;
    const uint32_t oi = dst_in * DST_TILE_SFPI_ROWS;
    const uint32_t oo = dst_out * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const int32_t rows_left = lane_rows_left(k, valid_rows);
        const int32_t cols_left = lane_cols_left(k, valid_cols);
        if (rows_left > 0 && cols_left > 0) {
            sfpi::vFloat v = (sfpi::dst_reg[oi] - p) * a + c;
            zero_padded_lanes(v, rows_left, cols_left);
            sfpi::dst_reg[oo] = v;
        } else {
            sfpi::dst_reg[oo] = 0.0f;
        }
        sfpi::dst_reg++;
    }
}

// y = (x - p) * a + c with a = r * w and c = b - e * a formed once per tile on the SFPU, in place on the DEST tile the
// unary SFPU call addresses (VectorMode::None: one call walks the tile's 32 SFPU rows, at fixed offsets from its base).
// The centred form (x - p) * a + (b - (m - p) * a) of the contract: a constant group (x = p, e = 0) gives b exactly.
// Perf 1: a = r * w on the SFPU (as a scalar float product it was a soft-float call on this RISC, per tile once the
// scalars change inside a chain), and ROWS independent rows interleaved per step so the dependent load -> subtract ->
// multiply-add -> store of one row does not stall on result latency (same instructions, same arithmetic: bit-equal).
template <bool APPROXIMATION_MODE, uint32_t ROWS>
inline void calculate_nchw_affine(
    const uint32_t p_bits, const uint32_t r_bits, const uint32_t w_bits, const uint32_t e_bits, const uint32_t b_bits) {
    const sfpi::vFloat p = Converter::as_float(p_bits);
    const sfpi::vFloat a = Converter::as_float(r_bits) * Converter::as_float(w_bits);
    const sfpi::vFloat c = Converter::as_float(b_bits) - Converter::as_float(e_bits) * a;
#pragma GCC unroll 32
    for (uint32_t row = 0; row < DST_TILE_SFPI_ROWS; row += ROWS) {
        sfpi::vFloat v[ROWS];
#pragma GCC unroll 4
        for (uint32_t k = 0; k < ROWS; ++k) {
            v[k] = sfpi::dst_reg[row + k];
        }
#pragma GCC unroll 4
        for (uint32_t k = 0; k < ROWS; ++k) {
            v[k] = v[k] - p;
        }
#pragma GCC unroll 4
        for (uint32_t k = 0; k < ROWS; ++k) {
            v[k] = v[k] * a + c;
        }
#pragma GCC unroll 4
        for (uint32_t k = 0; k < ROWS; ++k) {
            sfpi::dst_reg[row + k] = v[k];
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
// The valid rows / columns of flat tile t (32 x 32 unless it is in its plane's last tile row / column).
ALWI uint32_t tile_valid_rows(uint32_t t) { return (t % plane_area) / w_tiles == h_tiles - 1 ? last_rows : 32; }
ALWI uint32_t tile_valid_cols(uint32_t t) { return (t % w_tiles) == w_tiles - 1 ? last_cols : 32; }

// One SFPU pass of the moment update (moments_block's raw loop calls it per tile); flat tile t picks the padded
// form when it holds padding.
template <bool FIRST>
ALWI void moments_tile(uint32_t p_bits, uint32_t t) {
    if constexpr (plane_padded) {
        const uint32_t valid_rows = tile_valid_rows(t);
        const uint32_t valid_cols = tile_valid_cols(t);
        if (valid_rows < 32 || valid_cols < 32) {
            MATH((SFPU_TERNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_nchw_moments_padded,
                (APPROX, FIRST),
                DST_X,
                DST_S1,
                DST_S2,
                DST_S1,
                VectorMode::None,
                p_bits,
                valid_rows,
                valid_cols)));
            return;
        }
    }
    MATH((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_nchw_moments,
        (APPROX, FIRST),
        DST_X,
        DST_S1,
        DST_S2,
        DST_S1,
        VectorMode::None,
        p_bits)));
}

// Rows of the affine routine in flight per step (calculate_nchw_affine).
constexpr uint32_t AFFINE_ROWS_IN_FLIGHT = 4;

// The scalars of flat tile t on the math thread, tiles visited in increasing order: the group's [p, e, rstd] from its
// record (cb_segs: seg_words words per group segment of the run, [pivot, e, rstd, mean]) and the channel's [w, b]
// (cb_coefs: coef_words words per channel segment of the run). A group is whole channels, so both change only where
// the channel does.
struct CoefCursor {
    uint32_t segs_addr = 0;  // L1 byte address of the run's first group record
    uint32_t g_first = 0;    // the run's first group
    uint32_t entry = 0;      // L1 byte address of the current channel segment's [w, b]
    uint32_t seg_end = 0;    // flat index one past the current channel segment
    uint32_t p = 0, e = 0, r = 0, w = 0, b = 0;
    ALWI void load(uint32_t t) {
        auto* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            segs_addr + (t / group_tiles - g_first) * seg_words * sizeof(uint32_t));
        p = g[0];
        e = g[1];
        r = g[2];
        auto* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry);
        w = c[0];
        b = c[1];
    }
    // Position at flat tile first_t of the run that starts at run_start.
    ALWI void begin(uint32_t segs_addr_, uint32_t table_addr, uint32_t run_start, uint32_t first_t) {
        segs_addr = segs_addr_;
        g_first = run_start / group_tiles;
        entry = table_addr + (first_t / plane_tiles - run_start / plane_tiles) * coef_words * sizeof(uint32_t);
        seg_end = (first_t / plane_tiles + 1) * plane_tiles;
        load(first_t);
    }
    ALWI void advance_to(uint32_t t) {
        if (t >= seg_end) {
            do {
                entry += coef_words * sizeof(uint32_t);
                seg_end += plane_tiles;
            } while (t >= seg_end);
            load(t);
        }
    }
};

// The centred affine as a chain element over a run's tiles from flat index `first` on (the chain's iteration index i
// counts from it; eltwise_chain takes its elements by value, so each chain gets its own element, positioned at its
// first tile); the cursor switches the scalars when the channel changes, on the math thread only (the unpacker and
// packer never need them). A tile with padding takes the padded form.
template <ckl::Dst Slot>
struct CentredAffine : ckl::UnaryOp<CentredAffine<Slot>, Slot> {
    uint32_t first;
    mutable CoefCursor cur;
    ALWI CentredAffine(uint32_t segs_addr, uint32_t table_addr, uint32_t run_start, uint32_t first_) noexcept :
        first(first_) {
        MATH(cur.begin(segs_addr, table_addr, run_start, first_));
    }
    static ALWI void init() { addcmul_tile_init(); }  // the plain SFPU address mode
    ALWI void exec(uint32_t i, uint32_t slot_offset) const {
        const uint32_t slot = ckl::to_u32(Slot) + slot_offset;
        const uint32_t t = first + i;
        MATH(cur.advance_to(t));
        if constexpr (plane_padded) {
            const uint32_t valid_rows = tile_valid_rows(t);
            const uint32_t valid_cols = tile_valid_cols(t);
            if (valid_rows < 32 || valid_cols < 32) {
                MATH((SFPU_TERNARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    calculate_nchw_affine_padded,
                    (APPROX),
                    slot,
                    slot,
                    slot,
                    slot,
                    VectorMode::None,
                    cur.p,
                    cur.e,
                    cur.r,
                    cur.w,
                    cur.b,
                    valid_rows,
                    valid_cols)));
                return;
            }
        }
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_nchw_affine,
            (APPROX, AFFINE_ROWS_IN_FLIGHT),
            slot,
            VectorMode::None,
            cur.p,
            cur.r,
            cur.w,
            cur.e,
            cur.b)));
    }
};
}  // namespace

void kernel_main() {
    const uint32_t start = get_arg_val<uint32_t>(::aten_group_norm::nchw::compute_rt::START);
    const uint32_t count = get_arg_val<uint32_t>(::aten_group_norm::nchw::compute_rt::COUNT_TILES);
    const uint32_t end = start + count;
    const uint32_t g_first = start / group_tiles;
    const uint32_t num_group_segments = (end - 1) / group_tiles - g_first + 1;
    const uint32_t held = count < prefix_tiles ? count : prefix_tiles;  // run tiles resident in cb_x

    compute_kernel_hw_startup(cb_x, cb_out);
    DataflowBuffer x_tiles(cb_x);
    DataflowBuffer out_tiles(cb_out);

    // ---------------- moments_block, per group segment ----------------
    {
        MaybeDeviceZoneScope("cp_moments");
        cb_wait_front(cb_pivots, 1);
        pack_reconfig_data_format(cb_partials);
        uint32_t done = 0;  // tiles of the run consumed so far
        for (uint32_t k = 0; k < num_group_segments; ++k) {
            const uint32_t seg_begin = (g_first + k) * group_tiles > start ? (g_first + k) * group_tiles : start;
            const uint32_t seg_end = (g_first + k + 1) * group_tiles < end ? (g_first + k + 1) * group_tiles : end;
            const uint32_t p_bits = read_tile_value(cb_pivots, 0, k);
            copy_tile_to_dst_init_short(done < held ? cb_x : cb_x_ring);
            addcmul_tile_init();
            tile_regs_acquire();
            for (uint32_t t = seg_begin; t < seg_end; ++t, ++done) {
                if (done < held) {
                    cb_wait_front(cb_x, done + 1);
                    if constexpr (!ablate_compute) {
                        copy_tile(cb_x, done, DST_X);
                    }
                } else {
                    if (done == held && t != seg_begin) {
                        copy_tile_to_dst_init_short(cb_x_ring);
                        addcmul_tile_init();
                    }
                    cb_wait_front(cb_x_ring, 1);
                    if constexpr (!ablate_compute) {
                        copy_tile(cb_x_ring, 0, DST_X);
                    }
                    cb_pop_front(cb_x_ring, 1);
                }
                if constexpr (!ablate_compute) {
                    if (t == seg_begin) {
                        moments_tile<true>(p_bits, t);
                    } else {
                        moments_tile<false>(p_bits, t);
                    }
                }
            }
            // Collapse each accumulator to element [0][0]: column sums onto row 0, then row 0 onto its column 0.
            if constexpr (!ablate_compute) {
                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(DST_S1);
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(DST_S1);
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(DST_S2);
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(DST_S2);
            }
            tile_regs_commit();
            cb_reserve_back(cb_partials, 2);
            tile_regs_wait();
            pack_tile(DST_S1, cb_partials);
            pack_tile(DST_S2, cb_partials);
            tile_regs_release();
            cb_push_back(cb_partials, 2);
        }
        cb_pop_front(cb_pivots, 1);
    }

    // ---------------- normalize_block, over the run ----------------
    {
        MaybeDeviceZoneScope("cp_coefs_wait");
        cb_wait_front(cb_coefs, 1);
        cb_wait_front(cb_segs, 1);
    }
    {
        MaybeDeviceZoneScope("cp_normalize");
        // The group records' and the [w, b] table's L1 addresses, handed to the math and pack threads once.
        const uint32_t segs_addr = get_tile_address(cb_segs, 0);
        const uint32_t table_addr = get_tile_address(cb_coefs, 0);
        if (held > 0) {
            // Held tiles: indexed from the run's first one (waited for during moments_block, popped at the end).
            ckl::eltwise_chain(
                ckl::IterationShape::tiles(held),
                ckl::CopyTile<ckl::input(
                    cb_x,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Block,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Offset)>{x_tiles, 0},
                CentredAffine<ckl::Dst::D0>(segs_addr, table_addr, start, start),
                ckl::PackTile<ckl::output(cb_out)>{out_tiles});
        }
        if (count > held) {
            // Streamed tiles (pass 2): the ring's front tile each step, waited for and popped one at a time.
            DataflowBuffer ring_tiles(cb_x_ring);
            ckl::eltwise_chain(
                ckl::IterationShape::tiles(count - held),
                ckl::CopyTile<ckl::input(cb_x_ring, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile)>{ring_tiles},
                CentredAffine<ckl::Dst::D0>(segs_addr, table_addr, start, start + held),
                ckl::PackTile<ckl::output(cb_out)>{out_tiles});
        }
    }
    cb_pop_front(cb_segs, 1);
    cb_pop_front(cb_coefs, 1);
    cb_pop_front(cb_x, held);
}
