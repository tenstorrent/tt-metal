// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_pool shared kernel definitions: the compile-time-arg layout shared by the reader, compute and writer
// (aten_pool_program_descriptor.py `shared_ct_args`), and the block decode `unit -> (planes, band, chunk)` with its
// input footprint. One decode for all three kernels, so their per-block push/wait counts agree by construction.
//
// Include after the kernel's API header (get_compile_time_arg_val must be visible).

#pragma once

#include <cstdint>

#include "aten_pool_args.hpp"

namespace aten_pool {

constexpr uint32_t TILE = 32;

// ---- CB indices ----
constexpr uint32_t cb_in_tiles = get_compile_time_arg_val(shared_ct::CB_IN_TILES);        // reader -> P1
constexpr uint32_t cb_cols_rm = get_compile_time_arg_val(shared_ct::CB_COLS_RM);          // P1 -> P2 (alias group A)
constexpr uint32_t cb_wpool_tiles = get_compile_time_arg_val(shared_ct::CB_WPOOL_TILES);  // P2 -> P2b
constexpr uint32_t cb_wpool_rm = get_compile_time_arg_val(shared_ct::CB_WPOOL_RM);        // P2b -> P3 (alias group A)
constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(shared_ct::CB_OUT_TILES);      // P3 -> writer

// ---- geometry ----
constexpr uint32_t H = get_compile_time_arg_val(shared_ct::H);
constexpr uint32_t W = get_compile_time_arg_val(shared_ct::W);
constexpr uint32_t OH = get_compile_time_arg_val(shared_ct::OH);
constexpr uint32_t OW = get_compile_time_arg_val(shared_ct::OW);
constexpr uint32_t kH = get_compile_time_arg_val(shared_ct::KH);
constexpr uint32_t kW = get_compile_time_arg_val(shared_ct::KW);
constexpr uint32_t sH = get_compile_time_arg_val(shared_ct::SH);
constexpr uint32_t sW = get_compile_time_arg_val(shared_ct::SW);
constexpr uint32_t pT = get_compile_time_arg_val(shared_ct::PT);
constexpr uint32_t pL = get_compile_time_arg_val(shared_ct::PL);
constexpr uint32_t dH = get_compile_time_arg_val(shared_ct::DH);
constexpr uint32_t dW = get_compile_time_arg_val(shared_ct::DW);
constexpr uint32_t planes = get_compile_time_arg_val(shared_ct::PLANES);  // output planes (2-D: N*C; 3-D: N*C*OD)

// ---- block knobs (host-solved; op_design.md Work Distribution) ----
// Plane sections per block in every block-sized CB: 2-D, BLOCK_PLANES planes (one output plane each); 3-D (depth fold),
// the kD depth taps of one output plane.
constexpr uint32_t block_planes = get_compile_time_arg_val(shared_ct::BLOCK_PLANES);
constexpr uint32_t block_out_h_tiles = get_compile_time_arg_val(shared_ct::BLOCK_OUT_H_TILES);
constexpr uint32_t block_out_w_tiles = get_compile_time_arg_val(shared_ct::BLOCK_OUT_W_TILES);
constexpr uint32_t block_in_h_tiles =
    get_compile_time_arg_val(shared_ct::BLOCK_IN_H_TILES);  // nominal footprint tile rows (max over blocks)
constexpr uint32_t block_in_w_tiles =
    get_compile_time_arg_val(shared_ct::BLOCK_IN_W_TILES);  // nominal footprint tile columns
constexpr uint32_t pre_tile_rows_h =
    get_compile_time_arg_val(shared_ct::PRE_TILE_ROWS_H);  // identity tile-rows before the H footprint
constexpr uint32_t post_tile_rows_h =
    get_compile_time_arg_val(shared_ct::POST_TILE_ROWS_H);  // identity tile-rows after the H footprint
constexpr uint32_t pre_tile_rows_w = get_compile_time_arg_val(shared_ct::PRE_TILE_ROWS_W);
constexpr uint32_t post_tile_rows_w = get_compile_time_arg_val(shared_ct::POST_TILE_ROWS_W);
constexpr uint32_t alias_pages =
    get_compile_time_arg_val(shared_ct::ALIAS_PAGES);  // alias group A in cb_cols_rm pages (its fifo size)
constexpr uint32_t in_page_bytes = get_compile_time_arg_val(shared_ct::IN_PAGE_BYTES);
constexpr uint32_t out_page_bytes = get_compile_time_arg_val(shared_ct::OUT_PAGE_BYTES);
// Read batch: in_rows_per_batch input tile rows of one plane (block_in_w_tiles pages each, row-major in cb_in_tiles), a
// divisor of block_in_h_tiles.
constexpr uint32_t in_rows_per_batch = get_compile_time_arg_val(shared_ct::IN_ROWS_PER_BATCH);
constexpr uint32_t in_rows_in_flight =
    get_compile_time_arg_val(shared_ct::IN_ROWS_IN_FLIGHT);  // cb_in_tiles depth, in input tile rows
// Refinement 3 (streaming): when a read batch is less than a plane's footprint, P1 and P2 run per batch as it lands
// (P1 writes the batch's column block of every cb_cols_rm row, P2 folds the batch's W-pooled tiles); P2b and P3 follow
// once per block. Otherwise each pass runs once per block.
constexpr bool streaming = in_rows_per_batch < block_in_h_tiles;
constexpr uint32_t batch_pages = in_rows_per_batch * block_in_w_tiles;
constexpr uint32_t batches_per_plane = block_in_h_tiles / in_rows_per_batch;

// ---- edges (Refinement 1): every value is 0 on a tile-aligned plane with inside windows ----
constexpr uint32_t in_w_valid_rows =
    get_compile_time_arg_val(shared_ct::IN_W_VALID_ROWS);  // W % 32: P1 masks rows >= it (last tile column)
constexpr uint32_t in_h_valid_rows =
    get_compile_time_arg_val(shared_ct::IN_H_VALID_ROWS);  // H % 32: P2b masks rows >= it (last tile row)
constexpr bool fill_identity_w =
    get_compile_time_arg_val(shared_ct::FILL_IDENTITY_W) != 0;  // cb_cols_rm non-data tile-rows hold -inf
constexpr bool fill_identity_h =
    get_compile_time_arg_val(shared_ct::FILL_IDENTITY_H) != 0;  // cb_wpool_rm non-data tile-rows hold -inf
constexpr uint32_t out_valid_rows =
    get_compile_time_arg_val(shared_ct::OUT_VALID_ROWS);  // OH % 32: P3 zeroes rows >= it (last tile row)
constexpr uint32_t out_valid_cols =
    get_compile_time_arg_val(shared_ct::OUT_VALID_COLS);  // OW % 32: P3 zeroes cols >= it (last tile col)

// ---- variant (Refinement 2): every value is 0 for MAX_BF16, which compiles the Refinement 1 code path ----
constexpr bool value_32bit =
    get_compile_time_arg_val(shared_ct::VALUE_32BIT) != 0;  // float32 / int32 values: 32-bit DEST, Int32 CBs
constexpr bool int_values = get_compile_time_arg_val(shared_ct::INT_VALUES) != 0;  // int32 values: signed-integer order
constexpr bool with_indices =
    get_compile_time_arg_val(shared_ct::WITH_INDICES) != 0;  // carry and write torch's int32 indices
constexpr uint32_t cb_wpool_idx_tiles =
    get_compile_time_arg_val(shared_ct::CB_WPOOL_IDX_TILES);  // P2 -> P2b: W-pooled indices
constexpr uint32_t cb_wpool_idx_rm =
    get_compile_time_arg_val(shared_ct::CB_WPOOL_IDX_RM);  // P2b -> P3: RM rows of indices
constexpr uint32_t cb_out_idx_tiles =
    get_compile_time_arg_val(shared_ct::CB_OUT_IDX_TILES);  // P3 -> writer: output indices
constexpr uint32_t alias_pages_wpool =
    get_compile_time_arg_val(shared_ct::ALIAS_PAGES_WPOOL);  // alias group A in cb_wpool_rm pages
constexpr uint32_t idx_page_bytes = get_compile_time_arg_val(shared_ct::IDX_PAGE_BYTES);
// ---- trimmed reads (Refinement 3, lamp L7): 0 = read whole tiles ----
// x's last tile row holds H%32 <= 16 valid rows (faces 0-1 only) / its last tile column W%32 <= 16 valid columns (faces
// 0 and 2 only): the reader skips the padding faces. Their L1 bytes stay stale; P1 / P2b select the identity over every
// row / column past W / H, so they never enter a window.
constexpr bool trim_last_row = get_compile_time_arg_val(shared_ct::TRIM_LAST_ROW) != 0;
constexpr bool trim_last_col = get_compile_time_arg_val(shared_ct::TRIM_LAST_COL) != 0;
constexpr uint32_t read_batches_on_wire =
    get_compile_time_arg_val(shared_ct::READ_BATCHES_ON_WIRE);  // issued, not landed (<= the ring depth)
// ---- depth fold (Refinement 4, regime depth_fold, nd = 3): 2-D passes depth_fold = 0, D = OD = kD = sD = dD = 1 ----
// A block is one output plane (n, c, od). Its sections are the depth taps e of od's window that lie inside x, compacted
// to a prefix (input planes dD apart); P3 folds the H taps of every section, in order (torch's (d, h, w) order).
constexpr bool depth_fold = get_compile_time_arg_val(shared_ct::DEPTH_FOLD) != 0;
constexpr uint32_t D = get_compile_time_arg_val(shared_ct::D);
constexpr uint32_t OD = get_compile_time_arg_val(shared_ct::OD);
constexpr uint32_t kD = get_compile_time_arg_val(shared_ct::KD);
constexpr uint32_t sD = get_compile_time_arg_val(shared_ct::SD);
constexpr uint32_t pD = get_compile_time_arg_val(shared_ct::PD);
constexpr uint32_t dD = get_compile_time_arg_val(shared_ct::DD);
// ---- average (Refinement 5, variants AVG_BF16 / AVG_F32): all 0 for max ----
// The fold sums the taps in float32 (32-bit DEST; absent taps are 0), then P2 multiplies each W sum by 1/Dw(j) and P3
// each H(-D) sum by 1/(Dh(i) Dd(od)), or by the override's reciprocal (P3 only); AVG_BF16 is rounded to nearest even.
constexpr bool avg_mode = get_compile_time_arg_val(shared_ct::AVG) != 0;
constexpr bool count_include_pad =
    get_compile_time_arg_val(shared_ct::COUNT_INCLUDE_PAD) != 0;  // divisors count the padding in [-p, n + p)
constexpr uint32_t override_recip_bits =
    get_compile_time_arg_val(shared_ct::OVERRIDE_RECIP_BITS);  // float32 bits of 1/divisor_override, or 0
// ---- avg chunking (Refinement 6): taps gathered into DEST per SFPU pass (2 = one pass per tap); 0 for max ----
constexpr uint32_t avg_taps_per_pass = get_compile_time_arg_val(shared_ct::AVG_TAPS_PER_PASS);
// ---- identity rows once (Refinement 6): cb_cols_rm / cb_wpool_rm have their own bytes (alias_pages /
// alias_pages_wpool are then their blocks), so the identity tile-rows a core packs in its first block stay in place for
// the later ones ----
constexpr bool identity_rows_once = get_compile_time_arg_val(shared_ct::IDENTITY_ROWS_ONCE) != 0;
// ---- adaptive pools (Refinement 7): all 0 for max / avg ----
// An adaptive axis whose bins are clipped uniform windows arrives as such (k, s, p = 0, d = 1). A ragged one (regime
// ragged_restride) arrives as k = its largest bin, s = 1, p = 0, d = 1: its footprint comes from the bins
// [adaptive_start(i), adaptive_end(i)), and the writer re-strides its RM buffer (P1's cb_cols_rm for W, P2b's
// cb_wpool_rm for H) into a copy the gather pass reads with pitch 1: an output tile holding m outputs owns 32 k rows
// of the copy, tap b of its output q at row b m + q (a short bin's taps past its end are identity rows).
constexpr bool ragged_h = get_compile_time_arg_val(shared_ct::RAGGED_H) != 0;
constexpr bool ragged_w = get_compile_time_arg_val(shared_ct::RAGGED_W) != 0;
constexpr bool ragged_d =
    get_compile_time_arg_val(shared_ct::RAGGED_D) != 0;  // a block's sections: its output depth's bin
// Adaptive bins never reach outside x, so a window's first tap is its start: the fold state's index already is
// torch's start index wherever no later tap replaced it (no START fix-up).
constexpr bool adaptive = get_compile_time_arg_val(shared_ct::ADAPTIVE) != 0;
constexpr uint32_t cb_cols_rs =
    get_compile_time_arg_val(shared_ct::CB_COLS_RS);  // writer -> P2: cb_cols_rm re-strided (ragged W)
constexpr uint32_t cb_wpool_rs =
    get_compile_time_arg_val(shared_ct::CB_WPOOL_RS);  // writer -> P3: cb_wpool_rm re-strided (ragged H)
constexpr uint32_t cb_wpool_idx_rs =
    get_compile_time_arg_val(shared_ct::CB_WPOOL_IDX_RS);  // writer -> P3: cb_wpool_idx_rm re-strided
constexpr uint32_t rs_tile_rows_w =
    get_compile_time_arg_val(shared_ct::RS_TILE_ROWS_W);  // tile-rows per section of cb_cols_rs
constexpr uint32_t rs_tile_rows_h =
    get_compile_time_arg_val(shared_ct::RS_TILE_ROWS_H);  // tile-rows per section of cb_wpool_rs
// ---- global window (Refinement 8, regime global_window): all 0 elsewhere ----
// An average whose every pooled window is the whole plane (2-D, H, W <= 16). A block is one packed tile of
// gw_planes_per_tile plane slots: slot s sits in face s / gw_slots_per_face at face row (s % gw_slots_per_face) *
// gw_slot_rows and holds its plane's H valid face rows (16 elements each, the columns past W x's tile padding); the
// slot rows past H are 0 (the reader zeroes its ring once and never writes them). The compute packs one values tile per
// block (slot s's average at face 0 row s, column 0); the writer places each value at (0, 0) of a zeroed output tile.
constexpr bool global_window = get_compile_time_arg_val(shared_ct::GLOBAL_WINDOW) != 0;
// (Elsewhere the divisors below are 1 / 16, not the host's 0s: the global_window code is compiled in every program.)
constexpr uint32_t gw_slot_rows =
    global_window ? get_compile_time_arg_val(shared_ct::GW_SLOT_ROWS) : 16;  // face rows per slot: 4, 8, 16
constexpr uint32_t gw_planes_per_tile =
    global_window ? get_compile_time_arg_val(shared_ct::GW_PLANES_PER_TILE) : 4;  // 4 * 16 / gw_slot_rows
constexpr uint32_t cb_gw_plane_slots =
    get_compile_time_arg_val(shared_ct::CB_GW_PLANE_SLOTS);  // reader -> compute: packed plane slots
constexpr uint32_t cb_gw_values =
    get_compile_time_arg_val(shared_ct::CB_GW_VALUES);  // compute -> writer: one values tile per block
constexpr uint32_t cb_gw_out_staging =
    get_compile_time_arg_val(shared_ct::CB_GW_OUT_STAGING);  // writer only: zeroed output tiles
constexpr uint32_t gw_in_tiles_in_flight =
    get_compile_time_arg_val(shared_ct::GW_IN_TILES_IN_FLIGHT);  // cb_gw_plane_slots depth, in blocks
constexpr uint32_t gw_read_tiles_on_wire =
    get_compile_time_arg_val(shared_ct::GW_READ_TILES_ON_WIRE);  // blocks issued, not landed (<= the depth)
constexpr uint32_t gw_out_slots =
    global_window ? get_compile_time_arg_val(shared_ct::GW_OUT_SLOTS) : 1;  // zeroed output tiles (a ring)
constexpr bool gw_zero_first =
    get_compile_time_arg_val(shared_ct::GW_ZERO_FIRST) != 0;  // zero bodies first, first face rows per value
// With gw_zero_first: the reader (NoC0) writes the zero bodies of its core's planes i with i % it == 0 (0: none).
constexpr uint32_t gw_reader_body_stride = get_compile_time_arg_val(shared_ct::GW_READER_BODY_STRIDE);
constexpr uint32_t cb_gw_zero_body =
    get_compile_time_arg_val(shared_ct::CB_GW_ZERO_BODY);  // reader only: the zero tile its bodies copy
// ---- packed index (Refinement 9; MAX_BF16_IDX where the plane's flat indices fit 16 bits): 0 elsewhere ----
// P2 packs each W-pooled element's flat index into the low half of its 32-bit value word (a bfloat16 value leaves it
// 0), so P2b transposes and P3 gathers one tile per position instead of a value and an index tile, and the index CBs
// cb_wpool_idx_tiles / cb_wpool_idx_rm are not allocated.
constexpr bool packed_index = get_compile_time_arg_val(shared_ct::PACKED_INDEX) != 0;
// ---- output order (Refinement 9): 0 = row-major in every block ----
// The DRAM banks the output's pages interleave over (page g in bank g % out_rot_banks). P3 and the writer visit each
// output plane's block tiles starting at tile out_rotation(plane, ...) (out_rotation), so the cores writing their
// planes' tiles at the same moment spread over the banks: unrotated, every core's q-th tile of a 4-page plane is page
// 4 plane + q, in 2 of 8 banks.
constexpr uint32_t out_rot_banks = get_compile_time_arg_val(shared_ct::OUT_ROT_BANKS);
constexpr uint32_t num_shared_ct_args = shared_ct::COUNT;
constexpr uint32_t gw_face_dim = 16;  // a plane slot lives in one tile face
constexpr uint32_t gw_slots_per_face = global_window ? gw_face_dim / gw_slot_rows : 1;
static_assert(
    !global_window || ((gw_slot_rows == 4 || gw_slot_rows == 8 || gw_slot_rows == 16) && H <= gw_slot_rows &&
                       W <= gw_face_dim && gw_planes_per_tile == 4 * gw_slots_per_face),
    "global_window: a plane slot is 4, 8 or 16 rows of one face");
static_assert(!depth_fold || block_planes == kD, "a depth-fold block holds kD sections");
constexpr uint32_t plane_step = depth_fold ? dD : 1;  // input planes between consecutive sections
// 32-bit DEST: 32-bit values, indices, or float32 partial sums (avg).
constexpr bool dest_32bit = value_32bit || with_indices || avg_mode;
constexpr bool has_divisor_override = override_recip_bits != 0;
// The index travels in its own tiles (cb_wpool_idx_tiles / cb_wpool_idx_rm), unless packed into the value words.
constexpr bool idx_tiles = with_indices && !packed_index;
static_assert(
    !packed_index || (with_indices && !value_32bit && !avg_mode && !ragged_w && !ragged_h && kW <= 4),
    "packed_index: MAX_BF16_IDX on uniform axes, one P2 pass per W-pooled tile");

// ---- derived ----
constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

constexpr uint32_t tensor_in_h_tiles = div_up(H, TILE);
constexpr uint32_t tensor_in_w_tiles = div_up(W, TILE);
constexpr uint32_t tensor_out_h_tiles = div_up(OH, TILE);
constexpr uint32_t tensor_out_w_tiles = div_up(OW, TILE);
constexpr uint32_t num_bands = div_up(tensor_out_h_tiles, block_out_h_tiles);
constexpr uint32_t num_chunks = div_up(tensor_out_w_tiles, block_out_w_tiles);

// global_window (Refinement 8): byte layout of a packed tile in x's page format (the values tile and the output tiles
// share it: an average's output has x's dtype). A face row is 16 elements; plane slot s starts at gw_slot_offset(s).
constexpr uint32_t gw_face_row_bytes = gw_face_dim * (in_page_bytes / (TILE * TILE));
constexpr uint32_t gw_face_bytes = gw_face_dim * gw_face_row_bytes;
constexpr uint32_t gw_slot_offset(uint32_t s) {
    return (s / gw_slots_per_face) * gw_face_bytes + (s % gw_slots_per_face) * gw_slot_rows * gw_face_row_bytes;
}
static_assert(!global_window || out_page_bytes == in_page_bytes, "global_window: an average keeps x's dtype");
// gw_zero_first: an output tile is written as its head (the first face rows up to a 64-B DRAM burst: (0, 0) and zeros)
// and its zero body (the rest), two writes to disjoint bytes.
constexpr uint32_t gw_head_bytes =
    (gw_face_row_bytes + GW_HEAD_QUANTUM_BYTES - 1) / GW_HEAD_QUANTUM_BYTES * GW_HEAD_QUANTUM_BYTES;
// gw_zero_first: does the reader write plane i's zero body (else the writer)?
constexpr bool gw_reader_writes_body(uint32_t i) {
    return gw_zero_first && gw_reader_body_stride > 0 &&
           i % (gw_reader_body_stride > 0 ? gw_reader_body_stride : 1) == 0;
}

// RM buffer tile-rows per plane section: pre identity rows, the footprint, post identity rows.
constexpr uint32_t block_cols_rm_tile_rows = pre_tile_rows_w + block_in_w_tiles + post_tile_rows_w;
constexpr uint32_t block_wpool_rm_tile_rows = pre_tile_rows_h + block_in_h_tiles + post_tile_rows_h;
constexpr uint32_t cols_rm_pages = block_planes * block_cols_rm_tile_rows * block_in_h_tiles;
constexpr uint32_t wpool_rm_pages = block_planes * block_wpool_rm_tile_rows * block_out_w_tiles;
static_assert(alias_pages >= cols_rm_pages && alias_pages_wpool >= wpool_rm_pages, "alias group A is too small");
static_assert(block_in_h_tiles % in_rows_per_batch == 0, "a read batch is a divisor of the footprint's tile rows");
// Ragged axes (Refinement 7): the re-strided copies, rows as long as their sources'.
constexpr uint32_t cols_rs_pages = block_planes * rs_tile_rows_w * block_in_h_tiles;
constexpr uint32_t wpool_rs_pages = block_planes * rs_tile_rows_h * block_out_w_tiles;
static_assert(!ragged_w || (post_tile_rows_w > 0 && fill_identity_w), "ragged W: the re-stride's identity tile-row");
static_assert(!ragged_h || (post_tile_rows_h > 0 && fill_identity_h), "ragged H: the re-stride's identity tile-row");

// torch's adaptive bin i of an axis of input size n, output size o: [floor(i n / o), ceil((i + 1) n / o)).
constexpr uint32_t adaptive_start(uint32_t i, uint32_t n, uint32_t o) { return i * n / o; }
constexpr uint32_t adaptive_end(uint32_t i, uint32_t n, uint32_t o) { return ((i + 1) * n + o - 1) / o; }

// float32 bits of 1/d, correctly rounded (ties to even), for 0 < d < 2^31: integer long division, so it serves as a
// constant expression (the interior divisor) and at runtime (the edge windows' divisors). Mirrors
// aten_pool_program_descriptor.py recip_bits().
constexpr uint32_t recip_bits(uint32_t m) {
    uint32_t e = 0;  // floor(log2 m)
    while ((m >> (e + 1)) != 0) {
        ++e;
    }
    if ((m & (m - 1)) == 0) {
        return (127 - e) << 23;
    }
    // 1/m = 2^-(e+1) * (2^(e+1) / m), the second factor in (1, 2): its leading 1, then 23 bits, then the rounding.
    uint32_t rem = (1u << (e + 1)) - m;
    uint32_t q = 1;
    for (uint32_t b = 0; b < 23; ++b) {
        rem <<= 1;
        q <<= 1;
        if (rem >= m) {
            rem -= m;
            q |= 1;
        }
    }
    if (2 * rem > m || (2 * rem == m && (q & 1))) {
        ++q;
    }
    if ((q >> 24) != 0) {
        return (127 - e) << 23;
    }
    return ((127 - (e + 1)) << 23) | (q & 0x7FFFFF);
}
static_assert(recip_bits(1) == 0x3F800000 && recip_bits(3) == 0x3EAAAAAB && recip_bits(9) == 0x3DE38E39, "recip_bits");

// The average's divisor along one pooled axis (input size n, output size o, kernel k, stride s, padding p; avg has no
// dilation): torch's element count of window i, its [i s - p, i s - p + k) clipped to [-p, n + p) with
// count_include_pad (the padding counts, the ceil_mode overhang does not), else to [0, n) (the real elements).
// `ragged` (Refinement 7, a ragged adaptive axis; k = its largest bin): the size of adaptive bin i, and no tile is
// assumed full (every tile takes the per-row path).
template <uint32_t n, uint32_t o, uint32_t k, uint32_t s, uint32_t p, bool ragged = false>
struct AvgAxis {
    static constexpr uint32_t kernel = k;
    static constexpr int32_t lo_lim = count_include_pad ? -static_cast<int32_t>(p) : 0;
    static constexpr int32_t hi_lim = static_cast<int32_t>(count_include_pad ? n + p : n);
    // Windows i in [full_lo, full_hi] count all k taps (full_hi < full_lo: none).
    static constexpr uint32_t full_lo = count_include_pad ? 0 : (p + s - 1) / s;
    static constexpr int32_t full_hi_num = hi_lim + static_cast<int32_t>(p) - static_cast<int32_t>(k);
    static constexpr int32_t full_hi = full_hi_num < 0 ? -1 : full_hi_num / static_cast<int32_t>(s);

    static uint32_t divisor(uint32_t i) {
        if constexpr (ragged) {
            return i < o ? adaptive_end(i, n, o) - adaptive_start(i, n, o) : 1;  // past o: any non-zero
        }
        int32_t a = static_cast<int32_t>(i * s) - static_cast<int32_t>(p);
        int32_t b = a + static_cast<int32_t>(k);
        if (b > hi_lim) {
            b = hi_lim;
        }
        if (a < lo_lim) {
            a = lo_lim;
        }
        return b > a ? static_cast<uint32_t>(b - a) : 1;  // past o (tile padding, zeroed later): any non-zero
    }
    // Every valid window of the 32 starting at row0 counts all k taps.
    static bool full_tile(uint32_t row0) {
        if constexpr (ragged) {
            return false;
        }
        const uint32_t last = row0 + TILE - 1 < o - 1 ? row0 + TILE - 1 : o - 1;
        return row0 >= full_lo && static_cast<int32_t>(last) <= full_hi;
    }
};
using AvgAxisH = AvgAxis<H, OH, kH, sH, pT, ragged_h>;
using AvgAxisW = AvgAxis<W, OW, kW, sW, pL, ragged_w>;
using AvgAxisD = AvgAxis<D, OD, kD, sD, pD, ragged_d>;

// Valid input tile rows of read batch [h0, h0 + in_rows_per_batch) of a block whose footprint has `in_tiles` rows.
inline uint32_t batch_valid_rows(uint32_t h0, uint32_t in_tiles) {
    return in_tiles <= h0 ? 0 : (in_tiles - h0 < in_rows_per_batch ? in_tiles - h0 : in_rows_per_batch);
}

// The footprint of one block along one pooled axis.
struct AxisBlock {
    uint32_t out_tile0;  // first output tile of the block along the axis
    uint32_t out_tiles;  // valid output tiles in the block (ragged last block: fewer)
    uint32_t in_first;   // first footprint input tile
    uint32_t in_tiles;   // valid footprint input tiles (<= the nominal block_in_*_tiles)
    int32_t row_base;    // RM buffer row of tap 0 of output tile 0, row 0: the gather row offset
};

// Mirrors aten_pool_program_descriptor.py axis_footprint().
inline AxisBlock axis_block(
    uint32_t blk,
    uint32_t block_out_tiles,
    uint32_t n,
    uint32_t o,
    uint32_t k,
    uint32_t s,
    uint32_t p,
    uint32_t d,
    uint32_t pre_tile_rows) {
    AxisBlock a;
    a.out_tile0 = blk * block_out_tiles;
    const int32_t i0 = static_cast<int32_t>(TILE * a.out_tile0);
    int32_t i1 = i0 + static_cast<int32_t>(TILE * block_out_tiles);
    if (i1 > static_cast<int32_t>(o)) {
        i1 = static_cast<int32_t>(o);
    }
    a.out_tiles = static_cast<uint32_t>(i1 - i0 + TILE - 1) / TILE;
    int32_t lo = i0 * static_cast<int32_t>(s) - static_cast<int32_t>(p);
    if (lo < 0) {
        lo = 0;
    }
    int32_t hi = (i1 - 1) * static_cast<int32_t>(s) - static_cast<int32_t>(p) + static_cast<int32_t>((k - 1) * d);
    if (hi > static_cast<int32_t>(n) - 1) {
        hi = static_cast<int32_t>(n) - 1;
    }
    a.in_first = static_cast<uint32_t>(lo) / TILE;
    uint32_t last = hi < 0 ? a.in_first : static_cast<uint32_t>(hi) / TILE;
    if (last < a.in_first) {
        last = a.in_first;
    }
    a.in_tiles = last - a.in_first + 1;
    a.row_base = static_cast<int32_t>(TILE * pre_tile_rows) + i0 * static_cast<int32_t>(s) - static_cast<int32_t>(p) -
                 static_cast<int32_t>(TILE * a.in_first);
    return a;
}

// A ragged adaptive axis (Refinement 7): outputs [i0, i1) read input rows [adaptive_start(i0), adaptive_end(i1 - 1)).
// The gathers read the re-strided copy, whose block-relative rows start at 0 (row_base 0); the re-stride finds input
// row r at row TILE pre_tile_rows + r - TILE in_first of the source buffer. Mirrors aten_pool_program_descriptor.py
// ragged_footprint().
inline AxisBlock axis_block_ragged(uint32_t blk, uint32_t block_out_tiles, uint32_t n, uint32_t o) {
    AxisBlock a;
    a.out_tile0 = blk * block_out_tiles;
    const uint32_t i0 = TILE * a.out_tile0;
    const uint32_t i1 = i0 + TILE * block_out_tiles < o ? i0 + TILE * block_out_tiles : o;
    a.out_tiles = (i1 - i0 + TILE - 1) / TILE;
    a.in_first = adaptive_start(i0, n, o) / TILE;
    a.in_tiles = (adaptive_end(i1 - 1, n, o) - 1) / TILE - a.in_first + 1;
    a.row_base = 0;
    return a;
}

// Valid outputs of output tile `t` (absolute) along an axis of o outputs: 32, or o % 32 in the tensor's last tile.
inline uint32_t tile_outputs(uint32_t t, uint32_t o) { return o - TILE * t < TILE ? o - TILE * t : TILE; }

// One work unit: block_planes plane sections x a band of output tile rows x a chunk of output tile columns.
// Units are ordered (output plane group, band, chunk).
// - 2-D: section p is input plane plane0 + p, pooled into output plane out_plane0 + p.
// - 3-D (depth fold): section p is input plane plane0 + p * dD (depth d0 + p * dD); every section folds into the one
//   output plane out_plane0. Sections past n_planes (ragged plane group / depth taps outside x) hold no data.
struct Block {
    uint32_t plane0;      // input plane of section 0
    uint32_t n_planes;    // valid sections (2-D ragged last plane group, 3-D depth taps inside x: fewer; 3-D: may be 0)
    uint32_t out_plane0;  // first output plane
    uint32_t n_out_planes;  // output planes of the block (3-D: 1)
    int32_t d0;             // 3-D: input depth of section 0; also torch's window start moved past the depth padding
    AxisBlock h;            // band
    AxisBlock w;            // chunk
};

inline Block decode_block(uint32_t unit) {
    Block b;
    const uint32_t chunk = unit % num_chunks;
    const uint32_t band = (unit / num_chunks) % num_bands;
    const uint32_t plane_group = unit / (num_chunks * num_bands);
    if constexpr (depth_fold && ragged_d) {
        // Refinement 7: output plane (nc, od) folds the input planes of its adaptive depth bin (at most kD).
        const uint32_t nc = plane_group / OD;
        const uint32_t od = plane_group % OD;
        const uint32_t d_lo = adaptive_start(od, D, OD);
        b.d0 = static_cast<int32_t>(d_lo);
        b.n_planes = adaptive_end(od, D, OD) - d_lo;
        b.plane0 = nc * D + d_lo;
        b.out_plane0 = plane_group;
        b.n_out_planes = 1;
    } else if constexpr (depth_fold) {
        // Output plane (nc, od); depth taps e < kD at od*sD - pD + e*dD, those inside [0, D) a contiguous run.
        const uint32_t nc = plane_group / OD;
        const uint32_t od = plane_group % OD;
        const int32_t start = static_cast<int32_t>(od * sD) - static_cast<int32_t>(pD);
        const uint32_t e_lo = start < 0 ? (static_cast<uint32_t>(-start) + dD - 1) / dD : 0;
        b.d0 = start + static_cast<int32_t>(e_lo * dD);  // torch's id0 moved past the padding (also the START depth)
        b.n_planes = 0;
        if (e_lo < kD && b.d0 < static_cast<int32_t>(D)) {
            uint32_t e_hi = (D - 1 - static_cast<uint32_t>(start)) / dD;  // start <= d0 < D
            if (e_hi > kD - 1) {
                e_hi = kD - 1;
            }
            b.n_planes = e_hi - e_lo + 1;
        }
        b.plane0 = nc * D + (b.n_planes > 0 ? static_cast<uint32_t>(b.d0) : 0);
        b.out_plane0 = plane_group;
        b.n_out_planes = 1;
    } else {
        b.plane0 = plane_group * block_planes;
        b.n_planes = (planes - b.plane0) < block_planes ? (planes - b.plane0) : block_planes;
        b.out_plane0 = b.plane0;
        b.n_out_planes = b.n_planes;
        b.d0 = 0;
    }
    if constexpr (ragged_h) {
        b.h = axis_block_ragged(band, block_out_h_tiles, H, OH);
    } else {
        b.h = axis_block(band, block_out_h_tiles, H, OH, kH, sH, pT, dH, pre_tile_rows_h);
    }
    if constexpr (ragged_w) {
        b.w = axis_block_ragged(chunk, block_out_w_tiles, W, OW);
    } else {
        b.w = axis_block(chunk, block_out_w_tiles, W, OW, kW, sW, pL, dW, pre_tile_rows_w);
    }
    return b;
}

constexpr uint32_t const_gcd(uint32_t a, uint32_t b) { return b == 0 ? a : const_gcd(b, a % b); }

// The first of an output plane's n_tiles block tiles (row-major (it, jt) order) P3 computes and the output drains
// write; the rest follow cyclically. 0 without out_rot_banks. Perf 1: g = gcd(plane_pages, banks). Plane u's pages
// start on bank (u plane_pages) % banks, a multiple of g, and the planes with the same start (u mod banks / g) take
// rotations 0 .. g - 1, so the concurrent k-th writes of consecutive planes cover every bank once per `banks` planes
// whatever plane_pages. (Refinement 9's u plane_pages / banks is the same order when plane_pages divides banks, and put
// a 9-page plane's 64 concurrent writes on 4 of 8 banks: perf_experiments/write_tail, stem 147 + indices 38.0 -> 36.2
// us alone.)
inline uint32_t out_rotation(uint32_t out_plane, uint32_t n_tiles) {
    if constexpr (out_rot_banks == 0) {
        return 0;
    } else {
        constexpr uint32_t plane_pages = tensor_out_h_tiles * tensor_out_w_tiles;
        constexpr uint32_t g = const_gcd(plane_pages, out_rot_banks);
        return (out_plane / (out_rot_banks / g)) % g % n_tiles;
    }
}

}  // namespace aten_pool
