// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the projection's q/k/v/z/a/b tiles, the three older conv ring slots' q/k/v tiles, the four
// taps' q/k/v tiles (tile-major: cb_s holds tile t's three slots at 3t.., cb_t its four taps at 4t.., pushed per
// tile), the head's dt_bias / neg_exp_A tiles, the lane's state tiles, and the lane's row mask; writes
// the projection's q/k/v tiles into the newest ring slot.  Head counts by define (GDN_VALUE_HEADS, GDN_QK_HEADS), GQA
// ratio g = VALUE_HEADS / QK_HEADS.  Tile ids: q 4(h/g)+c, k K0+4(h/g)+c, v V0+4h+c, z Z0+4h+c, a A, b A+1 (one tile
// row of the projection), K0 = 4 QK_HEADS, V0 = 2 K0, Z0 = V0 + 4 VALUE_HEADS, A = Z0 + 4 VALUE_HEADS; Qwen4 TP4 (8 v /
// 4 qk): g 2, K0 16, V0 32, Z0 64, A 96 (projection width 3136); state ((lane*VALUE_HEADS+h)*16 + t). Compile-time
// args: 0 rows; then TensorAccessorArgs of projected, slot0, slot1, slot2, tap0..tap3, dtna, norm, state, newest.
// Runtime args: 0 projected, 1-3 slots, 4-7 taps, 8 dtna, 9 norm, 10 state, 11 newest addresses, 12 items, then (lane,
// head) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "trace.h"

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7,
                   cb_stateb = 20;
constexpr uint32_t cb_mask = 8, cb_scaler = 9;
constexpr uint32_t cb_beta = 18, cb_decay = 19, cb_gall = 29, cb_rk = 35, cb_ru = 36;  // G-A0b: the V2 replay row tiles
constexpr uint32_t cb_cm = 38;  // G-A0c: 5 fp32 mask tiles per item
#if !defined(GDN_VALUE_HEADS) || !defined(GDN_QK_HEADS)
#error "gdn_step reader needs -DGDN_VALUE_HEADS and -DGDN_QK_HEADS"
#endif
constexpr uint32_t value_heads = GDN_VALUE_HEADS, qk_heads = GDN_QK_HEADS, head_tiles = 4, qkv_tiles = 12,
                   head_state_tiles = 16;
static_assert(value_heads % qk_heads == 0, "value heads must be a multiple of the q/k heads");
constexpr uint32_t gqa = value_heads / qk_heads;
// G-A0b (see compute.cpp): R rows per lane, tile row lane * R + j of repetition j (pr), the V2 replay reads P records
// of the item (replay_n)
#ifndef GDN_ROWS_STUB
#define GDN_ROWS_STUB 1
#endif
#ifndef GDN_ROWS_FULL
#define GDN_ROWS_FULL 0
#endif
#ifndef GDN_ROWS_REPLAY
#define GDN_ROWS_REPLAY 0
#endif
// G-A0c (compute.cpp): the lane's masks (cb_cm) replace the per-row decay / beta / mask sets
#ifndef GDN_ROWS_CHUNKED
#define GDN_ROWS_CHUNKED 0
#endif
constexpr bool pr = GDN_ROWS_STUB > 1 && (GDN_ROWS_FULL & 1);
constexpr uint32_t pr_rows = pr ? GDN_ROWS_STUB : 1, replay_n = pr ? GDN_ROWS_REPLAY : 0;
// QWEN4_GDN_REC_STRIDE (G-A0c, wide model): the page stride of one item's pending records (default 0 = R =
// GDN_ROWS_STUB, as before).  A round of another width must find its predecessor's records at the same pages, so the
// wide model fixes it at MAX_W = 8 (KA_DESIGN.md section 1).
#ifndef GDN_REC_STRIDE
#define GDN_REC_STRIDE 0
#endif
constexpr uint32_t rec_stride = GDN_REC_STRIDE ? GDN_REC_STRIDE : pr_rows;
// G-A1 (QWEN4_GDN_CHUNK_REAL=1; needs GDN_ROWS_CHUNKED and GDN_CHUNK_OPT & 3 == 3): the chunked round is REAL.  The
// rows of the projection are the trunk's carrier rows, row j * B + u = round row j of user (lane) u
// (iface.compact_row), not the stub's lane * R + j.  The conv reads its history from the stacked ring (roles A, B, C =
// pages 0 .. 2 of 64 tile pages each) and gathers the shifted in-round rows of the projection itself
// (`read_conv_history`); the round's conv-input rows go to the roles W_1 .. W_W (pages 3 ..) of the same ring.
#ifndef GDN_CHUNK_REAL
#define GDN_CHUNK_REAL 0
#endif
// K7 half-tile layout (QWEN4_GDN_TILE_LANES = TL, default 0 = off, the kernels are compiled exactly as before): B > TL
// lanes live in B / TL projection / output TILES ("halves", half h = lanes h TL .. h TL + TL - 1), each half the 32-row
// layout of TL lanes (row j TL + u of tile h).  A core only ever touches ONE half's tile (its item's lane): projection
// / out pages are shifted by h tiles, the stacked ring keeps its lane = tile row layout (rows h TL .. of every role
// page), state / records / the commit table keep the global lane.
#ifndef GDN_TILE_LANES
#define GDN_TILE_LANES 0
#endif
constexpr uint32_t tile_lanes = GDN_TILE_LANES ? GDN_TILE_LANES : get_compile_time_arg_val(0);
static_assert(!GDN_TILE_LANES || GDN_CHUNK_REAL, "GDN_TILE_LANES needs the real chunked round");
constexpr uint32_t carrier_row(uint32_t lane, uint32_t j) {
    return GDN_CHUNK_REAL ? j * tile_lanes + lane % tile_lanes : lane * pr_rows + j;
}
constexpr uint32_t lane_half(uint32_t lane) { return lane / tile_lanes; }
// Perf ablation only (QWEN4_GDN_ABLATE bitmask, results are garbage): 1 skip tap reads, 2 skip older-slot reads, 4 skip
// state reads, 8 skip the newest-slot write, 16 skip the state write (writer), 256 skip the a/b and z reads, 1024 skip
// the projection q/k/v reads of the conv.
#ifndef GDN_ABLATE
#define GDN_ABLATE 0
#endif
// F1 (QWEN4_GDN_FILL_UNROLL=1, perf only, bit-identical): fill_words stores 16 words per loop pass instead of 1. The
// rolled loop is sw / addi / bne (3 instructions per word, 16.9 k instructions per call at B = 4 for the 5,632 words
// the reader fills); unrolled it is 18 per 16 words. Same words, same value, same ascending order; the default (0)
// keeps the original function text.
#ifndef GDN_FILL_UNROLL
#define GDN_FILL_UNROLL 0
#endif
#ifndef GDN_STATE_IN_WRITER
#define GDN_STATE_IN_WRITER 0
#endif
#ifndef GDN_CONV_ONE_ROUND
#define GDN_CONV_ONE_ROUND 0
#endif
// 1: this kernel (NCRISC, the other NoC) writes the new state back after its item loop instead of the writer kernel
// (BRISC); then the state reads (writer, NoC 0) and writes (NoC 1) travel on different NoCs.
#ifndef GDN_STATE_WRITE_IN_READER
#define GDN_STATE_WRITE_IN_READER 0
#endif
// 1: the new state goes to a SECOND state tensor with the same layout (runtime arg after write_flags): this kernel's
// state READS keep the first, its state WRITES (OUT_SPLIT tail, WRITE_IN_READER) use the second; 0: in place (see
// writer.cpp)
#ifndef GDN_STATE_OUT
#define GDN_STATE_OUT 0
#endif
// 1 (b2-gdn L-B): runtime arg in_row_base (after the state_out arg, if any): the projection rows of lane L are read
// from tile row L + in_row_base (the d rows of a two-row round, no shift.up program): the conv tiles are shifted in
// place in L1 after their read (own lanes; all lanes for the tiles this core writes into the newest ring slot), the
// a/b/z sub-row reads take the shifted source row.  The writer's out_row_base is the output side (writer.cpp).  0: lane
// L reads row L.
#ifndef GDN_ROW_BASES
#define GDN_ROW_BASES 0
#endif
// the last GDN_STATE_SPLIT_TILES tiles of every item's state: read here (NoC 1) into cb_stateb (see writer.cpp)
#ifndef GDN_STATE_SPLIT_TILES
#define GDN_STATE_SPLIT_TILES 0
#endif
#ifndef GDN_STATE_CHUNK
#define GDN_STATE_CHUNK 0
#endif
#ifndef GDN_STATE_HEAD_MAJOR
#define GDN_STATE_HEAD_MAJOR 0
#endif
// 1: read only row 0 of each tap tile (the conv broadcasts row 0 of its tap operand): two 32 B reads per tile instead
// of 2 KB.  2: the same, and the tap CB is first filled with NaNs (a check that no other row is consumed).
// GDN_TAPS_PACKED (E1): the four taps of the item's 12 conv tiles arrive as ONE image read per item (a gdn_step-only
// DRAM tensor, one page per value head) instead of 96 row reads.  cb_t is then 54 pages of 96 B (the tile index of
// mul_tiles_bcast_rows is only an address stride): piece p = 4t + i (tile t, tap i) has its columns 0-15 at 96 p and
// its columns 16-31 at 96 p + 512 (the unpacker reads row 0 of face 0 at the tile address and of face 1 at +512), see
// tests/test_gdn_snapout_no_device.py for the no-collision check.
#ifndef GDN_TAPS_PACKED
#define GDN_TAPS_PACKED 0
#endif
constexpr uint32_t tap_piece_bytes = 96, tap_image_pages = 54, tap_image_bytes = tap_image_pages * tap_piece_bytes;
#ifndef GDN_TAPS_ROW
#define GDN_TAPS_ROW 0
#endif
// 1: the writer kernel (other RISC, other NOC) streams the state in at kernel start, ahead of the compute (writer.cpp)
constexpr bool state_in_writer = GDN_STATE_IN_WRITER;
constexpr bool skip_taps = GDN_ABLATE & 1, skip_slots = GDN_ABLATE & 2, skip_state_read = GDN_ABLATE & 4,
               skip_newest = GDN_ABLATE & 8, skip_abz = GDN_ABLATE & 256, skip_proj = GDN_ABLATE & 1024;
constexpr uint32_t k_tile0 = qk_heads * head_tiles, v_tile0 = 2 * k_tile0, z_tile0 = v_tile0 + value_heads * head_tiles,
                   a_tile = z_tile0 + value_heads * head_tiles, b_tile = a_tile + 1;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_elements = 256, face_bytes = 512,
                   half_row_bytes = 32;

constexpr uint32_t state_chunk = GDN_STATE_CHUNK;
constexpr bool state_head_major = GDN_STATE_HEAD_MAJOR;
constexpr uint32_t cb_outs = 25, cb_outsb = 33;
// the last GDN_OUT_SPLIT_TILES tiles of every item's new state are written here (NoC 1), see writer.cpp
#ifndef GDN_OUT_SPLIT_TILES
#define GDN_OUT_SPLIT_TILES 0
#endif
// perf ablation of the chunked stub only (garbage results; compute.cpp lists the bits): 8192 no state write, 32768 no
// mask build
#ifndef GDN_CHUNK_ABL
#define GDN_CHUNK_ABL 0
#endif
// GDN_CHUNK_OPT & 3 == 3 (compute.cpp / writer.cpp): the writer builds the chunk's replay row tiles and masks, not this
// RISC
#ifndef GDN_CHUNK_OPT
#define GDN_CHUNK_OPT 0
#endif
constexpr bool chunk_prep_in_writer = (GDN_CHUNK_OPT & 1) && (GDN_CHUNK_OPT & 2);
constexpr bool skip_state_write = (GDN_ABLATE & 16) || (GDN_CHUNK_ABL & 8192);
// the state item's index in the state tensor (see writer.cpp)
constexpr uint32_t item_page(uint32_t lane, uint32_t head, uint32_t rows) {
    return state_head_major ? head * rows + lane : lane * value_heads + head;
}

constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * face_elements + (row & 15) * 16 + (col & 15);
}

// Reserves `count` pages of `cb` and reads page page_ids[t] of `tensor` into page t; the caller barriers and pushes.
template <typename Accessor>
void read_pages(uint32_t cb_id, const Accessor& tensor, const uint32_t* page_ids, uint32_t count, uint32_t page_bytes) {
    const Noc noc;
    CircularBuffer cb(cb_id);
    cb.reserve_back(count);
    for (uint32_t t = 0; t < count; ++t) {
        noc.async_read(
            tensor, cb, tensor.get_aligned_page_size(), {.page_id = page_ids[t]}, {.offset_bytes = t * page_bytes});
    }
}

#if GDN_FILL_UNROLL
void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    uint32_t k = 0;
    for (; k + 16 <= words; k += 16) {
        dst[k + 0] = value;
        dst[k + 1] = value;
        dst[k + 2] = value;
        dst[k + 3] = value;
        dst[k + 4] = value;
        dst[k + 5] = value;
        dst[k + 6] = value;
        dst[k + 7] = value;
        dst[k + 8] = value;
        dst[k + 9] = value;
        dst[k + 10] = value;
        dst[k + 11] = value;
        dst[k + 12] = value;
        dst[k + 13] = value;
        dst[k + 14] = value;
        dst[k + 15] = value;
    }
    for (; k < words; ++k) {  // the remainder (empty at every call site: the word counts are multiples of 16)
        dst[k] = value;
    }
}
#else
void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        dst[k] = value;
    }
}
#endif

// Byte offset of tile row r (32 x 32 bf16 tile = 4 faces of 16 x 16): its left 16 columns, the right 16 are one face
// (512 B) further.
constexpr uint32_t tile_row_offset(uint32_t r) { return ((r >> 4) * 2) * 512 + (r & 15) * 32; }

#if GDN_ROW_BASES
// rows lo..hi of the tile page at page_l1 <- rows lo + base .. hi + base, in place (base > hi: sources and destinations
// are disjoint)
void shift_tile_rows(uint32_t page_l1, uint32_t lo, uint32_t hi, uint32_t base) {
    for (uint32_t r = lo; r <= hi; ++r) {
        for (uint32_t half = 0; half < 2; ++half) {
            CoreLocalMem<volatile uint32_t> dst(page_l1 + tile_row_offset(r) + half * 512);
            CoreLocalMem<volatile uint32_t> src(page_l1 + tile_row_offset(r + base) + half * 512);
            for (uint32_t w = 0; w < 8; ++w) {
                dst[w] = src[w];
            }
        }
    }
}
#endif

// The L1 bases of an item's conv inputs: P, S and T reserved for the whole item.
struct ConvInputs {
    uint32_t projected;  // cb_p: the 12 projection q/k/v tiles
    uint32_t slots;      // cb_s: three older ring slots per tile, tile-major
    uint32_t taps;       // cb_t: four taps per tile, tile-major
};

// GDN_CONV_AHEAD = N >= 1: the conv input groups carry transaction ids and N of them are in flight (the compute gets
// group t as soon as its own reads landed, instead of after a barrier on every outstanding read) GDN_L2_EARLY: the
// reduce scalers are pushed while the first conv input groups are in flight (the compute runs the q/k l2 norms before
// the v conv, see compute.cpp)
#ifndef GDN_L2_EARLY
#define GDN_L2_EARLY 0
#endif
#ifndef GDN_CONV_AHEAD
#define GDN_CONV_AHEAD 0
#endif
constexpr NocOptions conv_opts = GDN_CONV_AHEAD ? NocOptions::TXN_ID : NocOptions::DEFAULT;

// GDN_EARLY_SIG = N > 0 (L-C): z is read FIRST (before the conv groups, own transaction id) and pushed as soon as it
// landed, so the compute can turn the first N z tiles into sigmoid(z) while the conv inputs are still in flight
// (compute.cpp); off: z is read after the state, as before
#ifndef GDN_EARLY_SIG
#define GDN_EARLY_SIG 0
#endif
static_assert(
    !GDN_EARLY_SIG || GDN_CONV_AHEAD, "GDN_EARLY_SIG needs GDN_CONV_AHEAD (the z reads take the next transaction id)");
static_assert(
    !GDN_TAPS_PACKED || (GDN_TAPS_ROW == 1 && GDN_CONV_AHEAD),
    "GDN_TAPS_PACKED needs TAPS_ROW=1 and CONV_AHEAD (the image read takes group 0's transaction id)");
constexpr NocOptions z_opts = GDN_EARLY_SIG ? NocOptions::TXN_ID : NocOptions::DEFAULT;
constexpr uint32_t z_trid = GDN_CONV_AHEAD + 1;

#if GDN_CHUNK_REAL
static_assert(
    GDN_ROWS_CHUNKED && GDN_CHUNK_OPT >= 3 && (GDN_CHUNK_OPT & 3) == 3,
    "GDN_CHUNK_REAL needs the chunked round with the writer-built chunk inputs (GDN_CHUNK_OPT & 3)");
static_assert(
    tile_lanes <= 16 && 16 % tile_lanes == 0 && get_compile_time_arg_val(0) <= 32,
    "GDN_CHUNK_REAL: the lanes of a tile must divide 16 (a user's history rows stay inside one tile face), <= 32 lanes "
    "(ring rows)");
static_assert(
    !GDN_TILE_LANES || chunk_prep_in_writer, "GDN_TILE_LANES: the masks are built by the writer (GDN_CHUNK_OPT & 3)");
// The conv inputs of tile column `page` for the chunked round: for k = 1 .. 3 the tile X(-k) of the carrier layout, row
// j B + u = the conv input x(j - k) of user u, as cb_s page 3 tile + (3 - k) (slot i of the one-row conv: tap w_i, i =
// 0 the oldest).  Rows >= k B are the projection's own rows (row r - k B, a shift by k round rows); rows j B + u < k B
// are the history of user u: role 3 - k + j (A, B, C = 0, 1, 2) of the stacked ring, row u.  Every row of the tile is
// covered once: no zero fill, no ordering between the reads.
template <typename Projected, typename Ring>
void read_conv_history(
    uint32_t page,
    uint32_t tile,
    uint32_t slots_l1,
    const Projected& projected,
    const Ring& ring,
    uint32_t trid,
    uint32_t proj_base,
    uint32_t ring_row0) {
    constexpr uint32_t lanes = tile_lanes;
    const Noc noc;
    const CoreLocalMem<uint32_t> slots(slots_l1);
    for (uint32_t k = 1; k <= 3; ++k) {
        const uint32_t base = (3 * tile + (3 - k)) * bf16_tile_bytes, shift = k * lanes;
        for (uint32_t d = shift; d < 32;) {
            const uint32_t s = d - shift;
            uint32_t len = 32 - d;
            len = len < 16 - (d & 15) ? len : 16 - (d & 15);
            len = len < 16 - (s & 15) ? len : 16 - (s & 15);
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_read<conv_opts>(
                    projected,
                    slots,
                    len * half_row_bytes,
                    {.page_id = proj_base + page, .offset_bytes = tile_row_offset(s) + half * face_bytes},
                    {.offset_bytes = base + tile_row_offset(d) + half * face_bytes},
                    {.trid = trid});
            }
            d += len;
        }
        for (uint32_t j = 0; j < k && j * lanes < 32; ++j) {
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_read<conv_opts>(
                    ring,
                    slots,
                    lanes * half_row_bytes,
                    {.page_id = (3 - k + j) * 64 + page,
                     .offset_bytes = tile_row_offset(ring_row0) + half * face_bytes},
                    {.offset_bytes = base + tile_row_offset(j * lanes) + half * face_bytes},
                    {.trid = trid});
            }
        }
    }
}
#endif

// Issues (without a barrier) tile `tile`'s conv input group: page `page` of the projection, of the three older ring
// slots and of the four taps.
template <
    typename Projected,
    typename Slot0,
    typename Slot1,
    typename Slot2,
    typename Tap0,
    typename Tap1,
    typename Tap2,
    typename Tap3>
void read_conv_group(
    uint32_t page,
    uint32_t tile,
    const ConvInputs& conv_l1,
    const Projected& projected,
    const Slot0& slot0,
    const Slot1& slot1,
    const Slot2& slot2,
    const Tap0& tap0,
    const Tap1& tap1,
    const Tap2& tap2,
    const Tap3& tap3,
    uint32_t trid = 0,
    uint32_t proj_base = 0,
    uint32_t ring_row0 = 0) {
    const Noc noc;
    const CoreLocalMem<uint32_t> projected_l1(conv_l1.projected), slots_l1(conv_l1.slots), taps_l1(conv_l1.taps);
    if constexpr (!skip_proj) {
        noc.async_read<conv_opts>(
            projected,
            projected_l1,
            projected.get_aligned_page_size(),
            {.page_id = proj_base + page},
            {.offset_bytes = tile * bf16_tile_bytes},
            {.trid = trid});
    }
#if GDN_CHUNK_REAL
    if constexpr (!skip_slots) {
        read_conv_history(page, tile, conv_l1.slots, projected, slot0, trid, proj_base, ring_row0);
    }
#else
    if constexpr (!skip_slots) {
        noc.async_read<conv_opts>(
            slot0,
            slots_l1,
            slot0.get_aligned_page_size(),
            {.page_id = page},
            {.offset_bytes = (3 * tile + 0) * bf16_tile_bytes},
            {.trid = trid});
        noc.async_read<conv_opts>(
            slot1,
            slots_l1,
            slot1.get_aligned_page_size(),
            {.page_id = page},
            {.offset_bytes = (3 * tile + 1) * bf16_tile_bytes},
            {.trid = trid});
        noc.async_read<conv_opts>(
            slot2,
            slots_l1,
            slot2.get_aligned_page_size(),
            {.page_id = page},
            {.offset_bytes = (3 * tile + 2) * bf16_tile_bytes},
            {.trid = trid});
    }
#endif
    if constexpr (!skip_taps && !GDN_TAPS_PACKED) {
        if constexpr (GDN_TAPS_ROW) {
            // row 0 of face 0 (columns 0-15) and of face 1 (columns 16-31)
            const auto issue_row = [&](const auto& tap, uint32_t index) {
                for (uint32_t face = 0; face < 2; ++face) {
                    noc.async_read<conv_opts>(
                        tap,
                        taps_l1,
                        half_row_bytes,
                        {.page_id = page, .offset_bytes = face * face_bytes},
                        {.offset_bytes = (4 * tile + index) * bf16_tile_bytes + face * face_bytes},
                        {.trid = trid});
                }
            };
            issue_row(tap0, 0);
            issue_row(tap1, 1);
            issue_row(tap2, 2);
            issue_row(tap3, 3);
        } else {
            noc.async_read<conv_opts>(
                tap0,
                taps_l1,
                tap0.get_aligned_page_size(),
                {.page_id = page},
                {.offset_bytes = (4 * tile + 0) * bf16_tile_bytes},
                {.trid = trid});
            noc.async_read<conv_opts>(
                tap1,
                taps_l1,
                tap1.get_aligned_page_size(),
                {.page_id = page},
                {.offset_bytes = (4 * tile + 1) * bf16_tile_bytes},
                {.trid = trid});
            noc.async_read<conv_opts>(
                tap2,
                taps_l1,
                tap2.get_aligned_page_size(),
                {.page_id = page},
                {.offset_bytes = (4 * tile + 2) * bf16_tile_bytes},
                {.trid = trid});
            noc.async_read<conv_opts>(
                tap3,
                taps_l1,
                tap3.get_aligned_page_size(),
                {.page_id = page},
                {.offset_bytes = (4 * tile + 3) * bf16_tile_bytes},
                {.trid = trid});
        }
    }
}
}  // namespace

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t projected_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t slot2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap0_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap2_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t tap3_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t dtna_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t norm_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t newest_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    // bit 0: this core writes its head's v tiles into the newest ring slot, bit 1: also the q/k tiles (one core per
    // tile)
    const uint32_t write_flags = get_arg_val<uint32_t>(arg++);
#if GDN_STATE_OUT
    const uint32_t state_out_addr = get_arg_val<uint32_t>(arg++);
#endif
#if GDN_ROW_BASES
    const uint32_t in_row_base = get_arg_val<uint32_t>(arg++);
#endif
#if GDN_ROWS_REC
    const uint32_t rec_addr = get_arg_val<uint32_t>(arg++);
#endif
#if GDN_ROWS_SNAP
    const uint32_t snap_arg0 =
        arg;  // G-A0b V1: the R - 1 snapshot tensors (only the OUT_SPLIT tail below writes them from here)
    arg += pr_rows - 1;
#endif

    constexpr auto projected_args = TensorAccessorArgs<1>();
    constexpr auto slot0_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto slot1_args = TensorAccessorArgs<slot0_args.next_compile_time_args_offset()>();
    constexpr auto slot2_args = TensorAccessorArgs<slot1_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<slot2_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto newest_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
#if GDN_ROWS_REC
    constexpr auto rec_args = TensorAccessorArgs<newest_args.next_compile_time_args_offset()>();
#endif

    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto slot0 = TensorAccessor(slot0_args, slot0_addr);
    const auto slot1 = TensorAccessor(slot1_args, slot1_addr);
    const auto slot2 = TensorAccessor(slot2_args, slot2_addr);
    const auto tap0 = TensorAccessor(tap0_args, tap0_addr);
    const auto tap1 = TensorAccessor(tap1_args, tap1_addr);
    const auto tap2 = TensorAccessor(tap2_args, tap2_addr);
    const auto tap3 = TensorAccessor(tap3_args, tap3_addr);
    const auto dtna = TensorAccessor(dtna_args, dtna_addr);
    const auto norm = TensorAccessor(norm_args, norm_addr);
    const auto state = TensorAccessor(state_args, state_addr);
#if GDN_STATE_OUT
    const auto state_w = TensorAccessor(state_args, state_out_addr);  // same layout, other base: the writes only
#else
    const auto& state_w = state;
#endif
    const auto newest = TensorAccessor(newest_args, newest_addr);
#if GDN_ROWS_REC
    const auto rec = TensorAccessor(
        rec_args, rec_addr);  // the V2 pending records: page (item_page * R + j), 1,088 B (k 512 | u 512 | g 64)
#endif

    const Noc noc;
    const uint32_t arg_items0 = arg;  // the (lane, head) pairs
    // K7 half-tile layout: the core's items share one head AND one half (the host refuses more than one item per core);
    // the half's projection tile starts at page h * proj_tile_cols, its lanes are rows h TL .. of the stacked ring's
    // role pages (all 0 with GDN_TILE_LANES off)
    constexpr uint32_t proj_tile_cols = b_tile + 1;
    const uint32_t core_half = (GDN_TILE_LANES && items) ? lane_half(get_arg_val<uint32_t>(arg_items0)) : 0;
    const uint32_t proj_base = core_half * proj_tile_cols, ring_row0 = core_half * tile_lanes;
    GDN_STAMP(1);

    // after the conv inputs (the compute starts with the conv): the reduce scalers, then a/b and dt_bias / -exp(A)
    auto push_scalers = [&]() {
        // reduce scalers (fp32, whole tiles): 1.0 for sums, 1/128 for means
        CircularBuffer(cb_scaler).reserve_back(2);
        const uint32_t scaler_l1 = CircularBuffer(cb_scaler).get_write_ptr();
        fill_words(scaler_l1, fp32_tile_bytes / 4, 0x3F800000u);
        fill_words(scaler_l1 + fp32_tile_bytes, fp32_tile_bytes / 4, 0x3C000000u);
        CircularBuffer(cb_scaler).push_back(2);
    };
    auto read_gate_inputs = [&]() {
        if constexpr (!GDN_L2_EARLY) {
            push_scalers();
        }

        // a/b of every lane and the head's dt_bias / -exp(A) tiles, once per core: the compute turns them into the
        // decay and beta of all lanes at once (cb_gall); the item loop below copies the item's lane out of them.
        {
            const uint32_t core_head = items ? get_arg_val<uint32_t>(arg_items0 + 1) : 0;
            // a and b: only the rows (32 B, columns 0-15 hold the heads) of this core's lanes; the other rows are zero
            CircularBuffer(cb_ab).reserve_back(2);
            const uint32_t ab_l1 = CircularBuffer(cb_ab).get_write_ptr();
            fill_words(ab_l1, 2 * bf16_tile_bytes / 4, 0);
            if constexpr (!skip_abz) {
                for (uint32_t i = 0; i < items * pr_rows; ++i) {
                    const uint32_t lane =
                        carrier_row(get_arg_val<uint32_t>(arg_items0 + 2 * (i / pr_rows)), i % pr_rows);
                    const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
#if GDN_ROW_BASES
                    const uint32_t src_row_offset = tile_row_offset(lane + in_row_base);
#else
                    const uint32_t src_row_offset = row_offset;
#endif
                    for (uint32_t tile = 0; tile < 2; ++tile) {
                        noc.async_read(
                            projected,
                            CoreLocalMem<uint32_t>(ab_l1),
                            half_row_bytes,
                            {.page_id = proj_base + a_tile + tile, .offset_bytes = src_row_offset},
                            {.offset_bytes = tile * bf16_tile_bytes + row_offset});
                    }
                }
            }
            const uint32_t dtna_pages[2] = {core_head, value_heads + core_head};
            read_pages(cb_dtna, dtna, dtna_pages, 2, fp32_tile_bytes);
            noc.async_read_barrier();
            CircularBuffer(cb_ab).push_back(2);
            CircularBuffer(cb_dtna).push_back(2);
        }
    };

    // z: the rows of this core's lanes only (the gated norm runs once per core for all of them), issued without a
    // barrier into cb_z
    auto issue_z = [&](uint32_t head) {
        uint32_t z_pages[head_tiles];
        for (uint32_t c = 0; c < head_tiles; ++c) {
            z_pages[c] = z_tile0 + head * head_tiles + c;
        }
        CircularBuffer(cb_z).reserve_back(head_tiles);
        const uint32_t z_l1 = CircularBuffer(cb_z).get_write_ptr();
        if constexpr (!skip_abz) {
            for (uint32_t i = 0; i < items * pr_rows; ++i) {
                const uint32_t z_lane = carrier_row(get_arg_val<uint32_t>(arg_items0 + 2 * (i / pr_rows)), i % pr_rows);
                const uint32_t row_offset = ((z_lane >> 4) * 2) * face_bytes + (z_lane & 15) * half_row_bytes;
#if GDN_ROW_BASES
                const uint32_t src_row_offset = tile_row_offset(z_lane + in_row_base);
#else
                const uint32_t src_row_offset = row_offset;
#endif
                for (uint32_t c = 0; c < head_tiles; ++c) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        noc.async_read<z_opts>(
                            projected,
                            CoreLocalMem<uint32_t>(z_l1),
                            half_row_bytes,
                            {.page_id = proj_base + z_pages[c], .offset_bytes = src_row_offset + half * face_bytes},
                            {.offset_bytes = c * bf16_tile_bytes + row_offset + half * face_bytes},
                            {.trid = z_trid});
                    }
                }
            }
        }
    };

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t qk_head = head / gqa;

        uint32_t qkv_pages[qkv_tiles];
        for (uint32_t c = 0; c < head_tiles; ++c) {
            qkv_pages[c] = qk_head * head_tiles + c;
            qkv_pages[head_tiles + c] = k_tile0 + qk_head * head_tiles + c;
            qkv_pages[2 * head_tiles + c] = v_tile0 + head * head_tiles + c;
        }
        // The core's items share one head, so the head's conv inputs are read once (first item) and the compute keeps
        // the conv'd q/k/v tiles for all its lanes (see compute.cpp).
        if (item == 0) {
            noc.async_write_barrier();  // the previous item's newest-slot writes have left the cb_p slot
            // The conv inputs go out per output tile t (P[t], the three slots' tile t at cb_s 3t.., the four taps' tile
            // t at cb_t 4t..) with one group of reads in flight ahead of each barrier, so the conv starts after one
            // group. The L1 bases are taken once: the per-tile pushes below move the CBs' write pointers.
            CircularBuffer(cb_p).reserve_back(qkv_tiles);
            CircularBuffer(cb_s).reserve_back(3 * qkv_tiles);
            CircularBuffer(cb_t).reserve_back(GDN_TAPS_PACKED ? tap_image_pages : 4 * qkv_tiles);
            const ConvInputs conv_l1 = {
                .projected = CircularBuffer(cb_p).get_write_ptr(),
                .slots = CircularBuffer(cb_s).get_write_ptr(),
                .taps = CircularBuffer(cb_t).get_write_ptr()};
            if constexpr (GDN_EARLY_SIG) {
                issue_z(head);  // before the first conv group: the z reads are the smallest and land first
            }
            if constexpr (GDN_TAPS_ROW == 2) {
                fill_words(conv_l1.taps, 4 * qkv_tiles * bf16_tile_bytes / 4, 0x7FC07FC0u);  // bf16 NaN pairs
            }
            if constexpr (GDN_TAPS_PACKED && !skip_taps) {
                // the head's whole tap image in one read, with group 0's transaction id: group 0's barrier covers it
                noc.async_read<conv_opts>(
                    tap0,
                    CoreLocalMem<uint32_t>(conv_l1.taps),
                    tap_image_bytes,
                    {.page_id = head},
                    {.offset_bytes = 0},
                    {.trid = 1});
            }
            if constexpr (GDN_CONV_AHEAD) {
                for (uint32_t g = 0; g < GDN_CONV_AHEAD; ++g) {
                    read_conv_group(
                        qkv_pages[g],
                        g,
                        conv_l1,
                        projected,
                        slot0,
                        slot1,
                        slot2,
                        tap0,
                        tap1,
                        tap2,
                        tap3,
                        1 + g,
                        proj_base,
                        ring_row0);
                }
            } else if constexpr (GDN_CONV_ONE_ROUND) {
                // all 12 groups in flight at once and one barrier: the 13-26 cores that read the same pages are served
                // by different source L1s in parallel instead of paying a barrier round trip per group
                for (uint32_t t = 0; t < qkv_tiles; ++t) {
                    read_conv_group(
                        qkv_pages[t],
                        t,
                        conv_l1,
                        projected,
                        slot0,
                        slot1,
                        slot2,
                        tap0,
                        tap1,
                        tap2,
                        tap3,
                        0,
                        proj_base,
                        ring_row0);
                }
                noc.async_read_barrier();
            } else {
                read_conv_group(
                    qkv_pages[0],
                    0,
                    conv_l1,
                    projected,
                    slot0,
                    slot1,
                    slot2,
                    tap0,
                    tap1,
                    tap2,
                    tap3,
                    0,
                    proj_base,
                    ring_row0);
            }
            if constexpr (GDN_L2_EARLY) {
                push_scalers();  // while the first groups are in flight
            }
            if constexpr (GDN_EARLY_SIG) {
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = z_trid});  // only the z reads
                CircularBuffer(cb_z).push_back(head_tiles);
            }
            for (uint32_t t = 0; t < qkv_tiles; ++t) {
                if constexpr (GDN_CONV_AHEAD) {
                    // group t's reads (trid 1 + t % AHEAD) landed; its trid is free for group t + AHEAD
                    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + t % GDN_CONV_AHEAD});
                    if (t + GDN_CONV_AHEAD < qkv_tiles) {
                        read_conv_group(
                            qkv_pages[t + GDN_CONV_AHEAD],
                            t + GDN_CONV_AHEAD,
                            conv_l1,
                            projected,
                            slot0,
                            slot1,
                            slot2,
                            tap0,
                            tap1,
                            tap2,
                            tap3,
                            1 + t % GDN_CONV_AHEAD,
                            proj_base,
                            ring_row0);
                    }
                } else if constexpr (!GDN_CONV_ONE_ROUND) {
                    if (t + 1 < qkv_tiles) {
                        read_conv_group(
                            qkv_pages[t + 1],
                            t + 1,
                            conv_l1,
                            projected,
                            slot0,
                            slot1,
                            slot2,
                            tap0,
                            tap1,
                            tap2,
                            tap3,
                            0,
                            proj_base,
                            ring_row0);
                    }
                    noc.async_read_barrier();  // groups <= t + 1 landed; group t goes to the compute, P[t] to the
                                               // newest slot
                }
#if GDN_ROW_BASES
                if (in_row_base) {  // tile t landed (barrier above): the lane rows come from rows + in_row_base before
                                    // the compute and the newest-slot write see the page
                    constexpr uint32_t rows_ct = get_compile_time_arg_val(0);
                    const bool writes = write_flags & (t < 2 * head_tiles ? 2u : 1u);
                    invalidate_l1_cache();
                    shift_tile_rows(
                        conv_l1.projected + t * bf16_tile_bytes,
                        writes ? 0 : get_arg_val<uint32_t>(arg_items0),
                        writes ? rows_ct - 1 : get_arg_val<uint32_t>(arg_items0 + 2 * (items - 1)),
                        in_row_base);
                }
#endif
                if constexpr (!skip_newest && GDN_CHUNK_REAL) {
                    // the round's conv inputs: round row m (the user rows m B .. m B + B - 1 of the projection tile) ->
                    // rows 0 .. B - 1 of role W_(m+1) = page 3 + m of the stacked ring.  write_flags bits 8 ..: the
                    // rounds rows this core writes (the cores of a head share them), bit 0 / 1: the head's v / q k
                    // tiles.
                    constexpr uint32_t lanes = tile_lanes;
                    if (write_flags & (t < 2 * head_tiles ? 2u : 1u)) {
                        for (uint32_t m = 0; m < pr_rows; ++m) {
                            if ((write_flags >> (8 + m)) & 1) {
                                for (uint32_t half = 0; half < 2; ++half) {
                                    noc.async_write(
                                        CoreLocalMem<uint32_t>(conv_l1.projected),
                                        newest,
                                        lanes * half_row_bytes,
                                        {.offset_bytes =
                                             t * bf16_tile_bytes + tile_row_offset(m * lanes) + half * face_bytes},
                                        {.page_id = (3 + m) * 64 + qkv_pages[t],
                                         .offset_bytes = tile_row_offset(ring_row0) + half * face_bytes});
                                }
                            }
                        }
                    }
                } else if constexpr (!skip_newest) {
                    if (write_flags & (t < 2 * head_tiles ? 2u : 1u)) {
                        noc.async_write(
                            CoreLocalMem<uint32_t>(conv_l1.projected),
                            newest,
                            newest.get_aligned_page_size(),
                            {.offset_bytes = t * bf16_tile_bytes},
                            {.page_id = qkv_pages[t]});
                    }
                }
                CircularBuffer(cb_p).push_back(1);
                CircularBuffer(cb_s).push_back(3);
                if constexpr (GDN_TAPS_PACKED) {
                    if (t == 0) {
                        CircularBuffer(cb_t).push_back(tap_image_pages);  // the image landed with group 0
                    }
                } else {
                    CircularBuffer(cb_t).push_back(4);
                }
            }
            if constexpr (GDN_CONV_AHEAD) {
                noc_async_read_set_trid(0, noc_index);  // the tag is sticky: later reads are untagged again
            }
            GDN_STAMP(3);
            read_gate_inputs();
            GDN_STAMP(2);
#if GDN_STATE_SPLIT_TILES
            {
                // every item's split tiles at once (they all fit: items <= DEPTH_IN, nothing else waits on them), so
                // the compute finds them next to the writer RISC's part
                constexpr uint32_t rows = get_compile_time_arg_val(0);
                constexpr uint32_t split_tiles = GDN_STATE_SPLIT_TILES, first = head_state_tiles - split_tiles;
                const uint32_t base = CircularBuffer(cb_stateb).get_write_ptr();
                CircularBuffer(cb_stateb).reserve_back(items * split_tiles);
                for (uint32_t i = 0; i < items; ++i) {
                    const uint32_t item_lane = get_arg_val<uint32_t>(arg_items0 + 2 * i);
                    const uint32_t item_head = get_arg_val<uint32_t>(arg_items0 + 2 * i + 1);
                    for (uint32_t c = 0; c < split_tiles * fp32_tile_bytes / state_chunk; ++c) {
                        noc.async_read(
                            state,
                            CoreLocalMem<uint32_t>(base + i * split_tiles * fp32_tile_bytes),
                            state_chunk,
                            {.page_id = item_page(item_lane, item_head, rows) * head_state_tiles + first +
                                        c * (state_chunk / fp32_tile_bytes)},
                            {.offset_bytes = c * state_chunk});
                    }
                }
                noc.async_read_barrier();
                CircularBuffer(cb_stateb).push_back(items * split_tiles);
            }
#endif
        }

        // Order = the order the compute frees the buffers (the state and mask after the recurrence, z after the gated
        // norm), so the next item's state is prefetched while this item is computed.
        uint32_t state_pages[head_state_tiles];
        for (uint32_t t = 0; t < head_state_tiles; ++t) {
            state_pages[t] = (lane * value_heads + head) * head_state_tiles + t;
        }
        if constexpr (!state_in_writer) {
            read_pages(cb_state, state, state_pages, skip_state_read ? 0 : head_state_tiles, fp32_tile_bytes);
            if constexpr (skip_state_read) {
                CircularBuffer(cb_state).reserve_back(head_state_tiles);
            }
        }
        noc.async_read_barrier();
        if constexpr (pr) {
            // G-A0b: z and the norm weights first (the compute needs them only at the very end; the tile fills below
            // wait for the compute's pops)
            if (item == 0) {
                if constexpr (!GDN_EARLY_SIG) {
                    issue_z(head);
                }
                const uint32_t norm_pages[head_tiles] = {0, 1, 2, 3};
                read_pages(cb_w, norm, norm_pages, head_tiles, bf16_tile_bytes);
                noc.async_read_barrier();
                if constexpr (!GDN_EARLY_SIG) {
                    CircularBuffer(cb_z).push_back(head_tiles);
                }
                CircularBuffer(cb_w).push_back(head_tiles);
            }
            if constexpr (!state_in_writer) {
                CircularBuffer(cb_state).push_back(head_state_tiles);
            }
#if GDN_ROWS_REC
            if constexpr (replay_n && !(GDN_ROWS_CHUNKED && chunk_prep_in_writer)) {
                // V2 read side: the item's first P pending records -> row 0 of the k / u row tiles (every other row
                // stays zero: the CBs are one set deep, the same L1 every pass) and g -> a decay tile
                constexpr uint32_t rows = get_compile_time_arg_val(0);
                CircularBuffer rk(cb_rk), ru(cb_ru), dec(cb_decay);
                for (uint32_t p = 0; p < replay_n; ++p) {
                    rk.reserve_back(head_tiles);
                    ru.reserve_back(head_tiles);
                    dec.reserve_back(1);
                    const uint32_t rk_l1 = rk.get_write_ptr(), ru_l1 = ru.get_write_ptr(), dec_l1 = dec.get_write_ptr();
                    if (p == 0) {
                        fill_words(rk_l1, head_tiles * fp32_tile_bytes / 4, 0);
                        fill_words(ru_l1, head_tiles * fp32_tile_bytes / 4, 0);
                    }
                    const uint32_t page = item_page(lane, head, rows) * rec_stride + p;
                    for (uint32_t t = 0; t < head_tiles; ++t) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            const uint32_t dst = t * fp32_tile_bytes + half * 1024, src = (2 * t + half) * 64;
                            noc.async_read(
                                rec,
                                CoreLocalMem<uint32_t>(rk_l1),
                                64,
                                {.page_id = page, .offset_bytes = src},
                                {.offset_bytes = dst});
                            noc.async_read(
                                rec,
                                CoreLocalMem<uint32_t>(ru_l1),
                                64,
                                {.page_id = page, .offset_bytes = 512 + src},
                                {.offset_bytes = dst});
                        }
                    }
                    noc.async_read(
                        rec,
                        CoreLocalMem<uint32_t>(dec_l1),
                        64,
                        {.page_id = page, .offset_bytes = 1024},
                        {.offset_bytes = 0});
                    noc.async_read_barrier();
                    invalidate_l1_cache();  // g landed by NoC
                    const uint32_t g_bits = CoreLocalMem<volatile uint32_t>(dec_l1)[0];
                    fill_words(dec_l1, fp32_tile_bytes / 4, g_bits);
                    dec.push_back(1);
                    rk.push_back(head_tiles);
                    ru.push_back(head_tiles);
                }
            }
#endif
#if GDN_ROWS_CHUNKED
            if constexpr (!chunk_prep_in_writer) {
                // G-A0c: the lane's masks, fp32 tiles of cb_cm: 0 strictly lower, 1 lower with the diagonal (both on
                // the lane's R x R block, rows lane * R + a), 2 the head's one-hot column select (element (head, 0)),
                // 3 identity, 4 ones.  The compute never needs the gate tiles from this RISC.
                constexpr uint32_t one = 0x3F800000u, tile_words = fp32_tile_bytes / 4;
                CircularBuffer cm(cb_cm);
                cm.reserve_back(5);
                const uint32_t cm_l1 = cm.get_write_ptr();
                if constexpr (!(GDN_CHUNK_ABL & 32768)) {
                    fill_words(cm_l1, 4 * tile_words, 0);
                    fill_words(cm_l1 + 4 * fp32_tile_bytes, tile_words, one);
                }
                CoreLocalMem<volatile uint32_t> words(cm_l1);
                for (uint32_t a = 0; a < (GDN_CHUNK_ABL & 32768 ? 0 : pr_rows); ++a) {
                    const uint32_t r = carrier_row(lane, a);
                    for (uint32_t b = 0; b <= a; ++b) {
                        const uint32_t e = face_element(r, carrier_row(lane, b));
                        words[tile_words + e] = one;
                        if (b < a) {
                            words[e] = one;
                        }
                    }
                }
                words[2 * tile_words + face_element(head, 0)] = one;
                for (uint32_t i = 0; i < (GDN_CHUNK_ABL & 32768 ? 0 : 32); ++i) {
                    words[3 * tile_words + face_element(i, i)] = one;
                }
                cm.push_back(5);
            }
#else
            // the item's R rows: decay and beta (element (lane * R + j, head) of the compute's all-row gate tiles -> a
            // full tile each) and the row mask, one set per repetition
            CircularBuffer gall(cb_gall);
            if (item == 0) {
                gall.wait_front(2);
            }
            const uint32_t gall_l1 = gall.get_read_ptr();
            CoreLocalMem<volatile uint32_t> decay_elements(gall_l1), beta_elements(gall_l1 + fp32_tile_bytes);
            const auto fill_row_set = [&](uint32_t j) {
                const uint32_t row = lane * pr_rows + j;
                const uint32_t row_element = face_element(row, head);
                const uint32_t decay_bits = decay_elements[row_element], beta_bits = beta_elements[row_element];
                CircularBuffer(cb_decay).reserve_back(1);
                fill_words(CircularBuffer(cb_decay).get_write_ptr(), fp32_tile_bytes / 4, decay_bits);
                CircularBuffer(cb_decay).push_back(1);
                CircularBuffer(cb_beta).reserve_back(1);
                fill_words(CircularBuffer(cb_beta).get_write_ptr(), fp32_tile_bytes / 4, beta_bits);
                CircularBuffer(cb_beta).push_back(1);
                CircularBuffer(cb_mask).reserve_back(1);
                const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
                fill_words(mask_l1, bf16_tile_bytes / 4, 0);
                CoreLocalMem<volatile uint16_t> elements(mask_l1);
                const uint32_t left = face_element(row, 0);
                for (uint32_t c = 0; c < 16; ++c) {
                    elements[left + c] = 0x3F80;
                    elements[left + face_elements + c] = 0x3F80;
                }
                CircularBuffer(cb_mask).push_back(1);
            };
#if GDN_ROWS_SNAP && GDN_OUT_SPLIT_TILES
            // V1: every repetition hands its state's NoC-1 part over (cb_outsb); this RISC drains it HERE, between the
            // row sets, not after the item loop: the compute needs repetition j's part drained before repetition j + 1,
            // and the row sets are only popped as the repetitions finish (two deep), so a drain after the loop would
            // deadlock.  Sets 0, 1 first, then drain j, then set j + 2.
            const auto drain_outsb = [&](uint32_t j) {
                constexpr uint32_t rows = get_compile_time_arg_val(0);
                constexpr uint32_t split_tiles = GDN_OUT_SPLIT_TILES, first = head_state_tiles - split_tiles;
                static_assert(
                    state_chunk && (split_tiles * fp32_tile_bytes) % state_chunk == 0,
                    "GDN_OUT_SPLIT_TILES needs chunked state");
                CircularBuffer outsb(cb_outsb);
                outsb.wait_front(split_tiles);
                const auto snap =
                    TensorAccessor(state_args, get_arg_val<uint32_t>(snap_arg0 + (j + 1 == pr_rows ? 0 : j)));
                for (uint32_t c = 0; c < (skip_state_write ? 0 : split_tiles * fp32_tile_bytes / state_chunk); ++c) {
                    noc.async_write(
                        outsb,
                        j + 1 == pr_rows ? state_w : snap,
                        state_chunk,
                        {.offset_bytes = c * state_chunk},
                        {.page_id = item_page(lane, head, rows) * head_state_tiles + first +
                                    c * (state_chunk / fp32_tile_bytes)});
                }
                noc.async_write_barrier();
                outsb.pop_front(split_tiles);
            };
            for (uint32_t j = 0; j < (pr_rows < 2 ? pr_rows : 2); ++j) {
                fill_row_set(j);
            }
            for (uint32_t j = 0; j < pr_rows; ++j) {
                drain_outsb(j);
                if (j + 2 < pr_rows) {
                    fill_row_set(j + 2);
                }
            }
#else
            for (uint32_t j = 0; j < pr_rows; ++j) {
                fill_row_set(j);
            }
#endif
            if (item + 1 == items) {
                gall.pop_front(2);
            }
#endif
        } else {
            {
                // the item's decay and beta: element (lane, head) of the compute's all-lane gate tiles -> a full tile
                // each
                CircularBuffer gall(cb_gall);
                if (item == 0) {
                    gall.wait_front(2);
                }
                const uint32_t gall_l1 = gall.get_read_ptr();
                CoreLocalMem<volatile uint32_t> decay_elements(gall_l1), beta_elements(gall_l1 + fp32_tile_bytes);
                const uint32_t lane_element = face_element(lane, head);
                const uint32_t decay_bits = decay_elements[lane_element], beta_bits = beta_elements[lane_element];
                CircularBuffer(cb_decay).reserve_back(1);
                fill_words(CircularBuffer(cb_decay).get_write_ptr(), fp32_tile_bytes / 4, decay_bits);
                CircularBuffer(cb_decay).push_back(1);
                CircularBuffer(cb_beta).reserve_back(1);
                fill_words(CircularBuffer(cb_beta).get_write_ptr(), fp32_tile_bytes / 4, beta_bits);
                CircularBuffer(cb_beta).push_back(1);
                if (item + 1 == items) {
                    gall.pop_front(2);
                }
            }
            GDN_STAMP(10 + item);
            if constexpr (!state_in_writer) {
                CircularBuffer(cb_state).push_back(head_state_tiles);
            }

            CircularBuffer(cb_mask).reserve_back(1);
            {
                const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
                fill_words(mask_l1, bf16_tile_bytes / 4, 0);
                CoreLocalMem<volatile uint16_t> elements(mask_l1);
                const uint32_t left = face_element(lane, 0);
                for (uint32_t c = 0; c < 16; ++c) {
                    elements[left + c] = 0x3F80;
                    elements[left + face_elements + c] = 0x3F80;
                }
            }
            CircularBuffer(cb_mask).push_back(1);

            if (item == 0) {
                if constexpr (!GDN_EARLY_SIG) {
                    issue_z(head);
                }
                // the norm weights (needed by the gated norm at the very end only)
                const uint32_t norm_pages[head_tiles] = {0, 1, 2, 3};
                read_pages(cb_w, norm, norm_pages, head_tiles, bf16_tile_bytes);
                noc.async_read_barrier();
                if constexpr (!GDN_EARLY_SIG) {
                    CircularBuffer(cb_z).push_back(head_tiles);
                }
                CircularBuffer(cb_w).push_back(head_tiles);
            }
        }
    }
#if GDN_OUT_SPLIT_TILES && !GDN_ROWS_SNAP
    {
        // the last GDN_OUT_SPLIT_TILES tiles of every item's new state, in item order as the compute hands them over
        // (cb_outsb); the writer RISC (NoC 0) writes the others
        constexpr uint32_t rows = get_compile_time_arg_val(0);
        constexpr uint32_t split_tiles = GDN_OUT_SPLIT_TILES, first = head_state_tiles - split_tiles;
        static_assert(
            state_chunk && (split_tiles * fp32_tile_bytes) % state_chunk == 0,
            "GDN_OUT_SPLIT_TILES needs chunked state");
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg_items0 + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(arg_items0 + 2 * item + 1);
            CircularBuffer outsb(cb_outsb);
            outsb.wait_front(split_tiles);
            for (uint32_t c = 0; c < (skip_state_write ? 0 : split_tiles * fp32_tile_bytes / state_chunk); ++c) {
                noc.async_write(
                    outsb,
                    state_w,
                    state_chunk,
                    {.offset_bytes = c * state_chunk},
                    {.page_id =
                         item_page(lane, head, rows) * head_state_tiles + first + c * (state_chunk / fp32_tile_bytes)});
            }
            noc.async_write_barrier();
            outsb.pop_front(split_tiles);
        }
    }
#endif
    if constexpr (GDN_STATE_WRITE_IN_READER) {
        // the new state of every item, in item order, as the compute hands it over (cb_outs)
        constexpr uint32_t rows = get_compile_time_arg_val(0);
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg_items0 + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(arg_items0 + 2 * item + 1);
            CircularBuffer(cb_outs).wait_front(head_state_tiles);
            if constexpr (state_chunk) {
                for (uint32_t c = 0; c < head_state_tiles * fp32_tile_bytes / state_chunk; ++c) {
                    noc.async_write(
                        CircularBuffer(cb_outs),
                        state_w,
                        state_chunk,
                        {.offset_bytes = c * state_chunk},
                        {.page_id =
                             item_page(lane, head, rows) * head_state_tiles + c * (state_chunk / fp32_tile_bytes)});
                }
            } else {
                for (uint32_t t = 0; t < head_state_tiles; ++t) {
                    noc.async_write(
                        CircularBuffer(cb_outs),
                        state_w,
                        state_w.get_aligned_page_size(),
                        {.offset_bytes = t * fp32_tile_bytes},
                        {.page_id = item_page(lane, head, rows) * head_state_tiles + t});
                }
            }
            noc.async_write_barrier();
            CircularBuffer(cb_outs).pop_front(head_state_tiles);
        }
    }
    noc.async_write_barrier();
    GDN_STAMP(90);
    GDN_DUMP("R");
}
