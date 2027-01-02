// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Circular-buffer plan of the GDN decode op (fused_recurrent_gated_delta_rule), shared by the program factory and the
// reader / compute / writer kernels (and by the LLK gtests of the compute passes). Host and device compile this header,
// so it holds constants only.
//
// All CBs are fp32. The token vectors travel in tiny tiles: a 16x32 tile is face 0 (rows 0-15, cols 0-15, 1 KB) then
// face 1 (cols 16-31); row r of face f sits at byte f*1024 + r*64. A 32x16 tile is face 0 (rows 0-15) then face 1
// (rows 16-31); element (r, 0) sits at byte (r/16)*1024 + (r%16)*64. A 32x32 tile is faces 0..3 (rows 0-15 cols 0-15,
// rows 0-15 cols 16-31, rows 16-31 cols 0-15, rows 16-31 cols 16-31); element (r, 0) sits at byte
// (r/16)*2048 + (r%16)*64.
//
// Per token (Kt = K/32, Vt = V/32, kv = Kt*Vt):
// clang-format off
//   id    name       tile   count     contents                                        producer -> consumer
//   c_0   qk16       16x32  Kt x 2    row 0 = k_hat[ki*32..+32], row 2 = q_tilde[..]  reader -> pass 1 in0, constants in0
//   c_1   kT16       32x16  Kt x 2    column 0 = k_hat[ki*32..+32]                    reader -> pass 2 in0
//   c_2   qcol32     32x32  Kt x 2    column 0 = q_tilde[..]                          reader -> constants pass in1
//   c_3   v16        16x32  Vt x 2    row 0 = v[j*32..+32]                            reader -> vector pass (utd)
//   c_4   gcol32     32x32  1 x 2     column 0 (all 32 rows) = g                      reader -> constants pass (utd)
//   c_5   bcol16     16x32  1 x 2     column 0 (rows 0-15) = beta                     reader -> vector pass (utd)
//   c_6   S          32x32  kv x 2    the state at t = 0, of this unit and the next   reader -> pass 2 seed (utd); c_20 is its matmul view
//   c_7   ones32     32x32  1         all 1.0, written once at kernel start           reader -> constants pass in0
//   c_8   zero32     32x32  1         zeros, written once                             reader -> compute (utd)
//   c_9   ecol32     32x32  1         exp(gcol32): column 0 = e, elsewhere 1          compute -> vector pass, pass 2 (utd)
//   c_10  obf16      n/a    1 page    the writer's bf16 rows of o, Vt x 2 x 32 B       writer scratch (bf16 output only)
//   c_11  craw16     16x32  1         [0, 0] = c = q_tilde . k_hat                    compute -> constants pass
//   c_12  raw64      n/a    1 page    the 64-byte DRAM-aligned chunks of bf16 rows      reader scratch (bf16 inputs only)
//   c_13  u16        16x32  Vt        row 0 = u, rows 1-15 exactly zero               compute -> pass 2 in1
//   c_14  s2         32x32  kv        state ring (ping)                               compute -> compute (utd); c_21 is its matmul view
//   c_15  s3         32x32  kv        state ring (pong)                               compute -> compute (utd); c_22 is its matmul view
//   c_16  out16      16x32  Vt x 2    row 0 = o (fp32; the writer rounds to bf16)      compute -> writer
//   c_17  state_out  32x32  kv x 2    per-token or final state                        compute -> writer
//   c_18  blkidx     n/a    1 page    ring-mode block-index scratch (uint32 [BH])     reader
//   c_19  ebc16      16x32  1         column 0: rows 0-3 = e, 4-7 = beta, 8-11 = c    compute constants pass -> vector pass (utd)
//   c_20  S_mm       32x32  kv        matmul view of c_6 (same L1, never pushed)      pass 1 in1
//   c_21  s2_mm      32x32  kv        matmul view of c_14 (same L1, never pushed)     pass 1 in1
//   c_22  s3_mm      32x32  kv        matmul view of c_15 (same L1, never pushed)     pass 1 in1
//   c_23  qk16_utd   16x32  Kt x 2    utd view of c_0 (same L1; read pointer synced)  constants pass copies (the norm)
//   c_24  ncol16     16x32  1         column 0 rows 0, 2 = ik, s_q                    compute constants pass -> ebc16 (utd)
// clang-format on
// "utd": the factory lists the CB with UnpackToDestMode::UnpackToDestFp32 (it is only ever read by copy_tile into
// DEST). Every CB sized exactly `count` tiles cycles through the same L1 slots token after token, so the reader writes
// the zero paddings once at kernel start and only the live rows / columns per token.
//
// State CBs (S, s2, s3) are each one allocation under two ids (one CircularBufferConfig, two buffer indices), a
// StateCb below. The `utd` id is UnpackToDestFp32 and owns all the flow control: it is reserved, pushed, waited on and
// popped. The `mm` id is a format view for the read-pass matmul (a utd CB cannot be a matmul operand: the jit-build
// gives it the Float32 unpack format and the matmul reads garbage from SrcA; measured on Blackhole)
// and is never reserved, pushed, waited on or popped. For the ring CBs s2 and s3 that is sound because each holds
// exactly one state (kv tiles, single-buffered) and every token produces and consumes it whole: the read and write
// pointers of both ids start at the CB base and wrap back to it after kv tiles, so tile i sits at base + i tiles for
// every id, every token. The unpack thread waits on the utd id before it unpacks through the mm view, and that wait is
// the only ordering the view needs. The factory checks the one-state sizing (add_state_cb); the compute passes check
// the pointers under LLK asserts (gdn_decode::check_state_views).
// When a core runs several units, S holds two states (state_S_nbuf), so the reader lands the next unit's state while
// this unit runs; with one unit a core it holds one, as the ring CBs do. Two states sit at the base and one state in,
// in turn, so the view cannot stay at the base: the compute copies the utd id's read
// pointer into the view before the read pass of token 0 (gdn_decode::sync_cb_view, as qk16's utd view does).
// (The reader pushes a t = 0 state in column groups of Kt tiles as the columns land and the read pass waits for it
// column by column; the pushes move the write pointer only.)
#pragma once

#include <array>
#include <cstdint>

namespace gdn_decode_cb {

constexpr uint32_t qk16 = 0;
constexpr uint32_t kT16 = 1;
constexpr uint32_t qcol32 = 2;
constexpr uint32_t v16 = 3;
constexpr uint32_t gcol32 = 4;
constexpr uint32_t bcol16 = 5;
constexpr uint32_t S = 6;
constexpr uint32_t ones32 = 7;
constexpr uint32_t zero32 = 8;
constexpr uint32_t ecol32 = 9;
constexpr uint32_t obf16 = 10;         // the writer's bf16 landing for o's rows (bf16 output only; was r16)
constexpr uint32_t freed_r16 = obf16;  // the name the math header's TokenCbs still uses; never touched by the compute
constexpr uint32_t craw16 = 11;
constexpr uint32_t raw64 = 12;  // the reader's bf16 landing zone (64 B chunks), allocated only with bf16 inputs
constexpr uint32_t freed_ccol32 = raw64;  // the name the math header's TokenCbs still uses; never read by the compute
constexpr uint32_t u16 = 13;
constexpr uint32_t s2 = 14;
constexpr uint32_t s3 = 15;
constexpr uint32_t out16 = 16;
constexpr uint32_t state_out = 17;
constexpr uint32_t blkidx = 18;
constexpr uint32_t ebc16 = 19;  // the vector pass's constants tile (e, beta, c in column 0), compute-internal
constexpr uint32_t S_mm = 20;   // matmul-operand id of S (same L1 as c_6)
constexpr uint32_t s2_mm = 21;  // matmul-operand id of s2 (same L1 as c_14)
constexpr uint32_t s3_mm = 22;  // matmul-operand id of s3 (same L1 as c_15)

constexpr uint32_t qk16_utd = 23;  // the exact-copy view of qk16 for the norm's squares (never pushed; pointer synced)
constexpr uint32_t ncol16 = 24;    // the norm scalars ik, s_q in column 0 rows 0 and 2, compute-internal
constexpr uint32_t num_cbs = 25;   // c_0 .. c_24 (blkidx only in ring mode, raw64 only with bf16 inputs)
// A state CB under its two ids (see the note above). single(id) is the degenerate pair for a CB that is only ever
// copied, never a matmul operand (a test's output CB).
struct StateCb {
    uint32_t utd;
    uint32_t mm;
    static constexpr StateCb single(uint32_t id) { return StateCb{id, id}; }
};
constexpr StateCb state_S{S, S_mm};
constexpr StateCb state_s2{s2, s2_mm};
constexpr StateCb state_s3{s3, s3_mm};
constexpr std::array<StateCb, 3> state_cbs = {{state_S, state_s2, state_s3}};
// The compute kernel's state ring: the reader's S at t = 0, then s2 / s3 alternate (a token reads one, writes the
// other).
constexpr StateCb state_cur(uint32_t t) { return t == 0 ? state_S : ((t & 1u) ? state_s2 : state_s3); }
constexpr StateCb state_next(uint32_t t) { return (t & 1u) ? state_s3 : state_s2; }

// States the S CB holds when a core runs several units, one after the other: this unit's and the next unit's. A core
// with one unit holds one state, which saves a state's L1.
constexpr uint32_t state_S_nbuf = 2;

// The reader's per-token CBs (qk16, kT16, qcol32, v16, gcol32, bcol16) hold this many tokens, so the reader builds
// token t+1 while the compute consumes token t (decode_token pops its inputs only at its end). The reader zero-fills
// every slot set once at kernel start; the per-token reserve/push walks the slot sets in a fixed order, across the
// units of a core too.
constexpr uint32_t token_cb_nbuf = 2;

// Tile dims {rows, cols} per CB id (blkidx is not a tile CB; its entry is a placeholder).
constexpr std::array<uint32_t, 2> tile_16x32 = {16, 32};
constexpr std::array<uint32_t, 2> tile_32x16 = {32, 16};
constexpr std::array<uint32_t, 2> tile_32x32 = {32, 32};

constexpr std::array<std::array<uint32_t, 2>, num_cbs> tile_dims = {{
    tile_16x32,  // c_0  qk16
    tile_32x16,  // c_1  kT16
    tile_32x32,  // c_2  qcol32
    tile_16x32,  // c_3  v16
    tile_32x32,  // c_4  gcol32
    tile_16x32,  // c_5  bcol16
    tile_32x32,  // c_6  S
    tile_32x32,  // c_7  ones32
    tile_32x32,  // c_8  zero32
    tile_32x32,  // c_9  ecol32
    tile_16x32,  // c_10 obf16 (placeholder: 32 B rows, writer-private)
    tile_16x32,  // c_11 craw16
    tile_32x32,  // c_12 raw64 (placeholder: 64 B pages, reader-private)
    tile_16x32,  // c_13 u16
    tile_32x32,  // c_14 s2
    tile_32x32,  // c_15 s3
    tile_16x32,  // c_16 out16
    tile_32x32,  // c_17 state_out
    tile_32x32,  // c_18 blkidx (placeholder)
    tile_16x32,  // c_19 ebc16
    tile_32x32,  // c_20 S_mm
    tile_32x32,  // c_21 s2_mm
    tile_32x32,  // c_22 s3_mm
    tile_16x32,  // c_23 qk16_utd
    tile_16x32,  // c_24 ncol16
}};

// CBs read only by copy_tile into DEST: the factory lists them with UnpackToDestMode::UnpackToDestFp32.
constexpr std::array<bool, num_cbs> unpack_to_dest_fp32 = {{
    false,  // c_0  qk16      (matmul in0)
    false,  // c_1  kT16      (matmul in0)
    false,  // c_2  qcol32    (matmul in1)
    true,   // c_3  v16
    true,   // c_4  gcol32
    true,   // c_5  bcol16
    true,   // c_6  S
    false,  // c_7  ones32    (bcast-scalar in0)
    true,   // c_8  zero32
    true,   // c_9  ecol32
    false,  // c_10 obf16     (writer-private)
    false,  // c_11 craw16    (bcast-scalar in1)
    false,  // c_12 raw64     (reader-private)
    false,  // c_13 u16       (matmul in1)
    true,   // c_14 s2
    true,   // c_15 s3
    false,  // c_16 out16
    false,  // c_17 state_out
    false,  // c_18 blkidx
    true,   // c_19 ebc16
    false,  // c_20 S_mm      (matmul view of c_6)
    false,  // c_21 s2_mm     (matmul view of c_14)
    false,  // c_22 s3_mm     (matmul view of c_15)
    true,   // c_23 qk16_utd  (the utd view of c_0)
    true,   // c_24 ncol16
}};
// Every state CB: the utd id unpacks to DEST, its matmul view does not, and the two share the tile dims.
constexpr bool state_views_consistent() {
    for (const StateCb& s : state_cbs) {
        // Element-wise: the kernels compile as C++17, where std::array's operator!= is not constexpr.
        const bool same_dims = tile_dims[s.utd][0] == tile_dims[s.mm][0] && tile_dims[s.utd][1] == tile_dims[s.mm][1];
        if (!unpack_to_dest_fp32[s.utd] || unpack_to_dest_fp32[s.mm] || !same_dims) {
            return false;
        }
    }
    return true;
}
static_assert(state_views_consistent(), "a state CB's utd id must be UnpackToDestFp32 and its mm view must not be");

// Byte size of an fp32 tile of the given dims.
constexpr uint32_t tile_bytes(std::array<uint32_t, 2> dims) { return dims[0] * dims[1] * 4u; }

// The L1 bytes of one unit's CBs, as the program factory allocates them (it checks its total against this, and the
// op's pick of the slices skips a count whose buffers do not fit). Kt x Vs state tiles a unit; S holds s_nbuf states;
// obf16 only with a bf16 o; raw64 only with a bf16 input; the ring's block-index page (0 without the ring).
constexpr uint64_t tile_bytes_of(uint32_t id) { return tile_bytes(tile_dims[id]); }
constexpr uint64_t unit_l1_bytes(
    uint64_t Kt, uint64_t Vs, uint64_t s_nbuf, bool bf16_out, bool bf16_in, uint64_t blk_page_bytes) {
    const uint64_t kvs = Kt * Vs;
    const uint64_t nb = token_cb_nbuf;
    return nb * Kt * (tile_bytes_of(qk16) + tile_bytes_of(kT16) + tile_bytes_of(qcol32)) +
           nb * Vs * tile_bytes_of(v16) + nb * (tile_bytes_of(gcol32) + tile_bytes_of(bcol16)) +
           s_nbuf * kvs * tile_bytes_of(S) + tile_bytes_of(ones32) + tile_bytes_of(zero32) + tile_bytes_of(ecol32) +
           tile_bytes_of(craw16) + tile_bytes_of(ebc16) + tile_bytes_of(ncol16) + Vs * tile_bytes_of(u16) +
           kvs * (tile_bytes_of(s2) + tile_bytes_of(s3)) + 2 * Vs * tile_bytes_of(out16) +
           (bf16_out ? Vs * 2 * 32 : 0) + 2 * kvs * tile_bytes_of(state_out) +
           (bf16_in ? ((2 * Kt + Vs) * 2 + 2) * 64 : 0) + blk_page_bytes;
}

// Byte offsets inside the tiles the reader builds (see the layout notes above).
constexpr uint32_t face_bytes_16x16 = 16u * 16u * 4u;  // 1024
constexpr uint32_t row_bytes = 16u * 4u;               // 64: one 16-element face row

// 16x32 tile: byte offset of row r, columns [16*f, 16*f + 16).
constexpr uint32_t off_16x32(uint32_t r, uint32_t f) { return f * face_bytes_16x16 + r * row_bytes; }
// 32x16 tile: byte offset of element (r, 0).
constexpr uint32_t off_32x16_col0(uint32_t r) { return (r / 16u) * face_bytes_16x16 + (r % 16u) * row_bytes; }
// 32x32 tile: byte offset of element (r, 0).
constexpr uint32_t off_32x32_col0(uint32_t r) { return (r / 16u) * 2u * face_bytes_16x16 + (r % 16u) * row_bytes; }
// 32x32 tile: byte offset of row r, columns [16*f, 16*f + 16) for f in {0, 1} (r < 16) -- the live row 0 of today's
// host-prepared [1, D] tiles sits at off_32x32_row(0, 0) and off_32x32_row(0, 1).
constexpr uint32_t off_32x32_row(uint32_t r, uint32_t f) {
    return (r / 16u) * 2u * face_bytes_16x16 + f * face_bytes_16x16 + (r % 16u) * row_bytes;
}

}  // namespace gdn_decode_cb
