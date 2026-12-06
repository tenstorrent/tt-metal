// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// R16 matmul compute kernel (Wormhole B0).
//
// A core's region of C is 2R x 2P tiles (R row pairs, P column pairs). It is computed as Dst
// blocks of G row pairs x C column pairs (G * C <= 4 fills a bfloat16 Dst, <= 2 a float32 Dst),
// each accumulated in Dst over all of K and packed once.
// Each k step is a rank-16 update of the whole Dst block: SrcB holds the 4 A faces of one 16-wide
// k slice of one row pair (an A slab), SrcA holds 4 B faces of the same slice (a B slab), so all
// 16 face products of a Src pair are useful (32 MVMUL per phase). A (row pair, column pair)
// product is a "combo".
//
// Two schedules feed the combos of a k step:
//   - reuse (G = C = 2): both A slabs stay in the two SrcB banks and both B slabs in the two SrcA
//     banks, so each slab is unpacked once: 2 Src rows per MVMUL.
//   - stream (any other G, C): one A slab is held while C B slabs pass through SrcA, per row
//     pair: 2 * (1 + C) / C Src rows per MVMUL.
//
// Operand strips are read in place, in tensor order, bfloat16 or bfloat8_b each:
//   A: [row tile 0..2R-1][k tile]
//   B: [k tile][column tile 0..2P-1]
// A strip sits in the core's CB memory, or, on the core that owns it, in the input tensor (the
// runtime arguments then give its address). The CB page counts only tell how much of a strip
// has arrived; see the chunk arguments.
// A reuse block ends with a tail of a few k steps in which the two combos of row pair a0 are
// finished first: their tiles are packed while the combos of a1 are finished.
// Output: per Dst block, 4 tiles per combo in Dst order; with R16_OUT_IN_PLACE cb_out is the
// core's output shard and tiles are packed at their final position.

#include <cstdint>
#include <utility>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "r16_block.hpp"

namespace {

constexpr uint32_t DST_ROWS = 1024;
// Dst holds 16 bfloat16 tiles or 8 float32 tiles. In float32 mode rows 512.. address the same
// storage as rows 256.., so stepping combos by DST_ROWS / combos still lands each combo on its
// own tiles and wraps to row 0, for up to 2 combos.
constexpr uint32_t DST_TILES = DST_ACCUM_MODE ? 8 : 16;
// Math posts it when the first row pair of a reuse block is complete; see r16_math_tail_row_pair.
constexpr uint32_t SEM_ROW_PAIR_DONE = semaphore::MATH_DONE;

#ifdef TRISC_UNPACK

// Arguments after the address mode follow the stock matmul UNPACR: multi-context mode on, context 0.
#define R16_UNPACR(src, addr_mode, flip) \
    TTI_UNPACR(src, addr_mode, 0, 0, 0, 1, flip, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1)

// Where and in which format the unpackers find the operand strips.
struct R16Strips {
    bool a_bfp8;
    bool b_bfp8;
    uint32_t kt_dim;
    uint32_t region_cols;

    // Replay buffer layout of the unpack thread: the A slab program, then the B slab program.
    constexpr uint32_t a_slab_len() const { return a_bfp8 ? 13 : 6; }
    constexpr uint32_t b_slab_len() const { return b_bfp8 ? 10 : 3; }
    constexpr uint32_t b_slab_at() const { return a_slab_len(); }
};

// A bfloat8_b tile is 64 row exponents followed by 1024 mantissas. The unpacker finds a datum's
// exponent and its mantissa from the same read index, at 1/16 byte and 1 byte per datum, so one
// base address cannot span tiles the way it does for bfloat16. Each tile is unpacked in its own
// frame instead: the strip base plus the tile's offset, which the slab program moves from a GPR
// into the unpacker's offset register (16 bits of 16-byte words).
constexpr uint32_t BFP8_TILE_WORDS = 68;
// GPRs of the unpack thread that the LLK register map leaves free.
constexpr uint32_t GPR_A_TILE = 14;  // offset of the A tile being unpacked
constexpr uint32_t GPR_A_STEP = 15;  // from a row tile to the next: one strip row
constexpr uint32_t GPR_B_TILE = 17;  // offset of the B tile being unpacked
constexpr uint32_t GPR_B_STEP = 40;  // from a column tile to the next: one tile

// L1 address of a strip in the unpacker's units: 16-byte words, minus the one-word tile header
// the unpacker always skips.
inline uint32_t r16_strip_base(uint32_t cb, uint32_t owned_strip_addr) {
    return (owned_strip_addr ? owned_strip_addr >> 4 : get_local_cb_interface(cb).fifo_rd_ptr) - 1;
}

inline void r16_unpack_init(uint32_t cb_a, uint32_t cb_b, const R16Strips& strips) {
    // The config writes below are MMIO; they must not overtake instructions still queued by init.
    tensix_sync();
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();

    // Read index = ((W * z_dim + Z) * y_dim + Y) * x_dim + X. TileDescriptor word 1 = y_dim | z_dim << 16.
    // B (unpacker 0): x unit is a half tile (2 faces).
    cfg[THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32] = 512 | (512 << 16);
    if (strips.b_bfp8) {
        // Within one tile: Z = k half.
        cfg[THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1] = 1 | (2 << 16);
    } else {
        // Over the strip: W = k tile, Y = half tile within the k tile.
        cfg[THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1] = 1 | ((2 * strips.region_cols) << 16);
    }
    // A (unpacker 1): x unit is a face.
    if (strips.a_bfp8) {
        // Within one tile: Z = row half, Y = k half.
        cfg[THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1] = 2 | (2 << 16);
    } else {
        // Over the strip: W = row pair, Z = row tile of the pair, Y = face within the row.
        cfg[THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1] = (4 * strips.kt_dim) | (2 << 16);
    }

    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = r16_strip_base(cb_b, get_arg_val<uint32_t>(1));
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = r16_strip_base(cb_a, get_arg_val<uint32_t>(0));
    cfg[THCON_SEC0_REG7_Offset_address_ADDR32] = 0;
    cfg[THCON_SEC1_REG7_Offset_address_ADDR32] = 0;
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

    // The offset shares its config word with fields in the upper half: the GPRs keep that half 0.
    TTI_SETDMAREG(0, 0, 0, HI_16(GPR_A_TILE));
    TTI_SETDMAREG(0, 0, 0, HI_16(GPR_B_TILE));
    TT_SETDMAREG(0, BFP8_TILE_WORDS * strips.kt_dim, 0, LO_16(GPR_A_STEP));
    TTI_SETDMAREG(0, 0, 0, HI_16(GPR_A_STEP));
    TTI_SETDMAREG(0, BFP8_TILE_WORDS, 0, LO_16(GPR_B_STEP));
    TTI_SETDMAREG(0, 0, 0, HI_16(GPR_B_STEP));

    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1011);
    TTI_SETADCXX(p_setadc::UNP_A, 2 * 16 * 16 - 1, 0);  // B: 32 rows per UNPACR
    TTI_SETADCXX(p_setadc::UNP_B, 16 * 16 - 1, 0);      // A: 16 rows per UNPACR

    // Address mode bits: (Ch1Y << 6) | (Ch1Z << 4) | (Ch0Y << 2) | Ch0Z.
    // Ch0 steps the L1 read position, Ch1 steps the Src write position (Z = 16 rows).
    TT_REPLAY(0, strips.a_slab_len() + strips.b_slab_len(), 0, 1);
    if (strips.a_bfp8) {
        // A slab -> SrcB: one k half of both row halves of two row tiles, a frame per tile.
        // An UNPACR sees a WRCFG only from two instructions behind it, as the LLK also spaces them.
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);  // read Z = 0, write Z = 0
        TTI_WRCFG(GPR_A_TILE, p_cfg::WRCFG_32b, THCON_SEC1_REG7_Offset_address_ADDR32);
        TTI_NOP;
        TTI_NOP;
        R16_UNPACR(p_srcs::SrcB, (1 << 4) | 1, 0);  // -> rows 0;  read Z+1, write +16 rows
        R16_UNPACR(p_srcs::SrcB, (1 << 4), 0);      // -> rows 16; write +16 rows
        TTI_ADDDMAREG(0, GPR_A_TILE, GPR_A_STEP, GPR_A_TILE);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0001);  // read Z = 0
        TTI_WRCFG(GPR_A_TILE, p_cfg::WRCFG_32b, THCON_SEC1_REG7_Offset_address_ADDR32);
        TTI_NOP;
        TTI_NOP;
        R16_UNPACR(p_srcs::SrcB, (1 << 4) | 1, 0);  // -> rows 32
        R16_UNPACR(p_srcs::SrcB, 0, 1);             // -> rows 48
    } else {
        // A slab -> SrcB. Faces f and f+2 of both row tiles, visited so the read counters only ever
        // step forward: (tile 0, f) (tile 1, f) (tile 1, f+2) (tile 0, f+2). SrcB row = 16 * (2 * tile + half).
        R16_UNPACR(p_srcs::SrcB, (2 << 4) | 1, 0);          // -> rows 0;  read Z+1, write +32 rows
        R16_UNPACR(p_srcs::SrcB, (1 << 4) | (2 << 2), 0);   // -> rows 32; read Y+2, write +16 rows
        R16_UNPACR(p_srcs::SrcB, 0, 0);                     // -> rows 48
        TTI_SETADCZW(p_setadc::UNP_B, 0, 1, 0, 0, 0b0101);  // read Z = 0, write Z = 1
        R16_UNPACR(p_srcs::SrcB, 0, 1);                     // -> rows 16
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100);
    }
    if (strips.b_bfp8) {
        // B slab -> SrcA: one k half of two adjacent column tiles, a frame per tile.
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0100);  // write Z = 0
        TTI_WRCFG(GPR_B_TILE, p_cfg::WRCFG_32b, THCON_SEC0_REG7_Offset_address_ADDR32);
        TTI_NOP;
        TTI_NOP;
        R16_UNPACR(p_srcs::SrcA, (2 << 4), 0);  // -> rows 0; write +32 rows
        TTI_ADDDMAREG(0, GPR_B_TILE, GPR_B_STEP, GPR_B_TILE);
        TTI_WRCFG(GPR_B_TILE, p_cfg::WRCFG_32b, THCON_SEC0_REG7_Offset_address_ADDR32);
        TTI_NOP;
        TTI_NOP;
        R16_UNPACR(p_srcs::SrcA, 0, 1);  // -> rows 32
    } else {
        // B slab -> SrcA: one k half of two adjacent column tiles.
        R16_UNPACR(p_srcs::SrcA, (2 << 4) | (2 << 2), 0);  // read +2 half tiles, write +32 rows
        R16_UNPACR(p_srcs::SrcA, (2 << 2), 1);             // read +2 half tiles
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b0100);
    }
}

inline void r16_unpack_a_slab(const R16Strips& strips, uint32_t row_pair, uint32_t kt, uint32_t kh) {
    if (strips.a_bfp8) {
        TT_SETADC(p_setadc::UNP_B, 0, 1, kh);
        TT_SETDMAREG(0, BFP8_TILE_WORDS * (2 * row_pair * strips.kt_dim + kt), 0, LO_16(GPR_A_TILE));
    } else {
        TT_SETADC(p_setadc::UNP_B, 0, 3, row_pair);
        TT_SETADC(p_setadc::UNP_B, 0, 1, 4 * kt + kh);
    }
    TT_REPLAY(0, strips.a_slab_len(), 0, 0);
}

inline void r16_unpack_b_slab(const R16Strips& strips, uint32_t col_pair, uint32_t kt, uint32_t kh) {
    if (strips.b_bfp8) {
        TT_SETADC(p_setadc::UNP_A, 0, 2, kh);
        TT_SETDMAREG(0, BFP8_TILE_WORDS * (kt * strips.region_cols + 2 * col_pair), 0, LO_16(GPR_B_TILE));
    } else {
        TT_SETADC(p_setadc::UNP_A, 0, 3, kt);
        TT_SETADC(p_setadc::UNP_A, 0, 1, 4 * col_pair + kh);
    }
    TT_REPLAY(strips.b_slab_at(), strips.b_slab_len(), 0, 0);
}

// Stream schedule, one k step: per row pair, one A slab then the block's B slabs.
inline void r16_unpack_k_step_stream(const R16Strips& strips, const R16Block& block, uint32_t kt, uint32_t kh) {
    for (uint32_t g = 0; g < block.g_dim; ++g) {
        r16_unpack_a_slab(strips, block.first_row_pair + g, kt, kh);
        for (uint32_t c = 0; c < block.c_dim; ++c) {
            r16_unpack_b_slab(strips, block.first_col_pair + c, kt, kh);
        }
    }
}

// Reuse schedule: slabs a0 a1 (SrcB) and b0 b1 (SrcA) of a k step are each unpacked once and
// consumed as (a0 b0) (a0 b1) (a1 b1) (a1 b0).
//
// SrcB is a plain two-bank FIFO: each A slab serves two consecutive combos, so its successor
// has two combos to load. A slabs take four UNPACRs and need that time.
// SrcA is not a FIFO: b0 serves the first and the last combo. Its bank frees last, yet the
// unpacker would refill it first, and that refill (the next b0) is needed first. So the unpacker
// must refill b1's bank first, which means skipping b0's bank. The only way to advance the
// unpacker's bank is to hand the current bank to the FPU, and that is only clean on a bank the
// FPU does not hold. Hence: the FPU gives b0's bank back when it leaves it after the first
// combo; the unpacker waits for that, hands the bank straight back without writing it (b0 is
// still in it), and is then positioned on b1's bank.
//
// The first halves of a step (a0, b0) are loaded during the previous step, so the k step is
// issued in two parts.
inline void r16_unpack_reuse_first_half(const R16Strips& strips, const R16Block& block, uint32_t kt, uint32_t kh) {
    r16_unpack_a_slab(strips, block.first_row_pair, kt, kh);
    r16_unpack_b_slab(strips, block.first_col_pair, kt, kh);
}

inline void r16_unpack_reuse_second_half(const R16Strips& strips, const R16Block& block, uint32_t kt, uint32_t kh) {
    r16_unpack_b_slab(strips, block.first_col_pair + 1, kt, kh);
    r16_unpack_a_slab(strips, block.first_row_pair + 1, kt, kh);
    // The hand-back must wait for b0's bank to be released, and for unpacker 0 to drain: started
    // early it takes effect before the last rows of b1 are written and they land in b0's bank.
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK0 | p_stall::SRCA_CLR);
    TTI_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_SET_DVALID);
}

#endif  // TRISC_UNPACK

#ifdef TRISC_MATH

constexpr uint32_t MVMUL_PER_COMBO = 32;
constexpr uint32_t LAST_DST_ROW = 248;

// Dst row of MVMUL n within a combo. a = A face, b = B face, h = 8-row half of the A face.
// Dst tile slot within the combo is 2 * (b >> 1) + (a >> 1); face is 2 * (a & 1) + (b & 1).
constexpr uint32_t dst_row(uint32_t n) {
    const uint32_t b = n >> 3;
    const uint32_t a = (n >> 1) & 3;
    const uint32_t h = n & 1;
    return 128 * (b >> 1) + 64 * (a >> 1) + 32 * (a & 1) + 16 * (b & 1) + 8 * h;
}
static_assert(dst_row(MVMUL_PER_COMBO - 1) == LAST_DST_ROW);

constexpr uint32_t PHASES = MATH_FIDELITY == MathFidelity::LoFi ? 1 : to_underlying(MATH_FIDELITY);

// The MVMULs of a combo, as replayed. They are emitted as constants: building the 31
// instructions at run time kept the math thread busy for longer than the first operands take
// to arrive.
template <uint32_t n>
inline void r16_record_mvmul() {
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, (n & 7) == 7 ? ADDR_MOD_1 : ADDR_MOD_0, dst_row(n));
}

template <std::size_t... n>
inline void r16_record_combo(std::index_sequence<n...>) {
    (r16_record_mvmul<n>(), ...);
}

template <uint32_t c_dim, uint32_t combos, bool reuse>
inline void r16_math_init() {
    // SrcB walks 8 rows per MVMUL and wraps after one slab; SrcA steps one face every 8 MVMULs.
    // A combo ends by moving Dst to the next combo; the step is chosen so Dst wraps to row 0
    // after the last combo of a k step.
    // Slots 4..7 mirror 0..3 and every slot clears the bias bit, so a stale ExtraAddrModBit
    // cannot select a different sequence.
    constexpr int16_t combo_rows = DST_ROWS / combos;
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 8}, .bias = {.clr = 1}}.set(ADDR_MOD_0);
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 8}, .bias = {.clr = 1}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 8}, .fidelity = {.incr = 1}, .bias = {.clr = 1}}.set(ADDR_MOD_2);
    addr_mod_t{
        .srca = {.incr = 16},
        .srcb = {.incr = 8},
        .dest = {.incr = combo_rows},
        .fidelity = {.clr = 1},
        .bias = {.clr = 1}}
        .set(ADDR_MOD_3);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 8}, .bias = {.clr = 1}}.set(ADDR_MOD_4);
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 8}, .bias = {.clr = 1}}.set(ADDR_MOD_5);
    addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 8}, .fidelity = {.incr = 1}, .bias = {.clr = 1}}.set(ADDR_MOD_6);
    addr_mod_t{
        .srca = {.incr = 16},
        .srcb = {.incr = 8},
        .dest = {.incr = combo_rows},
        .fidelity = {.clr = 1},
        .bias = {.clr = 1}}
        .set(ADDR_MOD_7);

    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);
    TTI_SEMINIT(1, 0, semaphore::t6_sem(SEM_ROW_PAIR_DONE));

    TTI_REPLAY(0, MVMUL_PER_COMBO - 1, 0, 1);
    r16_record_combo(std::make_index_sequence<MVMUL_PER_COMBO - 1>{});

    if constexpr (!reuse) {
        // One MOP = one row pair of one k step: c_dim combos x phases x 32 MVMUL. The last MVMUL
        // of a combo returns the SrcA bank; the last MVMUL of the MOP also returns the SrcB bank.
        ckernel_template mop(
            c_dim,
            PHASES,
            TT_OP_REPLAY(0, MVMUL_PER_COMBO - 1, 0, 0),
            TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, LAST_DST_ROW));
        mop.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, LAST_DST_ROW));
        mop.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, LAST_DST_ROW));
        mop.program();
    }

    math::reset_counters(p_setrwc::SET_ABD_F);
}

// All phases of one combo but its last MVMUL, which carries the bank flips.
inline void r16_math_combo_body() {
    for (uint32_t phase = 0; phase + 1 < PHASES; ++phase) {
        TTI_REPLAY(0, MVMUL_PER_COMBO - 1, 0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, LAST_DST_ROW);
    }
    TTI_REPLAY(0, MVMUL_PER_COMBO - 1, 0, 0);
}

// Reuse schedule, one k step: (a0 b0) (a0 b1) (a1 b1) (a1 b0). See r16_unpack_reuse_second_half.
inline void r16_math_k_step_reuse() {
    r16_math_combo_body();
    TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, LAST_DST_ROW);  // to b1; b0's bank goes around the unpacker
    r16_math_combo_body();
    TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_3, LAST_DST_ROW);  // a0 done, to a1
    r16_math_combo_body();
    TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, LAST_DST_ROW);  // b1 done, back to b0
    r16_math_combo_body();
    TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, LAST_DST_ROW);  // a1 and b0 done
}

// Tail of a reuse block, one row pair: `steps` k steps of the two combos that share its A slab.
// Dst returns to the row pair's first combo after each k step, and moves on to the next row pair
// (or around to row 0) after the last.
//
// The tail lets pack overlap math: once a0's two combos are complete their 8 tiles are packed,
// while math finishes a1's two combos over the same k steps. It costs slab loads: a row pair
// alone takes 3 slabs per 2 combos, where a full k step takes 4 slabs per 4 combos.
inline void r16_math_tail_row_pair(uint32_t steps) {
    TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::C_TO_CR_MODE, 0, 0, 0, 0);  // Dst_Cr = Dst
    for (uint32_t step = 0; step < steps; ++step) {
        r16_math_combo_body();
        TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, LAST_DST_ROW);
        r16_math_combo_body();
        TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, LAST_DST_ROW);
        if (step + 1 < steps) {
            TTI_INCRWC(p_setrwc::CR_D, 0, 0, 0);  // Dst = Dst_Cr
        }
    }
}

#endif  // TRISC_MATH

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t kt_dim = get_compile_time_arg_val(3);
    constexpr R16BlockGrid grid{
        .row_blocks = get_compile_time_arg_val(4),
        .col_blocks = get_compile_time_arg_val(5),
        .g_dim = get_compile_time_arg_val(6),
        .c_dim = get_compile_time_arg_val(7),
    };
    // Operands arrive in chunks of this many k tiles: an A chunk spans the row tiles of one row
    // block, a B chunk the column tiles of one column block. Row blocks and column blocks arrive
    // in the order the Dst blocks use them.
    constexpr uint32_t a_chunk_kt = get_compile_time_arg_val(8);
    constexpr uint32_t b_chunk_kt = get_compile_time_arg_val(9);
    // Reuse blocks only: k steps at the end of a block that are done row pair by row pair.
    constexpr uint32_t tail_steps = get_compile_time_arg_val(12);
    constexpr uint32_t steps_per_block = 2 * kt_dim;
    static_assert(tail_steps == 0 || (grid.reuse() && tail_steps < steps_per_block));
#ifdef TRISC_UNPACK
    constexpr R16Strips strips{
        .a_bfp8 = get_compile_time_arg_val(10) != 0,
        .b_bfp8 = get_compile_time_arg_val(11) != 0,
        .kt_dim = kt_dim,
        .region_cols = grid.region_cols(),
    };
    // A tile's frame offset has to fit the unpacker's 16-bit offset register.
    static_assert(BFP8_TILE_WORDS * grid.region_rows() * kt_dim <= 0x10000);
    static_assert(BFP8_TILE_WORDS * grid.region_cols() * kt_dim <= 0x10000);
#endif

    static_assert(grid.tiles_per_block() <= DST_TILES);
    // Dst is stepped by DST_ROWS / combos per combo and has to be back at row 0 after the last.
    static_assert((DST_TILES / R16BlockGrid::TILES_PER_COMBO) % grid.combos() == 0);
    constexpr uint32_t a_tiles_per_kt = 2 * grid.g_dim;
    constexpr uint32_t a_chunks_per_block = kt_dim / a_chunk_kt;
    constexpr uint32_t b_tiles_per_kt = 2 * grid.c_dim;
    constexpr uint32_t b_chunks_per_block = kt_dim / b_chunk_kt;
    constexpr uint32_t a_total_tiles = grid.region_rows() * kt_dim;
    constexpr uint32_t b_total_tiles = grid.region_cols() * kt_dim;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out);
    matmul_init(cb_a, cb_b);
    UNPACK((r16_unpack_init(cb_a, cb_b, strips)));
    MATH((r16_math_init<grid.c_dim, grid.combos(), grid.reuse()>()));

    // The column block this core's region starts with. An in-place output is not written out, so
    // its regions all start with the first.
#ifdef R16_OUT_IN_PLACE
    constexpr uint32_t first_col_block = 0;
    cb_reserve_back(cb_out, grid.region_rows() * grid.region_cols());
#else
    const uint32_t first_col_block = get_arg_val<uint32_t>(2);
#endif

    for (uint32_t index = 0; index < grid.num_blocks(); ++index) {
        [[maybe_unused]] const R16Block block = grid.block(index, first_col_block);
        tile_regs_acquire();

#ifdef TRISC_UNPACK
        // The unpack thread issues every block up front; data arrival and bank hand-offs pace it.
        if (index == 0) {
#ifdef R16_PRELOAD
            // Benchmark mode: the kernel is timed with every operand tile already in L1.
            cb_wait_front(cb_a, a_total_tiles);
            cb_wait_front(cb_b, b_total_tiles);
#endif
            DeviceZoneScopedN("R16-UNPACK");
            // A row block's A rows are first used by a block of the first column block, a column
            // block's B columns by its first block. Those blocks run while the data arrives.
            auto wait_operands = [&](const R16Block& at, uint32_t kt) {
                if (at.col_block == 0 && kt % a_chunk_kt == 0) {
                    const uint32_t chunks = at.row_block * a_chunks_per_block + kt / a_chunk_kt + 1;
                    cb_wait_front(cb_a, a_tiles_per_kt * a_chunk_kt * chunks);
                }
                if (at.row_block == 0 && kt % b_chunk_kt == 0) {
                    const uint32_t chunks = at.col_block * b_chunks_per_block + kt / b_chunk_kt + 1;
                    cb_wait_front(cb_b, b_tiles_per_kt * b_chunk_kt * chunks);
                }
            };
            if constexpr (grid.reuse()) {
                constexpr uint32_t main_steps = steps_per_block - tail_steps;
                wait_operands(grid.block(0, first_col_block), 0);
                r16_unpack_reuse_first_half(strips, grid.block(0, first_col_block), 0, 0);
                for (uint32_t b = 0; b < grid.num_blocks(); ++b) {
                    const R16Block at = grid.block(b, first_col_block);
                    // Loads a0 and b0 of the step after `step`: the first slabs it needs.
                    auto load_ahead = [&](uint32_t step) {
                        if (step + 1 < steps_per_block) {
                            if ((step & 1) == 1) {
                                wait_operands(at, (step + 1) / 2);
                            }
                            r16_unpack_reuse_first_half(strips, at, (step + 1) / 2, (step + 1) & 1);
                        } else if (b + 1 < grid.num_blocks()) {
                            wait_operands(grid.block(b + 1, first_col_block), 0);
                            r16_unpack_reuse_first_half(strips, grid.block(b + 1, first_col_block), 0, 0);
                        }
                    };
                    for (uint32_t step = 0; step < main_steps; ++step) {
                        r16_unpack_reuse_second_half(strips, at, step / 2, step & 1);
                        load_ahead(step);
                    }
                    // Tail, row pair a0: combos (a0 b0) (a0 b1). a0 and b0 are loaded ahead.
                    for (uint32_t step = main_steps; step < steps_per_block; ++step) {
                        r16_unpack_b_slab(strips, at.first_col_pair + 1, step / 2, step & 1);
                        if (step + 1 < steps_per_block) {
                            load_ahead(step);
                        }
                    }
                    // Tail, row pair a1: combos (a1 b1) (a1 b0).
                    for (uint32_t step = main_steps; step < steps_per_block; ++step) {
                        r16_unpack_a_slab(strips, at.first_row_pair + 1, step / 2, step & 1);
                        r16_unpack_b_slab(strips, at.first_col_pair + 1, step / 2, step & 1);
                        r16_unpack_b_slab(strips, at.first_col_pair, step / 2, step & 1);
                    }
                    if (tail_steps) {
                        load_ahead(steps_per_block - 1);
                    }
                }
            } else {
                for (uint32_t step = 0; step < grid.num_blocks() * steps_per_block; ++step) {
                    const R16Block at = grid.block(step / steps_per_block, first_col_block);
                    const uint32_t kt = (step % steps_per_block) / 2;
                    const uint32_t kh = step & 1;
                    if (kh == 0) {
                        wait_operands(at, kt);
                    }
                    r16_unpack_k_step_stream(strips, at, kt, kh);
                }
            }
            // Other kernels expect the tile offsets at 0.
            TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, THCON_SEC0_REG7_Offset_address_ADDR32);
            TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, THCON_SEC1_REG7_Offset_address_ADDR32);
#if defined(PROFILE_KERNEL)
            tensix_sync();
#endif
        }
#endif

#ifdef TRISC_MATH
        {
            DeviceZoneScopedN("R16-MATH");
            for (uint32_t k = 0; k < steps_per_block - tail_steps; ++k) {
                if constexpr (grid.reuse()) {
                    r16_math_k_step_reuse();
                } else {
                    for (uint32_t g = 0; g < grid.g_dim; ++g) {
                        ckernel_template::run();
                    }
                }
            }
            if constexpr (tail_steps != 0) {
                r16_math_tail_row_pair(tail_steps);
                t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(SEM_ROW_PAIR_DONE);
                r16_math_tail_row_pair(tail_steps);
            }
#if defined(PROFILE_KERNEL)
            tensix_sync();
#endif
        }
#endif

        tile_regs_commit();

#ifndef R16_OUT_IN_PLACE
        cb_reserve_back(cb_out, grid.tiles_per_block());
#endif
        auto pack_combos = [&](uint32_t first, uint32_t last) {
            for (uint32_t combo = first; combo < last; ++combo) {
                const uint32_t first_slot = combo * (DST_TILES / grid.combos());
#ifdef R16_OUT_IN_PLACE
                for (uint32_t slot = 0; slot < R16BlockGrid::TILES_PER_COMBO; ++slot) {
                    const uint32_t row = grid.tile_row(block, combo, slot);
                    const uint32_t col = grid.tile_col(block, combo, slot);
                    pack_tile<true>(first_slot + slot, cb_out, row * grid.region_cols() + col);
                }
#else
                pack_block(first_slot, cb_out, R16BlockGrid::TILES_PER_COMBO);
#endif
            }
        };
        // With a tail the first row pair's combos are complete, and packed, before the block is.
        constexpr uint32_t early_combos = tail_steps ? grid.combos() / 2 : 0;
        if constexpr (early_combos != 0) {
            PACK((TTI_SEMWAIT(p_stall::STALL_TDMA, semaphore::t6_sem(SEM_ROW_PAIR_DONE), p_stall::STALL_ON_ZERO)));
            pack_combos(0, early_combos);
            PACK((TTI_SEMGET(semaphore::t6_sem(SEM_ROW_PAIR_DONE))));
        }
        tile_regs_wait();
        pack_combos(early_combos, grid.combos());
        tile_regs_release();
#ifndef R16_OUT_IN_PLACE
        cb_push_back(cb_out, grid.tiles_per_block());
#endif
    }

#ifdef R16_OUT_IN_PLACE
    cb_push_back(cb_out, grid.region_rows() * grid.region_cols());
#endif
    cb_pop_front(cb_a, a_total_tiles);
    cb_pop_front(cb_b, b_total_tiles);
}
