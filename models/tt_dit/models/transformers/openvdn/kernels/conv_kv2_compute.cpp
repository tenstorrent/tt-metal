// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// conv_kv_compute.cpp with the SFPU work and the packing moved off the FPU's thread (stage 4, a1, v2): TRISC1 runs
// only FPU work, TRISC2 runs SiLU, the L2 sums and the packs, on other Dst tiles at the same time. Same work split,
// layout, unpack and FPU taps as conv_kv_compute.cpp (see there).
//
// Dst (8 fp32 tiles, no tile_regs flipping), each a ping-pong pair handed between the threads by a Tensix semaphore
// counting the filled tiles (max 2): S 6, 7 (spatial s -> TRISC2 packs it to the ring), T 4, 5 (temporal t ->
// TRISC2: SiLU, then for v the bf16 pack to the output). Q = 1: k's sums of squares per token. TRISC2 zeroes each
// tile after packing it (ELWMUL accumulates).
// k, row layout (NG 4, one row): the 4 SiLU tiles in Dst 2..5, scaled in place (K_INPLACE). k, stream layout (L2X:
// one group, a run of rows): the SiLU tile (T) is sent to the other 3 groups' cores and theirs come back; they are
// copied to Dst 2, 3 for their squares, then T is scaled in place.
//
// k rounding points: SiLU output bf16, 1/norm bf16, the product bf16: the reference's (bf16 SiLU, bf16 norm, bf16
// quotient), products exact.
//
// Compile-time args: frames F, grid width gw, S, l2, NG, PU, MAXR, MASK, ZU, DEBUG, VARS, FID2, L2X.
// Runtime args: a, n, group (L2X).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef TRISC_PACK
#include "sfpi.h"
#include "ckernel_sfpu_silu.h"
#endif

namespace {
constexpr uint32_t cb_planes = 1;  // bf16 planes + ring + stage, never pushed
constexpr uint32_t cb_w = 2;       // bf16 group weight pages, then two 1/norm tiles
constexpr uint32_t cb_frame = 3;   // reader -> unpack: frame slot ready
constexpr uint32_t cb_ring = 4;    // pack -> unpack: ring frame packed
constexpr uint32_t cb_out = 16;    // bf16 features
// L2X (k cores of the stream layout: one group, a run of rows; the L2 norm needs the head's other 3 groups, which
// their cores send): own SiLU tile in the share slots (pack -> writer, which sends it to the 3 sibling cores), the
// row's 3 sibling tiles arrived (writer -> unpack), the row's share slots read (pack -> writer: credits back).
constexpr uint32_t cb_sharein = 6;
constexpr uint32_t cb_shareout = 7;
constexpr uint32_t cb_sharedone = 8;
constexpr uint32_t X_TILE = 2;  // L2X: Dst 2, 3, sibling tiles copied in for their squares
constexpr uint32_t SLOTS = 3;
// The temporal output of iteration f is frame f - LAG; it reads ring frames up to f - LAG + 2, all packed and pushed
// by iteration f - 2, so the unpacker never waits for the packer of the iteration just before (a per-frame bubble).
constexpr uint32_t LAG = 4;
constexpr uint32_t RING = LAG + 3;
constexpr uint32_t HALO = 3;
constexpr uint32_t TAPS = 25;
constexpr uint32_t Q_TILE = 1, T_TILE = 4, S_TILE = 6;
// k, row layout (a core per (head, tile row), the head's 4 groups): the row's 4 SiLU tiles stay in Dst 2..5, TRISC2
// scales them by 1/norm and packs them out.
constexpr uint32_t K_T0 = 2;
constexpr uint32_t SEM_S = 0, SEM_T = 2, SEM_N = 7;
// Timing experiments (wrong results): bit 0 one ELWMUL per tap, bit 3 no SFPU work on TRISC2 (packs only),
// bit 4 one 16-datum UNPACR per spatial tap, bit 6 no Dst zeroing. Bit 12 (4096): the library SiLU instead
// (results right; A/B).
constexpr uint32_t DEBUG = get_compile_time_arg_val(9);

#ifdef TRISC_UNPACK
// Wrapped rows: 0 left as read (debug), 1 ZeroWrite UNPACR, 2 a row of the zero unit ZU.
constexpr uint32_t MASK = get_compile_time_arg_val(7);
constexpr uint32_t ZU = get_compile_time_arg_val(8);
constexpr uint32_t MAX_ROWS = 5;
int32_t tap_shift[TAPS];
// Up to 2 wrapped tokens per image row the tile row touches: 32 tokens meet up to 32 / gw + 1 image-row starts.
constexpr uint32_t MAX_WRAP = 12;  // the host asserts 2 (32 / gw + 1) <= 12
uint32_t wrap_rows[MAX_ROWS][5][MAX_WRAP];
uint32_t wrap_count[MAX_ROWS][5];

inline void unpack_setup(uint32_t a, uint32_t n, uint32_t gw) {
    for (uint32_t q = 0; q < TAPS; ++q) {
        tap_shift[q] = (static_cast<int32_t>(q / 5) - 2) * static_cast<int32_t>(gw) + static_cast<int32_t>(q % 5) - 2;
    }
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t j = 0; j < 5; ++j) {
            wrap_count[r][j] = 0;
            const int32_t dj = static_cast<int32_t>(j) - 2;
            for (uint32_t t = 0; t < 32; ++t) {
                const int32_t x = static_cast<int32_t>((32 * (a + r) + t) % gw) + dj;
                const bool wraps = x < 0 || x >= static_cast<int32_t>(gw);
                if (MASK != 0 && MASK != 3 && wraps && wrap_count[r][j] < MAX_WRAP) {
                    wrap_rows[r][j][wrap_count[r][j]++] = t;
                }
            }
        }
    }
    const uint32_t planes = get_local_cb_interface(cb_planes).fifo_rd_ptr - 1;
    const uint32_t weights = get_local_cb_interface(cb_w).fifo_rd_ptr - 1;
    volatile uint tt_reg_ptr* cfg = get_cfg_pointer();
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(512 | (512 << 16));
    wait_for_next_context(1);
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = planes;
    cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = planes;
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = weights;
    cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = weights;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
}

// SrcB tile t of the weights CB (pages 0..3, 1/norm tiles 4, 5): unpacker 1's x_dim is a 256-datum face.
inline void unpack_srcb(uint32_t t) {
    TT_SETADC(p_setadc::UNP_B, 0, p_setadc::SET_Z, 4 * t);
    TTI_SETADC(p_setadc::UNP_B, 0, p_setadc::SET_X, 0);
    TTI_SETADC(p_setadc::UNP_B, 1, p_setadc::SET_X, 1023);
    TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

inline void unpack_face(uint32_t u, uint32_t w, uint32_t dvalid) {
    const uint32_t x = (w % 32) * 16;
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, u + w / 32);
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, x);
    TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, x + 255);
    TT_UNPACR(p_srcs::SrcA, 0b00010000, 0, 0, 0, 1, dvalid, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

inline void unpack_tap(uint32_t q, uint32_t r, uint32_t ul, uint32_t ur) {
    const uint32_t w = static_cast<uint32_t>(static_cast<int32_t>((r + HALO) * 32) + tap_shift[q]);
    const uint32_t j = q % 5;
    const uint32_t nz = wrap_count[r][j];
    if constexpr (DEBUG & 16) {
        TTI_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, 0);  // X end must not be below X start (hangs)
        TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, 15);
        TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        return;
    }
    // Plane order: SrcA rows 0-31 = L channels of tokens w .. w + 31, rows 32-63 = R (two 512-datum runs; the FPU's
    // Dst row immediates put them back in tile order).
    const uint32_t x = (w % 32) * 16;
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, ul + w / 32);
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, x);
    TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, x + 511);
    TTI_UNPACR(p_srcs::SrcA, 0b00100000 /*ch1 Z += 2*/, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, ur + w / 32);
    TT_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, nz == 0 ? 1 : 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    if (nz > 0) {
        if constexpr (MASK == 2) {  // a row of the zero unit
            TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, ZU);
            TTI_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, 0);
            TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, 15);
        } else {
            TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, x + 15);
        }
        for (uint32_t k = 0; k < nz; ++k) {
            const uint32_t t = wrap_rows[r][j][k];
            for (uint32_t half = 0; half < 2; ++half) {
                TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_Z, 2 * half + t / 16);
                TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_Y, t % 16);
                const uint32_t last = (k + 1 == nz && half == 1) ? 1 : 0;
                TT_UNPACR(
                    p_srcs::SrcA, 0, 0, 0, 0, 1, last, p_unpacr::RAREFYB_DISABLE, MASK == 1 ? 1 : 0, 0, 0, 0, 1);
            }
        }
        TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_Y, 0);
    }
    TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_Z, 0);
}

// A whole tile of the planes CB (tile index t: units 2 t, 2 t + 1) in one UNPACR.
inline void unpack_tile(uint32_t t) {
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, 2 * t);
    TTI_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, 0);
    TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, 1023);
    TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}
#endif

#ifdef TRISC_MATH
inline void math_setup() {
    // Sweeps over the tile's 8 blocks, one per fidelity phase (see conv_kv_compute.cpp's math_setup).
    addr_mod_t{.srca = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_4);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 32}, .dest = {.incr = 8}}.set(ADDR_MOD_5);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 32}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 1}}
        .set(ADDR_MOD_6);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 0, .clr = 1}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 1}}
        .set(ADDR_MOD_3);
    // Spatial taps, SrcA in plane order (slots 16..23): block b = SrcA rows 8b .. 8b + 7, L tokens 8b .. for b < 4,
    // R tokens 8 (b - 4) .. after; Dst row immediates map them to tile order (L 0-15 -> face 0, 16-31 -> face 2,
    // R -> faces 1, 3). SrcB: L row q for blocks 0-3, R row q + 32 for 4-7, back to q after the sweep.
    addr_mod_t{.srca = {.incr = 8}}.set(ADDR_MOD_0);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 32}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 32}, .fidelity = {.incr = 1}}.set(ADDR_MOD_2);
    load_replay_buf(16, 8, [] {
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 8);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 32);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_1, 40);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 16);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 24);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 48);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_2, 56);
    });
    // Temporal taps, SrcA in tile order (slots 0..7).
    load_replay_buf(0, 8, [] {
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_5, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_5, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_5, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_6, 0);
    });
    // Normalization: SrcB column 0 broadcast, SrcB rows following SrcA (slots 8..15, one sweep).
    load_replay_buf(8, 8, [] {
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_7, 0);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_3, 0);
    });
}

// FID2 (low precision, OPENVDN_LOW_PRECISION "conv_fid2"): two of the four fidelity phases per tap (HiFi2: the
// products lose SrcB's low mantissa bits), half the FPU work; the fidelity counter is reset after each tap.
constexpr bool FID2 = get_compile_time_arg_val(11) != 0;

inline void math_tap() {
    if constexpr (DEBUG & 1) {
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);
    } else {
        TTI_REPLAY(0, 8, 0, 0);
        TTI_REPLAY(0, 8, 0, 0);
        if constexpr (!FID2) {
            TTI_REPLAY(0, 8, 0, 0);
            TTI_REPLAY(0, 8, 0, 0);
        }
    }
    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, FID2 ? p_setrwc::SET_AD_F : p_setrwc::SET_AD);
    TTI_INCRWC(0, 0, 1, 0);
}

// L2X: a tile in SrcA (tile order) copied to Dst exactly: x SrcB row 30 / 62 (the pages' ones row; SrcB RWC is at 30
// after the temporal taps and the sweeps bring it back), all four fidelity phases, no INCRWC.
inline void math_copy() {
    TTI_REPLAY(0, 8, 0, 0);
    TTI_REPLAY(0, 8, 0, 0);
    TTI_REPLAY(0, 8, 0, 0);
    TTI_REPLAY(0, 8, 0, 0);
    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_AD);
}

inline void math_tap_spatial() {
    if constexpr (DEBUG & 1) {
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
    } else {
        TTI_REPLAY(16, 8, 0, 0);
        TTI_REPLAY(16, 8, 0, 0);
        if constexpr (!FID2) {
            TTI_REPLAY(16, 8, 0, 0);
            TTI_REPLAY(16, 8, 0, 0);
        }
    }
    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, FID2 ? p_setrwc::SET_AD_F : p_setrwc::SET_AD);
    TTI_INCRWC(0, 0, 1, 0);
}

inline void math_norm() {
    TTI_REPLAY(8, 8, 0, 0);
    TTI_REPLAY(8, 8, 0, 0);
    TTI_REPLAY(8, 8, 0, 0);
    TTI_REPLAY(8, 8, 0, 0);
    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}

inline void set_dst(uint32_t tile) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(tile);
}
#endif

#ifdef TRISC_PACK
// pack_tile, skipped under DEBUG bit 13 (8192, timing experiment).
template <bool OUT_OF_ORDER = false>
inline void pack_one(uint32_t tile, uint32_t cb, uint32_t index = 0) {
    if constexpr (!(DEBUG & 8192)) {
        pack_tile<OUT_OF_ORDER>(tile, cb, index);
    }
}

inline void sfpu_base(uint32_t tile) {
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, tile * 64);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// Zero a Dst tile once the packer has read it (ELWMUL accumulates onto it next time).
inline void zero_tile(uint32_t tile) {
    if constexpr (DEBUG & 64) {
        return;
    }
    // ZEROACC marks the tile's 4 faces (32-bit mode: face index 4 tile + f) as unwritten: ELWMUL reads them as zero.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
    sfpu_base(0);  // ZEROACC's face index is relative to this thread's Dst offset (moved by the SiLU)
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_1, 4 * tile + 0);
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_1, 4 * tile + 1);
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_1, 4 * tile + 2);
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_1, 4 * tile + 3);
}

template <uint32_t V>
inline sfpi::vFloat sum_squares() {
    const sfpi::vFloat a0 = sfpi::dst_reg[V];
    const sfpi::vFloat a1 = sfpi::dst_reg[V + 1];
    const sfpi::vFloat a2 = sfpi::dst_reg[V + 8];
    const sfpi::vFloat a3 = sfpi::dst_reg[V + 9];
    return (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
}

// Q[band] (= or +=) the band's sum of squares of T tile TT, Dst based at tile 0. A band is 4 rows: vectors v0, v0 + 1
// (left face, even / odd columns) and v0 + 8, v0 + 9 (right face).
template <uint32_t TT, bool FIRST, uint32_t B>
inline void accumulate_band() {
    constexpr uint32_t v0 = (B / 4) * 16 + 2 * (B % 4);
    const sfpi::vFloat s = sum_squares<32 * TT + v0>();
    if constexpr (FIRST) {
        sfpi::dst_reg[32 * Q_TILE + v0] = s;
    } else {
        sfpi::dst_reg[32 * Q_TILE + v0] = sfpi::dst_reg[32 * Q_TILE + v0] + s;
    }
}

template <uint32_t TT, bool FIRST>
inline void accumulate() {
    if constexpr (DEBUG & 8) {
        return;
    }
    accumulate_band<TT, FIRST, 0>();
    accumulate_band<TT, FIRST, 1>();
    accumulate_band<TT, FIRST, 2>();
    accumulate_band<TT, FIRST, 3>();
    accumulate_band<TT, FIRST, 4>();
    accumulate_band<TT, FIRST, 5>();
    accumulate_band<TT, FIRST, 6>();
    accumulate_band<TT, FIRST, 7>();
}

// I[band] = 1 / sqrt(max(row sum of Q[band], 1e-12)): the lane rotations within a group of 8 (one row) leave every
// lane with the row's sum; the result goes to column 0 of both faces (vectors v0, v0 + 8).
template <uint32_t B>
sfpi_inline sfpi::vFloat band_inverse() {
    constexpr uint32_t v0 = (B / 4) * 16 + 2 * (B % 4);
    sfpi::vFloat s = sfpi::dst_reg[32 * Q_TILE + v0];
    s = s + sfpi::subvec_shflror1(s);
    sfpi::vFloat r = sfpi::subvec_shflror1(s);
    r = sfpi::subvec_shflror1(r);
    s = s + r;
    r = sfpi::subvec_shflror1(s);
    r = sfpi::subvec_shflror1(r);
    r = sfpi::subvec_shflror1(r);
    r = sfpi::subvec_shflror1(r);
    s = s + r;
    v_if(s < 1e-12f) { s = 1e-12f; }
    v_endif;
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f3759df) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(s) >> 1));
    const sfpi::vFloat half_s = 0.5f * s;
    // Two Newton steps from the bit-trick guess (3.4%): 4.4e-6 relative, far below the bf16 rounding of 1/norm.
    y = y * (1.5f - half_s * y * y);
    y = y * (1.5f - half_s * y * y);
    return y;
}

// k: SiLU tiles x 1/norm, band by band, in Dst. 1/norm rounded to bf16 and the products exact in fp32, packed to
// bf16: the reference's rounding points (bf16 SiLU, bf16 norm, bf16 quotient).
template <uint32_t T, uint32_t V>
sfpi_inline void scale_vector(sfpi::vFloat y) {
    sfpi::dst_reg[32 * T + V] = sfpi::dst_reg[32 * T + V] * y;
}

template <uint32_t T, uint32_t B>
sfpi_inline void scale_tile_band(sfpi::vFloat y) {
    constexpr uint32_t v0 = (B / 4) * 16 + 2 * (B % 4);
    scale_vector<T, v0>(y);
    scale_vector<T, v0 + 1>(y);
    scale_vector<T, v0 + 8>(y);
    scale_vector<T, v0 + 9>(y);
}

template <uint32_t B>
sfpi_inline void scale_band() {
    sfpi::vFloat y = band_inverse<B>();
    y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    scale_tile_band<K_T0, B>(y);
    scale_tile_band<K_T0 + 1, B>(y);
    scale_tile_band<K_T0 + 2, B>(y);
    scale_tile_band<K_T0 + 3, B>(y);
}

inline void scale_rows() {
    if constexpr (DEBUG & 8) {
        return;
    }
    sfpu_base(0);
    scale_band<0>();
    scale_band<1>();
    scale_band<2>();
    scale_band<3>();
    scale_band<4>();
    scale_band<5>();
    scale_band<6>();
    scale_band<7>();
}

// L2X: one tile TT x 1/norm (Q holds the sums of squares of all 4 groups).
template <uint32_t TT, uint32_t B>
sfpi_inline void scale_one_band() {
    sfpi::vFloat y = band_inverse<B>();
    y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
    scale_tile_band<TT, B>(y);
}

template <uint32_t TT>
inline void scale_one() {
    if constexpr (DEBUG & 8) {
        return;
    }
    sfpu_base(0);
    scale_one_band<TT, 0>();
    scale_one_band<TT, 1>();
    scale_one_band<TT, 2>();
    scale_one_band<TT, 3>();
    scale_one_band<TT, 4>();
    scale_one_band<TT, 5>();
    scale_one_band<TT, 6>();
    scale_one_band<TT, 7>();
}

// accumulate() for k tile K_T0 + gi.
template <bool FIRST>
inline void accumulate_k(uint32_t gi) {
    switch (gi) {
        case 0: accumulate<K_T0, FIRST>(); break;
        case 1: accumulate<K_T0 + 1, FIRST>(); break;
        case 2: accumulate<K_T0 + 2, FIRST>(); break;
        default: accumulate<K_T0 + 3, FIRST>(); break;
    }
}

// SiLU(x) = x / (1 + 2^t), t = -x log2(e), rounded to bf16. 2^t = 2^n 2^f: s = t + (1.5 * 2^23 + 127) rounds t to
// an integer n and leaves n + 127 in the low mantissa bits, so s << 23 is the float 2^n; f = t - n in [-0.5, 0.5],
// 2^f = 1 + f (P1 + f (P2 + f (P3 + f P4))), relative-minimax (max rel error 2.9e-6). d = 2^f 2^n + 1 in one MAD;
// 1 / d from SFPARECIP (0.56%) with one Newton step folded into the product with x: y = u + u (1 - d r), u = x r.
// Max relative error 3.4e-5, < 1/50 of the bf16 rounding (fit_exp2.py, fit3.py in the a1 worker dir; P3, P4 are
// bf16 values, one SFPLOADI each). x is clamped to [-86, 86] for the exponent only (n + 127 in [2, 252]); the
// product uses x itself, so x > 86 gives x, and x < -86 a value below 1e-35 (exact: below 1e-35 too).
// The result is stored as an fp32 vFloat (Dst is fp32) after rounding to bf16 values.
constexpr float SILU_NEG_LOG2E = -1.4426950408889634f;
constexpr float SILU_ROUND = 12583039.0f;  // 1.5 * 2^23 + 127
constexpr float SILU_P1 = 0.693123996257782f, SILU_P2 = 0.240241140127182f, SILU_P3 = 0.055908203125f,
                SILU_P4 = 0.00958251953125f;

inline void silu_fast_init() {
    sfpi::vConstFloatPrgm0 = SILU_NEG_LOG2E;
    sfpi::vConstFloatPrgm1 = SILU_ROUND;
    sfpi::vConstFloatPrgm2 = SILU_P2;
}

// Two rows per iteration, statement by statement, so one row's MAD fills the other's MAD latency (SFPMAD results
// are ready after 2 cycles; a dependent instruction right behind stalls one; one row at a time measured 0.034 ms
// slower over the kernel). x is loaded again from Dst for the product instead of being held, so the two chains fit
// the 8 LRegs. 51 instructions a pair (the library SiLU: 26 a row, with more MAD stalls).
template <int ITERATIONS>
inline void silu_fast() {
#pragma GCC unroll 2
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1];
        a = sfpi::clamp(a, -86.0f, 86.0f);
        b = sfpi::clamp(b, -86.0f, 86.0f);
        sfpi::vFloat sa = a * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat sb = b * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat ka = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(sa) << 23);  // 2^n
        sfpi::vFloat kb = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(sb) << 23);
        sa = sa - sfpi::vConstFloatPrgm1;  // n
        sb = sb - sfpi::vConstFloatPrgm1;
        a = a * sfpi::vConstFloatPrgm0 - sa;  // f
        b = b * sfpi::vConstFloatPrgm0 - sb;
        sa = a * SILU_P4 + SILU_P3;
        sb = b * SILU_P4 + SILU_P3;
        sa = sa * a + sfpi::vConstFloatPrgm2;
        sb = sb * b + sfpi::vConstFloatPrgm2;
        sa = sa * a + SILU_P1;
        sb = sb * b + SILU_P1;
        sa = sa * a + 1.0f;  // 2^f
        sb = sb * b + 1.0f;
        sa = sa * ka + 1.0f;  // d
        sb = sb * kb + 1.0f;
        ka = sfpi::approx_recip(sa);  // r
        kb = sfpi::approx_recip(sb);
        sa = 1.0f - sa * ka;
        sb = 1.0f - sb * kb;
        a = sfpi::dst_reg[0];
        b = sfpi::dst_reg[1];
        a = a * ka;  // u
        b = b * kb;
        a = a * sa + a;
        b = b * sb + b;
        a = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
        b = sfpi::convert<sfpi::vFloat16b>(b, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[1] = b;
        sfpi::dst_reg += 2;
    }
}

inline void silu(uint32_t tile) {
    if constexpr (DEBUG & 8) {
        return;
    }
    sfpu_base(tile);
    constexpr int ROWS = (DEBUG & 2048) ? 16 : 32;  // 2048: half the tile (timing experiment)
    if constexpr (DEBUG & 4096) {
        // The library's bf16-accurate SiLU (exp_21f + Newton reciprocal), rounded to bf16 (A/B).
        ckernel::sfpu::calculate_silu<false, ROWS>();
    } else {
        silu_fast<ROWS>();
    }
}
#endif
}  // namespace

void kernel_main() {
    constexpr uint32_t F = get_compile_time_arg_val(0);
    constexpr uint32_t gw = get_compile_time_arg_val(1);
    constexpr bool l2 = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t NG = get_compile_time_arg_val(4);
    constexpr uint32_t PU = get_compile_time_arg_val(5);
    constexpr uint32_t MAXR = get_compile_time_arg_val(6);
    // VARS = 5 (MASK 3): each half plane is followed by its 4 masked copies (conv_kv_reader.cpp); tap (i, j) reads
    // copy VAR_OF[j] (j = 2, offset 0, the plane itself).
    constexpr uint32_t VARS = get_compile_time_arg_val(10);
    constexpr uint32_t RB = SLOTS * NG * 2 * VARS * PU;        // first ring unit
    constexpr uint32_t STAGE = RB / 2 + RING * MAXR * NG;      // first stage tile (k: 2 x 4)
    // L2X: a k core of the stream layout (one group, a run of rows); the other 3 groups' SiLU tiles come from their
    // cores into the share slots (STAGE + 4 parity + group), see conv_kv_writer.cpp.
    constexpr bool L2X = get_compile_time_arg_val(12) != 0;
    static_assert(!l2 || L2X || (NG == 4 && MAXR == 1), "the L2 norm needs the head's 4 groups, one row");
    static_assert(!L2X || (l2 && NG == 1), "L2X: one group a core");
    const uint32_t a = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t g_own = get_arg_val<uint32_t>(2);  // L2X: this core's group

    compute_kernel_hw_startup(cb_planes, cb_w, cb_out);
    UNPACK((unpack_setup(a, n, gw)));
    UNPACK((cb_wait_front(cb_w, NG)));
    constexpr bool K_INPLACE = l2 && !L2X;
    MATH((t6_semaphore_init(SEM_S, 0, 2)));
    // In place: SEM_T counts the row's filled SiLU tiles not yet taken by TRISC2 (up to 4), SEM_N is 1 while the
    // row's 4 tiles are in Dst (set by the FPU after the last, cleared by TRISC2 after packing them).
    MATH((t6_semaphore_init(SEM_T, 0, K_INPLACE ? 4 : 2)));
    MATH((t6_semaphore_init(SEM_N, 0, K_INPLACE ? 1 : 2)));
    // All of Dst reads as zero until written (the FPU's tiles start from zero; TRISC2 re-zeroes them after packing).
    MATH((TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0)));
    MATH((math_setup()));
    if constexpr (DEBUG & 4096) {
        PACK((ckernel::sfpu::silu_init<false>()));
    } else {
        PACK((silu_fast_init()));
    }

    uint32_t sc = 0, tc = 0, cycle = 0;

    // L2X: the previous row's normalization, done once the next row's spatial taps are in (so the siblings' tiles
    // have time to arrive): the 3 sibling tiles are copied to Dst (FPU) for their squares (TRISC2, into Q, which holds
    // the own tile's), then the own SiLU tile, still in Dst, is scaled by 1/norm and packed out.
    uint32_t xc = 0, pend_tt = 0, pend_par = 0;
    bool pend = false;
    const auto finish = [&](bool srcb_loaded) {
        UNPACK((cb_wait_front(cb_sharein, 1)));
        if (!srcb_loaded) {
            UNPACK((unpack_srcb(0)));
            MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
            MATH((TTI_INCRWC(0, 0, 15, 0)));
            MATH((TTI_INCRWC(0, 0, 15, 0)));
        } else {
            MATH((TTI_INCRWC(0, 0, 5, 0)));  // 25 after the spatial taps -> 30, the ones row
        }
        for (uint32_t gg = 0; gg < 4; ++gg) {
            if (gg == g_own) {
                continue;
            }
            UNPACK((unpack_tile(STAGE + pend_par * 4 + gg)));
            const uint32_t x = X_TILE + xc % 2;
            MATH((t6_semaphore_wait_on_max<p_stall::STALL_MATH>(SEM_N)));
            MATH((set_dst(x)));
            MATH((math_copy()));
            MATH((t6_semaphore_post<p_stall::MATH>(SEM_N)));
            PACK((t6_semaphore_wait_on_zero<p_stall::STALL_SFPU>(SEM_N)));
            PACK((sfpu_base(0)));
            PACK(((x == X_TILE) ? accumulate<X_TILE, false>() : accumulate<X_TILE + 1, false>()));
            PACK((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            PACK((zero_tile(x)));
            PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_N)));
            ++xc;
        }
        UNPACK((cb_pop_front(cb_sharein, 1)));
        if (!srcb_loaded) {
            MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0)));
        } else {
            MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_B)));  // back to 25 for the temporal taps
            MATH((TTI_INCRWC(0, 0, 15, 0)));
            MATH((TTI_INCRWC(0, 0, 10, 0)));
        }
        PACK(((pend_tt == T_TILE) ? scale_one<T_TILE>() : scale_one<T_TILE + 1>()));
        cb_reserve_back(cb_out, 1);
        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        PACK((pack_one(pend_tt, cb_out)));
        cb_push_back(cb_out, 1);
        PACK((zero_tile(pend_tt)));
        PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_T)));
        cb_reserve_back(cb_sharedone, 1);
        cb_push_back(cb_sharedone, 1);
        pend = false;
    };

    for (uint32_t it = 0; it < F + LAG; ++it) {
        const bool spatial = it < F;
        const bool temporal = it >= LAG;
        const int32_t o = static_cast<int32_t>(it) - static_cast<int32_t>(LAG);
        const uint32_t slot = it % SLOTS;
        if (spatial) {
            cb_wait_front(cb_frame, 1);
        }
        if (temporal) {
            const int32_t lo = o - 2 < 0 ? 0 : o - 2;
            const int32_t hi = o + 2 > static_cast<int32_t>(F) - 1 ? static_cast<int32_t>(F) - 1 : o + 2;
            cb_wait_front(cb_ring, static_cast<uint32_t>(hi - lo + 1));
        }
        if (spatial) {
            cb_reserve_back(cb_ring, 1);
        }
        for (uint32_t r = 0; r < n; ++r) {
            DeviceZoneScopedN("K2-ROW");
            if (temporal && !l2) {
                cb_reserve_back(cb_out, NG);
            }
            for (uint32_t gi = 0; gi < NG; ++gi) {
                UNPACK((unpack_srcb(gi)));
                MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
                if (spatial) {
                    DeviceZoneScopedN("K2-SP");
                    const uint32_t st = S_TILE + sc % 2;
                    MATH((t6_semaphore_wait_on_max<p_stall::STALL_MATH>(SEM_S)));
                    MATH((set_dst(st)));
                    const uint32_t ul = ((slot * NG + gi) * 2) * VARS * PU;
                    for (uint32_t q = 0; q < TAPS; ++q) {
                        // VARS = 5: copies 1, 2 (offsets -2, -1), plane (0), 3, 4 (+1, +2).
                        const uint32_t var = VARS == 1 ? 0 : (q % 5 < 2 ? q % 5 + 1 : (q % 5 == 2 ? 0 : q % 5));
                        const uint32_t u = ul + var * PU;
                        UNPACK((unpack_tap(q, r, u, u + VARS * PU)));
                        MATH((math_tap_spatial()));
                    }
                    MATH((t6_semaphore_post<p_stall::MATH>(SEM_S)));
                    PACK((t6_semaphore_wait_on_zero<p_stall::STALL_PACK>(SEM_S)));
                    PACK((pack_one<true>(st, cb_planes, RB / 2 + ((it % RING) * MAXR + r) * NG + gi)));
                    PACK((zero_tile(st)));
                    PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_S)));
                    ++sc;
                } else {
                    MATH((TTI_INCRWC(0, 0, 15, 0)));
                    MATH((TTI_INCRWC(0, 0, 10, 0)));
                }
                if (L2X && pend) {
                    finish(true);
                }
                if (temporal) {
                    DeviceZoneScopedN("K2-TM");
                    const uint32_t tt = K_INPLACE ? K_T0 + gi : T_TILE + tc % 2;
                    if (K_INPLACE && gi == 0) {
                        MATH((t6_semaphore_wait_on_max<p_stall::STALL_MATH>(SEM_N)));  // last row's tiles packed
                    }
                    MATH((t6_semaphore_wait_on_max<p_stall::STALL_MATH>(SEM_T)));
                    MATH((set_dst(tt)));
                    for (int32_t dt = 0; dt < 5; ++dt) {
                        const int32_t fr = o + dt - 2;
                        if (fr >= 0 && fr < static_cast<int32_t>(F)) {
                            const uint32_t i = ((static_cast<uint32_t>(fr) % RING) * MAXR + r) * NG + gi;
                            UNPACK((unpack_tile(RB / 2 + i)));
                            MATH((math_tap()));
                        } else {
                            MATH((TTI_INCRWC(0, 0, 1, 0)));
                        }
                    }
                    MATH((t6_semaphore_post<p_stall::MATH>(SEM_T)));
                    if (K_INPLACE && gi + 1 == NG) {
                        MATH((t6_semaphore_post<p_stall::MATH>(SEM_N)));
                    }
                    PACK((t6_semaphore_wait_on_zero<p_stall::STALL_SFPU>(SEM_T)));
                    PACK((silu(tt)));
                    if constexpr (L2X) {
                        // Own squares into Q, the SiLU tile (bf16) to the share slot for the siblings; the tile
                        // stays in Dst (SEM_T held) until finish().
                        PACK((sfpu_base(0)));
                        PACK(((tt == T_TILE) ? accumulate<T_TILE, true>() : accumulate<T_TILE + 1, true>()));
                        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                        PACK((pack_one<true>(tt, cb_planes, STAGE + (cycle % 2) * 4 + g_own)));
                        cb_reserve_back(cb_shareout, 1);
                        cb_push_back(cb_shareout, 1);
                        pend = true;
                        pend_tt = tt;
                        pend_par = cycle % 2;
                    } else if constexpr (K_INPLACE) {
                        PACK((sfpu_base(0)));
                        if (gi == 0) {
                            PACK((accumulate_k<true>(gi)));
                        } else {
                            PACK((accumulate_k<false>(gi)));
                        }
                        PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_T)));
                    } else {
                        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                        PACK((pack_one(tt, cb_out)));
                        PACK((zero_tile(tt)));
                        PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_T)));
                    }
                    ++tc;
                }
                MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0)));
            }
            if (temporal && !l2) {
                cb_push_back(cb_out, NG);
            }
            if (K_INPLACE && temporal) {
                DeviceZoneScopedN("K2-NORM");
                PACK((scale_rows()));
                cb_reserve_back(cb_out, NG);
                PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
                for (uint32_t gi = 0; gi < NG; ++gi) {
                    PACK((pack_one(K_T0 + gi, cb_out)));
                }
                cb_push_back(cb_out, NG);
                for (uint32_t gi = 0; gi < NG; ++gi) {
                    PACK((zero_tile(K_T0 + gi)));
                }
                PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(SEM_N)));
            }
            if (temporal) {
                ++cycle;
            }
        }
        if (spatial) {
            cb_push_back(cb_ring, 1);
            cb_pop_front(cb_frame, 1);
        }
        if (temporal && o >= 2) {
            cb_pop_front(cb_ring, 1);
        }
    }
    if (L2X && pend) {
        finish(false);
    }
}
