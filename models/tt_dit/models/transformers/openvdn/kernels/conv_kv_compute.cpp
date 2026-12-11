// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Fused k / v linear features (stage 4, a1). This core owns tile rows a .. a + n - 1 of NG channel groups of one
// head (k: NG = 4, the head's 128 channels, n = 1, so the L2 norm stays in the core; v: NG = 1, n <= 5), every frame:
//
//     s[f]   = bf16( sum_{i,j} w_sp[i, j] x[f](y + i - 2, x + j - 2) )      depthwise 5x5, zero padded
//     t[f]   = sum_dt w_tm[dt] s[f + dt - 2]                               5 taps over frames, zero padded
//     out[f] = bf16( l2( silu(t[f]) ) )                                     l2 over the head's 128 channels (k only)
//
// Products are exact (bf16 x bf16 at all four fidelity phases), sums in fp32 Dst; s is rounded to bf16 as the
// reference does, t is kept in fp32 (more precision than the reference's bf16 sums).
//
// The FPU does both convs as ELWMUL with a broadcast SrcB row. SrcA gets the shifted input tile straight from the
// reader's half planes (conv_kv_reader.cpp): token-major, L = channels 0-15 and R = 16-31 of a group, so a 16-token
// face of a tile shifted by any number of tokens is 256 contiguous datums. Unpacker 0's per-context x_dim is 2048
// datums (a 4 KB unit), so ADC ch0 Z picks the unit and ch0 X (< 4096) the first datum; ch1 Z picks the SrcA face.
// One base address (the planes CB) covers the planes and the spatial ring that follows them (6 frame slots x MAXR
// rows x NG groups, two 2 KB tiles a unit). The rows whose horizontal tap wraps into the neighbouring image row
// (x + j - 2 outside 0..gw-1) are fixed for each own row; they are rewritten as zeros by one 16-datum UNPACR with
// ZeroWrite each.
//
// SrcB holds one group's 30 taps (row q = L weights of tap q, q + 32 = R weights; q < 25 spatial i 5 + j, 25 + dt
// temporal). A tap is 4 faces x 2 blocks of 8 rows x 4 fidelity phases = 32 ELWMUL; SrcB RWC +32 per face (it wraps
// at 64, so faces alternate L, R rows), +1 per tap.
//
// Dst (full sync, 8 fp32 tiles), one acquire per own row: 0..NG-1 the temporal outputs t of output frame f - 3,
// 4..4+NG-1 the spatial outputs s of frame f. Iteration f (0 .. F + 2): spatial of frame f (f < F) into the ring,
// temporal of output f - 3 from ring frames f - 5 .. f - 1 (no pack -> unpack wait inside an iteration), SiLU (and
// L2), pack.
//
// Compile-time args: frames F, grid width gw, S, l2, NG, PU (units per half plane), MAXR. Runtime args: a, n.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#endif

namespace {
constexpr uint32_t cb_planes = 1;  // bf16 planes + ring, never pushed
constexpr uint32_t cb_w = 2;       // bf16 group weight pages
constexpr uint32_t cb_frame = 3;   // reader -> unpack: frame slot ready
constexpr uint32_t cb_ring = 4;    // pack -> unpack: ring frame packed
constexpr uint32_t cb_out = 16;    // bf16 features
constexpr uint32_t SLOTS = 3;
constexpr uint32_t RING = 6;
constexpr uint32_t HALO = 3;
constexpr uint32_t TAPS = 25;
constexpr uint32_t T_TILE = 0;  // Dst tiles of t
constexpr uint32_t S_TILE = 4;  // Dst tiles of s
// Timing experiments (wrong results): bit 0 no ELWMUL, bit 1 one 1024-datum UNPACR per tap, bit 3 no SFPU.
constexpr uint32_t DEBUG = get_compile_time_arg_val(9);

#ifdef TRISC_UNPACK
// Wrapped rows: 0 left as read (debug), 1 ZeroWrite UNPACR, 2 a row of the zero unit ZU.
constexpr uint32_t MASK = get_compile_time_arg_val(7);
constexpr uint32_t ZU = get_compile_time_arg_val(8);
constexpr uint32_t MAX_ROWS = 5;
int32_t tap_shift[TAPS];
uint32_t wrap_rows[MAX_ROWS][5][2];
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
                if (MASK != 0 && (x < 0 || x >= static_cast<int32_t>(gw)) && wrap_count[r][j] < 2) {
                    wrap_rows[r][j][wrap_count[r][j]++] = t;
                }
            }
        }
    }

    // One base address per unpacker for the whole kernel, both config contexts; unpacker 0 reads 4 KB units.
    const uint32_t planes = get_local_cb_interface(cb_planes).fifo_rd_ptr - 1;
    const uint32_t weights = get_local_cb_interface(cb_w).fifo_rd_ptr - 1;
    volatile uint tt_reg_ptr* cfg = get_cfg_pointer();
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(2048 | (2048 << 16));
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

inline void unpack_weights(uint32_t gi) {
    TT_SETADC(p_setadc::UNP_B, 0, p_setadc::SET_X, gi * 1024);
    TT_SETADC(p_setadc::UNP_B, 1, p_setadc::SET_X, gi * 1024 + 1023);
    TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

// One 16-token face of a half plane (first unit u, window token w) into the next SrcA face (ch1 Z + 1).
inline void unpack_face(uint32_t u, uint32_t w, uint32_t dvalid) {
    const uint32_t x = (w % 128) * 16;
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, u + w / 128);
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, x);
    TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, x + 255);
    TT_UNPACR(p_srcs::SrcA, 0b00010000, 0, 0, 0, 1, dvalid, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

// The shifted tile of spatial tap q for own row r, group planes from unit ul (L) and ur (R).
inline void unpack_tap(uint32_t q, uint32_t r, uint32_t ul, uint32_t ur) {
    const uint32_t w = static_cast<uint32_t>(static_cast<int32_t>((r + HALO) * 32) + tap_shift[q]);
    const uint32_t j = q % 5;
    const uint32_t nz = wrap_count[r][j];
    if constexpr (DEBUG & (2 | 16 | 32)) {
        constexpr uint32_t datums = (DEBUG & 16) ? 16 : (DEBUG & 32) ? 512 : 1024;
        TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, ul);
        TTI_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, 0);
        TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, datums - 1);
        TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        return;
    }
    unpack_face(ul, w, 0);
    unpack_face(ur, w, 0);
    unpack_face(ul, w + 16, 0);
    unpack_face(ur, w + 16, nz == 0 ? 1 : 0);
    if (nz > 0) {
        if constexpr (MASK == 2) {  // a row of the zero unit
            TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, ZU);
            TTI_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, 0);
            TTI_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, 15);
        } else {
            TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, ((w + 16) % 128) * 16 + 15);
        }
        for (uint32_t k = 0; k < nz; ++k) {
            const uint32_t t = wrap_rows[r][j][k];
            for (uint32_t half = 0; half < 2; ++half) {
                TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_Z, (t < 16 ? 0 : 2) + half);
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

// A whole ring tile (unit u, half h of it) in one UNPACR.
inline void unpack_ring(uint32_t u, uint32_t h) {
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_Z, u);
    TT_SETADC(p_setadc::UNP_A, 0, p_setadc::SET_X, h * 1024);
    TT_SETADC(p_setadc::UNP_A, 1, p_setadc::SET_X, h * 1024 + 1023);
    TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}
#endif

#ifdef TRISC_MATH
inline void math_setup() {
    // A tap is 4 sweeps (one per fidelity phase) over the tile's 8 blocks of 8 rows, so ELWMULs accumulating onto the
    // same Dst rows are 8 apart (back to back they wait on each other). SrcB row: blocks 0, 1 (face 0) L, 2, 3 R,
    // 4, 5 L, 6, 7 R: +32 after every odd block, wrapping at 64, back to the tap's row after the sweep.
    addr_mod_t{.srca = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_4);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 32}, .dest = {.incr = 8}}.set(ADDR_MOD_5);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 32}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 1}}
        .set(ADDR_MOD_6);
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
}

inline void math_tap() {
    if constexpr (!(DEBUG & 1)) {
        TTI_REPLAY(0, 8, 0, 0);
        TTI_REPLAY(0, 8, 0, 0);
        TTI_REPLAY(0, 8, 0, 0);
        TTI_REPLAY(0, 8, 0, 0);
    } else {
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);  // one, so the banks still wait
    }
    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_AD);
    TTI_INCRWC(0, 0, 1, 0);
}

inline void set_dst(uint32_t tile) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(tile);
}

// x <- x / sqrt(max(sum_c x^2, 1e-12)) over the 128 channels (Dst tiles 0..3) of each row, in fp32. A band is 4 rows:
// vectors v0, v0 + 1 (left face, even / odd columns) and v0 + 8, v0 + 9 (right face) of each tile; lane 8 j + k is
// row 4 b + j, so the lane rotations within a group of 8 leave every lane of the group with the row's sum.
template <uint32_t V>
inline sfpi::vFloat sum_squares() {
    const sfpi::vFloat a0 = sfpi::dst_reg[V];
    const sfpi::vFloat a1 = sfpi::dst_reg[V + 1];
    const sfpi::vFloat a2 = sfpi::dst_reg[V + 8];
    const sfpi::vFloat a3 = sfpi::dst_reg[V + 9];
    return (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
}

template <uint32_t V>
inline void scale_band(const sfpi::vFloat y) {
    sfpi::dst_reg[V] = sfpi::dst_reg[V] * y;
    sfpi::dst_reg[V + 1] = sfpi::dst_reg[V + 1] * y;
    sfpi::dst_reg[V + 8] = sfpi::dst_reg[V + 8] * y;
    sfpi::dst_reg[V + 9] = sfpi::dst_reg[V + 9] * y;
}

template <uint32_t B>
inline void l2_band() {
    constexpr uint32_t v0 = (B / 4) * 16 + 2 * (B % 4);
    sfpi::vFloat s = (sum_squares<v0>() + sum_squares<32 + v0>()) + (sum_squares<64 + v0>() + sum_squares<96 + v0>());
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
    // 1 / sqrt(s): bit-trick start and three Newton steps (fp32 accurate).
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f3759df) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(s) >> 1));
    const sfpi::vFloat half_s = 0.5f * s;
    y = y * (1.5f - half_s * y * y);
    y = y * (1.5f - half_s * y * y);
    y = y * (1.5f - half_s * y * y);
    scale_band<v0>(y);
    scale_band<32 + v0>(y);
    scale_band<64 + v0>(y);
    scale_band<96 + v0>(y);
}

inline void l2_normalize() {
    set_dst(T_TILE);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    l2_band<0>();
    l2_band<1>();
    l2_band<2>();
    l2_band<3>();
    l2_band<4>();
    l2_band<5>();
    l2_band<6>();
    l2_band<7>();
    math::clear_dst_reg_addr();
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
    constexpr uint32_t RB = SLOTS * NG * 2 * PU;  // first ring unit
    static_assert(!l2 || NG == 4, "the L2 norm needs the head's 4 groups");
    const uint32_t a = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_planes, cb_w, cb_out);
    UNPACK((unpack_setup(a, n, gw)));
    UNPACK((cb_wait_front(cb_w, NG)));

    for (uint32_t it = 0; it < F + 3; ++it) {
        const bool spatial = it < F;
        const bool temporal = it >= 3;
        const int32_t o = static_cast<int32_t>(it) - 3;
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
            DeviceZoneScopedN("KV-ROW");
            tile_regs_acquire();
            MATH((math_setup()));
            for (uint32_t gi = 0; gi < NG; ++gi) {
                UNPACK((unpack_weights(gi)));
                MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
                if (spatial) {
                    MATH((set_dst(S_TILE + gi)));
                    const uint32_t ul = ((slot * NG + gi) * 2) * PU;
                    for (uint32_t q = 0; q < TAPS; ++q) {
                        UNPACK((unpack_tap(q, r, ul, ul + PU)));
                        MATH((math_tap()));
                    }
                } else {
                    MATH((TTI_INCRWC(0, 0, 15, 0)));
                    MATH((TTI_INCRWC(0, 0, 10, 0)));
                }
                if (temporal) {
                    MATH((set_dst(T_TILE + gi)));
                    for (int32_t dt = 0; dt < 5; ++dt) {
                        const int32_t fr = o + dt - 2;
                        if (fr >= 0 && fr < static_cast<int32_t>(F)) {
                            const uint32_t i = ((static_cast<uint32_t>(fr) % RING) * MAXR + r) * NG + gi;
                            UNPACK((unpack_ring(RB + i / 2, i % 2)));
                            MATH((math_tap()));
                        } else {
                            MATH((TTI_INCRWC(0, 0, 1, 0)));
                        }
                    }
                }
                MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, 0)));
            }
            if (temporal && !(DEBUG & 8)) {
                silu_tile_init();
                for (uint32_t gi = 0; gi < NG; ++gi) {
                    silu_tile<false>(T_TILE + gi);  // bf16-accurate, rounded to bf16 as the reference's bf16 SiLU
                }
                if constexpr (l2) {
                    MATH((l2_normalize()));
                }
            }
            tile_regs_commit();

            {
            DeviceZoneScopedN("KV-PACK");
            tile_regs_wait();
            if (spatial) {
                for (uint32_t gi = 0; gi < NG; ++gi) {
                    pack_tile<true>(S_TILE + gi, cb_planes, RB * 2 + ((it % RING) * MAXR + r) * NG + gi);
                }
            }
            if (temporal) {
                cb_reserve_back(cb_out, NG);
                for (uint32_t gi = 0; gi < NG; ++gi) {
                    pack_tile(T_TILE + gi, cb_out);
                }
                cb_push_back(cb_out, NG);
            }
            tile_regs_release();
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
}
