// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, split PADGRID: the product on a zero-padded output grid.
//
// The cluster's band (cb_band, an ALL ring filled once by conv2d_padgrid_band_reader.cpp) holds its input rows as the
// PADDED image: images stacked at hp x wp sticks, every padded position a zero stick, wp >= W + pl + pr. The output is
// computed on the padded grid h_out x wp an image (h_out * wp a multiple of 32, so no tile-row crosses an image): row r
// of padded tile-row P is padded output position q = 32 P + r - n * h_out * wp of image n, (i, j') = (q / wp, q % wp),
// and for every tap (a, b) its window stick is the padded input stick n * hp * wp + q + a * wp + b. So a tap's 32
// rows are 32 CONSECUTIVE sticks of the band, the tap's offset a * wp + b sticks from the tile-row's base: window tile
// (P, a, b, c) is UNPACR_TILIZE straight from the band at stick (base(P) + a * wp + b), tile column c, row pitch one
// stick. No gather, no window ring, no zero written per window, no mask. Rows with j' >= W_out compute garbage that
// the writer never stores (conv2d_padgrid_writer.cpp compacts the real rows into the output).
//
// The output ring (CONV2D_PADGRID_TILE_PUSH, which the host always sets):
// cb_out_tiles is STRIDED, NEO t's entries its own column, and each tile is pushed as soon as it is packed (tile k of
// the unit is the k-th pack: pass s, tile-row i, channel d of the pass), so the writer starts its writes under the pack
// of the next tiles (and, with several passes, under the next pass's products). Without the define: the unit's block
// pushed once after its last pass.
//
// Everything else is the one-entry fused two-tile-row unit of the op (conv2d_compute.cpp, CONV2D_MB2_ONE): a unit is
// two padded tile-rows x N_b channel tiles x the whole K, in N_b / N_sub passes of 2 x N_sub accumulators in DEST,
// the snake product with walks A and B in turn, unit 0's first pass waiting for the WMC wave's shares as they land, the
// bias row broadcast into DEST, the ReLU by the packer. The helpers below are that file's, copied (the op's kernel
// cannot be included: it defines kernel_main); only the window's addresses differ.
//
// RAW LLK, NOT the helpers (bypassed: compute_kernel_lib::tilize + matmul_tiles): as the op's fused unit, plus one
// thing no API has: an unpack of in0 at an arbitrary row offset into a row-major ring that is not the front entry (the
// band is one resident ring; every unit addresses its own rows of it, nine taps at nine offsets).
// Regime STAIR (CONV2D_PADGRID_STAIR): a NEO's tiles are a run of the group's staircase path instead of the slots of
// its rounds (see stair_tile); the snake becomes the stair's walk (stair::math_alt / stair::unpack_alt), the same raw
// LLK. The head-first wave's plans (CONV2D_PADGRID_ROWWAIT) add one more bypass, of DataflowBuffer::wait_front: unit
// 0's first pass waits for the weight slice K tile-row by K tile-row with TT_WAIT_TILES on the ring's tile counter (a
// Tensix-side stall of the unpacker's next instructions). wait_front does that wait AND blocks the thread until every
// unpack queued before it has run, which would empty the snake's queue of unpacks at every K tile-row of the pass; the
// Tensix-side wait leaves the thread queuing. Every such wait is followed by that row's unpacks before the ring is
// popped (the simulator refuses a pop that may pass a pending wait).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"  // the unpacker's tilize LLK (_llk_unpack_tilize_set_src_offset_)

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

// The op's out_relu (conv2d_compute.cpp): the ReLU by the packer on the way out of DEST.
ALWI void out_relu(bool on) {
    PACK((_llk_stall_cfg_on_<p_stall::PACK>()));
    pack_relu_config(on ? ReluConfig::zero() : ReluConfig::none());
}

#ifdef TRISC_UNPACK
// The op's fused_tilize_unpack_init (conv2d_compute.cpp): in0 (rows_cb, row-major, entry_tiles tiles a row) -> SrcB
// by UNPACR_TILIZE, in1 (w_cb, tiles) -> SrcA. Here rows_cb is the band and entry_tiles = C_in_t: the row pitch is one
// stick (C_in / 16 faces).
template <uint32_t entry_tiles>
ALWI void fused_tilize_unpack_init(uint32_t rows_cb, uint32_t w_cb, uint32_t ct_dim) {
    const uint32_t rows_id = get_operand_id(rows_cb);
    const uint32_t w_id = get_operand_id(w_cb);
    const ckernel::TensorShape rows_shape = get_operand_tensor_shape(rows_id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(rows_id);
    constexpr uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(w_id);
    constexpr uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg = {};
    unpk_cfg.f.src_z_stride = rows_shape.num_faces_c_dim;
    unpk_cfg.f.dst_z_stride = 1;
    unpk_cfg.f.stride_val_source = 0;
    unpk_cfg.f.stride_offset_0 = entry_tiles * rows_shape.num_faces_c_dim;  // one stick of the band
    cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    cfg[THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32] = unpk_cfg.val[2];
    ckernel::ckernel_template temp(1, ct_dim, TT_OP_UNPACR0_TILE_INC(0, 1, bfd_a, 1 /*SetDatValid*/));
    temp.set_start_op(TT_OP_UNPACR_TILIZE(0, 1 /*Cntr_Reset*/, 0, 0, p_unpacr::UNP_B, bfd_b, 1 /*SetDatValid*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}
#endif

// --- the op's mb2:: helpers of the one-entry fused unit (conv2d_compute.cpp, CONV2D_MB2_ONE), copied ---
#if defined(TRISC_MATH)
namespace mb2 {
inline void math_init(std::uint32_t in0, std::uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    const auto geometry = _llk_math_matmul_execution_geometry_(1, 1, DEFAULT_TENSOR_SHAPE, DEFAULT_TENSOR_SHAPE);
    ckernel_template mop(
        1,
        fidelity.phase_count,
        TT_OP_REPLAY(geometry.replay_start_idx, geometry.replay_len, 0, 0, 0, 0),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0));
    mop.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    mop.program_bank0_sw_cntl(instrn_buffer);
}

template <uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    constexpr uint32_t P = 2 * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        _set_dst_write_addr_by_rows_(i * n_b + d);
        ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        if (j + 1 == P) {
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F);
        } else if (((j & 1) == 0) == walk_a) {
            TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
        }
    }
}

// Walk B's channel index wraps, so it takes every product once only for an even n_b: an odd n_b takes walk A at every
// K tile (walk A's channel index does not wrap).
template <uint32_t n_b>
ALWI void math_k(uint32_t walk) {
    if (n_b % 2 == 1 || walk == 0) {
        math_walk<n_b, true>();
    } else {
        math_walk<n_b, false>();
    }
}
}  // namespace mb2
#endif

#if defined(TRISC_UNPACK)
namespace mb2 {
ALWI void load_window(const ckernel::TensorShape& shape, uint32_t l1_idx, uint8_t bfd_b) {
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(shape, l1_idx);
    TT_UNPACR_TILIZE(0, 1 /*Cntr_Reset*/, 0, 0, p_unpacr::UNP_B, bfd_b, 1 /*SetDatValid*/);
}

ALWI void load_weight(uint32_t tile, uint8_t bfd_a) {
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, tile);
    TT_UNPACR0_TILE_INC(0, 0, bfd_a, 1 /*SetDatValid*/);
}

template <uint32_t n_b, bool walk_a>
ALWI void unpack_walk(
    const ckernel::TensorShape& shape,
    uint32_t win0,
    uint32_t win1,
    uint32_t w0,
    uint32_t s_wt,
    uint8_t bfd_b,
    uint8_t bfd_a) {
    constexpr uint32_t P = 2 * n_b;
    load_weight(w0, bfd_a);
    load_window(shape, win0, bfd_b);
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        if (((j & 1) == 1) == walk_a) {
            load_window(shape, i ? win1 : win0, bfd_b);
        } else {
            load_weight(w0 + d * s_wt, bfd_a);
        }
    }
}

template <uint32_t n_b>
ALWI void unpack_k(
    uint32_t walk,
    const ckernel::TensorShape& shape,
    uint32_t win0,
    uint32_t win1,
    uint32_t w0,
    uint32_t s_wt,
    uint8_t bfd_b,
    uint8_t bfd_a) {
    if (n_b % 2 == 1 || walk == 0) {
        unpack_walk<n_b, true>(shape, win0, win1, w0, s_wt, bfd_b, bfd_a);
    } else {
        unpack_walk<n_b, false>(shape, win0, win1, w0, s_wt, bfd_b, bfd_a);
    }
}
}  // namespace mb2
#endif

// --- regime STAIR ---------------------------------------------------------------------------------------------------
// The M group's R padded tile-rows x N_b channel tiles are ONE path, cut into C equal runs (one a NEO), each run into
// passes of at most DEST tiles (the host's stair_len): a NEO's work is ceil(R * N_b / C) tiles x the whole K, where the
// slots give it rounds x 2 x N_b (ResNet-50 layer3's 3x3 on a batch of 16, 256 -> 256 channels at 14 x 14: 7 tiles
// against 8). The path: strips of two channel tiles, strip s top-down for even s and bottom-up for odd s, each strip's
// rows walked left to right and right to left in turn, so two consecutive tiles share a tile-row (the next weight tile
// is fresh: SrcA) or a channel tile (the next window tile is fresh: SrcB), the fresh side alternating (where two strips
// meet: both fresh, or two moves of one kind). The products and the accumulators are the slots' (the bias, then K in
// order), so the output is the slots' bit for bit.
// q -> (r, c): the tile of position q of the path, on a group of `rows` tile-rows.
ALWI void stair_tile(uint32_t q, uint32_t rows, uint32_t n_b, uint32_t& r, uint32_t& c) {
    const uint32_t s = q / (2 * rows);  // the strips before it are two tiles wide
    const uint32_t w = q - s * 2 * rows;
    uint32_t i = w, x = 0;
    if (n_b - 2 * s >= 2) {
        i = w >> 1;
        x = (w & 1) ^ (i & 1);
    }
    r = (s & 1) ? rows - 1 - i : i;
    c = 2 * s + x;
}

#if defined(TRISC_MATH)
namespace stair {
// A pure pass (see the kernel): L products whose fresh operand alternates, the weight first where start_wt, product j
// into DEST tile j (L - 1 - j for a pass walked from its end); every release an immediate.
template <uint32_t L, bool start_wt, bool rev>
ALWI void math_alt() {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        _set_dst_write_addr_by_rows_(rev ? L - 1 - j : j);
        ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        if (j + 1 == L) {
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F);
        } else if ((((j + 1) & 1) == 1) == start_wt) {  // product j + 1 loads a fresh weight: release SrcA
            TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);
        }
    }
}

// Any other pass, by its tables: product j into DEST tile j, then the register(s) product j + 1 reloads released (bit j
// of clr_ab both, the last product or a jump; else of clr_b the window's, SrcB; else the weight's, SrcA).
template <uint32_t L>
ALWI void math_k(uint32_t count, uint32_t clr_ab, uint32_t clr_b) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        if (j < count) {
            _set_dst_write_addr_by_rows_(j);
            ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if ((clr_ab >> j) & 1) {
                TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F);
            } else if ((clr_b >> j) & 1) {
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);
            } else {
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
            }
        }
    }
}
}  // namespace stair
#endif

#if defined(TRISC_UNPACK)
namespace stair {
// A pure pass's K tile: the weight tiles alternate between two channel tiles (wt0 first), window load i is win[i], no
// branch on the pass's tables. (The same walk by the tables, one test a product, is slower: the unpack thread's
// instructions bound it, not the unpackers.)
template <uint32_t L, bool start_wt>
ALWI void unpack_alt(
    const ckernel::TensorShape& shape,
    uint32_t wt0,
    uint32_t wt1,
    const uint32_t* win,
    uint32_t win_k,
    uint8_t bfd_b,
    uint8_t bfd_a) {
    mb2::load_weight(wt0, bfd_a);
    mb2::load_window(shape, win_k + win[0], bfd_b);
    uint32_t nw = 1, nv = 1;
#pragma GCC unroll 8
    for (uint32_t j = 1; j < L; ++j) {
        if (((j & 1) == 1) == start_wt) {
            mb2::load_weight((nv & 1) ? wt1 : wt0, bfd_a);
            ++nv;
        } else {
            mb2::load_window(shape, win_k + win[nw], bfd_b);
            ++nw;
        }
    }
}

// Any other pass's K tile, by its tables: for product j the weight tile if its channel tile is new, the window tile if
// its tile-row is.
template <uint32_t L>
ALWI void unpack_k(
    uint32_t count,
    uint32_t fresh_wt,
    uint32_t fresh_win,
    const ckernel::TensorShape& shape,
    const uint32_t* wt,
    uint32_t wt_k,
    const uint32_t* win,
    uint32_t win_k,
    uint8_t bfd_b,
    uint8_t bfd_a) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        if (j < count) {
            if ((fresh_wt >> j) & 1) {
                mb2::load_weight(wt_k + wt[j], bfd_a);
            }
            if ((fresh_win >> j) & 1) {
                mb2::load_window(shape, win_k + win[j], bfd_b);
            }
        }
    }
}
}  // namespace stair
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t C_in_t = get_arg(args::in_c_tiles);
    constexpr uint32_t kernel_w = get_arg(args::kernel_w);
    constexpr uint32_t taps = get_arg(args::taps);
    constexpr uint32_t kernel_h = taps / kernel_w;
    static_assert(K_t == taps * C_in_t, "K tile k = tap (a * kW + b), tile column c: the prepared weight's rows");
    constexpr uint32_t wp = get_arg(args::row_pitch);         // sticks a padded row
    constexpr uint32_t img_out = get_arg(args::img_out);      // padded output positions an image (whole tiles)
    constexpr uint32_t img_skip = get_arg(args::img_skip);    // padded input sticks an image beyond img_out
    constexpr uint32_t m_pad_t = get_arg(args::m_pad_tiles);  // padded tile-rows of the call
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    static_assert(img_out % 32 == 0, "a padded tile-row never crosses an image");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t blk = M_b * N_sub;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's 2 x N_sub accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);  // a test hook: NEO t adds every product t + 1 times
    constexpr uint32_t T = K_t * N_b;

    const uint32_t num_rounds = get_arg(args::num_rounds);
    // The M group's first padded tile-row and its tile-rows: whole rounds, or whole images in rounds with slots to
    // spare (the host's regime IMG).
    const uint32_t row_start = get_arg(args::row_start);
    constexpr uint32_t group_rows = get_arg(args::group_tile_rows);
    const uint32_t row_end = row_start + group_rows < m_pad_t ? row_start + group_rows : m_pad_t;
    const uint32_t band_lo = get_arg(args::band_lo);  // the band's first padded stick
#ifndef CONV2D_PADGRID_ROWWAIT
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares; 1 on a plan without the wave
#endif
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    [[maybe_unused]] uint32_t walk = 0;

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight, dfb::cb_out_tiles);

    band.wait_front(band_entries);  // the whole band, once (every NEO: ALL)
#ifndef CONV2D_PADGRID_ROWWAIT
    uint32_t q = 0, landed = 0;
#endif
#ifdef CONV2D_PADGRID_STAIR
    // Regime STAIR (stair_tile): NEO `neo` takes positions [neo * per_neo, + mine) of the group's path, in passes of at
    // most L tiles (num_rounds passes, the same on every NEO: a pass without a tile recomputes the path's last one and
    // the writer stores nothing of it).
    constexpr uint32_t L = get_arg(args::stair_len);
    static_assert(L >= 1 && L <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's accumulators must fit DEST");
    const uint32_t rows = row_end - row_start;
    const uint32_t tiles = rows * N_b;
    const uint32_t per_neo = (tiles + C - 1) / C;
    const uint32_t mine0 = neo * per_neo;
    const uint32_t mine = tiles > mine0 ? (tiles - mine0 < per_neo ? tiles - mine0 : per_neo) : 0;
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        uint32_t count = mine > u * L ? (mine - u * L < L ? mine - u * L : L) : 0;
        uint32_t q0 = mine0 + u * L;
        if (count == 0) {  // nothing of the path left: recompute its last tile (never stored)
            count = 1;
            q0 = tiles - 1;
        }
        // The pass's tiles: tile-row (as its first stick's offset in the band, in L1 rows one tile wide) and channel
        // tile; which operand each product loads afresh; which source register each product releases.
        [[maybe_unused]] uint32_t row_off[L], col[L];
        [[maybe_unused]] uint32_t fresh_wt = 0, fresh_win = 0, clr_ab = 0, clr_b = 0;
        {
            uint32_t pr = ~0u, pc = ~0u;
            for (uint32_t j = 0; j < count; ++j) {
                uint32_t r, c;
                stair_tile(q0 + j, rows, N_b, r, c);
                const uint32_t p = row_start + r;
                const uint32_t g = p * 32 + (p * 32 / img_out) * img_skip;  // its first padded input stick
                row_off[j] = (g - band_lo) * C_in_t;
                col[j] = c;
                fresh_wt |= (c != pc ? 1u : 0u) << j;
                fresh_win |= (r != pr ? 1u : 0u) << j;
                pr = r;
                pc = c;
            }
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t nwt = j + 1 < count ? (fresh_wt >> (j + 1)) & 1 : 1;
                const uint32_t nwin = j + 1 < count ? (fresh_win >> (j + 1)) & 1 : 1;
                clr_ab |= (nwt & nwin) << j;
                clr_b |= nwin << j;
            }
        }
        // A pure pass: L products, the fresh operand alternating from product 1 on, the weight tiles alternating
        // between two channel tiles. It runs the compile-time walks (math_alt, unpack_alt); any other pass (a short
        // last one, a strip one tile wide, two strips meeting) the table walks (math_k, unpack_k).
        constexpr uint32_t alt_odd = 0xAAAAAAAAu & ((1u << L) - 1u);   // products 1, 3, 5, ...
        constexpr uint32_t alt_even = 0x55555554u & ((1u << L) - 1u);  // products 2, 4, 6, ...
        const bool start_wt = (fresh_wt & alt_odd) == alt_odd;
        bool pure = count == L && L > 1 &&
                    ((fresh_wt == (1u | alt_odd) && fresh_win == (1u | alt_even)) ||
                     (fresh_wt == (1u | alt_even) && fresh_win == (1u | alt_odd)));
        [[maybe_unused]] uint32_t n_win = 0, win_tab[L] = {}, wt_col0 = col[0], wt_col1 = col[0];
        if (pure) {  // the window loads in order; the two channel tiles the weight loads alternate between
            uint32_t nv = 0;
            for (uint32_t j = 0; j < count; ++j) {
                if ((fresh_win >> j) & 1) {
                    win_tab[n_win++] = row_off[j];
                }
                if ((fresh_wt >> j) & 1) {
                    if (nv == 1) {
                        wt_col1 = col[j];
                    } else if (col[j] != ((nv & 1) ? wt_col1 : wt_col0)) {
                        pure = false;  // a third channel tile (where two strips meet)
                    }
                    ++nv;
                }
            }
        }
        // The walk's direction: an odd pass is walked, every K tile, from the end whose first move takes a fresh
        // WEIGHT. Its two weight loads in a row then follow the both-fresh first product and the window side's two
        // loads in a row come before the K boundary; started on the window side, the tilize unpacker takes two loads
        // right after the both-fresh product, which is slower. The direction is the same on every K tile and on every
        // NEO: walked in reverse on alternate K tiles, both ends meet on one kind (three loads in a row on one
        // unpacker), the slowest order. An even pass starts and ends on one kind.
        const bool rev = pure && (L & 1) && !start_wt;
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
        out.reserve_back(L);  // the pass's block of cb_out_tiles
        tile_regs_acquire();
#if defined(CONV2D_HAS_BIAS)
        unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
        for (uint32_t j = 0; j < count; ++j) {
            unary_bcast<BroadcastType::ROW>(dfb::cb_bias, col[j], j);  // accumulator j: its own channel tile's bias
        }
#endif
        reconfig_data_format<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight);
        UNPACK((fused_tilize_unpack_init<C_in_t>(dfb::cb_band, dfb::cb_weight, 1)));
        MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_band, dfb::cb_weight, 1, 1)));
        MATH((mb2::math_init(dfb::cb_band, dfb::cb_weight)));
#if defined(TRISC_UNPACK)
        const ckernel::TensorShape pass_shape = get_operand_tensor_shape(get_operand_id(dfb::cb_band));
        constexpr uint8_t pass_bfd_b = ckernel::trisc::BFD_ID_UNP1;
        constexpr uint8_t pass_bfd_a = ckernel::trisc::BFD_ID_UNP0;
        uint32_t pass_w0;
        {
            const uint32_t band_id = get_operand_id(dfb::cb_band);
            const LocalDFBInterface& r = get_local_dfb_interface(band_id);
            const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[band_id], ckernel::trisc::FACE_C_DIM) >> 4;
            const uint32_t per_entry = r.entry_size / (face_row_16B * pass_shape.num_faces_c_dim);
            const uint32_t front = r.tc_slots[r.tc_idx].rd_entry_idx * per_entry;  // the band's stick 0
            const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
            pass_w0 = w.tc_slots[w.tc_idx].rd_entry_idx;
            for (uint32_t j = 0; j < count; ++j) {
                row_off[j] += front;
                col[j] *= s_wt;
            }
            for (uint32_t i = 0; i < n_win; ++i) {
                win_tab[i] += front;
            }
            wt_col0 *= s_wt;
            wt_col1 *= s_wt;
            if (rev) {  // the tables in the reversed walk's order: its windows last first, its weights from the last
                        // one
                uint32_t nv = 0;
                for (uint32_t j = 0; j < count; ++j) {
                    nv += (fresh_wt >> j) & 1;
                }
                for (uint32_t i = 0; i < n_win / 2; ++i) {
                    const uint32_t t = win_tab[i];
                    win_tab[i] = win_tab[n_win - 1 - i];
                    win_tab[n_win - 1 - i] = t;
                }
                if (((nv - 1) & 1) != 0) {
                    const uint32_t t = wt_col0;
                    wt_col0 = wt_col1;
                    wt_col1 = t;
                }
            }
        }
#endif
        uint32_t k = 0;
        for (uint32_t a = 0; a < kernel_h; ++a) {
            for (uint32_t b = 0; b < kernel_w; ++b) {
                [[maybe_unused]] const uint32_t tap_rows = (a * wp + b) * C_in_t;
                for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef CONV2D_PADGRID_ROWWAIT
#if defined(TRISC_UNPACK)
                    if (u == 0) {  // the first pass follows the head-first wave, K tile-row by K tile-row
                        const LocalDFBInterface& wi = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
                        TT_WAIT_TILES(
                            ckernel::p_stall::STALL_UNPACK,
                            (k + 1) * N_b,
                            dfb::get_counter_id(wi.tc_slots[wi.tc_idx].packed_tile_counter));
                    }
#endif
#else
                    if (u == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                        while ((q + 1) * T / S < (k + 1) * N_b) {
                            ++q;
                        }
                        landed = (q + 1) * T / S;
                        weight.wait_front(landed);
                    }
#endif
#if defined(TRISC_UNPACK)
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        const uint32_t wt_k = pass_w0 + k * N_b * s_wt;
                        if constexpr (L > 1) {
                            if (pure) {
                                if (start_wt || rev) {
                                    stair::unpack_alt<L, true>(
                                        pass_shape,
                                        wt_k + wt_col0,
                                        wt_k + wt_col1,
                                        win_tab,
                                        tap_rows + c,
                                        pass_bfd_b,
                                        pass_bfd_a);
                                } else {
                                    stair::unpack_alt<L, false>(
                                        pass_shape,
                                        wt_k + wt_col0,
                                        wt_k + wt_col1,
                                        win_tab,
                                        tap_rows + c,
                                        pass_bfd_b,
                                        pass_bfd_a);
                                }
                                continue;
                            }
                        }
                        stair::unpack_k<L>(
                            count,
                            fresh_wt,
                            fresh_win,
                            pass_shape,
                            col,
                            wt_k,
                            row_off,
                            tap_rows + c,
                            pass_bfd_b,
                            pass_bfd_a);
                    }
#endif
#if defined(TRISC_MATH)
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        if constexpr (L > 1) {
                            if (pure) {
                                if (rev) {
                                    stair::math_alt<L, true, true>();
                                } else if (start_wt) {
                                    stair::math_alt<L, true, false>();
                                } else {
                                    stair::math_alt<L, false, false>();
                                }
                                continue;
                            }
                        }
                        stair::math_k<L>(count, clr_ab, clr_b);
                    }
#endif
                }
            }
        }
        tile_regs_commit();
        if constexpr (activation == ACT_RELU) {
            out_relu(true);
        }
        tile_regs_wait();
        for (uint32_t j = 0; j < count; ++j) {
#ifdef CONV2D_PADGRID_TILE_PUSH
            pack_tile<true>(
                j, dfb::cb_out_tiles, 0);  // DEST tile j = path position j: the next entry of this NEO's column
            out.push_back(1);
#else
            pack_tile<true>(j, dfb::cb_out_tiles, j);
#endif
        }
        tile_regs_release();
#ifdef CONV2D_PADGRID_TILE_PUSH
        if (count < L) {
            out.push_back(L - count);  // a short pass's unused entries: every pass moves the column by L
        }
#else
        out.push_back(L);
#endif
    }
#else
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        // The unit's two padded tile-rows (a slot past the last recomputes the last one: the writer skips it), each
        // as its first stick's offset in the band, in L1 rows one tile wide (C_in_t a stick).
        uint32_t base_rows[M_b];
        for (uint32_t i = 0; i < M_b; ++i) {
            uint32_t p = row_start + (u * C + neo) * M_b + i;  // a slot past the group's last recomputes its last
            if (p >= row_end) {
                p = row_end - 1;
            }
            const uint32_t g = p * 32 + (p * 32 / img_out) * img_skip;  // its first padded input stick
            base_rows[i] = (g - band_lo) * C_in_t;
        }
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
        out.reserve_back(M_b * N_b);  // the unit's tiles of cb_out_tiles
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = s * N_sub;
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    unary_bcast<BroadcastType::ROW>(dfb::cb_bias, col0 + d, i * N_sub + d);
                }
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight);
            UNPACK((fused_tilize_unpack_init<C_in_t>(dfb::cb_band, dfb::cb_weight, N_sub)));
            MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_band, dfb::cb_weight, 1, 1)));
            MATH((mb2::math_init(dfb::cb_band, dfb::cb_weight)));
#if defined(TRISC_UNPACK)
            const ckernel::TensorShape pass_shape = get_operand_tensor_shape(get_operand_id(dfb::cb_band));
            constexpr uint8_t pass_bfd_b = ckernel::trisc::BFD_ID_UNP1;
            constexpr uint8_t pass_bfd_a = ckernel::trisc::BFD_ID_UNP0;
            uint32_t pass_win0, pass_win1, pass_w0;
            {
                const uint32_t band_id = get_operand_id(dfb::cb_band);
                const LocalDFBInterface& r = get_local_dfb_interface(band_id);
                const uint32_t face_row_16B =
                    SCALE_DATUM_SIZE(unpack_src_format[band_id], ckernel::trisc::FACE_C_DIM) >> 4;
                const uint32_t per_entry = r.entry_size / (face_row_16B * pass_shape.num_faces_c_dim);
                const uint32_t front = r.tc_slots[r.tc_idx].rd_entry_idx * per_entry;  // the band's stick 0
                const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
                pass_win0 = front + base_rows[0];
                pass_win1 = front + base_rows[1];
                pass_w0 = w.tc_slots[w.tc_idx].rd_entry_idx + col0 * s_wt;
            }
#endif
            uint32_t k = 0;
            for (uint32_t a = 0; a < kernel_h; ++a) {
                for (uint32_t b = 0; b < kernel_w; ++b) {
                    // tap (a, b): its 32 rows start a * wp + b sticks after the tile-row's base
                    [[maybe_unused]] const uint32_t tap_rows = (a * wp + b) * C_in_t;
                    for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef CONV2D_PADGRID_ROWWAIT
#if defined(TRISC_UNPACK)
                        // The head-first wave's plans (padgrid_head_wave, conv2d_codegen_padgrid.cpp; every other plan
                        // compiles the wait_front of the #else below). Unit 0's first pass follows the wave: K
                        // tile-row k's N_b weight tiles are waited for on the Tensix side (the unpacker's next
                        // instructions are held until the ring holds them; this thread reads nothing of the ring
                        // itself, so it does not block), whatever the wave's shares are. Raw LLK, not
                        // weight.wait_front: that also blocks the thread until the wait has resolved, i.e. until
                        // every unpack queued before it has run, which is slower whether it is called once a K
                        // tile-row or once a share.
                        if (u == 0 && s == 0) {
                            const LocalDFBInterface& wi = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
                            TT_WAIT_TILES(
                                ckernel::p_stall::STALL_UNPACK,
                                (k + 1) * N_b,
                                dfb::get_counter_id(wi.tc_slots[wi.tc_idx].packed_tile_counter));
                        }
#endif
#else
                        if (u == 0 && s == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                            while ((q + 1) * T / S < (k + 1) * N_b) {
                                ++q;
                            }
                            landed = (q + 1) * T / S;
                            weight.wait_front(landed);
                        }
#endif
#if defined(TRISC_UNPACK)
                        for (uint32_t rp = 0; rp < reps; ++rp) {
                            mb2::unpack_k<N_sub>(
                                walk,
                                pass_shape,
                                pass_win0 + tap_rows + c,
                                pass_win1 + tap_rows + c,
                                pass_w0 + k * N_b * s_wt,
                                s_wt,
                                pass_bfd_b,
                                pass_bfd_a);
                            walk ^= 1;
                        }
#endif
#if defined(TRISC_MATH)
                        for (uint32_t rp = 0; rp < reps; ++rp) {
                            mb2::math_k<N_sub>(walk);
                            walk ^= 1;
                        }
#endif
                    }
                }
            }
            tile_regs_commit();
            if constexpr (activation == ACT_RELU) {
                if (s == 0) {
                    out_relu(true);
                }
            }
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
#ifdef CONV2D_PADGRID_TILE_PUSH
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, 0);  // the next entry of this NEO's column
                    out.push_back(1);
#else
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_b + col0 + d);
#endif
                }
            }
            tile_regs_release();
        }
#ifndef CONV2D_PADGRID_TILE_PUSH
        out.push_back(M_b * N_b);
#endif
    }
#endif                      // CONV2D_PADGRID_STAIR
    if (num_rounds == 0) {  // a cluster with no rounds (none on a plan the host builds) still frees what it holds
        weight.wait_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    bias.pop_front(N_b);
#endif
    band.pop_front(band_entries);
}
