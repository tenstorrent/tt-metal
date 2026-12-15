// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar layer_norm, one tile row split across the compute units of a node (Welford statistics, fused
// normalise + affine).
//
// Every compute unit works on every row of its node: unit t takes tiles t, t + C, ... of the row (Wt here is
// that share, the row's width in tiles divided by C; W likewise). Per row:
//   pass 1  : Welford over the unit's tiles. Its mean_t and var_t leave the vector unit in the layout of the
//             Welford registers (one register = the row's 32 statistics = 4 Dest rows, even columns of face 0),
//             as two slots of ONE tile: mean in Dest rows 0..3, variance in rows 4..7. Packed to dfb::pstat.
//   relay   : a reader hart copies the head of that tile into dfb::pall, which every unit reads whole (an
//             intra-node ring between compute units has to be STRIDED on both sides, so units cannot read each
//             other's tiles directly). Unit t's tile is the entry of hart t.
//   combine : unit t's tile is copied to DST tile t, then one vector-unit sequence on the slots:
//               d_t = mean_t - mean_0      mean = mean_0 + avg(d_t)
//               var = avg(var_t + d_t^2) - avg(d_t)^2      rstd = rsqrt(var + eps)      shift = mean * rstd
//             (relative to unit 0's mean so that nothing cancels; the shares are equal, the host requires it,
//             so plain averages are exact). It writes rstd as tile row 0 and shift into every row of a tile;
//             transpose_dest turns them into the column and the whole tile that pass A reads.
//   pass A  : y = x * rstd - shift, per block, packed to dfb::xmm (dfb::out when there is no gamma).
//   pass B  : out = y * gamma [+ beta], per block, packed to dfb::out (only with gamma).
// Beta is expanded to whole tiles (dfb::betat) once per kernel, after the first row's statistics are packed,
// i.e. while the relay copies them: the reader sends the first row's input before beta.
//
// Rings used (entries per compute unit):
//   dfb::in     consumer        cb_length = 2 * tail; the last `tail` tiles of pass 1 stay resident for pass A
//   dfb::pstat  producer        1 per row: this unit's statistics tile (explicit sync)
//   dfb::pall   consumer of all 1 per unit per row: C pops per row, pop t is unit t's tile (explicit sync)
//   dfb::ex2pe  self-loop       1: rstd, column 0
//   dfb::shift  self-loop       1: shift, a whole tile
//   dfb::xmm    self-loop       Wt: y between pass A and pass B (with gamma)
//   dfb::betat  self-loop       Wt: beta as whole tiles, for the whole kernel (with beta)
//   dfb::gamma / dfb::beta      consumer: gamma per row in processing order; beta once, in tile order
//   dfb::out    producer        per row, the unit's tiles in processing order
//
// Reader contract (dfb::in / gamma / beta): per row, in <- the unit's tiles 0..Wt-1, then the reload of the
//   head in processing order, then gamma in processing order; beta once, after the first row's input.
// Reader contract (dfb::pstat -> dfb::pall): per row, relay the statistics slots of 1 tile per unit.
// Writer contract (dfb::out)   : per row, the unit's tiles in processing order.
//
// Compile-time args: Wt, W, cb_length, tail, block_size, compute_threads   Runtime args: NCHt, eps
// Defines: FUSE_GAMMA, FUSE_BETA, FUSED, SPLIT

#include <array>
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/welford.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/layernorm/device/kernels/layernorm_welford_common.hpp"

#ifdef TRISC_MATH
// The statistics exchange, in the vector unit's own layout. Dest addresses are in Dest rows; the sfpi dst_reg
// index counts two Dest rows.
namespace qsr_layernorm_stats {
constexpr std::uint32_t TILE = 64;     // Dest rows per 32x32 tile
constexpr std::uint32_t VAR_SLOT = 4;  // Dest row of the variance slot (the mean slot is row 0)
constexpr std::uint32_t EVEN = p_sfpu::col_offset::EVEN_COL;
constexpr std::uint32_t ODD = p_sfpu::col_offset::ODD_COL;
constexpr std::uint32_t RIGHT = FACE_R_DIM;  // face 1 of the pair

// After welford_finalize_to_face the mean is in the tile's slot 0 and the variance is still in the Welford M2
// register: store it next to the mean, in the same tile.
inline void store_var_slot() {
    TTI_SFPSTORE(ckernel::sfpu::WELFORDS_M2_REG, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, VAR_SLOT);
}

// Dest tile t holds unit t's slots. Leaves rstd in slot 0 of tile 0 and shift = mean * rstd in slot 0 of tile 1
// (tiles 2 and 3 are scratch). ACCURATE_RSQRT selects what rsqrt_tile would run; rsqrt_tile_init comes first.
template <std::uint32_t C, bool ACCURATE_RSQRT>
inline void combine(const std::uint32_t eps_bits) {
    constexpr std::uint32_t T = TILE / 2;
    constexpr std::uint32_t V = VAR_SLOT / 2;
    {
        sfpi::vFloat mean = sfpi::dst_reg[0];
        sfpi::vFloat var = sfpi::dst_reg[V];
        sfpi::vFloat sum = 0.0f;  // sum of d_t
#pragma GCC unroll 4
        for (std::uint32_t t = 1; t < C; ++t) {
            sfpi::vFloat d = sfpi::dst_reg[t * T];
            sfpi::vFloat var_t = sfpi::dst_reg[t * T + V];
            d = d - mean;  // mean is still mean_0
            var = var + var_t;
            sum = sum + d;
            var = var + d * d;
        }
        const sfpi::vFloat inv_c = 1.0f / static_cast<float>(C);
        sum = sum * inv_c;
        var = var * inv_c;
        mean = mean + sum;
        var = var - sum * sum;
        const sfpi::vFloat eps = __builtin_bit_cast(float, eps_bits);
        var = var + eps;
        // Parked in the scratch tiles: the rsqrt needs the registers. The variance goes first: it is reloaded
        // straight away, and Quasar needs one instruction between a Dest store and a reload of the same slot
        // (tenstorrent/tt-metal#51345), which the mean's store provides.
        sfpi::dst_reg[3 * T] = var;
        sfpi::dst_reg[2 * T] = mean;
    }
    {
        sfpi::vFloat x = sfpi::dst_reg[3 * T];
        sfpi::vFloat rstd;
        if constexpr (ACCURATE_RSQRT) {
            rstd = ckernel::sfpu::_sfpu_rsqrt_body_(x);
        } else {
            rstd = sfpi::approx_recip(sfpi::approx_sqrt(x));
        }
        sfpi::vFloat mean = sfpi::dst_reg[2 * T];
        sfpi::dst_reg[0] = rstd;
        sfpi::dst_reg[T] = mean * rstd;
    }
}

// Slot layout -> tile rows (the Row layout of welford_finalize_to_row): rstd to row 0 of tile 0, shift to every
// row of tile 1. transpose_dest then gives rstd as column 0 and shift broadcast along its columns.
inline void slots_to_rows() {
    // rstd first: combine() ends by storing rstd and then shift, and this runs right after it in one
    // instruction stream, so each reload has one instruction after the store to its slot (#51345).
    TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, 0);     // rstd
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, TILE);  // shift
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG1, 0 /* instr_mod1: plain copy */);
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG2, 0 /* instr_mod1: plain copy */);
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG3, 0 /* instr_mod1: plain copy */);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP;  // lane values -> rows: LREG0-3 hold shift in each of their 4 rows, LREG4-7 rstd in row 0
#pragma GCC unroll 8
    for (std::uint32_t g = 0; g < 2 * FACE_R_DIM; g += 4) {
        // Rows g..g+3 of faces 0 and 1, then of faces 2 and 3.
        const std::uint32_t base = TILE + (g < FACE_R_DIM ? g : g + FACE_R_DIM);
        TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + EVEN);
        TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + ODD);
        TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + RIGHT + EVEN);
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, base + RIGHT + ODD);
    }
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, EVEN);
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, ODD);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, RIGHT + EVEN);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, RIGHT + ODD);
}

template <std::uint32_t C, bool ACCURATE_RSQRT>
inline void combine_to_rows(const std::uint32_t eps_bits) {
    combine<C, ACCURATE_RSQRT>(eps_bits);
    slots_to_rows();
}
}  // namespace qsr_layernorm_stats
#endif  // TRISC_MATH

// flatten: every helper is inlined into the row loop, so no call or return sits between the instructions issued
// to the engine (measured: fewer math-thread cycles and a smaller math-thread binary).
__attribute__((flatten)) void kernel_main() {
    const uint32_t NCHt = get_arg(args::NCHt);
    const uint32_t eps_bits = get_arg(args::eps);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t W = get_arg(args::W);
    constexpr uint32_t cb_length = get_arg(args::cb_length);  // dfb::in capacity per compute unit, in tiles
    constexpr uint32_t tail = get_arg(args::tail);            // window tail resident between the passes
    constexpr uint32_t blk = get_arg(args::block_size);       // tiles per DST acquire
    constexpr uint32_t C = get_arg(args::compute_threads);    // compute units sharing this node

    constexpr uint32_t tile_width = 32;
    static_assert(Wt > 0 && cb_length > 0 && blk > 0 && C > 0, "bad geometry");
    static_assert(tail == cb_length / 2 && tail <= Wt && Wt % tail == 0, "tail must be half the window and divide Wt");
    static_assert(tail % blk == 0, "blocks must tile the resident tail");
    static_assert(blk <= 4, "a block is limited by DST capacity (4 fp32 tiles in SyncHalf)");
    static_assert(DST_ACCUM_MODE, "the statistics slots are exchanged and combined as fp32");

    // Valid columns in the last tile of the row (rows after the transpose).
    constexpr uint32_t last_tile_rows = (W % tile_width) == 0 ? tile_width : W % tile_width;

    constexpr auto dfb_in = dfb::in;
    constexpr auto dfb_pstat = dfb::pstat;  // this unit's statistics tile, to the relay
    constexpr auto dfb_pall = dfb::pall;    // every unit's statistics tile
    constexpr auto dfb_ex2pe = dfb::ex2pe;  // rstd = 1/sqrt(var + eps), column-oriented
    constexpr auto dfb_shift = dfb::shift;  // mean * rstd, a whole tile
    constexpr auto dfb_out = dfb::out;
#ifdef FUSE_GAMMA
    constexpr bool do_gamma = true;
    constexpr auto dfb_gamma = dfb::gamma;
    constexpr auto dfb_xmm = dfb::xmm;  // y, the whole row, between pass A and pass B
#else
    constexpr bool do_gamma = false;
    constexpr auto dfb_gamma = dfb_in;  // unused
    constexpr auto dfb_xmm = dfb_in;    // unused
#endif
#ifdef FUSE_BETA
    constexpr bool do_beta = true;
    constexpr auto dfb_beta = dfb::beta;
    constexpr auto dfb_betat = dfb::betat;  // beta, whole tiles, the whole row, for the whole kernel
#else
    constexpr bool do_beta = false;
    constexpr auto dfb_beta = dfb_in;   // unused
    constexpr auto dfb_betat = dfb_in;  // unused
#endif

    // One object per buffer for the whole kernel (Quasar drains on ~DataflowBuffer, so no locals).
    DataflowBuffer in(dfb_in);
    DataflowBuffer pstat(dfb_pstat);
    DataflowBuffer pall(dfb_pall);
    DataflowBuffer ex2pe(dfb_ex2pe);
    DataflowBuffer shift(dfb_shift);
    DataflowBuffer xmm(dfb_xmm);
    DataflowBuffer out(dfb_out);
    DataflowBuffer gamma(dfb_gamma);
    DataflowBuffer beta(dfb_beta);
    DataflowBuffer betat(dfb_betat);

    constexpr uint32_t input_dst = 0;
    constexpr uint32_t stats_dst = 1;  // welford_finalize_to_face also writes the variance to the tile after it

    // No reciprocal lookup table (size 0): the LLK calculates each 1 / N with SFPU instructions.
    static constexpr std::array<uint32_t, 0> no_lut{};

    // Source tile of processing position q (shared with the reader and writer).
    [[maybe_unused]] constexpr auto src_of = qsr_layernorm::src_of<Wt, tail>;

    // Every compute unit works on every row of the node.
    const uint32_t rounds = NCHt;
    static_assert(C >= 2 && C <= 4, "the combine uses one DST tile per compute unit");
    // The rsqrt that rsqrt_tile would run for this kernel's settings.
    [[maybe_unused]] constexpr bool accurate_rsqrt = DST_ACCUM_MODE && !APPROX;

    compute_kernel_hw_startup(dfb_in, dfb_ex2pe);

    // Aim the packer (once per stage), then pack blocks without re-aiming.
    auto pack_target = [&](uint32_t dst_dfb) __attribute__((always_inline)) {
        pack_reconfig_data_format(dst_dfb);
        pack_init(dst_dfb);  // BFD destination is baked at pack_init, not by the format reconfig
    };
    auto pack_block = [&](uint32_t dst_dfb, auto& dst_obj, uint32_t nb) __attribute__((always_inline)) {
        const auto nb16 = static_cast<uint16_t>(nb);
        dst_obj.reserve_back(nb16);
        tile_regs_wait();
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, dst_dfb);
        }
        tile_regs_release();
        dst_obj.push_back(nb16);
    };

    // Beta as whole tiles, once per kernel.
    [[maybe_unused]] auto expand_beta = [&]() __attribute__((always_inline)) {
        reconfig_data_format_srca(dfb_beta);
        unary_bcast_init<BroadcastType::ROW>(dfb_beta);
        pack_target(dfb_betat);
        for (uint32_t p = 0; p < Wt; p += blk) {
            tile_regs_acquire();
            beta.wait_front(static_cast<uint16_t>(blk));
            for (uint32_t i = 0; i < blk; ++i) {
                unary_bcast<BroadcastType::ROW>(dfb_beta, i /*itile*/, i);
            }
            beta.pop_front(static_cast<uint16_t>(blk));
            tile_regs_commit();
            pack_block(dfb_betat, betat, blk);
        }
        betat.wait_front(static_cast<uint16_t>(Wt));
    };

    for (uint32_t round = 0; round < rounds; ++round) {
        // ------------------------------------------------------------------ pass 1: Welford statistics
        reconfig_data_format_srca(dfb_in);
        transpose_init(dfb_in);
        welford_init();          // ClearStats: fresh mean / M2 for this row
        pack_target(dfb_pstat);  // the packer is idle during pass 1: aimed now, not when the statistics are ready

        tile_regs_acquire();
        uint32_t n = 0;  // samples consumed so far along W (indexes the LLK's 1/(n+1))

        // The row arrives in chunks of `tail` tiles (one DM0 ISR credit batch): wait for a chunk, fold its
        // tiles, release it. The last chunk is not released: it stays resident for pass A.
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));
            for (uint32_t j = 0; j < tail; ++j) {
                transpose_tile(dfb_in, j /*itile*/, input_dst);
                const uint32_t rows = (c + j == Wt - 1) ? last_tile_rows : tile_width;
                if (rows == tile_width) {
                    welford_update<0 /*reciprocal_size*/>(input_dst, n /*start_idx*/, no_lut);
                } else {
                    welford_update_rows<0 /*reciprocal_size*/>(
                        input_dst, n /*start_idx*/, 0 /*start_row*/, rows, no_lut);
                }
                n += rows;
            }
            if (c + tail < Wt) {
                in.pop_front(static_cast<uint16_t>(tail));
            }
        }

        // This unit's mean and variance (scale 1 / its sample count) as the two slots of stats_dst, out to the
        // relay.
        welford_finalize_to_face<0 /*reciprocal_size*/>(stats_dst, W - 1 /*scale_idx*/, no_lut);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            qsr_layernorm_stats::store_var_slot, stats_dst, VectorMode::RC_custom)));
        tile_regs_commit();
        pstat.reserve_back(1);
        tile_regs_wait();
        pack_tile(stats_dst, dfb_pstat);
        tile_regs_release();
        pstat.push_back(1);

        // The first row's relay is in flight: expand beta now (the reader sends it after the first row's input).
        if constexpr (do_beta) {
            if (round == 0) {
                expand_beta();
            }
        }

        // ------------------------------------------------------------------ combine the units' statistics
        // Every thread's setup comes before the wait for the relay: the unpacker's and the vector unit's here,
        // and the packer's for the first tile it packs after the combine.
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_pall);
        rsqrt_tile_init();  // vector-unit setup and the rsqrt constants
        copy_init(dfb_pall);
        pack_target(dfb_ex2pe);
        // dfb::pall has one cursor and one credit counter per relaying hart, and each pop moves on to the next
        // hart: pop t is unit t's tile.
        for (uint32_t t = 0; t < C; ++t) {
            pall.wait_front(1);
            // dfb::pall is unpacked straight to DEST, which the math thread owns here: it lends the section to
            // the unpacker for the copy.
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(dfb_pall, 0 /*itile*/, t /*idst*/);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            pall.pop_front(1);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            qsr_layernorm_stats::combine_to_rows<C, accurate_rsqrt>,
            0 /*dst_index*/,
            VectorMode::RC_custom,
            eps_bits)));
        transpose_dest_init<DST_ACCUM_MODE>(dfb_in);
        transpose_dest<DST_ACCUM_MODE>(0);  // rstd: row 0 -> column 0
        transpose_dest<DST_ACCUM_MODE>(1);  // shift: equal rows -> equal columns
        tile_regs_commit();

        ex2pe.reserve_back(1);
        shift.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, dfb_ex2pe);
        pack_target(dfb_shift);
        pack_tile(1, dfb_shift);
        tile_regs_release();
        ex2pe.push_back(1);
        shift.push_back(1);

        // ------------------------------------------------------------------ pass A: y = x * rstd - shift
        // x unpacks to SrcA; rstd, shift (and beta's tiles when they are added here) share one format and
        // unpack to SrcB, the dest-reuse ops moving DST to SrcA: no format change inside the pass.
        reconfig_data_format(dfb_in, dfb_ex2pe);
        if constexpr (do_gamma) {
            pack_target(dfb_xmm);
        } else {
            pack_target(dfb_out);
        }
        for (uint32_t c = 0; c < Wt; c += tail) {
            in.wait_front(static_cast<uint16_t>(tail));  // one chunk: the resident tail, then each reloaded batch
            for (uint32_t b = 0; b < tail; b += blk) {
                tile_regs_acquire();
                mul_bcast_cols_init(dfb_in, dfb_ex2pe);
                if (c == 0 && b == 0) {
                    // rstd and shift are still on their way from the packer: the pass's setup is done first.
                    ex2pe.wait_front(1);
                    shift.wait_front(1);
                }
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_cols(dfb_in, dfb_ex2pe, b + i /*itile0*/, 0 /*itile1*/, i);
                }
                sub_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift);
                for (uint32_t i = 0; i < blk; ++i) {
                    sub_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_shift, 0 /*itile*/, i);
                }
                if constexpr (do_beta && !do_gamma) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_betat);
                    for (uint32_t i = 0; i < blk; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            dfb_betat, src_of(c + b + i) /*itile*/, i);
                    }
                }
                tile_regs_commit();
                if constexpr (do_gamma) {
                    pack_block(dfb_xmm, xmm, blk);
                } else {
                    pack_block(dfb_out, out, blk);
                }
            }
            in.pop_front(static_cast<uint16_t>(tail));
        }
        ex2pe.pop_front(1);
        shift.pop_front(1);

        // ------------------------------------------------------------------ pass B: out = y * gamma [+ beta]
        // y unpacks to SrcA; gamma and beta's tiles share one format and unpack to SrcB.
        if constexpr (do_gamma) {
            reconfig_data_format(dfb_xmm, dfb_gamma);
            pack_target(dfb_out);
            for (uint32_t p = 0; p < Wt; p += blk) {
                tile_regs_acquire();
                mul_bcast_rows_init(dfb_xmm, dfb_gamma);
                // Only this block of y is waited for: the packer may still be on pass A's later blocks.
                xmm.wait_front(static_cast<uint16_t>(blk));
                gamma.wait_front(static_cast<uint16_t>(blk));
                for (uint32_t i = 0; i < blk; ++i) {
                    mul_tiles_bcast_rows(dfb_xmm, dfb_gamma, i /*itile0*/, i /*itile1*/, i);
                }
                gamma.pop_front(static_cast<uint16_t>(blk));
                xmm.pop_front(static_cast<uint16_t>(blk));
                if constexpr (do_beta) {
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_betat);
                    for (uint32_t i = 0; i < blk; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            dfb_betat, src_of(p + i) /*itile*/, i);
                    }
                }
                tile_regs_commit();
                pack_block(dfb_out, out, blk);
            }
        }
    }
    if constexpr (do_beta) {
        betat.pop_front(static_cast<uint16_t>(Wt));
    }
}
