// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime KSPLIT (split KSPLIT+WMC+FUSED2): K across clusters, the partials to their owners.
//
// Cluster (m, k) holds M group m's sticks x K slice k's channels (the input's block shard, cb_band borrowed from it, an
// ALL ring the xfer hart pushes once) and K group k's weight slice W[K_k, all N] (cb_weight, ALL, filled by the wave,
// its slots block-major in pass order). NEO t takes the cluster's row-pairs q = u C + t (U of them). Its work is
// g_k PASSES, pass j over the output's N block b_j = (k + 1 + j) mod g_k: for each of its row-pairs DEST is filled
// once, 2 x N_blk accumulators over the K slice (the op's one-entry fused two-tile-row unit: window tiles UNPACR_TILIZE
// straight from the shard at row pitch K_s tiles, the snake with walks A and B in turn). Passes j < g_k - 1 pack their
// partials (bfloat16) into cb_send, BLOCKED by the pass's 2 x N_blk tiles (block b from NEO b mod C: row-pair q of
// pass j is block j Q + q), which the xfer hart writes into the owner's cb_recv. The last pass is the cluster's own
// block k: the bias row broadcast into DEST first, the products, then the g_k - 1 partials of the other K groups
// added onto the accumulators by identity products (I in SrcB from cb_ident by the same fused unpack at a row pitch of
// one tile, the partial tile in SrcA: D += I x P, exact for bfloat16 operands), the ReLU by the packer, packed in
// place into the cluster's output shard (cb_out_tiles borrowed, BLOCKED by the same 2 x N_blk tiles: row-pair q's
// block is block q, NEO q mod C).
//
// RAW LLK as NEO_CHANNELS's kernel (the op's mb2:: helpers, copied: the op's compute kernel defines kernel_main): no
// API unpacks the matmul's in0 by UNPACR_TILIZE from a row-major ring at an arbitrary row, nor releases one source
// register a product (the helpers' matmul_tiles fetches both operands for every product, which is slower).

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

ALWI void out_relu(bool on) {
    PACK((_llk_stall_cfg_on_<p_stall::PACK>()));
    pack_relu_config(on ? ReluConfig::zero() : ReluConfig::none());
}

#ifdef TRISC_UNPACK
// NEO_CHANNELS's fused_tilize_unpack_init: in0 (rows_cb, row-major, entry_tiles tiles a row) -> SrcB by UNPACR_TILIZE,
// in1 (w_cb, tiles) -> SrcA.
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

// --- the op's mb2:: helpers of the one-entry fused unit (conv2d_compute.cpp, CONV2D_MB2_ONE), copied as NEO_CHANNELS's
// ---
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

namespace ks {
// The owner's adds: n_parts x blk identity products, D[a] += I x P_s[a]; SrcB (the identity) stays, SrcA is released
// after every product and both after the last.
template <uint32_t blk>
ALWI void math_adds(uint32_t n_parts) {
    for (uint32_t s = 0; s < n_parts; ++s) {
#pragma GCC unroll 8
        for (uint32_t a = 0; a < blk; ++a) {
            _set_dst_write_addr_by_rows_(a);
            ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if (s + 1 == n_parts && a + 1 == blk) {
                TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F);
            } else {
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
            }
        }
    }
}
}  // namespace ks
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

namespace ks {
// The owner's adds, unpack side: the identity once into SrcB, then each partial tile into SrcA.
template <uint32_t blk>
ALWI void unpack_adds(
    const ckernel::TensorShape& shape,
    uint32_t ident_idx,
    uint8_t bfd_b,
    uint32_t p0,
    uint32_t part_stride,
    uint32_t n_parts,
    uint32_t s_rt,
    uint8_t bfd_a) {
    mb2::load_window(shape, ident_idx, bfd_b);
    for (uint32_t s = 0; s < n_parts; ++s) {
#pragma GCC unroll 8
        for (uint32_t a = 0; a < blk; ++a) {
            mb2::load_weight(p0 + (s * part_stride + a) * s_rt, bfd_a);
        }
    }
}
}  // namespace ks
#endif

// The ring's current read position in L1 rows one tile wide (the fused unpack's index unit).
#if defined(TRISC_UNPACK)
ALWI uint32_t rows_front(uint32_t cb, const ckernel::TensorShape& shape) {
    const uint32_t id = get_operand_id(cb);
    const LocalDFBInterface& r = get_local_dfb_interface(id);
    const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[id], ckernel::trisc::FACE_C_DIM) >> 4;
    const uint32_t per_entry = r.entry_size / (face_row_16B * shape.num_faces_c_dim);
    return r.tc_slots[r.tc_idx].rd_entry_idx * per_entry;
}

ALWI uint32_t tiles_front(uint32_t cb) {
    const LocalDFBInterface& r = get_local_dfb_interface(get_operand_id(cb));
    return r.tc_slots[r.tc_idx].rd_entry_idx;
}
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t K_s = get_arg(args::k_tiles);          // the cluster's K slice, in tiles
    constexpr uint32_t N_t = get_arg(args::n_tiles);          // the output's channel tiles (the partials' width)
    constexpr uint32_t N_blk = get_arg(args::n_block_tiles);  // an owner's block: one pass of 2 x N_blk accumulators
    constexpr uint32_t G_k = get_arg(args::k_groups);
    static_assert(N_t == G_k * N_blk, "the output's channel tiles are the K groups' blocks");
    constexpr uint32_t blk = M_b * N_blk;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's 2 x N_blk accumulators must fit DEST");
    constexpr uint32_t U = get_arg(args::units_per_neo);
    constexpr uint32_t Q = U * C;      // the cluster's row-pairs (real or not)
    constexpr uint32_t T = K_s * N_t;  // the slice
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t R_all = (G_k - 1) * Q * blk;  // cb_recv: the other K groups' partials of every row-pair

    const uint32_t k_own = get_arg(args::ks_k);  // this cluster's K group, and its own N block
    const uint32_t S = get_arg(args::wmc_shares);
    const uint32_t neo = get_my_thread_id();
    [[maybe_unused]] uint32_t walk = 0;

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer send(dfb::cb_send);
    DataflowBuffer recv(dfb::cb_recv);
    DataflowBuffer ident(dfb::cb_ident);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();
    [[maybe_unused]] const uint32_t s_rt = recv.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight, dfb::cb_send);

    band.wait_front(band_entries);  // the input's shard, once (every NEO: ALL)
#ifdef CONV2D_HAS_BIAS
    bias.wait_front(N_t);
#endif
    pack_reconfig_data_format(dfb::cb_send);
    pack_init(dfb::cb_send);
    uint32_t q_sh = 0, landed = 0;  // the wave's shares waited for
    for (uint32_t j = 0; j < G_k; ++j) {
        const bool own = j + 1 == G_k;  // the last pass: this cluster's own block
        if (own) {
            pack_reconfig_data_format(dfb::cb_out_tiles);
            pack_init(dfb::cb_out_tiles);
            if constexpr (activation == ACT_RELU) {
                out_relu(true);  // the packer's ReLU on the output only (the partials are packed before it)
            }
        }
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t q = u * C + neo;  // the cluster's row-pair
            if (own) {
                out.reserve_back(blk);
            } else {
                send.reserve_back(blk);
            }
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            if (own) {
                // The bias row of the own block broadcast down every accumulator: an exact copy the products add onto.
                unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
                for (uint32_t i = 0; i < M_b; ++i) {
                    for (uint32_t d = 0; d < N_blk; ++d) {
                        unary_bcast<BroadcastType::ROW>(dfb::cb_bias, k_own * N_blk + d, i * N_blk + d);
                    }
                }
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight);
            UNPACK((fused_tilize_unpack_init<K_s>(dfb::cb_band, dfb::cb_weight, N_blk)));
            MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_band, dfb::cb_weight, 1, 1)));
            MATH((mb2::math_init(dfb::cb_band, dfb::cb_weight)));
#if defined(TRISC_UNPACK)
            const ckernel::TensorShape pass_shape = get_operand_tensor_shape(get_operand_id(dfb::cb_band));
            constexpr uint8_t pass_bfd_b = ckernel::trisc::BFD_ID_UNP1;
            constexpr uint8_t pass_bfd_a = ckernel::trisc::BFD_ID_UNP0;
            const uint32_t front = rows_front(dfb::cb_band, pass_shape);
            const uint32_t pass_win0 = front + (q * M_b) * 32 * K_s;
            const uint32_t pass_win1 = front + (q * M_b + 1) * 32 * K_s;
            const uint32_t pass_w0 = tiles_front(dfb::cb_weight) + (j * K_s * N_blk) * s_wt;
#endif
            // The other K groups' partials of this row-pair (blocks (s, q), s = 0 .. G_k - 2, of cb_recv) added onto
            // the accumulators at the end of the own pass. (Not before the products that wait for the wave's last
            // share: the partials land after that share, so adding them first would hold the products back.)
            bool added = !(own && G_k > 1);
            auto adds = [&]() __attribute__((always_inline)) {
                recv.wait_front(((G_k - 2) * Q + q + 1) * blk);
                ident.wait_front(1);
#if defined(TRISC_UNPACK)
                fused_tilize_unpack_init<1>(dfb::cb_ident, dfb::cb_recv, N_blk);
                const ckernel::TensorShape id_shape = get_operand_tensor_shape(get_operand_id(dfb::cb_ident));
                constexpr uint8_t id_bfd_b = ckernel::trisc::BFD_ID_UNP1;
                constexpr uint8_t rv_bfd_a = ckernel::trisc::BFD_ID_UNP0;
                ks::unpack_adds<blk>(
                    id_shape,
                    rows_front(dfb::cb_ident, id_shape),
                    id_bfd_b,
                    tiles_front(dfb::cb_recv) + q * blk * s_rt,
                    Q * blk,
                    G_k - 1,
                    s_rt,
                    rv_bfd_a);
#endif
#if defined(TRISC_MATH)
                ks::math_adds<blk>(G_k - 1);
#endif
                added = true;
            };
            for (uint32_t kk = 0; kk < K_s; ++kk) {
                if (u == 0) {  // the pass's first row-pair follows the wave: the share holding its K tile kk
                    const uint32_t need = (j * K_s + kk + 1) * N_blk;
                    if (need > landed) {
                        while ((q_sh + 1) * T / S < need) {
                            ++q_sh;
                        }
                        landed = (q_sh + 1) * T / S;
                        weight.wait_front(landed);
                    }
                }
#if defined(TRISC_UNPACK)
                mb2::unpack_k<N_blk>(
                    walk,
                    pass_shape,
                    pass_win0 + kk,
                    pass_win1 + kk,
                    pass_w0 + kk * N_blk * s_wt,
                    s_wt,
                    pass_bfd_b,
                    pass_bfd_a);
                walk ^= 1;
#endif
#if defined(TRISC_MATH)
                mb2::math_k<N_blk>(walk);
                walk ^= 1;
#endif
            }
            if (!added) {
                adds();
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t a = 0; a < blk; ++a) {
                pack_tile<true>(a, own ? dfb::cb_out_tiles : dfb::cb_send, a);
            }
            tile_regs_release();
            if (own) {
                out.push_back(blk);
            } else {
                send.push_back(blk);
            }
        }
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    bias.pop_front(N_t);
#endif
    band.pop_front(band_entries);
    ident.pop_front(1);
    recv.pop_front(R_all);
}
