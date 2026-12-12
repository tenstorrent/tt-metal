// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime PLANES (split PLANES+WMC+FUSED2): every window tile unpacked in place from tap planes the host laid
// out in this cluster's L1.
//
// The input came from the host, and the op uploaded it as TAP PLANES (planes_upload): for row class r = a mod s_h
// of the window's rows (r < min(kH, s_h)) and window column b, plane (r, b) holds
//     X[i', j] = in[i' s_h - pt + r, j s_w - pl + b d_w]     (zero outside the image), i' < H_out + Q_r, j < W_out,
// Q_r = (kH - 1 - r) / s_h. Tap (a, b) of output position p = i W_out + j reads in[i s_h - pt + a, j s_w - pl + b d_w]
// = X_(a mod s_h, b)[i + a / s_h, j]: stick p + (a / s_h) W_out of its plane. So the 32 positions of an output tile-row
// (row-major over H_out x W_out, crossing image-row ends freely) are 32 CONSECUTIVE sticks of the plane: window tile
// (tile-row, a, b, c) is UNPACR_TILIZE straight from the plane at that stick, tile column c, row pitch one stick. No
// gather, no band staged, no padded output grid, no zero written, no mask.
//
// The cluster (M group m, N group n) holds, in ONE L1 shard of the uploaded tensor (cb_band borrowed from it: an ALL
// ring the writer hart pushes once; the shard may be longer than the ring, whose base alone is used: the unpacker's
// source offset spans 2^20 face rows), for every plane the sticks of its own G = 64 Q output positions and the Q_r
// plane rows its taps reach past them: plane (r, b) is L_r = G + Q_r W_out sticks, the planes back to back in (r, b)
// order. The weight slice W[all K, N group n's N_b channel tiles] is cb_weight (ALL, K-major: entry k N_b + j), filled
// by the op's wave (conv2d_weight_reader.cpp).
//
// NEO t takes the cluster's row-pairs q = u C + t (U of them); a row-pair past the cluster's real ones (pl_rows) is
// neither computed nor stored (its block is pushed unwritten). A unit is two output tile-rows x N_b channel tiles x the
// whole K, in N_b / N_sub passes of 2 x N_sub accumulators in DEST: the op's one-entry fused two-tile-row unit
// (conv2d_compute.cpp, CONV2D_MB2_ONE; its helpers copied below as PADGRID's and KSPLIT's kernels copy them), the
// snake with walks A and B in turn, unit 0's first pass k-outer as the wave's shares land (one wait a share), the bias
// row broadcast into DEST first, the ReLU by the packer. A pass's 2 x N_sub tiles are one block of cb_out_tiles
// (BLOCKED: block (u num_sub + s) C + t), which the writer stores to DRAM (conv2d_planes_writer.cpp).
//
// RAW LLK, NOT the helpers (bypassed: compute_kernel_lib::tilize + matmul_tiles), as the op's fused unit: no API
// unpacks the matmul's in0 by UNPACR_TILIZE from a row-major buffer at an arbitrary row offset, nor releases one source
// register a product (matmul_tiles fetches both operands for every product, which is slower than the snake).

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
// by UNPACR_TILIZE, in1 (w_cb, tiles) -> SrcA. Here rows_cb is the plane shard and entry_tiles = C_in_t: the row pitch
// is one stick (C_in / 16 faces).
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
    unpk_cfg.f.stride_offset_0 = entry_tiles * rows_shape.num_faces_c_dim;  // one stick of a plane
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

// The stick of tap (a, b)'s first row in the cluster's plane shard, for the shard's first output position: the planes
// before plane (a mod s_h, b), then the tap's a / s_h plane rows (see the head comment and the host's plane_classes).
constexpr uint32_t tap_stick(
    uint32_t a,
    uint32_t b,
    uint32_t kernel_h,
    uint32_t kernel_w,
    uint32_t stride_h,
    uint32_t w_out,
    uint32_t group_sticks) {
    const uint32_t r = a % stride_h;
    uint32_t base = 0;
    for (uint32_t rr = 0; rr < r; ++rr) {
        base += kernel_w * (group_sticks + ((kernel_h - 1 - rr) / stride_h) * w_out);
    }
    return base + b * (group_sticks + ((kernel_h - 1 - r) / stride_h) * w_out) + (a / stride_h) * w_out;
}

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
    constexpr uint32_t stride_h = get_arg(args::stride_h);
    constexpr uint32_t w_out = get_arg(args::out_w);
    constexpr uint32_t U = get_arg(args::units_per_neo);            // row-pairs a NEO
    constexpr uint32_t group_sticks = U * C * M_b * 32;             // G: the cluster's output positions
    constexpr uint32_t band_entries = get_arg(args::band_entries);  // cb_band: the ring over the shard's head
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t blk = M_b * N_sub;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's 2 x N_sub accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t T = K_t * N_b;

    const uint32_t rows = get_arg(args::pl_rows);  // the cluster's real row-pairs (0: a pad)
#ifndef CONV2D_PLANES_ROWWAIT
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares
#endif
    const uint32_t neo = get_my_thread_id();
    [[maybe_unused]] uint32_t walk = 0;

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight, dfb::cb_out_tiles);

    band.wait_front(band_entries);  // the plane shard, once (every NEO: ALL)
#ifndef CONV2D_PLANES_ROWWAIT
    uint32_t q_sh = 0, landed = 0;  // the wave's shares waited for
#endif
    bool bias_seen = false, slice_seen = false;
    for (uint32_t u = 0; u < U; ++u) {
        const uint32_t q = u * C + neo;  // the cluster's row-pair
        const bool real = q < rows;
        if (real) {
            pack_reconfig_data_format(dfb::cb_out_tiles);
            pack_init(dfb::cb_out_tiles);
        }
#ifdef CONV2D_HAS_BIAS
        if (real && !bias_seen) {
            bias.wait_front(N_b);
            bias_seen = true;
        }
#endif
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = s * N_sub;
            if (real) {
                out.reserve_back(blk);  // the pass's block of cb_out_tiles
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
                    const uint32_t front = r.tc_slots[r.tc_idx].rd_entry_idx * per_entry;  // the shard's stick 0
                    const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
                    // the unit's two tile-rows: 32 sticks each from the row-pair's first position, in L1 rows one tile
                    // wide (C_in_t a stick)
                    pass_win0 = front + (q * M_b) * 32 * C_in_t;
                    pass_win1 = front + (q * M_b + 1) * 32 * C_in_t;
                    pass_w0 = w.tc_slots[w.tc_idx].rd_entry_idx + col0 * s_wt;
                }
#endif
                uint32_t k = 0;
                for (uint32_t a = 0; a < kernel_h; ++a) {
                    for (uint32_t b = 0; b < kernel_w; ++b) {
                        // tap (a, b): its 32 rows start tap_stick sticks after the tile-row's base
                        [[maybe_unused]] const uint32_t tap_rows =
                            tap_stick(a, b, kernel_h, kernel_w, stride_h, w_out, group_sticks) * C_in_t;
                        for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef CONV2D_PLANES_ROWWAIT
#if defined(TRISC_UNPACK)
                            // The head-first wave's plans (the weight reader's CONV2D_WMC_HEAD): the NEO's first pass
                            // follows the wave K tile-row by K tile-row, whatever its shares are: tile-row k's N_b
                            // weight tiles are waited for on the Tensix side (the unpacker's next instructions are held
                            // until the ring holds them; this thread reads nothing of the ring itself, so it does not
                            // block: PADGRID's wait, conv2d_padgrid_compute.cpp, CONV2D_PADGRID_ROWWAIT).
                            if (!slice_seen) {
                                const LocalDFBInterface& wi = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
                                TT_WAIT_TILES(
                                    ckernel::p_stall::STALL_UNPACK,
                                    (k + 1) * N_b,
                                    dfb::get_counter_id(wi.tc_slots[wi.tc_idx].packed_tile_counter));
                            }
#endif
#else
                            if ((k + 1) * N_b > landed) {  // the NEO's first pass: the share holding weight tile-row k
                                while ((q_sh + 1) * T / S < (k + 1) * N_b) {
                                    ++q_sh;
                                }
                                landed = (q_sh + 1) * T / S;
                                weight.wait_front(landed);
                            }
#endif
#if defined(TRISC_UNPACK)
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
#endif
#if defined(TRISC_MATH)
                            mb2::math_k<N_sub>(walk);
                            walk ^= 1;
#endif
                        }
                    }
                }
                slice_seen = true;  // the whole slice has landed: every later pass runs on it
                tile_regs_commit();
                if constexpr (activation == ACT_RELU) {
                    out_relu(true);
                }
                tile_regs_wait();
                for (uint32_t i = 0; i < M_b; ++i) {
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_sub + d);
                    }
                }
                tile_regs_release();
            }
            // (a row-pair slot past the cluster's last: its block is pushed unwritten, without the packer's wait for
            // free space: the ring holds every block of the cluster, and a wait with no pack behind it is one the push
            // could pass)
            out.push_back(blk);
        }
    }
    // A NEO without a real row-pair (a pad's, a slot past the call's last row-pair) still frees what it holds.
    if (!slice_seen) {
        weight.wait_front(T);
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    if (!bias_seen) {
        bias.wait_front(N_b);
    }
    bias.pop_front(N_b);
#endif
    band.pop_front(band_entries);
}
