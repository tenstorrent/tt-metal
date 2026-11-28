// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Isolated bench of indexer_fused's A-cell FIN combine (a_kfin) + key LayerNorm (a_ln), one core.
// VARIANT 0 = the op's current sequence (copied). Others: see bench.py VARIANTS.
//
// Raw LLK (VARIANT 2, 3): the affine tail (* rstd [col], * gamma [row], + beta [row]) runs as FPU dest-reuse ops
// with a broadcast srcB on tiles already in DEST. Bypassed helper: ckl::DestReuseBinary / eltwise_chain, which has
// no broadcast form for the CB operand (the LLK supports ROW / COL srcB broadcast with DEST_TO_SRCA), so the helper
// path needs one CB round trip (fp32 pack + unpack) per broadcast op.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"

#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/matmul.h"
#include "key_ln_sfpu.hpp"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// out = (in0 + in1) + in2 in one SFPU pass over a 32x32 fp32 tile (same association as two chained binary adds).
template <int ITERATIONS>
inline void calculate_add3(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_in2,
    const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const std::uint32_t off_in2 = dst_index_in2 * dst_tile_size_sfpi;
    const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat a0 = sfpi::dst_reg[off_in0];
        sfpi::vFloat a1 = sfpi::dst_reg[off_in1];
        sfpi::vFloat b0 = sfpi::dst_reg[off_in0 + 1];
        sfpi::vFloat b1 = sfpi::dst_reg[off_in1 + 1];
        sfpi::vFloat a2 = sfpi::dst_reg[off_in2];
        sfpi::vFloat b2 = sfpi::dst_reg[off_in2 + 1];
        sfpi::vFloat a = a0 + a1;
        sfpi::vFloat b = b0 + b1;
        sfpi::dst_reg[off_out] = a + a2;
        sfpi::dst_reg[off_out + 1] = b + b2;
        sfpi::dst_reg += 2;
    }
}
}  // namespace ckernel::sfpu
#endif

#ifdef LN_PHASES
#define PH(name) DeviceZoneScopedN(name)
#else
#define PH(name)
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_gamma = 8;
constexpr uint32_t cb_beta = 9;
constexpr uint32_t cb_reduce_scaler = 10;
constexpr uint32_t cb_land_k_fwd = 11;
constexpr uint32_t cb_land_k_bwd = 12;
constexpr uint32_t cb_k_partial = 15;
constexpr uint32_t cb_k_sum = 18;
constexpr uint32_t cb_k_cent = 19;
constexpr uint32_t cb_ln_stat = 20;
constexpr uint32_t cb_k_cache = 21;
constexpr uint32_t cb_k_sq = 22;
constexpr uint32_t cb_ident = 23;

constexpr uint32_t R = get_compile_time_arg_val(0);
constexpr uint32_t ITERS = get_compile_time_arg_val(1);
constexpr uint32_t eps_bits = get_compile_time_arg_val(2);
constexpr uint32_t VARIANT = get_compile_time_arg_val(3);
constexpr uint32_t FIN_MODE = get_compile_time_arg_val(4);
constexpr bool FIN_ONLY = get_compile_time_arg_val(5) != 0;

using ckl::Dst;
using ckl::InputTileMapping;
using ckl::PopPolicy;
using ckl::PushPolicy;
using ckl::ReservePolicy;
using ckl::WaitPolicy;

template <uint32_t cb>
constexpr auto resident() {
    return ckl::input(
        cb,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Offset);
}

template <uint32_t cb_out>
constexpr auto entry_out() {
    return ckl::output(cb_out, ReservePolicy::Upfront, PushPolicy::AtEnd);
}

template <uint32_t cb_src, uint32_t cb_land_a, uint32_t cb_land_b, uint32_t cb_out, uint32_t blk = 1>
ALWI void add2_entry(
    DataflowBuffer& src, DataflowBuffer& la, DataflowBuffer& lb, DataflowBuffer& out, uint32_t base, uint32_t n) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n).block_size(blk),
        ckl::CopyTile<resident<cb_src>(), Dst::D0>{src, base},
        ckl::CopyTile<resident<cb_land_a>(), Dst::D1>{la, base},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::CopyTile<resident<cb_land_b>(), Dst::D1>{lb, base},
        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
        ckl::PackTile<entry_out<cb_out>()>{out});
}

// partial (unpacked to DEST in fp32) += fwd + bwd on the FPU (bf16 arrivals are exact in SrcA / SrcB; the fp32
// partial never passes through a source register), one DEST window per row.
template <uint32_t cb_out>
ALWI void fin_fpu(DataflowBuffer& out, uint32_t i) {
    out.reserve_back(4);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_k_partial);
    copy_init(cb_k_partial);
    for (uint32_t j = 0; j < 4; ++j) {
        copy_tile(cb_k_partial, i * 4 + j, j);
    }
    reconfig_data_format(cb_land_k_fwd, cb_land_k_bwd);
    add_init(cb_land_k_fwd, cb_land_k_bwd, true);
    for (uint32_t j = 0; j < 4; ++j) {
        add_tiles(cb_land_k_fwd, cb_land_k_bwd, i * 4 + j, i * 4 + j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    for (uint32_t j = 0; j < 4; ++j) {
        pack_tile(j, cb_out);
    }
    tile_regs_release();
    out.push_back(4);
}

// fwd + bwd on the FPU into DEST (bf16 operands, fresh DEST), the fp32 partial unpacked to DEST, then one SFPU add:
// two DEST windows of 2 tiles per row (fp32 half DEST holds 4 tiles).
template <uint32_t cb_out>
ALWI void fin_fpu_sfpu(DataflowBuffer& out, uint32_t i) {
    out.reserve_back(4);
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t t = i * 4 + h * 2;
        tile_regs_acquire();
        reconfig_data_format(cb_land_k_fwd, cb_land_k_bwd);
        add_init(cb_land_k_fwd, cb_land_k_bwd, false);
        add_tiles(cb_land_k_fwd, cb_land_k_bwd, t, t, 0);
        add_tiles(cb_land_k_fwd, cb_land_k_bwd, t + 1, t + 1, 1);
        reconfig_data_format_srca(cb_k_partial);
        copy_init(cb_k_partial);
        copy_tile(cb_k_partial, t, 2);
        copy_tile(cb_k_partial, t + 1, 3);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
    }
    out.push_back(4);
}

// partial + fwd + bwd, all three in DEST, one 3-input SFPU add per tile (bit-identical to the chained adds).
template <uint32_t cb_out>
ALWI void fin_add3(DataflowBuffer& out, uint32_t i) {
    out.reserve_back(4);
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t t = i * 4 + j;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_k_partial);
        copy_init(cb_k_partial);
        copy_tile(cb_k_partial, t, 0);
        reconfig_data_format_srca(cb_land_k_fwd);
        copy_init(cb_land_k_fwd);
        copy_tile(cb_land_k_fwd, t, 1);
        copy_tile(cb_land_k_bwd, t, 2);
        addcmul_tile_init();
        MATH((SFPU_TERNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_add3, (32), 0, 1, 2, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    out.push_back(4);
}

// FPU op with one operand already in DEST (moved to SrcA) and the CB operand broadcast in SrcB.
template <EltwiseBinaryType op, BroadcastType bt>
ALWI void reuse_bcast_init(uint32_t cb) {
    UNPACK((llk_unpack_A_init<bt, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, cb)));
    MATH((llk_math_eltwise_binary_init<op, bt, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, cb, 0)));
}

template <EltwiseBinaryType op, BroadcastType bt>
ALWI void reuse_bcast_tile(uint32_t cb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<bt, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, itile)));
    MATH((llk_math_eltwise_binary<
          op,
          bt,
          DST_ACCUM_MODE,
          (op == EltwiseBinaryType::ELWMUL) ? MATH_FIDELITY : MathFidelity::LoFi,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, cb, idst, true)));
}

// rows x 4 tiles of DEST-resident a: a * rstd[col] (rstd already applied when rstd_cb_base == UINT32_MAX) * gamma[row]
// + beta[row] -> cb_out, one DEST window per row.
template <bool recompute_centered>
ALWI void affine_tail(DataflowBuffer& out, uint32_t a_cb, uint32_t mean_base, uint32_t rstd_base, uint32_t cb_out) {
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        if constexpr (recompute_centered) {
            reconfig_data_format(cb_k_sum, cb_ln_stat);
            sub_bcast_cols_init(cb_k_sum, cb_ln_stat);
            for (uint32_t j = 0; j < 4; ++j) {
                sub_tiles_bcast_cols(cb_k_sum, cb_ln_stat, i * 4 + j, mean_base + i, j);
            }
            reuse_bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_ln_stat);
            for (uint32_t j = 0; j < 4; ++j) {
                reuse_bcast_tile<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_ln_stat, rstd_base + i, j);
            }
        } else {
            reconfig_data_format(a_cb, cb_ln_stat);
            mul_bcast_cols_init(a_cb, cb_ln_stat);
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles_bcast_cols(a_cb, cb_ln_stat, i * 4 + j, rstd_base + i, j);
            }
        }
        reconfig_data_format_srcb(cb_ln_stat, cb_gamma);
        reuse_bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW>(cb_gamma);
        for (uint32_t j = 0; j < 4; ++j) {
            reuse_bcast_tile<EltwiseBinaryType::ELWMUL, BroadcastType::ROW>(cb_gamma, j, j);
        }
        reuse_bcast_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(cb_beta);
        for (uint32_t j = 0; j < 4; ++j) {
            reuse_bcast_tile<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(cb_beta, j, j);
        }
        tile_regs_commit();
        out.reserve_back(4);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        out.push_back(4);
    }
}

// partial -> cb_out window (fp32 copy), then each arrival packer-accumulated (the op's current FIN). With
// LAST_IN_DEST the bwd arrival is left for the LN window (accumulated in DEST there).
template <uint32_t cb_out, bool LAST_IN_DEST>
ALWI void fin_acc(DataflowBuffer& kpart, DataflowBuffer& lkf, DataflowBuffer& lkb, DataflowBuffer& out) {
    out.reserve_back(4 * R);
    for (uint32_t i = 0; i < R; ++i) {
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(4),
            ckl::CopyTile<resident<cb_k_partial>(), Dst::D0>{kpart, i * 4},
            ckl::PackTile<ckl::output(
                cb_out,
                ReservePolicy::None,
                PushPolicy::None,
                ckl::DataFormatReconfig::Enabled,
                ckl::TileAddressing::Offset)>{out, i * 4});
    }
    for (uint32_t pass = 0; pass < (LAST_IN_DEST ? 1u : 2u); ++pass) {
        for (uint32_t i = 0; i < R; ++i) {
            auto acc = [&](auto& land, auto cbl) {
                constexpr uint32_t cb_land = decltype(cbl)::value;
                ckl::eltwise_chain(
                    ckl::IterationShape::tiles(4),
                    ckl::CopyTile<resident<cb_land>(), Dst::D0>{land, i * 4},
                    ckl::PackTile<ckl::output(
                        cb_out,
                        ReservePolicy::None,
                        PushPolicy::None,
                        ckl::DataFormatReconfig::Enabled,
                        ckl::TileAddressing::Strided,
                        ckl::DestAccumulation::Disabled,
                        ckl::L1Accumulation::AddToExisting)>{out, ckl::StridedTileRange{i * 4, 4}});
            };
            if (pass == 0) {
                acc(lkf, std::integral_constant<uint32_t, cb_land_k_fwd>{});
            } else {
                acc(lkb, std::integral_constant<uint32_t, cb_land_k_bwd>{});
            }
        }
    }
    out.push_back(4 * R);
}

// One DEST window per row: x (fp32, unpack-to-dest) [+ bwd arrival accumulated in DEST by an identity matmul]
// -> SFPU mean / rstd / normalize in place -> FPU * gamma, + beta (row-broadcast srcB, DEST moved to srcA) -> pack.
// Raw LLK: bypasses ckl::reduce / ckl::sub / ckl::square / ckl::mul / ckl::add (seven CB round trips of 4 fp32
// tiles); the dest-reuse broadcast form has no helper (DestReuseBinary takes no broadcast CB operand).
// DEST[0..3] += I @ land[i*4 .. i*4+3]: a bf16 arrival accumulated into the fp32 row in DEST by the FPU (matmul
// accumulation is fp32; the arrival sits in SrcA, the identity in SrcB).
template <uint32_t cb_land>
ALWI void acc_arrival_dest(uint32_t i, uint32_t cb_restore) {
    reconfig_data_format(cb_land, cb_ident);
#ifdef LN_MM_BLOCK
    matmul_block_init<true>(cb_ident, cb_land, 0, 4, 1, 1);
    matmul_block<true>(cb_ident, cb_land, 0, i * 4, 0, 0, 4, 1, 1);
#else
    matmul_init(cb_ident, cb_land);
    for (uint32_t j = 0; j < 4; ++j) {
        matmul_tiles(cb_ident, cb_land, 0, i * 4 + j, j);
    }
#endif
    reconfig_data_format_srca(cb_restore);
}

// Row i of the fp32 k sum into DEST[0..3]: SRC_MODE 0 = cb_k_sum (complete sum), 1 = cb_k_sum (seed + fwd) + bwd
// in DEST, 2 = cb_k_partial + fwd + bwd in DEST.
template <uint32_t SRC_MODE>
ALWI void ksum_to_dest(uint32_t i) {
    constexpr uint32_t cb_src = SRC_MODE == 2 ? cb_k_partial : cb_k_sum;
    reconfig_data_format_srca(cb_src);
    copy_init(cb_src);
    for (uint32_t j = 0; j < 4; ++j) {
        copy_tile(cb_src, i * 4 + j, j);
    }
    if constexpr (SRC_MODE == 2) {
        acc_arrival_dest<cb_land_k_fwd>(i, cb_src);
    }
    if constexpr (SRC_MODE >= 1) {
        acc_arrival_dest<cb_land_k_bwd>(i, cb_src);
    }
}

// One DEST window per row: x (fp32) -> SFPU mean / rstd / normalize in place -> FPU * gamma, + beta (row-broadcast
// srcB, DEST moved to srcA) -> pack.
// Raw LLK: bypasses ckl::reduce / ckl::sub / ckl::square / ckl::mul / ckl::add (seven CB round trips of 4 fp32
// tiles); the dest-reuse broadcast form has no helper (DestReuseBinary takes no broadcast CB operand).
template <int SFPU_MODE, int SFPU_G, uint32_t SRC_MODE, uint32_t cb_out, bool FIN_ONLY_OUT = false>
ALWI void ln_sfpu_rows(DataflowBuffer& kout) {
    constexpr uint32_t cb_src = SRC_MODE == 2 ? cb_k_partial : cb_k_sum;
    if constexpr (SRC_MODE != 2) {
        cb_wait_front(cb_k_sum, 4 * R);
    }
    for (uint32_t i = 0; i < R; ++i) {
        tile_regs_acquire();
        {
            PH("w_in");
            ksum_to_dest<SRC_MODE>(i);
        }
        if constexpr (!FIN_ONLY_OUT) {
            {
                PH("w_sfpu");
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::calculate_key_ln<SFPU_MODE, SFPU_G, 2, eps_bits>, 0, VectorMode::RC_custom)));
            }
            PH("w_tail");
#ifndef LN_NO_TAIL
#ifdef LN_TAIL_SRCA_CENT
            reconfig_data_format(cb_k_cent, cb_gamma);
#else
            reconfig_data_format_srcb(cb_gamma);
#endif
            reuse_bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW>(cb_gamma);
            for (uint32_t j = 0; j < 4; ++j) {
                reuse_bcast_tile<EltwiseBinaryType::ELWMUL, BroadcastType::ROW>(cb_gamma, j, j);
            }
            reuse_bcast_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(cb_beta);
            for (uint32_t j = 0; j < 4; ++j) {
                reuse_bcast_tile<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(cb_beta, j, j);
            }
#endif
        }
        tile_regs_commit();
        PH("w_pack");
        kout.reserve_back(4);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        for (uint32_t j = 0; j < 4; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        kout.push_back(4);
    }
    if constexpr (SRC_MODE != 2) {
        cb_pop_front(cb_k_sum, 4 * R);
    }
}

template <uint32_t cb_out>
ALWI void layernorm(
    DataflowBuffer& ksum,
    DataflowBuffer& kcent,
    DataflowBuffer& ksq,
    DataflowBuffer& stat,
    DataflowBuffer& gamma,
    DataflowBuffer& beta,
    DataflowBuffer& scaler,
    DataflowBuffer& kout) {
    const auto grid = ckl::IterationShape::grid(R, 4);
    constexpr auto beta_in =
        ckl::input(cb_beta, ckl::BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row);
    auto eps_rsqrt = [](uint32_t dst) {
        binop_with_scalar_tile_init();
        add_unary_tile(dst, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(dst);
    };
    if constexpr (VARIANT == 0) {
        // ---- the op's current sequence (indexer_fused_compute.cpp a_ln) ----
        {
            PH("p_mean");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(R, 4));
        }
        {
            PH("p_sub");
            ckl::sub<
                ckl::input(cb_k_sum, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_cent)>(grid, ksum, stat, kcent);
        }
        {
            PH("p_sq");
            ckl::square<
                ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block),
                ckl::output(cb_k_sum)>(grid, kcent, ksum);
        }
        {
            PH("p_var");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitAndPopPerTile>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(R, 4));
        }
        {
            PH("p_rsqrt");
            ckl::eltwise_chain(
                ckl::IterationShape::tiles(R),
                ckl::CopyTile<ckl::input(cb_ln_stat)>{stat},
                ckl::AddUnary<Dst::D0>{eps_bits},
                ckl::Rsqrt<>{},
                ckl::PackTile<ckl::output(cb_ln_stat)>{stat});
        }
        {
            PH("p_mrstd");
            ckl::mul<
                ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_sum)>(grid, kcent, stat, ksum);
        }
        {
            PH("p_gamma");
            ckl::mul<
                ckl::input(cb_k_sum),
                ckl::input(
                    cb_gamma, ckl::BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row),
                ckl::output(cb_k_cent)>(grid, ksum, gamma, kcent);
        }
        {
            PH("p_beta");
            ckl::add<ckl::input(cb_k_cent), beta_in, ckl::output(cb_out)>(grid, kcent, beta, kout);
        }
    } else if constexpr (VARIANT == 1 || VARIANT == 2) {
        // helpers only (1) / + raw affine tail (2): centered and its square in one chain, eps + rsqrt fused into the
        // variance reduce.
        {
            PH("p_mean");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(R, 4));
        }
        {
            PH("p_subsq");
            ckl::eltwise_chain(
                grid,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Sub,
                    ckl::input(cb_k_sum, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                    ckl::BroadcastInputSpec(
                        ckl::input(cb_ln_stat, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                        ckl::BroadcastDim::Col),
                    Dst::D0>{ksum, stat},
                ckl::CopyDest<Dst::D0, Dst::D1, DataFormat::Float32>{},
                ckl::Square<Dst::D1>{},
                ckl::PackTile<ckl::output(cb_k_cent), Dst::D0>{kcent},
                ckl::PackTile<ckl::output(cb_k_sq), Dst::D1>{ksq});
        }
        {
            PH("p_var");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sq,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitAndPopPerTile>(
                ksq,
                scaler,
                stat,
                ckl::ReduceInputBlockShape::of(R, 4),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                eps_rsqrt);
        }
        if constexpr (VARIANT == 1) {
            {
                PH("p_mrstd");
                ckl::mul<
                    ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                    ckl::input(
                        cb_ln_stat,
                        ckl::BroadcastDim::Col,
                        WaitPolicy::Upfront,
                        PopPolicy::AtEnd,
                        InputTileMapping::Col),
                    ckl::output(cb_k_sum)>(grid, kcent, stat, ksum);
            }
            {
                PH("p_gamma");
                ckl::mul<
                    ckl::input(cb_k_sum),
                    ckl::input(
                        cb_gamma, ckl::BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row),
                    ckl::output(cb_k_cent)>(grid, ksum, gamma, kcent);
            }
            {
                PH("p_beta");
                ckl::add<ckl::input(cb_k_cent), beta_in, ckl::output(cb_out)>(grid, kcent, beta, kout);
            }
        } else {
            PH("p_affine");
            kcent.wait_front(4 * R);
            stat.wait_front(R);
            affine_tail<false>(kout, cb_k_cent, 0, 0, cb_out);
            kcent.pop_front(4 * R);
            stat.pop_front(R);
        }
    } else if constexpr (VARIANT == 4 || VARIANT == 5 || VARIANT == 7) {
        // the op's phases, eps + rsqrt fused into the variance reduce; 4, 7: on the column-0 faces only (0 and 2);
        // 7: RsqrtMode::Fast (no negative-input NaN check; var + eps > 0)
        constexpr VectorMode vm = VARIANT == 5 ? VectorMode::RC : VectorMode::C;
        constexpr RsqrtMode rm = VARIANT == 7 ? RsqrtMode::Fast : RsqrtMode::Default;
        auto eps_rsqrt_vm = [](uint32_t dst) {
            binop_with_scalar_tile_init();
            add_unary_tile(dst, eps_bits, vm);
            rsqrt_tile_init();
            rsqrt_tile<rm>(dst, vm);
        };
        {
            PH("p_mean");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(R, 4));
        }
        {
            PH("p_sub");
            ckl::sub<
                ckl::input(cb_k_sum, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_cent)>(grid, ksum, stat, kcent);
        }
        {
            PH("p_sq");
            ckl::square<
                ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block),
                ckl::output(cb_k_sum)>(grid, kcent, ksum);
        }
        {
            PH("p_var");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitAndPopPerTile>(
                ksum,
                scaler,
                stat,
                ckl::ReduceInputBlockShape::of(R, 4),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                eps_rsqrt_vm);
        }
        {
            PH("p_mrstd");
            ckl::mul<
                ckl::input(cb_k_cent, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_sum)>(grid, kcent, stat, ksum);
        }
        {
            PH("p_gamma");
            ckl::mul<
                ckl::input(cb_k_sum),
                ckl::input(
                    cb_gamma, ckl::BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row),
                ckl::output(cb_k_cent)>(grid, ksum, gamma, kcent);
        }
        {
            PH("p_beta");
            ckl::add<ckl::input(cb_k_cent), beta_in, ckl::output(cb_out)>(grid, kcent, beta, kout);
        }
    } else if constexpr (VARIANT == 6) {
        // five phases: mean | c = x - mean | c^2 and c*gamma in one window | var + eps + rsqrt (faces 0, 2) |
        // DEST seeded with beta (row bcast), += (c*gamma) * rstd (col bcast, FPU multiply-accumulate)
        auto eps_rsqrt_c = [](uint32_t dst) {
            binop_with_scalar_tile_init();
            add_unary_tile(dst, eps_bits, VectorMode::C);
            rsqrt_tile_init();
            rsqrt_tile(dst, VectorMode::C);
        };
        {
            PH("p_mean");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(R, 4));
        }
        {
            PH("p_sub");
            ckl::sub<
                ckl::input(cb_k_sum, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                ckl::input(
                    cb_ln_stat, ckl::BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Col),
                ckl::output(cb_k_cent)>(grid, ksum, stat, kcent);
        }
        {
            PH("p_sqcg");
            kcent.wait_front(4 * R);
            ckl::eltwise_chain(
                grid,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    ckl::input(cb_k_cent, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                    ckl::input(cb_k_cent, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                    Dst::D0>{kcent, kcent},
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Mul,
                    ckl::input(cb_k_cent, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                    ckl::BroadcastInputSpec(
                        ckl::input(cb_gamma, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row),
                        ckl::BroadcastDim::Row),
                    Dst::D1>{kcent, gamma},
                ckl::PackTile<ckl::output(cb_k_sum), Dst::D0>{ksum},
                ckl::PackTile<ckl::output(cb_k_sq), Dst::D1>{ksq});
            kcent.pop_front(4 * R);
        }
        {
            PH("p_var");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitAndPopPerTile>(
                ksum,
                scaler,
                stat,
                ckl::ReduceInputBlockShape::of(R, 4),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                eps_rsqrt_c);
        }
        {
            PH("p_fma");
            ksq.wait_front(4 * R);
            stat.wait_front(R);
            for (uint32_t i = 0; i < R; ++i) {
                tile_regs_acquire();
                reconfig_data_format_srcb(cb_beta);
                unary_bcast_init<BroadcastType::ROW>(cb_beta);
                for (uint32_t j = 0; j < 4; ++j) {
                    unary_bcast<BroadcastType::ROW>(cb_beta, j, j);
                }
                unary_bcast_uninit<BroadcastType::ROW>(cb_beta);
                reconfig_data_format(cb_k_sq, cb_ln_stat);
                mul_bcast_cols_init(cb_k_sq, cb_ln_stat, true);
                for (uint32_t j = 0; j < 4; ++j) {
                    mul_tiles_bcast_cols(cb_k_sq, cb_ln_stat, i * 4 + j, i, j);
                }
                tile_regs_commit();
                kout.reserve_back(4);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                for (uint32_t j = 0; j < 4; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
                kout.push_back(4);
            }
            ksq.pop_front(4 * R);
            stat.pop_front(R);
        }
    } else if constexpr (VARIANT >= 14 && VARIANT <= 15) {
        PH("p_sfpu");
        ln_sfpu_rows<VARIANT - 11, 1, FIN_MODE == 6 ? 1 : (FIN_MODE == 8 ? 2 : 0), cb_out>(kout);
    } else if constexpr (VARIANT >= 8 && VARIANT <= 13) {
        // 8 / 9 / 10: MODE 0 / 1 / 2, one group per iteration; 11 / 12 / 13: two groups per iteration
        PH("p_sfpu");
        ln_sfpu_rows<(VARIANT - 8) % 3, VARIANT >= 11 ? 2 : 1, FIN_MODE == 6 ? 1 : (FIN_MODE == 8 ? 2 : 0), cb_out>(
            kout);
    } else if constexpr (VARIANT == 3) {
        // squares only to L1 (into cb_k_cent); centered recomputed from cb_k_sum and the mean inside the affine window.
        {
            PH("p_mean");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_sum,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop>(ksum, scaler, stat, ckl::ReduceInputBlockShape::of(R, 4));
        }
        {
            PH("p_subsq");
            ckl::eltwise_chain(
                grid,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Sub,
                    ckl::input(cb_k_sum, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block),
                    ckl::BroadcastInputSpec(
                        ckl::input(cb_ln_stat, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col),
                        ckl::BroadcastDim::Col),
                    Dst::D0>{ksum, stat},
                ckl::Square<Dst::D0>{},
                ckl::PackTile<ckl::output(cb_k_cent), Dst::D0>{kcent});
        }
        {
            PH("p_var");
            ckl::reduce<
                PoolType::AVG,
                ReduceDim::REDUCE_ROW,
                cb_k_cent,
                cb_reduce_scaler,
                cb_ln_stat,
                ckl::ReduceInputPolicy::WaitAndPopPerTile>(
                kcent,
                scaler,
                stat,
                ckl::ReduceInputBlockShape::of(R, 4),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                eps_rsqrt);
        }
        {
            PH("p_affine");
            ksum.wait_front(4 * R);
            stat.wait_front(2 * R);
            affine_tail<true>(kout, cb_k_sum, 0, R, cb_out);
            ksum.pop_front(4 * R);
            stat.pop_front(2 * R);
        }
    }
}

void kernel_main() {
    DataflowBuffer kpart(cb_k_partial), lkf(cb_land_k_fwd), lkb(cb_land_k_bwd);
    DataflowBuffer ksum(cb_k_sum), kcent(cb_k_cent), stat(cb_ln_stat), kout(cb_k_cache), ksq(cb_k_sq);
    DataflowBuffer gamma(cb_gamma), beta(cb_beta), scaler(cb_reduce_scaler);

    // Sharded inputs are resident: publish them once.
    kpart.reserve_back(4 * R);
    kpart.push_back(4 * R);
    lkf.reserve_back(4 * R);
    lkf.push_back(4 * R);
    lkb.reserve_back(4 * R);
    lkb.push_back(4 * R);
    gamma.reserve_back(4);
    gamma.push_back(4);
    beta.reserve_back(4);
    beta.push_back(4);
    if constexpr (FIN_MODE >= 6) {
        cb_reserve_back(cb_ident, 1);
        cb_push_back(cb_ident, 1);
        cb_wait_front(cb_ident, 1);
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k_partial, cb_land_k_fwd, cb_k_sum);
    kpart.wait_front(4 * R);
    lkf.wait_front(4 * R);
    lkb.wait_front(4 * R);

    for (uint32_t it = 0; it < ITERS; ++it) {
        {
            DeviceZoneScopedN("FIN");
            constexpr uint32_t cb_fin = FIN_ONLY ? cb_k_cache : cb_k_sum;
            DataflowBuffer& fout = FIN_ONLY ? kout : ksum;
            if constexpr (FIN_MODE == 5 || FIN_MODE == 6) {
                fin_acc<cb_fin, FIN_MODE == 6>(kpart, lkf, lkb, fout);
            } else if constexpr (FIN_MODE == 7) {
                ln_sfpu_rows<0, 1, 2, cb_fin, true>(fout);
            }
            for (uint32_t i = 0; i < R && FIN_MODE < 5; ++i) {
                if constexpr (FIN_MODE == 0) {
                    add2_entry<cb_k_partial, cb_land_k_fwd, cb_land_k_bwd, cb_fin>(kpart, lkf, lkb, fout, i * 4, 4);
                } else if constexpr (FIN_MODE == 3) {
                    add2_entry<cb_k_partial, cb_land_k_fwd, cb_land_k_bwd, cb_fin, 2>(kpart, lkf, lkb, fout, i * 4, 4);
                } else if constexpr (FIN_MODE == 4) {
                    fin_add3<cb_fin>(fout, i);
                } else if constexpr (FIN_MODE == 1) {
                    fin_fpu<cb_fin>(fout, i);
                } else {
                    fin_fpu_sfpu<cb_fin>(fout, i);
                }
            }
        }
        if constexpr (!FIN_ONLY) {
            DeviceZoneScopedN("LN");
            layernorm<cb_k_cache>(ksum, kcent, ksq, stat, gamma, beta, scaler, kout);
        }
        if (it + 1 < ITERS) {
            kout.wait_front(4 * R);
            kout.pop_front(4 * R);
        }
    }
    kpart.pop_front(4 * R);
    lkf.pop_front(4 * R);
    lkb.pop_front(4 * R);
    cb_pop_front(cb_gamma, 4);
    cb_pop_front(cb_beta, 4);
    cb_pop_front(cb_reduce_scaler, 1);
}
