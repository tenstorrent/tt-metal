// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "hal/cfg/detail/state_bank.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_unpack.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib
{

// One face from L1 into the next SrcA/SrcB bank, advancing channel-0 Z by z_increment, handing the bank to math:
constexpr hal::unpack::Transfer unpack_face(const std::uint8_t z_increment)
{
    return {
        .increments = {.channel0 = {.z = z_increment}},
        .handoff    = hal::unpack::SrcHandoff::FlipAndSetDataValid,
    };
}

inline constexpr hal::Operation unpack_srca = hal::unpack::Unpacker0.operation().transfer<unpack_face(1)>();
inline constexpr hal::Operation unpack_srcb = hal::unpack::Unpacker1.operation().transfer<unpack_face(1)>();
// Z += 2 moves down a column of faces (transpose allows at most two face columns).
inline constexpr std::uint32_t unpack_srca_transpose = hal::unpack::Unpacker0.operation().transfer<unpack_face(2)>();

constexpr hal::unpack::Transfer unpack_tile()
{
    return {
        .increments = {.channel0 = {.z = 0}},
        .handoff    = hal::unpack::SrcHandoff::FlipAndSetDataValid,
    };
}

inline constexpr hal::Operation unpack_srca_full = hal::unpack::Unpacker0.operation().transfer<unpack_tile()>();
inline constexpr hal::Operation unpack_srcb_full = hal::unpack::Unpacker1.operation().transfer<unpack_tile()>();

// SrcA face (channel-0 Z) counter to 1, i.e. the top of the next column of faces.
inline constexpr std::uint32_t setadc_srca_z1 = adc::AddrCounter {.channel0 = {.z = 1}}.for_clients<adc::Client::Unpacker0>().operation();
// SrcB face counter back to 0.
inline constexpr std::uint32_t setadc_srcb_z0 = adc::AddrCounter {.channel0 = {.z = 0}}.for_clients<adc::Client::Unpacker1>().operation();

} // namespace hal_lib

/**
 * @brief Rows per face that unpacker B reads.
 *
 * ROW and SCALAR read B's own face rows: math uses only SrcB row 0, and a B shaped like A keeps both unpacks the
 * same length. NONE and COL read A's face rows, so B needs at least that many.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param tensor_shape_a: Tensor shape of source A
 * @param tensor_shape_b: Tensor shape of source B
 */
template <BroadcastType BType>
inline std::uint32_t _llk_unpack_AB_srcb_face_r_dim_(const ckernel::TensorShape tensor_shape_a, const ckernel::TensorShape tensor_shape_b)
{
    if constexpr (BType == BroadcastType::ROW || BType == BroadcastType::SCALAR)
    {
        return tensor_shape_b.face_r_dim;
    }
    else
    {
        LLK_ASSERT(tensor_shape_b.face_r_dim >= tensor_shape_a.face_r_dim, "SrcB faces must have at least as many rows as SrcA faces for NONE/COL");
        return tensor_shape_a.face_r_dim;
    }
}

/**
 * @brief Configure the MOP (Micro-Operation Program) for unpacking two source operands A and B
 *
 * B faces read per broadcast type:
 * - NONE: one per A face.
 * - COL: the first face of each row of B faces, once per row of A faces.
 * - ROW: B's first row of faces, for every row of A faces.
 * - SCALAR: B's first face, once per tile.
 *
 * @note With no broadcast and no inter-face transpose, a face shorter than MAX_FPU_ROWS rows zeroes the unpacker's
 * own SrcA and SrcB banks before each face, because the FPU reads at least MAX_FPU_ROWS rows per face.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param transpose_of_faces: Whether to transpose faces (reorder faces 0,2,1,3)
 * @param tensor_shape_a: Tensor shape of source A
 * @param tensor_shape_b: Tensor shape of source B
 */
template <BroadcastType BType = BroadcastType::NONE, bool is_fp32_dest_acc_en = false>
inline void _llk_unpack_AB_mop_config_(
    const bool transpose_of_faces,
    const ckernel::TensorShape tensor_shape_a,
    const ckernel::TensorShape tensor_shape_b,
    const bool within_face_16x16_transpose = false)
{
    const std::uint32_t num_faces_r_dim = tensor_shape_a.num_faces_r_dim;
    const std::uint32_t num_faces_c_dim = tensor_shape_a.num_faces_c_dim;
    // TODO: Remove this assert after testing >4 num_faces because there is no reason to limit this for non-broadcast versions
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_mop_config_", tensor_shape_a);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_mop_config_", tensor_shape_b);

    if (transpose_of_faces)
    {
        LLK_ASSERT(num_faces_r_dim == num_faces_c_dim, "num_faces_r_dim must be equal to num_faces_c_dim when transpose_of_faces is true");
        LLK_ASSERT(
            num_faces_c_dim == 1 || num_faces_c_dim == 2,
            "num_faces_c_dim has to be either 1 or 2 with transpose due to stride limitations in UNPACR instruction");
    }

    const std::uint32_t outerloop = transpose_of_faces ? num_faces_c_dim : num_faces_r_dim;
    const std::uint32_t innerloop = transpose_of_faces ? num_faces_r_dim : num_faces_c_dim;
    const std::uint32_t srca_op   = transpose_of_faces ? hal_lib::unpack_srca_transpose : hal_lib::unpack_srca;
    // With transpose, move SrcA to the top of the next column of faces.
    const std::uint32_t srca_next_column = transpose_of_faces ? hal_lib::setadc_srca_z1 : hal::nop::thread_operation();

    if constexpr (BType == BroadcastType::COL)
    {
        LLK_ASSERT(num_faces_c_dim >= num_faces_r_dim, "BroadcastType::COL does not support a 32x16 SrcA tile");
        LLK_ASSERT(tensor_shape_b.num_faces_r_dim >= num_faces_r_dim, "BroadcastType::COL needs a SrcB face for every row of SrcA faces");
        // After each row of A faces, move B to its next row of faces.
        // One SETADC: unpacker 1's Ch0.Z = num_faces_c_dim, the first face of B's next row.
        const std::uint32_t srcb_next_row = hal::counters::adc::AddrCounter {.channel0 = {.z = tensor_shape_b.num_faces_c_dim}}
                                                .for_clients<hal::counters::adc::Client::Unpacker1>()
                                                .operation();
        hal::mop::program(hal::mop::loop(outerloop, hal_lib::unpack_srcb, hal::mop::loop(innerloop, srca_op), srcb_next_row, srca_next_column));
    }
    else if constexpr (BType == BroadcastType::ROW)
    {
        LLK_ASSERT(num_faces_c_dim >= num_faces_r_dim, "BroadcastType::ROW does not support a 32x16 SrcA tile");
        LLK_ASSERT(tensor_shape_b.num_faces_c_dim >= num_faces_c_dim, "BroadcastType::ROW needs a SrcB face for every column of SrcA faces");
        // Re-read B's first row of faces for every row of A faces.
        hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, hal_lib::unpack_srcb, srca_op), hal_lib::setadc_srcb_z0, srca_next_column));
    }
    else if constexpr (BType == BroadcastType::SCALAR)
    {
        LLK_ASSERT(!transpose_of_faces, "SrcA transpose is not supported with scalar broadcast");
        hal::mop::program(hal::mop::loop(1 /*count*/, hal_lib::unpack_srcb, hal::mop::loop(tensor_shape_a.total_num_faces(), hal_lib::unpack_srca)));
    }
    else // BType == BroadcastType::NONE
    {
        constexpr bool use_full_tile = !is_fp32_dest_acc_en;
        LLK_ASSERT(tensor_shape_b.total_num_faces() >= tensor_shape_a.total_num_faces(), "SrcB needs a face for every SrcA face");

        if constexpr (!use_full_tile)
        {
            if (!transpose_of_faces && tensor_shape_a.face_r_dim < MAX_FPU_ROWS)
            {
                // The FPU reads at least MAX_FPU_ROWS rows per face. Zero the unpacker's own bank of both sources
                // before each face, so ELWADD and ELWSUB also see zeros in the rows past the face.
                static constexpr hal::Operation clear_srca =
                    hal::unpack::Unpacker0.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
                static constexpr hal::Operation clear_srcb =
                    hal::unpack::Unpacker1.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
                constexpr hal::replay::BufferRange replay_range {0 /*start*/, 4 /*count*/};
                hal::replay::record<replay_range>(
                    []
                    {
                        hal::run(clear_srca);
                        hal::run(hal_lib::unpack_srca);
                        hal::run(clear_srcb);
                        hal::run(hal_lib::unpack_srcb);
                    });
                hal::mop::program(hal::mop::loop(num_faces_r_dim, hal::mop::loop(num_faces_c_dim, hal::replay::get_operation<replay_range>())));
                return;
            }
            hal::mop::program(hal::mop::loop(outerloop, hal::mop::loop(innerloop, srca_op, hal_lib::unpack_srcb), srca_next_column));
            return;
        }
        else
        {
            const std::uint32_t face_r_dim_a = tensor_shape_a.face_r_dim;
            if (!transpose_of_faces && !within_face_16x16_transpose && (face_r_dim_a == FACE_R_DIM))
            {
                hal::mop::program(hal::mop::loop(1, hal::mop::loop(1, hal_lib::unpack_srca_full, hal_lib::unpack_srcb_full)));
                return;
            }
            if (transpose_of_faces)
            {
                if (num_faces_r_dim == 1 && num_faces_c_dim == 1)
                {
                    hal::mop::program(hal::mop::loop(1, hal::mop::loop(1, hal_lib::unpack_srca, hal_lib::unpack_srcb)));
                }
                else
                {
                    constexpr std::uint32_t replay_buf_len = 10;
                    load_replay_buf(
                        0,
                        replay_buf_len,
                        []
                        {
                            TTI_UNPACR(p_srcs::SrcA, 0b00010010, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_UNPACR(p_srcs::SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_UNPACR(p_srcs::SrcA, 0b0, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_UNPACR(p_srcs::SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_SETADCZW(p_setadc::UNP_A, 0, 2, 0, 1, 0b0101);
                            TTI_UNPACR(p_srcs::SrcA, 0b00010010, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_UNPACR(p_srcs::SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_UNPACR(p_srcs::SrcA, 0b0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_UNPACR(p_srcs::SrcB, 0b00010001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
                        });
                    ckernel_template tmp(1, 1, TT_OP_REPLAY(0, replay_buf_len, 0, 0));
                    tmp.program();
                }
                return;
            }
            const std::uint8_t num_faces = tensor_shape_a.total_num_faces();
            if (face_r_dim_a < FACE_R_DIM)
            {
                // Partial faces (< 16 rows) use per-face handoff matching detail::program_eltwise_binary_mop.
                const bool partial_face            = face_r_dim_a < MAX_FPU_ROWS;
                const std::uint32_t replay_buf_len = num_faces * (partial_face ? 4 : 2) + 2;
                load_replay_buf(
                    0,
                    replay_buf_len,
                    [num_faces, partial_face]
                    {
                        for (std::uint32_t f = 0; f < num_faces; ++f)
                        {
                            if (partial_face)
                            {
                                TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, p_unpacr_nop::CLR_SRC_0, p_unpacr_nop::CLR_SRC);
                            }
                            TTI_UNPACR(p_srcs::SrcA, 0b00000001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                            if (partial_face)
                            {
                                TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, 0, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, p_unpacr_nop::CLR_SRC_0, p_unpacr_nop::CLR_SRC);
                            }
                            TTI_UNPACR(p_srcs::SrcB, 0b00000001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                        }
                        TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_TDMA | p_stall::STALL_SYNC, p_stall::UNPACK);
                        TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
                    });
                ckernel_template tmp(1, 1, TT_OP_REPLAY(0, replay_buf_len, 0, 0));
                tmp.program();
                return;
            }
            const std::uint32_t replay_buf_len = num_faces * 2 + 1;
            load_replay_buf(
                0,
                replay_buf_len,
                [num_faces]
                {
                    for (std::uint32_t f = 0; f + 1 < num_faces; ++f)
                    {
                        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                        TTI_UNPACR(p_srcs::SrcB, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                    }
                    TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                    TTI_UNPACR(p_srcs::SrcB, 0b00010001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
                });
            ckernel_template tmp(1, 1, TT_OP_REPLAY(0, replay_buf_len, 0, 0));
            tmp.program();
        }
    }
}

namespace llk_unpack_ab_internal_bh
{
// True when the active _llk_unpack_AB_init_ configured a multi-face partial-face REPLAY MOP (face_r_dim < 16),
// which must throttle TRISC0 via UNPACK_SYNC_SEM so a subsequent _llk_unpack_A_init_ cannot overwrite the
// active REPLAY/MOP state while the last partial-face tile is still draining on T6.
inline bool sync_partial_face_replay = false;
} // namespace llk_unpack_ab_internal_bh

/**
 * @brief Initialize unpacker to unpack two source operands A and B into SrcA and SrcB registers
 *
 * Configures two-operand unpacking with optional broadcast and transpose. A reads full faces; B reads the rows
 * set by @ref _llk_unpack_AB_srcb_face_r_dim_.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param tensor_shape_a: Tensor shape of source A
 * @param tensor_shape_b: Tensor shape of source B, e.g. [1,32] for ROW/SCALAR broadcast
 * @param transpose: Transpose mode for SrcA face order and/or within-face transpose, values = <None/IntraFace/InterFace/Both>
 * @note With no broadcast and no inter-face transpose, a face shorter than MAX_FPU_ROWS rows zeroes the unpacker's
 * own SrcA and SrcB banks before each face (see @ref _llk_unpack_AB_mop_config_).
 * @note B's datum count (x_end) can differ from A's. Each op's init sets the counts it uses;
 * @ref _llk_unpack_AB_uninit_ has nothing to restore.
 * @ref _llk_unpack_AB_ is the matching execute call.
 * @ref _llk_math_eltwise_binary_init_ is the matching init on the math thread (consumes SrcA/SrcB).
 */
template <BroadcastType BType = BroadcastType::NONE, bool is_fp32_dest_acc_en = false>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape_a, const ckernel::TensorShape tensor_shape_b, const ckernel::Transpose transpose)
{
    namespace cfg = hal::cfg;

    // TODO: Remove this assert after testing >4 num_faces because there is no reason to limit this for non-broadcast versions
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_init_", tensor_shape_a);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_init_", tensor_shape_b);
    const bool within_face_16x16_transpose = transpose == ckernel::Transpose::IntraFace || transpose == ckernel::Transpose::Both;
    const bool transpose_of_faces          = transpose == ckernel::Transpose::InterFace || transpose == ckernel::Transpose::Both;
    // transpose within the face
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(within_face_16x16_transpose);

    constexpr bool use_full_tile = (BType == BroadcastType::NONE) && !is_fp32_dest_acc_en;

    if constexpr (!use_full_tile)
    {
        const std::uint32_t srcb_face_r_dim = _llk_unpack_AB_srcb_face_r_dim_<BType>(tensor_shape_a, tensor_shape_b);
        if (srcb_face_r_dim == tensor_shape_a.face_r_dim)
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_AB>(tensor_shape_a.face_r_dim);
        }
        else
        {
            hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(tensor_shape_a.face_r_dim);
            hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(srcb_face_r_dim);
        }

        _llk_unpack_AB_mop_config_<BType, is_fp32_dest_acc_en>(transpose_of_faces, tensor_shape_a, tensor_shape_b);
    }
    else
    {
        const std::uint32_t face_r_dim_a = tensor_shape_a.face_r_dim;
        const std::uint32_t face_r_dim_b = tensor_shape_b.face_r_dim;
        const std::uint32_t num_faces    = tensor_shape_a.total_num_faces();

        llk_unpack_ab_internal_bh::sync_partial_face_replay = (face_r_dim_a < FACE_R_DIM);

        hal_lib::wait_for_idle();
        hal_lib::reset_config_context();
        TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_unpack::TMP_LO));
        TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_unpack::TMP_HI));

        hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}
                                    .for_clients<hal::counters::adc::Client::Unpacker0, hal::counters::adc::Client::Unpacker1>()>();

        if (transpose == ckernel::Transpose::None && face_r_dim_a == FACE_R_DIM && face_r_dim_b == FACE_R_DIM)
        {
            switch (num_faces)
            {
                case 1:
                    TTI_SETADCXX(p_setadc::UNP_AB, 1 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
                    break;
                case 2:
                    TTI_SETADCXX(p_setadc::UNP_AB, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
                    break;
                default:
                    TTI_SETADCXX(p_setadc::UNP_AB, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
                    break;
            }
        }
        else
        {
            const std::uint32_t srcb_face_r_dim = _llk_unpack_AB_srcb_face_r_dim_<BType>(tensor_shape_a, tensor_shape_b);
            if (srcb_face_r_dim == face_r_dim_a)
            {
                hal_lib::config_unpacker_x_end<p_setadc::UNP_AB>(face_r_dim_a);
            }
            else
            {
                hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(face_r_dim_a);
                hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(srcb_face_r_dim);
            }
        }

        _llk_unpack_AB_mop_config_<BType, is_fp32_dest_acc_en>(transpose_of_faces, tensor_shape_a, tensor_shape_b, within_face_16x16_transpose);
    }
}

/**
 * @brief Initialize unpacker for operands A and B that share one tensor shape.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param tensor_shape: Tensor shape of both sources (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
 * @param transpose: Transpose mode for SrcA face order and/or within-face transpose, values = <None/IntraFace/InterFace/Both>
 * @note Calls the two-shape @ref _llk_unpack_AB_init_; its notes apply.
 * @ref _llk_unpack_AB_ is the matching execute call.
 */
template <BroadcastType BType = BroadcastType::NONE, bool is_fp32_dest_acc_en = false>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape, const ckernel::Transpose transpose)
{
    _llk_unpack_AB_init_<BType, is_fp32_dest_acc_en>(tensor_shape, tensor_shape, transpose);
}

/**
 * @brief Initialize unpacker to unpack operands A and B with no transpose.
 *
 * Convenience overload that forwards to the transpose-aware init with @ref ckernel::Transpose::None.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param tensor_shape: Tensor shape describing tile dimensions (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
 * @note Calls the two-shape @ref _llk_unpack_AB_init_; its notes apply.
 * @ref _llk_unpack_AB_ is the matching execute call.
 */
template <BroadcastType BType = BroadcastType::NONE, bool is_fp32_dest_acc_en = false>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    _llk_unpack_AB_init_<BType, is_fp32_dest_acc_en>(tensor_shape, ckernel::Transpose::None);
}

/**
 * @brief Initialize unpacker to unpack operands A and B with a boolean transpose flag.
 *
 * Convenience overload taking an integer flag: nonzero selects @ref ckernel::Transpose::Both,
 * zero selects @ref ckernel::Transpose::None.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param tensor_shape: Tensor shape describing tile dimensions (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
 * @param transpose: Nonzero to enable both inter-face and within-face transpose, zero for none.
 * @note Calls the two-shape @ref _llk_unpack_AB_init_; its notes apply.
 * @ref _llk_unpack_AB_ is the matching execute call.
 */
template <BroadcastType BType = BroadcastType::NONE, bool is_fp32_dest_acc_en = false>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape, const std::uint32_t transpose)
{
    _llk_unpack_AB_init_<BType, is_fp32_dest_acc_en>(tensor_shape, transpose > 0 ? ckernel::Transpose::Both : ckernel::Transpose::None);
}

/**
 * @brief Teardown after AB (two-operand) unpacking. Nothing to restore.
 *
 * The SrcA/SrcB unpacker x-start/x-end (datum-count) state is transient and reprogrammed by each
 * operation's init (see tt-llk#1036).
 *
 * @note Call @ref _llk_unpack_AB_init_ before this function.
 */
inline void _llk_unpack_AB_uninit_()
{
}

/**
 * @brief Unpack two tiles from L1 memory into SrcA and SrcB registers
 *
 * Performs the actual unpacking operation by programming base addresses and running
 * the configured MOP, alternating the two unpack config contexts with the UNPACK_SYNC handshake.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @param address_a: L1 memory address of source A tile
 * @param address_b: L1 memory address of source B tile
 * @param bcast_row_idx: Row index within source B tile for ROW broadcast
 * @param srcb_format: Source B data format used to calculate ROW broadcast address offset
 * @note Call @ref _llk_unpack_AB_init_ with matching template args before this function, and
 *       @ref _llk_unpack_AB_uninit_ after it to restore modified state.
 * @ref _llk_math_eltwise_binary_ on the math thread consumes the SrcA/SrcB tiles unpacked here.
 */

template <BroadcastType BType = BroadcastType::NONE, bool is_fp32_dest_acc_en = false>
inline void _llk_unpack_AB_(
    const std::uint32_t address_a,
    std::uint32_t address_b,
    [[maybe_unused]] const std::uint32_t bcast_row_idx = 0,
    [[maybe_unused]] const std::uint32_t srcb_format   = 0)
{
    namespace sync = hal::sync;

    constexpr bool use_full_tile = (BType == BroadcastType::NONE) && !is_fp32_dest_acc_en;

    if constexpr (!use_full_tile)
    {
        // Reset Z and W of both unpackers, channels 0 and 1
        hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}
                                    .for_clients<hal::counters::adc::Client::Unpacker0, hal::counters::adc::Client::Unpacker1>()>();

        if constexpr (BType == BroadcastType::ROW)
        {
            if (bcast_row_idx > 0)
            {
                // Row broadcast reads a full 32-element row, which spans two faces:
                //   Row 0: Face0 row 0 (cols 0-15) + Face1 row 0 (cols 16-31)
                //   Row 31: Face2 row 15 (cols 0-15) + Face3 row 15 (cols 16-31)
                //
                // Within each face, rows are stored contiguously.
                const std::uint32_t bytes_per_row_in_face = SCALE_DATUM_SIZE(srcb_format, FACE_WIDTH);
                const std::uint32_t bytes_per_face        = SCALE_DATUM_SIZE(srcb_format, FACE_WIDTH * FACE_HEIGHT);

                std::uint32_t row_offset_bytes;
                if (bcast_row_idx < FACE_HEIGHT)
                {
                    // Rows 0-15 are in Face 0/1. Offset to the row within Face 0.
                    row_offset_bytes = bcast_row_idx * bytes_per_row_in_face;
                }
                else
                {
                    // Rows 16-31 are in Face 2/3. Skip first two faces, then offset to the row within Face 2.
                    row_offset_bytes = 2 * bytes_per_face + (bcast_row_idx - FACE_HEIGHT) * bytes_per_row_in_face;
                }

                address_b += row_offset_bytes >> 4;
            }
        }

        // Program srcA and srcB base addresses

        const hal::cfg::StateBank bank = hal::cfg::state_bank();
        // Wait for free context
        hal_lib::wait_for_next_context(2);

        // Validate and configure addresses
        _llk_unpack_configure_addresses_(address_a, address_b, bank);

        // Trisc::SEMPOST for context acquire
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

        // Stall unpacker until pending CFG writes from Trisc have completed
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        // Run MOP
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

        // T6::SEMGET for context release
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        // Switch unpacker config context
        hal_lib::switch_config_context(unp_cfg_context);
        return;
    }
    else
    {
        LLK_ASSERT(is_valid_L1_address(address_a) && is_valid_L1_address(address_b), "L1 addresses must be in valid L1 memory region");

        if (__builtin_expect(llk_unpack_ab_internal_bh::sync_partial_face_replay, 0))
        {
            hal_lib::wait_for_next_context(2);
        }

        TT_SETDMAREG(0, LOWER_HALFWORD(address_a), 0, LO_16(p_gpr_unpack::TMP_LO));
        TT_SETDMAREG(0, LOWER_HALFWORD(address_b), 0, LO_16(p_gpr_unpack::TMP_HI));

        if (__builtin_expect(((address_a | address_b) >> 16) != 0, 0))
        {
            TT_SETDMAREG(0, UPPER_HALFWORD(address_a), 0, HI_16(p_gpr_unpack::TMP_LO));
            TT_SETDMAREG(0, UPPER_HALFWORD(address_b), 0, HI_16(p_gpr_unpack::TMP_HI));
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
            TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_WRCFG(p_gpr_unpack::TMP_HI, p_cfg::WRCFG_32b, THCON_SEC1_REG3_Base_address_ADDR32);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::CFGEXU);
            TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_unpack::TMP_LO));
            TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_unpack::TMP_HI));
        }
        else
        {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
            TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_WRCFG(p_gpr_unpack::TMP_HI, p_cfg::WRCFG_32b, THCON_SEC1_REG3_Base_address_ADDR32);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::CFGEXU);
        }

        asm volatile("sw zero, %1(%0)" ::"r"(pc_buf_base), "i"((PC_BUF_SEMAPHORE_BASE + hal::to_underlying(hal_lib::UNPACK_SYNC_SEM)) * 4));

        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
        return;
    }
}
