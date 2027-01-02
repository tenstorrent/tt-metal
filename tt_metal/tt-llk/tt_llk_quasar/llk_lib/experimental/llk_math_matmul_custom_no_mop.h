// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "llk_math_matmul.h"

using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

/*************************************************************************
 * LLK MATH MATMUL CUSTOM NO MOP
 *************************************************************************/

// The MOP-based matmul programs BANK0 (see _llk_math_matmul_mop_config_) with
//     outer = 1, inner = FIDELITY_PHASES, LOOP_INSTR0 = REPLAY(start, len), LOOP_INSTR1 = matmul_op,
//     LOOP0_LAST_INSTR = matmul_op_last
// which the MOP expands into [REPLAY, matmul_op] x (FIDELITY_PHASES - 1) then [REPLAY, matmul_op_last].
//
// This path issues that identical instruction stream straight from the RISC core, so MOP BANK0 stays
// free for a fused op that needs it. Same replay image (_llk_math_matmul_load_replay_) and same addrmod
// slots (_llk_math_matmul_addrmod_) as the MOP path, so the numeric result is unchanged, only the
// issue mechanism differs, trading MOP occupancy for RISC instruction-issue bandwidth.

/**
 * @brief Issues the MVMUL stream for one Tile x Tile matrix multiply directly, bypassing the MOP.
 *
 * @tparam ENABLE_2X_FORMAT: When true, replays the non-DI MXFP4_2x sequence (8 MVMULs per tile instead of 16).
 * @param fidelity: Phase schedule from init, see @ref math_fidelity_schedule.
 * @param reuse_a: True when SrcA is held across the reuse dimension (ct_dim >= rt_dim), so the closing MVMUL releases SrcA; otherwise it releases SrcB.
 * @param replay_start_idx: First replay-buffer slot to issue; init records it from @ref _llk_math_matmul_execution_geometry_ (0 for 32x32 and 2x).
 * @param replay_len: Number of MVMULs to issue from the replay buffer before the closing MVMUL.
 * @note Call @ref _llk_math_matmul_init_no_mop_ with matching template args first this replays the buffer and addrmod slots it programmed.
 * @note Always inlined, so a compile-time window issues an immediate REPLAY.
 */
template <bool ENABLE_2X_FORMAT = false>
TT_ALWAYS_INLINE void _llk_math_matmul_run_no_mop_(
    const MathFidelitySchedule fidelity, const bool reuse_a, const std::uint32_t replay_start_idx, const std::uint32_t replay_len)
{
    constexpr std::uint8_t fidelity_phase_completion_addr_mod = ADDR_MOD_4;
    constexpr std::uint8_t tile_completion_addr_mod           = ADDR_MOD_5;

    // load_mode = 0 makes REPLAY issue replay_buffer[replay_start_idx +: replay_len] to Tensix instead of recording
    // into it, which is what the MOP's LOOP_INSTR0 does.
    for (std::uint32_t phase = 1; phase < fidelity.phase_count; phase++)
    {
        TT_REPLAY(replay_start_idx, replay_len, 0, 0, 0, 0);
        // matmul_op: close this fidelity phase, rewind dest to the start of the tile, advance the fidelity counter.
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, fidelity_phase_completion_addr_mod, 0);
    }

    TT_REPLAY(replay_start_idx, replay_len, 0, 0, 0, 0);
    // matmul_op_last: close the tile, advance dest to the next one, clear the fidelity counter, and
    // release whichever operand is not being reused across the block row.
    if (reuse_a)
    {
        TTI_MVMUL(p_setrwc::CLR_A, 0, tile_completion_addr_mod, 0);
    }
    else
    {
        TTI_MVMUL(p_setrwc::CLR_B, 0, tile_completion_addr_mod, 0);
    }
}

// Packing of ckernel::trisc::matmul_no_mop_replay_window: replay_len in the low bits, replay_start_idx above it.
constexpr std::uint32_t MATMUL_NO_MOP_REPLAY_LEN_BITS = 8;
constexpr std::uint32_t MATMUL_NO_MOP_REPLAY_LEN_MASK = (1U << MATMUL_NO_MOP_REPLAY_LEN_BITS) - 1;
// Full 32x32 tiles and 2x replay the image from its first slot.
constexpr std::uint32_t MATMUL_NO_MOP_FULL_TILE_REPLAY_START_IDX = 0;

/**
 * @brief Packs a replay window as init records it in ckernel::trisc::matmul_no_mop_replay_window.
 *
 * @param replay_start_idx: First replay-buffer slot to issue.
 * @param replay_len: Number of MVMULs to issue from the replay buffer before the closing MVMUL.
 */
constexpr std::uint32_t _llk_math_matmul_no_mop_replay_window_(const std::uint32_t replay_start_idx, const std::uint32_t replay_len)
{
    return (replay_start_idx << MATMUL_NO_MOP_REPLAY_LEN_BITS) | replay_len;
}

/// @brief First replay-buffer slot of a window packed by @ref _llk_math_matmul_no_mop_replay_window_.
constexpr std::uint32_t _llk_math_matmul_no_mop_replay_start_(const std::uint32_t replay_window)
{
    return replay_window >> MATMUL_NO_MOP_REPLAY_LEN_BITS;
}

/// @brief Replay length of a window packed by @ref _llk_math_matmul_no_mop_replay_window_.
constexpr std::uint32_t _llk_math_matmul_no_mop_replay_len_(const std::uint32_t replay_window)
{
    return replay_window & MATMUL_NO_MOP_REPLAY_LEN_MASK;
}

/**
 * @brief Replay window that @ref _llk_math_matmul_execution_geometry_ derives for a shape pair, packed.
 *
 * @param src_b_shape: Input 0/SrcB tile shape.
 * @param src_a_shape: Input 1/SrcA tile shape.
 * @note Costs the geometry's multiplies unless the shapes are compile-time constants.
 */
inline std::uint32_t _llk_math_matmul_no_mop_shape_replay_window_(const TensorShape src_b_shape, const TensorShape src_a_shape)
{
    // ct_dim and rt_dim do not affect the replay window.
    const _llk_math_matmul_execution_geometry_t geometry = _llk_math_matmul_execution_geometry_(1, 1, src_b_shape, src_a_shape);
    return _llk_math_matmul_no_mop_replay_window_(geometry.replay_start_idx, geometry.replay_len);
}

/**
 * @brief True when every shape field the replay window depends on is a compile-time constant.
 *
 * Speed-of-light builds and the fuser pass constant shapes; there the geometry folds to an immediate REPLAY.
 * Resolved at compile time, so it costs nothing at runtime.
 */
TT_ALWAYS_INLINE bool _llk_math_matmul_no_mop_shapes_are_constant_(const TensorShape src_b_shape, const TensorShape src_a_shape)
{
    return __builtin_constant_p(src_b_shape.face_r_dim) && __builtin_constant_p(src_b_shape.num_faces_r_dim) &&
           __builtin_constant_p(src_b_shape.num_faces_c_dim) && __builtin_constant_p(src_a_shape.num_faces_c_dim);
}

/**
 * @brief Initializes addrmods and the replay buffer for a matrix multiply that runs without a MOP.
 *
 * Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]; output is a matrix block of dimension [rt_dim, ct_dim].
 * For DstSync::SyncHalf: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * For DstSync::SyncFull: ct_dim * rt_dim <= 16 tiles in a 16-bit format, ct_dim * rt_dim <= 8 tiles in a 32-bit format.
 *
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam ENABLE_2X_FORMAT: Enable matrix multiplication with MXFP_2X mode (double the performance)
 * @param src_a_format: Effective SrcA register format (input 1).
 * @param src_b_format: Effective SrcB register format (input 0).
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param src_b_shape: Input 0/SrcB tile shape; Pass the same shapes to init and block.
 * @param src_a_shape: Input 1/SrcA tile shape; Must be a pair @ref validate_matmul_tensor_shapes_ accepts.
 * @note On the unpack thread, pair with @ref _llk_unpack_matmul_init_ (T0); on the pack thread, with @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_matmul_block_no_mop_ runs the configured matmul with matching template args and source formats.
 * @note Pass the source register formats: init lowers the fidelity to the highest one they can use and skips phases they cannot use.
 *       Run init again whenever either format changes.
 * @note Records the replay window in ckernel::trisc::matmul_no_mop_replay_window; @ref _llk_math_matmul_block_no_mop_ reads it
 *       instead of deriving it from the shapes on every call.
 * @note Reload before every matmul that is interleaved with another replay-using op: every Quasar LLK
 *       records its replay buffer at slot 0, so an intervening op overwrites this one's image. Unlike the
 *       MOP path there is no MOP config holding the length, so a stale image would silently replay the
 *       wrong instructions.
 */
template <ckernel::MathFidelity MATH_FIDELITY_TYPE, bool ENABLE_2X_FORMAT = false>
inline void _llk_math_matmul_init_no_mop_(
    const DataFormat src_a_format,
    const DataFormat src_b_format,
    std::uint8_t ct_dim,
    std::uint8_t rt_dim,
    const TensorShape src_b_shape,
    const TensorShape src_a_shape)
{
    if constexpr (ENABLE_2X_FORMAT)
    {
        LLK_ASSERT(
            src_b_shape.face_r_dim == MAX_FACE_R_DIM && src_b_shape.total_num_faces() == NUM_FACES && src_a_shape.face_r_dim == MAX_FACE_R_DIM &&
                src_a_shape.total_num_faces() == NUM_FACES,
            "2x no-mop matmul supports exact 16x16-face, 2x2 operand shapes only");
    }
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    const _llk_math_matmul_execution_geometry_t geometry = _llk_math_matmul_execution_geometry_(ct_dim, rt_dim, src_b_shape, src_a_shape);
    _llk_math_matmul_addrmod_<ENABLE_2X_FORMAT>(fidelity, ct_dim, rt_dim, geometry);
    _llk_math_matmul_load_replay_<ENABLE_2X_FORMAT>(geometry.use_half_face_replay);
    _set_tile_shape_idx_gpr_(geometry.dst_rows_per_tile);
    // Same window as geometry.replay_start_idx and geometry.replay_len, from fields init already needs: each MVMUL
    // writes ELTWISE_MATH_ROWS Dest rows, so one K face takes dst_rows_per_tile / ELTWISE_MATH_ROWS MVMULs. Reading the
    // geometry fields instead costs this init three multiplies (up to 58 cycles on the simulator).
    const std::uint32_t mvmuls_per_k_face       = geometry.dst_rows_per_tile / ELTWISE_MATH_ROWS;
    const std::uint32_t replay_len              = (geometry.has_next_k_face ? 2 * mvmuls_per_k_face : mvmuls_per_k_face) - 1;
    ckernel::trisc::matmul_no_mop_replay_window = _llk_math_matmul_no_mop_replay_window_(FULL_TILE_MVMULS_PER_K_FACE - mvmuls_per_k_face, replay_len);
    LLK_ASSERT(
        ckernel::trisc::matmul_no_mop_replay_window == _llk_math_matmul_no_mop_replay_window_(geometry.replay_start_idx, geometry.replay_len),
        "no-mop matmul replay window must match the geometry's");

    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Takes the tile products of one K step of a matmul sweep without a MOP, in the order of llk_matmul_sweep.h.
 *
 * @param fidelity: Phase schedule from init, see @ref math_fidelity_schedule.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param replay_op: REPLAY instruction that issues the MVMULs of a tile product ahead of its closing MVMUL.
 * @note Call it for a block that @ref matmul_block_is_sweep accepts. It sets the Dest address to tile 0 itself.
 * @note Always inlined, so a compile-time window issues an immediate REPLAY.
 */
TT_ALWAYS_INLINE void _llk_math_matmul_sweep_no_mop_(
    const MathFidelitySchedule fidelity, const std::uint8_t ct_dim, const std::uint8_t rt_dim, const std::uint32_t replay_op)
{
    constexpr std::uint8_t fidelity_phase_completion_addr_mod = ADDR_MOD_4;
    constexpr std::uint8_t tile_completion_addr_mod           = ADDR_MOD_5;
    const bool stream_a                                       = matmul_block_streams_src_a(ct_dim, rt_dim);

    // A tile product up to its closing MVMUL, and that MVMUL: the stream of _llk_math_matmul_run_no_mop_.
    const auto open_product = [fidelity, replay_op]
    {
        for (std::uint32_t phase = 1; phase < fidelity.phase_count; phase++)
        {
            TT_INSN(replay_op);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, fidelity_phase_completion_addr_mod, 0);
        }
        TT_INSN(replay_op);
    };
    const auto close_product = [](const bool release_src_a)
    {
        if (release_src_a)
        {
            TTI_MVMUL(p_setrwc::CLR_A, 0, tile_completion_addr_mod, 0);
        }
        else
        {
            TTI_MVMUL(p_setrwc::CLR_B, 0, tile_completion_addr_mod, 0);
        }
    };

    _llk_math_matmul_sweep_(
        ct_dim,
        rt_dim,
        [&](const std::uint32_t num_products, const auto& behind_op)
        {
            // Every product of a run releases the stream register but the last: the resident one.
            for (std::uint32_t product = 1; product < num_products; product++)
            {
                open_product();
                close_product(stream_a);
            }
            // The instruction behind the run is built while the last product's MVMULs are issued: nothing stands
            // between the closing MVMUL and it.
            open_product();
            const std::uint32_t behind = behind_op();
            close_product(!stream_a);
            TT_INSN(behind);
        });
}

/**
 * @brief Issues the MVMUL stream for a block of tiles with one replay window.
 *
 * @tparam ENABLE_2X_FORMAT: When true, replays the non-DI MXFP4_2x sequence.
 * @param fidelity: Phase schedule from init, see @ref math_fidelity_schedule.
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param replay_start_idx: First replay-buffer slot to issue.
 * @param replay_len: Number of MVMULs to issue from the replay buffer before the closing MVMUL.
 * @note Inlined into each branch of @ref _llk_math_matmul_block_no_mop_, so a compile-time window
 *       issues an immediate REPLAY.
 */
template <bool ENABLE_2X_FORMAT>
TT_ALWAYS_INLINE void _llk_math_matmul_block_no_mop_issue_(
    const MathFidelitySchedule fidelity,
    const std::uint8_t ct_dim,
    const std::uint8_t rt_dim,
    const std::uint32_t replay_start_idx,
    const std::uint32_t replay_len)
{
    // Dest rows per output tile, recorded by init (_set_tile_shape_idx_gpr_).
    const std::uint32_t dst_rows_per_tile = 1U << ckernel::trisc::dest_tile_shape_idx;
    // Matmul Block, reset the dest addr to 0 for fused kernels
    _set_dst_write_addr_<DstTileShape::Tile32x32>(0);

    const bool reuse_a          = ct_dim >= rt_dim;
    const std::uint32_t t_dim   = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim = reuse_a ? ct_dim : rt_dim; // reuse-dim

    for (std::uint32_t t = 0; t < t_dim; t++)
    {
        for (std::uint32_t rut = 0; rut < rut_dim; rut++)
        {
            _llk_math_matmul_run_no_mop_<ENABLE_2X_FORMAT>(fidelity, reuse_a, replay_start_idx, replay_len);

            // Clear srcB or srcA at end of reuse (once per u block row)
            if (rut == (rut_dim - 1))
            {
                if (reuse_a)
                {
                    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_AB_F);
                }
                else
                {
                    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_AB_F);
                }
            }
        }

        //  When rt_dim > ct_dim, the matmul block dest tile indices are not equal to 0,1,2,3..7
        //  Instead they have a ct_dim stride, for instance:
        //  If rt_dim = 4, ct_dim = 2, dest tile indices = 0,2,4,6,  1,3,5,7
        //  If rt_dim = 4, ct_dim = 3, dest tile indices = 0,3,6,9,  1,4,7,10,  2,5,8,11
        //  Below offsets by 1 tile * (t+1), for every subsequence above to start from the next dest_idx
        if (!reuse_a && ct_dim >= 2)
        {
            TT_SETRWC(p_setrwc::CLR_NONE, 0, dst_rows_per_tile * (t + 1), p_setrwc::SET_D);
        }
    }
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Does matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA over a block of tiles, without a MOP.
 *
 * Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]; output is a matrix block of dimension [rt_dim, ct_dim].
 * For DstSync::SyncHalf: ct_dim * rt_dim <= 8 tiles in a 16-bit format, ct_dim * rt_dim <= 4 tiles in a 32-bit format.
 * For DstSync::SyncFull: ct_dim * rt_dim <= 16 tiles in a 16-bit format, ct_dim * rt_dim <= 8 tiles in a 32-bit format.
 *
 * IMPORTANT NOTES:
 * 1. Dest index always assumed to start at 0 for this operation.
 * 2. If matrix multiplication includes kt_dim > 1 such that matrix multiplication is:
 *    Input 0 [rt_dim, kt_dim] x Input 1 [kt_dim, ct_dim] = Output [rt_dim, ct_dim],
 *    be aware that this function does not iterate over kt_dim; iterate over kt_dim externally to this function.
 *
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam ENABLE_2X_FORMAT: Enable matrix multiplication with MXFP_2X mode (double the performance)
 * @param src_a_format: Effective SrcA register format (input 1).
 * @param src_b_format: Effective SrcB register format (input 0).
 * @param ct_dim: Number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: Number of tiles in the row dimension for a matrix multiply
 * @param src_b_shape: Input 0/SrcB tile shape; Must match the shape passed to init. Compile-time shapes give the replay
 *        window directly; runtime shapes use the window init recorded.
 * @param src_a_shape: Input 1/SrcA tile shape; Must match the shape passed to init.
 * @note Call @ref _llk_math_matmul_init_no_mop_ with matching template args, source formats and shapes before this function.
 */
template <ckernel::MathFidelity MATH_FIDELITY_TYPE, bool ENABLE_2X_FORMAT = false>
inline void _llk_math_matmul_block_no_mop_(
    const DataFormat src_a_format,
    const DataFormat src_b_format,
    std::uint8_t ct_dim,
    std::uint8_t rt_dim,
    const TensorShape src_b_shape,
    const TensorShape src_a_shape)
{
    constexpr std::uint32_t replay_buf_len = _llk_math_matmul_replay_buf_len_<ENABLE_2X_FORMAT>();
    const auto fidelity                    = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    if (matmul_block_is_sweep(ct_dim, rt_dim))
    {
        // The order @ref _llk_unpack_matmul_ unpacks such a block for (llk_matmul_sweep.h), with the same replay
        // window as below.
        std::uint32_t replay_window = _llk_math_matmul_no_mop_replay_window_(MATMUL_NO_MOP_FULL_TILE_REPLAY_START_IDX, replay_buf_len);
        if constexpr (!ENABLE_2X_FORMAT)
        {
            replay_window = _llk_math_matmul_no_mop_shapes_are_constant_(src_b_shape, src_a_shape)
                                ? _llk_math_matmul_no_mop_shape_replay_window_(src_b_shape, src_a_shape)
                                : ckernel::trisc::matmul_no_mop_replay_window;
        }
        _llk_math_matmul_sweep_no_mop_(
            fidelity,
            ct_dim,
            rt_dim,
            TT_OP_REPLAY(_llk_math_matmul_no_mop_replay_start_(replay_window), _llk_math_matmul_no_mop_replay_len_(replay_window), 0, 0, 0, 0));
        return;
    }

    if constexpr (ENABLE_2X_FORMAT)
    {
        // 2x keeps its fixed full-tile image.
        _llk_math_matmul_block_no_mop_issue_<ENABLE_2X_FORMAT>(fidelity, ct_dim, rt_dim, MATMUL_NO_MOP_FULL_TILE_REPLAY_START_IDX, replay_buf_len);
    }
    else
    {
        // Other formats replay only the MVMULs this shape needs.
        constexpr std::uint32_t full_tile_replay_window = _llk_math_matmul_no_mop_replay_window_(MATMUL_NO_MOP_FULL_TILE_REPLAY_START_IDX, replay_buf_len);
        std::uint32_t replay_window;
        if (_llk_math_matmul_no_mop_shapes_are_constant_(src_b_shape, src_a_shape))
        {
            replay_window = _llk_math_matmul_no_mop_shape_replay_window_(src_b_shape, src_a_shape);
        }
        else
        {
            // Init recorded the window: deriving it here costs the math RISC about 45 cycles per call. No assert
            // re-derives it either: Quasar perf builds keep asserts, so one would put that cost back in every measurement.
            replay_window = ckernel::trisc::matmul_no_mop_replay_window;
        }
        // Full 32x32 tiles replay the whole image, so issue that window as an immediate REPLAY. A runtime
        // REPLAY costs the math RISC more per tile, which blocks of up to four tiles cannot hide behind their MVMULs.
        if (replay_window == full_tile_replay_window)
        {
            _llk_math_matmul_block_no_mop_issue_<ENABLE_2X_FORMAT>(fidelity, ct_dim, rt_dim, MATMUL_NO_MOP_FULL_TILE_REPLAY_START_IDX, replay_buf_len);
        }
        else
        {
            _llk_math_matmul_block_no_mop_issue_<ENABLE_2X_FORMAT>(
                fidelity, ct_dim, rt_dim, _llk_math_matmul_no_mop_replay_start_(replay_window), _llk_math_matmul_no_mop_replay_len_(replay_window));
        }
    }
}
