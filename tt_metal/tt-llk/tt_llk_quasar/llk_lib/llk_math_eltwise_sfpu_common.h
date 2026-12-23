// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel_sfpu.h"
#include "llk_defs.h"

using namespace ckernel;
using namespace ckernel::math;

/** @brief Configure the SFPU address modes for elementwise ops. */
inline void _eltwise_sfpu_configure_addrmod_()
{
    _sfpu_configure_addrmod_();
}

/**
 * @brief Begin an SFPU elementwise op on the math thread for the given dest tile.
 *
 * @tparam TILE_SHAPE: Destination tile shape used to calculate the write address. The default, DstTileShape::Recorded,
 *         is the stride the last math init recorded.
 * @param tile_index: Tile index into the destination register to operate on.
 * @note Pair with @ref _llk_math_eltwise_sfpu_done_ once the op has run.
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Recorded>
inline void _llk_math_eltwise_sfpu_start_(const std::uint32_t tile_index)
{
    _llk_math_sfpu_start_<TILE_SHAPE>(tile_index);
}

/**
 * @brief Finish the current SFPU elementwise op on the math thread.
 *
 * @note Call after the @ref _llk_math_eltwise_sfpu_start_ that opened the op.
 */
inline void _llk_math_eltwise_sfpu_done_()
{
    _llk_math_sfpu_done_();
}

/**
 * @brief Clear the SrcA/SrcB valid flags after the SFPU has consumed them.
 *
 * @tparam SRCS_RD_DONE: Clear the read-valid flags
 * @tparam SRCS_WR_DONE: Clear the write-valid flags
 */
template <bool SRCS_RD_DONE, bool SRCS_WR_DONE>
inline void _llk_math_eltwise_sfpu_srcs_clear_vlds_()
{
    _llk_math_sfpu_srcs_clear_vlds_<SRCS_RD_DONE, SRCS_WR_DONE>();
}

/** @brief Advance the SFPU destination address by one face. */
inline void _llk_math_eltwise_sfpu_inc_dst_face_addr_()
{
    _llk_math_sfpu_inc_dst_face_addr_();
}

/** @brief Initialize the math thread for SFPU elementwise operations. */
inline void _llk_math_eltwise_sfpu_init_()
{
    _llk_math_sfpu_init_();
}

/**
 * @brief Tile shape that sizes the Dest indices and the faces of one SFPU kernel call.
 *
 * A kernel that takes @ref ckernel::trisc::Tile32x32Only after KernelArgs is written for 32x32 tiles only, so
 * DstTileShape::Recorded becomes DstTileShape::Tile32x32 for it. Any other kernel, and a shape the caller names, keep
 * TILE_SHAPE.
 *
 * @tparam TILE_SHAPE: Destination tile shape the caller asked for
 * @tparam Callable: Type of the SFPU kernel
 * @tparam KernelArgs: Types of the arguments the kernel is called with, without the tag
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE, typename Callable, typename... KernelArgs>
inline constexpr ckernel::trisc::DstTileShape sfpu_kernel_dst_tile_shape =
    (TILE_SHAPE == ckernel::trisc::DstTileShape::Recorded && std::is_invocable_v<Callable, KernelArgs..., ckernel::trisc::Tile32x32Only>)
        ? ckernel::trisc::DstTileShape::Tile32x32
        : TILE_SHAPE;

/**
 * @brief Call an SFPU kernel, passing @ref ckernel::trisc::Tile32x32Only to a kernel that takes it.
 *
 * @tparam Callable: Type of the SFPU kernel
 * @tparam Args: Argument types forwarded to the kernel
 * @param sfpu_func: SFPU kernel to call
 * @param args: Arguments forwarded to sfpu_func
 */
template <typename Callable, typename... Args>
inline __attribute__((always_inline)) void _llk_math_eltwise_sfpu_call_kernel_(Callable&& sfpu_func, Args&&... args)
{
    if constexpr (std::is_invocable_v<Callable, Args..., ckernel::trisc::Tile32x32Only>)
    {
        sfpu_func(args..., ckernel::trisc::Tile32x32Only {});
    }
    else
    {
        sfpu_func(args...);
    }
}

/// Faces a row or a column vector occupies in a 32x32 tile: one row or one column of its 2x2 faces.
constexpr std::uint32_t SFPU_VECTOR_FACES = 2;

/**
 * @brief The faces a face-walking vector mode (RC, R or C) covers in one Dest tile slot.
 *
 * A walk runs at least one face. On a slot shorter than one face, where faces is 0, it therefore covers the tile and
 * the rows that follow it, up to the end of the face.
 */
struct SfpuFaceWalk
{
    std::uint32_t faces; ///< Faces the kernel runs on; 0 is walked as 1
    bool select_faces;   ///< R or C on a four-face slot: the walk covers two of the four faces, not the whole slot
    bool skip_odd_faces; ///< C on a four-face slot: step over the odd face that follows each face walked
};

/**
 * @brief Work out the faces a face-walking vector mode covers in one Dest tile slot.
 *
 * RC covers every face of the slot. R and C select faces in a four-face slot only (R: faces 0 and 1, C: faces 0 and 2).
 * A smaller slot holds its faces back to back and its stride does not say which of them a row or column vector
 * occupies, so it is walked whole.
 *
 * @tparam TILE_SHAPE: Destination tile shape that sizes the slot; DstTileShape::Recorded reads the stride the last math
 *         init recorded.
 * @param vector_mode: Faces to cover, values = <RC/R/C>
 * @return The face count and the face selection of the walk.
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE>
inline __attribute__((always_inline)) SfpuFaceWalk _llk_math_eltwise_sfpu_face_walk_(const VectorMode vector_mode)
{
    const std::uint32_t slot_faces = _sfpu_dst_tile_faces_<TILE_SHAPE>();
    const bool select_faces        = vector_mode != VectorMode::RC && slot_faces == NUM_FACES;
    return {select_faces ? SFPU_VECTOR_FACES : slot_faces, select_faces, select_faces && vector_mode == VectorMode::C};
}

/**
 * @brief Apply an SFPU op across the dest faces selected by the vector mode.
 *
 * Invokes sfpu_func once per active face and advances the dest face address, walking only the
 * faces the mode covers, see @ref _llk_math_eltwise_sfpu_face_walk_: RC = every face of the tile's Dest slot,
 * R = faces 0/1 (row vector), C = faces 0/2 (column vector). Any other mode is a single call on the current face.
 *
 * @tparam TILE_SHAPE: Destination tile shape that sizes the slot; DstTileShape::Recorded reads the stride the last math
 *         init recorded.
 * @tparam Callable: Type of the per-face SFPU functor
 * @tparam Args: Argument types forwarded to the functor
 * @param sfpu_func: SFPU op to run on each selected face, called through @ref _llk_math_eltwise_sfpu_call_kernel_
 * @param vector_mode: Faces to cover, values = <RC/R/C/None>
 * @param args: Arguments forwarded to sfpu_func
 * @todo Revisit vector mode handling — tracked in tt-metal issue #36281.
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Recorded, typename Callable, typename... Args>
inline __attribute__((always_inline)) void _llk_math_eltwise_sfpu_apply_vector_mode_(Callable&& sfpu_func, VectorMode vector_mode, Args&&... args)
{
    if (vector_mode == VectorMode::RC || vector_mode == VectorMode::R || vector_mode == VectorMode::C)
    {
        const SfpuFaceWalk walk = _llk_math_eltwise_sfpu_face_walk_<TILE_SHAPE>(vector_mode);
        std::uint32_t face      = 0;
#pragma GCC unroll 0
        do
        {
            _llk_math_eltwise_sfpu_call_kernel_(sfpu_func, args...);
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
            if (walk.skip_odd_faces)
            {
                _llk_math_eltwise_sfpu_inc_dst_face_addr_();
            }
        } while (++face < walk.faces);
        if (walk.select_faces && vector_mode == VectorMode::R)
        {
            // Skip Face2 + Face3
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        }
    }
    else
    {
        _llk_math_eltwise_sfpu_call_kernel_(std::forward<Callable>(sfpu_func), std::forward<Args>(args)...);
    }
}

/**
 * @brief Replays a recorded SFPU row body over the faces selected by @p vector_mode, for a kernel that records its
 *        body once per call and advances Dest with an ADDR_MOD auto-increment of 2 rows per replay.
 *
 * ITERATIONS must be 8, so a face is exactly 8 replays and consecutive faces are one run of replays with no face
 * advance. C on a four-face slot advances per face with the carriage-return SETRWC used by
 * @ref _llk_math_eltwise_sfpu_apply_vector_mode_, which also sets the faces each mode covers. Any other mode replays
 * one face.
 *
 * @note The caller's init must program the ADDR_MOD used by the recorded SFPSTORE with dest.incr == SFP_ROWS; this
 *       helper cannot check it.
 *
 * @tparam ITERATIONS: Replays (2-row groups) per face.
 * @tparam REPLAY_START: Replay buffer slot of the recorded body.
 * @tparam REPLAY_LEN: Length of the recorded body.
 * @tparam TILE_SHAPE: Destination tile shape that sizes the slot; DstTileShape::Recorded reads the stride the last math
 *         init recorded.
 * @param vector_mode: Faces to process, as for @ref _llk_math_eltwise_sfpu_apply_vector_mode_.
 */
template <
    int ITERATIONS,
    std::uint32_t REPLAY_START,
    std::uint32_t REPLAY_LEN,
    ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Recorded>
inline __attribute__((always_inline)) void _llk_math_eltwise_sfpu_replay_faces_(const VectorMode vector_mode)
{
    static_assert(ITERATIONS * SFP_ROWS == FACE_R_DIM, "a face must be exactly ITERATIONS replays");
    const auto replay_face = []()
    {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++)
        {
            TTI_REPLAY(REPLAY_START, REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        }
    };
    if (vector_mode == VectorMode::RC || vector_mode == VectorMode::R || vector_mode == VectorMode::C)
    {
        const SfpuFaceWalk walk = _llk_math_eltwise_sfpu_face_walk_<TILE_SHAPE>(vector_mode);
        std::uint32_t face      = 0;
#pragma GCC unroll 0
        do
        {
            replay_face();
            if (walk.skip_odd_faces)
            {
                _llk_math_eltwise_sfpu_inc_dst_face_addr_();
                _llk_math_eltwise_sfpu_inc_dst_face_addr_();
            }
        } while (++face < walk.faces);
    }
    else
    {
        replay_face();
    }
}

/**
 * @brief Determine the stochastic-rounding conversion mode for a source -> cast format pair.
 *
 * @tparam SRC_FMT: Source data format
 * @tparam CAST_FMT: Target (cast) data format
 * @return sfp_stochrnd_mod selector for the conversion.
 */
template <DataFormat SRC_FMT, DataFormat CAST_FMT>
inline constexpr std::uint32_t _sfpu_stochround_conversion_()
{
    if constexpr (SRC_FMT == DataFormat::Float32 && CAST_FMT == DataFormat::Float16)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::FP32_TO_FP16A;
    }
    else if constexpr (SRC_FMT == DataFormat::Float32 && CAST_FMT == DataFormat::Float16_b)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::FP32_TO_FP16B;
    }
    else if constexpr (SRC_FMT == DataFormat::Float32 && CAST_FMT == DataFormat::UInt8)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::FP32_TO_UINT8;
    }
    else if constexpr (SRC_FMT == DataFormat::Float32 && CAST_FMT == DataFormat::Int8)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::FP32_TO_INT8;
    }
    else if constexpr (SRC_FMT == DataFormat::Int32 && CAST_FMT == DataFormat::UInt8)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::INT32_TO_UINT8;
    }
    else if constexpr (SRC_FMT == DataFormat::Int32 && CAST_FMT == DataFormat::Int8)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::INT32_TO_INT8;
    }
    else if constexpr (SRC_FMT == DataFormat::Float32 && CAST_FMT == DataFormat::Int16)
    {
        return ckernel::p_sfpu::sfp_stochrnd_mod::FP32_TO_INT16;
    }
    else
    {
        static_assert(
            !std::is_same_v<decltype(SRC_FMT), DataFormat>,
            "Unsupported DataFormats for stochround conversion"); // need the condition to depend on the template parameter... compiler things
    }
}

/**
 * @brief Compile-time sfpmem type selector from a DataFormat.
 *
 * Formats with no dedicated SFPU load/store mode (fp8, the MX block formats, 4-bit ints) map to
 * sfpmem::DEFAULT — the implied/default format the producing engine left in the register-file
 * format config (ISA: HW derives it from ALU_FORMAT_SPEC_REG / ACC_CTRL).
 *
 * @tparam FMT: Data format to map
 * @return sfpmem type parameter for FMT, or sfpmem::DEFAULT for formats with no dedicated mode.
 * @note Runtime equivalent: @ref _sfpu_sfpmem_type_. Keep both in sync when adding a format.
 */
template <DataFormat FMT>
inline constexpr std::uint32_t _sfpu_sfpmem_type_()
{
    if constexpr (FMT == DataFormat::Float16)
    {
        return ckernel::p_sfpu::sfpmem::FP16A;
    }
    else if constexpr (FMT == DataFormat::Float16_b)
    {
        return ckernel::p_sfpu::sfpmem::FP16B;
    }
    else if constexpr (FMT == DataFormat::Float32 || FMT == DataFormat::Tf32)
    {
        return ckernel::p_sfpu::sfpmem::FP32;
    }
    else if constexpr (FMT == DataFormat::Int32)
    {
        return ckernel::p_sfpu::sfpmem::INT32;
    }
    else if constexpr (FMT == DataFormat::Int16)
    {
        return ckernel::p_sfpu::sfpmem::INT16;
    }
    else if constexpr (FMT == DataFormat::Int8)
    {
        return ckernel::p_sfpu::sfpmem::INT8;
    }
    else if constexpr (FMT == DataFormat::UInt8)
    {
        return ckernel::p_sfpu::sfpmem::UINT8;
    }
    else if constexpr (FMT == DataFormat::UInt16)
    {
        return ckernel::p_sfpu::sfpmem::UINT16;
    }
    else
    {
        // No dedicated SFPU mode (fp8, MX block formats, 4-bit ints): fall back to the implied/
        // default register-file format. Matches the runtime overload's default case.
        return ckernel::p_sfpu::sfpmem::DEFAULT;
    }
}

/**
 * @brief Runtime counterpart to _sfpu_sfpmem_type_<FMT>() — runtime sfpmem type parameter from DataFormat.
 *
 * Use for any DataFormat-driven path (unpack dst, pack src, reg_data_format, etc.). Unknown
 * values return sfpmem::DEFAULT (ISA: HW may derive format from ALU_FORMAT_SPEC_REG / ACC_CTRL).
 * When adding a format, update this switch and the template above together.
 *
 * @param fmt: Data format to map
 * @return sfpmem type parameter, or sfpmem::DEFAULT for unknown formats.
 */
inline std::uint32_t _sfpu_sfpmem_type_(DataFormat fmt)
{
    switch (fmt)
    {
        case DataFormat::Float16:
            return ckernel::p_sfpu::sfpmem::FP16A;
        case DataFormat::Float16_b:
            return ckernel::p_sfpu::sfpmem::FP16B;
        case DataFormat::Float32:
        case DataFormat::Tf32:
            return ckernel::p_sfpu::sfpmem::FP32;
        case DataFormat::Int32:
            return ckernel::p_sfpu::sfpmem::INT32;
        case DataFormat::Int16:
            return ckernel::p_sfpu::sfpmem::INT16;
        case DataFormat::Int8:
            return ckernel::p_sfpu::sfpmem::INT8;
        case DataFormat::UInt8:
            return ckernel::p_sfpu::sfpmem::UINT8;
        case DataFormat::UInt16:
            return ckernel::p_sfpu::sfpmem::UINT16;
        default:
            return ckernel::p_sfpu::sfpmem::DEFAULT;
    }
}

/**
 * @brief Same as _sfpu_sfpmem_type_(DataFormat) for raw enum underlying values (e.g. UInt16 = 130).
 *
 * @param data_format_raw: Underlying integer value of a DataFormat enumerator
 * @return sfpmem type parameter, or sfpmem::DEFAULT for unknown formats.
 */
inline std::uint32_t _sfpu_sfpmem_type_(std::uint32_t data_format_raw)
{
    return _sfpu_sfpmem_type_(static_cast<DataFormat>(data_format_raw));
}
