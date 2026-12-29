// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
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

// Whole operand tile as one source bank (SrcDvalid::PerTile): x_end spans every face, so one UNPACR reads the tile.
constexpr hal::unpack::Transfer unpack_tile()
{
    return {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};
}

// One face of a tile that shares one source bank: channel-0 Z picks the next L1 face, channel-1 Z the next 16 source rows.
constexpr hal::unpack::Transfer unpack_face_of_tile(const std::uint8_t z_increment, const hal::unpack::SrcHandoff handoff)
{
    return {
        .increments = {.channel0 = {.z = z_increment}, .channel1 = {.z = 1}},
        .handoff    = handoff,
    };
}

inline constexpr hal::Operation unpack_srca_tile = hal::unpack::Unpacker0.operation().transfer<unpack_tile()>();
inline constexpr hal::Operation unpack_srcb_tile = hal::unpack::Unpacker1.operation().transfer<unpack_tile()>();

// SrcA face (channel-0 Z) counter to 1, i.e. the top of the next column of faces.
inline constexpr hal::Operation setadc_srca_z1 = adc::AddrCounter {.channel0 = {.z = 1}}.for_clients<adc::Client::Unpacker0>().operation();
// SrcB face counter back to 0.
inline constexpr std::uint32_t setadc_srcb_z0 = adc::AddrCounter {.channel0 = {.z = 0}}.for_clients<adc::Client::Unpacker1>().operation();

/**
 * @brief Program the MOP that unpacks one tile of 16-row faces as one bank of SrcA and one of SrcB (SrcDvalid::PerTile).
 *
 * Without transpose one UNPACR per source reads the tile. With transpose SrcA is read face by face into one bank, because
 * the within-face transpose works on one face, and the bank is handed over with the last face.
 *
 * @param transpose_of_faces: Whether to transpose faces (reorder faces 0,2,1,3)
 * @param within_face_16x16_transpose: Whether each SrcA face is transposed
 * @param tensor_shape: Tensor shape of both sources
 */
inline void program_unpack_AB_per_tile_mop(const bool transpose_of_faces, const bool within_face_16x16_transpose, const ckernel::TensorShape tensor_shape)
{
    using hal::unpack::SrcHandoff;
    if (!transpose_of_faces && !within_face_16x16_transpose)
    {
        hal::mop::program(hal::mop::loop(1, hal::mop::loop(1, unpack_srca_tile, unpack_srcb_tile)));
        return;
    }

    static constexpr hal::Operation srca_next_face = hal::unpack::Unpacker0.operation().transfer<unpack_face_of_tile(1, SrcHandoff::Keep)>();
    static constexpr hal::Operation srca_face_down = hal::unpack::Unpacker0.operation().transfer<unpack_face_of_tile(2, SrcHandoff::Keep)>();
    static constexpr hal::Operation srca_last_face = hal::unpack::Unpacker0.operation().transfer<unpack_face_of_tile(1, SrcHandoff::FlipAndSetDataValid)>();

    // Faces 0, 2, 1, 3 for a 2x2 transpose of faces; face order is L1 order otherwise.
    const bool reorder_faces      = transpose_of_faces && tensor_shape.num_faces_c_dim > 1;
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    // The SrcB tile, one UNPACR per SrcA face, and the step to the second column of faces.
    const hal::replay::BufferRange replay_range {0 /*start*/, 1 + num_faces + (reorder_faces ? 1u : 0u)};
    hal::replay::record(
        replay_range,
        [num_faces, reorder_faces]
        {
            hal::run(unpack_srcb_tile);
            for (std::uint32_t face = 0; face + 1 < num_faces; ++face)
            {
                if (!reorder_faces)
                {
                    hal::run(srca_next_face);
                    continue;
                }
                hal::run(srca_face_down);
                if (face == 1)
                {
                    hal::run(setadc_srca_z1);
                }
            }
            hal::run(srca_last_face);
        });
    hal::mop::program(hal::mop::loop(1, hal::mop::loop(1, hal::replay::get_operation(replay_range))));
}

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
 * @tparam src_dvalid: Source hand-off, values = <PerFace/PerTile>. PerTile (no broadcast only) hands a tile of 16-row faces
 * to math as one bank of each source; shorter faces are always handed over one by one. Must match the math init and execute.
 * @param transpose_of_faces: Whether to transpose faces (reorder faces 0,2,1,3)
 * @param tensor_shape_a: Tensor shape of source A
 * @param tensor_shape_b: Tensor shape of source B
 */
template <BroadcastType BType = BroadcastType::NONE, SrcDvalid src_dvalid = SrcDvalid::PerFace>
inline void _llk_unpack_AB_mop_config_(
    const bool transpose_of_faces,
    const ckernel::TensorShape tensor_shape_a,
    const ckernel::TensorShape tensor_shape_b,
    [[maybe_unused]] const bool within_face_16x16_transpose = false)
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
        if constexpr (src_dvalid == SrcDvalid::PerTile)
        {
            if (tensor_shape_a.face_r_dim == FACE_R_DIM)
            {
                hal_lib::program_unpack_AB_per_tile_mop(transpose_of_faces, within_face_16x16_transpose, tensor_shape_a);
                return;
            }
        }
        LLK_ASSERT(tensor_shape_b.total_num_faces() >= tensor_shape_a.total_num_faces(), "SrcB needs a face for every SrcA face");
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
    }
}

/**
 * @brief Initialize unpacker to unpack two source operands A and B into SrcA and SrcB registers
 *
 * Configures two-operand unpacking with optional broadcast and transpose. A reads full faces; B reads the rows
 * set by @ref _llk_unpack_AB_srcb_face_r_dim_.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam src_dvalid: Source hand-off, values = <PerFace/PerTile>. PerTile (no broadcast only) hands a tile of 16-row faces
 * to math as one bank of each source; shorter faces are always handed over one by one. Must match the math init and execute.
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
template <BroadcastType BType = BroadcastType::NONE, SrcDvalid src_dvalid = SrcDvalid::PerFace>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape_a, const ckernel::TensorShape tensor_shape_b, const ckernel::Transpose transpose)
{
    namespace adc = hal::counters::adc;
    namespace cfg = hal::cfg;

    // TODO: Remove this assert after testing >4 num_faces because there is no reason to limit this for non-broadcast versions
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_init_", tensor_shape_a);
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_AB_init_", tensor_shape_b);
    const bool within_face_16x16_transpose = transpose == ckernel::Transpose::IntraFace || transpose == ckernel::Transpose::Both;
    const bool transpose_of_faces          = transpose == ckernel::Transpose::InterFace || transpose == ckernel::Transpose::Both;
    // transpose within the face
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(within_face_16x16_transpose);

    if constexpr (src_dvalid == SrcDvalid::PerTile)
    {
        static_assert(BType == BroadcastType::NONE, "SrcDvalid::PerTile supports BroadcastType::NONE only");
        if (tensor_shape_a.face_r_dim == FACE_R_DIM)
        {
            // B is always read as a whole tile. A transposed A is still read face by face, into one bank.
            LLK_ASSERT(tensor_shape_b.face_r_dim == FACE_R_DIM, "SrcB needs as many rows per face as SrcA");
            const std::uint32_t tile_x_end = tensor_shape_a.total_num_faces() * FACE_R_DIM * FACE_C_DIM - 1;
            const std::uint32_t srca_x_end = transpose == ckernel::Transpose::None ? tile_x_end : FACE_R_DIM * FACE_C_DIM - 1;
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = srca_x_end}}.for_clients<adc::Client::Unpacker0>());
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = tile_x_end}}.for_clients<adc::Client::Unpacker1>());
            _llk_unpack_AB_mop_config_<BType, src_dvalid>(transpose_of_faces, tensor_shape_a, tensor_shape_b, within_face_16x16_transpose);
            return;
        }
    }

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

    _llk_unpack_AB_mop_config_<BType, src_dvalid>(transpose_of_faces, tensor_shape_a, tensor_shape_b, within_face_16x16_transpose);
}

/**
 * @brief Initialize unpacker for operands A and B that share one tensor shape.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam src_dvalid: Source hand-off, values = <PerFace/PerTile>. PerTile (no broadcast only) hands a tile of 16-row faces
 * to math as one bank of each source; shorter faces are always handed over one by one. Must match the math init and execute.
 * @param tensor_shape: Tensor shape of both sources (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
 * @param transpose: Transpose mode for SrcA face order and/or within-face transpose, values = <None/IntraFace/InterFace/Both>
 * @note Calls the two-shape @ref _llk_unpack_AB_init_; its notes apply.
 * @ref _llk_unpack_AB_ is the matching execute call.
 */
template <BroadcastType BType = BroadcastType::NONE, SrcDvalid src_dvalid = SrcDvalid::PerFace>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape, const ckernel::Transpose transpose)
{
    _llk_unpack_AB_init_<BType, src_dvalid>(tensor_shape, tensor_shape, transpose);
}

/**
 * @brief Initialize unpacker to unpack operands A and B with no transpose.
 *
 * Convenience overload that forwards to the transpose-aware init with @ref ckernel::Transpose::None.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam src_dvalid: Source hand-off, values = <PerFace/PerTile>. PerTile (no broadcast only) hands a tile of 16-row faces
 * to math as one bank of each source; shorter faces are always handed over one by one. Must match the math init and execute.
 * @param tensor_shape: Tensor shape describing tile dimensions (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
 * @note Calls the two-shape @ref _llk_unpack_AB_init_; its notes apply.
 * @ref _llk_unpack_AB_ is the matching execute call.
 */
template <BroadcastType BType = BroadcastType::NONE, SrcDvalid src_dvalid = SrcDvalid::PerFace>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    _llk_unpack_AB_init_<BType, src_dvalid>(tensor_shape, ckernel::Transpose::None);
}

/**
 * @brief Initialize unpacker to unpack operands A and B with a boolean transpose flag.
 *
 * Convenience overload taking an integer flag: nonzero selects @ref ckernel::Transpose::Both,
 * zero selects @ref ckernel::Transpose::None.
 *
 * @tparam BType: Broadcast type for source B, values = <NONE/COL/ROW/SCALAR>
 * @tparam src_dvalid: Source hand-off, values = <PerFace/PerTile>. PerTile (no broadcast only) hands a tile of 16-row faces
 * to math as one bank of each source; shorter faces are always handed over one by one. Must match the math init and execute.
 * @param tensor_shape: Tensor shape describing tile dimensions (face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
 * @param transpose: Nonzero to enable both inter-face and within-face transpose, zero for none.
 * @note Calls the two-shape @ref _llk_unpack_AB_init_; its notes apply.
 * @ref _llk_unpack_AB_ is the matching execute call.
 */
template <BroadcastType BType = BroadcastType::NONE, SrcDvalid src_dvalid = SrcDvalid::PerFace>
inline void _llk_unpack_AB_init_(const ckernel::TensorShape tensor_shape, const std::uint32_t transpose)
{
    _llk_unpack_AB_init_<BType, src_dvalid>(tensor_shape, transpose > 0 ? ckernel::Transpose::Both : ckernel::Transpose::None);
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

template <BroadcastType BType = BroadcastType::NONE>
inline void _llk_unpack_AB_(
    const std::uint32_t address_a,
    std::uint32_t address_b,
    [[maybe_unused]] const std::uint32_t bcast_row_idx = 0,
    [[maybe_unused]] const std::uint32_t srcb_format   = 0)
{
    namespace sync = hal::sync;

    // Contexts in use. The load takes several cycles to return, so issue it before work that does not depend on it. Only
    // this thread acquires contexts, so by the time the count is used it can only be too high.
    // Do not add another semaphore read before the wait below uses this value: a TRISC that starts a second semaphore
    // load while one is pending can hang.
    std::uint32_t contexts_in_use = sync::semaphore::read<hal_lib::UNPACK_SYNC_SEM>();

    // Reset Z and W of both unpackers, channels 0 and 1. Scalar broadcast does it after the wait, which is
    // faster for it when the packer is nearly the limit; for column and row broadcast that position is slower.
    if constexpr (BType != BroadcastType::SCALAR)
    {
        hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}
                                    .for_clients<hal::counters::adc::Client::Unpacker0, hal::counters::adc::Client::Unpacker1>()>();
    }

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
    while (contexts_in_use >= 2)
    {
        contexts_in_use = sync::semaphore::read<hal_lib::UNPACK_SYNC_SEM>();
    }

    if constexpr (BType == BroadcastType::SCALAR)
    {
        hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}
                                    .for_clients<hal::counters::adc::Client::Unpacker0, hal::counters::adc::Client::Unpacker1>()>();
    }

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
}
