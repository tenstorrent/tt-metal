// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../../common/tensor_shape.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"
#include "tensor_shape_coverage_unpack.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib::unpack_tilize
{

inline constexpr hal::unpack::Transfer unpack_srca_desc {.increments = {.channel0 = {.z = 1}}, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};
inline constexpr hal::unpack::Transfer unpack_srca_z11 {.increments = {.channel0 = {.z = 1}, .channel1 = {.z = 1}}, .handoff = hal::unpack::SrcHandoff::Keep};
// Same with Set Dvalid: flips the SrcA bank, handing the tile to math.
inline constexpr hal::unpack::Transfer unpack_srca_z11_dvalid {
    .increments = {.channel0 = {.z = 1}, .channel1 = {.z = 1}}, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};
// One 1x16 row to SrcA
inline constexpr hal::unpack::Transfer unpack_srca_row {.increments = {.channel1 = {.y = 1}}, .handoff = hal::unpack::SrcHandoff::Keep};
// Narrow tilize: last row of the top face, CH1_Z+=1 moves to the next 16-row face slot
inline constexpr hal::unpack::Transfer unpack_srca_row_next_face {.increments = {.channel1 = {.z = 1}}, .handoff = hal::unpack::SrcHandoff::Keep};
// Narrow tilize: last row of the bottom face, no counter increment (dest unpack completes through unpack_to_dest_tile_done)
inline constexpr hal::unpack::Transfer unpack_srca_row_last {.handoff = hal::unpack::SrcHandoff::Keep};
// Same with Set Dvalid: flips the SrcA bank, handing the tile to math
inline constexpr hal::unpack::Transfer unpack_srca_row_last_dvalid {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid};

// SrcA unpacker Ch0.Y and Ch1.Y counters
inline constexpr hal::counters::adc::AddrCounter unpA_y_counters =
    hal::counters::adc::AddrCounter {.channel0 = {.y = 0}, .channel1 = {.y = 0}}.for_clients<hal::counters::adc::Client::Unpacker0>();

inline constexpr std::uint32_t unpack_srca         = hal::unpack::Unpacker0.operation().transfer<unpack_srca_desc>();
inline constexpr std::uint32_t unpack_srca_to_dest = hal::unpack::Unpacker0.operation().transfer<unpack_srca_z11>();

inline constexpr hal::Operation unpack_srcb_set_dvalid =
    hal::unpack::Unpacker1.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();

// Write the unpack config word 0 (THCON_SEC0_REG2 word 0) through GPR TMP0:
inline void write_unpack_config_word0(const std::uint32_t word)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    hal::scalar::set(hal::gpr<p_gpr_unpack::TMP0>(), word);
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Out_data_format, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TMP0>());
}

// Write SCRATCH_SEC0_val (the CFGSHIFTMASK increment) through GPR TMP0, as write_unpack_config_word0.
inline void write_scratch_sec0(const std::uint32_t value)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    hal::scalar::set(hal::gpr<p_gpr_unpack::TMP0>(), value);
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TMP0>());
}

// Add SCRATCH_SEC0_val to the L1 base address of the active unpack context. CFGSHIFTMASK's target is
// an instruction immediate, so the variant is picked per context.
inline void add_scratch_to_active_base_address()
{
    namespace cfg = hal::cfg;
    if (0 == unp_cfg_context)
    {
        cfg::add_scratch<cfg::Thcon[cfg::Reg3].Base_address, cfg::Sec::S0, cfg::ScratchSec::Thread>();
    }
    else
    {
        cfg::add_scratch<cfg::Thcon[cfg::Reg3].Base_cntx1_address, cfg::Sec::S0, cfg::ScratchSec::Thread>();
    }
}

// Entry into the unpack-to-dest bracket. Kept inline: an out-of-line call adds a fixed cost to every
// unpack-to-dest tile, which outweighs the loop-prologue constants GCC hoists for the other tilize paths.
inline void enter_unpack_to_dest(const std::uint32_t context_id)
{
    hal_lib::set_unpack_to_dest_write_addr(context_id);
    hal_lib::wait_for_dest_available();
}

} // namespace hal_lib::unpack_tilize

/**
 * @brief Program the row-wise MOP shared by narrow tilize and tilize-A-with-unpack-B.
 *
 * Each replay iteration unpacks one 1x16 row into Ch1.Y of SrcA (or dest, which shares the SrcA
 * unpacker and encoding) and advances the active context's L1 base address by SCRATCH_SEC0_val.
 * The execute path supplies the last row of each face separately.
 * @note Run it with @ref _llk_unpack_tilize_run_rowwise_mop_ so the replay matches the active context.
 */
inline void _llk_unpack_tilize_rowwise_mop_config_()
{
    constexpr std::uint32_t replay_buf_run_len  = 6;
    constexpr std::uint32_t replay_buf_half_len = replay_buf_run_len >> 1;

    namespace cfg = hal::cfg;
    static_assert(replay_buf_run_len == 6 && replay_buf_half_len == 3, "replay ranges below assume a 6-instruction buffer");
    constexpr hal::replay::BufferRange replay_all {0 /*start*/, replay_buf_run_len};
    constexpr hal::replay::BufferRange replay_cntx0 {0 /*start*/, replay_buf_half_len};
    constexpr hal::replay::BufferRange replay_cntx1 {replay_buf_half_len /*start*/, replay_buf_half_len};

    hal::replay::record<replay_all>(
        []
        {
            // Unpacks 1x16 row of datums to SrcA
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_row>();

            // THCON_SEC0_REG3_Base_address_ADDR32 =  THCON_SEC0_REG3_Base_address_ADDR32 +  SCRATCH_SEC0_val_ADDR32
            cfg::add_scratch<cfg::Thcon[cfg::Reg3].Base_address, cfg::Sec::S0, cfg::ScratchSec::Thread, cfg::WrcfgCompletion::Wait>();

            // Unpacks 1x16 row of datums to SrcA
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_row>();

            // THCON_SEC0_REG3_Base_cntx1_address_ADDR32 =  THCON_SEC0_REG3_Base_cntx1_address_ADDR32 +  SCRATCH_SEC0_val_ADDR32
            cfg::add_scratch<cfg::Thcon[cfg::Reg3].Base_cntx1_address, cfg::Sec::S0, cfg::ScratchSec::Thread, cfg::WrcfgCompletion::Wait>();
        });

    // Template 0, no SrcB, no halo: A0 runs when context is 0 (mask bit clear), SkipA0 when context is 1 (mask bit set).
    hal::mop::program(hal::mop::foreach_mask_bit(
        hal::mop::if_clear(hal::replay::get_operation<replay_cntx0>()), hal::mop::otherwise(hal::replay::get_operation<replay_cntx1>())));
}

/**
 * @brief Run num_rows iterations of the row-wise MOP in the active unpack context.
 *
 * @param num_rows: Rows to unpack, valid values = <1..16> (one zmask bit per iteration).
 */
inline void _llk_unpack_tilize_run_rowwise_mop_(const std::uint32_t num_rows)
{
    // A clear zmask bit runs the A0 slot (context-0 replay); a set bit runs the skip slot (context-1 replay).
    constexpr std::uint32_t cntx0_zmask = 0;
    constexpr std::uint32_t cntx1_zmask = 0xffff;
    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run(num_rows, unp_cfg_context == 0 ? cntx0_zmask : cntx1_zmask);
}

/**
 * @brief Program the unpacker MOP for the non-8-bit tilize path (Blackhole whole-tile workaround).
 *
 * Selects between unpacking to SrcA (with a SrcB dvalid NOP) or straight to dest. 8-bit formats
 * use the inline 2-context path in @ref _llk_unpack_tilize_ instead (no MOP).
 *
 * @param unpack_to_dest: Unpack directly into the dest register (32-bit datums).
 */
inline void _llk_unpack_tilize_mop_config_(const bool unpack_to_dest = false)
{
    // SrcB SET_DVALID + UNP_ZEROSRC: math's ELWADD branch (FP32 dest-accumulate) reads SrcB,
    // so it must be both dvalid and zeroed. MOVA2D branch ignores it (harmless handshake).
    // Unpack to dest: no start op (NOP).
    hal::mop::program(hal::mop::loop(
        1 /*outerloop*/,
        unpack_to_dest ? hal::nop::thread_operation() : hal_lib::unpack_tilize::unpack_srca,
        hal::mop::loop(1 /*innerloop*/, unpack_to_dest ? hal_lib::unpack_tilize::unpack_srca_to_dest : hal_lib::unpack_tilize::unpack_srcb_set_dvalid)));
}

/**
 * @brief Initialize the unpacker for a tilize operation.
 *
 * Disables haloize mode, writes unpack config word 0 (output format, throttle), decides whether
 * 32-bit datums must be unpacked to dest, and:
 *   - 8-bit formats: enables tileize mode with the block-row shift amount, programs the 1x16 face
 *     x_dim per context and (for num_faces==4) the SCRATCH_SEC0_val preload used by the inline
 *     CFGSHIFTMASK. No MOP is programmed; the UNPACR sequence is issued inline by @ref _llk_unpack_tilize_.
 *   - non-8-bit narrow tiles (32x16: two 16x16 faces): leaves tileize mode off (tileize_mode = 0,
 *     shift_amount = 0), sets SrcA x_end to one 1x16 row and the SrcA Y stride, preloads the dense
 *     block-row pitch into SCRATCH_SEC0_val, and programs the row-wise replay template via
 *     @ref _llk_unpack_tilize_rowwise_mop_config_, used for both SrcA and direct-to-dest unpacking.
 *     Block-float source formats are rejected (asserted).
 *   - other non-8-bit formats: enables tileize mode with the block-row shift amount, programs the
 *     whole-tile x_dim/z_dim descriptor state and the MOP template via @ref _llk_unpack_tilize_mop_config_
 *     (Blackhole workaround).
 *
 * @param unpack_src_format: Source data format of the operand in L1.
 * @param unpack_dst_format: Destination data format the operand is converted to.
 * @param ct_dim: Number of column tiles in the block, used to size the column dimension.
 * @param tensor_shape: Tile geometry. Supported: 32x32, 16x32, 1/2/4/8x32 and 32x16 (narrow: one column of two
 *        16x16 faces; not on the 8-bit path, asserted).
 * @note Asserts 2 or 4 faces (16x16 is not implemented) and face_r_dim < 16 only on 1/2/4/8x32.
 * @note Call @ref _llk_unpack_tilize_uninit_ to restore the modified tile-descriptor state.
 * @ref _llk_unpack_tilize_ is the matching execute call.
 * @ref _llk_math_eltwise_unary_datacopy_init_ (A2D, PackMode::Tilize) is the matching init on the math thread.
 */
inline void _llk_unpack_tilize_init_(
    const std::uint32_t unpack_src_format   = 0,
    const std::uint32_t unpack_dst_format   = 0,
    const std::uint32_t ct_dim              = 0,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_ASSERT(tensor_shape.face_r_dim == FACE_R_DIM || tensor_shape.num_faces_r_dim == 1, "tilize supports face_r_dim < 16 only on 1/2/4/8x32 tiles");
    LLK_ASSERT(ckernel::is_valid_face_r_dim(tensor_shape.face_r_dim), "face_r_dim must be 1, 2, 4, 8, or 16 for tilize");
    LLK_ASSERT(tensor_shape.total_num_faces() == 2 || tensor_shape.total_num_faces() == 4, "num_faces must be 2 or 4 for tilize");
    LLK_ASSERT(tensor_shape.num_faces_c_dim == 2 || tensor_shape.total_num_faces() == 2, "A narrow tilize tile has exactly two vertically stacked faces");
    LLK_ASSERT(tensor_shape.num_faces_c_dim == 2 || tensor_shape.face_r_dim == FACE_R_DIM, "A narrow tilize tile (32x16) has full 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_tilize_init_", tensor_shape);
    const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    const bool narrow_tile         = (tensor_shape.num_faces_c_dim == 1);

    namespace cfg          = hal::cfg;
    namespace adc          = hal::counters::adc;
    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;
    constexpr auto R5      = cfg::Thcon[cfg::Reg5];
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];

    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0, 0>();

    // Program Ch1.Z stride from unpack_dst_format's datum size, required by the
    // UNPACR AddrMode 0b00010001 used on the 8-bit tilize path.
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Zstride, cfg::Sec::S0>(canonical_unpA_z_stride(unpack_dst_format));

    // Clear Ch1.X and Ch1.Y start-counts once at init. Regular tilize's UNPACRs never increment
    // them, while the narrow row-wise execute path resets Y for every tile and face. With X/Y at 0,
    // their strides multiply out of the write address and need not otherwise be programmed here.
    adc::set<adc::AddrCounter {.channel0 = {.x = 0, .y = 0}, .channel1 = {.x = 0, .y = 0}}.for_clients<adc::Client::Unpacker0>()>();

    // Z_dim = num_faces, the per-operand baseline. The non-8-bit branch below overwrites it with 1,
    // and that is the write the teardown reverts.
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.ZDim, cfg::Sec::S0>(num_faces);

    const std::uint32_t block_c_dim = ct_dim * (narrow_tile ? FACE_C_DIM : TILE_C_DIM);

    // In case of 32-bit numbers, we have to unpack into dest register
    // For integers, always unpack to dest. For Float32, only if unpack_dst_format is Float32 (lossless tilize mode)
    auto unpack_source_format = static_cast<DataFormat>(unpack_src_format);
    auto unpack_dest_format   = static_cast<DataFormat>(unpack_dst_format);

    const bool unpack_to_dest =
        (unpack_source_format == DataFormat::UInt32) || (unpack_source_format == DataFormat::Int32) || (unpack_dest_format == DataFormat::Float32);

    LLK_ASSERT(
        is_unpacker_format_conversion_supported_dest(static_cast<DataFormat>(unpack_src_format), static_cast<DataFormat>(unpack_dst_format), unpack_to_dest),
        "Unsupported unpacker format conversion.");

    // Set face dim
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = face_r_dim * FACE_C_DIM - 1}}.for_clients<adc::Client::Unpacker0>());

    const bool is_8bit_format        = IS_8BIT_FORMAT(unpack_src_format);
    const std::uint32_t shift_amount = (SCALE_DATUM_SIZE(unpack_src_format, block_c_dim)) >> 4;

    // Override default settings to enable tilize mode
    unpack_config_u config   = {0};
    config.f.out_data_format = unpack_dst_format;
    config.f.throttle_mode   = 2;
    config.f.tileize_mode    = narrow_tile ? 0 : 1;
    config.f.shift_amount    = narrow_tile ? 0 : shift_amount;

    hal_lib::unpack_tilize::write_unpack_config_word0(config.val[0]);
    if (is_8bit_format)
    {
        LLK_ASSERT(!narrow_tile, "8-bit tilize narrow_tile not supported");
        LLK_ASSERT(!unpack_to_dest, "8-bit tilize unpack_to_dest not supported");

        // x_dim per context = FACE_C_DIM (1x16 face read). FACE_DIM_1x16 holds
        // FACE_C_DIM packed in both halfwords, so a 32b WRCFG programs both cntx0 and cntx1.
        cfg::write<cfg::Access::TensixCfgUnit, R5.Tile_x_dim_cntx0, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr_unpack::FACE_DIM_1x16>());

        // SCRATCH_SEC0_val is the increment CFGSHIFTMASK adds to Base_address between
        // top and bottom face pairs. Only used when num_faces==4 (top pair to bottom pair).
        // For num_faces==2 (top pair only) no CFGSHIFTMASK fires, so the preload is skipped.
        //   bot_face_offset = shift_amount * face_r_dim       (in 16B words, jump from top to bottom faces)
        //   -2 compensates for Z=2 L1 offset (Z * XDim * DatumSize = 2 * 16 * 1 = 32 bytes = 2 16B-words)
        if (num_faces == 4)
        {
            const std::uint32_t base_address_increment = shift_amount * face_r_dim - 2;
            hal_lib::unpack_tilize::write_scratch_sec0(base_address_increment);
        }
    }
    else if (narrow_tile)
    {
        // A narrow tile is stored as a column of 16-wide faces with a full block-row pitch.
        // CFGSHIFTMASK advances L1 by one dense block row after each 1x16 read, for both SrcA and
        // direct-to-dest unpacks.
        // The row replay steps through dense datums only; it has no step over a block-float
        // format's shared-exponent section.
        LLK_ASSERT(!IS_BFP_FORMAT(unpack_src_format), "Narrow tilize does not support block-float source formats");
        hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(1);
        cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Ystride, cfg::Sec::S0>(canonical_unpA_y_stride(unpack_dst_format));
        _llk_unpack_tilize_rowwise_mop_config_();

        // datum_size_in_bytes counts Tf32 as its 4-byte L1 container; SCALE_DATUM_SIZE (shift_amount) counts it as 1.
        const std::uint32_t row_stride_16b = (block_c_dim * datum_size_in_bytes(unpack_src_format)) >> 4;
        hal_lib::unpack_tilize::write_scratch_sec0(row_stride_16b);
    }
    else
    {
        // Whole-tile unpacking (non-8-bit BH workaround): x_dim covers the entire tile, z_dim=1
        const std::uint32_t Tile_x_dim     = face_r_dim * num_faces * FACE_C_DIM;
        constexpr std::uint32_t Tile_z_dim = 1;
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<R5.Tile_x_dim_cntx0, cfg::Sec::S0>(Tile_x_dim), cfg::set<R5.Tile_x_dim_cntx1, cfg::Sec::S0>(Tile_x_dim));
        // Set x-dim to cover entire tile (face_r_dim * num_faces * FACE_C_DIM)
        cfg::write<cfg::Access::TensixCfgUnit, TileDsc.XDim, cfg::Sec::S0>(Tile_x_dim);
        // Set z-dim to 1 as X dim is set to cover the entire tile, so no need to iterate over faces.
        cfg::write<cfg::Access::TensixCfgUnit, TileDsc.ZDim, cfg::Sec::S0, Tile_z_dim>();

        // Set x-end for Unpackers to (face_r_dim * num_faces * FACE_C_DIM - 1)
        adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = Tile_x_dim - 1}}.for_clients<adc::Client::Unpacker0>());

        _llk_unpack_tilize_mop_config_(unpack_to_dest);
    }
}

/**
 * @brief Unpack and tilize a tile from L1 into SrcA or the dest register.
 *
 * Computes the L1 base address for the selected column tile and unpacks it into SrcA.
 *   - 8-bit formats: issues an inline 2-context UNPACR sequence (2 UNPACRs for num_faces=2, or
 *     4 UNPACRs + CFGSHIFTMASK for num_faces=4) plus a SrcB SET_DVALID + UNP_ZEROSRC handshake.
 *     Emits 1 DVALID per tile. No MOP; `face_r_dim` is not consumed by the sequence itself
 *     (already programmed via init's SCRATCH_SEC0_val preload) but drives the init-time preload.
 *   - non-8-bit narrow tiles: replays the row-wise MOP for the two vertically stacked faces.
 *   - other non-8-bit formats: runs the whole-tile MOP programmed at init, and — when unpacking
 *     32-bit datums to dest — manages the dest write address and completion handshake.
 *
 * Wormhole's block_ct_dim is folded into Blackhole's init-time ct_dim/L1 stride programming, so
 * execute only needs tile_index. Similarly, init consumes num_faces to configure the 8-bit inline
 * sequence or whole-tile descriptor; the narrow geometry is defined as exactly two faces.
 *
 * @param base_address: L1 base address of the source tile buffer.
 * @param tile_index: Column tile index selecting which tile to unpack.
 * @param unpack_src_format: Source data format of the operand in L1.
 * @param unpack_dst_format: Destination data format the operand is converted to.
 * @param tensor_shape: Tile geometry, the same as passed to @ref _llk_unpack_tilize_init_.
 * @note Call @ref _llk_unpack_tilize_init_ before this function, and
 *       @ref _llk_unpack_tilize_uninit_ after it to restore modified state.
 */
inline void _llk_unpack_tilize_(
    const std::uint32_t base_address,
    const std::uint32_t tile_index,
    std::uint32_t unpack_src_format         = 0,
    std::uint32_t unpack_dst_format         = 0,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_tilize_", tensor_shape);
    const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    const bool narrow_tile         = (tensor_shape.num_faces_c_dim == 1);
    LLK_ASSERT(num_faces == 2 || num_faces == 4, "num_faces must be 2 or 4 for tilize");
    LLK_ASSERT(!narrow_tile || num_faces == 2, "A narrow tilize tile has exactly two vertically stacked faces");
    LLK_ASSERT(!narrow_tile || face_r_dim == FACE_R_DIM, "A narrow tilize tile (32x16) has full 16-row faces");
    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;
    // Z/W counters on UNP_A for both channels
    constexpr adc::AddrCounter clear_zw = adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0>();

    // In case of 32-bit numbers, we have to unpack into dest register
    // For integers, always unpack to dest. For Float32, only if unpack_dst_format is Float32 (lossless tilize mode)
    auto unpack_source_format = static_cast<DataFormat>(unpack_src_format);
    auto unpack_dest_format   = static_cast<DataFormat>(unpack_dst_format);

    const bool unpack_to_dest =
        (unpack_source_format == DataFormat::UInt32) || (unpack_source_format == DataFormat::Int32) || (unpack_dest_format == DataFormat::Float32);

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    // A narrow column tile is FACE_C_DIM datums wide in L1. Like init's narrow row stride, it uses
    // datum_size_in_bytes so a Tf32 source steps by its 4-byte L1 container.
    std::uint32_t top_face_offset_address =
        narrow_tile ? (tile_index * FACE_C_DIM * datum_size_in_bytes(unpack_src_format)) >> 4 : SCALE_DATUM_SIZE(unpack_src_format, tile_index) << 1;

    // 8-bit path: 2-context inline UNPACR sequence. AddrMode=0b00010001 advances BOTH
    // Ch0.Z (L1 input read) and Ch1.Z (SrcA output write) so face N lands in SrcA rows
    // 16*N..16*N+15 via the Zstride configured by configure_unpack_AB. This relies on
    // SRCA_SET_SetOvrdWithAddr = 1 (letting OutAddr drive the SrcA row directly, without
    // SrcRow being added). Contract: the bit is set to 1 by configure_unpack_AB at unpack
    // init and is the resting state. It is transiently cleared to 0 only by
    // set_unpack_to_dest_write_addr with a paired restore in unpack_to_dest_tile_done. Because this
    // path asserts !unpack_to_dest at init, we can never be inside that transient window
    // on entry -- the bit is guaranteed to be 1. NOTE: future FP8 unpack_to_dest support
    // would enter with the bit cleared and must either restore it explicitly or use a
    // different addressing scheme.
    // The active context selects between REG3_Base_address (cntx0) and REG3_Base_cntx1
    // _address for both the base-address cfg write and the CFGSHIFTMASK target.
    //   num_faces==4: 4 UNPACRs (face 3 with SetDvalid) + CFGSHIFTMASK between top and
    //                 bottom face pairs (Ch1.Z keeps advancing across the CFGSHIFTMASK
    //                 since it touches REG3 only).
    //   num_faces==2: 2 UNPACRs (top pair only, face 1 with SetDvalid). No CFGSHIFTMASK.
    if (IS_8BIT_FORMAT(unpack_src_format))
    {
        const std::uint32_t address = base_address + top_face_offset_address;
        LLK_ASSERT(is_valid_L1_address(address), "L1 base_address must be in valid L1 memory region");

        // Clear Z/W counters on UNP_A for both channels (Ch0 for L1 read, Ch1 for SrcA write)
        adc::set<clear_zw>();

        // Wait for a free context (up to 2 tiles in flight)
        hal_lib::wait_for_next_context(2);

        // Write top-face base address to the active context's REG3
        bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

        // Stall unpacker until pending CFG writes from Trisc have completed
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        if (num_faces == 4)
        {
            // Face 0: Ch0.Z=0, Ch1.Z=0 -> SrcA rows 0..15
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_z11>();
            // Face 1: Ch0.Z=1, Ch1.Z=1 -> SrcA rows 16..31
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_z11>();

            // Shift the active context's Base_address by SCRATCH_SEC0_val (= bot_face_offset - 2
            // in 16B words) so face 2/3 read correctly at Z=2/3 on the L1 side. CFGSHIFTMASK's
            // target is an instruction immediate, so we pick the variant at compile time per context.
            if (0 == unp_cfg_context)
            {
                hcfg::add_scratch<hcfg::Thcon[hcfg::Reg3].Base_address, hcfg::Sec::S0, hcfg::ScratchSec::Thread>();
            }
            else
            {
                hcfg::add_scratch<hcfg::Thcon[hcfg::Reg3].Base_cntx1_address, hcfg::Sec::S0, hcfg::ScratchSec::Thread>();
            }
            // The face 2 UNPACR reads the base the CFGSHIFTMASK just wrote.
            hal::nop::thread();

            // Face 2: Ch0.Z=2, Ch1.Z=2 -> SrcA rows 32..47
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_z11>();
            // Face 3: Ch0.Z=3, Ch1.Z=3 -> SrcA rows 48..63. SetDvalid flips the SrcA bank,
            // handing the full 64-row tile to math.
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_z11_dvalid>();
        }
        else // num_faces == 2: top face pair only, no CFGSHIFTMASK
        {
            // Face 0: Ch0.Z=0, Ch1.Z=0 -> SrcA rows 0..15
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_z11>();
            // Face 1: Ch0.Z=1, Ch1.Z=1 -> SrcA rows 16..31. SetDvalid flips the SrcA bank.
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_z11_dvalid>();
        }

        // SrcB DVALID + UNP_ZEROSRC. Required so math's ELWADD branch (dest_acc=Yes,
        // is_int_fpu_en, or dst==UInt8) sees a zero SrcB; for the MOVA2D branch it's
        // a no-op handshake but kept uniform across formats.
        hal::run(hal_lib::unpack_tilize::unpack_srcb_set_dvalid);

        // T6::SEMGET for context release
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        // Flip to the other context for the next tile
        hal_lib::switch_config_context_branched(unp_cfg_context);
    }
    else
    {
        // Non-8-bit paths share the context handshake and the unpack-to-dest bracket; only the
        // unpack body differs between narrow (row-wise replay) and regular (whole-tile MOP) tiles.
        std::uint32_t address = base_address + top_face_offset_address;
        LLK_ASSERT(is_valid_L1_address(address), "L1 base_address must be in valid L1 memory region");

        // Clear z/w start counters
        adc::set<clear_zw>();
        if (narrow_tile)
        {
            // Start every narrow tile at row zero. Each tile also resets Ch1.Y after its last UNPACR,
            // so this only guards against a preceding op that left Y elsewhere.
            adc::set<hal_lib::unpack_tilize::unpA_y_counters>();
        }

        // Wait for free context
        hal_lib::wait_for_next_context(2);

        // Get tile address
        bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);

        // Trisc::SEMPOST for context acquire
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

        if (__builtin_expect(unpack_to_dest, 0))
        {
            // Unpack to dest
            hal_lib::unpack_tilize::enter_unpack_to_dest(unp_cfg_context);
        }

        // Stall unpacker until pending CFG writes from Trisc have completed
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        if (narrow_tile)
        {
            // Unpack the two vertically stacked narrow faces into one SrcA/dest tile. Advance Ch1.Z
            // between faces so the second face writes at offset 1; CFGSHIFTMASK advances the L1 read.

            // Top face: each replayed row advances Ch1.Y and the L1 base by one dense row.
            _llk_unpack_tilize_run_rowwise_mop_(face_r_dim - 1);
            hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_row_next_face>();

            // The last top-face row does not use the replayed base increment. Apply it here to
            // reach row zero of the bottom face, then restart Ch1.Y in the next 16-row face slot.
            hal_lib::unpack_tilize::add_scratch_to_active_base_address();
            hal::nop::thread();
            adc::set<hal_lib::unpack_tilize::unpA_y_counters>();

            // Bottom face. The last row sets SrcA dvalid; dest unpacks complete through
            // unpack_to_dest_tile_done instead.
            _llk_unpack_tilize_run_rowwise_mop_(face_r_dim - 1);
            if (unpack_to_dest)
            {
                hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_row_last>();
            }
            else
            {
                hal::unpack::Unpacker0.transfer<hal_lib::unpack_tilize::unpack_srca_row_last_dvalid>();
                hal::run(hal_lib::unpack_tilize::unpack_srcb_set_dvalid);
            }
            // The bottom-face rows advanced Ch1.Y to its last row; leave it at zero for the next op.
            adc::set<hal_lib::unpack_tilize::unpA_y_counters>();
        }
        else
        {
            // Regular non-8-bit path: whole-tile unpack via BH workaround configuration.
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }

        if (__builtin_expect(unpack_to_dest, 0))
        {
            // Close the unpack-to-dest section opened by enter_unpack_to_dest above.
            hal_lib::unpack_to_dest_tile_done(unp_cfg_context);
        }

        // T6::SEMGET for context release, after unpack_to_dest_tile_done's config writes so that
        // configure_unpack_AB's wait_for_idle also waits for them
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        // Switch unpacker config context
        hal_lib::switch_config_context_branched(unp_cfg_context);
    }
}

/**
 * @brief Restore unpacker state after a tilize operation.
 *
 * Reverts the config @ref _llk_unpack_tilize_init_ wrote: tile-descriptor Z dim (dropped to 1 by
 * the non-8-bit init path) and X dim (written by that path only, never by the 8-bit one), unpack
 * config word 0 (clearing tilize and haloize mode), Tile_x_dim_cntx0, and the Ch1.Y counter used by
 * the narrow row-wise path. x-start/x-end and the MOP are reprogrammed by the next operation's init,
 * so they are not restored here.
 *
 * @param unpack_dst_format: Destination data format to restore in the unpack config.
 * @param tensor_shape: Tile geometry; total_num_faces() restores the descriptor Z dimension
 *                      (valid values = <1, 2, 4>) and face_r_dim restores the canonical Tile_x_dim.
 * @note Call @ref _llk_unpack_tilize_init_ before this function.
 */
inline void _llk_unpack_tilize_uninit_(const std::uint32_t unpack_dst_format, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_VALIDATE_TENSOR_SHAPE_UNPACK("_llk_unpack_tilize_uninit_", tensor_shape);
    namespace cfg                  = hal::cfg;
    namespace sync                 = hal::sync;
    constexpr auto TileDsc         = cfg::Thcon[cfg::Reg0].TileDescriptor;
    constexpr auto R5              = cfg::Thcon[cfg::Reg5];
    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    const std::uint32_t face_r_dim = tensor_shape.face_r_dim;

    sync::wait::stall<sync::StallTarget::Thcon, sync::StallCondition::Unpacker0Idle | sync::StallCondition::Unpacker1Idle>();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    // X-dim is 0 because Tile_x_dim_cntx0 below is what the unpacker consumes for srcA.
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.ZDim, cfg::Sec::S0>(num_faces);
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.XDim, cfg::Sec::S0, CANONICAL_UNPA_TILE_X_DIM>();

    // Zeroed config clears tileize_mode and haloize_mode along with the rest of word 0.
    unpack_config_u config = {0};

    config.f.out_data_format = unpack_dst_format;
    config.f.throttle_mode   = 2;
    // Load unpack config[0]
    hal_lib::unpack_tilize::write_unpack_config_word0(config.val[0]);
    // canonical_unpA_tile_x_dim_cntx(face_r_dim): the face size in both context halves of the word
    const std::uint32_t face_dim = face_r_dim * FACE_C_DIM;
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<R5.Tile_x_dim_cntx0, cfg::Sec::S0>(face_dim), cfg::set<R5.Tile_x_dim_cntx1, cfg::Sec::S0>(face_dim));
    // Narrow tilize advances Ch1.Y once per row. Its execute already resets Y after each tile; this
    // reset only keeps uninit independent of that.
    hal::counters::adc::set<hal_lib::unpack_tilize::unpA_y_counters>();
    hal::nop::thread();
}

/*************************************************************************
 * LLK UNPACK TILIZE SRC A, UNPACK SRC B
 *************************************************************************/

/**
 * @brief Program the unpacker MOP/replay buffer for tilize-A-with-unpack-B.
 *
 * Programs the shared row-wise MOP (@ref _llk_unpack_tilize_rowwise_mop_config_): one 1x16 row of
 * SrcA at a time, advancing the SrcA L1 base address (per config context) by the programmed column stride.
 *
 * @tparam neginf_srcA: Clear SrcA to negative infinity before unpacking (e.g. for max-reduce).
 * @tparam reload_srcB: Reload SrcB once rather than incrementing its face each step.
 * @tparam zero_srcA: Clear SrcA to zero before unpacking.
 * @tparam zero_srcA_reduce: Clear SrcA to zero before unpacking for a reduce fused with tilize.
 * @param tensor_shape: Operand A tile geometry; feeds the num_faces assert only.
 */
// TODO: add support for all the template parameters
template <bool neginf_srcA = false, std::uint32_t reload_srcB = false, bool zero_srcA = false, bool zero_srcA_reduce = false>
inline void _llk_unpack_tilizeA_B_mop_config_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    // No LLK_VALIDATE_TENSOR_SHAPE_UNPACK on the tilizeA_B path: ttnn pool runs production shapes
    // (operand A min(kh*kw,16)x32, operand B a 1x32 scalar CB) that no tt-llk test exercises.
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    _llk_unpack_tilize_rowwise_mop_config_();
}

/**
 * @brief Initialize the unpacker to tilize operand A while unpacking operand B.
 *
 * Programs the column stride used to advance SrcA's L1 address (via the CFGSHIFTMASK scratch
 * register), sets per-unpacker datum counts (one row for SrcA, full face for SrcB) and SrcA's Y
 * stride, disables face transpose, and programs the tilize-A-B MOP.
 *
 * @tparam neginf_srcA: Clear SrcA to negative infinity before unpacking (e.g. for max-reduce).
 * @tparam reload_srcB: Reload SrcB once rather than incrementing its face each step.
 * @tparam zero_srcA: Clear SrcA to zero before unpacking.
 * @tparam zero_srcA_reduce: Clear SrcA to zero before unpacking for a reduce fused with tilize.
 * @param unpack_src_format: Source data format of operand A in L1.
 * @param unpack_dst_format: Destination data format operand A is converted to.
 * @param ct_dim: Number of column tiles in the block, used to size the column stride.
 * @param tensor_shape_a: Operand A tile geometry. Supported: 32x32, 16x32 and 1/2/4/8x32. Tiles one
 *        face wide (32x16, 16x16) give wrong results and are asserted.
 * @param tensor_shape_b: Operand B tile geometry; only its face_r_dim is used.
 * @note Asserts a 32-wide operand A and face_r_dim < 16 only on 1/2/4/8x32.
 * @note Call @ref _llk_unpack_tilizeA_B_uninit_ to revert the config it writes; it re-asserts the canonical SrcA Y stride.
 * @ref _llk_unpack_tilizeA_B_ is the matching execute call.
 */
template <bool neginf_srcA = false, std::uint32_t reload_srcB = false, bool zero_srcA = false, bool zero_srcA_reduce = false>
inline void _llk_unpack_tilizeA_B_init_(
    const std::uint32_t unpack_src_format,
    const std::uint32_t unpack_dst_format,
    const std::uint32_t ct_dim,
    const ckernel::TensorShape tensor_shape_a = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape tensor_shape_b = ckernel::DEFAULT_TENSOR_SHAPE)
{
    const std::uint32_t num_faces       = tensor_shape_a.total_num_faces();
    const std::uint32_t unpB_face_r_dim = tensor_shape_b.face_r_dim;
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    // The row stride, the tile offset and the face 1 address all assume a 32-wide operand A.
    LLK_ASSERT(tensor_shape_a.num_faces_c_dim == 2, "Blackhole tilizeA_B supports only a 32-wide operand A");
    LLK_ASSERT(
        tensor_shape_a.face_r_dim == FACE_R_DIM || tensor_shape_a.num_faces_r_dim == 1,
        "tilizeA_B supports operand A face_r_dim < 16 only on 1/2/4/8x32 tiles");
    // Sets the block_c_dim for unpack to use to increment the L1 address
    const std::uint32_t c_dim_size = SCALE_DATUM_SIZE(unpack_src_format, ct_dim * ((num_faces == 1) ? FACE_C_DIM : TILE_C_DIM)) >> 4;

    namespace cfg = hal::cfg;

    // This sets the scratch register that CFGSHIFTMASK instruction uses to increment the L1 address
    hal_lib::unpack_tilize::write_scratch_sec0(c_dim_size);
    hal::nop::thread();

    // Unpack 1 row of 1x16 at a time for SrcA
    hal_lib::config_unpacker_x_end<p_setadc::UNP_A>(1);
    hal_lib::config_unpacker_x_end<p_setadc::UNP_B>(unpB_face_r_dim);

    // Set the SrcA Y stride to one 1x16 row of datums with canonical_unpA_y_stride, the same helper
    // configure_unpack_AB, the srcA reconfig and _llk_unpack_tilizeA_B_uninit_ use. A Tf32 SrcA (Float32 L1
    // operand under 32-bit dest) has 4-byte datums; SCALE_DATUM_SIZE has no Tf32 arm and would give a quarter-row stride.
    const std::uint32_t unpA_ch1_y_stride = canonical_unpA_y_stride(unpack_dst_format);
    constexpr auto Unp0Ch1                = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Ystride, cfg::Sec::S0>(unpA_ch1_y_stride);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0, 0>();

    _llk_unpack_tilizeA_B_mop_config_<neginf_srcA, reload_srcB, zero_srcA, zero_srcA_reduce>(tensor_shape_a);
}

/**
 * @brief Tilize operand A and unpack operand B into SrcA and SrcB, one data-valid per tile.
 *
 * Optionally clears the whole SrcA bank to neginf/zero once, then loops over the faces: each face's
 * rows are unpacked (row by row via the MOP) into SrcA rows [16n, 16n + face_r_dim) so the full tile
 * sits contiguously in one bank, and data-valid is set only after the last face. SrcB is unpacked on every
 * face (face 0 repeated into each 16-row slot when @p reload_srcB, every face at its own 16-row offset otherwise).
 * This matches @ref _llk_math_reduce_, which clears SrcA/SrcB data-valid once per tile. The tile-level handoff
 * trades some unpack/math overlap on 4-face tiles for far fewer bank handoffs.
 *
 * @tparam neginf_srcA: Clear SrcA to negative infinity before unpacking (e.g. for max-reduce).
 * @tparam reload_srcB: Reload SrcB once rather than incrementing its face each step.
 * @tparam zero_srcA: Clear SrcA to zero before unpacking.
 * @tparam zero_srcA_reduce: Clear SrcA to zero before unpacking for a reduce fused with tilize.
 * @param unpA_src_format: Source data format of operand A in L1.
 * @param base_address_a: L1 base address of operand A's tile buffer.
 * @param address_b: L1 address of operand B's face data.
 * @param tile_index_a: Column tile index into operand A.
 * @param block_ct_dim: Number of column tiles in the block, used to compute face strides.
 * @param tensor_shape_a: Operand A tile geometry, the same as passed to @ref _llk_unpack_tilizeA_B_init_.
 * @note Call @ref _llk_unpack_tilizeA_B_init_ with matching template args before this function, and
 *       @ref _llk_unpack_tilizeA_B_uninit_ after it to restore modified state.
 */
template <bool neginf_srcA = false, std::uint32_t reload_srcB = false, bool zero_srcA = false, bool zero_srcA_reduce = false>
inline void _llk_unpack_tilizeA_B_(
    std::uint32_t unpA_src_format,
    std::uint32_t base_address_a,
    std::uint32_t address_b,
    std::uint32_t tile_index_a,
    std::uint32_t block_ct_dim,
    const ckernel::TensorShape tensor_shape_a = ckernel::DEFAULT_TENSOR_SHAPE)
{
    // Init asserts a 32-wide tile, so the tile has 2 or 4 faces.
    LLK_ASSERT(tensor_shape_a.num_faces_c_dim == 2, "Blackhole tilizeA_B supports only 32-wide tiles");
    const std::uint32_t face_r_dim       = tensor_shape_a.face_r_dim;
    const std::uint32_t num_faces        = tensor_shape_a.num_faces_r_dim << 1;
    const std::uint32_t offset_address_a = SCALE_DATUM_SIZE(unpA_src_format, tile_index_a) << 1;
    const std::uint32_t address_a        = base_address_a + offset_address_a;

    const std::uint32_t block_c_dim = block_ct_dim * TILE_C_DIM * face_r_dim;
    const bool run_r_dim_loop       = (face_r_dim > 1);

    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    // Clear z/w start counters for SrcA/B
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    // Pre-fill the whole SrcA bank once per tile. All faces land in this bank (dvalid is set once, after
    // the last face), so rows past face_r_dim in every face carry the pool identity (-inf for MAX, 0 otherwise).
    if constexpr (neginf_srcA)
    {
        hal::unpack::Unpacker0.clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::NegativeInfinity, .handoff = hal::unpack::SrcHandoff::Keep}>();
    }
    else if constexpr (zero_srcA_reduce)
    {
        hal::unpack::Unpacker0.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
    }

    const auto unpack_face = [&](const std::uint32_t n, auto last_face)
    {
        // Every face lands in its own 16-row slot (CH1_Z); only the last face sets dvalid, handing the whole tile to math.
        constexpr bool is_last_face               = decltype(last_face)::value;
        constexpr hal::unpack::SrcHandoff handoff = is_last_face ? hal::unpack::SrcHandoff::FlipAndSetDataValid : hal::unpack::SrcHandoff::Keep;
        // reload_srcB repeats SrcB face 0 into every slot.
        constexpr hal::unpack::Transfer unpack_srcb {.increments = {.channel0 = {.z = reload_srcB ? 0 : 1}, .channel1 = {.z = 1}}, .handoff = handoff};
        constexpr hal::unpack::Transfer unpack_srca_last_row {.increments = {.channel1 = {.z = is_last_face ? 0 : 1}}, .handoff = handoff};

        /*
        Face 0: address = base_address
        Face 1: address = base_address + 1x16 row of datums
        Face 2: address = base_address + block_ct_dim * TILE_C_DIM * face_r_dim (address for the bottom 2 faces of tiles)
        Face 3: address = base_address + block_ct_dim * TILE_C_DIM * face_r_dim + 1x16 row of datums
        */
        std::uint32_t address_face_a = (n % 2 == 0) ? address_a : (address_a + (SCALE_DATUM_SIZE(unpA_src_format, FACE_C_DIM) >> 4));
        address_face_a += (n >= 2) ? ((SCALE_DATUM_SIZE(unpA_src_format, block_c_dim)) >> 4) : 0;

        // Wait for free context
        hal_lib::wait_for_next_context(2);

        // Validate and configure addresses
        _llk_unpack_configure_addresses_(address_face_a, address_b, bank);

        // Trisc::SEMPOST for context acquire
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

        // Stall unpacker until pending CFG writes from Trisc have completed
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        // Reset Y counters for SrcA (the face slot is selected by CH1_Z, stepped on each face's last row)
        adc::set<adc::AddrCounter {.channel0 = {.y = 0}, .channel1 = {.y = 0}}.for_clients<adc::Client::Unpacker0>()>();

        hal::unpack::Unpacker1.transfer<unpack_srcb>();

        // Unpacks face_r_dim-1 rows of 1x16 datums to SrcA
        if (run_r_dim_loop)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run(face_r_dim - 1, unp_cfg_context == 0 ? 0 : 0xffff);
        }

        // Unpack the last SrcA row of this face
        hal::unpack::Unpacker0.transfer<unpack_srca_last_row>();

        // T6::SEMGET for context release
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        // Switch unpacker config context
        hal_lib::switch_config_context_branched(unp_cfg_context);
    };

    for (std::uint32_t n = 0; n + 1 < num_faces; n++)
    {
        unpack_face(n, std::false_type {});
    }
    unpack_face(num_faces - 1, std::true_type {});
}

/**
 * @brief Restore unpacker state after a tilize-A-with-unpack-B operation.
 *
 * Re-asserts the canonical SrcA Ch1 Y stride @ref _llk_unpack_tilizeA_B_init_ also wrote, and zeroes the Ch0/Ch1 Y and
 * Z/W counters on both unpackers, which belong to the execute path rather than to init. The unpack
 * config word-0 write is wider than init's: init only clears haloize_mode, while this is a
 * full-word write that also forces out_data_format and throttle_mode and zeroes context_count,
 * tileize_mode, unpack_src_reg_set_update and shift_amount. x-start/x-end and the MOP are
 * reprogrammed by the next operation's init, so they are not restored here.
 *
 * @param unpack_dst_format: Destination data format to restore in the unpack config.
 * @param tensor_shape: Operand A tile geometry; unused on Blackhole (Wormhole restores Tile_x_dim from it).
 * @note Call @ref _llk_unpack_tilizeA_B_init_ before this function.
 */
inline void _llk_unpack_tilizeA_B_uninit_(
    const std::uint32_t unpack_dst_format, [[maybe_unused]] const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;
    sync::wait::stall<sync::StallTarget::Thcon, sync::StallCondition::Unpacker0Idle | sync::StallCondition::Unpacker1Idle>();

    // _llk_unpack_tilizeA_B uses y-stride and updates y counter; the execute path also steps CH1_Z per face
    adc::set<adc::AddrCounter {.channel0 = {.y = 0, .z = 0, .w = 0}, .channel1 = {.y = 0, .z = 0, .w = 0}}
                 .for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    unpack_config_u config = {0};

    config.f.out_data_format = unpack_dst_format;
    config.f.throttle_mode   = 2;
    // Load unpack config[0]
    hal_lib::unpack_tilize::write_unpack_config_word0(config.val[0]);
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Ystride, cfg::Sec::S0>(canonical_unpA_y_stride(unpack_dst_format));
    hal::nop::thread();
}
