// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The helpers in hal_lib::reduce_block_max_math are shared with
// llk_math_reduce_runtime_custom.h.

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "llk_math_reduce.h"
#include "lltt.h"
#include "tensor_shape.h"

using namespace ckernel;

namespace hal_lib
{
namespace reduce_block_max_math
{
namespace move     = hal::move;
namespace addr_mod = hal_lib::addr_mod;

// ADDR_MOD_6: no auto-increment, fidelity cleared. ADDR_MOD_1: SrcA += 16 (CR), SrcB cleared.
// ADDR_MOD_2: Dest += 4 (CR). ADDR_MOD_3: Dest += 20 (CR), jumping to F2.
inline void set_addr_mod_6()
{
    constexpr addr_mod::Math reset_fidelity {.fidelity = {.clr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod6, reset_fidelity>();
}

inline void set_addr_mod_1()
{
    constexpr addr_mod::Math next_srca_face_clear_srcb {.srca = {.incr = 16, .cr = 1}, .srcb = {.clr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_clear_srcb>();
}

inline void set_addr_mod_2()
{
    constexpr addr_mod::Math next_4_dest_rows {.dest = {.incr = 4, .cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod2, next_4_dest_rows>();
}

inline void set_addr_mod_3()
{
    constexpr addr_mod::Math jump_dest_to_face2 {.dest = {.incr = 20, .cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod3, jump_dest_to_face2>();
}

inline constexpr hal::Operation gmpool = reduce_pool(PoolType::MAX, p_setrwc::CLR_NONE, hal::AddressModifier::AddrMod1, 0);

// The reduced row at the Dest counter into SrcB face 1 row 0, then transpose SrcB: the row becomes column 0 of SrcB
// face 1. Lo32 picks the low 16 bits of a 32-bit Dest row instead of the high 16.
template <bool Lo32>
inline __attribute__((always_inline)) void transpose_reduced_row_in_srcb()
{
    constexpr move::Transfer<move::Dst, move::SrcB> reduced_row_to_srcb {
        .from_row         = 0,
        .to_row           = move::face(1).row(0),
        .number_of_rows   = move::rows::One,
        .address_modifier = hal::AddressModifier::AddrMod6,
        .source_32bit_low = Lo32};
    hal::fpu::MatrixUnit.transfer<reduced_row_to_srcb>();
    hal::tensix_registers::SrcB.transpose();
}

// The transposed column (SrcB face 1) into the 16 Dest rows at the Dest counter, which stays put.
template <bool Lo32>
inline __attribute__((always_inline)) void transposed_column_to_dest()
{
    constexpr move::Span<move::SrcB, move::Dst> column_to_dest_rows {
        .from_row              = move::face(1).row(0),
        .to_row                = 0,
        .rows                  = move::rows::Face,
        .address_modifier      = hal::AddressModifier::AddrMod6,
        .destination_32bit_low = Lo32};
    hal_lib::move<column_to_dest_rows>();
}

// The transposed column into Dest four rows at a time, each block at the Dest counter, which ADDR_MOD_2 advances by
// 4; the last block uses LastAddrMod instead (ADDR_MOD_3 jumps on to F2).
template <bool Lo32, hal::AddressModifier LastAddrMod>
inline __attribute__((always_inline)) void transposed_column_to_dest_stepping()
{
    constexpr hal_lib::Strided<move::SrcB, move::Dst> column_to_dest_counter {
        .first =
            {.from_row              = move::face(1).row(0),
             .to_row                = 0,
             .number_of_rows        = move::rows::Four,
             .address_modifier      = hal::AddressModifier::AddrMod2,
             .destination_32bit_low = Lo32},
        .count                  = 4,
        .to_stride              = 0,
        .final_address_modifier = LastAddrMod};
    hal_lib::move<column_to_dest_counter>();
}

// Clear B valid bits and all address counters
inline __attribute__((always_inline)) void clear_b_reset_abd()
{
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
}

// Two GMPOOLs to pool F0 and F1 (or F2 and F3) together
inline __attribute__((always_inline)) void two_gmpools()
{
    hal::run(gmpool);
    hal::run(gmpool);
}

// Records the replay buffer at slots 0.. (15 instructions, or 9 for a non-FP32 single face-row).
template <bool is_fp32_dest_acc_en>
inline void record_replay(const ckernel::TensorShape &tensor_shape)
{
    namespace replay = hal::replay;
    if (tensor_shape.num_faces_r_dim == 1)
    {
        // Single face-row (16x32 tiny tile): only F0&F1 exist. Reduce them, transpose once, no F2 jump.
        if constexpr (is_fp32_dest_acc_en)
        {
            // FP32 path records the same 15-instruction layout as num_faces=4 (2 GMPOOLs + hi/lo
            // transpose + CLR_B). Only the execute-side replay differs (single face-row, done below).
            replay::record<replay::BufferRange {0, 15}>(
                []
                {
                    two_gmpools();

                    // High 16 bits: transpose and write back in place
                    transpose_reduced_row_in_srcb<false>();
                    transposed_column_to_dest<false>();
                    // Low 16 bits: no F2 for a single face-row, so the last block keeps ADDR_MOD_2; CLR_B resets
                    // the counters afterwards.
                    transpose_reduced_row_in_srcb<true>();
                    transposed_column_to_dest_stepping<true, hal::AddressModifier::AddrMod2>();
                    clear_b_reset_abd();
                });
        }
        else
        {
            // Non-FP32 single face-row: 2 GMPOOLs + one transpose block (6 instrs) + CLR_B = 9 instructions.
            replay::record<replay::BufferRange {0, 9}>(
                []
                {
                    two_gmpools();

                    // No F2 jump: the last block keeps ADDR_MOD_2 and CLR_B resets the counters afterwards.
                    transpose_reduced_row_in_srcb<false>();
                    transposed_column_to_dest_stepping<false, hal::AddressModifier::AddrMod2>();
                    clear_b_reset_abd();
                });
        }
        return;
    }

    // See _llk_math_reduce_max_row_ for a full algorithm explanation
    // Put the following 15 instructions in a REPLAY buffer
    replay::record<replay::BufferRange {0, 15}>(
        []
        {
            two_gmpools();

            // Transpose the reduced F0/F1 row; ADDR_MOD_3 on the last block moves the Dest counter on to F2.
            transpose_reduced_row_in_srcb<false>();
            transposed_column_to_dest_stepping<false, hal::AddressModifier::AddrMod3>();

            // Transpose the reduced F2/F3 row (Dest row 32) in place.
            transpose_reduced_row_in_srcb<false>();
            transposed_column_to_dest<false>();

            clear_b_reset_abd();
        });
}

// Reduce F0 and F1 column-wise, doesn't change DEST counter
inline constexpr std::uint32_t replay_gmpools = hal::replay::get_operation<hal::replay::BufferRange {0, 2}>();
// Clear A valid bit to get another operand tile (scaler face stays the same)
inline constexpr std::uint32_t clear_a_reset_abd =
    rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A}.operation();
// Increment DEST counter by 8 (CR) to step towards F2 (DEST row 32)
inline constexpr std::uint32_t dest_cr_plus_8 = rwc::MathCounter {.dest = rwc::AdvanceAndReset(8)}.operation();

// The per-tile MOP: start REPLAY(0, 2); for two face-rows, inner 4x Dest += 8 then REPLAY(0, 2) and CLR_A;
// for one face-row, inner NOP then CLR_A.
inline void program_mop(const std::uint32_t outer_loop, const ckernel::TensorShape &tensor_shape)
{
    if (tensor_shape.num_faces_r_dim == 1)
    {
        // No F2 jump for a single face-row
        hal::mop::program(hal::mop::loop(outer_loop, replay_gmpools, hal::mop::loop(1, hal::nop::thread_operation()), clear_a_reset_abd));
        return;
    }
    // Reduce F2 and F3 column-wise as end op 0, then clear A valid bits
    hal::mop::program(hal::mop::loop(outer_loop, replay_gmpools, hal::mop::loop(4, dest_cr_plus_8), replay_gmpools, clear_a_reset_abd));
}

// Per tile: the MOP issues the GMPOOLs, the transpose is replayed here.
template <bool is_fp32_dest_acc_en>
inline __attribute__((always_inline)) void run_tile(const std::uint32_t dst_index, const ckernel::TensorShape &tensor_shape)
{
    namespace replay = hal::replay;
    // Packer indexes at the 32x32 slot stride regardless of the operand's face count.
    set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    // The pool and transpose instructions run through ADDR_MOD_6: no counter advance, fidelity phase cleared.
    set_addr_mod_6();

    // Run the MOP. For num_faces=4 this reduces both face-rows (F0&F1 then F2&F3); for num_faces=2
    // it reduces the single face-row (F0&F1). The MOP only emits the GMPOOLs; the transpose is
    // replayed below.
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    if (tensor_shape.num_faces_r_dim == 1)
    {
        // Single face-row: transpose only the one recorded face-row. The 2-face record has no
        // ADDR_MOD_3 F2 jump, so no spurious DEST advance occurs.
        if constexpr (is_fp32_dest_acc_en)
        {
            // MOVB2D/D2B depends on the SrcA ALU format; Hi/Lo16 transpose does not work with the
            // Tf32 that the pool wrote, so override SrcA to Tf32 (and disable the zero-flag source)
            // for the replayed transpose, exactly as the num_faces=4 path does below.
            set_disable_implied_srca_fmt<1>();
            _configure_src_zero_flag_(true);
            set_srca_format<DataFormat::Tf32>();

            // Replay the 13 instructions (recorded slots 2-14): hi/lo transpose of the single reduced
            // face-row + CLR_B.
            replay::run<replay::BufferRange {2, 13}>();

            set_disable_implied_srca_fmt<0>();
            _configure_src_zero_flag_(false);
        }
        else
        {
            // Replay the 7 instructions (recorded slots 2-8) to transpose the single reduced
            // face-row. 7th instruction (CLR_B) releases SrcB bank and clears all address counters.
            replay::run<replay::BufferRange {2, 7}>();
        }
        addr_mod::restore_addr_mod6();
        return;
    }

    if constexpr (is_fp32_dest_acc_en)
    {
        set_disable_implied_srca_fmt<1>();
        _configure_src_zero_flag_(true);
        set_srca_format<DataFormat::Tf32>();
    }

    // Replay the 13 instructions to transpose the reduced results
    replay::run<replay::BufferRange {2, 13}>();

    if constexpr (is_fp32_dest_acc_en)
    {
        set_disable_implied_srca_fmt<0>();
        _configure_src_zero_flag_(false);
    }

    // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
    addr_mod::restore_addr_mod6();
}

inline void enable_clear_dvalid_and_reset_counters()
{
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());
    reset_counters_abd_f();
}

} // namespace reduce_block_max_math
} // namespace hal_lib

/**
 * Configures address modifiers for specialized reduce_max_row operations.
 *
 * This function works with the following assumptions:
 * - Scaler values are 1.0 and are contained inside F0 of the scaler tile
 * - The scaler doesn't change for the duration of the whole block/tile operation
 * - Operand and scaler data format is bfloat16_b
 * - Operand tile size is 32x32 (num_faces=4) or 16x32 (num_faces=2, a single face-row)
 * - Can work on both 16-bit or 32-bit DEST register modes based on is_fp32_dest_acc_en flag
 * - Does only MAX pool on ROW dimension
 *
 * @note hal::AddressModifier::AddrMod3 (the +20 DEST jump into F2) is only consumed by the two-face-row
 *       (num_faces=4) code path. For num_faces=2 there is no F2/F3, so it is unused, but it
 *       is still programmed here so that both code paths share one addrmod configuration.
 *
 * This function should NOT be used as a substitute for native reduce LLK configuration.
 * Use the standard reduce configuration functions for general-purpose reduction operations.
 */
inline void reduce_max_row_configure_addrmod()
{
    namespace reduce_block_max_math = hal_lib::reduce_block_max_math;
    reduce_block_max_math::set_addr_mod_1(); // ADDR_MOD_1: face-to-face advancement used with GMPOOL (SrcA += 16, SrcB cleared)
    reduce_block_max_math::set_addr_mod_2(); // ADDR_MOD_2: sequential 4-row write mode used with MOVB2D (Dest += 4)
    reduce_block_max_math::set_addr_mod_3(); // ADDR_MOD_3: face-boundary jump used with the final MOVB2D in each face (Dest += 20)
}

// Minimal reinit: ADDR_MOD_1 + ADDR_MOD_2 (clobbered by matmul). Skips ADDR_MOD_3 which is preserved from the
// previous reduce (matmul doesn't touch 3, sub_exp custom doesn't touch 3,
// copy_tile_custom_v2 doesn't touch 3).
inline void reduce_max_row_configure_addrmod_reinit_minimal()
{
    namespace reduce_block_max_math = hal_lib::reduce_block_max_math;
    reduce_block_max_math::set_addr_mod_1();
    reduce_block_max_math::set_addr_mod_2();
}

/**
 * Configures MOP (Macro Operation) for block-based reduce_max_row operations.
 *
 * This function works with the following assumptions:
 * - Scaler values are 1.0 and are contained inside F0 of the scaler tile
 * - The scaler doesn't change for the duration of the whole block operation
 * - Operand and scaler data format is bfloat16_b
 * - Operand tile size is 32x32
 * - Can work on both 16-bit or 32-bit DEST register modes based on is_fp32_dest_acc_en flag
 * - Does only MAX pool on ROW dimension
 *
 * For num_faces=4 the per-tile MOP reduces F0&F1 into DEST rows 0-15, jumps DEST to row 32 via a
 * CR_D+8 SETRWC repeated inner_loop=4 times (4*8=32 = row 32 = F2), then reduces F2&F3, and the
 * transpose (replayed by the execute function) covers both face-rows.
 *
 * For num_faces=2 there is only one face-row (F0&F1): the per-tile MOP reduces F0&F1 only, with no
 * F2 jump and no second reduce, and the recorded transpose block covers the single face-row.
 *
 * This function should NOT be used as a substitute for native reduce LLK MOP configuration.
 * Use the standard reduce MOP configuration with _llk_math_reduce_init_ for general-purpose reduction.
 */
template <std::uint32_t block_ct_dim, bool is_fp32_dest_acc_en = false>
inline void _llk_math_reduce_block_max_row_mop_config_(const ckernel::TensorShape tensor_shape)
{
    // Constraint on the outerloop and innerloop dim
    static_assert(block_ct_dim < 128, "block_ct_dim must be less than 128");
    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");
    LLK_ASSERT(!(tensor_shape.num_faces_r_dim == 1 && is_fp32_dest_acc_en), "16x32 reduce_block_max_row not supported in FP32 dest mode yet");

    hal_lib::reduce_block_max_math::record_replay<is_fp32_dest_acc_en>(tensor_shape);
    hal_lib::reduce_block_max_math::program_mop(block_ct_dim, tensor_shape);
}

/**
 * Reprograms only the MOP registers for reduce_max_row, without re-recording the replay buffer.
 * The replay buffer at positions 0-14 must still contain the reduce GMPOOL+transpose sequence
 * from the original _llk_math_reduce_block_max_row_mop_config_ call.
 * Use when the MOP was clobbered (e.g., by eltwise binary ops) but the replay buffer is intact.
 */
template <std::uint32_t block_ct_dim>
inline void _llk_math_reduce_block_max_row_mop_reprogram_only_(const ckernel::TensorShape tensor_shape)
{
    static_assert(block_ct_dim < 128, "block_ct_dim must be less than 128");
    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");

    hal_lib::reduce_block_max_math::program_mop(block_ct_dim, tensor_shape);
}

/**
 * Initializes block-based reduce_max_row operation for processing multiple tiles.
 *
 * This function works with the following assumptions:
 * - Scaler values are 1.0 and are contained inside F0 of the scaler tile
 * - The scaler doesn't change for the duration of the whole block operation
 * - Operand and scaler data format is bfloat16_b
 * - Operand tile size is 32x32
 * - Can work on both 16-bit or 32-bit DEST register modes based on is_fp32_dest_acc_en flag
 * - Does only MAX pool on ROW dimension
 *
 * This function should NOT be used as a substitute for the native _llk_math_reduce_init_ LLK.
 * Use the standard _llk_math_reduce_init_<PoolType::MAX, ReduceDim::REDUCE_ROW>() with multiple
 * _llk_math_reduce_() calls in a loop for general-purpose block reduction.
 */
template <std::uint32_t block_ct_dim, bool is_fp32_dest_acc_en = false>
inline void _llk_math_reduce_block_max_row_init_(const ckernel::TensorShape &tensor_shape)
{
    reduce_max_row_configure_addrmod();

    hal_lib::reduce_block_max_math::enable_clear_dvalid_and_reset_counters();

    _llk_math_reduce_block_max_row_mop_config_<block_ct_dim, is_fp32_dest_acc_en>(tensor_shape);

    // The reduce runs on the FPU pool (GMPOOL). Restore the operand-driven zero-flag baseline so a
    // preceding datacopy/copy_init that left PRESERVE (keep denormals) does not leak into it, mirroring
    // the standard _llk_math_reduce_init_.
    ckernel::math::_configure_default_zero_flag_state_();
}

template <bool is_fp32_dest_acc_en = false>
inline void _llk_math_reduce_block_max_row_uninit_()
{
}

/**
 * Performs block-based reduce_max_row operation across multiple tiles in the width dimension.
 *
 * This function works with the following assumptions:
 * - Scaler values are 1.0 and are contained inside F0 of the scaler tile
 * - The scaler doesn't change for the duration of the whole block operation
 * - Operand and scaler data format is bfloat16_b
 * - Operand tile size is 32x32
 * - Can work on both 16-bit or 32-bit DEST register modes based on is_fp32_dest_acc_en flag
 * - Does only MAX pool on ROW dimension
 *
 * This function should NOT be used as a substitute for the native _llk_math_reduce_ LLK.
 * Use the standard _llk_math_reduce_<PoolType::MAX, ReduceDim::REDUCE_ROW>() in a loop
 * for general-purpose block reduction across multiple tiles.
 */
template <std::uint32_t block_ct_dim, bool is_fp32_dest_acc_en = false>
inline void _llk_math_reduce_block_max_row_(const std::uint32_t dst_index, const ckernel::TensorShape tensor_shape)
{
    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");
    LLK_ASSERT(!(tensor_shape.num_faces_r_dim == 1 && is_fp32_dest_acc_en), "16x32 reduce_block_max_row not supported in FP32 dest mode yet");

    hal_lib::reduce_block_max_math::run_tile<is_fp32_dest_acc_en>(dst_index, tensor_shape);
}
