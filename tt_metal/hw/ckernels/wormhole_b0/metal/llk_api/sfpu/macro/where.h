// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

class Where : public Operation {
private:
    static constexpr bool is_supported(::DataFormat format) {
        return format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b || format == ::DataFormat::Int32 ||
               format == ::DataFormat::UInt32;
    }

    // Each operand moves as raw bits: the 16-bit Dest word for Float16_b, the 32-bit one for the other formats.
    static constexpr ckernel::InstrModLoadStore load_store_mode(::DataFormat format) {
        return format == ::DataFormat::Float16_b ? ckernel::InstrModLoadStore::UINT16
                                                 : ckernel::InstrModLoadStore::INT32;
    }

    // SFPLOADMACRO's lreg_ind field: the macro in bits 3:2, the register loaded (LREG0) in bits 1:0.
    static constexpr std::uint32_t macro(const std::uint32_t index) { return index << 2; }

    static constexpr std::uint32_t MACRO_CONDITION_IN_PLACE = 0;  // template 0, then the store to the row it loaded
    static constexpr std::uint32_t MACRO_CONDITION = 1;           // template 0
    static constexpr std::uint32_t MACRO_TRUE_VALUE = 2;          // template 1

    // An instruction issued with LREG 12 + n as its destination becomes instruction template n.
    static constexpr std::uint32_t TEMPLATE_0 = 12;
    static constexpr std::uint32_t TEMPLATE_1 = 13;

    // The row is recorded at the start of the replay buffer.
    static constexpr std::uint32_t REPLAY_START = 0;

    // Under the SFPU addr mod base, ADDR_MOD_3 is ADDR_MOD_7 (Dest stays) and ADDR_MOD_2 is ADDR_MOD_6 (Dest advances
    // one vector).
    static constexpr std::uint32_t ADDR_MOD_STAY = ckernel::ADDR_MOD_3;
    static constexpr std::uint32_t ADDR_MOD_ADVANCE = ckernel::ADDR_MOD_2;

    /// @brief Record @p row, @p length instructions, at the start of the replay buffer.
    template <std::uint32_t length, typename Row>
    [[gnu::always_inline]] static void record(const Row& row) {
        TTI_REPLAY(REPLAY_START, length, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        row();
    }

    /// @brief Dest rows from the output tile to tile @p index, as eltwise() addresses its inputs.
    static std::uint32_t rows_from(const std::uint32_t output, const std::uint32_t index) {
        return (index - output) * DEST_TILE_SIZE_VECTORS % DEST_SIZE_VECTORS * DEST_VECTOR_STRIDE;
    }

    /**
     * @brief Record @p row, @p length instructions, and replay it once per vector of @p shape, face by face: the row
     *        is recorded again at the start of each face.
     */
    template <ckernel::TensorShape shape, PaddingAgnostic padding, std::uint32_t length, typename Row>
    [[gnu::always_inline]] static void replay_rows(
        const std::uint32_t output,
        [[maybe_unused]] const std::uint32_t condition,
        [[maybe_unused]] const std::uint32_t true_value,
        [[maybe_unused]] const std::uint32_t false_value,
        const Row& row) {
        constexpr std::size_t face_vectors = vector_count(shape) / face_count(shape);

        walk_faces<shape>(output, [&]() __attribute__((always_inline)) {
            record<length>(row);
            detail::repeat<face_vectors, MAX_FACE_VECTORS>(
                [] { TTI_REPLAY(REPLAY_START, length, 0 /*execute_while_loading*/, 0 /*load_mode*/); });
        });
    }

public:
    /**
     * @brief Reset the SFPU config and the read/write counters, and set up the SFPLOADMACRO macros @ref execute runs.
     *
     * @note Call before @ref execute, and again after an op that changes any of them.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);

#ifndef DISABLE_SFPLOADMACRO
        // Template 0 enables the lanes whose loaded value is zero; template 1 enables every lane.
        TTI_SFPSETCC(0 /*imm12_math*/, 0 /*lreg_c*/, TEMPLATE_0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPENCC(0 /*imm12_math*/, 0 /*lreg_c*/, TEMPLATE_1, 0 /*instr_mod1*/);

        // One byte per unit: bits 5:3 the delay, bits 2:0 the instruction (4 + n runs template n).
        {
            constexpr std::uint32_t simple_bits = 0x00 | 0x00 | (0 << 3) | 4;
            constexpr std::uint32_t mad_bits = 0;
            constexpr std::uint32_t round_bits = 0;
            constexpr std::uint32_t store_bits = 0x00 | 0x00 | (2 << 3) | 3;

            TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
            TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
            TTI_SFPCONFIG(0, 4 + MACRO_CONDITION_IN_PLACE, 0);
        }
        {
            constexpr std::uint32_t simple_bits = 0x00 | 0x00 | (0 << 3) | 4;
            constexpr std::uint32_t mad_bits = 0;

            TTI_SFPCONFIG((mad_bits << 8) | simple_bits, 4 + MACRO_CONDITION, 1);
        }
        {
            constexpr std::uint32_t simple_bits = 0x00 | 0x00 | (0 << 3) | 5;
            constexpr std::uint32_t mad_bits = 0;

            TTI_SFPCONFIG((mad_bits << 8) | simple_bits, 4 + MACRO_TRUE_VALUE, 1);
        }

        // Misc: {UsesLoadMod0ForStore=1, WaitForElapsedInstructions=1} for all macros.
        TTI_SFPCONFIG(0x770, 8, 1);
#endif
    }

    /**
     * @brief output = true_value where the condition's bits are not all zero, false_value where they are, element by
     *        element, over shape. Out of place; any operand may share a tile with another.
     *
     * @tparam format: Data format of the tiles in Dest: Float32, Float16_b, Int32 or UInt32
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param condition: Dest tile of the condition
     * @param true_value: Dest tile read where the condition's bits are not all zero
     * @param false_value: Dest tile read where they are
     * @note Call @ref init before this function.
     */
    template <
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output,
        const std::uint32_t condition,
        const std::uint32_t true_value,
        const std::uint32_t false_value) {
        static_assert(is_supported(format), "Where: Dest format must be Float32, Float16_b, Int32 or UInt32");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::Where::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(condition);
        assert_dest_index_valid<sync>(true_value);
        assert_dest_index_valid<sync>(false_value);
        SAN_HOOK(unsupported());

        using ckernel::p_sfpu;
        constexpr ckernel::InstrModLoadStore mode = load_store_mode(format);
        const std::uint32_t true_rows = rows_from(output, true_value);
        const std::uint32_t false_rows = rows_from(output, false_value);

#ifdef DISABLE_SFPLOADMACRO
        const std::uint32_t condition_rows = rows_from(output, condition);
        replay_rows<shape, padding, 6 /*length*/>(
            output, condition, true_value, false_value, [=]() __attribute__((always_inline)) {
                TT_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_STAY, condition_rows);
                TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_STAY, true_rows);
                TTI_SFPSETCC(0 /*imm12_math*/, p_sfpu::LREG0, 0 /*lreg_dest*/, sfpi::SFPSETCC_MOD1_LREG_EQ0);
                TT_SFPLOAD(p_sfpu::LREG1, mode, ADDR_MOD_STAY, false_rows);
                TTI_SFPENCC(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, sfpi::SFPENCC_MOD1_EU_R1);
                TTI_SFPSTORE(p_sfpu::LREG1, mode, ADDR_MOD_ADVANCE, 0 /*dest_reg_addr*/);
            });
#else
        if (output == condition) {
            // Macros 0 and 2 schedule the row in 3 cycles:
            //
            // Load Unit               | Simple Unit                    | Store Unit
            // SFPLOAD L0=condition    |                                |
            // SFPLOAD L0=true_value   | SFPSETCC LaneEnabled=(L0 EQ 0) |
            // SFPLOAD L0=false_value  | SFPENCC (LaneEnabled=true)     |
            // (next SFPLOAD L0)       |                                | SFPSTORE condition=L0
            replay_rows<shape, padding, 3 /*length*/>(
                output, condition, true_value, false_value, [=]() __attribute__((always_inline)) {
                    TTI_SFPLOADMACRO(macro(MACRO_CONDITION_IN_PLACE), mode, ADDR_MOD_STAY, 0 /*dest_reg_addr*/);
                    TT_SFPLOADMACRO(macro(MACRO_TRUE_VALUE), mode, ADDR_MOD_STAY, true_rows);
                    TT_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_ADVANCE, false_rows);
                });
        } else {
            // Macros 1 and 2 schedule the row in 4 cycles:
            //
            // Load Unit               | Simple Unit                    | Store Unit
            // SFPLOAD L0=condition    |                                |
            // SFPLOAD L0=true_value   | SFPSETCC LaneEnabled=(L0 EQ 0) |
            // SFPLOAD L0=false_value  | SFPENCC (LaneEnabled=true)     |
            // -                       |                                | SFPSTORE output=L0
            // (next SFPLOAD L0)       |                                |
            const std::uint32_t condition_rows = rows_from(output, condition);
            replay_rows<shape, padding, 4 /*length*/>(
                output, condition, true_value, false_value, [=]() __attribute__((always_inline)) {
                    TT_SFPLOADMACRO(macro(MACRO_CONDITION), mode, ADDR_MOD_STAY, condition_rows);
                    TT_SFPLOADMACRO(macro(MACRO_TRUE_VALUE), mode, ADDR_MOD_STAY, true_rows);
                    TT_SFPLOAD(p_sfpu::LREG0, mode, ADDR_MOD_STAY, false_rows);
                    TTI_SFPSTORE(p_sfpu::LREG0, mode, ADDR_MOD_ADVANCE, 0 /*dest_reg_addr*/);
                });
        }
#endif
    }

    /// @brief No-op: Where leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
