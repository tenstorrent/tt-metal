// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

/**
 * @brief Build the encoded FPU instruction (ELWADD/ELWSUB/ELWMUL) for the given binary op type.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam CLR_SRC: Source-clear mode applied by the instruction (p_setrwc/p_elwise CLR_* value)
 * @tparam SRCB_BROADCAST_TYPE: SrcB broadcast mode (p_elwise SRCB_* value)
 * @tparam ADDR_MOD: Address-mod slot used by the instruction
 * @param EN_DST_ACC: Enable accumulation into the destination register
 * @return Encoded TT_OP instruction word.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, std::uint8_t CLR_SRC, std::uint8_t SRCB_BROADCAST_TYPE, std::uint8_t ADDR_MOD>
inline std::uint32_t eltwise_binary_func(std::uint8_t EN_DST_ACC)
{
    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
    {
        return TT_OP_ELWADD(CLR_SRC, EN_DST_ACC, SRCB_BROADCAST_TYPE, ADDR_MOD, 0);
    }
    else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
    {
        return TT_OP_ELWSUB(CLR_SRC, EN_DST_ACC, SRCB_BROADCAST_TYPE, ADDR_MOD, 0);
    }
    else
    {
        return TT_OP_ELWMUL(CLR_SRC, EN_DST_ACC, SRCB_BROADCAST_TYPE, ADDR_MOD, 0);
    }
}

//----------------------
// Direct Indexing Method
//----------------------
/**
 * @brief Emit the direct-indexing FPU instruction (ELWADDDI/ELWSUBDI/ELWMULDI) for the given binary op type.
 *
 * Direct indexing passes explicit SrcA/SrcB/Dest addresses instead of relying on address-mod increments.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @param CLR_SRC: Source-clear mode applied by the instruction (p_setrwc/p_elwise CLR_* value)
 * @param EN_DST_ACCUM: Enable accumulation into the destination register
 * @param SRCB_BROADCAST_TYPE: SrcB broadcast mode (p_elwise SRCB_* value)
 * @param SRCB_ADDR: SrcB read address
 * @param SRCA_ADDR: SrcA read address
 * @param ADDR_MOD: Address-mod slot used by the instruction
 * @param DST_ADDR: Destination write address
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE>
inline void eltwise_di_binary_func(
    std::uint8_t CLR_SRC,
    std::uint8_t EN_DST_ACCUM,
    std::uint8_t SRCB_BROADCAST_TYPE,
    std::uint8_t SRCB_ADDR,
    std::uint8_t SRCA_ADDR,
    std::uint8_t ADDR_MOD,
    std::uint8_t DST_ADDR)
{
    std::uint8_t INSTR_MOD = ((SRCB_BROADCAST_TYPE << 0) | (EN_DST_ACCUM << 2));
    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
    {
        TT_ELWADDDI(CLR_SRC, INSTR_MOD, SRCB_ADDR, SRCA_ADDR, ADDR_MOD, DST_ADDR);
    }
    else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
    {
        TT_ELWSUBDI(CLR_SRC, INSTR_MOD, SRCB_ADDR, SRCA_ADDR, ADDR_MOD, DST_ADDR);
    }
    else
    {
        TT_ELWMULDI(CLR_SRC, INSTR_MOD, SRCB_ADDR, SRCA_ADDR, ADDR_MOD, DST_ADDR);
    }
}

//----------------------
/**
 * @brief Select the phase-major schedule for HiFi ELWMUL with destination reuse.
 *
 * Init (MOP config) and execute (phase 0 issue) both call this, so they cannot disagree. The compile-time part keeps LoFi,
 * ELWADD/ELWSUB, no reuse, direct indexing and builds whose face is not two row groups on the plain MOP. The run-time part keeps
 * single-phase schedules, short faces and accumulating dest (acc_to_dest) on the plain MOP.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam reuse_dest: Dest reuse direction, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @tparam ENABLE_DIRECT_INDEXING: Direct-indexing instruction variant, which never runs phase-major
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: Whether the result accumulates into the destination register
 * @return true when the reuse face runs phase-major, with phase 0 issued by @ref _llk_math_eltwise_binary_ before each MOP run.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, EltwiseBinaryReuseDestType reuse_dest, ckernel::MathFidelity MATH_FIDELITY_TYPE, bool ENABLE_DIRECT_INDEXING>
inline bool _llk_math_eltwise_binary_reuse_phase_major_selected_(
    const MathFidelitySchedule fidelity, const ckernel::TensorShape& tensor_shape, const bool acc_to_dest)
{
    if constexpr (
        !ENABLE_DIRECT_INDEXING && reuse_dest != EltwiseBinaryReuseDestType::NONE && ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL &&
        MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi && MAX_FACE_R_DIM == 2 * ELTWISE_MATH_ROWS)
    {
        return !acc_to_dest && fidelity.phase_count > 1 && padded_face_rows(tensor_shape) == MAX_FACE_R_DIM;
    }
    else
    {
        return false;
    }
}

/**
 * @brief HiFi ELWMUL face with destination reuse in phase-major order: both row groups get phase 0, then both get phase 1, and so on,
 * so a phase that accumulates into the same dest rows issues 2 instructions after its producer instead of back to back.
 *
 * ADDR_MOD_0 steps a row group, ADDR_MOD_2 rewinds to the face's first row group and steps the phase, ADDR_MOD_1 ends the face.
 * The non-accumulating phase 0 of both row groups is issued by @ref _llk_math_eltwise_binary_ before each MOP run, so the replay buffer stays free for SFPU
 * code and the MOP runs the remaining phase_count - 1 phases.
 *
 * @note Programs ADDR_MOD_0 and ADDR_MOD_2, overriding what @ref _llk_math_eltwise_binary_addrmod_ set for them. Call it after that function.
 *
 * @param fidelity: Resolved source-format phase schedule with phase_count > 1.
 */
inline void _llk_math_eltwise_binary_reuse_phase_major_(const MathFidelitySchedule fidelity)
{
    constexpr std::uint32_t rewind = ELTWISE_MATH_ROWS;

    addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}
        .set(ADDR_MOD_0);
    // Two's-complement rewind to the face's first row group; val() masks the increment to the field width.
    addr_mod_t {
        .srca     = {.incr = static_cast<std::uint8_t>(-rewind)},
        .srcb     = {.incr = static_cast<std::uint8_t>(-rewind)},
        .dest     = {.incr = static_cast<std::uint16_t>(-rewind)},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
        .set(ADDR_MOD_2);

    constexpr std::uint32_t step = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0 /*dst*/);
    constexpr std::uint32_t turn = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0 /*dst*/);
    constexpr std::uint32_t end  = TT_OP_ELWMUL(p_setrwc::CLR_AB, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1, 0 /*dst*/);

    ckernel_template temp(1 /*outer loop*/, fidelity.phase_count - 1 /*inner loop: phase 0 is issued before the MOP run*/, step, turn);
    temp.set_last_inner_loop_instr(end);
    temp.set_last_outer_loop_instr(end);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up mop config for elementwise binary operations.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, see @ref _llk_math_eltwise_binary_reuse_phase_major_selected_ for the phase-major gate
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: When true, accumulate the result into the destination register instead of overwriting
 * @note Run after @ref _llk_math_eltwise_binary_addrmod_: the phase-major reuse schedule reprograms ADDR_MOD_0 and ADDR_MOD_2 there.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, EltwiseBinaryReuseDestType reuse_dest, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_mop_config_(const MathFidelitySchedule fidelity, const ckernel::TensorShape& tensor_shape, bool acc_to_dest = false)
{
    const std::uint32_t rows_per_mop_run = (reuse_dest != EltwiseBinaryReuseDestType::NONE) ? padded_face_rows(tensor_shape) : padded_tile_rows(tensor_shape);
    const bool high_fidelity             = fidelity.phase_count > 1;
    // HiFi phases accumulate partial products, including with dest reuse; overwrite mode handles the first phase separately.
    const std::uint32_t EN_DST_ACC = acc_to_dest ? 1u : (high_fidelity ? 1u : 0u);

    const std::uint32_t eltwise_binary_op = high_fidelity
                                                ? eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(EN_DST_ACC)
                                                : eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);

    if (_llk_math_eltwise_binary_reuse_phase_major_selected_<ELTWISE_BINARY_TYPE, reuse_dest, MATH_FIDELITY_TYPE, false /*ENABLE_DIRECT_INDEXING*/>(
            fidelity, tensor_shape, acc_to_dest))
    {
        _llk_math_eltwise_binary_reuse_phase_major_(fidelity);
        return;
    }

    const std::uint32_t MOP_OUTER_LOOP = (rows_per_mop_run >> rows_log2(ELTWISE_MATH_ROWS));
    const std::uint32_t MOP_INNER_LOOP = fidelity.phase_count;
    LLK_ASSERT(MOP_OUTER_LOOP > 0, "Eltwise binary must consume at least one group of rows");

    const std::uint32_t eltwise_binary_op_clr_valid =
        eltwise_binary_func<ELTWISE_BINARY_TYPE, p_setrwc::CLR_AB, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1>(EN_DST_ACC);
    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, eltwise_binary_op);
    temp.set_last_outer_loop_instr(eltwise_binary_op_clr_valid);

    if (high_fidelity)
    {
        if (!acc_to_dest)
        {
            temp.set_start_op(eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(0));
            temp.set_inner_loop_len(MOP_INNER_LOOP - 1);
        }
        const std::uint32_t eltwise_binary_op_clr_fidelity =
            eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);
        temp.set_last_inner_loop_instr(eltwise_binary_op_clr_fidelity); // clear math fidelity
    }

    temp.program_bank0_sw_cntl(instrn_buffer);
}

//----------------------
/// Row groups one ELWMUL pass issues over a full four-face tile.
constexpr std::uint32_t ELTWISE_BINARY_MUL_GROUPS = NUM_FACES * (MAX_FACE_R_DIM / ELTWISE_MATH_ROWS);

/**
 * @brief Select the phase-major schedule for plain (no dest reuse) HiFi ELWMUL.
 *
 * Init and execute both call this, so they cannot disagree. The compile-time part keeps LoFi, ELWADD/ELWSUB, dest reuse and the
 * direct-indexing variant on the old MOP. The run-time part keeps single-phase schedules and tiles that are not four full 16-row faces
 * on it. acc_to_dest does not change the selection, only whether phase 0 is issued by @ref _llk_math_eltwise_binary_ or runs in the MOP.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam reuse_dest: Dest reuse direction, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @tparam ENABLE_DIRECT_INDEXING: Direct-indexing instruction variant, which never runs phase-major
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @return true when the tile runs phase-major.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, EltwiseBinaryReuseDestType reuse_dest, ckernel::MathFidelity MATH_FIDELITY_TYPE, bool ENABLE_DIRECT_INDEXING>
inline bool _llk_math_eltwise_binary_mul_phase_major_selected_(const MathFidelitySchedule fidelity, const ckernel::TensorShape& tensor_shape)
{
    if constexpr (
        !ENABLE_DIRECT_INDEXING && ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi &&
        reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        return fidelity.phase_count > 1 && tensor_shape.face_r_dim == MAX_FACE_R_DIM && tensor_shape.total_num_faces() == NUM_FACES;
    }
    else
    {
        return false;
    }
}

/**
 * @brief HiFi ELWMUL of a full 4-face tile in phase-major order: every row group gets fidelity phase 0, then every row group phase 1, and so on,
 * so a phase that accumulates into the same dest rows issues GROUPS instructions (one per row group) after its producer instead of back to back.
 *
 * ADDR_MOD_0 steps one row group, ADDR_MOD_3 rewinds to the tile start and steps the fidelity phase; the per-tile counter reset clears both.
 * The MOP runs only the accumulating phases. A non-accumulating phase 0 (acc_to_dest false) is issued by @ref _llk_math_eltwise_binary_ before each MOP run,
 * so this schedule leaves the replay buffer alone and the SFPU code that records into it.
 *
 * @note Programs ADDR_MOD_0 and ADDR_MOD_3 and does not run @ref _llk_math_eltwise_binary_addrmod_.
 *
 * @param fidelity: Resolved source-format phase schedule with phase_count > 1.
 * @param acc_to_dest: When true, phase 0 accumulates into dest as well and runs in the MOP.
 */
inline void _llk_math_eltwise_binary_mul_phase_major_(const MathFidelitySchedule fidelity, const bool acc_to_dest)
{
    constexpr std::uint32_t GROUPS = ELTWISE_BINARY_MUL_GROUPS;

    addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0}}.set(
        ADDR_MOD_0);
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_3);

    constexpr std::uint32_t step_acc  = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0 /*dst*/);
    constexpr std::uint32_t phase_acc = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0 /*dst*/);
    constexpr std::uint32_t last      = TT_OP_ELWMUL(p_setrwc::CLR_AB, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0 /*dst*/);

    const std::uint32_t mop_phases = acc_to_dest ? fidelity.phase_count : fidelity.phase_count - 1;
    ckernel_template temp(mop_phases /*outer loop: one pass per accumulating phase*/, GROUPS /*inner loop: one instruction per row group*/, step_acc);
    temp.set_last_inner_loop_instr(phase_acc);
    temp.set_last_outer_loop_instr(last);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

//----------------------
// Direct Indexing Method
//----------------------
/**
 * @brief Sets up mop config for elementwise binary operations using the direct-indexing instruction variant.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: When true, accumulate the result into the destination register instead of overwriting
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE>
inline void _llk_math_eltwise_di_binary_mop_config_(const MathFidelitySchedule fidelity, const ckernel::TensorShape& tensor_shape, bool acc_to_dest = false)
{
    const std::uint32_t total_num_rows_per_tile = padded_tile_rows(tensor_shape);
    const std::uint32_t REPLAY_BUF_LEN          = total_num_rows_per_tile >> rows_log2(ELTWISE_MATH_ROWS);
    LLK_ASSERT(REPLAY_BUF_LEN > 0, "Eltwise binary replay must consume at least one group of rows");
    const std::uint32_t MOP_INNER_LOOP = fidelity.phase_count;
    const bool high_fidelity           = fidelity.phase_count > 1;
    const std::uint32_t EN_DST_ACC     = acc_to_dest ? 1u : static_cast<std::uint32_t>(high_fidelity);

    load_replay_buf(
        0u,
        REPLAY_BUF_LEN,
        false,
        0,
        0,
        [&]()
        {
            for (std::uint32_t i = 0; i < REPLAY_BUF_LEN - 1; ++i)
            {
                eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                    p_elwise::CLR_NONE,
                    EN_DST_ACC,
                    p_elwise::SRCB_NO_BCAST,
                    (i * ELTWISE_MATH_ROWS) >> 2, // Srcb addr
                    (i * ELTWISE_MATH_ROWS) >> 2, // Srca addr
                    0x0,
                    (i * ELTWISE_MATH_ROWS) >> 2); // Dest addr
            }

            if (high_fidelity)
            {
                eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                    p_elwise::CLR_NONE,
                    EN_DST_ACC,
                    p_elwise::SRCB_NO_BCAST,
                    ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2,  // Srcb addr
                    ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2,  // Srca addr
                    ADDR_MOD_1,                                       // Increment Fidelity
                    ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2); // Dest addr
            }
            else
            {
                eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                    p_setrwc::CLR_AB,
                    EN_DST_ACC,
                    p_elwise::SRCB_NO_BCAST,
                    ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2,  // Srcb addr
                    ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2,  // Srca addr
                    ADDR_MOD_1,                                       // Increment Fidelity
                    ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2); // Dest addr
            }
        });

    ckernel_template temp(1 /* outer loop */, MOP_INNER_LOOP, TT_OP_REPLAY(0, REPLAY_BUF_LEN, 0, 0, 0, 0));

    if (high_fidelity)
    {
        temp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F));
    }

    temp.program_bank0_sw_cntl(instrn_buffer);
}

//----------------------

/**
 * @brief Sets up addrmods for elementwise binary operations.
 *
 * @note With HiFi ELWMUL destination reuse, @ref _llk_math_eltwise_binary_mop_config_ then overrides ADDR_MOD_0 (no fidelity clear) and ADDR_MOD_2 (row
 * rewind), so run this function before it.
 *
 * @param fidelity: Resolved source-format phase schedule.
 */
inline void _llk_math_eltwise_binary_addrmod_(const MathFidelitySchedule fidelity)
{
    const bool high_fidelity = fidelity.phase_count > 1;

    // For ELWADD/SUB/MUL, can increment source
    //  and dest registers
    addr_mod_t {
        .srca     = {.incr = ELTWISE_MATH_ROWS},
        .srcb     = {.incr = ELTWISE_MATH_ROWS},
        .dest     = {.incr = ELTWISE_MATH_ROWS},
        .fidelity = {.incr = 0, .clr = high_fidelity}}
        .set(ADDR_MOD_0);

    // Reset Src counters, inc dest
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);

    if (high_fidelity)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
    }
}

//----------------------
// Direct Indexing Method
//----------------------
/**
 * @brief Sets up addrmods for elementwise binary operations using the direct-indexing instruction variant.
 *
 * @param fidelity: Resolved source-format phase schedule.
 */
inline void _llk_math_eltwise_di_binary_addrmod_(const MathFidelitySchedule fidelity)
{
    // Nonfinal DI replay instructions use slot 0 and still apply its addrmods.
    // A preceding non-DI binary init leaves ELTWISE_MATH_ROWS increments here,
    // which shift the next DI access beyond its explicit row offset. Clear the
    // slot so switching to DI does not skip faces or inherit fidelity updates.
    addr_mod_t {}.set(ADDR_MOD_0);
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 0, .cr = 0},
        .srcb     = {.incr = 0, .clr = 0, .cr = 0},
        .dest     = {.incr = 0, .clr = 0, .cr = 0},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_1);
}

//----------------------
/**
 * @brief Initialize FPU to perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 *
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in destination register.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, used by ELWMUL only, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam ENABLE_DIRECT_INDEXING: Enable the direct-indexing instruction variant
 * @param src_a_format: SrcA register format. With DEST_TO_SRCA the operand is copied from dest, so pass @ref dest_src_format.
 * @param src_b_format: SrcB register format. With DEST_TO_SRCB the operand is copied from dest, so pass @ref dest_src_format.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: When true, accumulate the result into the destination register instead of overwriting
 * @note On the unpack thread (T0): for reuse_dest == NONE pair with @ref _llk_unpack_binary_operands_init_; for DEST_TO_SRCA/DEST_TO_SRCB pair with
 *       @ref _llk_unpack_unary_operand_init_ (the dummy-dvalid path that lets MOVD2A/B fill the reused source register). On the pack thread, pair with
 *       @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_eltwise_binary_ runs the configured op with matching template args.
 * @note Pass the source register formats: for ELWMUL, init lowers the fidelity to the highest one they can use and skips phases they
 *       cannot use. Run init again whenever either format changes.
 * @note Use full-height faces for four-face tiles, and for single-face tiles with destination reuse; destination reuse derives its
 *       per-face dest-to-source moves from the tile shape.
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool ENABLE_DIRECT_INDEXING           = false>
inline void _llk_math_eltwise_binary_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const ckernel::TensorShape& tensor_shape, bool acc_to_dest = false)
{
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    LLK_ASSERT(tensor_shape.total_num_faces() != NUM_FACES || tensor_shape.face_r_dim == MAX_FACE_R_DIM, "Eltwise binary four-face tiles require 16-row faces");
    LLK_ASSERT(
        reuse_dest == EltwiseBinaryReuseDestType::NONE || tensor_shape.total_num_faces() != 1 || tensor_shape.face_r_dim == MAX_FACE_R_DIM,
        "Eltwise binary destination reuse requires 16-row faces for single-face tiles");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_init_", tensor_shape);
    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));

    if constexpr (ENABLE_DIRECT_INDEXING)
    {
        _llk_math_eltwise_di_binary_addrmod_(fidelity);
        _llk_math_eltwise_di_binary_mop_config_<ELTWISE_BINARY_TYPE>(fidelity, tensor_shape, acc_to_dest);
    }
    else
    {
        if (_llk_math_eltwise_binary_mul_phase_major_selected_<ELTWISE_BINARY_TYPE, reuse_dest, MATH_FIDELITY_TYPE, false /*ENABLE_DIRECT_INDEXING*/>(
                fidelity, tensor_shape))
        {
            _llk_math_eltwise_binary_mul_phase_major_(fidelity, acc_to_dest);
        }
        else
        {
            _llk_math_eltwise_binary_addrmod_(fidelity);
            _llk_math_eltwise_binary_mop_config_<ELTWISE_BINARY_TYPE, reuse_dest, MATH_FIDELITY_TYPE>(fidelity, tensor_shape, acc_to_dest);
        }
    }

    if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        addr_mod_t {}.set(ADDR_MOD_3);
    }

    // Each dest tile uses its total face rows, but takes at least one full face.
    _set_tile_shape_idx_gpr_(find_max(FACE_R_DIM, tensor_shape.face_r_dim * tensor_shape.total_num_faces()));

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 *
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in destination register.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, must match @ref _llk_math_eltwise_binary_init_, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB. The MOVD2A/B instruction copies a face from dest to the source register
 * before each MOP run. For HiFi ELWMUL on 16-row faces without acc_to_dest, the loop also issues the non-accumulating phase 0 of both row groups after that
 * copy, through the ADDR_MOD_0 and ADDR_MOD_2 that init programs, and the MOP runs the remaining phases. Plain HiFi ELWMUL on a four-face tile of 16-row
 * faces without acc_to_dest does the same for phase 0 of every row group, through ADDR_MOD_0 and ADDR_MOD_3, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam ENABLE_DIRECT_INDEXING: Must match @ref _llk_math_eltwise_binary_init_
 * @param tile_idx: Tile index into the destination register. If dest reg in 16-bit mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in
 * full mode. If dest reg in 32-bit mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param src_a_format: SrcA register format passed to init, selects the phase schedule
 * @param src_b_format: SrcB register format passed to init, selects the phase schedule
 * @param acc_to_dest: Must match the value passed to init
 * @note Call @ref _llk_math_eltwise_binary_init_ with matching template args and arguments before this function.
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool ENABLE_DIRECT_INDEXING           = false>
inline void _llk_math_eltwise_binary_(
    const std::uint32_t tile_idx,
    const ckernel::TensorShape& tensor_shape,
    const DataFormat src_a_format,
    const DataFormat src_b_format,
    const bool acc_to_dest = false)
{
    _set_dst_write_addr_by_rows_(tile_idx);

    if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        const auto fidelity = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
        const bool phase_major =
            _llk_math_eltwise_binary_reuse_phase_major_selected_<ELTWISE_BINARY_TYPE, reuse_dest, MATH_FIDELITY_TYPE, ENABLE_DIRECT_INDEXING>(
                fidelity, tensor_shape, acc_to_dest);
        const std::uint32_t face_dest_rows = padded_face_rows(tensor_shape);
        for (std::uint32_t face_num = 0; face_num < tensor_shape.total_num_faces(); face_num++)
        {
            eltwise_binary_reuse_dest_as_src<reuse_dest>(face_dest_rows);
            if (phase_major)
            {
                // Phase 0 of both row groups overwrites dest, so it is issued here instead of from the replay buffer.
                TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0 /*dst*/);
                TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0 /*dst*/);
            }
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
    }
    else
    {
        if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi && !ENABLE_DIRECT_INDEXING)
        {
            const auto fidelity = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
            if (!acc_to_dest && _llk_math_eltwise_binary_mul_phase_major_selected_<ELTWISE_BINARY_TYPE, reuse_dest, MATH_FIDELITY_TYPE, ENABLE_DIRECT_INDEXING>(
                                    fidelity, tensor_shape))
            {
                // Phase 0 of every row group overwrites dest, so it is issued here instead of from the replay buffer.
#pragma GCC unroll 8
                for (std::uint32_t group = 0; group < ELTWISE_BINARY_MUL_GROUPS - 1; ++group)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0 /*dst*/);
                }
                TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_3, 0 /*dst*/);
            }
        }
        // Run MOP for the entire tile
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
