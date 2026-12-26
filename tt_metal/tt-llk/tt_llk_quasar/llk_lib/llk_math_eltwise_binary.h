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

/// Whether the execute of ELWADD/ELWSUB with DEST_TO_SRCA that the last @ref _llk_math_eltwise_binary_init_ on this Neo set up runs the move-free whole-tile
/// MOP (no Dest->SrcA move). Init decides it (@ref _llk_math_eltwise_binary_reuse_dest_move_free_selected_) and execute only reads it, so an acc_to_dest or a
/// Dest width that differs after init cannot send execute down a MOP init did not program. Per Neo like @ref eltwise_binary_issue_phase0, zero-initialised
/// kernel thread bss.
#ifdef ENV_LLK_INFRA
static bool eltwise_binary_reuse_move_free = false;
#else
inline thread_local bool eltwise_binary_reuse_move_free = false;
#endif

/// The tile shape the move-free whole-tile MOP of the last init covers: rows per face (padded) and number of faces. The MOP runs the face count and row groups
/// init programmed, so execute asserts that the shape it is given has the same values, as the HiFi path does. Read only by that assert, so a build with asserts
/// off carries the init store and nothing else. Every init of ELWADD/ELWSUB with DEST_TO_SRCA writes them with @ref eltwise_binary_reuse_move_free. Declared
/// like it.
#ifdef ENV_LLK_INFRA
static std::uint8_t eltwise_binary_reuse_move_free_face_rows = 0;
static std::uint8_t eltwise_binary_reuse_move_free_num_faces = 0;
#else
inline thread_local std::uint8_t eltwise_binary_reuse_move_free_face_rows = 0;
inline thread_local std::uint8_t eltwise_binary_reuse_move_free_num_faces = 0;
#endif

/// ELWADD/ELWSUB with DEST_TO_SRCA can skip the Dest->SrcA move: the unpacker zeroes SrcA, so the op accumulates SrcB straight into Dest.
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, EltwiseBinaryReuseDestType reuse_dest>
constexpr bool eltwise_binary_reuse_dest_move_free()
{
    return reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA &&
           (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB);
}

/**
 * @brief The one gate for the move-free ELWADD/ELWSUB with DEST_TO_SRCA. Init asks it and stores the answer in @ref eltwise_binary_reuse_move_free.
 *
 * Move-free needs the whole-tile MOP of @ref _llk_math_eltwise_binary_reuse_dest_move_free_mop_config_ and a SrcA the unpacker zeroed
 * (@ref _llk_unpack_unary_operand_reuse_dest_mop_config_ zeroes it for every DEST_TO_SRCA, whatever the Dest width). It is not taken
 * - with direct indexing, whose init programs only the DI replay;
 * - with acc_to_dest, which means Dest plus Dest plus SrcB and has no move-free form;
 * - with a 32-bit Dest (Float32 or Int32), where the MOVD2A narrows the operand to the source register format and the move-free add would not, so those keep
 *   the move and their results. The Dest width is the one this thread last gave @ref _llk_math_srcAB_hw_configure_; before that call it is unknown and the
 *   move is kept.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam reuse_dest: values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam ENABLE_DIRECT_INDEXING: Direct-indexing instruction variant
 * @param acc_to_dest: Whether the result accumulates into dest
 * @return true when the tile runs move-free.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, EltwiseBinaryReuseDestType reuse_dest, bool ENABLE_DIRECT_INDEXING>
inline bool _llk_math_eltwise_binary_reuse_dest_move_free_selected_([[maybe_unused]] const bool acc_to_dest)
{
    if constexpr (ENABLE_DIRECT_INDEXING || !eltwise_binary_reuse_dest_move_free<ELTWISE_BINARY_TYPE, reuse_dest>())
    {
        return false;
    }
    else
    {
        // The Dest width is read from the ALU config shadow, which holds what this thread last wrote through _configure_alu_cfg_. That function skips a
        // call whose {type, srca, srcb} equal what is programmed, and EN_32BIT_DEST is not part of that key (see AluCfgState), so a call with the same type and
        // formats at another Dest width leaves the shadow, and the hardware, at the old width. The shadow is therefore consistent with the hardware, and
        // this is the first caller to pick the instructions it issues from that bit instead of only skipping a cfg write: a kernel that changes the Dest
        // width must go through _llk_math_srcAB_hw_configure_ (it marks the shadow UNCONFIGURED first) before the init that calls this.
        const bool dest_16bit = alu_cfg.programmed.type != AluCfgType::UNCONFIGURED && !alu_cfg.words.f.ALU_ACC_CTRL_Fp32_enabled;
        return !acc_to_dest && dest_16bit;
    }
}

//----------------------
// Phase-major HiFi ELWMUL, shared by the plain, dest-reuse and broadcast paths.
//
// Phase-major order gives every row group phase 0, then every row group phase 1, and so on, so a dependent phase follows its producer after a whole pass
// of row groups instead of stalling on the dest rows the previous phase has just written.
// Only the shape differs per path: a pass covers the whole tile (plain, scalar broadcast) or one face (dest reuse, row/column broadcast).
//----------------------

/// Whether the execute of the HiFi Elwmul that the last @ref _llk_math_eltwise_binary_init_ on this Neo set up issues the non-accumulating phase 0 itself
/// (dest-reuse phase-major schedule only, acc_to_dest false; plain phase-major replays phase 0 inside its MOP). Init decides it from the source formats, the tile shape and acc_to_dest, and execute only
/// reads it, so a format or acc_to_dest argument that changes after init cannot send execute down a schedule init did not program. Per Neo (thread_local in
/// the metal build, so each of the four Neos has its own copy), defined here instead of in the firmware, which stays free of op state. It is zero-initialised
/// kernel thread bss (do_thread_crt1 clears it at kernel start), so a kernel without a HiFi plain or dest-reuse multiply does not carry it.
#ifdef ENV_LLK_INFRA
static bool eltwise_binary_issue_phase0 = false;
#else
inline thread_local bool eltwise_binary_issue_phase0 = false;
#endif

/// Whether the last non-direct-indexing @ref _llk_math_eltwise_binary_init_ on this Neo was a HiFi ELWMUL (its MATH_FIDELITY_TYPE is not LoFi). Every such init
/// writes it, so an init at LoFi, ELWADD or ELWSUB clears what an earlier HiFi init left. Execute asserts that its own fidelity template agrees with it (an
/// init at HiFi and an execute at LoFi skips phase 0, an init at LoFi and an execute at HiFi issues phase 0 for a MOP that does not expect it), and reads it
/// for nothing else, so it carries no code in a build with asserts off beyond the init store. Declared like @ref eltwise_binary_issue_phase0.
#ifdef ENV_LLK_INFRA
static bool eltwise_binary_hifi_init = false;
#else
inline thread_local bool eltwise_binary_hifi_init = false;
#endif

/// The path a phase-major schedule is built for.
enum class PhaseMajorPath : std::uint8_t
{
    PLAIN,  ///< two operands from L1, a pass is the whole four-face tile
    REUSE,  ///< one operand from dest, a pass is one face (two row groups)
    SCALAR, ///< scalar broadcast, a pass is the whole tile (2, 4 or 8 row groups)
    ROW,    ///< row broadcast, a pass is one face (two row groups)
    COL     ///< column broadcast, a pass is one face (two row groups)
};

template <BroadcastType BROADCAST_TYPE, EltwiseBinaryReuseDestType reuse_dest>
constexpr PhaseMajorPath phase_major_path()
{
    if constexpr (BROADCAST_TYPE == BroadcastType::NONE)
    {
        return reuse_dest == EltwiseBinaryReuseDestType::NONE ? PhaseMajorPath::PLAIN : PhaseMajorPath::REUSE;
    }
    else
    {
        return BROADCAST_TYPE == BroadcastType::SCALAR ? PhaseMajorPath::SCALAR
                                                       : (BROADCAST_TYPE == BroadcastType::ROW ? PhaseMajorPath::ROW : PhaseMajorPath::COL);
    }
}

/// Replay bank 0 holds 32 slots and its last one flips the bank, so recorded bodies stay below it (the Quasar SFPU quant family keeps to the same bound).
constexpr std::uint32_t REPLAY_BANK_SWITCH_SLOT = 31;

/**
 * @brief First replay slot of a broadcast HiFi schedule that records @p LEN slots.
 *
 * SFPU code on the math thread records its bodies into the same bank-0 replay buffer, from slot 0 upwards: tanh 0 to 2, approximate gelu 0 to 3, mac 0 and the
 * quant family 0 to 18 (requant 6 to 14, dequant 15 to 18). A schedule that replays from the low slots loses them to the init of such an SFPU op that follows
 * its own init, and the op it follows loses its body to the init of the schedule. The broadcast schedules sit at the top of the bank instead, ending below the
 * bank switch slot, so a flow with one init per op and a tile loop of multiply then SFPU op keeps both. The longest schedules are plain and scalar HiFi ELWMUL on a full tile
 * (15 slots, 16 to 30; 7 slots, 24 to 30 for two faces), which still overlap dequant (15 to 18) and the long bodies of lcm and the other integer ops; those
 * need the schedule's init after theirs.
 *
 * @tparam LEN: Slots the schedule records, at most the slots below the bank switch slot
 */
template <std::uint32_t LEN>
constexpr std::uint32_t broadcast_replay_base()
{
    static_assert(LEN > 0 && LEN <= REPLAY_BANK_SWITCH_SLOT, "the broadcast replay schedule must fit in the slots below the bank switch slot");
    return REPLAY_BANK_SWITCH_SLOT - LEN;
}

/// Replay slots of the row and column broadcast schedule: phase 0 of both row groups.
constexpr std::uint32_t FACE_BROADCAST_REPLAY_LEN = 2;
/// Most replay slots the high-fidelity broadcast fallback (a tile the phase-major schedule does not take) records: phase_count - 1, at most 3.
constexpr std::uint32_t FALLBACK_BROADCAST_REPLAY_LEN_MAX = 3;

/**
 * @brief The one gate for the phase-major schedule. Init (addrmod and MOP config) and the broadcast init ask it; the execute does not
 * ask again: it follows the MOP init programmed, and the dest-reuse path reads the decision init stored in @ref eltwise_binary_issue_phase0.
 *
 * The one exception is the HiFi3 and HiFi4 column broadcast pass of a four-face tile: the broadcast init asks @ref broadcast_column_pairs_selected first
 * (llk_math_eltwise_binary_broadcast.h), and a tile it selects runs that one-face-row pass without asking this gate. Every other tile asks this gate.
 *
 * Compile time: ELWMUL with a fidelity above LoFi and no direct indexing; the face-local and broadcast paths also need a face of two row groups
 * (MAX_FACE_R_DIM == 2 * ELTWISE_MATH_ROWS), so four-row builds keep the plain MOP. Run time: more than one phase, plus the tile shapes per path:
 * - PLAIN: 1, 2 or 4 faces (2, 4 or 8 row groups).
 * - REUSE: no acc_to_dest (it keeps the plain MOP).
 * - SCALAR: 1, 2 or 4 faces (2, 4 or 8 row groups).
 * - ROW/COL: any number of faces.
 * One-face tiles take the phase-major schedule too: on the Quasar emulator it is 15 % fewer math cycles at HiFi2 (row, column, scalar) and 44 to 46 % fewer
 * for one-face scalar at HiFi3 and HiFi4, and no one-face id is slower.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: values = <NONE/COL/ROW/SCALAR>
 * @tparam reuse_dest: values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>, not NONE only with BROADCAST_TYPE NONE
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @tparam ENABLE_DIRECT_INDEXING: Direct-indexing instruction variant, which never runs phase-major
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: Whether the result accumulates into dest; only dest reuse reads it.
 * @return true when the tile runs phase-major.
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    BroadcastType BROADCAST_TYPE,
    EltwiseBinaryReuseDestType reuse_dest,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    bool ENABLE_DIRECT_INDEXING>
inline bool _llk_math_eltwise_binary_phase_major_selected_(
    const MathFidelitySchedule fidelity, [[maybe_unused]] const ckernel::TensorShape& tensor_shape, [[maybe_unused]] const bool acc_to_dest)
{
    constexpr PhaseMajorPath PATH = phase_major_path<BROADCAST_TYPE, reuse_dest>();
    if constexpr (ENABLE_DIRECT_INDEXING || ELTWISE_BINARY_TYPE != EltwiseBinaryType::ELWMUL || MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi)
    {
        return false;
    }
    else if constexpr (PATH != PhaseMajorPath::PLAIN && MAX_FACE_R_DIM != 2 * ELTWISE_MATH_ROWS)
    {
        return false;
    }
    else
    {
        if (fidelity.phase_count <= 1)
        {
            return false;
        }
        if constexpr (PATH == PhaseMajorPath::PLAIN)
        {
            const std::uint32_t groups = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
            return groups == 2 || groups == 4 || groups == 8;
        }
        else if constexpr (PATH == PhaseMajorPath::REUSE)
        {
            return !acc_to_dest && padded_face_rows(tensor_shape) == MAX_FACE_R_DIM;
        }
        else if constexpr (PATH == PhaseMajorPath::SCALAR)
        {
            const std::uint32_t groups = tensor_shape.total_num_faces() * (MAX_FACE_R_DIM / ELTWISE_MATH_ROWS);
            return tensor_shape.face_r_dim == MAX_FACE_R_DIM && (groups == 2 || groups == 4 || groups == 8);
        }
        else
        {
            return tensor_shape.face_r_dim == MAX_FACE_R_DIM;
        }
    }
}

/**
 * @brief Program the address mods of the phase-major schedule of a path.
 *
 * ADDR_MOD_0 steps a row group. A second slot rewinds to the start of the pass (the tile, or the face) and steps the fidelity phase: ADDR_MOD_3 for PLAIN,
 * SCALAR, ROW and COL, ADDR_MOD_2 for REUSE (its ADDR_MOD_3 is the dest-to-source move). ROW/COL also program ADDR_MOD_2 for the move to the next face.
 *
 * @note For REUSE this overrides ADDR_MOD_0 and ADDR_MOD_2 that @ref _llk_math_eltwise_binary_addrmod_ programmed, so run it after that function; its
 *       ADDR_MOD_1 ends the face.
 *
 * @tparam PATH: Path the schedule is for
 * @param fidelity: Resolved source-format phase schedule with phase_count > 1.
 * @param tile_row_stride: Dest rows per tile, used to rewind or advance to the next tile.
 * @param auto_inc_dest: When true, advance Dest by one tile after each tile instead of rewinding.
 */
template <PhaseMajorPath PATH>
inline void _llk_math_eltwise_binary_phase_major_addrmod_(
    const MathFidelitySchedule fidelity, const std::uint32_t tile_row_stride = 0u, const bool auto_inc_dest = false)
{
    if constexpr (PATH == PhaseMajorPath::PLAIN)
    {
        const std::int16_t rewind = static_cast<std::int16_t>(tile_row_stride - ELTWISE_MATH_ROWS);
        addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}
            .set(ADDR_MOD_0);
        addr_mod_t {
            .srca     = {.clr = 1},
            .srcb     = {.clr = 1},
            .dest     = {.incr = static_cast<std::uint16_t>(auto_inc_dest ? static_cast<std::int16_t>(ELTWISE_MATH_ROWS) : static_cast<std::int16_t>(-rewind))},
            .fidelity = {.clr = 1}}
            .set(ADDR_MOD_1);
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(-rewind)}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
    }
    else if constexpr (PATH == PhaseMajorPath::SCALAR)
    {
        addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = 0}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}
            .set(ADDR_MOD_0);
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
    }
    else
    {
        // Two's-complement rewind to the first row group of the face; val() masks the increment to the field width.
        constexpr std::uint32_t rewind = ELTWISE_MATH_ROWS;
        if constexpr (PATH == PhaseMajorPath::REUSE)
        {
            addr_mod_t {
                .srca     = {.incr = ELTWISE_MATH_ROWS},
                .srcb     = {.incr = ELTWISE_MATH_ROWS},
                .dest     = {.incr = ELTWISE_MATH_ROWS},
                .fidelity = {.incr = 0, .clr = 0}}
                .set(ADDR_MOD_0);
            addr_mod_t {
                .srca     = {.incr = static_cast<std::uint8_t>(-rewind)},
                .srcb     = {.incr = static_cast<std::uint8_t>(-rewind)},
                .dest     = {.incr = static_cast<std::uint16_t>(-rewind)},
                .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
                .set(ADDR_MOD_2);
        }
        else
        {
            constexpr bool COL                = PATH == PhaseMajorPath::COL;
            constexpr std::uint32_t srcb_step = COL ? ELTWISE_MATH_ROWS : 0;
            addr_mod_t {
                .srca     = {.incr = ELTWISE_MATH_ROWS},
                .srcb     = {.incr = static_cast<std::uint8_t>(srcb_step)},
                .dest     = {.incr = ELTWISE_MATH_ROWS},
                .fidelity = {.incr = 0, .clr = 0}}
                .set(ADDR_MOD_0);
            addr_mod_t {
                .srca     = {.incr = static_cast<std::uint8_t>(-rewind)},
                .srcb     = {.incr = 0, .clr = COL},
                .dest     = {.incr = static_cast<std::uint16_t>(-rewind)},
                .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
                .set(ADDR_MOD_3);
            // Next face
            addr_mod_t {
                .srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = 0, .clr = COL}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 1}}
                .set(ADDR_MOD_2);
        }
    }
}

/**
 * @brief Program the MOP of the phase-major schedule of a path (the address mods come from @ref _llk_math_eltwise_binary_phase_major_addrmod_).
 *
 * - REUSE: one face, phase_count - 1 phases of two row groups; phase 0 is issued by execute.
 * - PLAIN and SCALAR: 2, 4 or 8 row groups; non-accumulating phase 0 is replayed from GROUPS replay slots, and with three or more phases
 *   GROUPS - 1 more slots hold the step ops of a later phase. The slots sit at the top of replay bank 0 (@ref broadcast_replay_base) so SFPU bodies recorded
 *   from slot 0 upwards do not overlap them: 2 * GROUPS - 1 slots at most, from 32 - 2 * GROUPS (GROUPS 8: 16 to 30).
 * - ROW/COL: per face phase_count phases of two row groups; a non-accumulating phase 0 is replayed from two replay slots, 29 and 30.
 * The broadcast paths keep the replay buffer as main's HiFi broadcast already does: a row or column pass is a face, so issuing its phase 0 from the math thread
 * would need a MOP run per face with its own end ops, and the scalar schedule would give up the single MOP run per tile.
 *
 * @tparam PATH: Path the schedule is for
 * @param fidelity: Resolved source-format phase schedule with phase_count > 1.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: When true, phase 0 accumulates into dest as well and runs in the MOP.
 * @param num_tiles: Tiles per MOP run (PLAIN and SCALAR only; > 1 needs the non-accumulating plain schedule).
 */
template <PhaseMajorPath PATH>
inline void _llk_math_eltwise_binary_phase_major_mop_(
    const MathFidelitySchedule fidelity,
    [[maybe_unused]] const ckernel::TensorShape& tensor_shape,
    const bool acc_to_dest,
    const std::uint32_t num_tiles = 1u)
{
    if constexpr (PATH == PhaseMajorPath::PLAIN || PATH == PhaseMajorPath::SCALAR)
    {
        constexpr std::uint32_t BCAST   = PATH == PhaseMajorPath::SCALAR ? p_elwise::SRCB_BCAST_ALL : p_elwise::SRCB_NO_BCAST;
        constexpr std::uint32_t CLR_END = PATH == PhaseMajorPath::SCALAR ? p_elwise::CLR_SRCAB_VLD : p_setrwc::CLR_AB;
        // The replay lengths are encoded in the instructions, so each tile size gets its own instantiation.
        const auto program_tile = [&](const auto groups_constant)
        {
            constexpr std::uint32_t GROUPS = decltype(groups_constant)::value;

            constexpr std::uint8_t LAST_AM    = (PATH == PhaseMajorPath::PLAIN) ? ADDR_MOD_1 : ADDR_MOD_3;
            constexpr std::uint32_t step_acc  = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
            constexpr std::uint32_t phase_acc = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
            constexpr std::uint32_t last      = TT_OP_ELWMUL(CLR_END, 1 /*en_dst_acc*/, BCAST, LAST_AM, 0 /*dst*/);

            if (acc_to_dest)
            {
                ckernel_template temp(fidelity.phase_count /*outer loop: all phases accumulate*/, GROUPS /*inner loop*/, step_acc);
                temp.set_last_inner_loop_instr(phase_acc);
                temp.set_last_outer_loop_instr(last);
                temp.program_bank0_sw_cntl(instrn_buffer);
                return;
            }
            {
                // GROUPS slots from REPLAY_BASE hold phase 0 without accumulate; with three or more phases, GROUPS - 1 more hold a later phase's step ops.
                // Two phases need only the phase 0 replay, which skips loading the GROUPS - 1 later-phase slots of the general path.
                constexpr std::uint32_t REPLAY_BASE = broadcast_replay_base<2 * GROUPS - 1>();
                constexpr std::uint32_t replay_phase0 =
                    TT_OP_REPLAY(REPLAY_BASE /*start_idx*/, GROUPS, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
                if (fidelity.phase_count == 2)
                {
                    load_replay_buf<REPLAY_BASE, GROUPS>(
                        []
                        {
#pragma GCC unroll 8
                            for (std::uint32_t g = 0; g < GROUPS - 1; ++g)
                            {
                                TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                            }
                            TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
                        });
                    ckernel_template temp(num_tiles, GROUPS, step_acc);
                    temp.set_start_op(replay_phase0);
                    temp.set_last_inner_loop_instr(last);
                    temp.set_last_outer_loop_instr(last);
                    temp.program_bank0_sw_cntl(instrn_buffer);
                    return;
                }
                load_replay_buf<REPLAY_BASE, 2 * GROUPS - 1>(
                    []
                    {
#pragma GCC unroll 8
                        for (std::uint32_t g = 0; g < GROUPS - 1; ++g)
                        {
                            TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                        }
                        TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
#pragma GCC unroll 8
                        for (std::uint32_t g = 0; g < GROUPS - 1; ++g)
                        {
                            TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                        }
                    });
                ckernel_template temp(
                    num_tiles,
                    fidelity.phase_count - 1,
                    TT_OP_REPLAY(REPLAY_BASE + GROUPS /*start_idx*/, GROUPS - 1, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/),
                    phase_acc);
                temp.set_start_op(replay_phase0);
                temp.set_last_inner_loop_instr(last);
                temp.set_last_outer_loop_instr(last);
                temp.program_bank0_sw_cntl(instrn_buffer);
            }
        };
        const std::uint32_t tile_groups = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
        if (tile_groups == 8)
        {
            program_tile(std::integral_constant<std::uint32_t, 8> {});
        }
        else if (tile_groups == 2)
        {
            program_tile(std::integral_constant<std::uint32_t, 2> {});
        }
        else
        {
            program_tile(std::integral_constant<std::uint32_t, 4> {});
        }
    }
    else if constexpr (PATH == PhaseMajorPath::REUSE)
    {
        constexpr std::uint32_t step = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0 /*dst*/);
        constexpr std::uint32_t turn = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0 /*dst*/);
        constexpr std::uint32_t end  = TT_OP_ELWMUL(p_setrwc::CLR_AB, 1 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1, 0 /*dst*/);

        ckernel_template temp(1 /*outer loop*/, fidelity.phase_count - 1 /*inner loop: phase 0 is issued before the MOP run*/, step, turn);
        temp.set_last_inner_loop_instr(end);
        temp.set_last_outer_loop_instr(end);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        // Face-local: per face, phase 0 on both row groups, then phase 1 on both, and so on, so a dependent phase issues 2 instructions behind its producer.
        constexpr bool COL            = PATH == PhaseMajorPath::COL;
        constexpr std::uint32_t BCAST = COL ? p_elwise::SRCB_BCAST_COL : p_elwise::SRCB_BCAST_ROW;

        constexpr std::uint32_t step     = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
        constexpr std::uint32_t turn     = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
        constexpr std::uint32_t face_end = TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/);
        constexpr std::uint32_t tile_end = TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/);

        ckernel_template temp(tensor_shape.total_num_faces() /*outer loop: faces*/, fidelity.phase_count /*inner loop: phases*/, step, turn);
        if (!acc_to_dest)
        {
            constexpr std::uint32_t REPLAY_BASE = broadcast_replay_base<FACE_BROADCAST_REPLAY_LEN>();
            load_replay_buf<REPLAY_BASE, FACE_BROADCAST_REPLAY_LEN>(
                []
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
                });
            temp.set_inner_loop_len(fidelity.phase_count - 1);
            temp.set_start_op(
                TT_OP_REPLAY(REPLAY_BASE /*start_idx*/, FACE_BROADCAST_REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
        }
        temp.set_last_inner_loop_instr(face_end);
        temp.set_last_outer_loop_instr(tile_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Sets up mop config for elementwise binary operations.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 * @param acc_to_dest: When true, accumulate the result into the destination register instead of overwriting
 * @param auto_inc_dest: When true, advance the Dest row counter across tiles so batched or sequential calls need no per-tile base write.
 * @param num_tiles: Number of tiles to execute per MOP launch (1..MOP_LOOP_LEN_MAX; >1 supported on plain LoFi and plain non-acc phase-major HiFi).
 * @note The phase-major schedule (see @ref _llk_math_eltwise_binary_phase_major_selected_) does not use this function; init runs it only for the plain MOP.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, EltwiseBinaryReuseDestType reuse_dest>
inline void _llk_math_eltwise_binary_mop_config_(
    const MathFidelitySchedule fidelity,
    const ckernel::TensorShape& tensor_shape,
    bool acc_to_dest              = false,
    bool auto_inc_dest            = false,
    const std::uint32_t num_tiles = 1u)
{
    const std::uint32_t rows_per_mop_run = (reuse_dest != EltwiseBinaryReuseDestType::NONE) ? padded_face_rows(tensor_shape) : padded_tile_rows(tensor_shape);
    const bool high_fidelity             = fidelity.phase_count > 1;
    // HiFi phases accumulate partial products, including with dest reuse; overwrite mode handles the first phase separately.
    const std::uint32_t EN_DST_ACC = acc_to_dest ? 1u : (high_fidelity ? 1u : 0u);

    const std::uint32_t row_groups = (rows_per_mop_run >> rows_log2(ELTWISE_MATH_ROWS));
    LLK_ASSERT(row_groups > 0, "Eltwise binary must consume at least one group of rows");

    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        if (!high_fidelity && (num_tiles > 1u || (acc_to_dest && auto_inc_dest)))
        {
            const std::uint32_t step_op = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);
            const std::uint32_t tile_end_op =
                eltwise_binary_func<ELTWISE_BINARY_TYPE, p_setrwc::CLR_AB, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1>(EN_DST_ACC);
            const std::uint32_t last_tile_end_op =
                (acc_to_dest && auto_inc_dest)
                    ? eltwise_binary_func<ELTWISE_BINARY_TYPE, p_setrwc::CLR_AB, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(EN_DST_ACC)
                    : tile_end_op;
            ckernel_template temp(num_tiles, row_groups, step_op);
            temp.set_last_inner_loop_instr(tile_end_op);
            temp.set_last_outer_loop_instr(last_tile_end_op);
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
    }

    const std::uint32_t eltwise_binary_op = high_fidelity
                                                ? eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(EN_DST_ACC)
                                                : eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);

    const std::uint32_t MOP_OUTER_LOOP = row_groups;
    const std::uint32_t MOP_INNER_LOOP = fidelity.phase_count;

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

/**
 * @brief Sets up the whole-tile MOP of the move-free ELWADD/ELWSUB with DEST_TO_SRCA (see @ref _llk_math_eltwise_binary_reuse_dest_move_free_selected_).
 *
 * One MOP run per tile: faces x row groups of ELW accumulating into Dest on the SrcA the unpacker zeroed, CLR_AB closes each face.
 *
 * @tparam ELTWISE_BINARY_TYPE: ELWADD or ELWSUB
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE>
inline void _llk_math_eltwise_binary_reuse_dest_move_free_mop_config_(const ckernel::TensorShape& tensor_shape)
{
    static_assert(
        ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB, "move-free reuse is ELWADD/ELWSUB only");
    constexpr std::uint32_t EN_DST_ACC      = 1;
    const std::uint32_t row_groups_per_face = padded_face_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
    LLK_ASSERT(row_groups_per_face > 0, "Eltwise binary must consume at least one group of rows");
    const std::uint32_t acc_op     = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);
    const std::uint32_t acc_op_clr = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_setrwc::CLR_AB, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1>(EN_DST_ACC);
    ckernel_template temp(tensor_shape.total_num_faces(), row_groups_per_face, acc_op);
    temp.set_last_inner_loop_instr(acc_op_clr);
    temp.set_last_outer_loop_instr(acc_op_clr);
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
 * @param auto_inc_dest: When true, advance Dest across tiles of a batch.
 * @param num_tiles: Tiles per MOP run; > 1 only for LoFi.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE>
inline void _llk_math_eltwise_di_binary_mop_config_(
    const MathFidelitySchedule fidelity,
    const ckernel::TensorShape& tensor_shape,
    bool acc_to_dest              = false,
    bool auto_inc_dest            = false,
    const std::uint32_t num_tiles = 1u)
{
    const std::uint32_t total_num_rows_per_tile = padded_tile_rows(tensor_shape);
    const std::uint32_t REPLAY_BUF_LEN          = total_num_rows_per_tile >> rows_log2(ELTWISE_MATH_ROWS);
    LLK_ASSERT(REPLAY_BUF_LEN > 0, "Eltwise binary replay must consume at least one group of rows");
    const std::uint32_t MOP_INNER_LOOP = fidelity.phase_count;
    const bool high_fidelity           = fidelity.phase_count > 1;
    const std::uint32_t EN_DST_ACC     = acc_to_dest ? 1u : static_cast<std::uint32_t>(high_fidelity);

    const std::uint32_t last_off = ((REPLAY_BUF_LEN - 1) * ELTWISE_MATH_ROWS) >> 2;
    if (!high_fidelity)
    {
        if (acc_to_dest && auto_inc_dest && num_tiles > 1u)
        {
            constexpr std::uint8_t INSTR_MOD_ACC = ((p_elwise::SRCB_NO_BCAST << 0) | (1u << 2));
            const std::uint32_t last_stay = [&]() -> std::uint32_t
            {
                if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
                    return TT_OP_ELWADDDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_1, last_off);
                else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
                    return TT_OP_ELWSUBDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_1, last_off);
                else
                    return TT_OP_ELWMULDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_1, last_off);
            }();
            const std::uint32_t last_adv = [&]() -> std::uint32_t
            {
                if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
                    return TT_OP_ELWADDDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_2, last_off);
                else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
                    return TT_OP_ELWSUBDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_2, last_off);
                else
                    return TT_OP_ELWMULDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_2, last_off);
            }();
            if (REPLAY_BUF_LEN == 1u)
            {
                ckernel_template temp(1u, num_tiles, last_stay);
                temp.set_last_outer_loop_instr(last_adv);
                temp.program_bank0_sw_cntl(instrn_buffer);
            }
            else
            {
                load_replay_buf(
                    0u,
                    REPLAY_BUF_LEN - 1,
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
                                (i * ELTWISE_MATH_ROWS) >> 2,
                                (i * ELTWISE_MATH_ROWS) >> 2,
                                ADDR_MOD_0,
                                (i * ELTWISE_MATH_ROWS) >> 2);
                        }
                    });
                ckernel_template temp(1u, num_tiles, TT_OP_REPLAY(0, REPLAY_BUF_LEN - 1, 0, 0, 0, 0), last_stay);
                temp.set_last_outer_loop_instr(last_adv);
                temp.program_bank0_sw_cntl(instrn_buffer);
            }
            return;
        }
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
                        (i * ELTWISE_MATH_ROWS) >> 2,
                        (i * ELTWISE_MATH_ROWS) >> 2,
                        ADDR_MOD_0,
                        (i * ELTWISE_MATH_ROWS) >> 2);
                }
                eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                    p_setrwc::CLR_AB,
                    EN_DST_ACC,
                    p_elwise::SRCB_NO_BCAST,
                    last_off,
                    last_off,
                    ADDR_MOD_2,
                    last_off);
            });
        ckernel_template temp(num_tiles, 1u, TT_OP_REPLAY(0, REPLAY_BUF_LEN, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    constexpr std::uint8_t INSTR_MOD_ACC = ((p_elwise::SRCB_NO_BCAST << 0) | (1u << 2));
    const std::uint32_t phase_acc_last = [&]() -> std::uint32_t
    {
        if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
            return TT_OP_ELWADDDI(p_elwise::CLR_NONE, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_1, last_off);
        else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
            return TT_OP_ELWSUBDI(p_elwise::CLR_NONE, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_1, last_off);
        else
            return TT_OP_ELWMULDI(p_elwise::CLR_NONE, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_1, last_off);
    }();
    const std::uint32_t final_last = [&]() -> std::uint32_t
    {
        if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
            return TT_OP_ELWADDDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_2, last_off);
        else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
            return TT_OP_ELWSUBDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_2, last_off);
        else
            return TT_OP_ELWMULDI(p_setrwc::CLR_AB, INSTR_MOD_ACC, last_off, last_off, ADDR_MOD_2, last_off);
    }();

    if (acc_to_dest)
    {
        if (REPLAY_BUF_LEN == 1)
        {
            ckernel_template temp(1u, MOP_INNER_LOOP, phase_acc_last);
            temp.set_last_outer_loop_instr(final_last);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            load_replay_buf(
                0u,
                REPLAY_BUF_LEN - 1,
                false,
                0,
                0,
                [&]()
                {
                    for (std::uint32_t i = 0; i < REPLAY_BUF_LEN - 1; ++i)
                    {
                        eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                            p_elwise::CLR_NONE,
                            1,
                            p_elwise::SRCB_NO_BCAST,
                            (i * ELTWISE_MATH_ROWS) >> 2,
                            (i * ELTWISE_MATH_ROWS) >> 2,
                            ADDR_MOD_0,
                            (i * ELTWISE_MATH_ROWS) >> 2);
                    }
                });
            ckernel_template temp(1u, MOP_INNER_LOOP, TT_OP_REPLAY(0, REPLAY_BUF_LEN - 1, 0, 0, 0, 0), phase_acc_last);
            temp.set_last_outer_loop_instr(final_last);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }
    else
    {
        const std::uint32_t total_slots = 2 * REPLAY_BUF_LEN - 1;
        load_replay_buf(
            0u,
            total_slots,
            false,
            0,
            0,
            [&]()
            {
                for (std::uint32_t i = 0; i < REPLAY_BUF_LEN - 1; ++i)
                {
                    eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                        p_elwise::CLR_NONE,
                        0,
                        p_elwise::SRCB_NO_BCAST,
                        (i * ELTWISE_MATH_ROWS) >> 2,
                        (i * ELTWISE_MATH_ROWS) >> 2,
                        ADDR_MOD_0,
                        (i * ELTWISE_MATH_ROWS) >> 2);
                }
                eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                    p_elwise::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, last_off, last_off, ADDR_MOD_1, last_off);
                for (std::uint32_t i = 0; i < REPLAY_BUF_LEN - 1; ++i)
                {
                    eltwise_di_binary_func<ELTWISE_BINARY_TYPE>(
                        p_elwise::CLR_NONE,
                        1,
                        p_elwise::SRCB_NO_BCAST,
                        (i * ELTWISE_MATH_ROWS) >> 2,
                        (i * ELTWISE_MATH_ROWS) >> 2,
                        ADDR_MOD_0,
                        (i * ELTWISE_MATH_ROWS) >> 2);
                }
            });
        const std::uint32_t replay_p0 = TT_OP_REPLAY(0, REPLAY_BUF_LEN, 0, 0, 0, 0);
        if (REPLAY_BUF_LEN == 1)
        {
            ckernel_template temp(1u, MOP_INNER_LOOP - 1, phase_acc_last);
            temp.set_start_op(replay_p0);
            temp.set_last_outer_loop_instr(final_last);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            const std::uint32_t replay_acc = TT_OP_REPLAY(REPLAY_BUF_LEN, REPLAY_BUF_LEN - 1, 0, 0, 0, 0);
            ckernel_template temp(1u, MOP_INNER_LOOP - 1, replay_acc, phase_acc_last);
            temp.set_start_op(replay_p0);
            temp.set_last_outer_loop_instr(final_last);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }
}

//----------------------

/**
 * @brief Sets up addrmods for elementwise binary operations.
 *
 * @note The phase-major schedule (@ref _llk_math_eltwise_binary_phase_major_addrmod_) overrides ADDR_MOD_0 (no fidelity clear) and ADDR_MOD_2 (row
 * rewind) for reuse, and ADDR_MOD_0, ADDR_MOD_1 and ADDR_MOD_3 for plain, so run this function before it.
 *
 * @param fidelity: Resolved source-format phase schedule.
 * @param tile_row_stride: Dest rows per tile, used to rewind or advance to the next tile.
 * @param auto_inc_dest: When true, advance Dest by one tile after each tile instead of rewinding.
 * @param plain_cr_dest: When true (reuse_dest NONE), program the plain Dest addressing.
 * @param acc_to_dest: When true, program the accumulating variant.
 */
inline void _llk_math_eltwise_binary_addrmod_(
    const MathFidelitySchedule fidelity,
    const std::uint32_t tile_row_stride = 0u,
    const bool auto_inc_dest            = false,
    const bool plain_cr_dest            = false,
    const bool acc_to_dest              = false)
{
    const bool high_fidelity = fidelity.phase_count > 1;

    addr_mod_t {
        .srca     = {.incr = ELTWISE_MATH_ROWS},
        .srcb     = {.incr = ELTWISE_MATH_ROWS},
        .dest     = {.incr = ELTWISE_MATH_ROWS},
        .fidelity = {.incr = 0, .clr = high_fidelity}}
        .set(ADDR_MOD_0);

    if (plain_cr_dest)
    {
        const std::int16_t rewind = static_cast<std::int16_t>(tile_row_stride - ELTWISE_MATH_ROWS);
        const bool am1_advances   = auto_inc_dest && !acc_to_dest;
        addr_mod_t {
            .srca     = {.clr = 1},
            .srcb     = {.clr = 1},
            .dest     = {.incr = static_cast<std::uint16_t>(am1_advances ? static_cast<std::int16_t>(ELTWISE_MATH_ROWS) : static_cast<std::int16_t>(-rewind))},
            .fidelity = {.incr = 0, .clr = high_fidelity}}
            .set(ADDR_MOD_1);
    }
    else
    {
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);
    }

    if (high_fidelity)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
    }
    else if (plain_cr_dest && acc_to_dest && auto_inc_dest)
    {
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}.set(ADDR_MOD_2);
    }
}

//----------------------
// Direct Indexing Method
//----------------------
/**
 * @brief Sets up addrmods for elementwise binary operations using the direct-indexing instruction variant.
 *
 * @param fidelity: Resolved source-format phase schedule.
 * @param tile_row_stride: Dest rows per tile, used to rewind or advance to the next tile.
 * @param auto_inc_dest: When true, advance Dest by one tile after each tile instead of rewinding.
 */
inline void _llk_math_eltwise_di_binary_addrmod_(
    const MathFidelitySchedule fidelity, const std::uint32_t tile_row_stride = 0u, const bool auto_inc_dest = false)
{
    const bool high_fidelity = fidelity.phase_count > 1;
    addr_mod_t {}.set(ADDR_MOD_0);
    if (high_fidelity)
    {
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 0, .cr = 0},
            .srcb     = {.incr = 0, .clr = 0, .cr = 0},
            .dest     = {.incr = 0, .clr = 0, .cr = 0},
            .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
        }
            .set(ADDR_MOD_1);
    }
    else
    {
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 0}, .fidelity = {.incr = 0, .clr = 0}}.set(ADDR_MOD_1);
    }
    addr_mod_t {
        .srca     = {.clr = 1},
        .srcb     = {.clr = 1},
        .dest     = {.incr = static_cast<std::uint16_t>(auto_inc_dest ? tile_row_stride : 0u)},
        .fidelity = {.incr = 0, .clr = high_fidelity},
    }
        .set(ADDR_MOD_2);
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
 * @param acc_to_dest: When true, accumulate the result into the destination register instead of overwriting. With num_tiles > 1 the batch accumulates into one
 * Dest tile.
 * @param auto_inc_dest: When true, each tile of a batch advances Dest by one tile (RWC_D); init then also drains the math pipe (tensix_sync) and sets the Dest
 * section base. Required for num_tiles > 1 unless acc_to_dest.
 * @param num_tiles: Tiles per MOP run, in [1, MOP_LOOP_LEN_MAX], reuse_dest == NONE only. Batching is supported for LoFi (including direct indexing) and plain
 * non-accumulating phase-major HiFi; not for direct-indexing HiFi or destination reuse.
 * @note A non-accumulating batch writes num_tiles tiles from the active Dest section base: keep it within the section's tile capacity (@ref get_dest_max_tiles).
 * @note Plain phase-major HiFi ELWMUL without acc_to_dest records phase 0 into the top slots of replay bank 0, so run this init after any SFPU init that
 *       records into that bank (dequant, lcm, gcd) and again if one runs between multiplies.
 * @note On the unpack thread (T0): for reuse_dest == NONE pair with @ref _llk_unpack_binary_operands_init_; for DEST_TO_SRCA/DEST_TO_SRCB pair with
 *       @ref _llk_unpack_unary_operand_init_. For DEST_TO_SRCB its NOP only sets the dvalid of the source register that MOVD2B fills from Dest. For
 *       DEST_TO_SRCA it zeroes SrcA whatever the Dest width, and ELWADD/ELWSUB without acc_to_dest on a 16-bit Dest rely on that: they add SrcB into Dest with
 *       no move (@ref _llk_math_eltwise_binary_reuse_dest_move_free_selected_), so a dvalid-only unpack would add stale SrcA
 *       into Dest. On the pack thread, pair with @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_eltwise_binary_ runs the configured op with matching template args.
 * @note Pass the source register formats: for ELWMUL, init lowers the fidelity to the highest one they can use and skips phases they
 *       cannot use. Run init again whenever either format changes: init stores the schedule it programmed (@ref eltwise_binary_issue_phase0) and
 *       @ref _llk_math_eltwise_binary_ follows it, so an execute after a format change without a re-init runs the schedule of the old formats.
 * @note Use full-height faces for four-face tiles, and for single-face tiles with destination reuse; destination reuse derives its
 *       per-face dest-to-source moves from the tile shape.
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool ENABLE_DIRECT_INDEXING           = false>
inline void _llk_math_eltwise_binary_init_(
    const DataFormat src_a_format,
    const DataFormat src_b_format,
    const ckernel::TensorShape& tensor_shape,
    bool acc_to_dest              = false,
    bool auto_inc_dest            = false,
    const std::uint32_t num_tiles = 1u)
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

    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        LLK_ASSERT(num_tiles >= 1u && num_tiles <= MOP_LOOP_LEN_MAX, "Eltwise binary num_tiles must be in [1, MOP_LOOP_LEN_MAX]");
        LLK_ASSERT(
            acc_to_dest || num_tiles * padded_tile_rows(tensor_shape) <= ckernel::trisc::DEST_REGISTER_FULL_SIZE,
            "Eltwise binary non-accumulating batch must fit in Dest (the caller must also keep it inside the active sync section and 32-bit capacity)");
        LLK_ASSERT(
            num_tiles == 1u || acc_to_dest || auto_inc_dest,
            "Eltwise binary num_tiles > 1 needs acc_to_dest or auto_inc_dest, otherwise every tile lands in the same Dest tile");
        LLK_ASSERT(
            num_tiles == 1u || !ENABLE_DIRECT_INDEXING || fidelity.phase_count <= 1u, "Eltwise binary direct-indexing batching (num_tiles > 1) requires LoFi");
        if (auto_inc_dest)
        {
            // Only the auto_inc_dest path runs from this Dest base without execute rewriting it, so only it needs the base set after a full drain.
            ckernel::tensix_sync();
            ckernel::trisc::_set_dest_section_base_<TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
        }
    }
    else
    {
        LLK_ASSERT(num_tiles == 1u, "Eltwise binary destination reuse does not support num_tiles > 1");
    }
    const std::uint32_t tile_row_stride = padded_tile_rows(tensor_shape);
    if constexpr (ENABLE_DIRECT_INDEXING)
    {
        _llk_math_eltwise_di_binary_addrmod_(fidelity, tile_row_stride, auto_inc_dest);
        _llk_math_eltwise_di_binary_mop_config_<ELTWISE_BINARY_TYPE>(fidelity, tensor_shape, acc_to_dest, auto_inc_dest, num_tiles);
    }
    else
    {
        _llk_math_eltwise_binary_addrmod_(fidelity, tile_row_stride, auto_inc_dest, reuse_dest == EltwiseBinaryReuseDestType::NONE, acc_to_dest);
        const bool move_free =
            _llk_math_eltwise_binary_reuse_dest_move_free_selected_<ELTWISE_BINARY_TYPE, reuse_dest, false /*ENABLE_DIRECT_INDEXING*/>(acc_to_dest);
        const bool phase_major = _llk_math_eltwise_binary_phase_major_selected_<
            ELTWISE_BINARY_TYPE,
            BroadcastType::NONE,
            reuse_dest,
            MATH_FIDELITY_TYPE,
            false /*ENABLE_DIRECT_INDEXING*/>(fidelity, tensor_shape, acc_to_dest);
        if (phase_major)
        {
            LLK_ASSERT(
                num_tiles == 1u || (!acc_to_dest && reuse_dest == EltwiseBinaryReuseDestType::NONE),
                "Eltwise binary phase-major batching (num_tiles > 1) requires plain non-accumulating mode");
            constexpr PhaseMajorPath PATH = phase_major_path<BroadcastType::NONE, reuse_dest>();
            _llk_math_eltwise_binary_phase_major_addrmod_<PATH>(fidelity, tile_row_stride, auto_inc_dest);
            _llk_math_eltwise_binary_phase_major_mop_<PATH>(fidelity, tensor_shape, acc_to_dest, num_tiles);
        }
        else if (move_free)
        {
            // move_free is false unless the op and reuse type allow it; the guard keeps the other ops from instantiating the ELWADD/ELWSUB-only config
            if constexpr (eltwise_binary_reuse_dest_move_free<ELTWISE_BINARY_TYPE, reuse_dest>())
            {
                _llk_math_eltwise_binary_reuse_dest_move_free_mop_config_<ELTWISE_BINARY_TYPE>(tensor_shape);
            }
        }
        else
        {
            LLK_ASSERT(
                num_tiles == 1u || (reuse_dest == EltwiseBinaryReuseDestType::NONE && fidelity.phase_count <= 1u),
                "Eltwise binary non-phase-major batching (num_tiles > 1) requires plain LoFi mode");
            LLK_ASSERT(
                !(acc_to_dest && auto_inc_dest && fidelity.phase_count > 1u),
                "Eltwise binary non-phase-major HiFi with acc_to_dest does not support auto_inc_dest");
            _llk_math_eltwise_binary_mop_config_<ELTWISE_BINARY_TYPE, reuse_dest>(fidelity, tensor_shape, acc_to_dest, auto_inc_dest, num_tiles);
        }
        if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi)
        {
            // Plain phase-major replays phase 0 inside the MOP; only reuse_dest issues phase 0 from execute.
            eltwise_binary_issue_phase0 = phase_major && !acc_to_dest && (reuse_dest != EltwiseBinaryReuseDestType::NONE);
            eltwise_binary_hifi_init    = true;
        }
        else
        {
            // LoFi, ELWADD and ELWSUB never issue phase 0, and clear what an earlier HiFi init on this Neo left.
            eltwise_binary_issue_phase0 = false;
            eltwise_binary_hifi_init    = false;
        }
    }

    if constexpr (eltwise_binary_reuse_dest_move_free<ELTWISE_BINARY_TYPE, reuse_dest>())
    {
        // Every init of this op and reuse type stores the decision (false with direct indexing), so execute never reads one an earlier init left.
        eltwise_binary_reuse_move_free =
            _llk_math_eltwise_binary_reuse_dest_move_free_selected_<ELTWISE_BINARY_TYPE, reuse_dest, ENABLE_DIRECT_INDEXING>(acc_to_dest);
        eltwise_binary_reuse_move_free_face_rows = static_cast<std::uint8_t>(padded_face_rows(tensor_shape));
        eltwise_binary_reuse_move_free_num_faces = static_cast<std::uint8_t>(tensor_shape.total_num_faces());
    }

    if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        addr_mod_t {}.set(ADDR_MOD_3);
    }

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
 * before each MOP run, except for ELWADD/ELWSUB with DEST_TO_SRCA that init ran move-free (16-bit Dest, no acc_to_dest, no direct indexing): those run one
 * whole-tile MOP with no move, on the zeroed SrcA of the unpack. For HiFi ELWMUL on 16-row faces without acc_to_dest, the loop also issues the non-accumulating
 * phase 0 of both row groups after that copy, through the ADDR_MOD_0 and ADDR_MOD_2 that init programs, and the MOP runs the remaining phases. Plain HiFi
 * ELWMUL (reuse_dest NONE) issues nothing here: the MOP replays phase 0 itself, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam ENABLE_DIRECT_INDEXING: Must match @ref _llk_math_eltwise_binary_init_
 * @tparam SKIP_DST_ADDR: When true, skip setting the Dest address on entry; caller must have positioned RWC_D (e.g. via init auto_inc_dest).
 * @param tile_idx: Ignored with SKIP_DST_ADDR. Tile index into the destination register. If dest reg in 16-bit mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in
 * full mode. If dest reg in 32-bit mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @param tensor_shape: Contains all the information of the tensor shape: num faces, face row/col dim, etc. Must be the shape init was given.
 * @note Call @ref _llk_math_eltwise_binary_init_ with matching template args and arguments before this function. The HiFi schedule is the one init chose from
 * its source formats and acc_to_dest (@ref eltwise_binary_issue_phase0), so a format that changes after init needs a new init to change the schedule. The same
 * holds for ELWADD/ELWSUB with DEST_TO_SRCA, which run move-free or with the move as init chose (@ref eltwise_binary_reuse_move_free).
 * @note MATH_FIDELITY_TYPE must agree with the init that ran last on this Neo: init stores whether it was a HiFi ELWMUL (@ref eltwise_binary_hifi_init) and
 * this function asserts on it, so a LoFi execute after a HiFi init, or a HiFi execute after a LoFi init, fails the assert instead of running the wrong
 * schedule.
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool ENABLE_DIRECT_INDEXING           = false,
    bool SKIP_DST_ADDR                    = false>
inline void _llk_math_eltwise_binary_(const std::uint32_t tile_idx, const ckernel::TensorShape& tensor_shape)
{
    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        if constexpr (!SKIP_DST_ADDR)
        {
            // This path has no trailing _reset_counters_; the next call's SET_D below re-zeroes the Dest counter.
            _set_dst_write_addr_by_rows_(tile_idx);
            TTI_SETRWC(0, 0, 0, p_setrwc::SET_D);
        }
    }
    else
    {
        _set_dst_write_addr_by_rows_(tile_idx);
    }

    if constexpr (!ENABLE_DIRECT_INDEXING)
    {
        LLK_ASSERT(
            eltwise_binary_hifi_init == (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi),
            "Eltwise binary execute fidelity must match the fidelity of the init that ran last on this Neo");
        if constexpr (eltwise_binary_reuse_dest_move_free<ELTWISE_BINARY_TYPE, reuse_dest>())
        {
            if (eltwise_binary_reuse_move_free)
            {
                // The MOP init programmed runs init's face count and row groups whatever shape execute is given, so the shapes must agree.
                LLK_ASSERT(
                    padded_face_rows(tensor_shape) == eltwise_binary_reuse_move_free_face_rows &&
                        tensor_shape.total_num_faces() == eltwise_binary_reuse_move_free_num_faces,
                    "Eltwise binary move-free reuse needs the tile shape init was given");
                // Whole-tile MOP programmed by init: no Dest->SrcA move, no drain
                ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
                _reset_counters_<p_setrwc::SET_ABD_F>();
                return;
            }
        }
    }

    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi && !ENABLE_DIRECT_INDEXING)
    {
        // Only dest reuse issues phase 0 here (when init chose the phase-major schedule without acc_to_dest); plain replays it in the MOP.
        if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
        {
            const bool issue_phase0            = eltwise_binary_issue_phase0;
            LLK_ASSERT(
                !issue_phase0 || padded_face_rows(tensor_shape) == MAX_FACE_R_DIM,
                "Eltwise binary HiFi phase 0 issue needs the tile shape init was given");
            const std::uint32_t face_dest_rows = padded_face_rows(tensor_shape);
            for (std::uint32_t face_num = 0; face_num < tensor_shape.total_num_faces(); face_num++)
            {
                eltwise_binary_reuse_dest_as_src<reuse_dest>(face_dest_rows);
                if (issue_phase0)
                {
                    // Non-accumulating phase 0 of the pass, issued here (the MOP holds the remaining phases).
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0 /*dst*/);
                }
                ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            }
        }
        else
        {
            // Plain phase-major replays phase 0 inside the MOP.
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
    }
    else if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        const std::uint32_t face_dest_rows = padded_face_rows(tensor_shape);
        for (std::uint32_t face_num = 0; face_num < tensor_shape.total_num_faces(); face_num++)
        {
            eltwise_binary_reuse_dest_as_src<reuse_dest>(face_dest_rows);
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
    }
    else
    {
        // Run MOP for the entire tile
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }

    if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        // Reset all counters
        _reset_counters_<p_setrwc::SET_ABD_F>();
    }
}
