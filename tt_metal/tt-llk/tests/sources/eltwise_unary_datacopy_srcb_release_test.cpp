// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Capture the Wormhole unpack MOPs used by A2D datacopy. SrcB must be zeroed and published before
// the SrcA unpack publishes the bank that lets math reach its SETRWC CLR_AB.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_template.h"
#include "llk_defs.h"
#include "params.h"

// ttsim does not implement MOP-config readback. Record the words emitted by the real LLK MOP
// builders instead; all other types and instructions are the production ones.
namespace ckernel
{
inline std::uint32_t recorded_mop_cfg[9];

class recording_template
{
    std::uint32_t m_outer_loop_len;
    std::uint32_t m_inner_loop_len;
    std::uint32_t m_loop_op0;
    std::uint32_t m_loop_op1;
    std::uint32_t m_end_op0   = TT_OP_NOP;
    std::uint32_t m_end_op1   = TT_OP_NOP;
    std::uint32_t m_start_op0 = TT_OP_NOP;
    std::uint32_t m_loop0_last_instr;
    std::uint32_t m_loop1_last_instr;

public:
    recording_template(std::uint32_t outer_loop_len, std::uint32_t inner_loop_len, std::uint32_t loop_op) :
        m_outer_loop_len(outer_loop_len),
        m_inner_loop_len(inner_loop_len),
        m_loop_op0(loop_op),
        m_loop_op1(TT_OP_NOP),
        m_loop0_last_instr(loop_op),
        m_loop1_last_instr(loop_op)
    {
    }

    recording_template(std::uint32_t outer_loop_len, std::uint32_t inner_loop_len, std::uint32_t loop_op0, std::uint32_t loop_op1) :
        m_outer_loop_len(outer_loop_len),
        m_inner_loop_len(inner_loop_len),
        m_loop_op0(loop_op0),
        m_loop_op1(loop_op1),
        m_loop0_last_instr(loop_op1),
        m_loop1_last_instr(loop_op1)
    {
    }

    void set_loop_op0(std::uint32_t op)
    {
        m_loop_op0 = op;
    }

    void set_loop_op1(std::uint32_t op)
    {
        m_loop_op1 = op;
    }

    void set_end_ops(std::uint32_t op0, std::uint32_t op1)
    {
        m_end_op0 = op0;
        m_end_op1 = op1;
    }

    void set_end_op(std::uint32_t op)
    {
        set_end_ops(op, TT_OP_NOP);
    }

    void set_start_op(std::uint32_t op)
    {
        m_start_op0 = op;
    }

    void set_last_inner_loop_instr(std::uint32_t op)
    {
        m_loop1_last_instr = op;
    }

    void set_last_outer_loop_instr(std::uint32_t op)
    {
        m_loop0_last_instr = op;
    }

    void program()
    {
        recorded_mop_cfg[0] = m_outer_loop_len;
        recorded_mop_cfg[1] = m_inner_loop_len;
        recorded_mop_cfg[2] = m_start_op0;
        recorded_mop_cfg[3] = m_end_op0;
        recorded_mop_cfg[4] = m_end_op1;
        recorded_mop_cfg[5] = m_loop_op0;
        recorded_mop_cfg[6] = m_loop_op1;
        recorded_mop_cfg[7] = m_loop0_last_instr;
        recorded_mop_cfg[8] = m_loop1_last_instr;
    }

    void program_and_run()
    {
        program();
    }

    static void run()
    {
    }
};
} // namespace ckernel

#define ckernel_template recording_template
#include "llk_unpack_A.h"
#include "llk_unpack_tilize.h"
#undef ckernel_template

// Globals the harness links against.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

using namespace ckernel;
using namespace ckernel::unpacker;

void run_kernel(RUNTIME_PARAMETERS params)
{
    auto* result = reinterpret_cast<std::uint32_t*>(params.buffer_Res[0]);

    _llk_unpack_A_mop_config_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false>(
        false /* transpose_of_faces */, ckernel::DEFAULT_TENSOR_SHAPE, to_underlying(DataFormat::Float16_b), to_underlying(DataFormat::Float16_b));
    result[0] = recorded_mop_cfg[2]; // start op
    result[1] = recorded_mop_cfg[5]; // loop op 0
    result[2] = recorded_mop_cfg[6]; // loop op 1

    _llk_unpack_tilize_mop_config_(false /* narrow_tile */, false /* unpack_to_dest */);
    result[3] = recorded_mop_cfg[2];
    result[4] = recorded_mop_cfg[5];
    result[5] = recorded_mop_cfg[6];

    result[6] = TT_OP_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_ZEROSRC);
    result[7] = TT_OP_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_SET_DVALID);
    result[8] = TT_OP_UNPACR(p_srcs::SrcA, 0b1, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

#endif

#ifdef LLK_TRISC_MATH
void run_kernel(RUNTIME_PARAMETERS)
{
}
#endif

#ifdef LLK_TRISC_PACK
void run_kernel(RUNTIME_PARAMETERS)
{
}
#endif
