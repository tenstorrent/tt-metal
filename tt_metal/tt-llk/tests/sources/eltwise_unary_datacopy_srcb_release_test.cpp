// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Capture the end ops of the datacopy math MOPs that move with MOVA2D or MOVB2D (the MOP is programmed, not run).
// MOVA2D waits only on SrcA, so each face must wait for the unpacker's dummy SrcB SET_DVALID before
// SETRWC CLR_AB hands both banks back; the MOVB2D SCALAR broadcast likewise waits for the dummy SrcA one.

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
#include "llk_math_eltwise_unary_datacopy.h"
#undef ckernel_template

// Globals the harness links against.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK
void run_kernel(RUNTIME_PARAMETERS)
{
}
#endif

#ifdef LLK_TRISC_MATH

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
    auto* result = reinterpret_cast<std::uint32_t*>(params.buffer_Res[0]);

    // 16-bit dest: MOVA2D(DEST_NORM).
    eltwise_unary_configure_mop<DataCopyType::A2D, false /*is_fp32_dest_acc_en*/>(
        p_mova2d::MOV_8_ROWS, 16 /*total_rows*/, ckernel::DEFAULT_TENSOR_SHAPE, to_underlying(DataFormat::Float16_b));
    result[0] = recorded_mop_cfg[3]; // end op 0
    result[1] = recorded_mop_cfg[4]; // end op 1

    // FP32 dest with UInt16: MOVA2D(DEST_32B_LOW).
    eltwise_unary_configure_mop<DataCopyType::A2D, true /*is_fp32_dest_acc_en*/>(
        p_mova2d::MOV_8_ROWS, 16 /*total_rows*/, ckernel::DEFAULT_TENSOR_SHAPE, to_underlying(DataFormat::UInt16));
    result[2] = recorded_mop_cfg[3];
    result[3] = recorded_mop_cfg[4];

    // B2D SCALAR broadcast, 16-bit dest: MOVB2D waits only on SrcB, so it must wait for the dummy SrcA dvalid.
    eltwise_unary_configure_mop<DataCopyType::B2D, false /*is_fp32_dest_acc_en*/, BroadcastType::SCALAR>(
        p_movb2d::MOV_4_ROWS, 16 /*total_rows*/, ckernel::DEFAULT_TENSOR_SHAPE, to_underlying(DataFormat::Float16_b));
    result[4] = recorded_mop_cfg[3];
    result[5] = recorded_mop_cfg[4];
    // The expected encodings are built on the Python side from the ISA field layout, not from these macros.
}

#endif

#ifdef LLK_TRISC_PACK
void run_kernel(RUNTIME_PARAMETERS)
{
}
#endif
