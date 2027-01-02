// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#if __riscv_xtttensixqsr || (__clang__ && defined(ARCH_QUASAR) && defined(COMPILE_FOR_TRISC))
#if __clang__
// User is likely using static analysis tool. Provide declarations.
extern "C" void __builtin_rvtt_ttinsn(volatile unsigned long *, unsigned, unsigned, unsigned, unsigned) __attribute__((nothrow));
extern "C" void (__builtin_rvtt_ttreplay)(volatile unsigned long *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned)
    __attribute__((nothrow));
#endif
#define TT_IP_INSN(IP, ENC, FLAGS, DST_MASK, SRC_MASK) __builtin_rvtt_ttinsn((IP), (ENC), FLAGS, DST_MASK, SRC_MASK)
#elif defined(ARCH_QUASAR) && defined(LLK_BOOT_BRISC)
// The llk test infra uses TTI macros on brisc and somehow executes
// it. So icky. See #58141.
#define TT_IP_INSN(IP, ENC, FLAGS, DST_MASK, SRC_MASK)                                                                \
    (((IP) ? (({ __asm__ __volatile__(".error \"TT_IP_INSN in non-tensix code\""); }), void(ENC))                     \
           : ({ __asm__ __volatile__(".4byte ((%0 >> 30) & 3) | ((%0 & 0x3fffffff) << 2)" ::"n"(unsigned(ENC))); })), \
     void(FLAGS),                                                                                                     \
     void(DST_MASK),                                                                                                  \
     void(SRC_MASK))
#else
// We can't just make these compile errors, because our headers are
// not sufficiently clean. Turn them into assembler errors, should they
// ever get that far.
#define TT_IP_INSN(IP, ENC, FLAGS, DST_MASK, SRC_MASK) \
    (({ __asm__ __volatile__(".error \"TT_IP_INSN in non-tensix code\""); }), void(IP), void(ENC), void(FLAGS), void(DST_MASK), void(SRC_MASK))
#endif

#define TT_INSN(ENC)          TT_IP_INSN(::ckernel::instrn_buffer, (ENC), 0 /*FLAGS*/, 0 /*DST_MASK*/, 0 /*SRC_MASK*/)
#define TTI_INSN(ENC)         TT_IP_INSN(nullptr, (ENC), 0 /*FLAGS*/, 0 /*DST_MASK*/, 0 /*SRC_MASK*/)
#define TT_OP(opcode, params) ((static_cast<std::uint32_t>(opcode) << 24) + (params))

#define TT_OP_ADDGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index)                                 \
    TT_OP(                                                                                                         \
        0x58,                                                                                                      \
        ((static_cast<std::uint32_t>(OpB_is_Const) << 23) + (static_cast<std::uint32_t>(Result_GPR_Index) << 12) + \
         (static_cast<std::uint32_t>(OpB_GPR_Index) << 6) + (static_cast<std::uint32_t>(OpA_GPR_Index) << 0)))
#define TT_ADDGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TT_INSN(TT_OP_ADDGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))
#define TTI_ADDGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TTI_INSN(TT_OP_ADDGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))

#define TT_OP_ATCAS(SwapVal, CmpVal, Sel32b, Addr_GPR_Index)                                                                                     \
    TT_OP(                                                                                                                                       \
        0x64,                                                                                                                                    \
        ((static_cast<std::uint32_t>(SwapVal) << 18) + (static_cast<std::uint32_t>(CmpVal) << 14) + (static_cast<std::uint32_t>(Sel32b) << 12) + \
         (static_cast<std::uint32_t>(Addr_GPR_Index) << 0)))
#define TT_ATCAS(SwapVal, CmpVal, Sel32b, Addr_GPR_Index)    TT_INSN(TT_OP_ATCAS(SwapVal, CmpVal, Sel32b, Addr_GPR_Index))
#define TTI_ATCAS(SwapVal, CmpVal, Sel32b, Addr_GPR_Index)   TTI_INSN(TT_OP_ATCAS(SwapVal, CmpVal, Sel32b, Addr_GPR_Index))

#define TT_OP_ATGETM(mutex_index)                            TT_OP(0xa0, ((static_cast<std::uint32_t>(mutex_index) << 0)))
#define TT_ATGETM(mutex_index)                               TT_INSN(TT_OP_ATGETM(mutex_index))
#define TTI_ATGETM(mutex_index)                              TTI_INSN(TT_OP_ATGETM(mutex_index))

#define TT_OP_ATINCGET(WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index)                                                                                 \
    TT_OP(                                                                                                                                              \
        0x61,                                                                                                                                           \
        ((static_cast<std::uint32_t>(WrapVal) << 14) + (static_cast<std::uint32_t>(Sel32b) << 12) + (static_cast<std::uint32_t>(Data_GPR_Index) << 6) + \
         (static_cast<std::uint32_t>(Addr_GPR_Index) << 0)))
#define TT_ATINCGET(WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index)  TT_INSN(TT_OP_ATINCGET(WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index))
#define TTI_ATINCGET(WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index) TTI_INSN(TT_OP_ATINCGET(WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index))

#define TT_OP_ATINCGETPTR(NoIncr, IncrVal, WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index)                                                       \
    TT_OP(                                                                                                                                        \
        0x62,                                                                                                                                     \
        ((static_cast<std::uint32_t>(NoIncr) << 22) + (static_cast<std::uint32_t>(IncrVal) << 18) + (static_cast<std::uint32_t>(WrapVal) << 14) + \
         (static_cast<std::uint32_t>(Sel32b) << 12) + (static_cast<std::uint32_t>(Data_GPR_Index) << 6) + (static_cast<std::uint32_t>(Addr_GPR_Index) << 0)))
#define TT_ATINCGETPTR(NoIncr, IncrVal, WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index) \
    TT_INSN(TT_OP_ATINCGETPTR(NoIncr, IncrVal, WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index))
#define TTI_ATINCGETPTR(NoIncr, IncrVal, WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index) \
    TTI_INSN(TT_OP_ATINCGETPTR(NoIncr, IncrVal, WrapVal, Sel32b, Data_GPR_Index, Addr_GPR_Index))

#define TT_OP_ATRELM(mutex_index)                              TT_OP(0xa1, ((static_cast<std::uint32_t>(mutex_index) << 0)))
#define TT_ATRELM(mutex_index)                                 TT_INSN(TT_OP_ATRELM(mutex_index))
#define TTI_ATRELM(mutex_index)                                TTI_INSN(TT_OP_ATRELM(mutex_index))

#define TT_OP_ATSWAP(SwapMask, Data_GPR_Index, Addr_GPR_Index)                                              \
    TT_OP(                                                                                                  \
        0x63,                                                                                               \
        ((static_cast<std::uint32_t>(SwapMask) << 14) + (static_cast<std::uint32_t>(Data_GPR_Index) << 6) + \
         (static_cast<std::uint32_t>(Addr_GPR_Index) << 0)))
#define TT_ATSWAP(SwapMask, Data_GPR_Index, Addr_GPR_Index)    TT_INSN(TT_OP_ATSWAP(SwapMask, Data_GPR_Index, Addr_GPR_Index))
#define TTI_ATSWAP(SwapMask, Data_GPR_Index, Addr_GPR_Index)   TTI_INSN(TT_OP_ATSWAP(SwapMask, Data_GPR_Index, Addr_GPR_Index))

#define TT_OP_BITWOPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index)                                                                   \
    TT_OP(                                                                                                                                                     \
        0x5b,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(OpB_is_Const) << 23) + (static_cast<std::uint32_t>(OpSel) << 18) + (static_cast<std::uint32_t>(Result_GPR_Index) << 12) + \
         (static_cast<std::uint32_t>(OpB_GPR_Index) << 6) + (static_cast<std::uint32_t>(OpA_GPR_Index) << 0)))
#define TT_BITWOPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TT_INSN(TT_OP_BITWOPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))
#define TTI_BITWOPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TTI_INSN(TT_OP_BITWOPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))

#define TT_OP_CFGSHIFTMASK(CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel)                                          \
    TT_OP(                                                                                                                                                     \
        0xba,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(disable_mask_on_old_val) << 15) +                                        \
         (static_cast<std::uint32_t>(operation) << 12) + (static_cast<std::uint32_t>(mask_width) << 7) + (static_cast<std::uint32_t>(right_cshift_amt) << 2) + \
         (static_cast<std::uint32_t>(scratch_sel) << 0)))
#define TT_CFGSHIFTMASK(CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel) \
    TT_INSN(TT_OP_CFGSHIFTMASK(CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel))
#define TTI_CFGSHIFTMASK(CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel) \
    TTI_INSN(TT_OP_CFGSHIFTMASK(CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel))

#define TT_OP_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(                                                                                 \
    CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel)                                                                 \
    TT_OP(                                                                                                                                                     \
        0xbb,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(disable_mask_on_old_val) << 15) +                                        \
         (static_cast<std::uint32_t>(operation) << 12) + (static_cast<std::uint32_t>(mask_width) << 7) + (static_cast<std::uint32_t>(right_cshift_amt) << 2) + \
         (static_cast<std::uint32_t>(scratch_sel) << 0)))
#define TT_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(                    \
    CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel) \
    TT_INSN(TT_OP_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(             \
        CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel))
#define TTI_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(                   \
    CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel) \
    TTI_INSN(TT_OP_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(            \
        CfgRegAddr, disable_mask_on_old_val, operation, mask_width, right_cshift_amt, scratch_sel))

#define TT_OP_CLEARDVALID(cleardvalid, cleardvalid_S, dest_dvalid_reset, dest_dvalid_client_bank_reset, dest_pulse_last, reset)     \
    TT_OP(                                                                                                                          \
        0x36,                                                                                                                       \
        ((static_cast<std::uint32_t>(cleardvalid) << 22) + (static_cast<std::uint32_t>(cleardvalid_S) << 20) +                      \
         (static_cast<std::uint32_t>(dest_dvalid_reset) << 10) + (static_cast<std::uint32_t>(dest_dvalid_client_bank_reset) << 6) + \
         (static_cast<std::uint32_t>(dest_pulse_last) << 2) + (static_cast<std::uint32_t>(reset) << 0)))
#define TT_CLEARDVALID(cleardvalid, cleardvalid_S, dest_dvalid_reset, dest_dvalid_client_bank_reset, dest_pulse_last, reset) \
    TT_INSN(TT_OP_CLEARDVALID(cleardvalid, cleardvalid_S, dest_dvalid_reset, dest_dvalid_client_bank_reset, dest_pulse_last, reset))
#define TTI_CLEARDVALID(cleardvalid, cleardvalid_S, dest_dvalid_reset, dest_dvalid_client_bank_reset, dest_pulse_last, reset) \
    TTI_INSN(TT_OP_CLEARDVALID(cleardvalid, cleardvalid_S, dest_dvalid_reset, dest_dvalid_client_bank_reset, dest_pulse_last, reset))

#define TT_OP_CMPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index)                                                                      \
    TT_OP(                                                                                                                                                     \
        0x5d,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(OpB_is_Const) << 23) + (static_cast<std::uint32_t>(OpSel) << 18) + (static_cast<std::uint32_t>(Result_GPR_Index) << 12) + \
         (static_cast<std::uint32_t>(OpB_GPR_Index) << 6) + (static_cast<std::uint32_t>(OpA_GPR_Index) << 0)))
#define TT_CMPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TT_INSN(TT_OP_CMPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))
#define TTI_CMPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TTI_INSN(TT_OP_CMPGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))

#define TT_OP_COMMIT_SHADOW(force_commit) TT_OP(0x41, ((static_cast<std::uint32_t>(force_commit) << 0)))
#define TT_COMMIT_SHADOW(force_commit)    TT_INSN(TT_OP_COMMIT_SHADOW(force_commit))
#define TTI_COMMIT_SHADOW(force_commit)   TTI_INSN(TT_OP_COMMIT_SHADOW(force_commit))

#define TT_OP_DMANOP                      TT_OP(0x60, 0)
#define TT_DMANOP                         TT_INSN(TT_OP_DMANOP)
#define TTI_DMANOP                        TTI_INSN(TT_OP_DMANOP)

#define TT_OP_ELWADD(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst)                                  \
    TT_OP(                                                                                                      \
        0x28,                                                                                                   \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(dest_accum_en) << 21) + \
         (static_cast<std::uint32_t>(instr_mod19) << 19) + (static_cast<std::uint32_t>(addr_mode) << 14) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_ELWADD(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst)  TT_INSN(TT_OP_ELWADD(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst))
#define TTI_ELWADD(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst) TTI_INSN(TT_OP_ELWADD(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst))

#define TT_OP_ELWADDDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst)                                                                       \
    TT_OP(                                                                                                                                                \
        0x31,                                                                                                                                             \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(ins_mod) << 19) + (static_cast<std::uint32_t>(srcb_addr) << 15) + \
         (static_cast<std::uint32_t>(srca_addr) << 11) + (static_cast<std::uint32_t>(addr_mode) << 8) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_ELWADDDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TT_INSN(TT_OP_ELWADDDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))
#define TTI_ELWADDDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TTI_INSN(TT_OP_ELWADDDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))

#define TT_OP_ELWMUL(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst)                                  \
    TT_OP(                                                                                                      \
        0x27,                                                                                                   \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(dest_accum_en) << 21) + \
         (static_cast<std::uint32_t>(instr_mod19) << 19) + (static_cast<std::uint32_t>(addr_mode) << 14) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_ELWMUL(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst)  TT_INSN(TT_OP_ELWMUL(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst))
#define TTI_ELWMUL(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst) TTI_INSN(TT_OP_ELWMUL(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst))

#define TT_OP_ELWMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst)                                                                       \
    TT_OP(                                                                                                                                                \
        0x3a,                                                                                                                                             \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(ins_mod) << 19) + (static_cast<std::uint32_t>(srcb_addr) << 15) + \
         (static_cast<std::uint32_t>(srca_addr) << 11) + (static_cast<std::uint32_t>(addr_mode) << 8) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_ELWMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TT_INSN(TT_OP_ELWMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))
#define TTI_ELWMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TTI_INSN(TT_OP_ELWMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))

#define TT_OP_ELWSUB(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst)                                  \
    TT_OP(                                                                                                      \
        0x30,                                                                                                   \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(dest_accum_en) << 21) + \
         (static_cast<std::uint32_t>(instr_mod19) << 19) + (static_cast<std::uint32_t>(addr_mode) << 14) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_ELWSUB(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst)  TT_INSN(TT_OP_ELWSUB(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst))
#define TTI_ELWSUB(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst) TTI_INSN(TT_OP_ELWSUB(clear_dvalid, dest_accum_en, instr_mod19, addr_mode, dst))

#define TT_OP_ELWSUBDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst)                                                                       \
    TT_OP(                                                                                                                                                \
        0x32,                                                                                                                                             \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(ins_mod) << 19) + (static_cast<std::uint32_t>(srcb_addr) << 15) + \
         (static_cast<std::uint32_t>(srca_addr) << 11) + (static_cast<std::uint32_t>(addr_mode) << 8) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_ELWSUBDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TT_INSN(TT_OP_ELWSUBDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))
#define TTI_ELWSUBDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TTI_INSN(TT_OP_ELWSUBDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))

#define TT_OP_GAPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst)                                    \
    TT_OP(                                                                                                    \
        0x34,                                                                                                 \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(instr_mod19) << 19) + \
         (static_cast<std::uint32_t>(pool_addr_mode) << 15) + (static_cast<std::uint32_t>(rsvd) << 14) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_GAPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst)  TT_INSN(TT_OP_GAPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst))
#define TTI_GAPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst) TTI_INSN(TT_OP_GAPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst))

#define TT_OP_GMPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst)                                    \
    TT_OP(                                                                                                    \
        0x33,                                                                                                 \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(instr_mod19) << 19) + \
         (static_cast<std::uint32_t>(pool_addr_mode) << 15) + (static_cast<std::uint32_t>(rsvd) << 14) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_GMPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst)      TT_INSN(TT_OP_GMPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst))
#define TTI_GMPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst)     TTI_INSN(TT_OP_GMPOOL(clear_dvalid, instr_mod19, pool_addr_mode, rsvd, dst))

#define TT_OP_HALT                                                           TT_OP(0x23, 0)
#define TT_HALT                                                              TT_INSN(TT_OP_HALT)
#define TTI_HALT                                                             TTI_INSN(TT_OP_HALT)

#define TT_OP_INCRWC(rwc_cr, rwc_a, rwc_b, rwc_d)                                                                                            \
    TT_OP(                                                                                                                                   \
        0x38,                                                                                                                                \
        ((static_cast<std::uint32_t>(rwc_cr) << 18) + (static_cast<std::uint32_t>(rwc_a) << 13) + (static_cast<std::uint32_t>(rwc_b) << 8) + \
         (static_cast<std::uint32_t>(rwc_d) << 0)))
#define TT_INCRWC(rwc_cr, rwc_a, rwc_b, rwc_d)                               TT_INSN(TT_OP_INCRWC(rwc_cr, rwc_a, rwc_b, rwc_d))
#define TTI_INCRWC(rwc_cr, rwc_a, rwc_b, rwc_d)                              TTI_INSN(TT_OP_INCRWC(rwc_cr, rwc_a, rwc_b, rwc_d))

#define TT_OP_INC_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value) \
    TT_OP(                                                                   \
        0x0e,                                                                \
        ((static_cast<std::uint32_t>(Tile_Face_Row_Sel) << 21) + (static_cast<std::uint32_t>(EngineSel) << 18) + (static_cast<std::uint32_t>(Value) << 0)))
#define TT_INC_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)    TT_INSN(TT_OP_INC_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))
#define TTI_INC_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)   TTI_INSN(TT_OP_INC_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))

#define TT_OP_INC_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value) \
    TT_OP(                                                                   \
        0x07,                                                                \
        ((static_cast<std::uint32_t>(Tile_Face_Row_Sel) << 21) + (static_cast<std::uint32_t>(EngineSel) << 18) + (static_cast<std::uint32_t>(Value) << 0)))
#define TT_INC_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)    TT_INSN(TT_OP_INC_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))
#define TTI_INC_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)   TTI_INSN(TT_OP_INC_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))

#define TT_OP_LOADIND(SizeSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index)                                                                   \
    TT_OP(                                                                                                                                                 \
        0x49,                                                                                                                                              \
        ((static_cast<std::uint32_t>(SizeSel) << 22) + (static_cast<std::uint32_t>(OffsetIndex) << 14) + (static_cast<std::uint32_t>(AutoIncSpec) << 12) + \
         (static_cast<std::uint32_t>(Data_GPR_Index) << 6) + (static_cast<std::uint32_t>(Addr_GPR_Index) << 0)))
#define TT_LOADIND(SizeSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index) \
    TT_INSN(TT_OP_LOADIND(SizeSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index))
#define TTI_LOADIND(SizeSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index) \
    TTI_INSN(TT_OP_LOADIND(SizeSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index))

#define TT_OP_LOADREG(Data_GPR_Index, RegAddr) TT_OP(0x68, ((static_cast<std::uint32_t>(Data_GPR_Index) << 18) + (static_cast<std::uint32_t>(RegAddr) << 0)))
#define TT_LOADREG(Data_GPR_Index, RegAddr)    TT_INSN(TT_OP_LOADREG(Data_GPR_Index, RegAddr))
#define TTI_LOADREG(Data_GPR_Index, RegAddr)   TTI_INSN(TT_OP_LOADREG(Data_GPR_Index, RegAddr))

#define TT_OP_MOP(mop_type, done, loop_count, zmask_lo8_or_loop_count)                                                                              \
    TT_OP(                                                                                                                                          \
        0x01,                                                                                                                                       \
        ((static_cast<std::uint32_t>(mop_type) << 23) + (static_cast<std::uint32_t>(done) << 22) + (static_cast<std::uint32_t>(loop_count) << 15) + \
         (static_cast<std::uint32_t>(zmask_lo8_or_loop_count) << 0)))
#define TT_MOP(mop_type, done, loop_count, zmask_lo8_or_loop_count)  TT_INSN(TT_OP_MOP(mop_type, done, loop_count, zmask_lo8_or_loop_count))
#define TTI_MOP(mop_type, done, loop_count, zmask_lo8_or_loop_count) TTI_INSN(TT_OP_MOP(mop_type, done, loop_count, zmask_lo8_or_loop_count))

#define TT_OP_MOP_CFG(zmask_hi24)                                    TT_OP(0x03, ((static_cast<std::uint32_t>(zmask_hi24) << 0)))
#define TT_MOP_CFG(zmask_hi24)                                       TT_INSN(TT_OP_MOP_CFG(zmask_hi24))
#define TTI_MOP_CFG(zmask_hi24)                                      TTI_INSN(TT_OP_MOP_CFG(zmask_hi24))

#define TT_OP_MOVA2D(dest_32b_lo, src, addr_mode, instr_mod, dst)                                                                                    \
    TT_OP(                                                                                                                                           \
        0x12,                                                                                                                                        \
        ((static_cast<std::uint32_t>(dest_32b_lo) << 23) + (static_cast<std::uint32_t>(src) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(instr_mod) << 12) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MOVA2D(dest_32b_lo, src, addr_mode, instr_mod, dst)  TT_INSN(TT_OP_MOVA2D(dest_32b_lo, src, addr_mode, instr_mod, dst))
#define TTI_MOVA2D(dest_32b_lo, src, addr_mode, instr_mod, dst) TTI_INSN(TT_OP_MOVA2D(dest_32b_lo, src, addr_mode, instr_mod, dst))

#define TT_OP_MOVB2A(srca, addr_mode, instr_mod, srcb)                                                                                              \
    TT_OP(                                                                                                                                          \
        0x0b,                                                                                                                                       \
        ((static_cast<std::uint32_t>(srca) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + (static_cast<std::uint32_t>(instr_mod) << 12) + \
         (static_cast<std::uint32_t>(srcb) << 0)))
#define TT_MOVB2A(srca, addr_mode, instr_mod, srcb)             TT_INSN(TT_OP_MOVB2A(srca, addr_mode, instr_mod, srcb))
#define TTI_MOVB2A(srca, addr_mode, instr_mod, srcb)            TTI_INSN(TT_OP_MOVB2A(srca, addr_mode, instr_mod, srcb))

#define TT_OP_MOVB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst)                                                                    \
    TT_OP(                                                                                                                                           \
        0x13,                                                                                                                                        \
        ((static_cast<std::uint32_t>(dest_32b_lo) << 23) + (static_cast<std::uint32_t>(src) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(transfer_sz) << 12) + (static_cast<std::uint32_t>(bcast_datum0) << 11) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MOVB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst) \
    TT_INSN(TT_OP_MOVB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst))
#define TTI_MOVB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst) \
    TTI_INSN(TT_OP_MOVB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst))

#define TT_OP_MOVD2A(dest_32b_lo, src, addr_mode, instr_mod, dst)                                                                                    \
    TT_OP(                                                                                                                                           \
        0x08,                                                                                                                                        \
        ((static_cast<std::uint32_t>(dest_32b_lo) << 23) + (static_cast<std::uint32_t>(src) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(instr_mod) << 12) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MOVD2A(dest_32b_lo, src, addr_mode, instr_mod, dst)  TT_INSN(TT_OP_MOVD2A(dest_32b_lo, src, addr_mode, instr_mod, dst))
#define TTI_MOVD2A(dest_32b_lo, src, addr_mode, instr_mod, dst) TTI_INSN(TT_OP_MOVD2A(dest_32b_lo, src, addr_mode, instr_mod, dst))

#define TT_OP_MOVD2B(dest_32b_lo, src, addr_mode, instr_mod, transpose, dst)                                                                         \
    TT_OP(                                                                                                                                           \
        0x0a,                                                                                                                                        \
        ((static_cast<std::uint32_t>(dest_32b_lo) << 23) + (static_cast<std::uint32_t>(src) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(instr_mod) << 12) + (static_cast<std::uint32_t>(transpose) << 11) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MOVD2B(dest_32b_lo, src, addr_mode, instr_mod, transpose, dst)  TT_INSN(TT_OP_MOVD2B(dest_32b_lo, src, addr_mode, instr_mod, transpose, dst))
#define TTI_MOVD2B(dest_32b_lo, src, addr_mode, instr_mod, transpose, dst) TTI_INSN(TT_OP_MOVD2B(dest_32b_lo, src, addr_mode, instr_mod, transpose, dst))

#define TT_OP_MOVDBGA2D(dest_32b_lo, src, addr_mode, instr_mod, dst)                                                                                 \
    TT_OP(                                                                                                                                           \
        0x09,                                                                                                                                        \
        ((static_cast<std::uint32_t>(dest_32b_lo) << 23) + (static_cast<std::uint32_t>(src) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(instr_mod) << 12) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MOVDBGA2D(dest_32b_lo, src, addr_mode, instr_mod, dst)  TT_INSN(TT_OP_MOVDBGA2D(dest_32b_lo, src, addr_mode, instr_mod, dst))
#define TTI_MOVDBGA2D(dest_32b_lo, src, addr_mode, instr_mod, dst) TTI_INSN(TT_OP_MOVDBGA2D(dest_32b_lo, src, addr_mode, instr_mod, dst))

#define TT_OP_MOVDBGB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst)                                                                 \
    TT_OP(                                                                                                                                           \
        0x0c,                                                                                                                                        \
        ((static_cast<std::uint32_t>(dest_32b_lo) << 23) + (static_cast<std::uint32_t>(src) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(transfer_sz) << 12) + (static_cast<std::uint32_t>(bcast_datum0) << 11) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MOVDBGB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst) \
    TT_INSN(TT_OP_MOVDBGB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst))
#define TTI_MOVDBGB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst) \
    TTI_INSN(TT_OP_MOVDBGB2D(dest_32b_lo, src, addr_mode, transfer_sz, bcast_datum0, dst))

#define TT_OP_MULGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index)                                 \
    TT_OP(                                                                                                         \
        0x5a,                                                                                                      \
        ((static_cast<std::uint32_t>(OpB_is_Const) << 23) + (static_cast<std::uint32_t>(Result_GPR_Index) << 12) + \
         (static_cast<std::uint32_t>(OpB_GPR_Index) << 6) + (static_cast<std::uint32_t>(OpA_GPR_Index) << 0)))
#define TT_MULGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TT_INSN(TT_OP_MULGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))
#define TTI_MULGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TTI_INSN(TT_OP_MULGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))

#define TT_OP_MVMUL(clear_dvalid, instr_mod19, addr_mode, dst)                                                                                                \
    TT_OP(                                                                                                                                                    \
        0x26,                                                                                                                                                 \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(instr_mod19) << 19) + (static_cast<std::uint32_t>(addr_mode) << 14) + \
         (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MVMUL(clear_dvalid, instr_mod19, addr_mode, dst)  TT_INSN(TT_OP_MVMUL(clear_dvalid, instr_mod19, addr_mode, dst))
#define TTI_MVMUL(clear_dvalid, instr_mod19, addr_mode, dst) TTI_INSN(TT_OP_MVMUL(clear_dvalid, instr_mod19, addr_mode, dst))

#define TT_OP_MVMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst)                                                                        \
    TT_OP(                                                                                                                                                \
        0x25,                                                                                                                                             \
        ((static_cast<std::uint32_t>(clear_dvalid) << 22) + (static_cast<std::uint32_t>(ins_mod) << 19) + (static_cast<std::uint32_t>(srcb_addr) << 15) + \
         (static_cast<std::uint32_t>(srca_addr) << 11) + (static_cast<std::uint32_t>(addr_mode) << 8) + (static_cast<std::uint32_t>(dst) << 0)))
#define TT_MVMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TT_INSN(TT_OP_MVMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))
#define TTI_MVMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst) \
    TTI_INSN(TT_OP_MVMULDI(clear_dvalid, ins_mod, srcb_addr, srca_addr, addr_mode, dst))

#define TT_OP_NOP TT_OP(0x02, 0)
#define TT_NOP    TT_INSN(TT_OP_NOP)
#define TTI_NOP   TTI_INSN(TT_OP_NOP)

#define TT_OP_PACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                       \
        0x1f,                                                                                                                                    \
        ((static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                   \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +               \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                                   \
        0x20,                                                                                                                                                \
        ((static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +                                       \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                           \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(                                                                                                                                              \
        TT_OP_PACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(                                                                                                                                              \
        TT_OP_PACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR0_ROW(                                                                                                                              \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                            \
        0x2a,                                                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Row_Idx) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx) << 16) +                                          \
         (static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                        \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                    \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR0_ROW(                                                                                                                                 \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR0_ROW(                                                                                                                          \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR0_ROW(                                                                                                                                \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR0_ROW(                                                                                                                         \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR0_ROW_INC(                                                                                                       \
    Dst_Row_Idx_Inc,                                                                                                               \
    Src_Row_Idx_Inc,                                                                                                               \
    Dst_Face_Idx_Inc,                                                                                                              \
    Src_Face_Idx_Inc,                                                                                                              \
    Dst_Tile_Offset_Idx_Inc,                                                                                                       \
    Src_Tile_Offset_Idx_Inc,                                                                                                       \
    Buffer_Descriptor_Table_Sel,                                                                                                   \
    ClrDatValid)                                                                                                                   \
    TT_OP(                                                                                                                         \
        0x2b,                                                                                                                      \
        ((static_cast<std::uint32_t>(Dst_Row_Idx_Inc) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 16) +               \
         (static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +             \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR0_ROW_INC(            \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    ClrDatValid)                     \
    TT_INSN(TT_OP_PACR0_ROW_INC(     \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        ClrDatValid))
#define TTI_PACR0_ROW_INC(           \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    ClrDatValid)                     \
    TTI_INSN(TT_OP_PACR0_ROW_INC(    \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        ClrDatValid))

#define TT_OP_PACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid)                \
    TT_OP(                                                                                                    \
        0x0f,                                                                                                 \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx) << 16) + (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid)            \
    TT_OP(                                                                                                            \
        0x19,                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx_Inc) << 16) + (static_cast<std::uint32_t>(Src_Tile_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                       \
        0x2e,                                                                                                                                    \
        ((static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                   \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +               \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                                   \
        0x2f,                                                                                                                                                \
        ((static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +                                       \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                           \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(                                                                                                                                              \
        TT_OP_PACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(                                                                                                                                              \
        TT_OP_PACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR1_ROW(                                                                                                                              \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                            \
        0x3b,                                                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Row_Idx) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx) << 16) +                                          \
         (static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                        \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                    \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR1_ROW(                                                                                                                                 \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR1_ROW(                                                                                                                          \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR1_ROW(                                                                                                                                \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR1_ROW(                                                                                                                         \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR1_ROW_INC(                                                                                                       \
    Dst_Row_Idx_Inc,                                                                                                               \
    Src_Row_Idx_Inc,                                                                                                               \
    Dst_Face_Idx_Inc,                                                                                                              \
    Src_Face_Idx_Inc,                                                                                                              \
    Dst_Tile_Offset_Idx_Inc,                                                                                                       \
    Src_Tile_Offset_Idx_Inc,                                                                                                       \
    Buffer_Descriptor_Table_Sel,                                                                                                   \
    ClrDatValid)                                                                                                                   \
    TT_OP(                                                                                                                         \
        0x6e,                                                                                                                      \
        ((static_cast<std::uint32_t>(Dst_Row_Idx_Inc) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 16) +               \
         (static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +             \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 9) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR1_ROW_INC(            \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    ClrDatValid)                     \
    TT_INSN(TT_OP_PACR1_ROW_INC(     \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        ClrDatValid))
#define TTI_PACR1_ROW_INC(           \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    ClrDatValid)                     \
    TTI_INSN(TT_OP_PACR1_ROW_INC(    \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        ClrDatValid))

#define TT_OP_PACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid)                \
    TT_OP(                                                                                                    \
        0x2c,                                                                                                 \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx) << 16) + (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid)            \
    TT_OP(                                                                                                            \
        0x2d,                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx_Inc) << 16) + (static_cast<std::uint32_t>(Src_Tile_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_PACR_STRIDE(                                                                                                           \
    Src_Row_Idx_or_Inc_Mul4,                                                                                                         \
    Src_Row_Idx_Inc,                                                                                                                 \
    L1_Tile_Idx_or_Tile_Idx_Inc,                                                                                                     \
    Tile_Idx_Inc,                                                                                                                    \
    L1_16datums_Row_Index,                                                                                                           \
    Buffer_Descriptor_Table_Sel,                                                                                                     \
    PackerSel,                                                                                                                       \
    ClrDatValid)                                                                                                                     \
    TT_OP(                                                                                                                           \
        0x1d,                                                                                                                        \
        ((static_cast<std::uint32_t>(Src_Row_Idx_or_Inc_Mul4) << 18) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 17) +         \
         (static_cast<std::uint32_t>(L1_Tile_Idx_or_Tile_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Tile_Idx_Inc) << 13) +        \
         (static_cast<std::uint32_t>(L1_16datums_Row_Index) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + \
         (static_cast<std::uint32_t>(PackerSel) << 1) + (static_cast<std::uint32_t>(ClrDatValid) << 0)))
#define TT_PACR_STRIDE(              \
    Src_Row_Idx_or_Inc_Mul4,         \
    Src_Row_Idx_Inc,                 \
    L1_Tile_Idx_or_Tile_Idx_Inc,     \
    Tile_Idx_Inc,                    \
    L1_16datums_Row_Index,           \
    Buffer_Descriptor_Table_Sel,     \
    PackerSel,                       \
    ClrDatValid)                     \
    TT_INSN(TT_OP_PACR_STRIDE(       \
        Src_Row_Idx_or_Inc_Mul4,     \
        Src_Row_Idx_Inc,             \
        L1_Tile_Idx_or_Tile_Idx_Inc, \
        Tile_Idx_Inc,                \
        L1_16datums_Row_Index,       \
        Buffer_Descriptor_Table_Sel, \
        PackerSel,                   \
        ClrDatValid))
#define TTI_PACR_STRIDE(             \
    Src_Row_Idx_or_Inc_Mul4,         \
    Src_Row_Idx_Inc,                 \
    L1_Tile_Idx_or_Tile_Idx_Inc,     \
    Tile_Idx_Inc,                    \
    L1_16datums_Row_Index,           \
    Buffer_Descriptor_Table_Sel,     \
    PackerSel,                       \
    ClrDatValid)                     \
    TTI_INSN(TT_OP_PACR_STRIDE(      \
        Src_Row_Idx_or_Inc_Mul4,     \
        Src_Row_Idx_Inc,             \
        L1_Tile_Idx_or_Tile_Idx_Inc, \
        Tile_Idx_Inc,                \
        L1_16datums_Row_Index,       \
        Buffer_Descriptor_Table_Sel, \
        PackerSel,                   \
        ClrDatValid))

#define TT_OP_PACR_UNTILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Packer_Sel, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_OP(                                                                                                                                   \
        0x42,                                                                                                                                \
        ((static_cast<std::uint32_t>(Reserved) << 14) + (static_cast<std::uint32_t>(Cntr_Reset_mask) << 12) +                                \
         (static_cast<std::uint32_t>(Dst_Z_Cntr_inc) << 10) + (static_cast<std::uint32_t>(Src_Z_Cntr_inc) << 8) +                            \
         (static_cast<std::uint32_t>(Packer_Sel) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                    \
         (static_cast<std::uint32_t>(ClrDatValid) << 1)))
#define TT_PACR_UNTILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Packer_Sel, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TT_INSN(TT_OP_PACR_UNTILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Packer_Sel, Buffer_Descriptor_Table_Sel, ClrDatValid))
#define TTI_PACR_UNTILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Packer_Sel, Buffer_Descriptor_Table_Sel, ClrDatValid) \
    TTI_INSN(TT_OP_PACR_UNTILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Packer_Sel, Buffer_Descriptor_Table_Sel, ClrDatValid))

#define TT_OP_POP_TILES(unpacker_rd_done_wait_mask, num_tiles, buffer_sel)                                               \
    TT_OP(                                                                                                               \
        0x3e,                                                                                                            \
        ((static_cast<std::uint32_t>(unpacker_rd_done_wait_mask) << 15) + (static_cast<std::uint32_t>(num_tiles) << 5) + \
         (static_cast<std::uint32_t>(buffer_sel) << 0)))
#define TT_POP_TILES(unpacker_rd_done_wait_mask, num_tiles, buffer_sel)  TT_INSN(TT_OP_POP_TILES(unpacker_rd_done_wait_mask, num_tiles, buffer_sel))
#define TTI_POP_TILES(unpacker_rd_done_wait_mask, num_tiles, buffer_sel) TTI_INSN(TT_OP_POP_TILES(unpacker_rd_done_wait_mask, num_tiles, buffer_sel))

#define TT_OP_PUSH_TILES(packer_wr_done_wait_mask, num_tiles, buffer_sel)                                              \
    TT_OP(                                                                                                             \
        0x3d,                                                                                                          \
        ((static_cast<std::uint32_t>(packer_wr_done_wait_mask) << 15) + (static_cast<std::uint32_t>(num_tiles) << 5) + \
         (static_cast<std::uint32_t>(buffer_sel) << 0)))
#define TT_PUSH_TILES(packer_wr_done_wait_mask, num_tiles, buffer_sel)  TT_INSN(TT_OP_PUSH_TILES(packer_wr_done_wait_mask, num_tiles, buffer_sel))
#define TTI_PUSH_TILES(packer_wr_done_wait_mask, num_tiles, buffer_sel) TTI_INSN(TT_OP_PUSH_TILES(packer_wr_done_wait_mask, num_tiles, buffer_sel))

#define TT_OP_RDCFG(GprAddress, CfgReg)                                 TT_OP(0xb1, ((static_cast<std::uint32_t>(GprAddress) << 16) + (static_cast<std::uint32_t>(CfgReg) << 0)))
#define TT_RDCFG(GprAddress, CfgReg)                                    TT_INSN(TT_OP_RDCFG(GprAddress, CfgReg))
#define TTI_RDCFG(GprAddress, CfgReg)                                   TTI_INSN(TT_OP_RDCFG(GprAddress, CfgReg))

#define TT_OP_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode)                                                     \
    TT_OP(                                                                                                                                  \
        0x04,                                                                                                                               \
        ((static_cast<std::uint32_t>(start_idx) << 14) + (static_cast<std::uint32_t>(len) << 4) + (static_cast<std::uint32_t>(last) << 3) + \
         (static_cast<std::uint32_t>(set_mutex) << 2) + (static_cast<std::uint32_t>(execute_while_loading) << 1) +                          \
         (static_cast<std::uint32_t>(load_mode) << 0)))
#if __riscv_xtttensixqsr || (__clang__ && defined(ARCH_QUASAR) && defined(COMPILE_FOR_TRISC))
#define TT_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode) \
    (__builtin_rvtt_ttreplay)(::ckernel::instrn_buffer, (start_idx), (len), 0, 0, (execute_while_loading), (load_mode), (last), (set_mutex))
#define TTI_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode) \
    (__builtin_rvtt_ttreplay)(nullptr, (start_idx), (len), 0, 0, (execute_while_loading), (load_mode), (last), (set_mutex))
#else
#define TT_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode) \
    TT_INSN(TT_OP_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode))
#define TTI_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode) \
    TTI_INSN(TT_OP_REPLAY(start_idx, len, last, set_mutex, execute_while_loading, load_mode))
#endif

#define TT_OP_RESOURCEDECL(linger_time, resources, op_class) \
    TT_OP(0x05, ((static_cast<std::uint32_t>(linger_time) << 15) + (static_cast<std::uint32_t>(resources) << 5) + (static_cast<std::uint32_t>(op_class) << 0)))
#define TT_RESOURCEDECL(linger_time, resources, op_class)    TT_INSN(TT_OP_RESOURCEDECL(linger_time, resources, op_class))
#define TTI_RESOURCEDECL(linger_time, resources, op_class)   TTI_INSN(TT_OP_RESOURCEDECL(linger_time, resources, op_class))

#define TT_OP_RMWCIB0(CfgRegAddr, Mask, Data) \
    TT_OP(0xb2, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB0(CfgRegAddr, Mask, Data)                   TT_INSN(TT_OP_RMWCIB0(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB0(CfgRegAddr, Mask, Data)                  TTI_INSN(TT_OP_RMWCIB0(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_OP(0xb3, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_INSN(TT_OP_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TTI_INSN(TT_OP_RMWCIB0_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB1(CfgRegAddr, Mask, Data) \
    TT_OP(0xb4, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB1(CfgRegAddr, Mask, Data)    TT_INSN(TT_OP_RMWCIB1(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB1(CfgRegAddr, Mask, Data)   TTI_INSN(TT_OP_RMWCIB1(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_OP(0xb5, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_INSN(TT_OP_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TTI_INSN(TT_OP_RMWCIB1_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB2(CfgRegAddr, Mask, Data) \
    TT_OP(0xb6, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB2(CfgRegAddr, Mask, Data)    TT_INSN(TT_OP_RMWCIB2(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB2(CfgRegAddr, Mask, Data)   TTI_INSN(TT_OP_RMWCIB2(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB2_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_OP(0xb7, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB2_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_INSN(TT_OP_RMWCIB2_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB2_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TTI_INSN(TT_OP_RMWCIB2_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB3(CfgRegAddr, Mask, Data) \
    TT_OP(0xb8, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB3(CfgRegAddr, Mask, Data)    TT_INSN(TT_OP_RMWCIB3(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB3(CfgRegAddr, Mask, Data)   TTI_INSN(TT_OP_RMWCIB3(CfgRegAddr, Mask, Data))

#define TT_OP_RMWCIB3_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_OP(0xb9, ((static_cast<std::uint32_t>(CfgRegAddr) << 16) + (static_cast<std::uint32_t>(Mask) << 8) + (static_cast<std::uint32_t>(Data) << 0)))
#define TT_RMWCIB3_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TT_INSN(TT_OP_RMWCIB3_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))
#define TTI_RMWCIB3_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data) \
    TTI_INSN(TT_OP_RMWCIB3_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(CfgRegAddr, Mask, Data))

#define TT_OP_RV_PACR(reg_idx2, reg_idx1, reg_idx0) \
    TT_OP(0x35, ((static_cast<std::uint32_t>(reg_idx2) << 10) + (static_cast<std::uint32_t>(reg_idx1) << 5) + (static_cast<std::uint32_t>(reg_idx0) << 0)))
#define TT_RV_PACR(reg_idx2, reg_idx1, reg_idx0)      TT_INSN(TT_OP_RV_PACR(reg_idx2, reg_idx1, reg_idx0))
#define TTI_RV_PACR(reg_idx2, reg_idx1, reg_idx0)     TTI_INSN(TT_OP_RV_PACR(reg_idx2, reg_idx1, reg_idx0))

#define TT_OP_RV_UNPACR(reg_idx2, reg_idx1, reg_idx0) \
    TT_OP(0x39, ((static_cast<std::uint32_t>(reg_idx2) << 10) + (static_cast<std::uint32_t>(reg_idx1) << 5) + (static_cast<std::uint32_t>(reg_idx0) << 0)))
#define TT_RV_UNPACR(reg_idx2, reg_idx1, reg_idx0)    TT_INSN(TT_OP_RV_UNPACR(reg_idx2, reg_idx1, reg_idx0))
#define TTI_RV_UNPACR(reg_idx2, reg_idx1, reg_idx0)   TTI_INSN(TT_OP_RV_UNPACR(reg_idx2, reg_idx1, reg_idx0))

#define TT_OP_RV_WRCFG(byte_mask, write_64b, index_of_reg_containing_cfg_index, index_of_reg_containing_wrdata_msbs, index_of_reg_containing_wrdata_lsbs) \
    TT_OP(                                                                                                                                                \
        0x54,                                                                                                                                             \
        ((static_cast<std::uint32_t>(byte_mask) << 16) + (static_cast<std::uint32_t>(write_64b) << 15) +                                                  \
         (static_cast<std::uint32_t>(index_of_reg_containing_cfg_index) << 10) + (static_cast<std::uint32_t>(index_of_reg_containing_wrdata_msbs) << 5) + \
         (static_cast<std::uint32_t>(index_of_reg_containing_wrdata_lsbs) << 0)))
#define TT_RV_WRCFG(byte_mask, write_64b, index_of_reg_containing_cfg_index, index_of_reg_containing_wrdata_msbs, index_of_reg_containing_wrdata_lsbs) \
    TT_INSN(TT_OP_RV_WRCFG(byte_mask, write_64b, index_of_reg_containing_cfg_index, index_of_reg_containing_wrdata_msbs, index_of_reg_containing_wrdata_lsbs))
#define TTI_RV_WRCFG(byte_mask, write_64b, index_of_reg_containing_cfg_index, index_of_reg_containing_wrdata_msbs, index_of_reg_containing_wrdata_lsbs) \
    TTI_INSN(TT_OP_RV_WRCFG(byte_mask, write_64b, index_of_reg_containing_cfg_index, index_of_reg_containing_wrdata_msbs, index_of_reg_containing_wrdata_lsbs))

#define TT_OP_SEMGET(sem_bank_sel, sem_sel) TT_OP(0xa5, ((static_cast<std::uint32_t>(sem_bank_sel) << 8) + (static_cast<std::uint32_t>(sem_sel) << 0)))
#define TT_SEMGET(sem_bank_sel, sem_sel)    TT_INSN(TT_OP_SEMGET(sem_bank_sel, sem_sel))
#define TTI_SEMGET(sem_bank_sel, sem_sel)   TTI_INSN(TT_OP_SEMGET(sem_bank_sel, sem_sel))

#define TT_OP_SEMINIT(max_value, init_value, sem_bank_sel, sem_sel)                                                                                         \
    TT_OP(                                                                                                                                                  \
        0xa3,                                                                                                                                               \
        ((static_cast<std::uint32_t>(max_value) << 20) + (static_cast<std::uint32_t>(init_value) << 16) + (static_cast<std::uint32_t>(sem_bank_sel) << 8) + \
         (static_cast<std::uint32_t>(sem_sel) << 0)))
#define TT_SEMINIT(max_value, init_value, sem_bank_sel, sem_sel)  TT_INSN(TT_OP_SEMINIT(max_value, init_value, sem_bank_sel, sem_sel))
#define TTI_SEMINIT(max_value, init_value, sem_bank_sel, sem_sel) TTI_INSN(TT_OP_SEMINIT(max_value, init_value, sem_bank_sel, sem_sel))

#define TT_OP_SEMPOST(sem_bank_sel, sem_sel)                      TT_OP(0xa4, ((static_cast<std::uint32_t>(sem_bank_sel) << 8) + (static_cast<std::uint32_t>(sem_sel) << 0)))
#define TT_SEMPOST(sem_bank_sel, sem_sel)                         TT_INSN(TT_OP_SEMPOST(sem_bank_sel, sem_sel))
#define TTI_SEMPOST(sem_bank_sel, sem_sel)                        TTI_INSN(TT_OP_SEMPOST(sem_bank_sel, sem_sel))

#define TT_OP_SEMWAIT(stall_res, wait_sem_cond, sem_bank_sel, sem_sel)                                                                                         \
    TT_OP(                                                                                                                                                     \
        0xa6,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(stall_res) << 15) + (static_cast<std::uint32_t>(wait_sem_cond) << 13) + (static_cast<std::uint32_t>(sem_bank_sel) << 8) + \
         (static_cast<std::uint32_t>(sem_sel) << 0)))
#define TT_SEMWAIT(stall_res, wait_sem_cond, sem_bank_sel, sem_sel)  TT_INSN(TT_OP_SEMWAIT(stall_res, wait_sem_cond, sem_bank_sel, sem_sel))
#define TTI_SEMWAIT(stall_res, wait_sem_cond, sem_bank_sel, sem_sel) TTI_INSN(TT_OP_SEMWAIT(stall_res, wait_sem_cond, sem_bank_sel, sem_sel))

#define TT_OP_SETDVALID(setvalid)                                    TT_OP(0x57, ((static_cast<std::uint32_t>(setvalid) << 0)))
#define TT_SETDVALID(setvalid)                                       TT_INSN(TT_OP_SETDVALID(setvalid))
#define TTI_SETDVALID(setvalid)                                      TTI_INSN(TT_OP_SETDVALID(setvalid))

#define TT_OP_SETGPR(Payload_SigSelSize, Payload_SigSel, SetSignalsMode, GPR_Index16b)                                \
    TT_OP(                                                                                                            \
        0x45,                                                                                                         \
        ((static_cast<std::uint32_t>(Payload_SigSelSize) << 22) + (static_cast<std::uint32_t>(Payload_SigSel) << 8) + \
         (static_cast<std::uint32_t>(SetSignalsMode) << 7) + (static_cast<std::uint32_t>(GPR_Index16b) << 0)))
#define TT_SETGPR(Payload_SigSelSize, Payload_SigSel, SetSignalsMode, GPR_Index16b) \
    TT_INSN(TT_OP_SETGPR(Payload_SigSelSize, Payload_SigSel, SetSignalsMode, GPR_Index16b))
#define TTI_SETGPR(Payload_SigSelSize, Payload_SigSel, SetSignalsMode, GPR_Index16b) \
    TTI_INSN(TT_OP_SETGPR(Payload_SigSelSize, Payload_SigSel, SetSignalsMode, GPR_Index16b))

#define TT_OP_SETRWC(clear_ab_vld, rwc_cr, rwc_val, BitMask)                                                                                          \
    TT_OP(                                                                                                                                            \
        0x37,                                                                                                                                         \
        ((static_cast<std::uint32_t>(clear_ab_vld) << 22) + (static_cast<std::uint32_t>(rwc_cr) << 18) + (static_cast<std::uint32_t>(rwc_val) << 6) + \
         (static_cast<std::uint32_t>(BitMask) << 0)))
#define TT_SETRWC(clear_ab_vld, rwc_cr, rwc_val, BitMask)                    TT_INSN(TT_OP_SETRWC(clear_ab_vld, rwc_cr, rwc_val, BitMask))
#define TTI_SETRWC(clear_ab_vld, rwc_cr, rwc_val, BitMask)                   TTI_INSN(TT_OP_SETRWC(clear_ab_vld, rwc_cr, rwc_val, BitMask))

#define TT_OP_SET_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value) \
    TT_OP(                                                                   \
        0x0d,                                                                \
        ((static_cast<std::uint32_t>(Tile_Face_Row_Sel) << 21) + (static_cast<std::uint32_t>(EngineSel) << 18) + (static_cast<std::uint32_t>(Value) << 0)))
#define TT_SET_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)    TT_INSN(TT_OP_SET_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))
#define TTI_SET_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)   TTI_INSN(TT_OP_SET_DST_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))

#define TT_OP_SET_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value) \
    TT_OP(                                                                   \
        0x06,                                                                \
        ((static_cast<std::uint32_t>(Tile_Face_Row_Sel) << 21) + (static_cast<std::uint32_t>(EngineSel) << 18) + (static_cast<std::uint32_t>(Value) << 0)))
#define TT_SET_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)    TT_INSN(TT_OP_SET_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))
#define TTI_SET_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value)   TTI_INSN(TT_OP_SET_SRC_TILE_FACE_ROW_IDX(Tile_Face_Row_Sel, EngineSel, Value))

#define TT_OP_SFPABS(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x7d, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPABS(lreg_c, lreg_dest, instr_mod1)                             TT_INSN(TT_OP_SFPABS(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPABS(lreg_c, lreg_dest, instr_mod1)                            TTI_INSN(TT_OP_SFPABS(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPADD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1)                                                                            \
    TT_OP(                                                                                                                                     \
        0x85,                                                                                                                                  \
        ((static_cast<std::uint32_t>(lreg_a) << 16) + (static_cast<std::uint32_t>(lreg_b) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + \
         (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPADD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPADD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPADD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPADD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPADDI(imm16_math, lreg_dest, instr_mod1) \
    TT_OP(0x75, ((static_cast<std::uint32_t>(imm16_math) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPADDI(imm16_math, lreg_dest, instr_mod1)             TT_INSN(TT_OP_SFPADDI(imm16_math, lreg_dest, instr_mod1))
#define TTI_SFPADDI(imm16_math, lreg_dest, instr_mod1)            TTI_INSN(TT_OP_SFPADDI(imm16_math, lreg_dest, instr_mod1))

#define TT_OP_SFPAND(lreg_c, lreg_dest)                           TT_OP(0x7e, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4)))
#define TT_SFPAND(lreg_c, lreg_dest)                              TT_INSN(TT_OP_SFPAND(lreg_c, lreg_dest))
#define TTI_SFPAND(lreg_c, lreg_dest)                             TTI_INSN(TT_OP_SFPAND(lreg_c, lreg_dest))

#define TT_OP_SFPCAST(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x90, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPCAST(lreg_c, lreg_dest, instr_mod1)                 TT_INSN(TT_OP_SFPCAST(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPCAST(lreg_c, lreg_dest, instr_mod1)                TTI_INSN(TT_OP_SFPCAST(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPCOMPC                                       TT_OP(0x8b, 0)
#define TT_SFPCOMPC                                               TT_INSN(TT_OP_SFPCOMPC)
#define TTI_SFPCOMPC                                              TTI_INSN(TT_OP_SFPCOMPC)

#define TT_OP_SFPCONFIG(imm16_math, config_dest, instr_mod1) \
    TT_OP(                                                   \
        0x91,                                                \
        ((static_cast<std::uint32_t>(imm16_math) << 8) + (static_cast<std::uint32_t>(config_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPCONFIG(imm16_math, config_dest, instr_mod1)         TT_INSN(TT_OP_SFPCONFIG(imm16_math, config_dest, instr_mod1))
#define TTI_SFPCONFIG(imm16_math, config_dest, instr_mod1)        TTI_INSN(TT_OP_SFPCONFIG(imm16_math, config_dest, instr_mod1))

#define TT_OP_SFPDIVP2(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                    \
    TT_OP(                                                                                                                                           \
        0x76,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPDIVP2(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPDIVP2(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPDIVP2(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPDIVP2(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPENCC(imm12_math, instr_mod1)                   TT_OP(0x8a, ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPENCC(imm12_math, instr_mod1)                      TT_INSN(TT_OP_SFPENCC(imm12_math, instr_mod1))
#define TTI_SFPENCC(imm12_math, instr_mod1)                     TTI_INSN(TT_OP_SFPENCC(imm12_math, instr_mod1))

#define TT_OP_SFPEXEXP(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x77, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPEXEXP(lreg_c, lreg_dest, instr_mod1)              TT_INSN(TT_OP_SFPEXEXP(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPEXEXP(lreg_c, lreg_dest, instr_mod1)             TTI_INSN(TT_OP_SFPEXEXP(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPEXMAN(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x78, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPEXMAN(lreg_c, lreg_dest, instr_mod1)              TT_INSN(TT_OP_SFPEXMAN(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPEXMAN(lreg_c, lreg_dest, instr_mod1)             TTI_INSN(TT_OP_SFPEXMAN(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPGT(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                       \
    TT_OP(                                                                                                                                           \
        0x97,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPGT(imm12_math, lreg_c, lreg_dest, instr_mod1)     TT_INSN(TT_OP_SFPGT(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPGT(imm12_math, lreg_c, lreg_dest, instr_mod1)    TTI_INSN(TT_OP_SFPGT(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPIADD(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                     \
    TT_OP(                                                                                                                                           \
        0x79,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPIADD(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPIADD(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPIADD(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPIADD(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPLE(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                       \
    TT_OP(                                                                                                                                           \
        0x96,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPLE(imm12_math, lreg_c, lreg_dest, instr_mod1)    TT_INSN(TT_OP_SFPLE(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPLE(imm12_math, lreg_c, lreg_dest, instr_mod1)   TTI_INSN(TT_OP_SFPLE(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPLOAD(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr)                                                                              \
    TT_OP(                                                                                                                                                    \
        0x70,                                                                                                                                                 \
        ((static_cast<std::uint32_t>(lreg_ind) << 20) + (static_cast<std::uint32_t>(instr_mod0) << 16) + (static_cast<std::uint32_t>(sfpu_addr_mode) << 13) + \
         (static_cast<std::uint32_t>(done) << 11) + (static_cast<std::uint32_t>(dest_reg_addr) << 0)))
#define TT_SFPLOAD(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr) TT_INSN(TT_OP_SFPLOAD(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr))
#define TTI_SFPLOAD(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr) \
    TTI_INSN(TT_OP_SFPLOAD(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr))

#define TT_OP_SFPLOADI(lreg_ind, instr_mod0, imm16) \
    TT_OP(0x71, ((static_cast<std::uint32_t>(lreg_ind) << 20) + (static_cast<std::uint32_t>(instr_mod0) << 16) + (static_cast<std::uint32_t>(imm16) << 0)))
#define TT_SFPLOADI(lreg_ind, instr_mod0, imm16)    TT_INSN(TT_OP_SFPLOADI(lreg_ind, instr_mod0, imm16))
#define TTI_SFPLOADI(lreg_ind, instr_mod0, imm16)   TTI_INSN(TT_OP_SFPLOADI(lreg_ind, instr_mod0, imm16))

#define TT_OP_SFPLOADMACRO(seq_id, lreg_ind_lo, instr_mod0, sfpu_addr_mode, done, dest_reg_addr, lreg_ind_hi)                                               \
    TT_OP(                                                                                                                                                  \
        0x93,                                                                                                                                               \
        ((static_cast<std::uint32_t>(seq_id) << 22) + (static_cast<std::uint32_t>(lreg_ind_lo) << 20) + (static_cast<std::uint32_t>(instr_mod0) << 16) +    \
         (static_cast<std::uint32_t>(sfpu_addr_mode) << 13) + (static_cast<std::uint32_t>(done) << 11) + (static_cast<std::uint32_t>(dest_reg_addr) << 1) + \
         (static_cast<std::uint32_t>(lreg_ind_hi) << 0)))
#define TT_SFPLOADMACRO(seq_id, lreg_ind_lo, instr_mod0, sfpu_addr_mode, done, dest_reg_addr, lreg_ind_hi) \
    TT_INSN(TT_OP_SFPLOADMACRO(seq_id, lreg_ind_lo, instr_mod0, sfpu_addr_mode, done, dest_reg_addr, lreg_ind_hi))
#define TTI_SFPLOADMACRO(seq_id, lreg_ind_lo, instr_mod0, sfpu_addr_mode, done, dest_reg_addr, lreg_ind_hi) \
    TTI_INSN(TT_OP_SFPLOADMACRO(seq_id, lreg_ind_lo, instr_mod0, sfpu_addr_mode, done, dest_reg_addr, lreg_ind_hi))

#define TT_OP_SFPLUT(lreg_ind, instr_mod0)         TT_OP(0x73, ((static_cast<std::uint32_t>(lreg_ind) << 20) + (static_cast<std::uint32_t>(instr_mod0) << 16)))
#define TT_SFPLUT(lreg_ind, instr_mod0)            TT_INSN(TT_OP_SFPLUT(lreg_ind, instr_mod0))
#define TTI_SFPLUT(lreg_ind, instr_mod0)           TTI_INSN(TT_OP_SFPLUT(lreg_ind, instr_mod0))

#define TT_OP_SFPLUTFP32(lreg_dest, instr_mod1)    TT_OP(0x95, ((static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPLUTFP32(lreg_dest, instr_mod1)       TT_INSN(TT_OP_SFPLUTFP32(lreg_dest, instr_mod1))
#define TTI_SFPLUTFP32(lreg_dest, instr_mod1)      TTI_INSN(TT_OP_SFPLUTFP32(lreg_dest, instr_mod1))

#define TT_OP_SFPLZ(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x81, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPLZ(lreg_c, lreg_dest, instr_mod1)    TT_INSN(TT_OP_SFPLZ(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPLZ(lreg_c, lreg_dest, instr_mod1)   TTI_INSN(TT_OP_SFPLZ(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPMAD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1)                                                                            \
    TT_OP(                                                                                                                                     \
        0x84,                                                                                                                                  \
        ((static_cast<std::uint32_t>(lreg_a) << 16) + (static_cast<std::uint32_t>(lreg_b) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + \
         (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPMAD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPMAD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPMAD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPMAD(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPMOV(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x7c, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPMOV(lreg_c, lreg_dest, instr_mod1)                  TT_INSN(TT_OP_SFPMOV(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPMOV(lreg_c, lreg_dest, instr_mod1)                 TTI_INSN(TT_OP_SFPMOV(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPMUL(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1)                                                                            \
    TT_OP(                                                                                                                                     \
        0x86,                                                                                                                                  \
        ((static_cast<std::uint32_t>(lreg_a) << 16) + (static_cast<std::uint32_t>(lreg_b) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + \
         (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPMUL(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPMUL(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPMUL(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPMUL(lreg_a, lreg_b, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPMUL24(lreg_a, lreg_b, lreg_dest, instr_mod1)                                                                                                \
    TT_OP(                                                                                                                                                   \
        0x98,                                                                                                                                                \
        ((static_cast<std::uint32_t>(lreg_a) << 16) + (static_cast<std::uint32_t>(lreg_b) << 12) + (9 << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPMUL24(lreg_a, lreg_b, lreg_dest, instr_mod1)        TT_INSN(TT_OP_SFPMUL24(lreg_a, lreg_b, lreg_dest, instr_mod1))
#define TTI_SFPMUL24(lreg_a, lreg_b, lreg_dest, instr_mod1)       TTI_INSN(TT_OP_SFPMUL24(lreg_a, lreg_b, lreg_dest, instr_mod1))

#define TT_OP_SFPMULI(imm16_math, lreg_dest, instr_mod1) \
    TT_OP(0x74, ((static_cast<std::uint32_t>(imm16_math) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPMULI(imm16_math, lreg_dest, instr_mod1)             TT_INSN(TT_OP_SFPMULI(imm16_math, lreg_dest, instr_mod1))
#define TTI_SFPMULI(imm16_math, lreg_dest, instr_mod1)            TTI_INSN(TT_OP_SFPMULI(imm16_math, lreg_dest, instr_mod1))

#define TT_OP_SFPNONLINEAR(lreg_c, lreg_dest, instr_mod1) \
    TT_OP(0x99, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPNONLINEAR(lreg_c, lreg_dest, instr_mod1)            TT_INSN(TT_OP_SFPNONLINEAR(lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPNONLINEAR(lreg_c, lreg_dest, instr_mod1)           TTI_INSN(TT_OP_SFPNONLINEAR(lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPNOP(srcs_wr_done, srcs_rd_done, dest_done) \
    TT_OP(                                                  \
        0x8f,                                               \
        ((static_cast<std::uint32_t>(srcs_wr_done) << 2) + (static_cast<std::uint32_t>(srcs_rd_done) << 1) + (static_cast<std::uint32_t>(dest_done) << 0)))
#define TT_SFPNOP(srcs_wr_done, srcs_rd_done, dest_done)          TT_INSN(TT_OP_SFPNOP(srcs_wr_done, srcs_rd_done, dest_done))
#define TTI_SFPNOP(srcs_wr_done, srcs_rd_done, dest_done)         TTI_INSN(TT_OP_SFPNOP(srcs_wr_done, srcs_rd_done, dest_done))

#define TT_OP_SFPNOT(lreg_c, lreg_dest)                           TT_OP(0x80, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4)))
#define TT_SFPNOT(lreg_c, lreg_dest)                              TT_INSN(TT_OP_SFPNOT(lreg_c, lreg_dest))
#define TTI_SFPNOT(lreg_c, lreg_dest)                             TTI_INSN(TT_OP_SFPNOT(lreg_c, lreg_dest))

#define TT_OP_SFPOR(lreg_c, lreg_dest)                            TT_OP(0x7f, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4)))
#define TT_SFPOR(lreg_c, lreg_dest)                               TT_INSN(TT_OP_SFPOR(lreg_c, lreg_dest))
#define TTI_SFPOR(lreg_c, lreg_dest)                              TTI_INSN(TT_OP_SFPOR(lreg_c, lreg_dest))

#define TT_OP_SFPPOPC(instr_mod1)                                 TT_OP(0x88, ((static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPPOPC(instr_mod1)                                    TT_INSN(TT_OP_SFPPOPC(instr_mod1))
#define TTI_SFPPOPC(instr_mod1)                                   TTI_INSN(TT_OP_SFPPOPC(instr_mod1))

#define TT_OP_SFPPUSHC(instr_mod1)                                TT_OP(0x87, ((static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPPUSHC(instr_mod1)                                   TT_INSN(TT_OP_SFPPUSHC(instr_mod1))
#define TTI_SFPPUSHC(instr_mod1)                                  TTI_INSN(TT_OP_SFPPUSHC(instr_mod1))

#define TT_OP_SFPSETCC(imm12_math, lreg_c, instr_mod1) \
    TT_OP(0x7b, ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSETCC(imm12_math, lreg_c, instr_mod1)               TT_INSN(TT_OP_SFPSETCC(imm12_math, lreg_c, instr_mod1))
#define TTI_SFPSETCC(imm12_math, lreg_c, instr_mod1)              TTI_INSN(TT_OP_SFPSETCC(imm12_math, lreg_c, instr_mod1))

#define TT_OP_SFPSETEXP(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                   \
    TT_OP(                                                                                                                                           \
        0x82,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSETEXP(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPSETEXP(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPSETEXP(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPSETEXP(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPSETMAN(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                   \
    TT_OP(                                                                                                                                           \
        0x83,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSETMAN(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPSETMAN(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPSETMAN(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPSETMAN(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPSETSGN(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                   \
    TT_OP(                                                                                                                                           \
        0x89,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSETSGN(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPSETSGN(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPSETSGN(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPSETSGN(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPSHFT(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                     \
    TT_OP(                                                                                                                                           \
        0x7a,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSHFT(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPSHFT(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPSHFT(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPSHFT(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPSHFT2(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                    \
    TT_OP(                                                                                                                                           \
        0x94,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSHFT2(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPSHFT2(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPSHFT2(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPSHFT2(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPSTORE(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr)                                                                             \
    TT_OP(                                                                                                                                                    \
        0x72,                                                                                                                                                 \
        ((static_cast<std::uint32_t>(lreg_ind) << 20) + (static_cast<std::uint32_t>(instr_mod0) << 16) + (static_cast<std::uint32_t>(sfpu_addr_mode) << 13) + \
         (static_cast<std::uint32_t>(done) << 11) + (static_cast<std::uint32_t>(dest_reg_addr) << 0)))
#define TT_SFPSTORE(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr) \
    TT_INSN(TT_OP_SFPSTORE(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr))
#define TTI_SFPSTORE(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr) \
    TTI_INSN(TT_OP_SFPSTORE(lreg_ind, instr_mod0, sfpu_addr_mode, done, dest_reg_addr))

#define TT_OP_SFPSWAP(imm12_math, lreg_c, lreg_dest, instr_mod1)                                                                                     \
    TT_OP(                                                                                                                                           \
        0x92,                                                                                                                                        \
        ((static_cast<std::uint32_t>(imm12_math) << 12) + (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + \
         (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFPSWAP(imm12_math, lreg_c, lreg_dest, instr_mod1)  TT_INSN(TT_OP_SFPSWAP(imm12_math, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFPSWAP(imm12_math, lreg_c, lreg_dest, instr_mod1) TTI_INSN(TT_OP_SFPSWAP(imm12_math, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SFPTRANSP                                        TT_OP(0x8c, 0)
#define TT_SFPTRANSP                                           TT_INSN(TT_OP_SFPTRANSP)
#define TTI_SFPTRANSP                                          TTI_INSN(TT_OP_SFPTRANSP)

#define TT_OP_SFPXOR(lreg_c, lreg_dest)                        TT_OP(0x8d, ((static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4)))
#define TT_SFPXOR(lreg_c, lreg_dest)                           TT_INSN(TT_OP_SFPXOR(lreg_c, lreg_dest))
#define TTI_SFPXOR(lreg_c, lreg_dest)                          TTI_INSN(TT_OP_SFPXOR(lreg_c, lreg_dest))

#define TT_OP_SFP_STOCH_RND(rnd_mode, imm8_math, lreg_b, lreg_c, lreg_dest, instr_mod1)                                                              \
    TT_OP(                                                                                                                                           \
        0x8e,                                                                                                                                        \
        ((static_cast<std::uint32_t>(rnd_mode) << 21) + (static_cast<std::uint32_t>(imm8_math) << 16) + (static_cast<std::uint32_t>(lreg_b) << 12) + \
         (static_cast<std::uint32_t>(lreg_c) << 8) + (static_cast<std::uint32_t>(lreg_dest) << 4) + (static_cast<std::uint32_t>(instr_mod1) << 0)))
#define TT_SFP_STOCH_RND(rnd_mode, imm8_math, lreg_b, lreg_c, lreg_dest, instr_mod1) \
    TT_INSN(TT_OP_SFP_STOCH_RND(rnd_mode, imm8_math, lreg_b, lreg_c, lreg_dest, instr_mod1))
#define TTI_SFP_STOCH_RND(rnd_mode, imm8_math, lreg_b, lreg_c, lreg_dest, instr_mod1) \
    TTI_INSN(TT_OP_SFP_STOCH_RND(rnd_mode, imm8_math, lreg_b, lreg_c, lreg_dest, instr_mod1))

#define TT_OP_SHIFTGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index)                                                                    \
    TT_OP(                                                                                                                                                     \
        0x5c,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(OpB_is_Const) << 23) + (static_cast<std::uint32_t>(OpSel) << 18) + (static_cast<std::uint32_t>(Result_GPR_Index) << 12) + \
         (static_cast<std::uint32_t>(OpB_GPR_Index) << 6) + (static_cast<std::uint32_t>(OpA_GPR_Index) << 0)))
#define TT_SHIFTGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TT_INSN(TT_OP_SHIFTGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))
#define TTI_SHIFTGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TTI_INSN(TT_OP_SHIFTGPR(OpB_is_Const, OpSel, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))

#define TT_OP_SHIFTXB(addr_mode, rot_shift, shift_row) \
    TT_OP(0x18, ((static_cast<std::uint32_t>(addr_mode) << 14) + (static_cast<std::uint32_t>(rot_shift) << 10) + (static_cast<std::uint32_t>(shift_row) << 0)))
#define TT_SHIFTXB(addr_mode, rot_shift, shift_row)    TT_INSN(TT_OP_SHIFTXB(addr_mode, rot_shift, shift_row))
#define TTI_SHIFTXB(addr_mode, rot_shift, shift_row)   TTI_INSN(TT_OP_SHIFTXB(addr_mode, rot_shift, shift_row))

#define TT_OP_STALLWAIT(stall_res, wait_res_idx_2, wait_res_idx_1, wait_res_idx_0)                            \
    TT_OP(                                                                                                    \
        0xa2,                                                                                                 \
        ((static_cast<std::uint32_t>(stall_res) << 15) + (static_cast<std::uint32_t>(wait_res_idx_2) << 10) + \
         (static_cast<std::uint32_t>(wait_res_idx_1) << 5) + (static_cast<std::uint32_t>(wait_res_idx_0) << 0)))
#define TT_STALLWAIT(stall_res, wait_res_idx_2, wait_res_idx_1, wait_res_idx_0) \
    TT_INSN(TT_OP_STALLWAIT(stall_res, wait_res_idx_2, wait_res_idx_1, wait_res_idx_0))
#define TTI_STALLWAIT(stall_res, wait_res_idx_2, wait_res_idx_1, wait_res_idx_0) \
    TTI_INSN(TT_OP_STALLWAIT(stall_res, wait_res_idx_2, wait_res_idx_1, wait_res_idx_0))

#define TT_OP_STOREIND(SizeSel, MemSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index)                                                     \
    TT_OP(                                                                                                                                            \
        0x66,                                                                                                                                         \
        ((static_cast<std::uint32_t>(SizeSel) << 22) + (static_cast<std::uint32_t>(MemSel) << 21) + (static_cast<std::uint32_t>(OffsetIndex) << 14) + \
         (static_cast<std::uint32_t>(AutoIncSpec) << 12) + (static_cast<std::uint32_t>(Data_GPR_Index) << 6) +                                        \
         (static_cast<std::uint32_t>(Addr_GPR_Index) << 0)))
#define TT_STOREIND(SizeSel, MemSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index) \
    TT_INSN(TT_OP_STOREIND(SizeSel, MemSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index))
#define TTI_STOREIND(SizeSel, MemSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index) \
    TTI_INSN(TT_OP_STOREIND(SizeSel, MemSel, OffsetIndex, AutoIncSpec, Data_GPR_Index, Addr_GPR_Index))

#define TT_OP_STOREREG(Data_GPR_Index, RegAddr) TT_OP(0x67, ((static_cast<std::uint32_t>(Data_GPR_Index) << 18) + (static_cast<std::uint32_t>(RegAddr) << 0)))
#define TT_STOREREG(Data_GPR_Index, RegAddr)    TT_INSN(TT_OP_STOREREG(Data_GPR_Index, RegAddr))
#define TTI_STOREREG(Data_GPR_Index, RegAddr)   TTI_INSN(TT_OP_STOREREG(Data_GPR_Index, RegAddr))

#define TT_OP_SUBGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index)                                 \
    TT_OP(                                                                                                         \
        0x59,                                                                                                      \
        ((static_cast<std::uint32_t>(OpB_is_Const) << 23) + (static_cast<std::uint32_t>(Result_GPR_Index) << 12) + \
         (static_cast<std::uint32_t>(OpB_GPR_Index) << 6) + (static_cast<std::uint32_t>(OpA_GPR_Index) << 0)))
#define TT_SUBGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TT_INSN(TT_OP_SUBGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))
#define TTI_SUBGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index) \
    TTI_INSN(TT_OP_SUBGPR(OpB_is_Const, Result_GPR_Index, OpB_GPR_Index, OpA_GPR_Index))

#define TT_OP_UNPACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                         \
        0x47,                                                                                                                                      \
        ((static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                     \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR0_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                                     \
        0x3f,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +                                         \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                            \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR0_FACE_INC(                                                                                                                         \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR0_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR0_FACE_INC(                                                                                                                         \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR0_ROW(                                                                                                                            \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                            \
        0x4b,                                                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Row_Idx) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx) << 16) +                                          \
         (static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                        \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                   \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_ROW(                                                                                                                               \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR0_ROW(                                                                                                                        \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR0_ROW(                                                                                                                              \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR0_ROW(                                                                                                                       \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR0_ROW_INC(                                                                                                      \
    Dst_Row_Idx_Inc,                                                                                                                \
    Src_Row_Idx_Inc,                                                                                                                \
    Dst_Face_Idx_Inc,                                                                                                               \
    Src_Face_Idx_Inc,                                                                                                               \
    Dst_Tile_Offset_Idx_Inc,                                                                                                        \
    Src_Tile_Offset_Idx_Inc,                                                                                                        \
    Buffer_Descriptor_Table_Sel,                                                                                                    \
    SetDatValid)                                                                                                                    \
    TT_OP(                                                                                                                          \
        0x4c,                                                                                                                       \
        ((static_cast<std::uint32_t>(Dst_Row_Idx_Inc) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 16) +                \
         (static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +              \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_ROW_INC(          \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    SetDatValid)                     \
    TT_INSN(TT_OP_UNPACR0_ROW_INC(   \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        SetDatValid))
#define TTI_UNPACR0_ROW_INC(         \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    SetDatValid)                     \
    TTI_INSN(TT_OP_UNPACR0_ROW_INC(  \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        SetDatValid))

#define TT_OP_UNPACR0_STRIDE(                                                                                                                          \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                             \
        0x6f,                                                                                                                                          \
        ((static_cast<std::uint32_t>(Src_Reg_Y_Cntr_Incr) << 20) + (static_cast<std::uint32_t>(L1_Tile_Idx_or_Tile_Idx_Inc) << 17) +                   \
         (static_cast<std::uint32_t>(Tile_Idx_Inc) << 16) + (static_cast<std::uint32_t>(Row_Mask_Reg_Sel) << 13) +                                     \
         (static_cast<std::uint32_t>(L1_16datums_Row_Index) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                   \
         (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_STRIDE(                                                                                                                             \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR0_STRIDE(                                                                                                                      \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR0_STRIDE(                                                                                                                            \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR0_STRIDE(                                                                                                                     \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid)              \
    TT_OP(                                                                                                    \
        0x3c,                                                                                                 \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR0_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid)          \
    TT_OP(                                                                                                            \
        0x44,                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx_Inc) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR0_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                         \
        0x6a,                                                                                                                                      \
        ((static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                     \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR1_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                                     \
        0x6b,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +                                         \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                            \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR1_FACE_INC(                                                                                                                         \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR1_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR1_FACE_INC(                                                                                                                         \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR1_ROW(                                                                                                                            \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                            \
        0x6c,                                                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Row_Idx) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx) << 16) +                                          \
         (static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                        \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                   \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_ROW(                                                                                                                               \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR1_ROW(                                                                                                                        \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR1_ROW(                                                                                                                              \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR1_ROW(                                                                                                                       \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR1_ROW_INC(                                                                                                      \
    Dst_Row_Idx_Inc,                                                                                                                \
    Src_Row_Idx_Inc,                                                                                                                \
    Dst_Face_Idx_Inc,                                                                                                               \
    Src_Face_Idx_Inc,                                                                                                               \
    Dst_Tile_Offset_Idx_Inc,                                                                                                        \
    Src_Tile_Offset_Idx_Inc,                                                                                                        \
    Buffer_Descriptor_Table_Sel,                                                                                                    \
    SetDatValid)                                                                                                                    \
    TT_OP(                                                                                                                          \
        0x6d,                                                                                                                       \
        ((static_cast<std::uint32_t>(Dst_Row_Idx_Inc) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 16) +                \
         (static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +              \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_ROW_INC(          \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    SetDatValid)                     \
    TT_INSN(TT_OP_UNPACR1_ROW_INC(   \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        SetDatValid))
#define TTI_UNPACR1_ROW_INC(         \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    SetDatValid)                     \
    TTI_INSN(TT_OP_UNPACR1_ROW_INC(  \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        SetDatValid))

#define TT_OP_UNPACR1_STRIDE(                                                                                                                          \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                             \
        0xaa,                                                                                                                                          \
        ((static_cast<std::uint32_t>(Src_Reg_Y_Cntr_Incr) << 20) + (static_cast<std::uint32_t>(L1_Tile_Idx_or_Tile_Idx_Inc) << 17) +                   \
         (static_cast<std::uint32_t>(Tile_Idx_Inc) << 16) + (static_cast<std::uint32_t>(Row_Mask_Reg_Sel) << 13) +                                     \
         (static_cast<std::uint32_t>(L1_16datums_Row_Index) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                   \
         (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_STRIDE(                                                                                                                             \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR1_STRIDE(                                                                                                                      \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR1_STRIDE(                                                                                                                            \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR1_STRIDE(                                                                                                                     \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid)              \
    TT_OP(                                                                                                    \
        0x5f,                                                                                                 \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR1_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid)          \
    TT_OP(                                                                                                            \
        0x69,                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx_Inc) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR1_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR2_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                         \
        0x9d,                                                                                                                                      \
        ((static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                     \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR2_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR2_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR2_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR2_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                                     \
        0x9e,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +                                         \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                            \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR2_FACE_INC(                                                                                                                         \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR2_FACE_INC(Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR2_FACE_INC(                                                                                                                         \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR2_ROW(                                                                                                                            \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                            \
        0x9f,                                                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Row_Idx) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx) << 16) +                                          \
         (static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                        \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                   \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_ROW(                                                                                                                               \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR2_ROW(                                                                                                                        \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR2_ROW(                                                                                                                              \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR2_ROW(                                                                                                                       \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR2_ROW_INC(                                                                                                      \
    Dst_Row_Idx_Inc,                                                                                                                \
    Src_Row_Idx_Inc,                                                                                                                \
    Dst_Face_Idx_Inc,                                                                                                               \
    Src_Face_Idx_Inc,                                                                                                               \
    Dst_Tile_Offset_Idx_Inc,                                                                                                        \
    Src_Tile_Offset_Idx_Inc,                                                                                                        \
    Buffer_Descriptor_Table_Sel,                                                                                                    \
    SetDatValid)                                                                                                                    \
    TT_OP(                                                                                                                          \
        0xa8,                                                                                                                       \
        ((static_cast<std::uint32_t>(Dst_Row_Idx_Inc) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 16) +                \
         (static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +              \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_ROW_INC(          \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    SetDatValid)                     \
    TT_INSN(TT_OP_UNPACR2_ROW_INC(   \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        SetDatValid))
#define TTI_UNPACR2_ROW_INC(         \
    Dst_Row_Idx_Inc,                 \
    Src_Row_Idx_Inc,                 \
    Dst_Face_Idx_Inc,                \
    Src_Face_Idx_Inc,                \
    Dst_Tile_Offset_Idx_Inc,         \
    Src_Tile_Offset_Idx_Inc,         \
    Buffer_Descriptor_Table_Sel,     \
    SetDatValid)                     \
    TTI_INSN(TT_OP_UNPACR2_ROW_INC(  \
        Dst_Row_Idx_Inc,             \
        Src_Row_Idx_Inc,             \
        Dst_Face_Idx_Inc,            \
        Src_Face_Idx_Inc,            \
        Dst_Tile_Offset_Idx_Inc,     \
        Src_Tile_Offset_Idx_Inc,     \
        Buffer_Descriptor_Table_Sel, \
        SetDatValid))

#define TT_OP_UNPACR2_STRIDE(                                                                                                                          \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                             \
        0x4e,                                                                                                                                          \
        ((static_cast<std::uint32_t>(Src_Reg_Y_Cntr_Incr) << 20) + (static_cast<std::uint32_t>(L1_Tile_Idx_or_Tile_Idx_Inc) << 17) +                   \
         (static_cast<std::uint32_t>(Tile_Idx_Inc) << 16) + (static_cast<std::uint32_t>(Row_Mask_Reg_Sel) << 13) +                                     \
         (static_cast<std::uint32_t>(L1_16datums_Row_Index) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                   \
         (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_STRIDE(                                                                                                                             \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR2_STRIDE(                                                                                                                      \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR2_STRIDE(                                                                                                                            \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR2_STRIDE(                                                                                                                     \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR2_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid)              \
    TT_OP(                                                                                                    \
        0x9b,                                                                                                 \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR2_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR2_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR2_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR2_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid)          \
    TT_OP(                                                                                                            \
        0x9c,                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx_Inc) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR2_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR2_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR2_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR2_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                             \
        0xae,                                                                                                                                          \
        ((static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                         \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                    \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_DEST_FACE(Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_DEST_FACE_INC(                                                                                                 \
    Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                          \
        0xaf,                                                                                                                       \
        ((static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +              \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_FACE_INC(                                                                                                    \
    Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_DEST_FACE_INC(                                                                                             \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_DEST_FACE_INC(                                                                                                   \
    Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_DEST_FACE_INC(                                                                                            \
        Dst_Face_Idx_Inc, Src_Face_Idx_Inc, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_DEST_ROW(                                                                                                                        \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                            \
        0xa7,                                                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Row_Idx) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx) << 16) +                                          \
         (static_cast<std::uint32_t>(Dst_Face_Idx) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx) << 12) +                                        \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) +                   \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_ROW(                                                                                                                           \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_DEST_ROW(                                                                                                                    \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_DEST_ROW(                                                                                                                          \
    Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_DEST_ROW(                                                                                                                   \
        Dst_Row_Idx, Src_Row_Idx, Dst_Face_Idx, Src_Face_Idx, Dst_Tile_Offset_Idx_Inc, Src_Tile_Offset_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_DEST_ROW_INC(                                                                                                  \
    Dst_Row_Idx_Inc,                                                                                                                \
    Src_Row_Idx_Inc,                                                                                                                \
    Dst_Face_Idx_Inc,                                                                                                               \
    Src_Face_Idx_Inc,                                                                                                               \
    Dst_Tile_Offset_Idx_Inc,                                                                                                        \
    Src_Tile_Offset_Idx_Inc,                                                                                                        \
    Buffer_Descriptor_Table_Sel,                                                                                                    \
    SetDatValid)                                                                                                                    \
    TT_OP(                                                                                                                          \
        0x65,                                                                                                                       \
        ((static_cast<std::uint32_t>(Dst_Row_Idx_Inc) << 20) + (static_cast<std::uint32_t>(Src_Row_Idx_Inc) << 16) +                \
         (static_cast<std::uint32_t>(Dst_Face_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Src_Face_Idx_Inc) << 12) +              \
         (static_cast<std::uint32_t>(Dst_Tile_Offset_Idx_Inc) << 10) + (static_cast<std::uint32_t>(Src_Tile_Offset_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_ROW_INC(        \
    Dst_Row_Idx_Inc,                   \
    Src_Row_Idx_Inc,                   \
    Dst_Face_Idx_Inc,                  \
    Src_Face_Idx_Inc,                  \
    Dst_Tile_Offset_Idx_Inc,           \
    Src_Tile_Offset_Idx_Inc,           \
    Buffer_Descriptor_Table_Sel,       \
    SetDatValid)                       \
    TT_INSN(TT_OP_UNPACR_DEST_ROW_INC( \
        Dst_Row_Idx_Inc,               \
        Src_Row_Idx_Inc,               \
        Dst_Face_Idx_Inc,              \
        Src_Face_Idx_Inc,              \
        Dst_Tile_Offset_Idx_Inc,       \
        Src_Tile_Offset_Idx_Inc,       \
        Buffer_Descriptor_Table_Sel,   \
        SetDatValid))
#define TTI_UNPACR_DEST_ROW_INC(        \
    Dst_Row_Idx_Inc,                    \
    Src_Row_Idx_Inc,                    \
    Dst_Face_Idx_Inc,                   \
    Src_Face_Idx_Inc,                   \
    Dst_Tile_Offset_Idx_Inc,            \
    Src_Tile_Offset_Idx_Inc,            \
    Buffer_Descriptor_Table_Sel,        \
    SetDatValid)                        \
    TTI_INSN(TT_OP_UNPACR_DEST_ROW_INC( \
        Dst_Row_Idx_Inc,                \
        Src_Row_Idx_Inc,                \
        Dst_Face_Idx_Inc,               \
        Src_Face_Idx_Inc,               \
        Dst_Tile_Offset_Idx_Inc,        \
        Src_Tile_Offset_Idx_Inc,        \
        Buffer_Descriptor_Table_Sel,    \
        SetDatValid))

#define TT_OP_UNPACR_DEST_STRIDE(                                                                                                                      \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                             \
        0xbd,                                                                                                                                          \
        ((static_cast<std::uint32_t>(Src_Reg_Y_Cntr_Incr) << 20) + (static_cast<std::uint32_t>(L1_Tile_Idx_or_Tile_Idx_Inc) << 17) +                   \
         (static_cast<std::uint32_t>(Tile_Idx_Inc) << 16) + (static_cast<std::uint32_t>(Row_Mask_Reg_Sel) << 13) +                                     \
         (static_cast<std::uint32_t>(L1_16datums_Row_Index) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                   \
         (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_STRIDE(                                                                                                                         \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_DEST_STRIDE(                                                                                                                  \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_DEST_STRIDE(                                                                                                                        \
    Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_DEST_STRIDE(                                                                                                                 \
        Src_Reg_Y_Cntr_Incr, L1_Tile_Idx_or_Tile_Idx_Inc, Tile_Idx_Inc, Row_Mask_Reg_Sel, L1_16datums_Row_Index, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_DEST_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid)          \
    TT_OP(                                                                                                    \
        0xac,                                                                                                 \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_DEST_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_DEST_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_DEST_TILE(Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_DEST_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid)      \
    TT_OP(                                                                                                            \
        0xad,                                                                                                         \
        ((static_cast<std::uint32_t>(Dst_Tile_Idx_Inc) << 15) + (static_cast<std::uint32_t>(Src_Tile_Idx_Inc) << 7) + \
         (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) + (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_DEST_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_DEST_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_DEST_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_DEST_TILE_INC(Dst_Tile_Idx_Inc, Src_Tile_Idx_Inc, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_NOP(Unpacker_Select, Set_Dvalid, Stall_Cntrl, Bank_Clr_Ctrl, Src_ClrVal_Ctrl, Nop_type)                                                   \
    TT_OP(                                                                                                                                                     \
        0x43,                                                                                                                                                  \
        ((static_cast<std::uint32_t>(Unpacker_Select) << 8) + (static_cast<std::uint32_t>(Set_Dvalid) << 7) + (static_cast<std::uint32_t>(Stall_Cntrl) << 5) + \
         (static_cast<std::uint32_t>(Bank_Clr_Ctrl) << 4) + (static_cast<std::uint32_t>(Src_ClrVal_Ctrl) << 2) + (static_cast<std::uint32_t>(Nop_type) << 0)))
#define TT_UNPACR_NOP(Unpacker_Select, Set_Dvalid, Stall_Cntrl, Bank_Clr_Ctrl, Src_ClrVal_Ctrl, Nop_type) \
    TT_INSN(TT_OP_UNPACR_NOP(Unpacker_Select, Set_Dvalid, Stall_Cntrl, Bank_Clr_Ctrl, Src_ClrVal_Ctrl, Nop_type))
#define TTI_UNPACR_NOP(Unpacker_Select, Set_Dvalid, Stall_Cntrl, Bank_Clr_Ctrl, Src_ClrVal_Ctrl, Nop_type) \
    TTI_INSN(TT_OP_UNPACR_NOP(Unpacker_Select, Set_Dvalid, Stall_Cntrl, Bank_Clr_Ctrl, Src_ClrVal_Ctrl, Nop_type))

#define TT_OP_UNPACR_TILE_MISC(Unpack_Type, Row_Bcast_Row_Idx, Tile_Idx_Inc, Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                         \
        0xbf,                                                                                                                                      \
        ((static_cast<std::uint32_t>(Unpack_Type) << 21) + (static_cast<std::uint32_t>(Row_Bcast_Row_Idx) << 15) +                                 \
         (static_cast<std::uint32_t>(Tile_Idx_Inc) << 14) + (static_cast<std::uint32_t>(Dst_Tile_Idx) << 12) +                                     \
         (static_cast<std::uint32_t>(Src_Tile_Idx) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                        \
         (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_TILE_MISC(Unpack_Type, Row_Bcast_Row_Idx, Tile_Idx_Inc, Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_TILE_MISC(Unpack_Type, Row_Bcast_Row_Idx, Tile_Idx_Inc, Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_TILE_MISC(Unpack_Type, Row_Bcast_Row_Idx, Tile_Idx_Inc, Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_TILE_MISC(Unpack_Type, Row_Bcast_Row_Idx, Tile_Idx_Inc, Dst_Tile_Idx, Src_Tile_Idx, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_UNPACR_TILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Unpack_Sel, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_OP(                                                                                                                                   \
        0xbe,                                                                                                                                \
        ((static_cast<std::uint32_t>(Reserved) << 15) + (static_cast<std::uint32_t>(Cntr_Reset_mask) << 13) +                                \
         (static_cast<std::uint32_t>(Dst_Z_Cntr_inc) << 11) + (static_cast<std::uint32_t>(Src_Z_Cntr_inc) << 9) +                            \
         (static_cast<std::uint32_t>(Unpack_Sel) << 7) + (static_cast<std::uint32_t>(Buffer_Descriptor_Table_Sel) << 2) +                    \
         (static_cast<std::uint32_t>(SetDatValid) << 1)))
#define TT_UNPACR_TILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Unpack_Sel, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TT_INSN(TT_OP_UNPACR_TILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Unpack_Sel, Buffer_Descriptor_Table_Sel, SetDatValid))
#define TTI_UNPACR_TILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Unpack_Sel, Buffer_Descriptor_Table_Sel, SetDatValid) \
    TTI_INSN(TT_OP_UNPACR_TILIZE(Reserved, Cntr_Reset_mask, Dst_Z_Cntr_inc, Src_Z_Cntr_inc, Unpack_Sel, Buffer_Descriptor_Table_Sel, SetDatValid))

#define TT_OP_WAIT_FREE(stall_res, num_tiles, buffer_sel) \
    TT_OP(0xab, ((static_cast<std::uint32_t>(stall_res) << 15) + (static_cast<std::uint32_t>(num_tiles) << 5) + (static_cast<std::uint32_t>(buffer_sel) << 0)))
#define TT_WAIT_FREE(stall_res, num_tiles, buffer_sel)     TT_INSN(TT_OP_WAIT_FREE(stall_res, num_tiles, buffer_sel))
#define TTI_WAIT_FREE(stall_res, num_tiles, buffer_sel)    TTI_INSN(TT_OP_WAIT_FREE(stall_res, num_tiles, buffer_sel))

#define TT_OP_WAIT_TILES(stall_res, num_tiles, buffer_sel) \
    TT_OP(0xa9, ((static_cast<std::uint32_t>(stall_res) << 15) + (static_cast<std::uint32_t>(num_tiles) << 5) + (static_cast<std::uint32_t>(buffer_sel) << 0)))
#define TT_WAIT_TILES(stall_res, num_tiles, buffer_sel)    TT_INSN(TT_OP_WAIT_TILES(stall_res, num_tiles, buffer_sel))
#define TTI_WAIT_TILES(stall_res, num_tiles, buffer_sel)   TTI_INSN(TT_OP_WAIT_TILES(stall_res, num_tiles, buffer_sel))

#define TT_OP_WRCFG(GprAddress, wr128b, CfgReg) \
    TT_OP(0xb0, ((static_cast<std::uint32_t>(GprAddress) << 16) + (static_cast<std::uint32_t>(wr128b) << 15) + (static_cast<std::uint32_t>(CfgReg) << 0)))
#define TT_WRCFG(GprAddress, wr128b, CfgReg)               TT_INSN(TT_OP_WRCFG(GprAddress, wr128b, CfgReg))
#define TTI_WRCFG(GprAddress, wr128b, CfgReg)              TTI_INSN(TT_OP_WRCFG(GprAddress, wr128b, CfgReg))

#define TT_OP_ZEROACC(clear_mode, use_32_bit_mode, clear_zero_flags, addr_mode, where)                          \
    TT_OP(                                                                                                      \
        0x10,                                                                                                   \
        ((static_cast<std::uint32_t>(clear_mode) << 19) + (static_cast<std::uint32_t>(use_32_bit_mode) << 18) + \
         (static_cast<std::uint32_t>(clear_zero_flags) << 17) + (static_cast<std::uint32_t>(addr_mode) << 14) + (static_cast<std::uint32_t>(where) << 0)))
#define TT_ZEROACC(clear_mode, use_32_bit_mode, clear_zero_flags, addr_mode, where) \
    TT_INSN(TT_OP_ZEROACC(clear_mode, use_32_bit_mode, clear_zero_flags, addr_mode, where))
#define TTI_ZEROACC(clear_mode, use_32_bit_mode, clear_zero_flags, addr_mode, where) \
    TTI_INSN(TT_OP_ZEROACC(clear_mode, use_32_bit_mode, clear_zero_flags, addr_mode, where))

#define TT_OP_ZEROSRC(packed_fmt, int_fmt, exp_bias, zero_val, write_mode, bank_mask, src_mask)                                                       \
    TT_OP(                                                                                                                                            \
        0x11,                                                                                                                                         \
        ((static_cast<std::uint32_t>(packed_fmt) << 7) + (static_cast<std::uint32_t>(int_fmt) << 6) + (static_cast<std::uint32_t>(exp_bias) << 5) +   \
         (static_cast<std::uint32_t>(zero_val) << 4) + (static_cast<std::uint32_t>(write_mode) << 3) + (static_cast<std::uint32_t>(bank_mask) << 2) + \
         (static_cast<std::uint32_t>(src_mask) << 0)))
#define TT_ZEROSRC(packed_fmt, int_fmt, exp_bias, zero_val, write_mode, bank_mask, src_mask) \
    TT_INSN(TT_OP_ZEROSRC(packed_fmt, int_fmt, exp_bias, zero_val, write_mode, bank_mask, src_mask))
#define TTI_ZEROSRC(packed_fmt, int_fmt, exp_bias, zero_val, write_mode, bank_mask, src_mask) \
    TTI_INSN(TT_OP_ZEROSRC(packed_fmt, int_fmt, exp_bias, zero_val, write_mode, bank_mask, src_mask))
