// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
//
// Standalone inclusion of every sub-header and umbrella + bit-exact constexpr parity (Quasar & Trinity):
// RUN: %{diagnose} %t/standalone-types.cpp
// RUN: %{diagnose} %t/standalone-memory.cpp
// RUN: %{diagnose} %t/standalone-condition.cpp
// RUN: %{diagnose} %t/standalone-arithmetic.cpp
// RUN: %{diagnose} %t/standalone-bits.cpp
// RUN: %{diagnose} %t/standalone-mad.cpp
// RUN: %{diagnose} %t/standalone-convert.cpp
// RUN: %{diagnose} %t/standalone-move.cpp
// RUN: %{diagnose} %t/standalone-config.cpp
// RUN: %{diagnose} %t/standalone-loadmacro.cpp
// RUN: %{diagnose} %t/standalone.cpp
// RUN: %{diagnose} -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar %t/standalone.cpp
//
// One negative case per compile-time check:
// RUN: not %{diagnose} %t/abs-unset-dest.cpp 2>&1 | FileCheck %s --check-prefix=BAD_DEST
// RUN: not %{diagnose} %t/move-forged-dest-capture.cpp 2>&1 | FileCheck %s --check-prefix=BAD_DEST
// RUN: not %{diagnose} %t/load-constant-dest.cpp 2>&1 | FileCheck %s --check-prefix=BAD_DEST
// RUN: not %{diagnose} %t/loadmacro-unset-dest.cpp 2>&1 | FileCheck %s --check-prefix=BAD_DEST
// RUN: not %{diagnose} %t/shift2-rotate-unset-dest.cpp 2>&1 | FileCheck %s --check-prefix=BAD_DEST
// RUN: not %{diagnose} %t/abs-unset-source.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SOURCE
// RUN: not %{diagnose} %t/setcc-unset-source.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SOURCE
// RUN: not %{diagnose} %t/muladd-unset-c.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SOURCE
// RUN: not %{diagnose} %t/shift-register-unset-source.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SOURCE
// RUN: not %{diagnose} %t/swap-constant-source.cpp 2>&1 | FileCheck %s --check-prefix=WRITABLE_SOURCE
// RUN: not %{diagnose} %t/setcc-invert-source.cpp 2>&1 | FileCheck %s --check-prefix=UNUSED_SOURCE
// RUN: not %{diagnose} %t/shift-immediate-source.cpp 2>&1 | FileCheck %s --check-prefix=UNUSED_SOURCE
// RUN: not %{diagnose} %t/shift2-local-source.cpp 2>&1 | FileCheck %s --check-prefix=UNUSED_SOURCE
// RUN: not %{diagnose} %t/abs-unset-format.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FORMAT
// RUN: not %{diagnose} %t/swap-min-unset-format.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FORMAT
// RUN: not %{diagnose} %t/compare-unset-format.cpp 2>&1 | FileCheck %s --check-prefix=BAD_FORMAT
// RUN: not %{diagnose} %t/load-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/store-forged-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/loadmacro-unset-mod.cpp 2>&1 | FileCheck %s --check-prefix=BAD_MOD
// RUN: not %{diagnose} %t/iadd-imm-high.cpp 2>&1 | FileCheck %s --check-prefix=IMM12
// RUN: not %{diagnose} %t/shift-imm-low.cpp 2>&1 | FileCheck %s --check-prefix=IMM12
// RUN: not %{diagnose} %t/shift2-imm-high.cpp 2>&1 | FileCheck %s --check-prefix=IMM12
// RUN: not %{diagnose} %t/iadd-add-imm.cpp 2>&1 | FileCheck %s --check-prefix=UNUSED_IMM
// RUN: not %{diagnose} %t/shift-register-imm.cpp 2>&1 | FileCheck %s --check-prefix=UNUSED_IMM
// RUN: not %{diagnose} %t/shift2-register-imm.cpp 2>&1 | FileCheck %s --check-prefix=UNUSED_IMM
// RUN: not %{diagnose} %t/load-reserved-format.cpp 2>&1 | FileCheck %s --check-prefix=MEM_FORMAT
// RUN: not %{diagnose} %t/store-forged-format.cpp 2>&1 | FileCheck %s --check-prefix=MEM_FORMAT
// RUN: not %{diagnose} %t/load-forged-file.cpp 2>&1 | FileCheck %s --check-prefix=MEM_FILE
// RUN: not %{diagnose} %t/store-forged-columns.cpp 2>&1 | FileCheck %s --check-prefix=MEM_COLUMNS
// RUN: not %{diagnose} %t/load-row-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=ROW_ALIGN
// RUN: not %{diagnose} %t/loadmacro-row-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=ROW_ALIGN
// RUN: not %{diagnose} %t/load-dest-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/store-dest32-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/store-hi16-dest-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/store-lo16-srcs-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/load-srcs-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/store-srcs32-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/loadmacro-row-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROW_OOB
// RUN: not %{diagnose} %t/store-unset-source.cpp 2>&1 | FileCheck %s --check-prefix=STORE_SOURCE
// RUN: not %{diagnose} %t/store-capture-source.cpp 2>&1 | FileCheck %s --check-prefix=STORE_SOURCE
// RUN: not %{diagnose} %t/loadi-unset-format.cpp 2>&1 | FileCheck %s --check-prefix=LOADI_FORMAT
// RUN: not %{diagnose} %t/loadi-forged-format.cpp 2>&1 | FileCheck %s --check-prefix=LOADI_FORMAT
// RUN: not %{diagnose} %t/loadi-value-wide.cpp 2>&1 | FileCheck %s --check-prefix=LOADI_VALUE
// RUN: not %{diagnose} %t/loadi-fp16a-inf.cpp 2>&1 | FileCheck %s --check-prefix=LOADI_FP16A
// RUN: not %{diagnose} %t/loadi-fp16a-nan.cpp 2>&1 | FileCheck %s --check-prefix=LOADI_FP16A
// RUN: not %{diagnose} %t/loadi-runtime-both.cpp 2>&1 | FileCheck %s --check-prefix=LOADI_ARGUMENT
// RUN: not %{diagnose} %t/nop-no-flags.cpp 2>&1 | FileCheck %s --check-prefix=NOP_FLAGS
// RUN: not %{diagnose} %t/encc-unset.cpp 2>&1 | FileCheck %s --check-prefix=ENCC_ENABLE
// RUN: not %{diagnose} %t/encc-forged-result.cpp 2>&1 | FileCheck %s --check-prefix=ENCC_RESULT
// RUN: not %{diagnose} %t/setcc-unset.cpp 2>&1 | FileCheck %s --check-prefix=SETCC_CONDITION
// RUN: not %{diagnose} %t/setcc-reserved.cpp 2>&1 | FileCheck %s --check-prefix=SETCC_CONDITION
// RUN: not %{diagnose} %t/setcc-value-unused.cpp 2>&1 | FileCheck %s --check-prefix=SETCC_VALUE
// RUN: not %{diagnose} %t/pushc-forged.cpp 2>&1 | FileCheck %s --check-prefix=PUSHC_MODE
// RUN: not %{diagnose} %t/popc-forged.cpp 2>&1 | FileCheck %s --check-prefix=POPC_MODE
// RUN: not %{diagnose} %t/iadd-unset.cpp 2>&1 | FileCheck %s --check-prefix=IADD_OP
// RUN: not %{diagnose} %t/iadd-sub-immediate.cpp 2>&1 | FileCheck %s --check-prefix=IADD_OP
// RUN: not %{diagnose} %t/iadd-forged-cc.cpp 2>&1 | FileCheck %s --check-prefix=IADD_CC
// RUN: not %{diagnose} %t/shift-unset.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT_OP
// RUN: not %{diagnose} %t/shift-forged-fill.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT_FILL
// RUN: not %{diagnose} %t/compare-unset.cpp 2>&1 | FileCheck %s --check-prefix=CMP_OP
// RUN: not %{diagnose} %t/compare-forged-stack.cpp 2>&1 | FileCheck %s --check-prefix=CMP_STACK
// RUN: not %{diagnose} %t/compare-unset-lhs.cpp 2>&1 | FileCheck %s --check-prefix=CMP_LHS
// RUN: not %{diagnose} %t/compare-unset-rhs.cpp 2>&1 | FileCheck %s --check-prefix=CMP_RHS
// RUN: not %{diagnose} %t/compare-no-effect.cpp 2>&1 | FileCheck %s --check-prefix=CMP_NOOP
// RUN: not %{diagnose} %t/swap-unset.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_MODE
// RUN: not %{diagnose} %t/swap-reserved.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_MODE
// RUN: not %{diagnose} %t/swap-unconditional-format.cpp 2>&1 | FileCheck %s --check-prefix=SWAP_FORMAT
// RUN: not %{diagnose} %t/nonlinear-unset.cpp 2>&1 | FileCheck %s --check-prefix=NONLINEAR_FN
// RUN: not %{diagnose} %t/nonlinear-reserved.cpp 2>&1 | FileCheck %s --check-prefix=NONLINEAR_FN
// RUN: not %{diagnose} %t/bitwise-unset.cpp 2>&1 | FileCheck %s --check-prefix=BITWISE_OP
// RUN: not %{diagnose} %t/lz-forged-cc.cpp 2>&1 | FileCheck %s --check-prefix=LZ_CC
// RUN: not %{diagnose} %t/exexp-forged-form.cpp 2>&1 | FileCheck %s --check-prefix=EXEXP_FORM
// RUN: not %{diagnose} %t/exexp-forged-cc.cpp 2>&1 | FileCheck %s --check-prefix=EXEXP_CC
// RUN: not %{diagnose} %t/setexp-unset.cpp 2>&1 | FileCheck %s --check-prefix=SETEXP_FROM
// RUN: not %{diagnose} %t/setexp-imm-oob.cpp 2>&1 | FileCheck %s --check-prefix=SETEXP_RANGE
// RUN: not %{diagnose} %t/setexp-imm-unused.cpp 2>&1 | FileCheck %s --check-prefix=SETEXP_UNUSED
// RUN: not %{diagnose} %t/setman-unset.cpp 2>&1 | FileCheck %s --check-prefix=SETMAN_FROM
// RUN: not %{diagnose} %t/setman-imm-oob.cpp 2>&1 | FileCheck %s --check-prefix=SETMAN_RANGE
// RUN: not %{diagnose} %t/setman-imm-unused.cpp 2>&1 | FileCheck %s --check-prefix=SETMAN_UNUSED
// RUN: not %{diagnose} %t/setsgn-unset.cpp 2>&1 | FileCheck %s --check-prefix=SETSGN_FROM
// RUN: not %{diagnose} %t/setsgn-negative-unused.cpp 2>&1 | FileCheck %s --check-prefix=SETSGN_UNUSED
// RUN: not %{diagnose} %t/divp2-unset.cpp 2>&1 | FileCheck %s --check-prefix=DIVP2_MODE
// RUN: not %{diagnose} %t/divp2-set-negative.cpp 2>&1 | FileCheck %s --check-prefix=DIVP2_SET
// RUN: not %{diagnose} %t/divp2-set-high.cpp 2>&1 | FileCheck %s --check-prefix=DIVP2_SET
// RUN: not %{diagnose} %t/divp2-add-low.cpp 2>&1 | FileCheck %s --check-prefix=DIVP2_ADD
// RUN: not %{diagnose} %t/divp2-add-high.cpp 2>&1 | FileCheck %s --check-prefix=DIVP2_ADD
// RUN: not %{diagnose} %t/muladd-indirect-dest-set.cpp 2>&1 | FileCheck %s --check-prefix=INDIRECT_DEST
// RUN: not %{diagnose} %t/lut-indirect-dest-set.cpp 2>&1 | FileCheck %s --check-prefix=INDIRECT_DEST
// RUN: not %{diagnose} %t/lutfp32-three-entry-dest-set.cpp 2>&1 | FileCheck %s --check-prefix=INDIRECT_DEST
// RUN: not %{diagnose} %t/addi-indirect-both-dest-set.cpp 2>&1 | FileCheck %s --check-prefix=INDIRECT_DEST
// RUN: not %{diagnose} %t/mul-indirect-lhs-set.cpp 2>&1 | FileCheck %s --check-prefix=INDIRECT_SOURCE
// RUN: not %{diagnose} %t/mul24-indirect-a-set.cpp 2>&1 | FileCheck %s --check-prefix=INDIRECT_SOURCE
// RUN: not %{diagnose} %t/muli-value-wide.cpp 2>&1 | FileCheck %s --check-prefix=FP16B_IMM
// RUN: not %{diagnose} %t/mul24-forged-half.cpp 2>&1 | FileCheck %s --check-prefix=MUL24_HALF
// RUN: not %{diagnose} %t/lutfp32-unset.cpp 2>&1 | FileCheck %s --check-prefix=LUT_TABLE
// RUN: not %{diagnose} %t/lutfp32-reserved.cpp 2>&1 | FileCheck %s --check-prefix=LUT_TABLE
// RUN: not %{diagnose} %t/cast-unset.cpp 2>&1 | FileCheck %s --check-prefix=CAST_MODE
// RUN: not %{diagnose} %t/cast-reserved.cpp 2>&1 | FileCheck %s --check-prefix=CAST_MODE
// RUN: not %{diagnose} %t/round-unset-target.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_TARGET
// RUN: not %{diagnose} %t/round-unset-rounding.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_ROUNDING
// RUN: not %{diagnose} %t/round-reserved-rounding.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_ROUNDING
// RUN: not %{diagnose} %t/round-fp-descale.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_FP_DESCALE
// RUN: not %{diagnose} %t/round-fp-descale-source.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_FP_DESCALE
// RUN: not %{diagnose} %t/round-descale-oob.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_DESCALE_RANGE
// RUN: not %{diagnose} %t/round-descale-both.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_DESCALE_BOTH
// RUN: not %{diagnose} %t/round-forged-descale-source.cpp 2>&1 | FileCheck %s --check-prefix=ROUND_DESCALE_SOURCE
// RUN: not %{diagnose} %t/move-forged-mode.cpp 2>&1 | FileCheck %s --check-prefix=MOVE_MODE
// RUN: not %{diagnose} %t/status-unset.cpp 2>&1 | FileCheck %s --check-prefix=STATUS_SOURCE
// RUN: not %{diagnose} %t/status-reserved.cpp 2>&1 | FileCheck %s --check-prefix=STATUS_SOURCE
// RUN: not %{diagnose} %t/shift2-unset.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT2_MODE
// RUN: not %{diagnose} %t/shift2-isa41-broadcast.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT2_MODE
// RUN: not %{diagnose} %t/shift2-local-dest.cpp 2>&1 | FileCheck %s --check-prefix=SHIFT2_DEST
// RUN: not %{diagnose} %t/config-unset-target.cpp 2>&1 | FileCheck %s --check-prefix=CFG_TARGET
// RUN: not %{diagnose} %t/config-unset-source.cpp 2>&1 | FileCheck %s --check-prefix=CFG_SOURCE
// RUN: not %{diagnose} %t/config-forged-operation.cpp 2>&1 | FileCheck %s --check-prefix=CFG_OPERATION
// RUN: not %{diagnose} %t/config-mask-zero.cpp 2>&1 | FileCheck %s --check-prefix=CFG_MASK
// RUN: not %{diagnose} %t/config-mask-wide.cpp 2>&1 | FileCheck %s --check-prefix=CFG_MASK
// RUN: not %{diagnose} %t/config-or-constant.cpp 2>&1 | FileCheck %s --check-prefix=CFG_RMW
// RUN: not %{diagnose} %t/config-immediate-sequence.cpp 2>&1 | FileCheck %s --check-prefix=CFG_IMMEDIATE
// RUN: not %{diagnose} %t/config-immediate-constant.cpp 2>&1 | FileCheck %s --check-prefix=CFG_IMMEDIATE
// RUN: not %{diagnose} %t/config-value-wide.cpp 2>&1 | FileCheck %s --check-prefix=CFG_VALUE_RANGE
// RUN: not %{diagnose} %t/config-mask-immediate.cpp 2>&1 | FileCheck %s --check-prefix=CFG_MASK_IMMEDIATE
// RUN: not %{diagnose} %t/config-value-unused.cpp 2>&1 | FileCheck %s --check-prefix=CFG_VALUE_UNUSED
// RUN: not %{diagnose} %t/config-default-control.cpp 2>&1 | FileCheck %s --check-prefix=CFG_DEFAULT
// RUN: not %{diagnose} %t/config-default-constant1.cpp 2>&1 | FileCheck %s --check-prefix=CFG_DEFAULT
// RUN: not %{diagnose} %t/control-row-mask-wide.cpp 2>&1 | FileCheck %s --check-prefix=CTRL_ROWS
// RUN: not %{diagnose} %t/control-index-loading-alone.cpp 2>&1 | FileCheck %s --check-prefix=CTRL_INDEX
// RUN: not %{diagnose} %t/macro-control-reserved-format.cpp 2>&1 | FileCheck %s --check-prefix=MCTRL_FORMAT
// RUN: not %{diagnose} %t/macro-control-inherit-wide.cpp 2>&1 | FileCheck %s --check-prefix=MCTRL_INHERIT
// RUN: not %{diagnose} %t/loadmacro-unset-sequence.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_INDEX
// RUN: not %{diagnose} %t/loadmacro-sequence-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_INDEX
// RUN: not %{diagnose} %t/program-sequence-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_INDEX
// RUN: not %{diagnose} %t/sequence-simple-default-store.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_SLOT
// RUN: not %{diagnose} %t/sequence-mad-reserved.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_SLOT
// RUN: not %{diagnose} %t/sequence-round-delay-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_DELAY
// RUN: not %{diagnose} %t/sequence-store-delay-oob.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_DELAY
// RUN: not %{diagnose} %t/sequence-empty-slot-delay.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_EMPTY_SLOT
// RUN: not %{diagnose} %t/sequence-empty-slot-staging.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_EMPTY_SLOT
// RUN: not %{diagnose} %t/sequence-no-store.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_NO_STORE
// RUN: not %{diagnose} %t/sequence-nop-store.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_NO_STORE
// RUN: not %{diagnose} %t/sequence-default-store-offset.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_ADD_ADDRESS
// RUN: not %{diagnose} %t/sequence-mad-in-simple.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_UNIT
// RUN: not %{diagnose} %t/sequence-simple-in-round.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_UNIT
// RUN: not %{diagnose} %t/sequence-mad-in-store.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_UNIT
// RUN: not %{diagnose} %t/sequence-nop-register.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_UNIT
// RUN: not %{diagnose} %t/sequence-swap-staging.cpp 2>&1 | FileCheck %s --check-prefix=SEQ_SWAP_STAGING
// RUN: not %{diagnose} %t/capture-fixed-register.cpp 2>&1 | FileCheck %s --check-prefix=MACRO_REGISTER
// RUN: not %{diagnose} %t/program-fixed-register.cpp 2>&1 | FileCheck %s --check-prefix=MACRO_REGISTER
// RUN: not %{diagnose} %t/capture-store.cpp 2>&1 | FileCheck %s --check-prefix=CAPTURE_STORE
// RUN: not %{diagnose} %t/capture-load.cpp 2>&1 | FileCheck %s --check-prefix=CAPTURE_CLASS
// RUN: not %{diagnose} %t/capture-config.cpp 2>&1 | FileCheck %s --check-prefix=CAPTURE_CLASS
// RUN: not %{diagnose} %t/capture-nop.cpp 2>&1 | FileCheck %s --check-prefix=CAPTURE_CLASS
// RUN: not %{diagnose} %t/capture-lut.cpp 2>&1 | FileCheck %s --check-prefix=CAPTURE_LUT
// RUN: not %{diagnose} %t/program-loadmacro.cpp 2>&1 | FileCheck %s --check-prefix=PROGRAM_CLASS
//
// Runtime-argument checks trap under constant evaluation:
// RUN: not %{diagnose} %t/loadi-runtime-value-wide.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/loadi-runtime-fp16a-inf.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
//
// Multi-invalid-field, sequence, direct-issuer and dynamic-argument rejection:
// RUN: not %{diagnose} %t/multi-invalid-load.cpp > %t/multi-invalid-load.err 2>&1
// RUN: FileCheck %s --check-prefix=MULTI_LOAD < %t/multi-invalid-load.err
// RUN: FileCheck %s --check-prefix=MULTI_LOAD_NOT < %t/multi-invalid-load.err
// RUN: not %{diagnose} %t/sequence-invalid-desc.cpp 2>&1 | FileCheck %s --check-prefix=NOP_FLAGS
// RUN: not %{diagnose} %t/direct-issuer-invalid.cpp 2>&1 | FileCheck %s --check-prefix=BAD_DEST
// RUN: not %{diagnose} %t/dynamic-nttp.cpp 2>&1 | FileCheck %s --check-prefix=DYNAMIC
// RUN: not %{diagnose} %t/runtime-calls.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME_CALL
//
// BAD_DEST: error: static assertion failed: SFPU destination must be an LReg in [L0, L7]; set it explicitly
// BAD_SOURCE: error: static assertion failed: SFPU source must be an LReg or Constant; set it explicitly
// WRITABLE_SOURCE: error: static assertion failed: SFPU operand written by this instruction must be an LReg in [L0, L7]; set it explicitly
// UNUSED_SOURCE: error: static assertion failed: SFPU source is not used by this mode; leave it unset
// BAD_FORMAT: error: static assertion failed: SFPU format must be Int32 or Fp32; set it explicitly
// BAD_MOD: error: static assertion failed: SFPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]
// IMM12: error: static assertion failed: SFPU signed immediate must be in [-2048, 2047]
// UNUSED_IMM: error: static assertion failed: SFPU immediate is not used by this mode; leave it 0
// MEM_FORMAT: error: static assertion failed: SFPU memory format must be a MemoryFormat enumerator (0xC and 0xD are reserved)
// MEM_FILE: error: static assertion failed: SFPU register file must be Dest or SrcS
// MEM_COLUMNS: error: static assertion failed: SFPU columns must be Even or Odd
// ROW_ALIGN: error: static assertion failed: SFPU row_offset must be a multiple of 4 rows
// ROW_OOB: error: static assertion failed: SFPU row_offset exceeds the register file: Dest [0, 1020] (16-bit) or [0, 508] (32-bit), SrcS [0, 20] (16-bit) or [0, 8] (32-bit)
// STORE_SOURCE: error: static assertion failed: SFPU Store source must be an LReg or a Constant below Programmable3: indices 12..15 are captured as a LOADMACRO instruction; set it explicitly
// LOADI_FORMAT: error: static assertion failed: SFPU LoadImmediate format must be Fp16b, Fp16a, Uint16, Int16, Hi16Only, or Lo16Only; set it explicitly
// LOADI_VALUE: error: static assertion failed: SFPU LoadImmediate value must fit in 16 bits
// LOADI_FP16A: error: static assertion failed: SFPU LoadImmediate cannot load an Fp16a infinity or NaN on Quasar A0; use Fp16b
// LOADI_ARGUMENT: error: static assertion failed: SFPU LoadImmediate value is given as the function argument; leave the descriptor's value 0
// NOP_FLAGS: error: static assertion failed: SFPU Nop must set at least one done flag; use hal::nop::vector() for a pure bubble
// ENCC_ENABLE: error: static assertion failed: SFPU EnableCc enable must be Keep, Toggle, Disable, or Enable; set it explicitly
// ENCC_RESULT: error: static assertion failed: SFPU EnableCc result must be Clear or Set
// SETCC_CONDITION: error: static assertion failed: SFPU SetCc condition must be Negative, Immediate, NonZero, NonNegative, Zero, or Invert; set it explicitly
// SETCC_VALUE: error: static assertion failed: SFPU SetCc value is only used by CcCondition::Immediate
// PUSHC_MODE: error: static assertion failed: SFPU PushCc mode must be a CcPushMode enumerator
// POPC_MODE: error: static assertion failed: SFPU PopCc mode must be a CcPopMode enumerator
// IADD_OP: error: static assertion failed: SFPU IntAdd operation must be Add, AddImmediate, or Subtract; set it explicitly
// IADD_CC: error: static assertion failed: SFPU IntAdd cc must be SetIfNegative, None, or SetIfNonNegative
// SHIFT_OP: error: static assertion failed: SFPU Shift operation must be ByRegister, ByImmediate, or SourceByImmediate; set it explicitly
// SHIFT_FILL: error: static assertion failed: SFPU Shift fill must be Logical or Arithmetic
// CMP_OP: error: static assertion failed: SFPU Compare comparison must be LessEqual or Greater; set it explicitly
// CMP_STACK: error: static assertion failed: SFPU Compare stack must be None, And, or Or
// CMP_LHS: error: static assertion failed: SFPU Compare lhs must be an LReg in [L0, L7]; set it explicitly
// CMP_RHS: error: static assertion failed: SFPU Compare rhs must be an LReg or Constant; set it explicitly
// CMP_NOOP: error: static assertion failed: SFPU Compare has no effect; enable set_cc, stack, or write_mask
// SWAP_MODE: error: static assertion failed: SFPU Swap mode must be a SwapMode enumerator; set it explicitly
// SWAP_FORMAT: error: static assertion failed: SFPU Swap format is not used by SwapMode::Unconditional; leave it unset
// NONLINEAR_FN: error: static assertion failed: SFPU Nonlinear function must be Reciprocal, ReciprocalIfNegative, Relu, Sqrt, Exp, or Tanh; set it explicitly
// BITWISE_OP: error: static assertion failed: SFPU Bitwise operation must be And, Or, Xor, or Not; set it explicitly
// LZ_CC: error: static assertion failed: SFPU CountLeadingZeros cc must be None, SetIfNonZero, or SetIfZero
// EXEXP_FORM: error: static assertion failed: SFPU ExtractExponent form must be Unbiased or Biased
// EXEXP_CC: error: static assertion failed: SFPU ExtractExponent cc must be None, SetIfNegative, or SetIfNonNegative
// SETEXP_FROM: error: static assertion failed: SFPU SetExponent from must be DestLow8, Immediate, or DestExponent; set it explicitly
// SETEXP_RANGE: error: static assertion failed: SFPU SetExponent immediate must be in [0, 255]
// SETEXP_UNUSED: error: static assertion failed: SFPU SetExponent immediate is only used by ExponentSource::Immediate; leave it 0
// SETMAN_FROM: error: static assertion failed: SFPU SetMantissa from must be DestMantissa or Immediate; set it explicitly
// SETMAN_RANGE: error: static assertion failed: SFPU SetMantissa immediate must fit in 12 bits
// SETMAN_UNUSED: error: static assertion failed: SFPU SetMantissa immediate is only used by MantissaSource::Immediate; leave it 0
// SETSGN_FROM: error: static assertion failed: SFPU SetSign from must be DestSign or Immediate; set it explicitly
// SETSGN_UNUSED: error: static assertion failed: SFPU SetSign negative is only used by SignSource::Immediate
// DIVP2_MODE: error: static assertion failed: SFPU ScaleExponent mode must be Set or Add; set it explicitly
// DIVP2_SET: error: static assertion failed: SFPU ScaleExponent Set immediate must be in [0, 255]
// DIVP2_ADD: error: static assertion failed: SFPU ScaleExponent Add immediate must be in [-256, 255]
// INDIRECT_DEST: error: static assertion failed: SFPU dest is not used when the destination is indirect through LREG7; leave it unset
// INDIRECT_SOURCE: error: static assertion failed: SFPU operand is not used when it is indirect through LREG7; leave it unset
// FP16B_IMM: error: static assertion failed: SFPU FP16_B immediate value must fit in 16 bits
// MUL24_HALF: error: static assertion failed: SFPU Mul24 half must be Low or High
// LUT_TABLE: error: static assertion failed: SFPU LutFp32 table must be Fp32, Fp16SixEntryMode1, Fp16SixEntryMode2, or Fp16ThreeEntry; set it explicitly
// CAST_MODE: error: static assertion failed: SFPU Cast mode must be a CastMode enumerator; set it explicitly
// ROUND_TARGET: error: static assertion failed: SFPU Round target must be a RoundTarget enumerator; set it explicitly
// ROUND_ROUNDING: error: static assertion failed: SFPU Round rounding must be NearestEven, Stochastic, or TowardZero; set it explicitly
// ROUND_FP_DESCALE: error: static assertion failed: SFPU Round descale applies only to Smag32 inputs; leave descale 0 and descale_source unset
// ROUND_DESCALE_RANGE: error: static assertion failed: SFPU Round descale must be in [0, 31]
// ROUND_DESCALE_BOTH: error: static assertion failed: SFPU Round takes either descale or descale_source, not both
// ROUND_DESCALE_SOURCE: error: static assertion failed: SFPU Round descale_source must be an LReg or Constant
// MOVE_MODE: error: static assertion failed: SFPU Move mode must be Copy, Negate, or CopyAllLanes
// STATUS_SOURCE: error: static assertion failed: SFPU ReadStatus source must be a StatusRegister enumerator; set it explicitly
// SHIFT2_MODE: error: static assertion failed: SFPU Shift2 mode must be a Shift2Mode enumerator; set it explicitly
// SHIFT2_DEST: error: static assertion failed: SFPU Shift2 local shifts always move L0..L3; leave dest unset
// CFG_TARGET: error: static assertion failed: SFPU Config target must be a ConfigRegister enumerator; set it explicitly
// CFG_SOURCE: error: static assertion failed: SFPU Config source must be LReg0, Immediate, or Default; set it explicitly
// CFG_OPERATION: error: static assertion failed: SFPU Config operation must be Assign, Or, And, or Xor
// CFG_MASK: error: static assertion failed: SFPU Config column_mask must be a non-zero 16-bit column mask
// CFG_RMW: error: static assertion failed: SFPU Config Or, And and Xor apply only to MacroControl and Control; use Assign
// CFG_IMMEDIATE: error: static assertion failed: SFPU Config Immediate source applies only to MacroControl and Control; load LREG0 and use ConfigSource::LReg0
// CFG_VALUE_RANGE: error: static assertion failed: SFPU Config immediate value must fit in 16 bits
// CFG_MASK_IMMEDIATE: error: static assertion failed: SFPU Config column_mask shares the immediate field; it cannot be combined with an Immediate source
// CFG_VALUE_UNUSED: error: static assertion failed: SFPU Config value is only used by ConfigSource::Immediate; leave it 0
// CFG_DEFAULT: error: static assertion failed: SFPU Config Default source applies only to ProgrammableConstant2..5
// CTRL_ROWS: error: static assertion failed: SFPU ControlRegister row_disable must be a 4-bit row mask
// CTRL_INDEX: error: static assertion failed: SFPU ControlRegister index_loading requires index_tracking
// MCTRL_FORMAT: error: static assertion failed: SFPU MacroControlRegister default_store_format must be a MemoryFormat enumerator
// MCTRL_INHERIT: error: static assertion failed: SFPU MacroControlRegister store_inherits_format must be a 4-bit sequence mask
// SEQ_INDEX: error: static assertion failed: SFPU macro sequence must be in [0, 3]; set it explicitly
// SEQ_SLOT: error: static assertion failed: SFPU MacroSequence simple, mad and round instruction must be None, Nop, or Register4..7
// SEQ_DELAY: error: static assertion failed: SFPU MacroSequence delay must be in [0, 7]
// SEQ_EMPTY_SLOT: error: static assertion failed: SFPU MacroSequence slot without an instruction must be left default
// SEQ_NO_STORE: error: static assertion failed: SFPU MacroSequence must store on Quasar A0; set store.instruction to DefaultStore or Register4..7
// SEQ_ADD_ADDRESS: error: static assertion failed: SFPU MacroSequence add_address needs a programmed store instruction; DefaultStore has no address
// SEQ_UNIT: error: static assertion failed: SFPU MacroSequence slot selects an instruction of another unit: Simple, Mad, Round and Store slots each replay only their own instruction class
// SEQ_SWAP_STAGING: error: static assertion failed: SFPU Swap ignores to_staging in a LOADMACRO sequence on Quasar A0
// MACRO_REGISTER: error: static assertion failed: SFPU macro instruction register must be Register4, Register5, Register6, or Register7
// CAPTURE_STORE: error: static assertion failed: SFPU capture of a Store hangs instruction issue on Quasar A0; use program_instruction
// CAPTURE_CLASS: error: static assertion failed: SFPU capture takes a Simple-, MAD- or Round-unit SFPU instruction
// CAPTURE_LUT: error: static assertion failed: SFPU capture cannot mark a Lut, which has no destination field; use program_instruction
// PROGRAM_CLASS: error: static assertion failed: SFPU program_instruction takes a Simple-, MAD-, Round- or Store-unit SFPU instruction
// TRAP: error: {{.*}}__builtin_trap(){{.*}} is not a constant expression
//
// MULTI_LOAD-DAG: error: static assertion failed: SFPU destination must be an LReg in [L0, L7]; set it explicitly
// MULTI_LOAD-DAG: error: static assertion failed: SFPU memory format must be a MemoryFormat enumerator (0xC and 0xD are reserved)
// MULTI_LOAD-DAG: error: static assertion failed: SFPU columns must be Even or Odd
// MULTI_LOAD-DAG: error: static assertion failed: SFPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]
// MULTI_LOAD-DAG: error: static assertion failed: SFPU row_offset must be a multiple of 4 rows
// MULTI_LOAD_NOT-NOT: exceeds the register file
// MULTI_LOAD_NOT-NOT: __builtin_trap
//
// DYNAMIC: error: {{.*}}'dest' is not a constant expression
// DYNAMIC: error: {{.*}}'amount' is not a constant expression
// DYNAMIC: error: {{.*}}'mode' is not a constant expression
//
// RUNTIME_CALL: error: no matching function for call to 'move<
// RUNTIME_CALL: error: no matching function for call to 'load<
// RUNTIME_CALL: error: no matching function for call to 'store<
// RUNTIME_CALL: error: no matching function for call to 'load_macro<
// RUNTIME_CALL: error: no matching function for call to 'config<
// clang-format on

//--- common.h
#include <cstdint>

#include "hal/nop.h"
#include "hal/sfpu.h"
namespace sfpu = hal::sfpu;
using sfpu::LReg;
constexpr hal::rwc::AddrModId M {0};
constexpr sfpu::MacroStoreSlot STORE {.instruction = sfpu::MacroInstruction::DefaultStore};
constexpr auto ADD  = sfpu::operation::add<sfpu::Add {.dest = LReg::L0, .lhs = LReg::L1, .rhs = LReg::L2}>();
constexpr auto SWAP = sfpu::operation::swap<sfpu::Swap {.mode = sfpu::SwapMode::Unconditional, .dest = LReg::L0, .source = LReg::L1}>();
constexpr auto NOP  = hal::nop::operation::vector();

//--- standalone-types.cpp
#include "hal/sfpu/types.h"

static_assert(hal::sfpu::SFPU_ROWS == 4u);
static_assert(hal::sfpu::ROW_GRANULARITY == 4u);
static_assert(hal::sfpu::DEST_ROW_MAX == 1020u);
static_assert(hal::sfpu::DEST_ROW_MAX_32B == 508u);
static_assert(hal::sfpu::SRCS_ROW_MAX == 20u);
static_assert(hal::sfpu::SRCS_ROW_MAX_32B == 8u);
static_assert(hal::sfpu::Source {hal::sfpu::LReg::L7}.index == 7u);
static_assert(hal::sfpu::Source {hal::sfpu::Constant::LaneId}.index == 15u);

//--- standalone-memory.cpp
#include "hal/sfpu/memory.h"

static_assert(
    hal::sfpu::operation::load<hal::sfpu::Load {.dest = hal::sfpu::LReg::L1, .address_modifier = hal::rwc::AddrModId {2}}>() ==
    TT_OP_SFPLOAD(1u, 0u, 2u, 0u, 0u));

//--- standalone-condition.cpp
#include "hal/sfpu/condition.h"

static_assert(hal::sfpu::operation::complement_cc() == TT_OP_SFPCOMPC);

//--- standalone-arithmetic.cpp
#include "hal/sfpu/arithmetic.h"

static_assert(
    hal::sfpu::operation::abs<hal::sfpu::Abs {.dest = hal::sfpu::LReg::L1, .source = hal::sfpu::LReg::L2, .format = hal::sfpu::NumberFormat::Fp32}>() ==
    TT_OP_SFPABS(2u, 1u, 1u));

//--- standalone-bits.cpp
#include "hal/sfpu/bits.h"

static_assert(
    hal::sfpu::operation::bitwise<hal::sfpu::Bitwise {
        .operation = hal::sfpu::BitwiseOperation::Not, .dest = hal::sfpu::LReg::L1, .source = hal::sfpu::LReg::L2}>() == TT_OP_SFPNOT(2u, 1u));

//--- standalone-mad.cpp
#include "hal/sfpu/mad.h"

static_assert(
    hal::sfpu::operation::mul_add<hal::sfpu::MulAdd {
        .dest = hal::sfpu::LReg::L0, .a = hal::sfpu::LReg::L1, .b = hal::sfpu::LReg::L2, .c = hal::sfpu::LReg::L3}>() == TT_OP_SFPMAD(1u, 2u, 3u, 0u, 0u));

//--- standalone-convert.cpp
#include "hal/sfpu/convert.h"

static_assert(
    hal::sfpu::operation::cast<hal::sfpu::Cast {
        .mode = hal::sfpu::CastMode::Fp32ToSmag32Nearest, .dest = hal::sfpu::LReg::L1, .source = hal::sfpu::LReg::L2}>() == TT_OP_SFPCAST(2u, 1u, 4u));

//--- standalone-move.cpp
#include "hal/sfpu/move.h"

static_assert(hal::sfpu::operation::transpose() == TT_OP_SFPTRANSP);

//--- standalone-config.cpp
#include "hal/sfpu/config.h"

static_assert(
    hal::sfpu::operation::config<hal::sfpu::Config {.target = hal::sfpu::ConfigRegister::Control, .source = hal::sfpu::ConfigSource::Immediate}>() ==
    TT_OP_SFPCONFIG(0u, 15u, 1u));

//--- standalone-loadmacro.cpp
#include "hal/sfpu/loadmacro.h"

static_assert(
    hal::sfpu::operation::load_macro<hal::sfpu::LoadMacro {.sequence = 2u, .dest = hal::sfpu::LReg::L6, .address_modifier = hal::rwc::AddrModId {3}}>() ==
    TT_OP_SFPLOADMACRO(2u, 2u, 0u, 3u, 0u, 0u, 1u));

//--- standalone.cpp
#include "common.h"

using sfpu::Constant;

// Encodings quoted by the SFPU ISA LOADMACRO usage example.
static_assert(sfpu::operation::add<sfpu::Add {.dest = LReg::L0, .lhs = LReg::L4, .rhs = LReg::L0}>() == 0x850a4000u);
static_assert(
    sfpu::operation::round<sfpu::Round {
        .target = sfpu::RoundTarget::Fp32ToFp16b, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L0}>() == 0x8e009001u);
static_assert(sfpu::operation::store<sfpu::Store {.source = LReg::L0, .row_offset = 16u, .address_modifier = M}>() == 0x72000010u);

// Every opcode byte.
static_assert(sfpu::detail::opcode(sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .address_modifier = M}>()) == 0x70u);
static_assert(sfpu::detail::opcode(sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Fp16b}>()) == 0x71u);
static_assert(sfpu::detail::opcode(sfpu::operation::store<sfpu::Store {.source = LReg::L0, .address_modifier = M}>()) == 0x72u);
static_assert(sfpu::detail::opcode(sfpu::operation::lut<sfpu::Lut {.dest = LReg::L0}>()) == 0x73u);
static_assert(sfpu::detail::opcode(sfpu::operation::mul_immediate<sfpu::MulImmediate {.dest = LReg::L0}>()) == 0x74u);
static_assert(sfpu::detail::opcode(sfpu::operation::add_immediate<sfpu::AddImmediate {.dest = LReg::L0}>()) == 0x75u);
static_assert(
    sfpu::detail::opcode(sfpu::operation::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = LReg::L0, .source = LReg::L0}>()) ==
    0x76u);
static_assert(sfpu::detail::opcode(sfpu::operation::extract_exponent<sfpu::ExtractExponent {.dest = LReg::L0, .source = LReg::L0}>()) == 0x77u);
static_assert(sfpu::detail::opcode(sfpu::operation::extract_mantissa<sfpu::ExtractMantissa {.dest = LReg::L0, .source = LReg::L0}>()) == 0x78u);
static_assert(
    sfpu::detail::opcode(sfpu::operation::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::Add, .dest = LReg::L0, .source = LReg::L0}>()) == 0x79u);
static_assert(sfpu::detail::opcode(sfpu::operation::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByImmediate, .dest = LReg::L0}>()) == 0x7au);
static_assert(sfpu::detail::opcode(sfpu::operation::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Invert}>()) == 0x7bu);
static_assert(sfpu::detail::opcode(sfpu::operation::move<sfpu::Move {.dest = LReg::L0, .source = LReg::L0}>()) == 0x7cu);
static_assert(sfpu::detail::opcode(sfpu::operation::abs<sfpu::Abs {.dest = LReg::L0, .source = LReg::L0, .format = sfpu::NumberFormat::Int32}>()) == 0x7du);
static_assert(
    sfpu::detail::opcode(sfpu::operation::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::And, .dest = LReg::L0, .source = LReg::L0}>()) == 0x7eu);
static_assert(
    sfpu::detail::opcode(sfpu::operation::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Or, .dest = LReg::L0, .source = LReg::L0}>()) == 0x7fu);
static_assert(
    sfpu::detail::opcode(sfpu::operation::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Not, .dest = LReg::L0, .source = LReg::L0}>()) == 0x80u);
static_assert(sfpu::detail::opcode(sfpu::operation::count_leading_zeros<sfpu::CountLeadingZeros {.dest = LReg::L0, .source = LReg::L0}>()) == 0x81u);
static_assert(
    sfpu::detail::opcode(sfpu::operation::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::DestLow8, .dest = LReg::L0, .source = LReg::L0}>()) ==
    0x82u);
static_assert(
    sfpu::detail::opcode(
        sfpu::operation::set_mantissa<sfpu::SetMantissa {.from = sfpu::MantissaSource::DestMantissa, .dest = LReg::L0, .source = LReg::L0}>()) == 0x83u);
static_assert(sfpu::detail::opcode(sfpu::operation::mul_add<sfpu::MulAdd {.dest = LReg::L0, .a = LReg::L0, .b = LReg::L0, .c = LReg::L0}>()) == 0x84u);
static_assert(sfpu::detail::opcode(sfpu::operation::add<sfpu::Add {.dest = LReg::L0, .lhs = LReg::L0, .rhs = LReg::L0}>()) == 0x85u);
static_assert(sfpu::detail::opcode(sfpu::operation::mul<sfpu::Mul {.dest = LReg::L0, .lhs = LReg::L0, .rhs = LReg::L0}>()) == 0x86u);
static_assert(sfpu::detail::opcode(sfpu::operation::push_cc()) == 0x87u);
static_assert(sfpu::detail::opcode(sfpu::operation::pop_cc()) == 0x88u);
static_assert(
    sfpu::detail::opcode(sfpu::operation::set_sign<sfpu::SetSign {.from = sfpu::SignSource::DestSign, .dest = LReg::L0, .source = LReg::L0}>()) == 0x89u);
static_assert(sfpu::detail::opcode(sfpu::operation::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Enable}>()) == 0x8au);
static_assert(sfpu::detail::opcode(sfpu::operation::complement_cc()) == 0x8bu);
static_assert(sfpu::detail::opcode(sfpu::operation::transpose()) == 0x8cu);
static_assert(
    sfpu::detail::opcode(sfpu::operation::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Xor, .dest = LReg::L0, .source = LReg::L0}>()) == 0x8du);
static_assert(
    sfpu::detail::opcode(sfpu::operation::round<sfpu::Round {
                             .target = sfpu::RoundTarget::Fp32ToTf32, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L0}>()) ==
    0x8eu);
static_assert(sfpu::detail::opcode(sfpu::operation::nop<sfpu::Nop {.dest_done = true}>()) == 0x8fu);
static_assert(sfpu::detail::opcode(sfpu::operation::cast<sfpu::Cast {.mode = sfpu::CastMode::Smag32ToInt32, .dest = LReg::L0, .source = LReg::L0}>()) == 0x90u);
static_assert(
    sfpu::detail::opcode(sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0}>()) == 0x91u);
static_assert(sfpu::detail::opcode(SWAP) == 0x92u);
static_assert(sfpu::detail::opcode(sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 0u, .dest = LReg::L0, .address_modifier = M}>()) == 0x93u);
static_assert(sfpu::detail::opcode(sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::LocalParallelShift}>()) == 0x94u);
static_assert(sfpu::detail::opcode(sfpu::operation::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp32, .dest = LReg::L0}>()) == 0x95u);
static_assert(
    sfpu::detail::opcode(
        sfpu::operation::compare<sfpu::Compare {
            .comparison = sfpu::Comparison::LessEqual, .lhs = LReg::L0, .rhs = LReg::L0, .format = sfpu::NumberFormat::Int32, .set_cc = true}>()) == 0x96u);
static_assert(
    sfpu::detail::opcode(
        sfpu::operation::compare<sfpu::Compare {
            .comparison = sfpu::Comparison::Greater, .lhs = LReg::L0, .rhs = LReg::L0, .format = sfpu::NumberFormat::Int32, .set_cc = true}>()) == 0x97u);
static_assert(sfpu::detail::opcode(sfpu::operation::mul24<sfpu::Mul24 {.dest = LReg::L0, .a = LReg::L0, .b = LReg::L0}>()) == 0x98u);
static_assert(
    sfpu::detail::opcode(sfpu::operation::nonlinear<sfpu::Nonlinear {.function = sfpu::NonlinearFunction::Relu, .dest = LReg::L0, .source = LReg::L0}>()) ==
    0x99u);

// The last row of each register file is accepted.
// Hi16 and Lo16 are 16-bit on a load and 32-bit on a store.
constexpr auto last_hi16_load_row =
    sfpu::operation::load<sfpu::Load {.dest = LReg::L2, .format = sfpu::MemoryFormat::Hi16, .row_offset = 1020u, .address_modifier = M}>();
constexpr auto last_hi16_store_row =
    sfpu::operation::store<sfpu::Store {.source = LReg::L2, .format = sfpu::MemoryFormat::Hi16, .row_offset = 508u, .address_modifier = M}>();
constexpr auto last_lo16_srcs_store_row = sfpu::operation::store<sfpu::Store {
    .source = LReg::L2, .format = sfpu::MemoryFormat::Lo16, .file = sfpu::RegisterFile::SrcS, .row_offset = 8u, .address_modifier = M}>();
constexpr auto last_srcs_row =
    sfpu::operation::load<sfpu::Load {.dest = LReg::L2, .file = sfpu::RegisterFile::SrcS, .row_offset = 20u, .address_modifier = M}>();
constexpr auto last_dest32_row =
    sfpu::operation::store<sfpu::Store {.source = LReg::L2, .format = sfpu::MemoryFormat::Fp32, .row_offset = 508u, .address_modifier = M}>();

// The runtime-value encoder agrees with its compile-time form under constant evaluation.
static_assert(
    sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L2, .format = sfpu::ImmediateFormat::Fp16a}>(0x7bffu) ==
    sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L2, .format = sfpu::ImmediateFormat::Fp16a, .value = 0x7bffu}>());

// Control-register values and backdoor capture.
static_assert(sfpu::control_value<sfpu::ControlRegister {}> == 0u);
static_assert(
    sfpu::control_value<sfpu::ControlRegister {
        .backdoor_loading_disable    = true,
        .index_tracking              = true,
        .index_loading               = true,
        .store_disable               = true,
        .load_disable                = true,
        .load_column_exchange        = true,
        .store_column_exchange       = true,
        .swap_invert                 = true,
        .mova2d_even_columns_disable = true,
        .mova2d_odd_columns_disable  = true,
        .row_disable                 = 0xfu,
    }> == 0xf7feu);
static_assert(
    sfpu::macro_control_value<sfpu::MacroControlRegister {
        .default_store_format  = sfpu::MemoryFormat::Hi16Only,
        .store_inherits_format = 0xfu,
        .simple_dependent      = true,
        .mad_dependent         = true,
        .round_dependent       = true,
        .store_dependent       = true,
    }> == 0xfffu);
static_assert(sfpu::macro_sequence_value<sfpu::MacroSequence {.store = STORE}> == 0x03000000u);
static_assert(sfpu::operation::capture<sfpu::MacroInstruction::Register4, ADD>() == TT_OP_SFPADD(10u, 1u, 2u, 12u, 0u));
static_assert(sfpu::operation::capture<sfpu::MacroInstruction::Register7, SWAP>() == TT_OP_SFPSWAP(0u, 1u, 15u, 0u));
static_assert(
    sfpu::operation::
        capture<sfpu::MacroInstruction::Register5, sfpu::operation::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Negative, .source = LReg::L3}>()>() ==
    (TT_OP_SFPSETCC(0u, 3u, 0u) | (13u << 4)));

//--- multi-invalid-load.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::load<sfpu::Load {.format = static_cast<sfpu::MemoryFormat>(0xcu), .row_offset = 2047u, .columns = static_cast<sfpu::Columns>(3u)}>();

//--- sequence-invalid-desc.cpp
#include "common.h"
#include "hal/sequence.h"
constexpr auto bad = hal::sequence<sfpu::operation::move<sfpu::Move {.dest = LReg::L0, .source = LReg::L1}>(), sfpu::operation::nop<sfpu::Nop {}>()>;

//--- direct-issuer-invalid.cpp
#include "common.h"

void bad()
{
    sfpu::transpose();
    sfpu::move<sfpu::Move {.source = LReg::L1}>();
}

//--- dynamic-nttp.cpp
#include "common.h"

void bad(const LReg dest, const std::int32_t amount, const sfpu::SwapMode mode)
{
    sfpu::move<sfpu::Move {.dest = dest, .source = LReg::L1}>();
    sfpu::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByImmediate, .dest = LReg::L0, .immediate = amount}>();
    sfpu::swap<sfpu::Swap {.mode = mode, .dest = LReg::L0, .source = LReg::L1}>();
}

//--- runtime-calls.cpp
#include "common.h"

void bad(const std::uint32_t value)
{
    sfpu::move<sfpu::Move {.dest = LReg::L0, .source = LReg::L1}>(value);
    sfpu::load<sfpu::Load {.dest = LReg::L0, .address_modifier = M}>(value);
    sfpu::store<sfpu::Store {.source = LReg::L0, .address_modifier = M}>(value);
    sfpu::load_macro<sfpu::LoadMacro {.sequence = 0u, .dest = LReg::L0, .address_modifier = M}>(value);
    sfpu::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::Immediate}>(value);
}

//--- abs-unset-dest.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::abs<sfpu::Abs {.source = LReg::L1, .format = sfpu::NumberFormat::Int32}>();

//--- move-forged-dest-capture.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::move<sfpu::Move {.dest = static_cast<LReg>(12u), .source = LReg::L1}>();

//--- load-constant-dest.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = static_cast<LReg>(9u), .address_modifier = M}>();

//--- loadmacro-unset-dest.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 0u, .address_modifier = M}>();

//--- shift2-rotate-unset-dest.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::GlobalRotate, .source = LReg::L1}>();

//--- abs-unset-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::abs<sfpu::Abs {.dest = LReg::L1, .format = sfpu::NumberFormat::Int32}>();

//--- setcc-unset-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Negative}>();

//--- muladd-unset-c.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::mul_add<sfpu::MulAdd {.dest = LReg::L0, .a = LReg::L1, .b = LReg::L2}>();

//--- shift-register-unset-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByRegister, .dest = LReg::L1}>();

//--- swap-constant-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::swap<sfpu::Swap {.mode = sfpu::SwapMode::Unconditional, .dest = LReg::L0, .source = sfpu::Constant::One}>();

//--- setcc-invert-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Invert, .source = LReg::L1}>();

//--- shift-immediate-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByImmediate, .dest = LReg::L1, .source = LReg::L2}>();

//--- shift2-local-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::LocalSerialShift, .source = LReg::L2}>();

//--- abs-unset-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::abs<sfpu::Abs {.dest = LReg::L1, .source = LReg::L2}>();

//--- swap-min-unset-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::swap<sfpu::Swap {.mode = sfpu::SwapMode::MinAllRows, .dest = LReg::L0, .source = LReg::L1}>();

//--- compare-unset-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::compare<sfpu::Compare {.comparison = sfpu::Comparison::Greater, .lhs = LReg::L0, .rhs = LReg::L1, .set_cc = true}>();

//--- load-unset-mod.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = LReg::L0}>();

//--- store-forged-mod.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .address_modifier = static_cast<hal::rwc::AddrModId>(8u)}>();

//--- loadmacro-unset-mod.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 0u, .dest = LReg::L0}>();

//--- iadd-imm-high.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::AddImmediate, .dest = LReg::L0, .source = LReg::L1, .immediate = 2048}>();

//--- shift-imm-low.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByImmediate, .dest = LReg::L0, .immediate = -2049}>();

//--- shift2-imm-high.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::BitShiftByImmediate, .dest = LReg::L0, .immediate = 2048}>();

//--- iadd-add-imm.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::Add, .dest = LReg::L0, .source = LReg::L1, .immediate = 1}>();

//--- shift-register-imm.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByRegister, .dest = LReg::L0, .source = LReg::L1, .immediate = 1}>();

//--- shift2-register-imm.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::BitShiftByRegister, .dest = LReg::L0, .source = LReg::L1, .immediate = 1}>();

//--- load-reserved-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .format = static_cast<sfpu::MemoryFormat>(0xcu), .address_modifier = M}>();

//--- store-forged-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .format = static_cast<sfpu::MemoryFormat>(16u), .address_modifier = M}>();

//--- load-forged-file.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .file = static_cast<sfpu::RegisterFile>(2u), .address_modifier = M}>();

//--- store-forged-columns.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .columns = static_cast<sfpu::Columns>(2u), .address_modifier = M}>();

//--- load-row-unaligned.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .row_offset = 6u, .address_modifier = M}>();

//--- loadmacro-row-unaligned.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 0u, .dest = LReg::L0, .row_offset = 1u, .address_modifier = M}>();

//--- load-dest-row-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .row_offset = 1024u, .address_modifier = M}>();

//--- store-hi16-dest-row-oob.cpp
#include "common.h"
// A Hi16 store writes 32 bits, so it is bounded as a 32-bit format.
constexpr auto bad = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .format = sfpu::MemoryFormat::Hi16, .row_offset = 512u, .address_modifier = M}>();

//--- store-lo16-srcs-row-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {
    .source = LReg::L0, .format = sfpu::MemoryFormat::Lo16, .file = sfpu::RegisterFile::SrcS, .row_offset = 12u, .address_modifier = M}>();

//--- store-dest32-row-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .format = sfpu::MemoryFormat::Fp32, .row_offset = 512u, .address_modifier = M}>();

//--- load-srcs-row-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .file = sfpu::RegisterFile::SrcS, .row_offset = 24u, .address_modifier = M}>();

//--- store-srcs32-row-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {
    .source = LReg::L0, .format = sfpu::MemoryFormat::Smag32, .file = sfpu::RegisterFile::SrcS, .row_offset = 12u, .address_modifier = M}>();

//--- loadmacro-row-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 0u, .dest = LReg::L0, .row_offset = 1024u, .address_modifier = M}>();

//--- store-unset-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {.address_modifier = M}>();

//--- store-capture-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::store<sfpu::Store {.source = sfpu::Constant::Programmable3, .address_modifier = M}>();

//--- loadi-unset-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0}>();

//--- loadi-forged-format.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = static_cast<sfpu::ImmediateFormat>(3u)}>();

//--- loadi-value-wide.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Uint16, .value = 0x10000u}>();

//--- loadi-fp16a-inf.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Fp16a, .value = 0x7c00u}>();

//--- loadi-fp16a-nan.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Fp16a, .value = 0xfe01u}>();

//--- loadi-runtime-both.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Uint16, .value = 1u}>(2u);

//--- nop-no-flags.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::nop<sfpu::Nop {}>();

//--- encc-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::enable_cc<sfpu::EnableCc {}>();

//--- encc-forged-result.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Enable, .result = static_cast<sfpu::CcResult>(2u)}>();

//--- setcc-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_cc<sfpu::SetCc {.source = LReg::L0}>();

//--- setcc-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_cc<sfpu::SetCc {.condition = static_cast<sfpu::CcCondition>(3u), .source = LReg::L0}>();

//--- setcc-value-unused.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Zero, .source = LReg::L0, .value = true}>();

//--- pushc-forged.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::push_cc<sfpu::PushCc {.mode = static_cast<sfpu::CcPushMode>(16u)}>();

//--- popc-forged.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::pop_cc<sfpu::PopCc {.mode = static_cast<sfpu::CcPopMode>(16u)}>();

//--- iadd-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::int_add<sfpu::IntAdd {.dest = LReg::L0, .source = LReg::L1}>();

//--- iadd-sub-immediate.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::int_add<sfpu::IntAdd {.operation = static_cast<sfpu::IntAddOperation>(3u), .dest = LReg::L0, .source = LReg::L1}>();

//--- iadd-forged-cc.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::int_add<sfpu::IntAdd {
    .operation = sfpu::IntAddOperation::Add, .dest = LReg::L0, .source = LReg::L1, .cc = static_cast<sfpu::IntAddCc>(0xcu)}>();

//--- shift-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift<sfpu::Shift {.dest = LReg::L0, .source = LReg::L1}>();

//--- shift-forged-fill.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift<sfpu::Shift {
    .operation = sfpu::ShiftOperation::ByRegister, .dest = LReg::L0, .source = LReg::L1, .fill = static_cast<sfpu::ShiftFill>(2u)}>();

//--- compare-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::compare<sfpu::Compare {.lhs = LReg::L0, .rhs = LReg::L1, .format = sfpu::NumberFormat::Int32, .set_cc = true}>();

//--- compare-forged-stack.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::compare<sfpu::Compare {
    .comparison = sfpu::Comparison::Greater,
    .lhs        = LReg::L0,
    .rhs        = LReg::L1,
    .format     = sfpu::NumberFormat::Int32,
    .stack      = static_cast<sfpu::CompareStack>(4u)}>();

//--- compare-unset-lhs.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::compare<sfpu::Compare {.comparison = sfpu::Comparison::Greater, .rhs = LReg::L1, .format = sfpu::NumberFormat::Int32, .set_cc = true}>();

//--- compare-unset-rhs.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::compare<sfpu::Compare {.comparison = sfpu::Comparison::Greater, .lhs = LReg::L1, .format = sfpu::NumberFormat::Int32, .set_cc = true}>();

//--- compare-no-effect.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::compare<sfpu::Compare {.comparison = sfpu::Comparison::Greater, .lhs = LReg::L0, .rhs = LReg::L1, .format = sfpu::NumberFormat::Int32}>();

//--- swap-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::swap<sfpu::Swap {.dest = LReg::L0, .source = LReg::L1}>();

//--- swap-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::swap<sfpu::Swap {.mode = static_cast<sfpu::SwapMode>(9u), .dest = LReg::L0, .source = LReg::L1}>();

//--- swap-unconditional-format.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::swap<sfpu::Swap {.mode = sfpu::SwapMode::Unconditional, .dest = LReg::L0, .source = LReg::L1, .format = sfpu::NumberFormat::Fp32}>();

//--- nonlinear-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::nonlinear<sfpu::Nonlinear {.dest = LReg::L0, .source = LReg::L1}>();

//--- nonlinear-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::nonlinear<sfpu::Nonlinear {.function = static_cast<sfpu::NonlinearFunction>(6u), .dest = LReg::L0, .source = LReg::L1}>();

//--- bitwise-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::bitwise<sfpu::Bitwise {.dest = LReg::L0, .source = LReg::L1}>();

//--- lz-forged-cc.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::count_leading_zeros<sfpu::CountLeadingZeros {.dest = LReg::L0, .source = LReg::L1, .cc = static_cast<sfpu::ZeroTestCc>(8u)}>();

//--- exexp-forged-form.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::extract_exponent<sfpu::ExtractExponent {.dest = LReg::L0, .source = LReg::L1, .form = static_cast<sfpu::ExponentForm>(2u)}>();

//--- exexp-forged-cc.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::extract_exponent<sfpu::ExtractExponent {.dest = LReg::L0, .source = LReg::L1, .cc = static_cast<sfpu::ExponentCc>(8u)}>();

//--- setexp-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_exponent<sfpu::SetExponent {.dest = LReg::L0, .source = LReg::L1}>();

//--- setexp-imm-oob.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::Immediate, .dest = LReg::L0, .source = LReg::L1, .immediate = 256u}>();

//--- setexp-imm-unused.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::DestLow8, .dest = LReg::L0, .source = LReg::L1, .immediate = 1u}>();

//--- setman-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_mantissa<sfpu::SetMantissa {.dest = LReg::L0, .source = LReg::L1}>();

//--- setman-imm-oob.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::set_mantissa<sfpu::SetMantissa {.from = sfpu::MantissaSource::Immediate, .dest = LReg::L0, .source = LReg::L1, .immediate = 0x1000u}>();

//--- setman-imm-unused.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::set_mantissa<sfpu::SetMantissa {.from = sfpu::MantissaSource::DestMantissa, .dest = LReg::L0, .source = LReg::L1, .immediate = 1u}>();

//--- setsgn-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_sign<sfpu::SetSign {.dest = LReg::L0, .source = LReg::L1}>();

//--- setsgn-negative-unused.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::set_sign<sfpu::SetSign {.from = sfpu::SignSource::DestSign, .dest = LReg::L0, .source = LReg::L1, .negative = true}>();

//--- divp2-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::scale_exponent<sfpu::ScaleExponent {.dest = LReg::L0, .source = LReg::L1}>();

//--- divp2-set-negative.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Set, .dest = LReg::L0, .source = LReg::L1, .immediate = -1}>();

//--- divp2-set-high.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Set, .dest = LReg::L0, .source = LReg::L1, .immediate = 256}>();

//--- divp2-add-low.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = LReg::L0, .source = LReg::L1, .immediate = -257}>();

//--- divp2-add-high.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = LReg::L0, .source = LReg::L1, .immediate = 256}>();

//--- muladd-indirect-dest-set.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::mul_add<sfpu::MulAdd {.dest = LReg::L0, .a = LReg::L1, .b = LReg::L2, .c = LReg::L3, .indirect_dest = true}>();

//--- lut-indirect-dest-set.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::lut<sfpu::Lut {.dest = LReg::L0, .indirect_dest = true}>();

//--- lutfp32-three-entry-dest-set.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp16ThreeEntry, .dest = LReg::L0}>();

//--- addi-indirect-both-dest-set.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::add_immediate<sfpu::AddImmediate {.dest = LReg::L0, .indirect_source = true, .indirect_dest = true}>();

//--- mul-indirect-lhs-set.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::mul<sfpu::Mul {.dest = LReg::L0, .lhs = LReg::L1, .rhs = LReg::L2, .indirect_lhs = true}>();

//--- mul24-indirect-a-set.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::mul24<sfpu::Mul24 {.dest = LReg::L0, .a = LReg::L1, .b = LReg::L2, .indirect_a = true}>();

//--- muli-value-wide.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::mul_immediate<sfpu::MulImmediate {.dest = LReg::L0, .value = 0x10000u}>();

//--- mul24-forged-half.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::mul24<sfpu::Mul24 {.dest = LReg::L0, .a = LReg::L1, .b = LReg::L2, .half = static_cast<sfpu::ProductHalf>(2u)}>();

//--- lutfp32-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::lut_fp32<sfpu::LutFp32 {.dest = LReg::L0}>();

//--- lutfp32-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::lut_fp32<sfpu::LutFp32 {.table = static_cast<sfpu::LutTable>(1u), .dest = LReg::L0}>();

//--- cast-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::cast<sfpu::Cast {.dest = LReg::L0, .source = LReg::L1}>();

//--- cast-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::cast<sfpu::Cast {.mode = static_cast<sfpu::CastMode>(6u), .dest = LReg::L0, .source = LReg::L1}>();

//--- round-unset-target.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {.rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L1}>();

//--- round-unset-rounding.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {.target = sfpu::RoundTarget::Fp32ToFp16b, .dest = LReg::L0, .source = LReg::L1}>();

//--- round-reserved-rounding.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {
    .target = sfpu::RoundTarget::Fp32ToFp16b, .rounding = static_cast<sfpu::Rounding>(3u), .dest = LReg::L0, .source = LReg::L1}>();

//--- round-fp-descale.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {
    .target = sfpu::RoundTarget::Fp32ToUint8, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L1, .descale = 1u}>();

//--- round-fp-descale-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {
    .target = sfpu::RoundTarget::Fp32ToUint8, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L1, .descale_source = LReg::L2}>();

//--- round-descale-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {
    .target = sfpu::RoundTarget::Smag32ToUint8, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L1, .descale = 32u}>();

//--- round-descale-both.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {
    .target         = sfpu::RoundTarget::Smag32ToUint8,
    .rounding       = sfpu::Rounding::NearestEven,
    .dest           = LReg::L0,
    .source         = LReg::L1,
    .descale        = 1u,
    .descale_source = LReg::L2}>();

//--- round-forged-descale-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::round<sfpu::Round {
    .target         = sfpu::RoundTarget::Smag32ToUint8,
    .rounding       = sfpu::Rounding::NearestEven,
    .dest           = LReg::L0,
    .source         = LReg::L1,
    .descale_source = static_cast<LReg>(16u)}>();

//--- move-forged-mode.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::move<sfpu::Move {.dest = LReg::L0, .source = LReg::L1, .mode = static_cast<sfpu::MoveMode>(8u)}>();

//--- status-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::read_status<sfpu::ReadStatus {.dest = LReg::L0}>();

//--- status-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::read_status<sfpu::ReadStatus {.dest = LReg::L0, .source = static_cast<sfpu::StatusRegister>(10u)}>();

//--- shift2-unset.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift2<sfpu::Shift2 {}>();

//--- shift2-isa41-broadcast.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift2<sfpu::Shift2 {.mode = static_cast<sfpu::Shift2Mode>(7u), .dest = LReg::L0, .source = LReg::L1}>();

//--- shift2-local-dest.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::LocalParallelShift, .dest = LReg::L0}>();

//--- config-unset-target.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.source = sfpu::ConfigSource::LReg0}>();

//--- config-unset-source.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control}>();

//--- config-forged-operation.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {
    .target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0, .operation = static_cast<sfpu::ConfigOperation>(4u)}>();

//--- config-mask-zero.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0, .column_mask = 0u}>();

//--- config-mask-wide.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0, .column_mask = 0x10000u}>();

//--- config-or-constant.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {
    .target = sfpu::ConfigRegister::ProgrammableConstant2, .source = sfpu::ConfigSource::LReg0, .operation = sfpu::ConfigOperation::Or}>();

//--- config-immediate-sequence.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::MacroSequence0, .source = sfpu::ConfigSource::Immediate, .value = 3u}>();

//--- config-immediate-constant.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::ProgrammableConstant2, .source = sfpu::ConfigSource::Immediate}>();

//--- config-value-wide.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::Immediate, .value = 0x10000u}>();

//--- config-mask-immediate.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::Immediate, .column_mask = 1u}>();

//--- config-value-unused.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0, .value = 1u}>();

//--- config-default-control.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::Default}>();

//--- config-default-constant1.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::ProgrammableConstant1, .source = sfpu::ConfigSource::Default}>();

//--- control-row-mask-wide.cpp
#include "common.h"
constexpr auto bad = sfpu::control_value<sfpu::ControlRegister {.row_disable = 16u}>;

//--- control-index-loading-alone.cpp
#include "common.h"
constexpr auto bad = sfpu::control_value<sfpu::ControlRegister {.index_loading = true}>;

//--- macro-control-reserved-format.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_control_value<sfpu::MacroControlRegister {.default_store_format = static_cast<sfpu::MemoryFormat>(0xdu)}>;

//--- macro-control-inherit-wide.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_control_value<sfpu::MacroControlRegister {.store_inherits_format = 16u}>;

//--- loadmacro-unset-sequence.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_macro<sfpu::LoadMacro {.dest = LReg::L0, .address_modifier = M}>();

//--- loadmacro-sequence-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 4u, .dest = LReg::L0, .address_modifier = M}>();

//--- program-sequence-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::program_sequence<4u, 0x03000000u>();

//--- sequence-simple-default-store.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.simple = {.instruction = sfpu::MacroInstruction::DefaultStore}, .store = STORE}>;

//--- sequence-mad-reserved.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.mad = {.instruction = static_cast<sfpu::MacroInstruction>(1u)}, .store = STORE}>;

//--- sequence-round-delay-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.round = {.instruction = sfpu::MacroInstruction::Register4, .delay = 8u}, .store = STORE}>;

//--- sequence-store-delay-oob.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.store = {.instruction = sfpu::MacroInstruction::DefaultStore, .delay = 8u}}>;

//--- sequence-empty-slot-delay.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.simple = {.delay = 2u}, .store = STORE}>;

//--- sequence-empty-slot-staging.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.mad = {.to_staging = true}, .store = STORE}>;

//--- sequence-no-store.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.simple = {.instruction = sfpu::MacroInstruction::Register4}}>;

//--- sequence-nop-store.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.store = {.instruction = sfpu::MacroInstruction::Nop}}>;

//--- sequence-default-store-offset.cpp
#include "common.h"
constexpr auto bad = sfpu::macro_sequence_value<sfpu::MacroSequence {.store = {.instruction = sfpu::MacroInstruction::DefaultStore, .add_address = true}}>;

//--- sequence-mad-in-simple.cpp
#include "common.h"
constexpr auto bad =
    sfpu::checked_macro_sequence_value<sfpu::MacroSequence {.simple = {.instruction = sfpu::MacroInstruction::Register4}, .store = STORE}, ADD, NOP, NOP, NOP>;

//--- sequence-simple-in-round.cpp
#include "common.h"
constexpr auto bad =
    sfpu::checked_macro_sequence_value<sfpu::MacroSequence {.round = {.instruction = sfpu::MacroInstruction::Register5}, .store = STORE}, NOP, SWAP, NOP, NOP>;

//--- sequence-mad-in-store.cpp
#include "common.h"
constexpr auto bad = sfpu::checked_macro_sequence_value<sfpu::MacroSequence {.store = {.instruction = sfpu::MacroInstruction::Register7}}, NOP, NOP, NOP, ADD>;

//--- sequence-nop-register.cpp
#include "common.h"
constexpr auto bad =
    sfpu::checked_macro_sequence_value<sfpu::MacroSequence {.mad = {.instruction = sfpu::MacroInstruction::Register6}, .store = STORE}, NOP, NOP, NOP, NOP>;

//--- sequence-swap-staging.cpp
#include "common.h"
constexpr auto bad = sfpu::checked_macro_sequence_value<
    sfpu::MacroSequence {.simple = {.instruction = sfpu::MacroInstruction::Register4, .to_staging = true}, .store = STORE},
    SWAP,
    NOP,
    NOP,
    NOP>;

//--- capture-fixed-register.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::capture<sfpu::MacroInstruction::DefaultStore, ADD>();

//--- program-fixed-register.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::program_instruction<sfpu::MacroInstruction::Nop, ADD>();

//--- capture-store.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::capture<sfpu::MacroInstruction::Register4, sfpu::operation::store<sfpu::Store {.source = LReg::L0, .address_modifier = M}>()>();

//--- capture-load.cpp
#include "common.h"
constexpr auto bad =
    sfpu::operation::capture<sfpu::MacroInstruction::Register4, sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .address_modifier = M}>()>();

//--- capture-config.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::capture<
    sfpu::MacroInstruction::Register4,
    sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0}>()>();

//--- capture-nop.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::capture<sfpu::MacroInstruction::Register4, NOP>();

//--- capture-lut.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::capture<sfpu::MacroInstruction::Register4, sfpu::operation::lut<sfpu::Lut {.dest = LReg::L0}>()>();

//--- program-loadmacro.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::program_instruction<
    sfpu::MacroInstruction::Register4,
    sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 0u, .dest = LReg::L0, .address_modifier = M}>()>();

//--- loadi-runtime-value-wide.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Uint16}>(0x10000u);

//--- loadi-runtime-fp16a-inf.cpp
#include "common.h"
constexpr auto bad = sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Fp16a}>(0x7c00u);
