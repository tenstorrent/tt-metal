// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump

//--- common.h
#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "hal/cfg.h"

namespace cfg = hal::cfg;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void shift_mask_low_and_high()
{
    // Word 100 (< 256): general CFGSHIFTMASK (Or, ClearMasked, mask_width=16, right_shift=4, S0)
    cfg::shift_mask<cfg::Scratch[hal::Thread::Unpack], cfg::ShiftMaskOp::Or, cfg::ScratchSec::S0, cfg::OldValueMask::ClearMasked, 16u, 4u>();
    // Word 101 (< 256): add_scratch convenience wrapper with explicit Wait
    cfg::add_scratch<cfg::Scratch[hal::CurrentThread], cfg::ScratchSec::Thread, cfg::Completion::Wait>();
    // Word 272 (>= 256, AddrModAb[T1][0]): bit-8-aliased CFGSHIFTMASK (Sub, PreserveOld, mask_width=8, shift=8, S2)
    cfg::shift_mask<
        cfg::AddrModAb[hal::CurrentThread][0],
        cfg::ShiftMaskOp::Sub,
        cfg::ScratchSec::S2,
        cfg::OldValueMask::PreserveOld,
        8u,
        8u,
        cfg::Completion::Wait>();
    // Sole-field anchor (word 49) and 128-bit anchor with WordOffset (word 117)
    cfg::add_scratch<cfg::Packer0.Reg0.SrcAddrOffset, cfg::ScratchSec::S0>();
    cfg::add_scratch<cfg::BufferDescriptorTable[2], cfg::ScratchSec::S1, cfg::Completion::Deferred, 1u /*WordOffset*/>();
}

extern "C" __attribute__((noinline, used)) void reference_shift_mask_low_and_high()
{
    TTI_CFGSHIFTMASK(SCRATCH_SEC0_val_ADDR32, 0, 0b000, 15, 4, 0);
    TTI_CFGSHIFTMASK(SCRATCH_SEC1_val_ADDR32, 1, 0b011, 31, 0, 3);
    TTI_NOP;
    TTI_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(ADDR_MOD_AB_SEC8_SrcAIncr_ADDR32 & 0xffu, 1, 0b111, 7, 8, 2);
    TTI_NOP;
    TTI_CFGSHIFTMASK(THCON_PACKER0_REG0_SRC_ADDR_OFFSET_ADDR32, 1, 0b011, 31, 0, 0);
    TTI_CFGSHIFTMASK(BUFFER_DESCRIPTOR_TABLE_REG2_L1_LIMIT_ADDR_ADDR32, 1, 0b011, 31, 0, 1);
}

extern "C" __attribute__((noinline, used)) void commit_shadow_words()
{
    // Pending-only commit (COMMIT_SHADOW(0))
    cfg::commit_pending_shadow();
    // ALU slots 0..2 via AluReg0..2
    cfg::commit_shadow<cfg::AluReg0>();
    cfg::commit_shadow<cfg::AluReg1>();
    cfg::commit_shadow<cfg::AluReg2>();
    // Unpacker0.Reg0 (words 12..15) -> slot 3 (mask 1 << 3 = 0x8)
    cfg::commit_shadow<cfg::Unpacker0.Reg0>();
    // Packer1.Reg3 (words 76..79) -> slot 19 (mask 1 << 19 = 0x80000)
    cfg::commit_shadow<cfg::Packer1.Reg3>();
    // Explicit multi-slot commit
    cfg::commit_shadow_slots<(1u << 0) | (1u << 3)>();
}

extern "C" __attribute__((noinline, used)) void reference_commit_shadow_words()
{
    TTI_COMMIT_SHADOW(0u);
    TTI_COMMIT_SHADOW(1u << 0);
    TTI_COMMIT_SHADOW(1u << 1);
    TTI_COMMIT_SHADOW(1u << 2);
    TTI_COMMIT_SHADOW(1u << 3);
    TTI_COMMIT_SHADOW(1u << 19);
    TTI_COMMIT_SHADOW((1u << 0) | (1u << 3));
}
