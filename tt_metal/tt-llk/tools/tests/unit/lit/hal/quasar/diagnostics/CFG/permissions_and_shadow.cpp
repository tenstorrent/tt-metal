// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: not %{diagnose} %t/partial-mmio-shadowed.cpp 2>&1 | FileCheck %s --check-prefix=SHADOW_MMIO
// RUN: not %{diagnose} %t/commit-narrow-field.cpp 2>&1 | FileCheck %s --check-prefix=COMMIT_NARROW
// RUN: not %{diagnose} %t/commit-32b-raw.cpp 2>&1 | FileCheck %s --check-prefix=COMMIT_NARROW
// RUN: not %{diagnose} %t/commit-bd-word.cpp 2>&1 | FileCheck %s --check-prefix=NOT_SHADOWED
// RUN: not %{diagnose} %t/commit-slot-zero.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SLOT_MASK
// RUN: not %{diagnose} %t/commit-slot-overflow.cpp 2>&1 | FileCheck %s --check-prefix=BAD_SLOT_MASK

// SHADOW_MMIO: error: static assertion failed: MMIO cfg::write must write whole words on shadowed CFG words [0, 79], or it clobbers live sibling fields; write all defined fields of the word or use Access::TensixCfgUnit or Access::RvWrcfg
// COMMIT_NARROW: error: static assertion failed: COMMIT_SHADOW target must be a whole 128-bit (4-word) shadow slot; pass a 4-word-aligned 128-bit Raw anchor
// COMMIT_NARROW-NOT: lies in unshadowed GLOBAL CFG space
// NOT_SHADOWED: error: static assertion failed: COMMIT_SHADOW target must lie in shadowed CFG space (words [0, 79])
// BAD_SLOT_MASK: error: static assertion failed: COMMIT_SHADOW slot mask must be a non-zero 20-bit mask
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/cfg.h"

namespace cfg = hal::cfg;

//--- partial-mmio-shadowed.cpp
#include "common.h"

void test(std::uint32_t v)
{
    cfg::write<cfg::Access::MMIO, cfg::AluAccCtrl::Fp32_enabled>(v);
}

//--- commit-narrow-field.cpp
#include "common.h"

void test()
{
    cfg::commit_shadow<cfg::AluFormatSpecReg::SrcA_val>();
}

//--- commit-32b-raw.cpp
#include "common.h"

void test()
{
    cfg::commit_shadow<cfg::AluFormatSpecReg::Raw>();
}

//--- commit-bd-word.cpp
#include "common.h"

void test()
{
    cfg::commit_shadow<cfg::BufferDescriptorTable[0]>();
}

//--- commit-slot-zero.cpp
#include "common.h"

void test()
{
    cfg::commit_shadow_slots<0u>();
}

//--- commit-slot-overflow.cpp
#include "common.h"

void test()
{
    cfg::commit_shadow_slots<1u << 20>();
}
