// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT
// RUN: %split-file %s %t
// RUN: not %{diagnose} %t/overlapping-fields.cpp 2>&1 | FileCheck %s --check-prefix=OVERLAP_FIELDS
// RUN: not %{diagnose} %t/overlapping-gpr.cpp 2>&1 | FileCheck %s --check-prefix=OVERLAP_GPR
// RUN: not %{diagnose} %t/fixed-too-wide.cpp 2>&1 | FileCheck %s --check-prefix=FIXED_WIDTH
// RUN: not %{diagnose} %t/rv-runtime-anchors.cpp 2>&1 | FileCheck %s --check-prefix=RV_RUNTIME
// RUN: not %{diagnose} %t/rv-subbyte.cpp 2>&1 | FileCheck %s --check-prefix=RV_SUBBYTE
// RUN: not %{diagnose} %t/rv-mixed-shared-byte.cpp 2>&1 | FileCheck %s --check-prefix=RV_SUBBYTE
// RUN: not %{diagnose} %t/rv-zero-mask.cpp 2>&1 | FileCheck %s --check-prefix=RV_ZERO_MASK
// RUN: not %{diagnose} %t/rv-odd-64b.cpp 2>&1 | FileCheck %s --check-prefix=RV_ODD_64B
// RUN: not %{diagnose} %t/rv-32b-nonzero-shamt.cpp 2>&1 | FileCheck %s --check-prefix=RV_ANCHOR
// RUN: not %{diagnose} %t/rv-32b-narrow-bit0.cpp 2>&1 | FileCheck %s --check-prefix=RV_ANCHOR
// RUN: not %{diagnose} %t/rv-64b-narrow-anchor.cpp 2>&1 | FileCheck %s --check-prefix=RV_64B_SPAN
// RUN: not %{diagnose} %t/read-word-narrow-offset.cpp 2>&1 | FileCheck %s --check-prefix=READ_OFFSET
// RUN: not %{diagnose} %t/wrcfg-narrow-bit0.cpp 2>&1 | FileCheck %s --check-prefix=WRCFG_ANCHOR
// RUN: not %{diagnose} %t/wrcfg-narrow-128b.cpp 2>&1 | FileCheck %s --check-prefix=WRCFG_SPAN
// RUN: not %{diagnose} %t/wrcfg-wrapped-offset.cpp 2>&1 | FileCheck %s --check-prefix=WRCFG_SPAN
// RUN: not %{diagnose} %t/wrcfg-unaligned-128b.cpp 2>&1 | FileCheck %s --check-prefix=WRCFG_ALIGN
// RUN: not %{diagnose} %t/wrcfg-gpr-oob.cpp 2>&1 | FileCheck %s --check-prefix=WRCFG_GPR_OOB
// RUN: not %{diagnose} %t/wrcfg-gpr-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=WRCFG_GPR_ALIGN
// RUN: not %{diagnose} %t/rdcfg-narrow-field.cpp 2>&1 | FileCheck %s --check-prefix=RDCFG_ANCHOR
// RUN: not %{diagnose} %t/shiftmask-narrow-field.cpp 2>&1 | FileCheck %s --check-prefix=SM_ANCHOR
// RUN: not %{diagnose} %t/shiftmask-width-zero.cpp 2>&1 | FileCheck %s --check-prefix=SM_WIDTH
// RUN: not %{diagnose} %t/shiftmask-shift-oob.cpp 2>&1 | FileCheck %s --check-prefix=SM_SHIFT
// RUN: not %{diagnose} %t/write-indexed-uneven.cpp 2>&1 | FileCheck %s --check-prefix=WI_UNEVEN
// RUN: not %{diagnose} %t/array-narrow-bit0.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_ANCHOR
// RUN: not %{diagnose} %t/array-narrow-anchor.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_NARROW
// RUN: not %{diagnose} %t/oob-table-index.cpp 2>&1 | FileCheck %s --check-prefix=OOB_TABLE
// RUN: not %{diagnose} %t/oob-thread-index.cpp 2>&1 | FileCheck %s --check-prefix=OOB_TABLE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/write-value-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/write-set-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/write-indexed-index-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/write-indexed-value-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE

// OVERLAP_FIELDS: error: static assertion failed: cfg::write field assignments must not overlap within one CFG word
// OVERLAP_GPR: error: static assertion failed: cfg::write field assignments and GPR destination spans must not overlap
// FIXED_WIDTH: error: static assertion failed: cfg::write value must fit in the field width
// RV_RUNTIME: error: no matching function for call to 'rv_write32
// RV_RUNTIME: error: no matching function for call to 'rv_write64
// RV_SUBBYTE: error: static assertion failed: Access::RvWrcfg field writes require whole-byte masks; use Access::TensixCfgUnit or rv_write32
// RV_ZERO_MASK: error: static assertion failed: 32-bit RV_WRCFG byte_mask must be in [0x1, 0xf]
// RV_ODD_64B: error: static assertion failed: 64-bit RV_WRCFG destination word must be even-aligned
// RV_ANCHOR: error: static assertion failed: RV_WRCFG requires a whole-word anchor starting at bit 0
// RV_64B_SPAN: error: static assertion failed: 64-bit RV_WRCFG must stay within its anchor field
// READ_OFFSET: error: static assertion failed: CFG word offset must stay within its anchor field
// WRCFG_ANCHOR: error: static assertion failed: GPR-backed CFG writes require a whole-word anchor starting at bit 0
// WRCFG_SPAN: error: static assertion failed: GPR-backed cfg::write must stay within its anchor field
// WRCFG_ALIGN: error: static assertion failed: 128-bit GPR cfg::write destination must be 4-word aligned
// WRCFG_GPR_OOB: error: static assertion failed: GPR index must be in [0, 63]
// WRCFG_GPR_ALIGN: error: static assertion failed: 128-bit WRCFG source GPR must be 4-word aligned
// RDCFG_ANCHOR: error: static assertion failed: RDCFG requires a whole-word anchor starting at bit 0
// SM_ANCHOR: error: static assertion failed: CFGSHIFTMASK requires a whole-word anchor starting at bit 0
// SM_WIDTH: error: static assertion failed: CFGSHIFTMASK mask width must be in [1, 32]
// SM_SHIFT: error: static assertion failed: CFGSHIFTMASK circular right shift must be in [0, 31]
// WI_UNEVEN: error: static assertion failed: cfg::write_indexed fields must be evenly spaced, increasing words; branch between cfg::write calls otherwise
// ARRAY_ANCHOR: error: static assertion failed: cfg::write MMIO array requires a whole-word anchor starting at bit 0
// ARRAY_NARROW: error: static assertion failed: cfg::write multi-word MMIO array requires a multi-word anchor (e.g. a Raw group)
// OOB_TABLE: error: '__builtin_trap()' is not a constant expression
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- common.h
#pragma once

#include <array>
#include <cstdint>

#include "hal/cfg.h"

namespace cfg = hal::cfg;

//--- overlapping-fields.cpp
#include "common.h"

void test(std::uint32_t v)
{
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::AluAccCtrl::Fp32_enabled>(v), cfg::set<cfg::AluAccCtrl::Fp32_enabled, 1u>());
}

//--- overlapping-gpr.cpp
#include "common.h"

void test()
{
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::BufferDescriptorTable[0].TileXDim, 16u>(), cfg::from_gpr<cfg::BufferDescriptorTable[0], cfg::GprTransferSize::Bits128>(hal::gpr<0>()));
}

//--- fixed-too-wide.cpp
#include "common.h"

void test(std::uint32_t base)
{
    constexpr auto bd = cfg::BufferDescriptorTable[0];
    cfg::write<cfg::Access::MMIO>(cfg::set<bd.L1BaseAddr>(base), cfg::set<bd.TileFormat, 256u>());
}

//--- rv-runtime-anchors.cpp
#include "common.h"

void test(cfg::Field field, std::uint32_t index, std::uint32_t lo, std::uint32_t hi)
{
    cfg::rv_write32<0xfu>(field, lo);
    cfg::rv_write64<0xffu>(cfg::BufferDescriptorTable[index], lo, hi);
}

//--- rv-subbyte.cpp
#include "common.h"

void test(std::uint32_t v)
{
    cfg::write<cfg::Access::RvWrcfg, cfg::AluAccCtrl::Fp32_enabled>(v);
}

//--- rv-mixed-shared-byte.cpp
#include "common.h"

void test(std::uint32_t base, std::uint32_t limit)
{
    constexpr auto bd = cfg::BufferDescriptorTable[0];
    // The low word still needs TileFormat, which shares a byte with L1BaseAddr.
    cfg::write<cfg::Access::RvWrcfg>(cfg::set<bd.L1BaseAddr>(base), cfg::set<bd.L1LimitAddr>(limit), cfg::set<bd.TileXDim, 32u>());
}

//--- rv-zero-mask.cpp
#include "common.h"

void test(std::uint32_t v)
{
    cfg::rv_write32<cfg::Scratch[hal::Thread::Unpack], 0u>(v);
}

//--- rv-odd-64b.cpp
#include "common.h"

void test(std::uint32_t lo, std::uint32_t hi)
{
    cfg::rv_write64<cfg::BufferDescriptorTable[0], 0xffu, 1u /*WordOffset*/>(lo, hi);
}

//--- rv-32b-nonzero-shamt.cpp
#include "common.h"

void test(std::uint32_t v)
{
    cfg::rv_write32<cfg::AluFormatSpecReg::SrcB_val>(v);
}

//--- rv-32b-narrow-bit0.cpp
#include "common.h"

void test(std::uint32_t v)
{
    cfg::rv_write32<cfg::AluFormatSpecReg::SrcA_val>(v);
}

//--- rv-64b-narrow-anchor.cpp
#include "common.h"

void test(std::uint32_t lo, std::uint32_t hi)
{
    cfg::rv_write64<cfg::AluFormatSpecReg::SrcA_val>(lo, hi);
}

//--- read-word-narrow-offset.cpp
#include "common.h"

std::uint32_t test()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::AluFormatSpecReg::SrcA_val, 5u>();
}

//--- wrcfg-narrow-bit0.cpp
#include "common.h"

void test()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg::SrcA_val>(hal::gpr<0>());
}

//--- wrcfg-narrow-128b.cpp
#include "common.h"

void test()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg::Raw, cfg::GprTransferSize::Bits128>(hal::gpr<0>());
}

//--- wrcfg-wrapped-offset.cpp
#include "common.h"

// The offset plus the transfer size, and the destination address, both wrap in 32 bits to in-range values.
void test()
{
    cfg::write<
        cfg::Access::TensixCfgUnit,
        cfg::Scratch[hal::Thread::Unpack],
        cfg::GprTransferSize::Bits32,
        cfg::Completion::Deferred,
        0xffffffffu /*WordOffset*/>(hal::gpr<4>());
}

//--- wrcfg-unaligned-128b.cpp
#include "common.h"

void test()
{
    constexpr cfg::Field unaligned_128b {1u, 0u, 128u};
    cfg::write<cfg::Access::TensixCfgUnit, unaligned_128b, cfg::GprTransferSize::Bits128>(hal::gpr<0>());
}

//--- wrcfg-gpr-oob.cpp
#include "common.h"

void test()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch[hal::Thread::Unpack]>(hal::gpr<64>());
}

//--- wrcfg-gpr-unaligned.cpp
#include "common.h"

void test()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::BufferDescriptorTable[0], cfg::GprTransferSize::Bits128>(hal::gpr<1>());
}

//--- rdcfg-narrow-field.cpp
#include "common.h"

void test()
{
    cfg::read<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg::SrcB_val>(hal::gpr<3>());
}

//--- shiftmask-narrow-field.cpp
#include "common.h"

void test()
{
    cfg::add_scratch<cfg::AluFormatSpecReg::SrcA_val, cfg::ScratchSec::S0>();
}

//--- shiftmask-width-zero.cpp
#include "common.h"

void test()
{
    cfg::shift_mask<cfg::Scratch[hal::Thread::Unpack], cfg::ShiftMaskOp::Or, cfg::ScratchSec::S0, cfg::OldValueMask::ClearMasked, 0u>();
}

//--- shiftmask-shift-oob.cpp
#include "common.h"

void test()
{
    cfg::shift_mask<cfg::Scratch[hal::Thread::Unpack], cfg::ShiftMaskOp::Or, cfg::ScratchSec::S0, cfg::OldValueMask::ClearMasked, 8u, 32u>();
}

//--- write-indexed-uneven.cpp
#include "common.h"

void test(std::uint32_t idx, std::uint32_t val)
{
    cfg::write_indexed<cfg::Access::MMIO, cfg::AddrModAb[0][0].Raw, cfg::AddrModAb[0][1].Raw, cfg::AddrModAb[0][3].Raw>(idx, val);
}

//--- array-narrow-bit0.cpp
#include "common.h"

void test(const std::array<std::uint32_t, 1>& words)
{
    cfg::write<cfg::Access::MMIO, cfg::AluFormatSpecReg::SrcA_val, 1>(words);
}

//--- array-narrow-anchor.cpp
#include "common.h"

void test(const std::array<std::uint32_t, 4>& words)
{
    cfg::write<cfg::Access::MMIO, cfg::AluFormatSpecReg::SrcA_val, 4>(words);
}

//--- oob-table-index.cpp
#include "common.h"

constexpr std::uint32_t bad = cfg::BufferDescriptorTable[32].L1BaseAddr.addr32();

//--- oob-thread-index.cpp
#include "common.h"

constexpr std::uint32_t bad = cfg::Scratch[4].addr32();

//--- write-value-oob.cpp
#include "hal/cfg.h"

namespace cfg = hal::cfg;

void test()
{
    cfg::write<cfg::Access::MMIO, cfg::AddrModAb[0][0].SrcAIncr>(0xffffffffu);
}

//--- write-set-oob.cpp
#include "hal/cfg.h"

namespace cfg = hal::cfg;

void test()
{
    cfg::write<cfg::Access::MMIO>(cfg::set<cfg::AddrModAb[0][0].SrcAIncr>(0xffffffffu), cfg::set<cfg::AddrModAb[0][0].SrcBIncr>(0u));
}

//--- write-indexed-index-oob.cpp
#include "hal/cfg.h"

namespace cfg = hal::cfg;

void test(const std::uint32_t value)
{
    cfg::write_indexed<cfg::Access::MMIO, cfg::AddrModAb[0][0].Raw, cfg::AddrModAb[0][1].Raw>(2u, value);
}

//--- write-indexed-value-oob.cpp
#include "hal/cfg.h"

namespace cfg = hal::cfg;

void test(const std::uint32_t index)
{
    cfg::write_indexed<cfg::Access::MMIO, cfg::AddrModAb[0][0].SrcAIncr, cfg::AddrModAb[0][1].SrcAIncr>(index, 0xffffffffu);
}
