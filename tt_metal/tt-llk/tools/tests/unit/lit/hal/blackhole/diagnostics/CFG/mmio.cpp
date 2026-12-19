// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{blackhole_tensix_diagnose} %{blackhole_unpack_thread}
// RUN: %split-file %s %t
// RUN: not %{diagnose} %t/read-word-tensix.cpp 2>&1 | FileCheck %s --check-prefix=READ_ACCESS
// RUN: not %{diagnose} %t/read-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/write-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/array-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/extract-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/state-read-end.cpp 2>&1 | FileCheck %s --check-prefix=READ_OFFSET
// RUN: not %{diagnose} %t/state-read-wrap.cpp 2>&1 | FileCheck %s --check-prefix=READ_OFFSET
// RUN: not %{diagnose} %t/thread-read-end.cpp 2>&1 | FileCheck %s --check-prefix=READ_OFFSET
// RUN: not %{diagnose} %t/thread-read-wrap.cpp 2>&1 | FileCheck %s --check-prefix=READ_OFFSET
// RUN: not %{diagnose} %t/anchor-read-span.cpp 2>&1 | FileCheck %s --check-prefix=ANCHOR_READ
// RUN: not %{diagnose} %t/anchor-shifted-read-span.cpp 2>&1 | FileCheck %s --check-prefix=ANCHOR_READ
// RUN: not %{diagnose} %t/anchor-section-read-span.cpp 2>&1 | FileCheck %s --check-prefix=ANCHOR_READ
// RUN: not %{diagnose} %t/state-read-target.cpp 2>&1 | FileCheck %s --check-prefix=TARGET_STATE
// RUN: not %{blackhole_tensix_diagnose} %t/thread-read-brisc.cpp 2>&1 | FileCheck %s --check-prefix=BRISC_TARGET
// RUN: not %{blackhole_tensix_diagnose} %t/thread-read-brisc.cpp -DCOMPILE_FOR_TRISC=3 2>&1 | FileCheck %s --check-prefix=TRISC_ID
// RUN: not %{diagnose} %t/extract-wide.cpp 2>&1 | FileCheck %s --check-prefix=EXTRACT_WIDE
// RUN: not %{diagnose} %t/extract-word-crossing.cpp 2>&1 | FileCheck %s --check-prefix=EXTRACT_CROSS
// RUN: not %{diagnose} %t/write-thread.cpp 2>&1 | FileCheck %s --check-prefix=WRITE_THREAD
// RUN: not %{diagnose} %t/write-wide.cpp 2>&1 | FileCheck %s --check-prefix=WRITE_WIDE
// RUN: not %{diagnose} %t/group-thread-mixed.cpp 2>&1 | FileCheck %s --check-prefix=GROUP_THREAD
// RUN: not %{diagnose} %t/array-tensix.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_ACCESS
// RUN: not %{diagnose} %t/array-thread.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_THREAD
// RUN: not %{diagnose} %t/array-cross-end.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_END
// RUN: not %{diagnose} %t/array-outside-start.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_START
// RUN: not %{diagnose} %t/array-source-size.cpp 2>&1 | FileCheck %s --check-prefix=ARRAY_SOURCE
// RUN: not %{diagnose} %t/anchor-array-span.cpp 2>&1 | FileCheck %s --check-prefix=ANCHOR_ARRAY
// RUN: not %{diagnose} %t/anchor-group-without-raw.cpp 2>&1 | FileCheck %s --check-prefix=ANCHOR_GROUP
// RUN: not %{diagnose} %t/bank-write-thread.cpp 2>&1 | FileCheck %s --check-prefix=WRITE_THREAD
// RUN: not %{diagnose} %t/bank-write-wide.cpp 2>&1 | FileCheck %s --check-prefix=WRITE_WIDE
// RUN: not %{diagnose} %t/bank-write-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/bank-read-thread.cpp 2>&1 | FileCheck %s --check-prefix=BANK_READ_THREAD
// RUN: not %{diagnose} %t/bank-read-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/bank-construct.cpp 2>&1 | FileCheck %s --check-prefix=BANK_CONSTRUCT
// RUN: not %{diagnose} %t/indexed-one.cpp 2>&1 | FileCheck %s --check-prefix=INDEXED_ONE
// RUN: not %{diagnose} %t/indexed-thread.cpp 2>&1 | FileCheck %s --check-prefix=WRITE_THREAD
// RUN: not %{diagnose} %t/indexed-section.cpp 2>&1 | FileCheck %s --check-prefix=SECTION
// RUN: not %{diagnose} %t/indexed-shape.cpp 2>&1 | FileCheck %s --check-prefix=INDEXED_SHAPE
// RUN: not %{diagnose} %t/indexed-uneven.cpp 2>&1 | FileCheck %s --check-prefix=INDEXED_SPACING
// RUN: not %{diagnose} %t/indexed-decreasing.cpp 2>&1 | FileCheck %s --check-prefix=INDEXED_SPACING

// State: 40 + 184 reaches word 224; 40 + 0xffffffd8 would wrap to zero.
// Thread: 5 + 63 reaches word 68; 5 + 0xfffffffb would wrap to zero.
// thread-read-brisc.cpp builds without a TRISC thread define, as BRISC does.

// READ_ACCESS: error: static assertion failed: value-returning CFG reads require Access::MMIO
// SECTION: error: static assertion failed: section index out of range for this register
// READ_OFFSET: error: static assertion failed: CFG word offset crosses the selected bank
// ANCHOR_READ: error: static assertion failed: CFG word offset extends past its anchor field
// TARGET_STATE: error: static assertion failed: ThreadTarget applies only to thread CFG reads
// BRISC_TARGET: error: static assertion failed: BRISC thread-CFG reads must explicitly select ThreadTarget::T0, T1, or T2
// TRISC_ID: error: static assertion failed: COMPILE_FOR_TRISC must select TRISC0, TRISC1, or TRISC2
// EXTRACT_WIDE: error: static assertion failed: field wider than 32b cannot be extracted from a single value
// EXTRACT_CROSS: error: static assertion failed: field crosses a CFG word boundary
// WRITE_THREAD: error: static assertion failed: RISC writes target state CFG; use Access::TensixCfgUnit for thread CFG
// WRITE_WIDE: error: static assertion failed: field wider than 32b cannot be written through a single value
// GROUP_THREAD: error: static assertion failed: Access::MMIO cannot write thread CFG assignments
// ARRAY_ACCESS: error: static assertion failed: array writes require Access::MMIO
// ARRAY_THREAD: error: static assertion failed: RISC writes target state CFG{{$}}
// ARRAY_END: error: static assertion failed: CFG array write crosses the end of the state bank
// ARRAY_START: error: static assertion failed: CFG array write starts outside the state bank
// ARRAY_SOURCE: error: static assertion failed: CFG word count exceeds source array
// ANCHOR_ARRAY: error: static assertion failed: CFG array write extends past its anchor field
// ANCHOR_GROUP: error: static assertion failed: whole-word CFG access requires a Field or a field group with a Raw anchor
// BANK_READ_THREAD: error: static assertion failed: the state bank holds state CFG only; read thread CFG with read<Access::MMIO>
// BANK_CONSTRUCT: error: {{.*}}StateBank{{.*}} is private within this context
// INDEXED_ONE: error: static assertion failed: write_indexed selects between at least two fields; use write for one
// INDEXED_SHAPE: error: static assertion failed: write_indexed fields must have the same width and bit position
// INDEXED_SPACING: error: static assertion failed: write_indexed fields must be evenly spaced, increasing words; branch between write calls otherwise
// clang-format on

//--- fields.h
#pragma once

#include <array>
#include <cstdint>

#include "hal/cfg.h"

namespace cfg = hal::cfg;

// Synthetic descriptors reach widths and bank boundaries that no named field occupies.
inline constexpr cfg::Field state_first {cfg::RegisterScope::State, 32, 0, 0, 0, 32, 1, 0};
inline constexpr cfg::Field state_outside {cfg::RegisterScope::State, 32, 224, 0, 0, 32, 1, 0};
inline constexpr cfg::Field state_two_words {cfg::RegisterScope::State, 32, 64, 0, 0, 64, 1, 0};
inline constexpr cfg::Field state_word_crossing {cfg::RegisterScope::State, 32, 64, 0, 28, 8, 1, 0};

// The same 64-bit field spans words 64-66 in S0 (bit 16) and 67-68 in S1 (bit 0).
inline constexpr cfg::Field state_sectioned_wide {cfg::RegisterScope::State, 32, 64, 0, 16, 64, 2, 80};

// A field group without a Raw anchor cannot stand in for a Field.
class GroupWithoutRaw
{
public:
    static constexpr cfg::Field Value {cfg::RegisterScope::State, 32, 64, 0, 0, 32, 1, 0};
};

inline constexpr GroupWithoutRaw group_without_raw {};

//--- read-word-tensix.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::TensixCfgUnit, cfg::PrngSeed::Seed_Val, cfg::Sec::S0>();
}

//--- read-section.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::PrngSeed::Seed_Val, cfg::Sec::S1>();
}

//--- write-section.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::write<cfg::Access::MMIO, cfg::AluAccCtrl::Fp32_enabled, cfg::Sec::S1>(value);
}

//--- array-section.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 1>& values)
{
    cfg::write<cfg::Access::MMIO, cfg::PrngSeed::Seed_Val, cfg::Sec::S1, 1>(values);
}

//--- extract-section.cpp
#include "fields.h"

std::uint32_t probe(std::uint32_t word)
{
    return cfg::extract<cfg::PrngSeed::Seed_Val, cfg::Sec::S1>(word);
}

//--- state-read-end.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::PackGlobalCfgCtl::pack_disable_fast_tile_end_drain, cfg::Sec::S0, 184>();
}

//--- state-read-wrap.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::PackGlobalCfgCtl::pack_disable_fast_tile_end_drain, cfg::Sec::S0, 0xffffffd8u>();
}

//--- thread-read-end.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::SrcASet::Base, cfg::Sec::S0, 63>();
}

//--- thread-read-wrap.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::SrcASet::Base, cfg::Sec::S0, 0xfffffffbu>();
}

//--- anchor-read-span.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::Thcon[cfg::Reg0].TileDescriptor, cfg::Sec::S0, 4>();
}

//--- anchor-shifted-read-span.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, state_sectioned_wide, cfg::Sec::S0, 3>();
}

//--- anchor-section-read-span.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, state_sectioned_wide, cfg::Sec::S1, 2>();
}

//--- state-read-target.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::PrngSeed::Seed_Val, cfg::Sec::S0, 0, cfg::ThreadTarget::T2>();
}

//--- thread-read-brisc.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::read_word<cfg::Access::MMIO, cfg::SrcASet::Base, cfg::Sec::S0>();
}

//--- extract-wide.cpp
#include "fields.h"

std::uint32_t probe(std::uint32_t word)
{
    return cfg::extract<state_two_words, cfg::Sec::S0>(word);
}

//--- extract-word-crossing.cpp
#include "fields.h"

std::uint32_t probe(std::uint32_t word)
{
    return cfg::extract<state_word_crossing, cfg::Sec::S0>(word);
}

//--- write-thread.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::write<cfg::Access::MMIO, cfg::SrcASet::Base, cfg::Sec::S0>(value);
}

//--- write-wide.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::write<cfg::Access::MMIO, state_two_words, cfg::Sec::S0>(value);
}

//--- group-thread-mixed.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::write<cfg::Access::MMIO>(cfg::set<cfg::AluAccCtrl::Fp32_enabled, cfg::Sec::S0>(value), cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 1>());
}

//--- array-tensix.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 1>& values)
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PrngSeed::Seed_Val, cfg::Sec::S0, 1>(values);
}

//--- array-thread.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 1>& values)
{
    cfg::write<cfg::Access::MMIO, cfg::SrcASet::Base, cfg::Sec::S0, 1>(values);
}

//--- array-cross-end.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 3>& values)
{
    cfg::write<cfg::Access::MMIO, cfg::ChickenBits::sfpu_scbd_disable, cfg::Sec::S0, 3>(values);
}

//--- array-outside-start.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 1>& values)
{
    cfg::write<cfg::Access::MMIO, state_outside, cfg::Sec::S0, 1>(values);
}

//--- array-source-size.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 1>& values)
{
    cfg::write<cfg::Access::MMIO, state_first, cfg::Sec::S0, 2>(values);
}

//--- anchor-array-span.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 5>& values)
{
    cfg::write<cfg::Access::MMIO, cfg::Thcon[cfg::Reg0].TileDescriptor, cfg::Sec::S0, 5>(values);
}

//--- anchor-group-without-raw.cpp
#include "fields.h"

void probe(const std::array<std::uint32_t, 1>& values)
{
    cfg::write<cfg::Access::MMIO, group_without_raw, cfg::Sec::S0, 1>(values);
}

//--- bank-write-thread.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::state_bank().write<cfg::SrcASet::Base, cfg::Sec::S0>(value);
}

//--- bank-write-wide.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::state_bank().write<state_two_words, cfg::Sec::S0>(value);
}

//--- bank-write-section.cpp
#include "fields.h"

void probe(std::uint32_t value)
{
    cfg::state_bank().write<state_first, cfg::Sec::S1>(value);
}

//--- bank-read-thread.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::state_bank().read<cfg::SrcASet::Base, cfg::Sec::S0>();
}

//--- bank-read-section.cpp
#include "fields.h"

std::uint32_t probe()
{
    return cfg::state_bank().read<state_first, cfg::Sec::S1>();
}

//--- bank-construct.cpp
#include "fields.h"

// Only state_bank() builds a bank, so a bank always comes from ckernel::cfg_state_id.
void probe(volatile std::uint32_t tt_reg_ptr* words)
{
    const cfg::StateBank bank {words};
}

//--- indexed-fields.h
#pragma once

#include "fields.h"

inline constexpr cfg::Field word_100 {cfg::RegisterScope::State, 32, 100, 0, 0, 32, 1, 0};
inline constexpr cfg::Field word_101 {cfg::RegisterScope::State, 32, 101, 0, 0, 32, 1, 0};
inline constexpr cfg::Field word_102 {cfg::RegisterScope::State, 32, 102, 0, 0, 32, 1, 0};
inline constexpr cfg::Field word_104 {cfg::RegisterScope::State, 32, 104, 0, 0, 32, 1, 0};
inline constexpr cfg::Field word_101_low {cfg::RegisterScope::State, 32, 101, 0, 0, 16, 1, 0};

//--- indexed-one.cpp
#include "indexed-fields.h"

void probe(std::uint32_t index, std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, word_100>(index, value);
}

//--- indexed-thread.cpp
#include "indexed-fields.h"

void probe(std::uint32_t index, std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, cfg::SrcASet::Base, cfg::SrcASet::Base>(index, value);
}

//--- indexed-section.cpp
#include "indexed-fields.h"

void probe(std::uint32_t index, std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S1, word_100, word_101>(index, value);
}

//--- indexed-shape.cpp
#include "indexed-fields.h"

// Same spacing, but the second field is only the low half of its word.
void probe(std::uint32_t index, std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, word_100, word_101_low>(index, value);
}

//--- indexed-uneven.cpp
#include "indexed-fields.h"

// Words 100, 101, 104: no single stride reaches all three.
void probe(std::uint32_t index, std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, word_100, word_101, word_104>(index, value);
}

//--- indexed-decreasing.cpp
#include "indexed-fields.h"

void probe(std::uint32_t index, std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, word_102, word_100>(index, value);
}
