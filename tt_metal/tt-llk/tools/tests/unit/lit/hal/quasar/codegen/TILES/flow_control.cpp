// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_objdump} -h %t/codegen.o | FileCheck %s --check-prefix=NO_RODATA
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::tiles function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "hal/mop.h"
#include "hal/tiles.h"

//--- codegen.cpp
#include "common.h"

namespace tiles = hal::tiles;
using Target    = hal::sync::StallTarget;

// -----------------------------------------------------------------------------
// Compile-time constants: must lower to immediate TTI_* instructions
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void insn_constants()
{
    tiles::counter<0>().wait_tiles<Target::Unpack>(4u);
    tiles::counter<15>().wait_free<Target::Pack>(8u);
    tiles::counter<15>().push<tiles::PackerMask::Packer0>(8u);
    tiles::counter<0>().pop<tiles::UnpackerMask::Unpacker01>(4u);
    tiles::counter<31>().push<tiles::PackerMask::All>(0u);
    tiles::counter<16>().pop<tiles::UnpackerMask::Unpacker2>(1023u);
    tiles::counter<31>().wait_tiles<Target::Unpack | Target::Sync>(1023u);
    tiles::counter<1>().wait_free<Target::All>(1u);
}

extern "C" __attribute__((noinline, used)) void reference_insn_constants()
{
    TTI_WAIT_TILES(ckernel::p_stall::STALL_UNPACK, 4u, 0u);
    TTI_WAIT_FREE(ckernel::p_stall::STALL_PACK, 8u, 15u);
    TTI_PUSH_TILES(0x1u, 8u, 15u);
    TTI_POP_TILES(0x3u, 4u, 0u);
    TTI_PUSH_TILES(0x3u, 0u, 31u);
    TTI_POP_TILES(0x4u, 1023u, 16u);
    TTI_WAIT_TILES(ckernel::p_stall::STALL_UNPACK | ckernel::p_stall::STALL_SYNC, 1023u, 31u);
    TTI_WAIT_FREE(0x1ffu, 1u, 1u);
}

// -----------------------------------------------------------------------------
// Runtime counter ID and tile counts: must match TT_* instructions (zero zext.b)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void insn_runtime(const std::uint32_t id, const std::uint32_t num_tiles)
{
    const tiles::TileCounter tc = tiles::counter(id);
    tc.wait_tiles<Target::Unpack>(num_tiles);
    tc.wait_free<Target::Pack>(num_tiles);
    tc.push<tiles::PackerMask::Packer0>(num_tiles);
    tc.pop<tiles::UnpackerMask::Unpacker0 | tiles::UnpackerMask::Unpacker1>(num_tiles);
}

extern "C" __attribute__((noinline, used)) void reference_insn_runtime(const std::uint32_t id, const std::uint32_t num_tiles)
{
    TT_WAIT_TILES(ckernel::p_stall::STALL_UNPACK, num_tiles, id);
    TT_WAIT_FREE(ckernel::p_stall::STALL_PACK, num_tiles, id);
    TT_PUSH_TILES(0x1u, num_tiles, id);
    TT_POP_TILES(0x3u, num_tiles, id);
}

// Split DFBs in llk_io_pack.h and llk_io_unpack.h bind the counter IDs and
// fanout at runtime. Even for a fixed eight-tile block each credit is a live
// share. One representative transfer separates waits from credit updates.
extern "C" __attribute__((noinline, used)) void dfb_split_push(const std::uint32_t *ids, std::uint32_t count)
{
    const auto share = 8u / count;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        tiles::counter(ids[i]).wait_free<Target::Pack>(share);
    }
    TTI_PACR0_TILE(0u, 0u, 0u, 1u);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        tiles::counter(ids[i]).push<tiles::PackerMask::Packer0>(share);
    }
}

extern "C" __attribute__((noinline, used)) void reference_dfb_split_push(const std::uint32_t *ids, std::uint32_t count)
{
    const auto share = 8u / count;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TT_WAIT_FREE(ckernel::p_stall::STALL_PACK, share, ids[i]);
    }
    TTI_PACR0_TILE(0u, 0u, 0u, 1u);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TT_PUSH_TILES(0x1u, share, ids[i]);
    }
}

extern "C" __attribute__((noinline, used)) void dfb_split_pop(const std::uint32_t *ids, std::uint32_t count)
{
    const auto share = 8u / count;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        tiles::counter(ids[i]).wait_tiles<Target::Unpack>(share);
    }
    hal::sync::wait::unit_idle<hal::sync::BusyUnit::Sync>();
    TTI_UNPACR0_TILE(0u, 0u, 0u, 1u);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        tiles::counter(ids[i]).pop<tiles::UnpackerMask::Unpacker01>(share);
    }
}

extern "C" __attribute__((noinline, used)) void reference_dfb_split_pop(const std::uint32_t *ids, std::uint32_t count)
{
    const auto share = 8u / count;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TT_WAIT_TILES(ckernel::p_stall::STALL_UNPACK, share, ids[i]);
    }
    ckernel::wait_sync_idle();
    TTI_UNPACR0_TILE(0u, 0u, 0u, 1u);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TT_POP_TILES(0x3u, share, ids[i]);
    }
}

// -----------------------------------------------------------------------------
// MOP Template 1 composition with .operation() encoders
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void program_mop_with_tiles()
{
    hal::mop::program(hal::mop::outer<1u>(
        tiles::counter<2>().operation().wait_tiles<Target::Unpack>(1u),
        hal::mop::inner<4u>(tiles::counter<2>().operation().pop<tiles::UnpackerMask::Unpacker0>(1u)),
        tiles::counter<3>().operation().push<tiles::PackerMask::Packer0>(4u)));
}

extern "C" __attribute__((noinline, used)) void reference_program_mop_with_tiles()
{
    constexpr std::uint32_t wait_op = TT_OP_WAIT_TILES(ckernel::p_stall::STALL_UNPACK, 1u, 2u);
    constexpr std::uint32_t pop_op  = TT_OP_POP_TILES(0x1u, 1u, 2u);
    constexpr std::uint32_t push_op = TT_OP_PUSH_TILES(0x1u, 4u, 3u);

    hal::sync::wait::mop_expander_idle();
    auto *const regs              = reinterpret_cast<volatile mop_config_regs_t *>(MOP_CFG_BASE);
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = wait_op;
    regs->BANK0_LOOP_END_INSTR0   = push_op;
    regs->BANK0_LOOP_END_INSTR1   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = pop_op;
    regs->BANK0_LOOP_INSTR1       = TT_OP_NOP;
    regs->BANK0_LOOP0_LAST_INSTR  = pop_op;
    regs->BANK0_LOOP1_LAST_INSTR  = pop_op;
}

// -----------------------------------------------------------------------------
// MMIO constant-counter reads and writes
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) std::uint32_t mmio_constants()
{
    const auto mmio = tiles::counter<0>().mmio();
    mmio.reset();
    mmio.set_capacity(16u);
    mmio.post(2u);
    mmio.ack(1u);
    const std::uint32_t cap   = mmio.capacity();
    const std::uint32_t avail = mmio.tiles_available();
    const std::uint32_t space = mmio.space_available();
    return cap + avail + space;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_mmio_constants()
{
    ckernel::trisc::tile_counters[0].f.reset        = 1u;
    ckernel::trisc::tile_counters[0].f.buf_capacity = 16u;
    ckernel::trisc::tile_counters[0].f.posted       = 2u;
    ckernel::trisc::tile_counters[0].f.acked        = 1u;
    const std::uint32_t cap                         = ckernel::trisc::tile_counters[0].f.buf_capacity & 0xffffu;
    const std::uint32_t avail                       = ckernel::trisc::tile_counters[0].f.posted & 0xffffu;
    const std::uint32_t space                       = ckernel::trisc::tile_counters[0].f.acked & 0xffffu;
    return cap + avail + space;
}

// -----------------------------------------------------------------------------
// MMIO runtime-counter reads, writes, and poll loops
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) std::uint32_t mmio_runtime(const std::uint32_t id, const std::uint32_t cap, const std::uint32_t n)
{
    const auto mmio = tiles::counter(id).mmio();
    mmio.reset();
    mmio.set_capacity(cap);
    mmio.post(n);
    mmio.ack(n);
    mmio.wait_tiles(n);
    mmio.wait_free(n);
    const std::uint32_t avail = mmio.tiles_available();
    const std::uint32_t space = mmio.space_available();
    return (avail << 16u) | space;
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_mmio_runtime(const std::uint32_t id, const std::uint32_t cap, const std::uint32_t n)
{
    ckernel::trisc::tile_counters[id].f.reset        = 1u;
    ckernel::trisc::tile_counters[id].f.buf_capacity = cap;
    ckernel::trisc::tile_counters[id].f.posted       = n;
    ckernel::trisc::tile_counters[id].f.acked        = n;
    while ((ckernel::trisc::tile_counters[id].f.posted & 0xffffu) < n)
    {
    }
    while ((ckernel::trisc::tile_counters[id].f.acked & 0xffffu) < n)
    {
    }
    const std::uint32_t avail = ckernel::trisc::tile_counters[id].f.posted & 0xffffu;
    const std::uint32_t space = ckernel::trisc::tile_counters[id].f.acked & 0xffffu;
    return (avail << 16u) | space;
}

//--- asserts.cpp
#include "common.h"

namespace tiles = hal::tiles;
using Target    = hal::sync::StallTarget;

// ASSERT-LABEL: <assert_valid_constants>:
// ASSERT-NOT: ebreak
// ASSERT: ret
extern "C" __attribute__((noinline, used)) std::uint32_t assert_valid_constants()
{
    tiles::counter<0>().wait_tiles<Target::Unpack>(0x3ffu);
    tiles::counter<31>().wait_free<Target::Pack>(0x3ffu);
    tiles::counter<15>().push<tiles::PackerMask::All>(0u);
    tiles::counter<16>().pop<tiles::UnpackerMask::All>(0x3ffu);
    tiles::counter<0>().mmio().reset();
    tiles::counter<31>().mmio().set_capacity(0x7fffu);
    tiles::counter<0>().mmio().post(0xffffu);
    tiles::counter<31>().mmio().ack(0xffffu);
    return tiles::counter<0>().mmio().tiles_available() + tiles::counter<31>().mmio().space_available();
}

// ASSERT-LABEL: <checked_counter_factory>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) tiles::TileCounter checked_counter_factory(const std::uint32_t id)
{
    return tiles::counter(id);
}

// ASSERT-LABEL: <checked_wait_tiles>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) void checked_wait_tiles(const tiles::TileCounter tc, const std::uint32_t n)
{
    tc.wait_tiles<Target::Unpack>(n);
}

// ASSERT-LABEL: <checked_push>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) void checked_push(const tiles::TileCounter tc, const std::uint32_t n)
{
    tc.push<tiles::PackerMask::Packer0>(n);
}

// ASSERT-LABEL: <checked_mmio_post>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) void checked_mmio_post(const tiles::TileCounter tc, const std::uint32_t n)
{
    tc.mmio().post(n);
}

// ASSERT-LABEL: <checked_mmio_set_capacity>:
// ASSERT: {{ebreak|unimp|0000}}
extern "C" __attribute__((noinline, used)) void checked_mmio_set_capacity(const tiles::TileCounter tc, const std::uint32_t cap)
{
    tc.mmio().set_capacity(cap);
}
