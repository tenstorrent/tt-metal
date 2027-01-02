// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts.cpp -o %t/asserts.o
// RUN: %{quasar_objdump} -d %t/asserts.o | FileCheck %s --check-prefix=ASSERT
// clang-format on

//--- common.h
#pragma once

#include <cstdint>

#include "hal/scalar.h"

namespace hs = hal::scalar;

//--- codegen.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void local_reg_compile_time()
{
    hs::load_local(hal::gpr<0>(), LOCAL_REGS_BASE);
    hs::load_local(hal::gpr<5>(), LOCAL_REGS_BASE + 0x180u);
    hs::load_local(hal::gpr<63>(), TILE_COUNTERS_BASE - 4u);
    hs::store_local(hal::gpr<0>(), LOCAL_REGS_BASE);
    hs::store_local(hal::gpr<2>(), LOCAL_REGS_BASE + 0x2004u);
    hs::store_local(hal::gpr<63>(), TILE_COUNTERS_BASE - 4u);
}

extern "C" __attribute__((noinline, used)) void reference_local_reg_compile_time()
{
    TTI_LOADREG(0, 0x0u);
    TTI_LOADREG(5, 0x60u);
    TTI_LOADREG(63, 0x2FFFu);
    TTI_STOREREG(0, 0x0u);
    TTI_STOREREG(2, 0x801u);
    TTI_STOREREG(63, 0x2FFFu);
}

extern "C" __attribute__((noinline, used)) void local_reg_runtime(const std::uint32_t addr_a, const std::uint32_t addr_b)
{
    hs::load_local(hal::gpr<3>(), addr_a);
    hs::store_local(hal::gpr<4>(), addr_b);
}

extern "C" __attribute__((noinline, used)) void reference_local_reg_runtime(const std::uint32_t addr_a, const std::uint32_t addr_b)
{
    TT_LOADREG(3, ((addr_a - LOCAL_REGS_BASE) >> 2u) & 0x3ffffu);
    TT_STOREREG(4, ((addr_b - LOCAL_REGS_BASE) >> 2u) & 0x3ffffu);
}

extern "C" __attribute__((noinline, used)) void local_indirect_store_ops()
{
    hs::store_local_indirect(hal::gpr<5>(), hal::gpr<3>());
    hs::store_local_indirect(hal::gpr<63>(), hal::gpr<0>());
}

extern "C" __attribute__((noinline, used)) void reference_local_indirect_store_ops()
{
    TTI_STOREIND(1, 0, 0, 0, 5, 3);
    TTI_STOREIND(1, 0, 0, 0, 63, 0);
}

extern "C" __attribute__((noinline, used)) void l1_load_ops()
{
    hs::load_l1<hs::TransferWidth::Bits128>(hal::gpr<4>(), hal::gpr<1>());
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<3>(), hal::gpr<2>());
    hs::load_l1<hs::TransferWidth::Bits16>(hal::gpr<5>(), hal::gpr<6>());
    hs::load_l1<hs::TransferWidth::Bits8>(hal::gpr<7>(), hal::gpr<8>());
    hs::load_l1<hs::TransferWidth::Bits128>(hal::gpr<8>(), hal::gpr<1>(), hs::auto_inc<hs::AutoIncrement::Bytes16>(hal::gpr_high<0>()));
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<9>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_low<10>()));
    hs::load_l1<hs::TransferWidth::Bits16>(hal::gpr<11>(), hal::gpr<3>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_high<12>()));
    hs::load_l1<hs::TransferWidth::Bits8>(hal::gpr<63>(), hal::gpr<63>(), hs::offset(hal::gpr_high<63>()));
}

extern "C" __attribute__((noinline, used)) void reference_l1_load_ops()
{
    TTI_LOADIND(0, 0, 0, 4, 1);
    TTI_LOADIND(1, 0, 0, 3, 2);
    TTI_LOADIND(2, 0, 0, 5, 6);
    TTI_LOADIND(3, 0, 0, 7, 8);
    TTI_LOADIND(0, 1, 3, 8, 1);
    TTI_LOADIND(1, 20, 2, 9, 2);
    TTI_LOADIND(2, 25, 1, 11, 3);
    TTI_LOADIND(3, 127, 0, 63, 63);
}

extern "C" __attribute__((noinline, used)) void l1_store_ops()
{
    hs::store_l1<hs::TransferWidth::Bits128>(hal::gpr<4>(), hal::gpr<1>());
    hs::store_l1<hs::TransferWidth::Bits32>(hal::gpr<3>(), hal::gpr<2>());
    hs::store_l1<hs::TransferWidth::Bits16>(hal::gpr<5>(), hal::gpr<6>());
    hs::store_l1<hs::TransferWidth::Bits8>(hal::gpr<7>(), hal::gpr<8>());
    hs::store_l1<hs::TransferWidth::Bits128>(hal::gpr<8>(), hal::gpr<1>(), hs::auto_inc<hs::AutoIncrement::Bytes16>(hal::gpr_high<0>()));
    hs::store_l1<hs::TransferWidth::Bits32>(hal::gpr<9>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_low<10>()));
    hs::store_l1<hs::TransferWidth::Bits16>(hal::gpr<11>(), hal::gpr<3>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_high<12>()));
    hs::store_l1<hs::TransferWidth::Bits8>(hal::gpr<63>(), hal::gpr<63>(), hs::offset(hal::gpr_high<63>()));
}

extern "C" __attribute__((noinline, used)) void reference_l1_store_ops()
{
    TTI_STOREIND(0, 1, 0, 0, 4, 1);
    TTI_STOREIND(1, 1, 0, 0, 3, 2);
    TTI_STOREIND(2, 1, 0, 0, 5, 6);
    TTI_STOREIND(3, 1, 0, 0, 7, 8);
    TTI_STOREIND(0, 1, 1, 3, 8, 1);
    TTI_STOREIND(1, 1, 20, 2, 9, 2);
    TTI_STOREIND(2, 1, 25, 1, 11, 3);
    TTI_STOREIND(3, 1, 127, 0, 63, 63);
}

extern "C" __attribute__((noinline, used)) void issue_encoded_operations()
{
    hal::run(hs::operation::load_local(hal::gpr<2>(), LOCAL_REGS_BASE + 0x180u));
    hal::run(hs::operation::store_local(hal::gpr<3>(), LOCAL_REGS_BASE + 0x184u));
    hal::run(hs::operation::store_local_indirect(hal::gpr<4>(), hal::gpr<5>()));
    hal::run(hs::operation::load_l1<hs::TransferWidth::Bits32>(hal::gpr<6>(), hal::gpr<1>()));
    hal::run(hs::operation::load_l1<hs::TransferWidth::Bits128>(hal::gpr<12>(), hal::gpr<1>(), hs::auto_inc<hs::AutoIncrement::Bytes16>(hal::gpr_low<2>())));
    hal::run(hs::operation::store_l1<hs::TransferWidth::Bits16>(hal::gpr<7>(), hal::gpr<1>()));
    hal::run(hs::operation::store_l1<hs::TransferWidth::Bits32>(hal::gpr<8>(), hal::gpr<1>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_high<2>())));
}

extern "C" __attribute__((noinline, used)) void reference_issue_encoded_operations()
{
    TTI_LOADREG(2, 0x60u);
    TTI_STOREREG(3, 0x61u);
    TTI_STOREIND(1, 0, 0, 0, 4, 5);
    TTI_LOADIND(1, 0, 0, 6, 1);
    TTI_LOADIND(0, 4, 3, 12, 1);
    TTI_STOREIND(2, 1, 0, 0, 7, 1);
    TTI_STOREIND(1, 1, 5, 2, 8, 1);
}

//--- asserts.cpp
#include "common.h"

extern "C" void reject_load_local_addr(const std::uint32_t addr)
{
    hs::load_local(hal::gpr<1>(), addr);
}

// ASSERT-LABEL: <reject_load_local_addr>:
// ASSERT: ebreak

extern "C" void reject_store_local_addr(const std::uint32_t addr)
{
    hs::store_local(hal::gpr<1>(), addr);
}

// ASSERT-LABEL: <reject_store_local_addr>:
// ASSERT: ebreak

extern "C" void accept_valid_boundaries()
{
    hs::load_local(hal::gpr<0>(), LOCAL_REGS_BASE);
    hs::load_local(hal::gpr<63>(), TILE_COUNTERS_BASE - 4u);
    hs::store_local(hal::gpr<0>(), LOCAL_REGS_BASE);
    hs::store_local(hal::gpr<63>(), TILE_COUNTERS_BASE - 4u);
}

// ASSERT-LABEL: <accept_valid_boundaries>:
// ASSERT-NOT: ebreak
// ASSERT: ret
