// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// DEFINE: %{diagnose} = %{quasar_tensix_diagnose} %{quasar_math_thread}
// RUN: %split-file %s %t
// RUN: %{diagnose} %t/valid.cpp
// RUN: %{diagnose} -DENABLE_LLK_ASSERT %t/valid.cpp
// RUN: not %{diagnose} %t/load-local-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/store-local-src-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/store-local-ind-addr-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/load-l1-dst-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/store-l1-offset-oob.cpp 2>&1 | FileCheck %s --check-prefix=GPR_OOB
// RUN: not %{diagnose} %t/bad-load-width.cpp 2>&1 | FileCheck %s --check-prefix=BAD_WIDTH
// RUN: not %{diagnose} %t/bad-store-width.cpp 2>&1 | FileCheck %s --check-prefix=BAD_WIDTH
// RUN: not %{diagnose} %t/bad-offset-type.cpp 2>&1 | FileCheck %s --check-prefix=BAD_OFFSET
// RUN: not %{diagnose} %t/auto-inc-none.cpp 2>&1 | FileCheck %s --check-prefix=INC_NONE
// RUN: not %{diagnose} %t/bad-auto-inc.cpp 2>&1 | FileCheck %s --check-prefix=BAD_INC
// RUN: not %{diagnose} %t/load-128-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=LOAD_ALIGN
// RUN: not %{diagnose} %t/store-128-unaligned.cpp 2>&1 | FileCheck %s --check-prefix=STORE_ALIGN
// RUN: not %{diagnose} %t/offset-zero.cpp 2>&1 | FileCheck %s --check-prefix=OFF_ZERO
// RUN: not %{diagnose} %t/auto-inc-zero.cpp 2>&1 | FileCheck %s --check-prefix=OFF_ZERO
// RUN: not %{diagnose} %t/load-overlap-32.cpp 2>&1 | FileCheck %s --check-prefix=OVERLAP
// RUN: not %{diagnose} %t/load-overlap-16-low.cpp 2>&1 | FileCheck %s --check-prefix=OVERLAP
// RUN: not %{diagnose} %t/load-overlap-128.cpp 2>&1 | FileCheck %s --check-prefix=OVERLAP
// RUN: not %{diagnose} %t/constexpr-load-below-base.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-load-at-end.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-store-cfg-alias.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{diagnose} %t/constexpr-store-misaligned.cpp 2>&1 | FileCheck %s --check-prefix=TRAP
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/runtime-lit-load-below.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/runtime-lit-load-below.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/runtime-lit-store-end.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/runtime-lit-store-end.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -c %t/runtime-lit-store-unaligned.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/runtime-lit-store-unaligned.cpp -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST_ERR

// GPR_OOB: error: static assertion failed: GPR index must be in [0, 63]
// BAD_WIDTH: error: static assertion failed: Scalar-unit transfer width must be Bits128, Bits32, Bits16, or Bits8
// BAD_OFFSET: error: static assertion failed: Scalar-unit L1 offset operand must be omitted, hal::scalar::offset(gpr_half), or hal::scalar::auto_inc<Inc>(gpr_half)
// INC_NONE: error: static assertion failed: auto_inc() requires a non-zero AutoIncrement (Bytes2, Bytes4, or Bytes16); use offset() for no increment
// BAD_INC: error: static assertion failed: Scalar-unit auto-increment must be None, Bytes2, Bytes4, or Bytes16
// LOAD_ALIGN: error: static assertion failed: 128-bit LOADIND destination GPR must be 4-word aligned
// STORE_ALIGN: error: static assertion failed: 128-bit STOREIND source GPR must be 4-word aligned
// OFF_ZERO: error: static assertion failed: Indirect L1 byte offset cannot use hal::gpr_low<0>()
// OVERLAP: error: static assertion failed: LOADIND destination GPR must not overlap the auto-incremented offset GPR
// TRAP: error: {{.*}}__builtin_trap(){{.*}} is not a constant expression
// CONST_ERR: error: {{.*}}HAL requirement violated by a compile-time constant
// clang-format on

//--- common.h
#include <cstdint>

#include "hal/scalar.h"

namespace hs = hal::scalar;

//--- valid.cpp
#include "common.h"

// Absolute instruction words for LOADREG and STOREREG.
static_assert(hs::operation::load_local(hal::gpr<0>(), LOCAL_REGS_BASE) == 0x68000000u);
static_assert(hs::operation::load_local(hal::gpr<5>(), LOCAL_REGS_BASE + 0x180u) == 0x68140060u);
static_assert(hs::operation::load_local(hal::gpr<63>(), TILE_COUNTERS_BASE - 4u) == 0x68FC2FFFu);
static_assert(hs::operation::store_local(hal::gpr<0>(), LOCAL_REGS_BASE) == 0x67000000u);
static_assert(hs::operation::store_local(hal::gpr<2>(), LOCAL_REGS_BASE + 0x2004u) == 0x67080801u);
static_assert(hs::operation::store_local(hal::gpr<63>(), TILE_COUNTERS_BASE - 4u) == 0x67FC2FFFu);

// Absolute instruction words for STOREIND MemSel=0 (local indirect).
static_assert(hs::operation::store_local_indirect(hal::gpr<5>(), hal::gpr<3>()) == 0x66400143u);
static_assert(hs::operation::store_local_indirect(hal::gpr<63>(), hal::gpr<63>()) == 0x66400FFFu);

// Absolute instruction words for LOADIND across widths, offsets, and auto-increments.
static_assert(hs::operation::load_l1<hs::TransferWidth::Bits128>(hal::gpr<4>(), hal::gpr<1>()) == 0x49000101u);
static_assert(hs::operation::load_l1<hs::TransferWidth::Bits32>(hal::gpr<3>(), hal::gpr<2>()) == 0x494000C2u);
static_assert(
    hs::operation::load_l1<hs::TransferWidth::Bits16>(hal::gpr<7>(), hal::gpr<6>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_low<2>())) == 0x498111C6u);
static_assert(
    hs::operation::load_l1<hs::TransferWidth::Bits32>(hal::gpr<3>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_high<0>())) ==
    0x494060C2u);
static_assert(
    hs::operation::load_l1<hs::TransferWidth::Bits8>(hal::gpr<62>(), hal::gpr<63>(), hs::auto_inc<hs::AutoIncrement::Bytes16>(hal::gpr_high<63>())) ==
    0x49DFFFBFu);
// Non-incrementing offset may safely share a GPR with the load destination.
static_assert(hs::operation::load_l1<hs::TransferWidth::Bits32>(hal::gpr<9>(), hal::gpr<2>(), hs::offset(hal::gpr_low<9>())) == 0x49448242u);
// 8-bit and 16-bit loads preserve bits [31:16], so gpr_high<Dst> does not overlap the destination.
static_assert(
    hs::operation::load_l1<hs::TransferWidth::Bits16>(hal::gpr<9>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_high<9>())) ==
    0x4984D242u);
static_assert(
    hs::operation::load_l1<hs::TransferWidth::Bits8>(hal::gpr<9>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_high<9>())) == 0x49C4D242u);

// Absolute instruction words for STOREIND MemSel=1 across widths, offsets, and auto-increments.
static_assert(hs::operation::store_l1<hs::TransferWidth::Bits128>(hal::gpr<8>(), hal::gpr<1>()) == 0x66200201u);
static_assert(hs::operation::store_l1<hs::TransferWidth::Bits32>(hal::gpr<3>(), hal::gpr<2>()) == 0x666000C2u);
static_assert(
    hs::operation::store_l1<hs::TransferWidth::Bits16>(hal::gpr<7>(), hal::gpr<6>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_low<2>())) ==
    0x66A111C6u);
static_assert(
    hs::operation::store_l1<hs::TransferWidth::Bits32>(hal::gpr<3>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_high<0>())) ==
    0x666060C2u);
static_assert(
    hs::operation::store_l1<hs::TransferWidth::Bits8>(hal::gpr<63>(), hal::gpr<63>(), hs::auto_inc<hs::AutoIncrement::Bytes16>(hal::gpr_high<63>())) ==
    0x66FFFFFFu);

void valid_calls()
{
    hs::load_local(hal::gpr<1>(), LOCAL_REGS_BASE + 0x180u);
    hs::store_local(hal::gpr<1>(), LOCAL_REGS_BASE + 0x180u);
    hs::store_local_indirect(hal::gpr<1>(), hal::gpr<2>());
    hs::load_l1<hs::TransferWidth::Bits128>(hal::gpr<0>(), hal::gpr<1>());
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<2>(), hal::gpr<1>(), hs::offset(hal::gpr_high<0>()));
    hs::store_l1<hs::TransferWidth::Bits128>(hal::gpr<4>(), hal::gpr<1>());
    hs::store_l1<hs::TransferWidth::Bits16>(hal::gpr<2>(), hal::gpr<1>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_low<3>()));
}

//--- load-local-dst-oob.cpp
#include "common.h"

void f()
{
    hs::load_local(hal::gpr<64>(), LOCAL_REGS_BASE);
}

//--- store-local-src-oob.cpp
#include "common.h"

void f()
{
    hs::store_local(hal::gpr<64>(), LOCAL_REGS_BASE);
}

//--- store-local-ind-addr-oob.cpp
#include "common.h"

void f()
{
    hs::store_local_indirect(hal::gpr<0>(), hal::gpr<64>());
}

//--- load-l1-dst-oob.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<64>(), hal::gpr<0>());
}

//--- store-l1-offset-oob.cpp
#include "common.h"

void f()
{
    hs::store_l1<hs::TransferWidth::Bits32>(hal::gpr<0>(), hal::gpr<1>(), hs::offset(hal::gpr_high<64>()));
}

//--- bad-load-width.cpp
#include "common.h"

void f()
{
    hs::load_l1<static_cast<hs::TransferWidth>(4)>(hal::gpr<0>(), hal::gpr<1>());
}

//--- bad-store-width.cpp
#include "common.h"

void f()
{
    hs::store_l1<static_cast<hs::TransferWidth>(4)>(hal::gpr<0>(), hal::gpr<1>());
}

//--- bad-offset-type.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<0>(), hal::gpr<1>(), hal::gpr_low<2>());
}

//--- auto-inc-none.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<0>(), hal::gpr<1>(), hs::auto_inc<hs::AutoIncrement::None>(hal::gpr_high<0>()));
}

//--- bad-auto-inc.cpp
#include "common.h"

void f()
{
    hs::store_l1<hs::TransferWidth::Bits32>(hal::gpr<0>(), hal::gpr<1>(), hs::auto_inc<static_cast<hs::AutoIncrement>(4)>(hal::gpr_high<0>()));
}

//--- load-128-unaligned.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits128>(hal::gpr<1>(), hal::gpr<0>());
}

//--- store-128-unaligned.cpp
#include "common.h"

void f()
{
    hs::store_l1<hs::TransferWidth::Bits128>(hal::gpr<2>(), hal::gpr<0>());
}

//--- offset-zero.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<1>(), hal::gpr<0>(), hs::offset(hal::gpr_low<0>()));
}

//--- auto-inc-zero.cpp
#include "common.h"

void f()
{
    hs::store_l1<hs::TransferWidth::Bits32>(hal::gpr<1>(), hal::gpr<0>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_low<0>()));
}

//--- load-overlap-32.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits32>(hal::gpr<9>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes4>(hal::gpr_low<9>()));
}

//--- load-overlap-16-low.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits16>(hal::gpr<9>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes2>(hal::gpr_low<9>()));
}

//--- load-overlap-128.cpp
#include "common.h"

void f()
{
    hs::load_l1<hs::TransferWidth::Bits128>(hal::gpr<8>(), hal::gpr<2>(), hs::auto_inc<hs::AutoIncrement::Bytes16>(hal::gpr_high<11>()));
}

//--- constexpr-load-below-base.cpp
#include "common.h"

constexpr auto bad = hs::operation::load_local(hal::gpr<0>(), LOCAL_REGS_BASE - 4u);

//--- constexpr-load-at-end.cpp
#include "common.h"

constexpr auto bad = hs::operation::load_local(hal::gpr<0>(), TILE_COUNTERS_BASE);

//--- constexpr-store-cfg-alias.cpp
#include "common.h"

constexpr auto bad = hs::operation::store_local(hal::gpr<0>(), CFG_REGS_BASE);

//--- constexpr-store-misaligned.cpp
#include "common.h"

constexpr auto bad = hs::operation::store_local(hal::gpr<0>(), LOCAL_REGS_BASE + 2u);

//--- runtime-lit-load-below.cpp
#include "common.h"

void f()
{
    hs::load_local(hal::gpr<0>(), LOCAL_REGS_BASE - 4u);
}

//--- runtime-lit-store-end.cpp
#include "common.h"

void f()
{
    hs::store_local(hal::gpr<0>(), TILE_COUNTERS_BASE);
}

//--- runtime-lit-store-unaligned.cpp
#include "common.h"

void f()
{
    hs::store_local(hal::gpr<0>(), LOCAL_REGS_BASE + 1u);
}
