// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/encodings.cpp
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/empty.cpp 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/raw.cpp 2>&1 | FileCheck %s --check-prefix=STEP
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/live.cpp 2>&1 | FileCheck %s --check-prefix=LIVE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/nested-replay.cpp 2>&1 | FileCheck %s --check-prefix=FORBIDDEN
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/mop.cpp 2>&1 | FileCheck %s --check-prefix=FORBIDDEN
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/overflow.cpp 2>&1 | FileCheck %s --check-prefix=OVERFLOW
// RUN: not %{quasar_tensix_diagnose} %{quasar_pack_thread} -O0 -UENABLE_LLK_ASSERT %t/overflow.cpp 2>&1 | FileCheck %s --check-prefix=OVERFLOW
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/subrange.cpp 2>&1 | FileCheck %s --check-prefix=SUBRANGE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/live-count.cpp 2>&1 | FileCheck %s --check-prefix=LIVE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} -O0 -UENABLE_LLK_ASSERT %t/live-start.cpp 2>&1 | FileCheck %s --check-prefix=LIVE
//
// EMPTY: error: static assertion failed: A HAL sequence must not be empty
// STEP: error: static assertion failed: Sequence requires a HAL Operation or Sequence; encode descriptors with their operation:: encoder
// LIVE: is not a constant expression
// FORBIDDEN: error: static assertion failed: Replay cannot record REPLAY, MOP, MOP_CFG, RV_WRCFG, RV_UNPACR or RV_PACR
// OVERFLOW: error: static assertion failed: Replay range must be nonempty and fit in the active bank
// SUBRANGE: error: static assertion failed: Replay subrange must fit in the recorded image
// clang-format on

//--- encodings.cpp
#include "hal/utils/sequence.h"

#include <cstdint>

#include "hal/nop.h"
#include "hal/replay.h"

static_assert(sizeof(hal::Operation) == sizeof(std::uint32_t));
static_assert(std::is_trivially_copyable_v<hal::Operation>);
static_assert(!std::is_constructible_v<hal::Operation, std::uint32_t>);
static_assert(std::is_const_v<decltype(hal::Operation::word)>);
constexpr auto pair = hal::sequence<hal::nop::operation::thread(), hal::nop::operation::scalar()>;
static_assert(pair.count == 2 && std::is_empty_v<decltype(pair)>);
static_assert(std::is_same_v<decltype(hal::sequence<pair>), decltype(pair)>);
static_assert(hal::sequence<pair, pair>.count == 4);

// `RV_*` instructions and MOP_CFG have no public Operation factory. Exercise the
// replay filter directly with nonzero operand bits in the test-only encodings.
template <std::uint32_t Word>
constexpr bool recordable = hal::replay::detail::recordable(hal::detail::make_operation(Word));
static_assert(!recordable<TT_OP_MOP_CFG(1)>);
static_assert(!recordable<TT_OP_RV_WRCFG(1, 0, 2, 3, 4)>);
static_assert(!recordable<TT_OP_RV_UNPACR(1, 2, 3)>);
static_assert(!recordable<TT_OP_RV_PACR(1, 2, 3)>);
static_assert(recordable<TT_OP_NOP>);

//--- empty.cpp
#include "hal/utils/sequence.h"
constexpr auto invalid = hal::sequence<>;

//--- raw.cpp
#include "hal/utils/sequence.h"
constexpr auto invalid = hal::sequence<TT_OP_NOP>;

//--- live.cpp
#include "hal/utils/sequence.h"

void probe(hal::Operation op)
{
    hal::run(hal::sequence<op>);
}

//--- nested-replay.cpp
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/utils/sequence.h"

void probe()
{
    constexpr auto nested = hal::sequence<hal::replay::Range<4, 2> {}.operation()>;
    hal::replay::record<0>(hal::sequence<hal::nop::operation::thread(), nested>);
}

//--- mop.cpp
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/utils/sequence.h"

void probe()
{
    using Loop = hal::mop::Slot<hal::mop::MopTemplate::Template0>;
    hal::replay::record<0>(hal::sequence<Loop::operation<2, 0x1u>()>);
}

//--- overflow.cpp
#include "hal/replay.h"
#include "hal/rwc/planner.h"
#include "hal/utils/sequence.h"

void probe()
{
    namespace rwc = hal::rwc;
    // One counter update encodes to two words. Counting updates would miss this overflow.
    constexpr rwc::Counters step {.src_a = rwc::Set(1), .dest = rwc::Set(2)};
    hal::replay::record<hal::replay::BUFFER_SIZE<> - 1>(rwc::operation::set<step>());
}

//--- subrange.cpp
#include "hal/replay.h"
constexpr auto invalid = hal::replay::Range<4, 2> {}.subrange<1, 2>();

//--- live-count.cpp
#include "hal/replay.h"

void probe(unsigned count)
{
    hal::replay::record<0, hal::replay::unchecked<count>>([] { TTI_NOP; });
}

//--- live-start.cpp
#include "hal/replay.h"

void probe(unsigned start)
{
    hal::replay::Range<start, 1> {}.run();
}
