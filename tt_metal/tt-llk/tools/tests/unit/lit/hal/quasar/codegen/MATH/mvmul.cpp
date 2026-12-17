// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// clang-format on

#include "hal/math/mvmul.h"

#include "hal/sequence.h"

namespace rwc = hal::rwc;

extern "C" __attribute__((noinline, used)) void direct_and_composed_mvmul()
{
    hal::math::mvmul<rwc::addr_mod<0>>();
    hal::math::mvmul<rwc::addr_mod<7>, rwc::ClearDvalid::Both>();
    hal::run(hal::sequence<hal::math::operation::mvmul<rwc::addr_mod<3>, rwc::ClearDvalid::SrcA>()>);
}

extern "C" __attribute__((noinline, used)) void reference_direct_and_composed_mvmul()
{
    TTI_MVMUL(0, 0, 0, 0);
    TTI_MVMUL(3, 0, 7, 0);
    TTI_MVMUL(1, 0, 3, 0);
}
