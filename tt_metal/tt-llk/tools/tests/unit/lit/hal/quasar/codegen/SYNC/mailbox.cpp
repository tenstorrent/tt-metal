// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/codegen.cpp -o %t/codegen.o
// RUN: %{quasar_objdump} -drz %t/codegen.o > %t/codegen.dump
// RUN: %{quasar_compare_codegen} %t/codegen.dump
// clang-format on

//--- codegen.cpp
#include <cstdint>

#include "hal/sync.h"

namespace hs = hal::sync;

// Compiled for the Math thread (TRISC1); valid peers are TRISC0, TRISC2, and TRISC3.
extern "C" __attribute__((noinline, used)) void mailbox_write_compile_time(const std::uint32_t value)
{
    hs::mailbox::write<hal::Thread::Unpack>(value);
    hs::mailbox::write<hal::Thread::Pack>(value + 1u);
    hs::mailbox::write<hal::Thread::Sfpu>(value + 2u);
}

extern "C" __attribute__((noinline, used)) void reference_mailbox_write_compile_time(const std::uint32_t value)
{
    ckernel::mailbox_base[0][0] = value;
    ckernel::mailbox_base[2][0] = value + 1u;
    ckernel::mailbox_base[3][0] = value + 2u;
}

extern "C" __attribute__((noinline, used)) std::uint32_t mailbox_read_t0()
{
    return hs::mailbox::read<hal::Thread::Unpack>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_mailbox_read_t0()
{
    return hal::detail::load_blocking(&ckernel::mailbox_base[0][0]);
}

extern "C" __attribute__((noinline, used)) std::uint32_t mailbox_read_t3()
{
    return hs::mailbox::read<hal::Thread::Sfpu>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_mailbox_read_t3()
{
    return hal::detail::load_blocking(&ckernel::mailbox_base[3][0]);
}

extern "C" __attribute__((noinline, used)) std::uint32_t mailbox_has_data_compile_time()
{
    return static_cast<std::uint32_t>(hs::mailbox::has_data<hal::Thread::Unpack>()) + static_cast<std::uint32_t>(hs::mailbox::has_data<hal::Thread::Pack>());
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_mailbox_has_data_compile_time()
{
    return static_cast<std::uint32_t>(ckernel::mailbox_base[0][1] > 0) + static_cast<std::uint32_t>(ckernel::mailbox_base[2][1] > 0);
}
