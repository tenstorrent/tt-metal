// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t1_math.cpp -o %t/t1_math.o
// RUN: %{quasar_objdump} -drz %t/t1_math.o > %t/t1_math.dump
// RUN: %{quasar_compare_codegen} %t/t1_math.dump
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t0_unpack.cpp -o %t/t0_unpack.o
// RUN: %{quasar_objdump} -drz %t/t0_unpack.o > %t/t0_unpack.dump
// RUN: %{quasar_compare_codegen} %t/t0_unpack.dump
// RUN: %{quasar_tensix_compile} %{quasar_pack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t2_pack.cpp -o %t/t2_pack.o
// RUN: %{quasar_objdump} -drz %t/t2_pack.o > %t/t2_pack.dump
// RUN: %{quasar_compare_codegen} %t/t2_pack.dump
// RUN: %{quasar_tensix_compile} -DCOMPILE_FOR_TRISC=3 -UENABLE_LLK_ASSERT -fno-ipa-icf -c %t/t3_sfpu.cpp -o %t/t3_sfpu.o
// RUN: %{quasar_objdump} -drz %t/t3_sfpu.o > %t/t3_sfpu.dump
// RUN: %{quasar_compare_codegen} %t/t3_sfpu.dump
// RUN: %{quasar_tensix_compile} %{quasar_unpack_thread} -DENABLE_LLK_ASSERT -c %t/asserts_t0.cpp -o %t/asserts_t0.o
// RUN: %{quasar_objdump} -d %t/asserts_t0.o | FileCheck %s --check-prefix=ASSERT_T0
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -DENABLE_LLK_ASSERT -c %t/asserts_t1.cpp -o %t/asserts_t1.o
// RUN: %{quasar_objdump} -d %t/asserts_t1.o | FileCheck %s --check-prefix=ASSERT_T1
// RUN: %{quasar_tensix_compile} %{quasar_pack_thread} -DENABLE_LLK_ASSERT -c %t/asserts_t2.cpp -o %t/asserts_t2.o
// RUN: %{quasar_objdump} -d %t/asserts_t2.o | FileCheck %s --check-prefix=ASSERT_T2
// clang-format on

// Compare each hal::replay::mmio function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

//--- common.h
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "tt_t6_trisc_map.h"

namespace mmio   = hal::replay::mmio;
namespace replay = hal::replay;

inline __attribute__((always_inline)) void reference_wait_replay_idle()
{
    std::uint32_t zero = 0u;
    asm volatile("sw %[v], (%[p])\n\tlw %[v], (%[p])\n\tand x0, x0, %[v]" : [v] "+r"(zero) : [p] "r"(&ckernel::pc_buf_base[2]) : "memory");
    auto read_status = []
    {
        asm volatile("fence" ::: "memory");
        std::uint32_t raw;
        asm volatile("csrr %[ret], 0xbc1" : [ret] "=r"(raw));
        return raw;
    };
    while ((read_status() & 1u) != 0u)
    {
    }
}

//--- t1_math.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void mmio_enter()
{
    mmio::enter();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_enter()
{
    asm volatile("fence" ::: "memory");
    asm volatile("csrrsi zero, 0x7c0, 1" ::: "memory");
    reference_wait_replay_idle();

    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    if (regs[ckernel::mmio_write_id] != regs[ckernel::replay_read_id])
    {
        regs[ckernel::replay_live_mutex] = 0u;
    }
    regs[ckernel::mutex_0_unbanked] = 1u;
    regs[ckernel::mutex_1_unbanked] = 1u;
}

extern "C" __attribute__((noinline, used)) void mmio_exit()
{
    mmio::exit();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_exit()
{
    reference_wait_replay_idle();

    auto *const regs                = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[ckernel::mutex_0_unbanked] = 0u;
    regs[ckernel::mutex_1_unbanked] = 0u;
    if (regs[ckernel::replay_write_id] != regs[ckernel::replay_read_id])
    {
        TTI_REPLAY(0 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        TTI_NOP;
    }
}

extern "C" __attribute__((noinline, used)) void mmio_wait_bank_available()
{
    mmio::wait_bank_available();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_wait_bank_available()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
}

extern "C" __attribute__((noinline, used)) void mmio_write_constant_slot()
{
    mmio::write(31u, hal::nop::thread_operation());
}

extern "C" __attribute__((noinline, used)) void reference_mmio_write_constant_slot()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[31u]        = TT_OP_NOP;
}

extern "C" __attribute__((noinline, used)) void mmio_write_runtime_slot(const std::uint32_t slot, const hal::Operation op)
{
    mmio::write(slot, op);
}

extern "C" __attribute__((noinline, used)) void reference_mmio_write_runtime_slot(const std::uint32_t slot, const hal::Operation op)
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[slot]       = static_cast<std::uint32_t>(op);
}

extern "C" __attribute__((noinline, used)) void mmio_commit_bank()
{
    mmio::commit_bank();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_commit_bank()
{
    auto *const regs                 = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[ckernel::replay_live_mutex] = 0u;
}

extern "C" __attribute__((noinline, used)) void mmio_stage_bank(const hal::Operation op)
{
    mmio::wait_bank_available();
    mmio::write(0u, op);
    mmio::write(1u, hal::nop::scalar_operation());
    mmio::commit_bank();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_stage_bank(const hal::Operation op)
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
    regs[0u]                         = static_cast<std::uint32_t>(op);
    regs[1u]                         = TT_OP_DMANOP;
    regs[ckernel::replay_live_mutex] = 0u;
}

extern "C" __attribute__((noinline, used)) void mmio_load_bank_ops()
{
    mmio::load_bank(0u, hal::nop::thread_operation(), hal::nop::scalar_operation(), hal::nop::thread_operation());
}

extern "C" __attribute__((noinline, used)) void reference_mmio_load_bank_ops()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
    regs[0u]                         = TT_OP_NOP;
    regs[1u]                         = TT_OP_DMANOP;
    regs[2u]                         = TT_OP_NOP;
    regs[ckernel::replay_live_mutex] = 0u;
}

extern "C" __attribute__((noinline, used)) void mmio_load_bank_runtime_start(const std::uint32_t start, const hal::Operation op0, const hal::Operation op1)
{
    mmio::load_bank(start, op0, op1);
}

extern "C" __attribute__((noinline, used)) void reference_mmio_load_bank_runtime_start(
    const std::uint32_t start, const hal::Operation op0, const hal::Operation op1)
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
    std::uint32_t slot               = start;
    regs[slot++]                     = static_cast<std::uint32_t>(op0);
    regs[slot++]                     = static_cast<std::uint32_t>(op1);
    regs[ckernel::replay_live_mutex] = 0u;
}

//--- t0_unpack.cpp
#include "common.h"

// Single-banked Unpack only claims/clears Bank 0 mutex without bank-alignment branches.
extern "C" __attribute__((noinline, used)) void mmio_t0_enter()
{
    mmio::enter();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t0_enter()
{
    asm volatile("fence" ::: "memory");
    asm volatile("csrrsi zero, 0x7c0, 1" ::: "memory");
    reference_wait_replay_idle();

    auto *const regs                = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[ckernel::mutex_0_unbanked] = 1u;
}

extern "C" __attribute__((noinline, used)) void mmio_t0_exit()
{
    mmio::exit();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t0_exit()
{
    reference_wait_replay_idle();

    auto *const regs                = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[ckernel::mutex_0_unbanked] = 0u;
}

extern "C" __attribute__((noinline, used)) void mmio_t0_write_last_slot()
{
    mmio::wait_bank_available();
    mmio::write(31u, hal::nop::thread_operation());
    mmio::commit_bank();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t0_write_last_slot()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
    regs[31u]                        = TT_OP_NOP;
    regs[ckernel::replay_live_mutex] = 0u;
}

//--- t2_pack.cpp
#include "common.h"

// Pack (TRISC2) is double-banked with 16 slots per bank.
extern "C" __attribute__((noinline, used)) void mmio_t2_enter()
{
    mmio::enter();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t2_enter()
{
    asm volatile("fence" ::: "memory");
    asm volatile("csrrsi zero, 0x7c0, 1" ::: "memory");
    reference_wait_replay_idle();

    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    if (regs[ckernel::mmio_write_id] != regs[ckernel::replay_read_id])
    {
        regs[ckernel::replay_live_mutex] = 0u;
    }
    regs[ckernel::mutex_0_unbanked] = 1u;
    regs[ckernel::mutex_1_unbanked] = 1u;
}

extern "C" __attribute__((noinline, used)) void mmio_t2_exit()
{
    mmio::exit();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t2_exit()
{
    reference_wait_replay_idle();

    auto *const regs                = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[ckernel::mutex_0_unbanked] = 0u;
    regs[ckernel::mutex_1_unbanked] = 0u;
    if (regs[ckernel::replay_write_id] != regs[ckernel::replay_read_id])
    {
        TTI_REPLAY(0 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        TTI_NOP;
    }
}

extern "C" __attribute__((noinline, used)) void mmio_t2_write_last_slot()
{
    mmio::wait_bank_available();
    mmio::write(15u, hal::nop::thread_operation());
    mmio::commit_bank();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t2_write_last_slot()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
    regs[15u]                        = TT_OP_NOP;
    regs[ckernel::replay_live_mutex] = 0u;
}

//--- t3_sfpu.cpp
#include "common.h"

// Sfpu (TRISC3) is double-banked with 32 slots per bank.
extern "C" __attribute__((noinline, used)) void mmio_t3_enter()
{
    mmio::enter();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t3_enter()
{
    asm volatile("fence" ::: "memory");
    asm volatile("csrrsi zero, 0x7c0, 1" ::: "memory");
    reference_wait_replay_idle();

    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    if (regs[ckernel::mmio_write_id] != regs[ckernel::replay_read_id])
    {
        regs[ckernel::replay_live_mutex] = 0u;
    }
    regs[ckernel::mutex_0_unbanked] = 1u;
    regs[ckernel::mutex_1_unbanked] = 1u;
}

extern "C" __attribute__((noinline, used)) void mmio_t3_exit()
{
    mmio::exit();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t3_exit()
{
    reference_wait_replay_idle();

    auto *const regs                = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    regs[ckernel::mutex_0_unbanked] = 0u;
    regs[ckernel::mutex_1_unbanked] = 0u;
    if (regs[ckernel::replay_write_id] != regs[ckernel::replay_read_id])
    {
        TTI_REPLAY(0 /*start_idx*/, 1 /*len*/, 1 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        TTI_NOP;
    }
}

extern "C" __attribute__((noinline, used)) void mmio_t3_write_last_slot()
{
    mmio::wait_bank_available();
    mmio::write(31u, hal::nop::thread_operation());
    mmio::commit_bank();
}

extern "C" __attribute__((noinline, used)) void reference_mmio_t3_write_last_slot()
{
    auto *const regs = reinterpret_cast<volatile std::uint32_t *>(IBUFFER_BASE + 0x400u);
    while (regs[ckernel::replay_live_mutex] == 0u)
    {
    }
    regs[31u]                        = TT_OP_NOP;
    regs[ckernel::replay_live_mutex] = 0u;
}

//--- asserts_t0.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void assert_t0_valid_constant_write()
{
    mmio::write(31u, hal::nop::thread_operation());
}

// ASSERT_T0-LABEL: <assert_t0_valid_constant_write>:
// ASSERT_T0-NOT: ebreak
// ASSERT_T0: ret

extern "C" __attribute__((noinline, used)) void assert_t0_runtime_write(const std::uint32_t slot)
{
    mmio::write(slot, hal::nop::thread_operation());
}

// ASSERT_T0-LABEL: <assert_t0_runtime_write>:
// ASSERT_T0: ebreak

extern "C" __attribute__((noinline, used)) void assert_t0_valid_constant_load_bank()
{
    mmio::load_bank(30u, hal::nop::thread_operation(), hal::nop::scalar_operation());
}

// ASSERT_T0-LABEL: <assert_t0_valid_constant_load_bank>:
// ASSERT_T0-NOT: ebreak
// ASSERT_T0: ret

extern "C" __attribute__((noinline, used)) void assert_t0_runtime_load_bank(const std::uint32_t start)
{
    mmio::load_bank(start, hal::nop::thread_operation(), hal::nop::scalar_operation());
}

// ASSERT_T0-LABEL: <assert_t0_runtime_load_bank>:
// ASSERT_T0: ebreak

//--- asserts_t1.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void assert_t1_valid_constant_write()
{
    mmio::write(31u, hal::nop::thread_operation());
}

// ASSERT_T1-LABEL: <assert_t1_valid_constant_write>:
// ASSERT_T1-NOT: ebreak
// ASSERT_T1: ret

extern "C" __attribute__((noinline, used)) void assert_t1_runtime_write(const std::uint32_t slot)
{
    mmio::write(slot, hal::nop::thread_operation());
}

// ASSERT_T1-LABEL: <assert_t1_runtime_write>:
// ASSERT_T1: ebreak

extern "C" __attribute__((noinline, used)) void assert_t1_runtime_load_bank(const std::uint32_t start)
{
    mmio::load_bank(start, hal::nop::thread_operation(), hal::nop::scalar_operation());
}

// ASSERT_T1-LABEL: <assert_t1_runtime_load_bank>:
// ASSERT_T1: ebreak

//--- asserts_t2.cpp
#include "common.h"

extern "C" __attribute__((noinline, used)) void assert_t2_valid_constant_write()
{
    mmio::write(15u, hal::nop::thread_operation());
}

// ASSERT_T2-LABEL: <assert_t2_valid_constant_write>:
// ASSERT_T2-NOT: ebreak
// ASSERT_T2: ret

extern "C" __attribute__((noinline, used)) void assert_t2_valid_constant_load_bank()
{
    mmio::load_bank(14u, hal::nop::thread_operation(), hal::nop::scalar_operation());
}

// ASSERT_T2-LABEL: <assert_t2_valid_constant_load_bank>:
// ASSERT_T2-NOT: ebreak
// ASSERT_T2: ret

extern "C" __attribute__((noinline, used)) void assert_t2_runtime_write(const std::uint32_t slot)
{
    mmio::write(slot, hal::nop::thread_operation());
}

// ASSERT_T2-LABEL: <assert_t2_runtime_write>:
// ASSERT_T2: ebreak
