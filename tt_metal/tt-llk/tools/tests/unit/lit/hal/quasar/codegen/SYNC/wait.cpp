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

extern "C" __attribute__((noinline, used)) void stall_slots_and_targets()
{
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::AllTdmaIdle>();
    hs::wait::stall<hs::StallTarget::All, hs::StallCondition::CfgIdle>();
    hs::wait::stall<hs::StallTarget::Cfg | hs::StallTarget::Sfpu, hs::StallCondition::FpuIdle, hs::StallCondition::SfpuIdle>();
    hs::wait::stall<
        hs::StallTarget::Tdma | hs::StallTarget::Sync | hs::StallTarget::Pack | hs::StallTarget::Unpack | hs::StallTarget::Scalar | hs::StallTarget::Fpu |
            hs::StallTarget::Cfg | hs::StallTarget::Sfpu,
        hs::StallCondition::FpuIdle,
        hs::StallCondition::SfpuIdle,
        hs::StallCondition::SrcBValid>();
}

extern "C" __attribute__((noinline, used)) void reference_stall_slots_and_targets()
{
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::NOTHING, ckernel::p_stall::NOTHING, ckernel::p_stall::NOTHING);
    TTI_STALLWAIT(ckernel::p_stall::STALL_THREAD, ckernel::p_stall::NOTHING, ckernel::p_stall::NOTHING, ckernel::p_stall::CFGEXU);
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_SFPU, ckernel::p_stall::NOTHING, ckernel::p_stall::WAIT_SFPU, ckernel::p_stall::MATH);
    TTI_STALLWAIT(
        ckernel::p_stall::STALL_TDMA | ckernel::p_stall::STALL_SYNC | ckernel::p_stall::STALL_PACK | ckernel::p_stall::STALL_UNPACK |
            ckernel::p_stall::STALL_THCON | ckernel::p_stall::STALL_MATH | ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_SFPU,
        ckernel::p_stall::SRCB_VLD,
        ckernel::p_stall::WAIT_SFPU,
        ckernel::p_stall::MATH);
}

extern "C" __attribute__((noinline, used)) void stall_all_live_conditions()
{
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::ScalarIdle, hs::StallCondition::Unpacker0Idle, hs::StallCondition::Unpacker1Idle>();
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::Unpacker2Idle, hs::StallCondition::Packer0Idle, hs::StallCondition::Packer1Idle>();
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::FpuIdle, hs::StallCondition::SrcACleared, hs::StallCondition::SrcBCleared>();
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::UnpackToSrcSReady, hs::StallCondition::PackSrcSReady, hs::StallCondition::SrcAValid>();
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::SrcBValid, hs::StallCondition::SfpuToSrcSReady, hs::StallCondition::RiscvAccessProcessed>();
    hs::wait::stall<hs::StallTarget::Fpu, hs::StallCondition::SfpuIdle, hs::StallCondition::CfgIdle>();
}

extern "C" __attribute__((noinline, used)) void reference_stall_all_live_conditions()
{
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::UNPACK1, ckernel::p_stall::UNPACK0, ckernel::p_stall::THCON);
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::PACK1, ckernel::p_stall::PACK0, ckernel::p_stall::UNPACK2);
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::SRCB_CLR, ckernel::p_stall::SRCA_CLR, ckernel::p_stall::MATH);
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::SRCA_VLD, ckernel::p_stall::PACK_SRCS_RDY, ckernel::p_stall::UNPACK_SRCS_RDY);
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::TRISC_CFG, ckernel::p_stall::SFPU_SRCS_RDY, ckernel::p_stall::SRCB_VLD);
    TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, ckernel::p_stall::NOTHING, ckernel::p_stall::CFGEXU, ckernel::p_stall::WAIT_SFPU);
}

extern "C" __attribute__((noinline, used)) void semwait_all_banks()
{
    (hs::semaphore<0> | hs::semaphore<7>).wait<hs::StallTarget::Sync | hs::StallTarget::Fpu, hs::SemaphoreCondition::WhileZero>();
    (hs::semaphore<9> | hs::semaphore<12>).wait<hs::StallTarget::Pack, hs::SemaphoreCondition::WhileMaximum>();
    (hs::semaphore<18> | hs::semaphore<19>).wait<hs::StallTarget::Unpack, hs::SemaphoreCondition::WhileZero | hs::SemaphoreCondition::WhileMaximum>();
    (hs::semaphore<24> | hs::semaphore<31>).wait<hs::StallTarget::All, hs::SemaphoreCondition::WhileZero>();
}

extern "C" __attribute__((noinline, used)) void reference_semwait_all_banks()
{
    TTI_SEMWAIT(ckernel::p_stall::STALL_SYNC | ckernel::p_stall::STALL_MATH, ckernel::p_stall::STALL_ON_ZERO, 0u /*bank*/, 0x01u | 0x80u);
    TTI_SEMWAIT(ckernel::p_stall::STALL_PACK, ckernel::p_stall::STALL_ON_MAX, 1u /*bank*/, 0x02u | 0x10u);
    TTI_SEMWAIT(ckernel::p_stall::STALL_UNPACK, ckernel::p_stall::STALL_ON_ZERO | ckernel::p_stall::STALL_ON_MAX, 2u /*bank*/, 0x04u | 0x08u);
    TTI_SEMWAIT(ckernel::p_stall::STALL_THREAD, ckernel::p_stall::STALL_ON_ZERO, 3u /*bank*/, 0x01u | 0x80u);
}

extern "C" __attribute__((noinline, used)) void issue_encoded_operations()
{
    hal::run(hs::wait::operation::stall<hs::StallTarget::Pack, hs::StallCondition::Packer0Idle>());
    hal::run(hs::semaphore<14>.operation().wait<hs::StallTarget::Sfpu, hs::SemaphoreCondition::WhileMaximum>());
}

extern "C" __attribute__((noinline, used)) void reference_issue_encoded_operations()
{
    TTI_STALLWAIT(ckernel::p_stall::STALL_PACK, ckernel::p_stall::NOTHING, ckernel::p_stall::NOTHING, ckernel::p_stall::PACK0);
    TTI_SEMWAIT(ckernel::p_stall::STALL_SFPU, ckernel::p_stall::STALL_ON_MAX, 1u /*bank*/, 0x40u);
}
