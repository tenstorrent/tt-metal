// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Dest ring: LLK2_DEST_SECTIONS sections (2, SyncHalf, by default; or 1), one semaphore (dest_ring_sync) and
// one pair of counters per thread. There is no shared section register: every thread makes the same calls in the
// same order, so the n-th reserve takes section n mod Sections on every thread. At most Sections tensors are held,
// released in reserve order (LLK_ASSERT; breaking it would hang).
//
// Rows are 1.0's Dest addresses: section s starts at row s * 1024 / Sections, and a 32x32 tile takes 64 rows, in
// either Dest mode. A 32-bit Dest holds half as many tiles per section (256 rows' worth).
// Not an op: no unit to configure. The first reserve relies on Dest being zero at kernel start (every release
// zeroes its section), as the 1.0 kernels do.
// Math's first reserve turns on the Dest address remap (remap_addrs, swizzle_32b), before anything is written to
// Dest: the packer's strided (untilize) reads need it, and it must already be on when math writes the tiles a
// pack<{.untilize}> reads later, so no op can own it. Every access goes through it, so other ops see no difference;
// 1.0 leaves it on after any untilize and in its canonical state (compute_kernel_hw_cleanup).

#include <cstdint>

#include "hal/sync.h"
#include "kernel_settings.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "tensor/tensor.h"

namespace llk::llk_lib
{

inline constexpr std::uint32_t dest_sections      = kernel_settings.dest_sections;
inline constexpr std::uint32_t dest_section_rows  = 1024 / dest_sections;
inline constexpr std::uint32_t dest_section_space = kernel_settings.dest_fp32 ? dest_section_rows / 2 : dest_section_rows;

// The ring's counters, one pair per thread (.bss: zero at every launch).
inline std::uint32_t dest_ring_reserved = 0;
inline std::uint32_t dest_ring_released = 0;

// Once per kernel, on math, with nothing in Dest yet: the Dest address remap on.
inline __attribute__((always_inline)) void dest_remap_once()
{
    static bool done;
    if (!done)
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SfpuIdle>();
        platform::rmw<LLK2_FIELD(DEST_ACCESS_CFG_remap_addrs)>(1);
        platform::rmw<LLK2_FIELD(DEST_ACCESS_CFG_swizzle_32b)>(1);
        done = true;
    }
}

// Take the next section: on math, wait while every section is held, then count it held. Returns its first row.
inline __attribute__((always_inline)) std::uint32_t dest_ring_reserve()
{
    const std::uint32_t section = dest_ring_reserved % dest_sections;
    LLK2_ASSERT(dest_ring_reserved - dest_ring_released < dest_sections, "Dest ring: more tensors held than sections");
    dest_ring_reserved++;
    if constexpr (runs_on<Thread::Math>)
    {
        sem::setup_once<sem::dest_ring_sync, dest_sections>();
        dest_remap_once();
        hal::sync::wait::semaphore<
            hal::sync::StallTarget::Math | hal::sync::StallTarget::Sfpu | hal::sync::StallTarget::Sync,
            hal::sync::SemaphoreCondition::WhileMaximum,
            sem::dest_ring_sync>();
        hal::sync::semaphore::post<sem::dest_ring_sync>();
    }
    return section * dest_section_rows;
}

// Give a section back: on pack, wait for the packer, zero the section, release it; every thread counts it.
inline __attribute__((always_inline)) void dest_ring_release(const std::uint32_t row)
{
    const std::uint32_t section = row / dest_section_rows;
    LLK2_ASSERT(section == dest_ring_released % dest_sections, "Dest ring: release sections in reserve order");
    dest_ring_released++;
    if constexpr (runs_on<Thread::Pack>)
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Math, hal::sync::StallCondition::PackerIdle>();
        constexpr std::uint32_t fp32 = kernel_settings.dest_fp32 ? 1 : 0;
        if constexpr (dest_sections == 1)
        {
            platform::issue<TT_OP_ZEROACC(ckernel::p_zeroacc::CLR_ALL, fp32, 0, ckernel::ADDR_MOD_1, 0)>();
        }
        else
        {
            platform::issue(TT_OP_ZEROACC(ckernel::p_zeroacc::CLR_HALF, fp32, 0, ckernel::ADDR_MOD_1, section));
        }
        hal::sync::semaphore::get<sem::dest_ring_sync>();
    }
}

} // namespace llk::llk_lib
