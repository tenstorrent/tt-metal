// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// HAL gap: the Blackhole HAL has no control of a TRISC's L1 data cache. These are the firmware's sequences
// (tt_metal/hw/inc/internal/tt-1xx/risc_common.h set_l1_data_cache, internal/tt-1xx/cache.h invalidate_l1_cache),
// instruction for instruction, for an op whose RISC-V reads L1 data (vec_triangle_solve).
namespace llk::platform::l1_cache
{

/// Whether the firmware turned this RISC's L1 data cache on at boot (TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS ->
/// ENABLE_L1_DATA_CACHE, configure_l1_data_cache).
#if defined(ENABLE_L1_DATA_CACHE)
inline constexpr bool on_at_entry = true;
#else
inline constexpr bool on_at_entry = false;
#endif

/**
 * @brief Turn this RISC's L1 data cache on (Enable) or off: CSR 0x7c0 bit 3 is the disable bit. Turning it on also
 * stops the hardware from invalidating it after 128 gathered transactions (bit 24), unless ENABLE_HW_CACHE_INVALIDATION.
 */
template <bool Enable>
inline __attribute__((always_inline)) void set()
{
    if constexpr (Enable)
    {
        asm(R"ASM(
            li t1, 0x8
            csrrc zero, 0x7c0, t1
             )ASM" ::
                : "t1");
#if !defined(ENABLE_HW_CACHE_INVALIDATION)
        asm(R"ASM(
            li   t1, 0x1
            slli t1, t1, 24
            fence
            csrrs zero, 0x7c0, t1
            )ASM" ::
                : "t1");
#endif
    }
    else
    {
        asm(R"ASM(
            fence
            li t1, 0x8
            csrrs zero, 0x7c0, t1
             )ASM" ::
                : "t1");
    }
}

/**
 * @brief Invalidate this RISC's L1 data cache (a fence). The cache is write-through: data another core or engine wrote
 * since this RISC last read the address is seen after this.
 */
inline __attribute__((always_inline)) void invalidate()
{
    asm("fence");
}

} // namespace llk::platform::l1_cache
