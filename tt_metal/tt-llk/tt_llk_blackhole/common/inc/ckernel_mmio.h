// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RISC-V accesses to the Tensix register windows (CONFIG, GPR, MopCfg) and the Tensix idle waits.
//
// A compiler with the Tensix state model (SFPI's -mtt-tensix-optimize-config, __builtin_rvtt_mmio_store) sees Tensix
// state only through its builtins: a plain volatile access to a register window does not reach the model, which may
// then delete or move a Tensix instruction that the access made necessary (-Wtt-tensix-mmio-access). With such a
// compiler these helpers emit the builtins; with any other they are the plain volatile accesses the code used before,
// so the generated code is unchanged there. The builtins lower to the same single load / store.

#pragma once

#include <cstdint>

#if defined(__has_builtin)
#if __has_builtin(__builtin_rvtt_mmio_store) && __has_builtin(__builtin_rvtt_mmio_load) && __has_builtin(__builtin_rvtt_wait_idle)
#define CKERNEL_RVTT_MMIO_BUILTINS 1
#endif
#if __has_builtin(__builtin_rvtt_sync_load)
#define CKERNEL_RVTT_SYNC_LOAD 1
#endif
#endif

namespace ckernel::mmio
{

/// Register files named by the builtins' first argument.
enum : std::uint32_t
{
    FILE_CONFIG = 0,
    FILE_GPR    = 1,
    FILE_MOPCFG = 2,
};

inline __attribute__((always_inline)) std::uint32_t addr_of(const volatile std::uint32_t *p)
{
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(p));
}

/// base[index] = value in the CONFIG window. base: a config bank base (or an offset into one), as get_cfg_pointer().
inline __attribute__((always_inline)) void cfg_store(volatile std::uint32_t *base, const std::uint32_t index, const std::uint32_t value)
{
#ifdef CKERNEL_RVTT_MMIO_BUILTINS
    __builtin_rvtt_mmio_store(FILE_CONFIG, addr_of(base), index, value);
#else
    base[index] = value;
#endif
}

/// base[index] in the CONFIG window.
inline __attribute__((always_inline)) std::uint32_t cfg_load(const volatile std::uint32_t *base, const std::uint32_t index)
{
#ifdef CKERNEL_RVTT_MMIO_BUILTINS
    return __builtin_rvtt_mmio_load(FILE_CONFIG, addr_of(base), index);
#else
    return base[index];
#endif
}

/// MopCfg word `index` of this thread (base: TENSIX_MOP_CFG_BASE).
inline __attribute__((always_inline)) void mop_cfg_store(volatile std::uint32_t *base, const std::uint32_t index, const std::uint32_t value)
{
#ifdef CKERNEL_RVTT_MMIO_BUILTINS
    __builtin_rvtt_mmio_store(FILE_MOPCFG, addr_of(base), index, value);
#else
    base[index] = value;
#endif
}

/// GPR window word `index` (base: the regfile window).
inline __attribute__((always_inline)) void gpr_store(volatile std::uint32_t *base, const std::uint32_t index, const std::uint32_t value)
{
#ifdef CKERNEL_RVTT_MMIO_BUILTINS
    __builtin_rvtt_mmio_store(FILE_GPR, addr_of(base), index, value);
#else
    base[index] = value;
#endif
}

inline __attribute__((always_inline)) std::uint32_t gpr_load(const volatile std::uint32_t *base, const std::uint32_t index)
{
#ifdef CKERNEL_RVTT_MMIO_BUILTINS
    return __builtin_rvtt_mmio_load(FILE_GPR, addr_of(base), index);
#else
    return base[index];
#endif
}

/// Load of a word another thread posts (a PC-buffer semaphore or a mailbox): an acquire. A poll of a semaphore that a
/// SEMGET decrements is then a done check for the Config writes the thread issued before that SEMGET
/// (-Wtt-tensix-risc-race); a plain volatile load is no acquire to the state model.
inline __attribute__((always_inline)) std::uint32_t sync_load(const volatile std::uint32_t *p)
{
#ifdef CKERNEL_RVTT_SYNC_LOAD
    return __builtin_rvtt_sync_load(addr_of(p));
#else
    return *p;
#endif
}

} // namespace ckernel::mmio
