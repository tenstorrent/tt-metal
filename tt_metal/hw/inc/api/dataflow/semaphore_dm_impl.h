// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/semaphore_binding_token.h"  // SemScope + semaphore_detail::always_false
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "dev_mem_map.h"
#include "api/debug/kernel_profiler.hpp"  // SYNC_SIGNAL / SYNC_WAIT

namespace semaphore_detail {

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline std::uintptr_t sem_l1_offset(std::uint32_t id, SemScope scope) {
    // COMPUTE_ATOMIC is the Blackhole Tensix hardware semaphore, which a DM core cannot reach; the host
    // rejects such a binding (ValidateProgramSpec). Kept as an assert so a relaxed host rule can never
    // silently take the non-atomic path.
    ASSERT(scope != SemScope::COMPUTE_ATOMIC);  // COMPUTE_ATOMIC semaphores may not be bound by a DM kernel
#ifdef ARCH_QUASAR
    if (scope == SemScope::DM_LOCAL_CACHED) {
        ASSERT(id < MEM_SEM_CACHED_POOL_SIZE / MEM_SEM_CACHED_POOL_ROW);
        return static_cast<std::uintptr_t>(MEM_SEM_CACHED_POOL_BASE) + id * MEM_SEM_CACHED_POOL_ROW;
    }
#endif
    return get_semaphore<core_type>(id);
}

__attribute__((always_inline)) inline volatile tt_l1_ptr std::uint32_t* local_ptr(
    std::uintptr_t l1_offset, SemScope scope) {
    std::uintptr_t addr = l1_offset;
    // On a Keraunos CCE, get_semaphore() already returns the uncached alias.
#if defined(ARCH_QUASAR) && !(defined(COMPILE_FOR_ERISC) || defined(COMPILE_FOR_IDLE_ERISC))
    if (scope != SemScope::DM_LOCAL_CACHED) {
        addr += MEM_L1_UNCACHED_BASE;
    } else {
        addr += ETH_CCE_LOCAL_BASE;  // This CCE's own SRAM in its cached view (0 except on an ethernet CCE1).
    }
#endif
    return reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(addr);
}

__attribute__((always_inline)) inline std::uint32_t load(std::uintptr_t l1_offset, SemScope scope) {
#ifdef ARCH_QUASAR
    if (scope == SemScope::DM_LOCAL_CACHED) {
        return __atomic_load_n(const_cast<std::uint32_t*>(local_ptr(l1_offset, scope)), __ATOMIC_RELAXED);
    }
#endif
    invalidate_l1_cache();
    return *local_ptr(l1_offset, scope);
}

// Settled read. On DM this is just load(): every write this core makes to a semaphore word is a
// RISC-side atomic or store that has retired before the next instruction runs, so there is nothing
// of ours in flight to fence. The compute implementation needs a real fence here because its atomic
// is posted into the Tensix pipe -- see semaphore_compute_impl.h::current().
template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline std::uint32_t current(std::uintptr_t l1_offset, SemScope scope) {
    return load(l1_offset, scope);
}

#if defined(ARCH_QUASAR) && !defined(TT_EMULE_USE_L1_POOL)
template <ProgrammableCoreType core_type>
inline std::uint32_t external_lock_l1_offset(std::uintptr_t l1_offset) {
    const std::uint32_t id =
        (static_cast<std::uint32_t>(l1_offset) - static_cast<std::uint32_t>(get_semaphore<core_type>(0))) /
        L1_ALIGNMENT;
    ASSERT(id * L1_ALIGNMENT < MEM_SEM_LOCK_SIZE);
    return MEM_SEM_LOCK_BASE + id * L1_ALIGNMENT;
}

inline std::uint32_t cas_ret_slot() {
    std::uint64_t hart;
    asm volatile("csrr %0, mhartid" : "=r"(hart));
    ASSERT(static_cast<std::uint32_t>(hart) * 4 < MEM_WATCHER_CAS_RET_BASE - MEM_SEM_CAS_RET_BASE);
    return MEM_SEM_CAS_RET_BASE + static_cast<std::uint32_t>(hart) * 4;
}
#endif

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline void up(std::uintptr_t l1_offset, SemScope scope, std::uint32_t value) {
    if (scope == SemScope::DM_LOCAL_CACHED) {
#ifdef ARCH_QUASAR
        SYNC_SIGNAL("SYNC-SEM-SET", l1_offset);
        __atomic_add_fetch(const_cast<std::uint32_t*>(local_ptr(l1_offset, scope)), value, __ATOMIC_SEQ_CST);
#else
        ASSERT(false);  // the host census never bakes DM_LOCAL_CACHED for this platform
#endif
    } else if (scope == SemScope::EXTERNAL) {
        noc_semaphore_inc(::get_noc_addr(l1_offset), value);
        noc_async_atomic_barrier();
    } else {
        SYNC_SIGNAL("SYNC-SEM-SET", l1_offset);
        *local_ptr(l1_offset, scope) += value;
    }
}

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline void down(std::uintptr_t l1_offset, SemScope scope, std::uint32_t value) {
    auto* sem_addr = local_ptr(l1_offset, scope);
    WAYPOINT("NSDW");
    if (scope == SemScope::DM_LOCAL_CACHED) {
#ifdef ARCH_QUASAR
        auto* word = const_cast<std::uint32_t*>(sem_addr);
        const auto sem_id = (l1_offset - MEM_SEM_CACHED_POOL_BASE) / MEM_SEM_CACHED_POOL_ROW;
        // This CCE's own SRAM in its cached view, as for the pool row (0 except on an ethernet CCE1).
        auto* lock_word = reinterpret_cast<std::uint32_t*>(
            ETH_CCE_LOCAL_BASE + MEM_SEM_CACHED_LOCK_BASE + sem_id * MEM_SEM_CACHED_LOCK_ROW);
        SYNC_WAIT("SYNC-SEM-WAIT", l1_offset);
        for (;;) {
            while (__atomic_load_n(word, __ATOMIC_RELAXED) < value) {
            }
            while (__atomic_exchange_n(lock_word, 1u, __ATOMIC_ACQUIRE) != 0) {
            }
            if (__atomic_load_n(word, __ATOMIC_RELAXED) >= value) {
                WAYPOINT("NSDD");
                __atomic_fetch_add(word, static_cast<std::uint32_t>(0u - value), __ATOMIC_RELEASE);
                __atomic_store_n(lock_word, 0u, __ATOMIC_RELEASE);
                break;
            }
            __atomic_store_n(lock_word, 0u, __ATOMIC_RELEASE);
        }
        SYNC_SIGNAL("SYNC-SEM-SET", l1_offset);
#else
        ASSERT(false);  // the host census never bakes DM_LOCAL_CACHED for this platform
#endif
    } else if (scope == SemScope::EXTERNAL) {
#if defined(ARCH_QUASAR) && !defined(TT_EMULE_USE_L1_POOL)
        noc_async_atomic_barrier();
        const std::uint64_t sem_noc = ::get_noc_addr(l1_offset);
#if defined(NOC_API_V1)
        // v1 has no NOC CAS. Only this node's DM cores take the lock, so a RISC-V atomic does; the fences order the
        // NOC accesses made under it.
        auto* lock_word = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uintptr_t>(ETH_CCE_LOCAL_BASE) + external_lock_l1_offset<core_type>(l1_offset));
        const auto try_lock = [&]() -> bool {
            if (__atomic_exchange_n(lock_word, 1u, __ATOMIC_ACQUIRE) != 0) {
                return false;
            }
            noc_io_fence();
            return true;
        };
        const auto unlock = [&]() {
            noc_io_fence();
            __atomic_store_n(lock_word, 0u, __ATOMIC_RELEASE);
        };
#else
        const std::uint64_t lock_noc = ::get_noc_addr(external_lock_l1_offset<core_type>(l1_offset));
        const std::uint32_t ret_slot = cas_ret_slot();
        auto* ret_word = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(
            static_cast<std::uintptr_t>(MEM_L1_UNCACHED_BASE) + ret_slot);
        const auto lock_cas = [&](std::uint32_t cmp4, std::uint32_t swap4) -> std::uint32_t {
            noc_fast_atomic_cas4<DM_DEDICATED_NOC>(noc_index, lock_noc, NOC_UNICAST_WRITE_VC, cmp4, swap4, ret_slot);
            noc_async_atomic_barrier();
            return *ret_word;
        };
        const auto try_lock = [&]() -> bool { return lock_cas(0, 1) == 0; };
        const auto unlock = [&]() { lock_cas(1, 0); };
#endif
        for (;;) {
            {
                SYNC_WAIT("SYNC-SEM-WAIT", l1_offset);
                do {
                    invalidate_l1_cache();
                } while (*sem_addr < value);
            }
            if (!try_lock()) {
                continue;
            }
            invalidate_l1_cache();
            const bool sufficient = *sem_addr >= value;
            if (sufficient) {
                WAYPOINT("NSDD");
                noc_semaphore_inc(sem_noc, static_cast<std::uint32_t>(0u - value));
                noc_async_atomic_barrier();
            }
            unlock();
            if (sufficient) {
#if !defined(NOC_API_V1)
                noc_restore_default_atomic_ret_addr(MEM_NOC_ATOMIC_RET_VAL_ADDR);
#endif
                return;
            }
        }
#else
        {
            SYNC_WAIT("SYNC-SEM-WAIT", l1_offset);
            do {
                invalidate_l1_cache();
            } while (*sem_addr < value);
        }
        WAYPOINT("NSDD");
        noc_semaphore_inc(::get_noc_addr(l1_offset), static_cast<std::uint32_t>(0u - value));
        noc_async_atomic_barrier();
#endif
    } else {
        {
            SYNC_WAIT("SYNC-SEM-WAIT", l1_offset);
            do {
                invalidate_l1_cache();
            } while (*sem_addr < value);
        }
        WAYPOINT("NSDD");
        SYNC_SIGNAL("SYNC-SEM-SET", l1_offset);
        *sem_addr -= value;
    }
}

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline void wait(std::uintptr_t l1_offset, SemScope scope, std::uint32_t value) {
    if (scope == SemScope::DM_LOCAL_CACHED) {
        WAYPOINT("NSW");
        {
            SYNC_WAIT("SYNC-SEM-WAIT", l1_offset);
            while (load(l1_offset, scope) != value) {
            }
        }
        WAYPOINT("NSD");
    } else {
        noc_semaphore_wait(local_ptr(l1_offset, scope), value);
    }
}

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline void wait_min(std::uintptr_t l1_offset, SemScope scope, std::uint32_t value) {
    if (scope == SemScope::DM_LOCAL_CACHED) {
        WAYPOINT("NSMW");
        {
            SYNC_WAIT("SYNC-SEM-WAIT", l1_offset);
            while (load(l1_offset, scope) < value) {
            }
        }
        WAYPOINT("NSMD");
    } else {
        noc_semaphore_wait_min(local_ptr(l1_offset, scope), value);
    }
}

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline void set(std::uintptr_t l1_offset, SemScope scope, std::uint32_t value) {
    noc_semaphore_set(local_ptr(l1_offset, scope), value);
}

template <ProgrammableCoreType core_type>
__attribute__((always_inline)) inline void up_remote(
    std::uintptr_t l1_offset,
    SemScope scope,
    const Noc& noc,
    std::uint32_t noc_x,
    std::uint32_t noc_y,
    std::uint32_t value,
    std::uint8_t vc) {
    if (scope == SemScope::DM_LOCAL_CACHED) {
#ifdef ARCH_QUASAR
        ASSERT(noc.is_local_bank(noc_x, noc_y));
        up<core_type>(l1_offset, scope, value);
#else
        ASSERT(false);  // the host census never bakes DM_LOCAL_CACHED for this platform
#endif
        return;
    }
    const std::uint64_t dest_noc_addr = ::get_noc_addr(noc_x, noc_y, l1_offset, noc.get_noc_id());
    noc_semaphore_inc(dest_noc_addr, value, noc.get_noc_id(), vc);
}

inline void relay_unicast(
    std::uintptr_t src_l1_offset,
    std::uintptr_t dst_l1_offset,
    const Noc& noc,
    std::uint32_t noc_x,
    std::uint32_t noc_y) {
    ASSERT(src_l1_offset != dst_l1_offset);
    const std::uint64_t dst_noc_addr = ::get_noc_addr(noc_x, noc_y, dst_l1_offset, noc.get_noc_id());
    noc_semaphore_set_remote(src_l1_offset, dst_noc_addr, noc.get_noc_id());
}

template <NocOptions opts>
inline void set_multicast(
    std::uintptr_t l1_offset,
    const Noc& noc,
    std::uint32_t noc_x_start,
    std::uint32_t noc_y_start,
    std::uint32_t noc_x_end,
    std::uint32_t noc_y_end,
    std::uint32_t num_dests,
    bool linked) {
    const std::uint64_t multicast_addr =
        ::get_noc_multicast_addr(noc_x_start, noc_y_start, noc_x_end, noc_y_end, l1_offset, noc.get_noc_id());
    if constexpr (has_flag(opts, NocOptions::MCAST_INCL_SRC)) {
        noc_semaphore_set_multicast_loopback_src(l1_offset, multicast_addr, num_dests, linked, noc.get_noc_id());
    } else {
        noc_semaphore_set_multicast(l1_offset, multicast_addr, num_dests, linked, noc.get_noc_id());
    }
}

template <NocOptions opts>
inline void relay_multicast(
    std::uintptr_t src_l1_offset,
    std::uintptr_t dst_l1_offset,
    const Noc& noc,
    std::uint32_t noc_x_start,
    std::uint32_t noc_y_start,
    std::uint32_t noc_x_end,
    std::uint32_t noc_y_end,
    std::uint32_t num_dests,
    bool linked) {
    ASSERT(src_l1_offset != dst_l1_offset);
    const std::uint64_t multicast_addr =
        ::get_noc_multicast_addr(noc_x_start, noc_y_start, noc_x_end, noc_y_end, dst_l1_offset, noc.get_noc_id());
    if constexpr (has_flag(opts, NocOptions::MCAST_INCL_SRC)) {
        noc_semaphore_set_multicast_loopback_src(src_l1_offset, multicast_addr, num_dests, linked, noc.get_noc_id());
    } else {
        noc_semaphore_set_multicast(src_l1_offset, multicast_addr, num_dests, linked, noc.get_noc_id());
    }
}

inline void inc_multicast(
    std::uintptr_t l1_offset,
    const Noc& noc,
    std::uint32_t noc_x_start,
    std::uint32_t noc_y_start,
    std::uint32_t noc_x_end,
    std::uint32_t noc_y_end,
    std::uint32_t value,
    std::uint32_t num_dests) {
    const std::uint64_t multicast_addr =
        ::get_noc_multicast_addr(noc_x_start, noc_y_start, noc_x_end, noc_y_end, l1_offset, noc.get_noc_id());
    noc_semaphore_inc_multicast(multicast_addr, value, num_dests, noc.get_noc_id());
}

}  // namespace semaphore_detail
