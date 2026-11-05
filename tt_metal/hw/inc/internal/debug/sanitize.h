// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

//
// debug/sanitize.h
//
// This file implements a method sanitize noc addresses.
// Malformed addresses (out of range offsets, bad XY, etc) are stored in L1
// where the watcher thread can log the result.  The device then soft-hangs in
// a spin loop.
//
// All functionality gated behind defined WATCHER_ENABLED
//
#pragma once

// NOC logging enabled independently of watcher, need to include it here because it hooks into DEBUG_SANITIZE_NOC_*
#include "api/debug/noc_logging.h"
#include "api/debug/dprint.h"

#if !defined(COMPILE_FOR_TRISC) && defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_NOC_SANITIZE) && \
    !defined(FORCE_WATCHER_OFF)

// The condition above in one name, for code outside this header that exists only for the NoC sanitizer, such as
// sanitize_multicast_destination.h and the nodes a multicast destination keeps for it.
#define DEBUG_SANITIZE_NOC_ENABLED

#include "watcher_common.h"
#include "internal/hw_thread.h"

#include "internal/dataflow/dataflow_cmd_bufs.h"
#include "hostdev/dev_msgs.h"
#include "noc_overlay_parameters.h"
#include "noc_parameters.h"
#include "noc_nonblocking_api.h"
#include "eth_l1_address_map.h"
#if !defined(WATCHER_DISABLE_CB_SANITIZE)
#include "internal/circular_buffer_interface.h"
#endif
#include "risc_common.h"
#if defined(ARCH_QUASAR)
// USER_TXN_ID_MAX: Quasar user vs DFB txn-id pool split.
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"
#endif
#if defined(NOC_ATT_ENABLED)
#include "internal/tt-2xx/quasar/noc/att/att_config.h"
#endif
#if defined(KERAUNOS_CCE_NOC)
#include "internal/tt-2xx/quasar/cce_noc.h"
#endif

// A couple defines for specifying read/write and multi/unicast
#define DEBUG_SANITIZE_NOC_READ true
#define DEBUG_SANITIZE_NOC_WRITE false
using debug_sanitize_noc_dir_t = bool;
#define DEBUG_SANITIZE_NOC_MULTICAST true
#define DEBUG_SANITIZE_NOC_UNICAST false
using debug_sanitize_noc_cast_t = bool;
#define DEBUG_SANITIZE_NOC_TARGET true
#define DEBUG_SANITIZE_NOC_LOCAL false
using debug_sanitize_noc_which_core_t = bool;

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
// Quasar DM reaches L1 through two aliased views of the same physical memory: the cached view
// [MEM_L1_BASE, +MEM_L1_SIZE) and the uncached alias [MEM_L1_UNCACHED_BASE, +MEM_L1_SIZE).
// A valid access lies wholly within one view. Crossing the seam is not a contiguous transfer:
// the bytes below the seam hit the top of physical L1 and the bytes at or above it hit the bottom,
// so such an access is illegal. Returns true when [addr, addr+len) is entirely contained in a single view.
inline bool debug_l1_access_within_single_view(uint64_t addr, uint64_t len) {
    bool in_cached_view = (addr + len <= MEM_L1_BASE + MEM_L1_SIZE);
    bool in_uncached_view = (addr >= MEM_L1_UNCACHED_BASE) && (addr + len <= MEM_L1_UNCACHED_BASE + MEM_L1_SIZE);
    return in_cached_view || in_uncached_view;
}
#endif

// Helper function to get the core type from noc coords.
AddressableCoreType get_core_type(uint8_t noc_id, uint8_t x, uint8_t y, bool& is_virtual_coord) {
#if defined(KERAUNOS_CCE_NOC)
    // A Keraunos CCE serves exactly the coordinates its channel record resolves, in either form (cce_noc.h lookup()).
    if (keraunos_noc_core(internal_::cce_noc::latched.channels, x, y) >= 0) {
        is_virtual_coord = true;
        return AddressableCoreType::ETH;
    }
#endif
    core_info_msg_t tt_l1_ptr* core_info = GET_MAILBOX_ADDRESS_DEV(core_info);
    // Check if the target NOC endpoint is a valid non-Tensix core in the Physical Coordinate Space
    for (uint32_t idx = 0; idx < MAX_PHYSICAL_NON_WORKER_CORES; idx++) {
        uint8_t core_x = core_info->non_worker_cores[idx].x;
        uint8_t core_y = core_info->non_worker_cores[idx].y;
        if (x == NOC_0_X_PHYS_COORD(noc_id, core_info->noc_size_x, (uint32_t)core_x) &&
            y == NOC_0_Y_PHYS_COORD(noc_id, core_info->noc_size_y, (uint32_t)core_y)) {
            is_virtual_coord = false;
            return core_info->non_worker_cores[idx].type;
        }
    }
    if constexpr (COORDINATE_VIRTUALIZATION_ENABLED) {
        // Was not a valid non-Tensix Physical Coordinate. Check if endpoint maps to a valid non-worker Virtual
        // Coordinate.
        for (uint32_t idx = 0; idx < MAX_VIRTUAL_NON_WORKER_CORES; idx++) {
            uint8_t core_x = core_info->virtual_non_worker_cores[idx].x;
            uint8_t core_y = core_info->virtual_non_worker_cores[idx].y;

            if (x == NOC_0_X(noc_id, core_info->noc_size_x, (uint32_t)core_x) &&
                y == NOC_0_Y(noc_id, core_info->noc_size_y, (uint32_t)core_y)) {
                is_virtual_coord = true;
                return core_info->virtual_non_worker_cores[idx].type;
            }
        }
    }
    if constexpr (COORDINATE_VIRTUALIZATION_ENABLED) {
        // Check if coordinate maps to a harvested row/col in the virtual space.
        for (uint32_t idx = 0; idx < MAX_HARVESTED_ON_AXIS; idx++) {
            uint16_t virtual_harvested_coords = core_info->virtual_harvested_coords[idx];
            if constexpr (tensix_harvest_axis == 0x1) {
                if (y == NOC_0_Y(noc_id, core_info->noc_size_y, (uint32_t)virtual_harvested_coords)) {
                    is_virtual_coord = true;
                    return AddressableCoreType::HARVESTED;
                }
            } else if constexpr (tensix_harvest_axis == 0x2) {
                if (x == NOC_0_X(noc_id, core_info->noc_size_x, (uint32_t)virtual_harvested_coords)) {
                    is_virtual_coord = true;
                    return AddressableCoreType::HARVESTED;
                }
            }
        }
    }

    if constexpr (COORDINATE_VIRTUALIZATION_ENABLED) {
        // Check if NOC endpoint is valid in the Tensix Virtual Coordinate Space.
#ifdef ARCH_BLACKHOLE
        // BH Tensix virtual coords are not continuous
        uint32_t virtual_end_x = (uint32_t)core_info->noc_size_x - 1;
        uint32_t virtual_end_y = (uint32_t)core_info->noc_size_y - 1;
#else
        // Use worker grid size instead of noc size because virtual coords are continuous
        uint32_t virtual_end_x = (uint32_t)VIRTUAL_TENSIX_START_X + core_info->worker_grid_size_x - 1;
        uint32_t virtual_end_y = (uint32_t)VIRTUAL_TENSIX_START_Y + core_info->worker_grid_size_y - 1;
#endif
        if (x >= NOC_0_X(noc_id, core_info->noc_size_x, (uint32_t)VIRTUAL_TENSIX_START_X) &&
            x <= NOC_0_X(noc_id, core_info->noc_size_x, virtual_end_x) &&
            y >= NOC_0_Y(noc_id, core_info->noc_size_y, (uint32_t)VIRTUAL_TENSIX_START_Y) &&
            y <= NOC_0_Y(noc_id, core_info->noc_size_y, virtual_end_y)) {
            is_virtual_coord = true;
            return AddressableCoreType::TENSIX;
        }
    }

    // Check if coordinate maps to a harvested row/col in the physical space.
    for (uint32_t idx = 0; idx < MAX_HARVESTED_ON_AXIS; idx++) {
        uint16_t harvested_coords = core_info->harvested_coords[idx];
        if constexpr (tensix_harvest_axis == 0x1) {
            if (y == NOC_0_Y_PHYS_COORD(noc_id, core_info->noc_size_y, (uint32_t)harvested_coords)) {
                is_virtual_coord = false;
                return AddressableCoreType::HARVESTED;
            }
        } else if constexpr (tensix_harvest_axis == 0x2) {
            if (x == NOC_0_X_PHYS_COORD(noc_id, core_info->noc_size_x, (uint32_t)harvested_coords)) {
                is_virtual_coord = false;
                return AddressableCoreType::HARVESTED;
            }
        }
    }

    // Check if NOC endpoint is valid in the Tensix Physical Coordinate Space.
    if (noc_id == 0) {
        if (x >= NOC_0_X_PHYS_COORD(noc_id, core_info->noc_size_x, (uint32_t)0) &&
            x <= NOC_0_X_PHYS_COORD(noc_id, core_info->noc_size_x, (uint32_t)core_info->noc_size_x - 1) &&
            y >= NOC_0_Y_PHYS_COORD(noc_id, core_info->noc_size_y, (uint32_t)0) &&
            y <= NOC_0_Y_PHYS_COORD(noc_id, core_info->noc_size_y, (uint32_t)core_info->noc_size_y - 1)) {
            is_virtual_coord = false;
            return AddressableCoreType::TENSIX;
        }
    } else {
        if (x <= NOC_0_X_PHYS_COORD(noc_id, core_info->noc_size_x, (uint32_t)0) &&
            x >= NOC_0_X_PHYS_COORD(noc_id, core_info->noc_size_x, (uint32_t)core_info->noc_size_x - 1) &&
            y <= NOC_0_Y_PHYS_COORD(noc_id, core_info->noc_size_y, (uint32_t)0) &&
            y >= NOC_0_Y_PHYS_COORD(noc_id, core_info->noc_size_y, (uint32_t)core_info->noc_size_y - 1)) {
            is_virtual_coord = false;
            return AddressableCoreType::TENSIX;
        }
    }

    return AddressableCoreType::UNKNOWN;
}

// TODO(PGK): remove soft reset when fw is downloaded at init
// A register access must be exactly 4 B: on Quasar-based chips a NOC register read wider than 8 B returns the first
// 8 B repeated, and a wider write drops the rest (AIHWE-8572).
inline bool debug_valid_reg_addr(
    uint64_t addr, uint64_t len, AddressableCoreType core_type = AddressableCoreType::TENSIX) {
    uint32_t num_streams;
    switch (core_type) {
        case AddressableCoreType::ETH: num_streams = ETH_NOC_NUM_STREAMS; break;
#if defined(ARCH_BLACKHOLE)
        // DRISCs are an addressable core only on BH
        case AddressableCoreType::DRAM: num_streams = DRAM_NOC_NUM_STREAMS; break;
#endif
        default: num_streams = NOC_NUM_STREAMS; break;
    }
    return (((addr >= NOC_OVERLAY_START_ADDR) &&
             (addr < NOC_OVERLAY_START_ADDR + NOC_STREAM_REG_SPACE_SIZE * num_streams)) ||
            (addr == RISCV_DEBUG_REG_SOFT_RESET_0)) &&
           (len == 4);
}

inline uint16_t debug_valid_worker_addr(uint64_t addr, uint64_t len, bool write, bool is_local_buffer = false) {
    if (addr + len <= addr) {
        return DebugSanitizeNocAddrZeroLength;
    }
    if (addr < MEM_L1_BASE) {
        return DebugSanitizeNocAddrUnderflow;
    }
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Local buffers may use the cached view or the uncached alias (and must not straddle the seam).
    // Remote NOC target offsets are always physical (cached-range) and must stay within MEM_L1_SIZE.
    if (is_local_buffer) {
        if (!debug_l1_access_within_single_view(addr, len)) {
            return DebugSanitizeNocAddrOverflow;
        }
    } else {
        if (addr + len > MEM_L1_BASE + MEM_L1_SIZE) {
            return DebugSanitizeNocAddrOverflow;
        }
    }
#else
    if (addr + len > MEM_L1_BASE + MEM_L1_SIZE) {
        return DebugSanitizeNocAddrOverflow;
    }
#endif

#if !defined(DISPATCH_KERNEL) || (DISPATCH_KERNEL == 0)
#if defined(COMPILE_FOR_DISPATCH_ENGINE)
    constexpr uint32_t read_only_end = DISPATCH_MEM_MAP_END;
#else
    constexpr uint32_t read_only_end = MEM_MAP_READ_ONLY_END;
#endif
    if (write && (addr < read_only_end)) {
        return DebugSanitizeNocAddrMailbox;
    }
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // The read-only region is aliased into the uncached view; a write there hits the same reserved
    // memory. Only local buffers use the alias (remote targets are physical, bounded above). Raw
    // address kept for reporting.
    if (is_local_buffer && write && addr >= MEM_L1_UNCACHED_BASE && addr < MEM_L1_UNCACHED_BASE + read_only_end) {
        return DebugSanitizeNocAddrMailbox;
    }
#endif
#endif
    return DebugSanitizeOK;
}

inline uint16_t debug_valid_pcie_addr(uint64_t addr, uint64_t len) {
    if (addr + len <= addr) {
        return DebugSanitizeNocAddrZeroLength;
    }

    core_info_msg_t tt_l1_ptr* core_info = GET_MAILBOX_ADDRESS_DEV(core_info);
    if (addr < core_info->noc_pcie_addr_base) {
        return DebugSanitizeNocAddrUnderflow;
    }
    if (addr + len > core_info->noc_pcie_addr_end) {
        return DebugSanitizeNocAddrOverflow;
    }
    return DebugSanitizeOK;
}
inline uint16_t debug_valid_dram_addr(uint64_t addr, uint64_t len) {
    if (addr + len <= addr) {
        return DebugSanitizeNocAddrZeroLength;
    }

    core_info_msg_t tt_l1_ptr* core_info = GET_MAILBOX_ADDRESS_DEV(core_info);
    if (addr < core_info->noc_dram_addr_base) {
        return DebugSanitizeNocAddrUnderflow;
    }
    if (addr + len > core_info->noc_dram_addr_end) {
        return DebugSanitizeNocAddrOverflow;
    }
    return DebugSanitizeOK;
}

inline uint16_t debug_valid_eth_addr(uint64_t addr, uint64_t len, bool write) {
    if (addr + len <= addr) {
        return DebugSanitizeNocAddrZeroLength;
    }
#if defined(ARCH_QUASAR)
    // An HSIO tile has two CCEs, MEM_IERISC_ETH_CCES windows of MEM_IERISC_L1_SIZE each. Addresses may be CCE-relative
    // or native (CCE1 at one window up), and a local buffer may sit in the uncached alias (8 MiB above the CCE's own
    // base). Fold the alias away, then require the transfer to stay within one CCE's SRAM.
    if (addr >= MEM_IERISC_UNCACHED_BASE) {
        addr -= MEM_IERISC_UNCACHED_BASE;
    }
    if (addr + len > static_cast<uint64_t>(MEM_IERISC_ETH_CCES) * MEM_IERISC_L1_SIZE ||
        (addr / MEM_IERISC_L1_SIZE) != ((addr + len - 1) / MEM_IERISC_L1_SIZE)) {
        return DebugSanitizeNocAddrOverflow;
    }
    addr %= MEM_IERISC_L1_SIZE;  // offset within that CCE, for the mailbox check
#else
    if (addr < MEM_ETH_BASE) {
        return DebugSanitizeNocAddrUnderflow;
    }
    if (addr + len > MEM_ETH_BASE + MEM_ETH_SIZE) {
        return DebugSanitizeNocAddrOverflow;
    }
#endif
    constexpr uint64_t mem_mailbox_end = MEM_IERISC_MAILBOX_END < eth_l1_mem::address_map::ERISC_MEM_MAILBOX_END
                                             ? MEM_IERISC_MAILBOX_END
                                             : eth_l1_mem::address_map::ERISC_MEM_MAILBOX_END;

#if !defined(DISPATCH_KERNEL) || (DISPATCH_KERNEL == 0)
    if (write && (addr < mem_mailbox_end)) {
        return DebugSanitizeNocAddrMailbox;
    }
#endif
    return DebugSanitizeOK;
}

#if defined(COMPILE_FOR_DRISC)
inline uint16_t debug_valid_drisc_addr(uint64_t addr, uint64_t len, bool write) {
    if (addr + len <= addr) {
        return DebugSanitizeNocAddrZeroLength;
    }
#if defined(ARCH_QUASAR)
    // CCE SRAM is the same size as worker L1 and aliases the same way, so a local buffer may sit in
    // either view. Kernels reach the mailbox through the uncached alias, so the mailbox check needs
    // the view-relative offset rather than the raw address.
    if (!debug_l1_access_within_single_view(addr, len)) {
        return DebugSanitizeNocAddrOverflow;
    }
    const uint64_t local_addr = (addr >= MEM_L1_UNCACHED_BASE) ? (addr - MEM_L1_UNCACHED_BASE) : addr;
    constexpr uint64_t mailbox_end = MEM_MIMIR_CCE_MAILBOX_END;
#else
    if (addr < MEM_DRISC_L1_BASE) {
        return DebugSanitizeNocAddrUnderflow;
    }
    if (addr + len > MEM_DRISC_L1_BASE + MEM_DRISC_L1_SIZE) {
        return DebugSanitizeNocAddrOverflow;
    }
    const uint64_t local_addr = addr;
    constexpr uint64_t mailbox_end = MEM_DRISC_MAILBOX_END;
#endif
#if !defined(DISPATCH_KERNEL) || (DISPATCH_KERNEL == 0)
    if (write && (local_addr < mailbox_end)) {
        return DebugSanitizeNocAddrMailbox;
    }
#endif
    return DebugSanitizeOK;
}
#endif

#if !defined(WATCHER_DISABLE_CB_SANITIZE) && !defined(COMPILE_FOR_ERISC) && !defined(COMPILE_FOR_IDLE_ERISC) && \
    !defined(COMPILE_FOR_DRISC)
// Check whether an L1 address range [l1_addr, l1_addr+len) that falls within a
// circular buffer stays within that buffer's allocated region.  Only runs on
// BRISC/NCRISC where cb_addr_shift == 0 (addresses are in bytes).
// Relies on unused CBs having fifo_size == 0 (cleared at kernel startup).
// Effectively BH/WH-only: Quasar uses DFBs (separate g_dfb_interface) and never populates
// cb_interface[], so every slot is fifo_size == 0 and this returns OK -- no alias handling needed.
inline uint16_t debug_valid_cb_addr(uint32_t l1_addr, uint32_t len) {
    for (uint32_t i = 0; i < NUM_CIRCULAR_BUFFERS; i++) {
        LocalCBInterface& cb = get_local_cb_interface(i);
        if (cb.fifo_size == 0) {
            continue;  // unused CB
        }

        uint32_t cb_start = cb.fifo_limit - cb.fifo_size;
        uint32_t cb_end = cb.fifo_limit;

        // Check if l1_addr falls inside this CB's region
        if (l1_addr >= cb_start && l1_addr < cb_end) {
            // Address is in this CB – verify the full transfer fits
            // Use 64-bit arithmetic to avoid overflow on the end address.
            if (static_cast<uint64_t>(l1_addr) + len > cb_end) {
                return DebugSanitizeCBOutOfBounds;
            }
            return DebugSanitizeOK;
        }
    }
    // Address is not inside any known CB; other checks will validate it.
    return DebugSanitizeOK;
}
#endif  // !WATCHER_DISABLE_CB_SANITIZE && !COMPILE_FOR_ERISC && !COMPILE_FOR_IDLE_ERISC && !COMPILE_FOR_DRISC

// Note:
//  - this isn't racy w/ the host so long as return_code is written last
//  - this isn't racy between riscvs so long as each gets their own noc_index as is the case on WH/BH
//  - for Quasar, multiple DMs share one NOC and may race to report errors; a static lock in the
//    DM firmware's shared .bss is atomically claimed (amoswap) so only the first writer proceeds.
//    A static suffices since TRISCs never reach this code, avoiding a mailbox struct size increase.
//    Metadata is written to the cached L1 alias of the mailbox, then flushed to make it visible to host.
void __attribute__((noinline)) debug_sanitize_post_addr_and_hang(
    uint8_t noc_id,
    uint64_t noc_addr,
    uint32_t l1_addr,
    uint32_t len,
    debug_sanitize_noc_cast_t multicast,
    debug_sanitize_noc_dir_t dir,
    debug_sanitize_noc_which_core_t which_core,
    uint16_t return_code) {
    if (return_code == DebugSanitizeOK) {
        return;
    }

    debug_sanitize_addr_msg_t tt_l1_ptr* v = *GET_MAILBOX_ADDRESS_DEV(watcher.sanitize);
    volatile debug_sanitize_addr_msg_t* san = &v[noc_id];

#if defined(ARCH_QUASAR)
    // TODO: Remove this check once mailbox is accessed via cached memory (see dm.cc UNCACHED_MEM_MAILBOX_BASE)
    uintptr_t addr = reinterpret_cast<uintptr_t>(san);
    if (addr >= MEM_L1_UNCACHED_BASE) {
        san = reinterpret_cast<volatile debug_sanitize_addr_msg_t*>(addr - MEM_L1_UNCACHED_OFFSET);
    }
    static volatile uint32_t s_sanitize_lock = 0;
    uint32_t old = __atomic_exchange_n(&s_sanitize_lock, 0xDEADBEEFu, __ATOMIC_ACQ_REL);
    if (!old)
#else
    if (san->return_code == DebugSanitizeOK)
#endif
    {
        san->noc_addr = noc_addr;
        san->l1_addr = l1_addr;
        san->len = len;
        san->which_risc = internal_::get_hw_thread_idx();
        san->is_multicast = (multicast == DEBUG_SANITIZE_NOC_MULTICAST);
        san->is_write = (dir == DEBUG_SANITIZE_NOC_WRITE);
        san->is_target = (which_core == DEBUG_SANITIZE_NOC_TARGET);
        san->return_code = return_code;
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
        // Flush the mailbox metadata range to L1 so host sees all fields via NOC; fence ensures completion
        flush_l2_cache_range(reinterpret_cast<uintptr_t>(san), sizeof(debug_sanitize_addr_msg_t));
#endif
    }

    // A Keraunos CCE (Quasar) has no base firmware to exit to, and disable_erisc_app() would store to its reset
    // vector, so it hangs.
#if defined(COMPILE_FOR_ERISC) && !defined(ARCH_QUASAR)
    // Update launch msg to show that we've exited. This is required so that the next run doesn't think there's a kernel
    // still running and try to make it exit.
    volatile tt_l1_ptr go_msg_t* go_message_ptr = GET_MAILBOX_ADDRESS_DEV(go_messages[0].slot[0]);
    go_message_ptr->signal = RUN_MSG_DONE;

    // For erisc, we can't hang the kernel/fw, because the core doesn't get restarted when a new
    // kernel is written. In this case we'll do an early exit back to base FW.
    internal_::disable_erisc_app();
    // Subordinates do not have an erisc exit
#if (defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)) || !defined(ARCH_BLACKHOLE)
    erisc_exit();
#endif
#endif

    while (1) {
        ;
    }
}

#if defined(DEBUG_SANITIZE_SHARED_NOC_CMD_BUF)
// This kernel shares its dedicated NOC with the other data movement kernel on the core
// (DataMovement1XXConfig::dedicated_noc_sharing), which holds up only while the two program disjoint command
// buffers: a command buffer carries the state of stateful (set_state / with_state) transactions, so a second
// user redirects them. Called on every command issue. Records this RISC's use of cmd_buf on noc and reports
// the other RISC having used it since the launch began (watcher_msg_t::noc_cmd_buf_usage, which BRISC
// firmware clears per launch). Two first uses that cross in flight can each miss the other's record; the next
// issue on either RISC then catches it.
void __attribute__((noinline)) debug_sanitize_shared_noc_cmd_buf(uint32_t noc, uint32_t cmd_buf) {
    const uint32_t my_risc = internal_::get_hw_thread_idx();
    auto* usage = GET_MAILBOX_ADDRESS_DEV(watcher.noc_cmd_buf_usage[noc]);
    const uint8_t cmd_buf_bit = 1u << cmd_buf;
    usage->by_risc[my_risc] |= cmd_buf_bit;
    const uint8_t other_cmd_bufs = usage->by_risc[1 - my_risc];
    if (other_cmd_bufs & cmd_buf_bit) {
        // Reported with the command buffer as l1_addr and the other RISC's command buffers as len.
        debug_sanitize_post_addr_and_hang(
            noc,
            0,
            cmd_buf,
            other_cmd_bufs,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeNocSharedCmdBuf);
    }
}
#endif

inline void debug_sanitize_check_linked_transactions(
    uint8_t noc_id,
    uint64_t noc_addr,
    uint32_t l1_addr,
    uint32_t noc_len,
    debug_sanitize_noc_cast_t multicast,
    debug_sanitize_noc_dir_t dir) {
    if (multicast == DEBUG_SANITIZE_NOC_UNICAST) {
        // Submitting a non-mcast transaction if there's a linked transaction on any cmd_buf will cause a deadlock.
        auto* watcher_msg = GET_MAILBOX_ADDRESS_DEV(watcher);
        if (watcher_msg->noc_linked_status[noc_id]) {
            debug_sanitize_post_addr_and_hang(
                noc_id,
                noc_addr,
                l1_addr,
                noc_len,
                multicast,
                dir,
                DEBUG_SANITIZE_NOC_TARGET,
                DebugSanitizeNocLinkedTransactionViolation);
        }
    }
}

#if defined(NOC_ATT_ENABLED)
// ATT version of the check below. A unicast operand has no x/y: the active map decodes it into a
// window, a selector row and an offset (noc_att::classify_operand). The transfer must fit inside the
// window's offset field, because bytes past it spill into the selector and land on another tile. After
// that the usual DRAM / register / L1 checks run on the offset, as they run on the XY local address.
// A multicast operand is the software rectangle (four worker coordinates plus an offset) and is
// checked the way the issue path resolves it.
// Returns the alignment mask for the kind of target, like the XY version.
uint32_t debug_sanitize_noc_addr(
    uint8_t noc_id,
    uint64_t noc_addr,
    uint32_t l1_addr,
    uint32_t noc_len,
    debug_sanitize_noc_cast_t multicast,
    debug_sanitize_noc_dir_t dir,
    bool check_linked) {
    uint64_t noc_local_addr = 0;
    bool is_dram = false;
    uint16_t return_code = DebugSanitizeOK;
    if (multicast) {
        const noc_att::MulticastDescriptorFields rect = noc_att::decode_multicast_descriptor(noc_addr);
        const noc_att::Window& window = noc_att::map_window(ACTIVE_ATT_MAP, noc_att::WindowClass::Worker);
        if (!rect.valid) {
            return_code = DebugSanitizeNocTargetInvalidXY;
        } else if (rect.end_x < rect.start_x || rect.end_y < rect.start_y) {
            // No wrap-around on Quasar: the end corner cannot be before the start corner.
            return_code = DebugSanitizeNocMulticastInvalidRange;
        } else if (
            !noc_att::resolve(ACTIVE_ATT_MAP, noc_att::Address::worker(rect.start_x, rect.start_y, 0)).valid ||
            !noc_att::resolve(ACTIVE_ATT_MAP, noc_att::Address::worker(rect.end_x, rect.end_y, 0)).valid) {
            return_code = DebugSanitizeNocMulticastNonWorker;
        } else if (!window.transfer_supported(rect.local_address, noc_len)) {
            return_code = noc_len == 0 ? DebugSanitizeNocAddrZeroLength : DebugSanitizeNocAddrOverflow;
        }
        noc_local_addr = rect.local_address;
    } else {
        const noc_att::OperandTarget target = noc_att::classify_operand(ACTIVE_ATT_MAP, noc_addr);
        if (target.kind == noc_att::OperandTarget::Kind::Invalid) {
            return_code = DebugSanitizeNocTargetInvalidXY;
        } else {
            const noc_att::Window& window = noc_att::map_window(ACTIVE_ATT_MAP, target.window);
            if (!window.transfer_supported(window.local_address(noc_addr), noc_len)) {
                return_code = noc_len == 0 ? DebugSanitizeNocAddrZeroLength : DebugSanitizeNocAddrOverflow;
            }
        }
        is_dram = target.kind == noc_att::OperandTarget::Kind::Dram;
        noc_local_addr = target.local_address;
    }
    debug_sanitize_post_addr_and_hang(
        noc_id, noc_addr, l1_addr, noc_len, multicast, dir, DEBUG_SANITIZE_NOC_TARGET, return_code);
#if defined(WATCHER_ENABLE_NOC_SANITIZE_LINKED_TRANSACTION)
    if (check_linked) {
        debug_sanitize_check_linked_transactions(noc_id, noc_addr, l1_addr, noc_len, multicast, dir);
    }
#endif

    uint32_t alignment_mask =
        (dir == DEBUG_SANITIZE_NOC_READ ? NOC_L1_READ_ALIGNMENT_BYTES : NOC_L1_WRITE_ALIGNMENT_BYTES) - 1;
    if (is_dram) {
        alignment_mask =
            (dir == DEBUG_SANITIZE_NOC_READ ? NOC_DRAM_READ_ALIGNMENT_BYTES : NOC_DRAM_WRITE_ALIGNMENT_BYTES) - 1;
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            debug_valid_dram_addr(noc_local_addr, noc_len));
    } else if (debug_valid_reg_addr(noc_local_addr, noc_len, AddressableCoreType::TENSIX)) {
        alignment_mask = NOC_REG_ALIGNMENT_BYTES - 1;
    } else {
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            debug_valid_worker_addr(
                noc_local_addr, noc_len, dir == DEBUG_SANITIZE_NOC_WRITE, false));  // remote NOC target
    }
    return alignment_mask;
}
#else
// Return value is the alignment mask for the type of core the noc address points
// to. Need to do this because L1 alignment needs to match the noc address alignment requirements,
// even if it's different than the inherent L1 alignment requirements.
// Direction is specified because reads and writes may have different L1 requirements (see noc_parameters.h).
uint32_t debug_sanitize_noc_addr(
    uint8_t noc_id,
    uint64_t noc_addr,
    uint32_t l1_addr,
    uint32_t noc_len,
    debug_sanitize_noc_cast_t multicast,
    debug_sanitize_noc_dir_t dir,
    bool check_linked) {
    // Different encoding of noc addr depending on multicast vs unitcast
    uint8_t x, y;
    if (multicast) {
        x = (uint8_t)NOC_MCAST_ADDR_START_X(noc_addr);
        y = (uint8_t)NOC_MCAST_ADDR_START_Y(noc_addr);
    } else {
        x = (uint8_t)NOC_UNICAST_ADDR_X(noc_addr);
        y = (uint8_t)NOC_UNICAST_ADDR_Y(noc_addr);
    }
    uint64_t noc_local_addr = NOC_LOCAL_ADDR(noc_addr);
    bool is_virtual_coord = false;
    AddressableCoreType core_type = get_core_type(noc_id, x, y, is_virtual_coord);
    // Extra check for multicast
    if (multicast) {
        uint8_t x_end = (uint8_t)NOC_MCAST_ADDR_END_X(noc_addr);
        uint8_t y_end = (uint8_t)NOC_MCAST_ADDR_END_Y(noc_addr);
        bool is_virtual_coord_end = false;
        AddressableCoreType end_core_type = get_core_type(noc_id, x_end, y_end, is_virtual_coord_end);
        uint16_t return_code = DebugSanitizeOK;
        bool both_cores_tensix =
            (core_type == AddressableCoreType::TENSIX && end_core_type == AddressableCoreType::TENSIX);

        if (!both_cores_tensix) {
            return_code = DebugSanitizeNocMulticastNonWorker;
        }
        if (is_virtual_coord != is_virtual_coord_end) {
            return_code = DebugSanitizeNocMixedVirtualandPhysical;
        }

        // Only check wrap-around for Tensix-to-Tensix multicasts
        if (both_cores_tensix) {
            // NoC torus architectures (WH/BH) support wrap-around multicasts where end < start.
            // Quasar is non-torus with 1 NOC, so start <= end is required regardless of coord type.
#ifdef ARCH_QUASAR
            if (x > x_end || y > y_end) {
                return_code = DebugSanitizeNocMulticastInvalidRange;
            }
#endif
        } else {
            // For non-Tensix multicasts, enforce start <= end on all architectures
            if (is_virtual_coord && is_virtual_coord_end) {
                if (noc_id == 0) {
                    if (x > x_end || y > y_end) {
                        return_code = DebugSanitizeNocMulticastInvalidRange;
                    }
                } else {
                    if (x_end > x || y_end > y) {
                        return_code = DebugSanitizeNocMulticastInvalidRange;
                    }
                }
            } else {
                if (x > x_end || y > y_end) {
                    return_code = DebugSanitizeNocMulticastInvalidRange;
                }
            }
        }
        debug_sanitize_post_addr_and_hang(
            noc_id, noc_addr, l1_addr, noc_len, multicast, dir, DEBUG_SANITIZE_NOC_TARGET, return_code);
    }
#if defined(WATCHER_ENABLE_NOC_SANITIZE_LINKED_TRANSACTION)
    if (check_linked) {
        debug_sanitize_check_linked_transactions(noc_id, noc_addr, l1_addr, noc_len, multicast, dir);
    }
#endif

    // Check noc addr, we save the alignment requirement from the noc src/dst because the L1 address
    // needs to match alignment.
    // Reads and writes may have different alignment requirements, see noc_parameters.h for details.
    uint32_t alignment_mask =
        (dir == DEBUG_SANITIZE_NOC_READ ? NOC_L1_READ_ALIGNMENT_BYTES : NOC_L1_WRITE_ALIGNMENT_BYTES) -
        1;  // Default alignment, only override in certain cases.
    // Reg-space targets (on DRAM/ETH/TENSIX overlay) bypass the type specific addr validator and
    // use reg alignment instead
    if ((core_type == AddressableCoreType::DRAM || core_type == AddressableCoreType::ETH ||
         core_type == AddressableCoreType::TENSIX || core_type == AddressableCoreType::DISPATCH) &&
        debug_valid_reg_addr(noc_local_addr, noc_len, core_type)) {
        alignment_mask = NOC_REG_ALIGNMENT_BYTES - 1;
    } else if (core_type == AddressableCoreType::PCIE) {
        alignment_mask =
            (dir == DEBUG_SANITIZE_NOC_READ ? NOC_PCIE_READ_ALIGNMENT_BYTES : NOC_PCIE_WRITE_ALIGNMENT_BYTES) - 1;
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            debug_valid_pcie_addr(noc_local_addr, noc_len));
    } else if (core_type == AddressableCoreType::DRAM) {
        alignment_mask =
            (dir == DEBUG_SANITIZE_NOC_READ ? NOC_DRAM_READ_ALIGNMENT_BYTES : NOC_DRAM_WRITE_ALIGNMENT_BYTES) - 1;
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            debug_valid_dram_addr(noc_local_addr, noc_len));
    } else if (core_type == AddressableCoreType::ETH) {
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            debug_valid_eth_addr(noc_local_addr, noc_len, dir == DEBUG_SANITIZE_NOC_WRITE));
    } else if (core_type == AddressableCoreType::TENSIX || core_type == AddressableCoreType::DISPATCH) {
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            debug_valid_worker_addr(
                noc_local_addr, noc_len, dir == DEBUG_SANITIZE_NOC_WRITE, false));  // remote NOC target
    } else {
        // Bad XY
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            l1_addr,
            noc_len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeNocTargetInvalidXY);
    }

    return alignment_mask;
}
#endif  // NOC_ATT_ENABLED

void debug_sanitize_noc_and_worker_addr(
    uint8_t noc_id,
    uint64_t noc_addr,
    uint32_t worker_addr,
    uint32_t len,
    debug_sanitize_noc_cast_t multicast,
    debug_sanitize_noc_dir_t dir,
    bool check_linked) {
    // Check noc addr, get any extra alignment req for worker.
    uint32_t alignment_mask = debug_sanitize_noc_addr(noc_id, noc_addr, worker_addr, len, multicast, dir, check_linked);

#if defined(ARCH_QUASAR)
    // AIHWE-6384: a NOC read whose destination is a local register can strand the response and stall L1
    // writes; reads must land in L1. Every register map sits at or above TT_LOCAL_TENSIX_REG_MAP_BASE_ADDR.
    // A Keraunos CCE's SRAM has its uncached alias there; a read into the alias is checked as L1 below.
    if (dir == DEBUG_SANITIZE_NOC_READ && worker_addr + len > TT_LOCAL_TENSIX_REG_MAP_BASE_ADDR
#if defined(KERAUNOS_CCE_NOC)
        && debug_valid_eth_addr(worker_addr, len, false) != DebugSanitizeOK
#endif
    ) {
        debug_sanitize_post_addr_and_hang(
            noc_id,
            noc_addr,
            worker_addr,
            len,
            multicast,
            dir,
            DEBUG_SANITIZE_NOC_LOCAL,
            DebugSanitizeNocReadToRegAddr);
    }
#endif

    // Check worker addr and alignment, but these don't apply to regs.
    if (!debug_valid_reg_addr(worker_addr, len)) {
        // Local addr needs to be checked depending on core type.
#if defined(COMPILE_FOR_ERISC) || defined(COMPILE_FOR_IDLE_ERISC)
        uint16_t return_code = debug_valid_eth_addr(worker_addr, len, dir == DEBUG_SANITIZE_NOC_READ);
#elif defined(COMPILE_FOR_DRISC)
        uint16_t return_code = debug_valid_drisc_addr(worker_addr, len, dir == DEBUG_SANITIZE_NOC_READ);
#else
        uint16_t return_code =
            debug_valid_worker_addr(worker_addr, len, dir == DEBUG_SANITIZE_NOC_READ, true);  // local buffer
#endif
        debug_sanitize_post_addr_and_hang(
            noc_id, noc_addr, worker_addr, len, multicast, dir, DEBUG_SANITIZE_NOC_LOCAL, return_code);

        if ((worker_addr & alignment_mask) != (noc_addr & alignment_mask)) {
            debug_sanitize_post_addr_and_hang(
                noc_id,
                noc_addr,
                worker_addr,
                len,
                multicast,
                dir,
                DEBUG_SANITIZE_NOC_TARGET,
                DebugSanitizeNocAlignment);
        }
    }

#if !defined(WATCHER_DISABLE_CB_SANITIZE) && !defined(COMPILE_FOR_ERISC) && !defined(COMPILE_FOR_IDLE_ERISC) && \
    !defined(COMPILE_FOR_DRISC)
    // Check local L1 address against CB bounds (both read and write directions).
    debug_sanitize_post_addr_and_hang(
        noc_id,
        noc_addr,
        worker_addr,
        len,
        multicast,
        dir,
        DEBUG_SANITIZE_NOC_LOCAL,
        debug_valid_cb_addr(worker_addr, len));
#endif
}

#if defined(NOC_ATT_ENABLED)
void debug_throw_on_dram_addr(uint8_t noc_id, uint64_t addr, uint32_t len) {
    if (noc_att::classify_operand(ACTIVE_ATT_MAP, addr).kind == noc_att::OperandTarget::Kind::Dram) {
        debug_sanitize_post_addr_and_hang(
            noc_id,
            addr,
            0,
            len,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeInlineWriteDramUnsupported);
    }
}
#else
void debug_throw_on_dram_addr(uint8_t noc_id, uint64_t addr, uint32_t len) {
    uint8_t x = (uint8_t)NOC_UNICAST_ADDR_X(addr);
    uint8_t y = (uint8_t)NOC_UNICAST_ADDR_Y(addr);
    bool is_virtual_coord = true;
    AddressableCoreType core_type = get_core_type(noc_id, x, y, is_virtual_coord);
    if (core_type == AddressableCoreType::DRAM) {
        // DRISC overlay stream-reg space is a valid DRAM target; skip the throw.
        uint64_t noc_local_addr = NOC_LOCAL_ADDR(addr);
        if (debug_valid_reg_addr(noc_local_addr, len, core_type)) {
            return;
        }
        debug_sanitize_post_addr_and_hang(
            noc_id,
            addr,
            0,
            len,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeInlineWriteDramUnsupported);
    }
}
#endif  // NOC_ATT_ENABLED

void debug_sanitize_l1_access(uint64_t addr, uint32_t len) {
    bool illegal = (addr + len <= addr);  // zero length / wraparound
#if defined(COMPILE_FOR_ERISC) && !defined(ETH_NO_BASE_FIRMWARE)
    illegal = illegal || (addr + len > MEM_ETH_SIZE);
#elif defined(ARCH_QUASAR) && (defined(COMPILE_FOR_IDLE_ERISC) || defined(COMPILE_FOR_ERISC))
    // Either CCE of the tile, in its cached view or its uncached alias, within one CCE (see debug_valid_eth_addr).
    illegal = illegal || (debug_valid_eth_addr(addr, len, false) != DebugSanitizeOK);
#elif defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Ahead of the DRISC case: CCE is a DM-class core, so it is built with COMPILE_FOR_DM and its
    // SRAM aliases like worker L1. Access must lie wholly within the cached view or the uncached
    // alias (not straddle the seam). Report the raw address (not a normalized one) so errors
    // reflect what the kernel used.
    illegal = illegal || !debug_l1_access_within_single_view(addr, len);
#elif defined(COMPILE_FOR_DRISC)
    illegal = illegal || (addr + len > MEM_DRISC_L1_SIZE);
#else
    illegal = illegal || (addr + len > MEM_L1_SIZE);
#endif
    if (illegal) {
        debug_sanitize_post_addr_and_hang(
            0,  // unused (not a noc transaction)
            0,  // unused (not a noc transaction)
            addr,
            len,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeL1AddrOverflow);
    }
}

void debug_sanitize_eth(uint32_t src_addr, uint32_t dst_addr, uint32_t len) {
    // This check assumes all chips have the same size of eth core L1 memory.
#if defined(COMPILE_FOR_ERISC) && !defined(ETH_NO_BASE_FIRMWARE)
    constexpr uint32_t l1_overflow_addr = MEM_ETH_SIZE;
    if (src_addr + len <= src_addr || src_addr + len > l1_overflow_addr) {
        debug_sanitize_post_addr_and_hang(
            0,  // unused (not a noc transaction)
            0,  // unused (not a noc transaction)
            src_addr,
            len,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeEthSrcL1AddrOverflow);
    }
    if (dst_addr + len <= dst_addr || dst_addr + len > l1_overflow_addr) {
        debug_sanitize_post_addr_and_hang(
            0,  // unused (not a noc transaction)
            0,  // unused (not a noc transaction)
            dst_addr,
            len,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeEthDestL1AddrOverflow);
    }
#endif
}

#if defined(NOC_ATT_ENABLED)
// Under the ATT the command buffer's source and destination registers each hold a whole 64-bit
// operand (the coordinate register only carries multicast extents). MID reads the upper word of a
// register, LO the lower word. The local side of a transfer is also an operand, and its lower word is
// the L1 address.
static_assert(
    (uint64_t{NOC_ATT_LOCAL_WINDOW_BASE} & 0xFFFFFFFFull) == 0,
    "the FROM_STATE checks take the L1 address from the lower word of a local operand");
inline uint64_t debug_att_cmd_buf_dest(uint8_t noc_id, uint32_t cmd_buf) {
    return ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_MID) << 32) |
           (uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_LO);
}
inline uint64_t debug_att_cmd_buf_src(uint8_t noc_id, uint32_t cmd_buf) {
    return ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_MID) << 32) |
           (uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_LO);
}
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_FROM_STATE(noc_id, read_cmd_buf) \
    DEBUG_SANITIZE_NOC_READ_TRANSACTION_(                                    \
        noc_id,                                                              \
        debug_att_cmd_buf_src(noc_id, read_cmd_buf),                         \
        NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_RET_ADDR_LO),         \
        NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_AT_LEN_BE),           \
        false);
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_FROM_STATE(noc_id, cmd_buf) \
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                               \
        noc_id,                                                          \
        debug_att_cmd_buf_dest(noc_id, cmd_buf),                         \
        NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_LO),         \
        NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_AT_LEN_BE),            \
        false);
#define DEBUG_SANITIZE_NOC_ADDR_FROM_STATE(noc_id, cmd_buf) \
    DEBUG_SANITIZE_NOC_ADDR(noc_id, debug_att_cmd_buf_dest(noc_id, cmd_buf), 4);
#else
// TODO: Clean these up with #7453
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_FROM_STATE(noc_id, read_cmd_buf)                                       \
    DEBUG_SANITIZE_NOC_READ_TRANSACTION_(                                                                          \
        noc_id,                                                                                                    \
        ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_MID) << 32) |                      \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_LO)),                              \
        NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_RET_ADDR_LO),                                               \
        NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_AT_LEN_BE),                                                 \
        false);
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_FROM_STATE(noc_id, cmd_buf)                                     \
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                                                                   \
        noc_id,                                                                                              \
        ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_MID) << 32) |                      \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_LO)),                              \
        NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_LO),                                             \
        NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_AT_LEN_BE),                                                \
        false);
// Used for inline writes. On tt-1xx, the destination lives in NOC_TARG_ADDR; on Quasar RoCC-backed command
// buffers, the destination lives in DEST, exposed through the legacy NOC_RET_ADDR aliases.
#if defined(ARCH_QUASAR)
#define DEBUG_SANITIZE_NOC_ADDR_FROM_STATE(noc_id, cmd_buf)                                                  \
    DEBUG_SANITIZE_NOC_ADDR(                                                                                 \
        noc_id,                                                                                              \
        ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_MID) << 32) |                      \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_LO)),                              \
        4);
#else
#define DEBUG_SANITIZE_NOC_ADDR_FROM_STATE(noc_id, cmd_buf)                                                   \
    DEBUG_SANITIZE_NOC_ADDR(                                                                                  \
        noc_id,                                                                                               \
        ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_MID) << 32) |                      \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_TARG_ADDR_LO)),                              \
        4);
#endif
#endif  // NOC_ATT_ENABLED
#define DEBUG_SANITIZE_NOC_ADDR_(noc_id, a, l, check_linked)                                                     \
    debug_sanitize_noc_addr(noc_id, a, 0, l, DEBUG_SANITIZE_NOC_UNICAST, DEBUG_SANITIZE_NOC_READ, check_linked); \
    LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_ADDR(noc_id, a, l) DEBUG_SANITIZE_NOC_ADDR_(noc_id, a, l, true)
#define DEBUG_SANITIZE_NOC_MULTI_ADDR_(noc_id, a, l, check_linked)                                                  \
    debug_sanitize_noc_addr(noc_id, a, 0, l, DEBUG_SANITIZE_NOC_MULTICAST, DEBUG_SANITIZE_NOC_WRITE, check_linked); \
    LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_MULTI_ADDR(noc_id, a, l) DEBUG_SANITIZE_NOC_MULTI_ADDR_(noc_id, a, l, true)
#define DEBUG_SANITIZE_NOC_TRANSACTION(noc_id, noc_a, worker_a, l, multicast, dir)        \
    debug_sanitize_noc_and_worker_addr(noc_id, noc_a, worker_a, l, multicast, dir, true); \
    LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_(noc_id, noc_a, worker_a, l, check_linked)                  \
    debug_sanitize_noc_and_worker_addr(                                                                 \
        noc_id, noc_a, worker_a, l, DEBUG_SANITIZE_NOC_UNICAST, DEBUG_SANITIZE_NOC_READ, check_linked); \
    LOG_LEN(l);                                                                                         \
    debug_insert_delay((uint8_t)TransactionRead);
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION(noc_id, noc_a, worker_a, l) \
    DEBUG_SANITIZE_NOC_READ_TRANSACTION_(noc_id, noc_a, worker_a, l, true)
#define DEBUG_SANITIZE_NOC_MULTI_READ_TRANSACTION(noc_id, noc_a, worker_a, l)                     \
    debug_sanitize_noc_and_worker_addr(                                                           \
        noc_id, noc_a, worker_a, l, DEBUG_SANITIZE_NOC_MULTICAST, DEBUG_SANITIZE_NOC_READ, true); \
    LOG_LEN(l);                                                                                   \
    debug_insert_delay((uint8_t)TransactionRead);
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(noc_id, noc_a, worker_a, l, check_linked)                  \
    debug_sanitize_noc_and_worker_addr(                                                                  \
        noc_id, noc_a, worker_a, l, DEBUG_SANITIZE_NOC_UNICAST, DEBUG_SANITIZE_NOC_WRITE, check_linked); \
    LOG_LEN(l);                                                                                          \
    debug_insert_delay((uint8_t)TransactionWrite)
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc_id, noc_a, worker_a, l) \
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(noc_id, noc_a, worker_a, l, true);
#define DEBUG_SANITIZE_NOC_MULTI_WRITE_TRANSACTION(noc_id, noc_a, worker_a, l)                     \
    debug_sanitize_noc_and_worker_addr(                                                            \
        noc_id, noc_a, worker_a, l, DEBUG_SANITIZE_NOC_MULTICAST, DEBUG_SANITIZE_NOC_WRITE, true); \
    LOG_LEN(l);                                                                                    \
    debug_insert_delay((uint8_t)TransactionWrite);

#if defined(NOC_ATT_ENABLED)
// _WITH_ADDR_STATE macros: set_state/with_state keep the operand's base (window and selector) in
// software and add the per-call address when issuing. Rebuild the operand the same way here, so the
// sanitizer checks exactly what will be issued.
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_AND_SIZE_STATE(noc_id, noc_a_lower, worker_a) \
    {                                                                                               \
        while (!noc_cmd_buf_ready(noc_id, read_cmd_buf));                                           \
        DEBUG_SANITIZE_NOC_READ_TRANSACTION_(                                                       \
            noc_id,                                                                                 \
            noc_v3_state_operand(noc_v3_read_state_base[read_cmd_buf], noc_a_lower),                \
            worker_a,                                                                               \
            NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_AT_LEN_BE),                              \
            false);                                                                                 \
    }
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_STATE(noc_id, noc_a_lower, worker_a, l)                     \
    {                                                                                                             \
        while (!noc_cmd_buf_ready(noc_id, read_cmd_buf));                                                         \
        DEBUG_SANITIZE_NOC_READ_TRANSACTION_(                                                                     \
            noc_id, noc_v3_state_operand(noc_v3_read_state_base[read_cmd_buf], noc_a_lower), worker_a, l, false); \
    }
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_AND_SIZE_STATE(noc_id, noc_a_lower, worker_a) \
    {                                                                                                \
        while (!noc_cmd_buf_ready(noc_id, write_cmd_buf));                                           \
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                                                       \
            noc_id,                                                                                  \
            noc_v3_state_operand(noc_v3_write_state_base[write_cmd_buf], noc_a_lower),               \
            worker_a,                                                                                \
            NOC_CMD_BUF_READ_REG(noc_id, write_cmd_buf, NOC_AT_LEN_BE),                              \
            false);                                                                                  \
    }
// _ON takes the command buffer explicitly.
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE_ON(noc_id, cmd_buf, noc_a_lower, worker_a, l)    \
    {                                                                                                         \
        while (!noc_cmd_buf_ready(noc_id, cmd_buf));                                                          \
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                                                                \
            noc_id, noc_v3_state_operand(noc_v3_write_state_base[cmd_buf], noc_a_lower), worker_a, l, false); \
    }
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE(noc_id, noc_a_lower, worker_a, l) \
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE_ON(noc_id, write_cmd_buf, noc_a_lower, worker_a, l)
#else
// _WITH_ADDR_STATE macros read coordinates from cmd buf registers. We wait for
// the cmd buf to be ready before reading registers, ensuring coordinate
// virtualization translation has completed and we get the final physical address.
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_AND_SIZE_STATE(noc_id, noc_a_lower, worker_a)                    \
    {                                                                                                                  \
        while (!noc_cmd_buf_ready(noc_id, read_cmd_buf));                                                              \
        DEBUG_SANITIZE_NOC_READ_TRANSACTION_(                                                                          \
            noc_id,                                                                                                    \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
                ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_MID) << 32) | noc_a_lower,         \
            worker_a,                                                                                                  \
            NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_AT_LEN_BE),                                                 \
            false);                                                                                                    \
    }
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_STATE(noc_id, noc_a_lower, worker_a, l)                          \
    {                                                                                                                  \
        while (!noc_cmd_buf_ready(noc_id, read_cmd_buf));                                                              \
        DEBUG_SANITIZE_NOC_READ_TRANSACTION_(                                                                          \
            noc_id,                                                                                                    \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
                ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_MID) << 32) | noc_a_lower,         \
            worker_a,                                                                                                  \
            l,                                                                                                         \
            false);                                                                                                    \
    }
// For a (non-inline) write the destination NoC coordinate lives in NOC_RET_ADDR; NOC_TARG_ADDR holds the
// local source address and the initiating NIU's own coordinate (the write-ack return target). Reconstruct the
// destination from NOC_RET_ADDR so the sanitizer checks/reports the real target, not the sender's own core.
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_AND_SIZE_STATE(noc_id, noc_a_lower, worker_a)                   \
    {                                                                                                                  \
        while (!noc_cmd_buf_ready(noc_id, write_cmd_buf));                                                             \
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                                                                         \
            noc_id,                                                                                                    \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, write_cmd_buf, NOC_RET_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
                ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, write_cmd_buf, NOC_RET_ADDR_MID) << 32) | noc_a_lower,         \
            worker_a,                                                                                                  \
            NOC_CMD_BUF_READ_REG(noc_id, write_cmd_buf, NOC_AT_LEN_BE),                                                \
            false);                                                                                                    \
    }
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE(noc_id, noc_a_lower, worker_a, l)                         \
    {                                                                                                                  \
        while (!noc_cmd_buf_ready(noc_id, write_cmd_buf));                                                             \
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                                                                         \
            noc_id,                                                                                                    \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, write_cmd_buf, NOC_RET_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
                ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, write_cmd_buf, NOC_RET_ADDR_MID) << 32) | noc_a_lower,         \
            worker_a,                                                                                                  \
            l,                                                                                                         \
            false);                                                                                                    \
    }
// _ON takes the command buffer explicitly.
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE_ON(noc_id, cmd_buf, noc_a_lower, worker_a, l)       \
    {                                                                                                            \
        while (!noc_cmd_buf_ready(noc_id, cmd_buf));                                                             \
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_(                                                                   \
            noc_id,                                                                                              \
            ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_COORDINATE) << NOC_ADDR_COORD_SHIFT) | \
                ((uint64_t)NOC_CMD_BUF_READ_REG(noc_id, cmd_buf, NOC_RET_ADDR_MID) << 32) | noc_a_lower,         \
            worker_a,                                                                                            \
            l,                                                                                                   \
            false);                                                                                              \
    }
#endif  // NOC_ATT_ENABLED
#define DEBUG_INSERT_DELAY(transaction_type) debug_insert_delay(transaction_type)
#define DEBUG_SANITIZE_NO_DRAM_ADDR(noc_id, addr, l) debug_throw_on_dram_addr(noc_id, addr, l)
#if defined(WATCHER_ENABLE_NOC_SANITIZE_LINKED_TRANSACTION)
#define DEBUG_SANITIZE_NO_LINKED_TRANSACTION(noc_id, multicast) \
    debug_sanitize_check_linked_transactions(noc_id, 0, 0, 0, multicast, DEBUG_SANITIZE_NOC_WRITE);
#else
#define DEBUG_SANITIZE_NO_LINKED_TRANSACTION(noc_id, multicast)
#endif
#define DEBUG_SANITIZE_L1_ADDR(addr, l) debug_sanitize_l1_access(addr, l);
#define DEBUG_SANITIZE_ETH(src_addr, dst_addr, l) debug_sanitize_eth(src_addr, dst_addr, l)

// Validate a user-stamped NoC transaction id.
// WH/BH: [0, NOC_MAX_TRANSACTION_ID]. Quasar: [0, USER_TXN_ID_MAX] (DFB owns the upper pool); fast dispatch's own
// kernels (DISPATCH_KERNEL) are runtime too, so they may also take ids from the upper pool, [0, HW_TXN_ID_MAX].
// On failure, l1_addr holds the bad trid and len holds the max allowed.
inline void debug_sanitize_noc_txn_id(uint8_t noc_id, uint32_t trid) {
#if defined(ARCH_QUASAR) && defined(DISPATCH_KERNEL)
    constexpr uint32_t max_trid = HW_TXN_ID_MAX;
#elif defined(ARCH_QUASAR)
    constexpr uint32_t max_trid = USER_TXN_ID_MAX;
#else
    constexpr uint32_t max_trid = NOC_MAX_TRANSACTION_ID;
#endif
    if (trid > max_trid) {
        debug_sanitize_post_addr_and_hang(
            noc_id,
            0,
            trid,
            max_trid,
            DEBUG_SANITIZE_NOC_UNICAST,
            DEBUG_SANITIZE_NOC_WRITE,
            DEBUG_SANITIZE_NOC_TARGET,
            DebugSanitizeNocInvalidTxnId);
    }
}
#define DEBUG_SANITIZE_NOC_TXN_ID(noc_id, trid) debug_sanitize_noc_txn_id(noc_id, trid)

// Delay for debugging purposes
inline void debug_insert_delay(uint8_t transaction_type) {
#if defined(WATCHER_DEBUG_DELAY)
    debug_insert_delays_msg_t tt_l1_ptr* v = GET_MAILBOX_ADDRESS_DEV(watcher.debug_insert_delays);

    bool delay = false;
    switch (transaction_type) {
        case TransactionRead:
            delay = (v[0].read_delay_processor_mask & (1u << internal_::get_hw_thread_idx())) != 0;
            break;
        case TransactionWrite:
            delay = (v[0].write_delay_processor_mask & (1u << internal_::get_hw_thread_idx())) != 0;
            break;
        case TransactionAtomic:
            delay = (v[0].atomic_delay_processor_mask & (1u << internal_::get_hw_thread_idx())) != 0;
            break;
        default: break;
    }
    if (delay) {
        // WATCHER_DEBUG_DELAY is a compile time constant passed with -D
        riscv_wait(WATCHER_DEBUG_DELAY);
        v[0].feedback |= (1 << transaction_type);  // Mark that we have delayed on this transaction type
    }
#endif  // WATCHER_DEBUG_DELAY
}

#else  // !WATCHER_ENABLED

#define DEBUG_SANITIZE_NOC_ADDR(noc_id, a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_MULTI_ADDR(noc_id, a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_TRANSACTION(noc_id, noc_a, worker_a, l, multicast, dir) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION(noc_id, noc_a, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_MULTI_READ_TRANSACTION(noc_id, noc_a, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc_id, noc_a, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_MULTI_WRITE_TRANSACTION(noc_id, noc_a, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_AND_SIZE_STATE(noc_id, noc_a_lower, worker_a) \
    LOG_READ_LEN_FROM_STATE(noc_id)
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_STATE(noc_id, noc_a_lower, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_READ_TRANSACTION_FROM_STATE(noc_id, read_cmd_buf)
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_AND_SIZE_STATE(noc_id, noc_a_lower, worker_a) \
    LOG_WRITE_LEN_FROM_STATE(noc_id)
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE(noc_id, noc_a_lower, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_WITH_ADDR_STATE_ON(noc_id, cmd_buf, noc_a_lower, worker_a, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_FROM_STATE(noc_id, cmd_buf)
#define DEBUG_SANITIZE_NOC_ADDR_FROM_STATE(noc_id, cmd_buf)
#define DEBUG_INSERT_DELAY(transaction_type)
#define DEBUG_SANITIZE_NO_DRAM_ADDR(noc_id, addr, l) LOG_LEN(l)
#define DEBUG_SANITIZE_NO_LINKED_TRANSACTION(noc_id, multicast)

#define DEBUG_SANITIZE_L1_ADDR(addr, l)
#define DEBUG_SANITIZE_ETH(src_addr, dst_addr, l)
#define DEBUG_SANITIZE_NOC_TXN_ID(noc_id, trid)

#endif  // WATCHER_ENABLED

#include "internal/debug/sanitize_multicast_destination.h"
