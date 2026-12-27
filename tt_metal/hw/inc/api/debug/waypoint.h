// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

//
// debug/waypoint.h
//
// This file implements a method to log "waypoints" in device code
// Each riscv processor has a 4 byte debug status mailbox in L1
// Use the macro WATCHER_WAYPOINT(...) to log up to 4 characters in the mailbox
// The host watcher thread prints these periodically
// All functionality gated behind defined WATCHER_ENABLED
//
#pragma once

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_WAYPOINT) && !defined(FORCE_WATCHER_OFF)

#include "hostdev/dev_msgs.h"
#include "internal/hw_thread.h"
#include <cstddef>
#include <type_traits>
#include <utility>

template <size_t N, size_t... Is>
constexpr uint32_t fold(const char (&s)[N], std::index_sequence<Is...>) {
    static_assert(sizeof...(Is) <= 4, "Up to 4 characters allowed in WATCHER_WAYPOINT");
    return ((static_cast<uint32_t>(s[Is]) << (8 * Is)) | ...);
}

template <size_t N>
constexpr uint32_t helper(const char (&s)[N]) {
    return fold(s, std::make_index_sequence<N - 1>{});
}

template <uint32_t x>
inline void write_debug_waypoint(volatile tt_l1_ptr uint32_t* debug_waypoint) {
    debug_waypoint[internal_::get_hw_thread_idx()] = x;
}

#define WATCHER_WAYPOINT_MAILBOX (volatile tt_l1_ptr uint32_t*)&((*GET_MAILBOX_ADDRESS_DEV(watcher.debug_waypoint)))

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM) && defined(FW_BUILD) && !defined(COMPILE_FOR_DISPATCH_ENGINE)
__attribute__((noinline)) inline void write_debug_waypoint(uint32_t x) {
    (WATCHER_WAYPOINT_MAILBOX)[internal_::get_hw_thread_idx()] = x;
}

#define WAYPOINT(x) write_debug_waypoint(std::integral_constant<uint32_t, helper(x)>::value)
#else
#define WAYPOINT(x) write_debug_waypoint<helper(x)>(WATCHER_WAYPOINT_MAILBOX)
#endif

#else  // !WATCHER_ENABLED

// Avoid empty statements
#define WAYPOINT(x) static_cast<void>(0)

#endif  // WATCHER_ENABLED
