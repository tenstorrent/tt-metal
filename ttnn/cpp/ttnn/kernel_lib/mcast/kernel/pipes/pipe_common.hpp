// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/kernel_lib/mcast/mcast_protocol.hpp"
#include "api/dataflow/noc.h"

namespace dataflow_kernel_lib {

// Guard protects source L1 before returning. CallerManaged lets the caller provide that
// protection; modes may still need completion barriers for data-before-ready ordering.
enum class SourceL1Guard { Guard, CallerManaged };

// Call between this RISC's stores to L1 and a NoC command that reads them (or signals that they are ready), passing
// the last stored word as loaded back: the NoC can read L1 before earlier stores reach it, and a fence does not wait
// for that. The load completes after every earlier L1 store of this RISC; consuming its value holds the next
// instruction until it returns (Blackhole MemoryOrdering.md, "Instructing the NoC").
FORCE_INLINE void value_landed(uint32_t loaded) { asm volatile("mv %0, %0" : "+r"(loaded)::"memory"); }
// value_landed() for the last store to `last_store_l1`.
FORCE_INLINE void l1_stores_landed(uint32_t last_store_l1) {
    value_landed(*reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(last_store_l1));
}

namespace detail {

// Returns once the NoC has read the L1 source of every untagged (trid 0) write this core issued,
// so the source can be reused. On Wormhole the NIU has been seen reading a source after
// NIU_MST_WRITE_REQS_OUTGOING_ID drops (see #63951), so wait for write acks there.
// Dynamic NoC mode has no per-trid flush (#31405); flushing every write also covers trid 0.
template <typename NocT>
FORCE_INLINE void wait_write_sources_read(NocT& noc) {
#ifdef ARCH_WORMHOLE
    noc.async_write_barrier();
#else
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        noc.async_writes_flushed();
    } else {
        noc.template async_writes_flushed<NocOptions::TXN_ID>({.trid = 0});
    }
#endif
}

}  // namespace detail

}  // namespace dataflow_kernel_lib
