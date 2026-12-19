// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Link transport for the fabric router. All sends and credit updates to the peer router go through
// SenderLinkTransport / ReceiverLinkTransport instead of the eth txq APIs directly, so other transports
// (e.g. a host bridge) can be swapped in at compile time without touching the router logic.
//
// Interface:
//   is_busy()                        - transport can't accept a new command yet
//   send_packet(src, dest, bytes)    - send bytes to the remote address. Requires !is_busy()
//   send_with_context_switch(...)    - context switches while the TX queue is busy. Returns false without
//                                      sending if `abort` fires during that wait. Otherwise queues the send
//                                      and returns true. Addresses and byte count must be 16-byte aligned.
//   remote_update_ptr_val<id>(val)   - increment remote stream reg. Requires !is_busy()
//   remote_update_ptr_val(id, val)   - same, runtime stream id

#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_erisc_router_ct_args.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_stream_regs.hpp"

#include "api/alignment.h"
#include "internal/ethernet/tunneling.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_context_switch.hpp"

#include <cstdint>

struct NeverAbort {
    constexpr bool operator()() const { return false; }
};

// Ethernet txq transport
template <uint32_t TXQ_ID>
struct EthTxqLinkTransport {
    static constexpr uint32_t txq_id = TXQ_ID;

    static FORCE_INLINE bool is_busy() { return internal_::eth_txq_is_busy(TXQ_ID); }

    // Assumes !is_busy() -- PLEASE CHECK BEFORE CALLING
    static FORCE_INLINE void send_packet(uint32_t src_addr, uint32_t dest_addr, uint32_t num_bytes) {
        uint32_t aligned_bytes = align_power_of_2(num_bytes, ETH_WORD_SIZE_BYTES);  // txq drops a partial last word
        internal_::eth_send_packet_bytes_unsafe(TXQ_ID, src_addr, dest_addr, aligned_bytes);
    }

    template <typename Abort = NeverAbort>
    static FORCE_INLINE bool send_with_context_switch(
        uint32_t src_addr, uint32_t dest_addr, uint32_t num_bytes, Abort abort = {}) {
        // eth_send_packet<true>'s wait, on the one copy of the context switch
        while (internal_::eth_txq_is_busy(TXQ_ID)) {
            if (abort()) {
                return false;
            }
            fabric_run_routing();
        }
        internal_::eth_send_packet_without_txq_busy_check(TXQ_ID, src_addr >> 4, dest_addr >> 4, num_bytes >> 4);
        return true;
    }

    // Assumes !is_busy()
    template <uint32_t stream_id>
    static FORCE_INLINE void remote_update_ptr_val(int32_t val) {
        ::remote_update_ptr_val<stream_id, TXQ_ID>(val);
    }

    // Assumes !is_busy()
    static FORCE_INLINE void remote_update_ptr_val(uint32_t stream_id, int32_t val) {
        ::remote_update_ptr_val<TXQ_ID>(stream_id, val);
    }
};

// Transport selection. Sender side carries packets + packets-sent updates, receiver side carries acks + completions.
using SenderLinkTransport = EthTxqLinkTransport<sender_txq_id>;
using ReceiverLinkTransport = EthTxqLinkTransport<receiver_txq_id>;
