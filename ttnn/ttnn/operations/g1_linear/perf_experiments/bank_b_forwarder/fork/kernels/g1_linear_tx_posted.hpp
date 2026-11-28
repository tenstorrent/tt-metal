// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// R1b rotating A stream: the injector's round send with a POSTED payload (perf tournament, perf_experiments/
// a_round_latency).
//
// RAW justification (bypasses dataflow_kernel_lib SenderPipe::send(), mcast_pipe.inl): send() always issues the payload
// as NON-POSTED multicast packets, so every 16 KB packet collects 109 write acks at the injector. Measured in isolation
// (BH 11x10 rectangle, 256 KB, 16 KB linked packets): non-posted 4.83 us (54 GB/s), posted 3.84 us (68 GB/s). Whole op:
// Qwen3.8 M = 128 down (A in L1) 36.1 -> 33.9 us, qkvg (A in DRAM) 41.7 -> 39.5, M = 256 gate_up 87.1 -> 83.9, the
// rest flat. The helper has no posted-payload option (helper follow-up: SenderPipe::send<Posted>()). The protocol is
// the pipe's own, from the same bindings: wait the consumer-ready counter (the receivers' acks) and reset it; the
// payload as linked posted multicast packets; the data-ready flag exactly as the pipe's Flag signal_ready_ (own cell
// VALID, non-posted unlinked set_multicast on the same VC: it closes the linked chain and lands after the payload);
// the source fence (every write request, posted or not, has left L1); own cell INVALID.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

namespace gm_tx {

template <typename T>
struct TxTraits;

template <
    uint8_t NOC_ID,
    typename DR,
    bool PH,
    typename CR,
    dataflow_kernel_lib::DataReadySignal S,
    bool ROT,
    dataflow_kernel_lib::SenderMcastMode M,
    uint32_t MR>
struct TxTraits<dataflow_kernel_lib::detail::SenderPipeImpl<NOC_ID, DR, PH, CR, S, ROT, M, MR>> {
    using DataReady = DR;
    using ConsumerReady = CR;
    static constexpr bool pre_handshake = PH;
    static constexpr bool rotating = ROT;
    static constexpr dataflow_kernel_lib::DataReadySignal signal = S;
    static constexpr uint32_t max_rects = MR;
};

#ifdef GM_TX_POSTED
// GM_TX_ACKS / GM_TX_DESTS: the receivers' ack count and the multicast destinations (the rectangle minus the sender);
// GM_TX_SX..EY: the rectangle in this NoC's routing order (host: _attach_act_stream).
template <typename MC>
class PostedSender {
    using T = TxTraits<typename MC::SenderPipeType>;
    static_assert(T::pre_handshake && T::rotating && T::signal == dataflow_kernel_lib::DataReadySignal::Flag);
    static_assert(T::max_rects == 1, "one rectangle (the bank-local split)");

public:
    FORCE_INLINE PostedSender() :
        data_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()),
        consumer_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) {}

    FORCE_INLINE void send(uint32_t slot, uint32_t bytes) {
        consumer_ready_.wait(GM_TX_ACKS);
        consumer_ready_.set(0);
        for (uint32_t off = 0; off < bytes; off += NOC_MAX_BURST_SIZE) {
            const uint32_t len = (bytes - off) < NOC_MAX_BURST_SIZE ? (bytes - off) : NOC_MAX_BURST_SIZE;
            const uint64_t d = get_noc_multicast_addr(GM_TX_SX, GM_TX_SY, GM_TX_EX, GM_TX_EY, slot + off);
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
            ncrisc_noc_fast_write<DM_DEDICATED_NOC>(
                noc_index,
                write_cmd_buf,
                slot + off,
                d,
                len,
                NOC_MULTICAST_WRITE_VC,
                /*mcast=*/true,
                /*linked=*/true,
                GM_TX_DESTS,
                /*multicast_path_reserve=*/true,
                /*posted=*/true);
        }
        const uint32_t dr = get_semaphore(dataflow_kernel_lib::McastSemaphoreBinding(typename T::DataReady{}).id);
        data_ready_.set(VALID);
        noc_semaphore_set_multicast(
            dr, get_noc_multicast_addr(GM_TX_SX, GM_TX_SY, GM_TX_EX, GM_TX_EY, dr), GM_TX_DESTS, false);
        while (!ncrisc_noc_nonposted_writes_sent(noc_index));
        while (!ncrisc_noc_posted_writes_sent(noc_index));
        data_ready_.set(INVALID);
    }

private:
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()) data_ready_;
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) consumer_ready_;
};
#endif

}  // namespace gm_tx
