// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// a_round_latency: the R1b rotating injector's round send (wait acks, multicast the 256 KB A K-block + data-ready
// flag), with the payload optionally POSTED and optionally SPLIT across both NoCs.
//
// RAW justification (bypasses dataflow_kernel_lib SenderPipe::send(), mcast_pipe.inl): send() always issues the
// payload as NON-POSTED multicast packets on the sender kernel's own NoC. Measured in isolation (perf_experiments/
// a_round_latency/bench/test_mcast_bw.py, BH 11x10, 256 KB, 16 KB linked packets): non-posted 4.83 us (54 GB/s),
// posted 3.84 us, posted and split packet-by-packet across NoC1 + NoC0 from the same BRISC 2.24 us. The helper has
// no posted-payload option and no second-NoC path. The protocol is the pipe's own: the same consumer-ready counter
// (acks), the same data-ready flag semaphore, set VALID locally then multicast (non-posted, unlinked, closing the
// linked payload chain on NoC1, same VC: it lands after the payload), source-read fence, INVALID. The NoC0 share
// rides command buffer 2 (BRISC_WR_REG_CMD_BUF) of NoC0 as POSTED writes, closed by its own posted flag
// (GM_ARL_SEM, same VC, after the NoC0 packets): posted writes touch only NIU_MST_POSTED_WR_REQ_SENT, which the
// R1b reader (NCRISC, NoC0: reads + non-posted tail writes on command buffers 0 / 1) never uses, and command
// buffer 2 of NoC0 is idle under R1b (the reader has no multicast channel there).
// Helper follow-up: SenderPipe::send<Posted>() and a dual-NoC payload split (with a second data-ready cell).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

#ifndef GM_ARL_MODE
#define GM_ARL_MODE 0
#endif
#ifndef GM_ARL_SEM
#define GM_ARL_SEM 0  // only the split modes (2, 3) allocate and use it
#define GM_ARL_SRC 0
#endif

namespace arl {

// 1 = posted NoC1 only; 2 = posted NoC1 + posted NoC0 split; 3 = non-posted NoC1 + posted NoC0 split;
// 4 = raw replica of the helper (non-posted NoC1, no split: the control).
constexpr bool active = GM_ARL_MODE != 0;
constexpr bool posted1 = GM_ARL_MODE == 1 || GM_ARL_MODE == 2;
constexpr bool split = GM_ARL_MODE == 2 || GM_ARL_MODE == 3;

template <typename T>
struct SxTraits;

template <
    uint8_t NOC_ID,
    typename DR,
    bool PH,
    typename CR,
    dataflow_kernel_lib::DataReadySignal S,
    bool ROT,
    dataflow_kernel_lib::SenderMcastMode M,
    uint32_t MR>
struct SxTraits<dataflow_kernel_lib::detail::SenderPipeImpl<NOC_ID, DR, PH, CR, S, ROT, M, MR>> {
    using DataReady = DR;
    using ConsumerReady = CR;
    static constexpr bool pre_handshake = PH;
    static constexpr bool rotating = ROT;
    static constexpr dataflow_kernel_lib::DataReadySignal signal = S;
    static constexpr uint32_t noc = NOC_ID;
};

#if GM_ARL_MODE != 0
template <typename MC>
class Sender {
    using T = SxTraits<typename MC::SenderPipeType>;
    static_assert(T::pre_handshake && T::rotating && T::signal == dataflow_kernel_lib::DataReadySignal::Flag);
    static_assert(T::noc == 1, "the NoC1 / NoC0 roles assume the writer's NoC1");

public:
    FORCE_INLINE Sender() :
        data_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()),
        consumer_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) {}

    FORCE_INLINE void send(uint32_t slot, uint32_t bytes) {
        constexpr uint32_t dests = GM_ARL_DESTS;
        consumer_ready_.wait(GM_ARL_ACKS);
        consumer_ready_.set(0);
        constexpr uint32_t npk_nom = 16;  // NoC0 share: GM_ARL_N0 of every 16 packets
        uint32_t i = 0, n0 = 0;
        [[maybe_unused]] const uint32_t base0 = split ? NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT) : 0;
        for (uint32_t off = 0; off < bytes; off += NOC_MAX_BURST_SIZE, ++i) {
            const uint32_t len = (bytes - off) < NOC_MAX_BURST_SIZE ? (bytes - off) : NOC_MAX_BURST_SIZE;
            const uint32_t l1 = slot + off;
            bool on0 = false;
            if constexpr (split) {
                const uint32_t p = i % npk_nom;
                on0 = ((p + 1) * GM_ARL_N0) / npk_nom != (p * GM_ARL_N0) / npk_nom;
            }
            if (on0) {
                const uint64_t d = get_noc_multicast_addr(GM_ARL_R0SX, GM_ARL_R0SY, GM_ARL_R0EX, GM_ARL_R0EY, l1, 0);
                while (!noc_cmd_buf_ready(0, BRISC_WR_REG_CMD_BUF));
                // update_counter = false: BRISC's NoC0 software counters are not initialized by its firmware
                // (noc_local_state_init(noc_index) only); completion is counted off the hardware register below.
                ncrisc_noc_fast_write<DM_DEDICATED_NOC, false, false>(
                    0, BRISC_WR_REG_CMD_BUF, l1, d, len, NOC_MULTICAST_WRITE_VC, true, true, dests, true, true);
                ++n0;
            } else {
                const uint64_t d = get_noc_multicast_addr(GM_ARL_R1SX, GM_ARL_R1SY, GM_ARL_R1EX, GM_ARL_R1EY, l1, 1);
                while (!noc_cmd_buf_ready(1, write_cmd_buf));
                ncrisc_noc_fast_write<DM_DEDICATED_NOC>(
                    1, write_cmd_buf, l1, d, len, NOC_MULTICAST_WRITE_VC, true, true, dests, true, posted1);
            }
        }
        // NoC1 flag: exactly the pipe's signal_ready_ (Flag): own cell VALID, non-posted unlinked set_multicast.
        const uint32_t dr = get_semaphore(dataflow_kernel_lib::McastSemaphoreBinding(typename T::DataReady{}).id);
        data_ready_.set(VALID);
        noc_semaphore_set_multicast(
            dr, get_noc_multicast_addr(GM_ARL_R1SX, GM_ARL_R1SY, GM_ARL_R1EX, GM_ARL_R1EY, dr, 1), dests, false, 1);
        if constexpr (split) {
            // The NoC0 flag's source is a constant VALID cell (GM_ARL_SRC, never written), so the sender's own
            // GM_ARL_SEM cell stays INVALID and there is no source-reset race; same VC, after the NoC0 packets.
            const uint32_t f2 = get_semaphore(GM_ARL_SEM);
            const uint64_t d = get_noc_multicast_addr(GM_ARL_R0SX, GM_ARL_R0SY, GM_ARL_R0EX, GM_ARL_R0EY, f2, 0);
            while (!noc_cmd_buf_ready(0, BRISC_WR_REG_CMD_BUF));
            ncrisc_noc_fast_write<DM_DEDICATED_NOC, false, false>(
                0,
                BRISC_WR_REG_CMD_BUF,
                get_semaphore(GM_ARL_SRC),
                d,
                4,
                NOC_MULTICAST_WRITE_VC,
                true,
                false,
                dests,
                true,
                true);
            ++n0;
        }
        // Source fence (the slot and the flag cells may be rewritten after this returns).
        while (!ncrisc_noc_nonposted_writes_sent(1));
        if constexpr (posted1) {
            while (!ncrisc_noc_posted_writes_sent(1));
        }
        if constexpr (split) {
            // the slot is next rewritten rounds later; count this send's posted NoC0 requests off the NIU
            while (NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT) - base0 < n0);
        }
        data_ready_.set(INVALID);
    }

private:
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()) data_ready_;
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) consumer_ready_;
};
#endif

}  // namespace arl
