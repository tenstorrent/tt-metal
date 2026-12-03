// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The sizes of the fabric router's fixed stream-register tables and packed words, shared by the builder
// (fabric_stream_assignment.cpp, the connection writer adapter), the router kernel (fabric_erisc_router_ct_args.hpp)
// and the fabric manifest. The builder emits a table's named args for every index below its size, and the kernel reads
// them by the same size.

#include <cstdint>

#include "hostdevcommon/fabric_common.h"

namespace tt::tt_fabric {

// An Ethernet core's NoC overlay stream registers (ETH_NOC_NUM_STREAMS in noc_overlay_parameters.h, which is
// architecture-private): 32 on Wormhole, Blackhole and Quasar. Tensix cores have 64.
constexpr uint32_t num_eth_stream_registers = 32;
static_assert(k_unused_stream_id >= num_eth_stream_registers, "k_unused_stream_id must be outside the register range");

// # of unique TO_RECEIVER_<c>_PKTS_SENT_ID names: one per receiver channel position.
constexpr uint32_t num_receiver_pkts_sent_names = 3;
// # of unique TO_SENDER_<p>_PKTS_ACKED_ID names, by the link peer's sender position: VC0's senders (VC1 and VC2 never
// have first-level acks).
constexpr uint32_t num_pkts_acked_names = 5;
// # of unique TO_SENDER_<p>_PKTS_COMPLETED_ID names, by the link peer's sender position: positions 0..8. Position 9 is
// VC2's worker-type sender, with no router completion; positions 10..12 are a forwarding VC2's senders, which use
// counters.
constexpr uint32_t num_pkts_completed_names = 9;
// # of unique VC<v>_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_<e>_STREAM_ID names: one per direction a downstream router can be
// in, named from 1.
constexpr uint32_t num_downstream_free_slots_names_per_vc = 4;

// DOWNSTREAM_VC<v>_SENDER_POSITIONS: for each downstream entry, the fabric position of the sender channel there that
// takes this router's traffic, in a field of this many bits, entry 0 lowest.
constexpr uint32_t downstream_sender_position_bits = 4;
static_assert(
    num_downstream_free_slots_names_per_vc * downstream_sender_position_bits <= 32,
    "a VC's downstream sender positions must fit in one word");

}  // namespace tt::tt_fabric
