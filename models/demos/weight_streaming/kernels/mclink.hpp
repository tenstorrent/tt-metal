// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// BH-85 (Wormhole and Blackhole NoC erratum): a path-reserving multicast tree must not start while another tree
// through the same routers is in flight - the same sender's previous tree included; posted or not makes no difference.
// A reservation refused a few hops into the tree can make an upstream router drop a flit it never forwarded, and the
// NoC hangs (the sender stuck in noc_cmd_buf_ready). noc_async_write_multicast* splits a transfer into unlinked 8 KB
// trees, so a sender of back-to-back multicasts violates it on every transfer.
//
// The pattern here (WS_MCLINK, on unless the host passes WS_MCLINK=0): each transfer is one linked chain - its data
// linked, its flag closing the chain, one path reservation - and a chain starts only once the previous chain's
// acknowledgements are in. McastGate records, when a chain has been issued, the write-acknowledgement count that chain
// brings this RISC's NIU to, and ready() compares against exactly that (not every write of the RISC: other traffic in
// flight does not hold the next chain back).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

struct McastGate {
    uint32_t target = 0;
    bool armed = false;
    // the previous chain acknowledged (always true without WS_MCLINK)
    bool ready(uint32_t noc) const {
#ifdef WS_MCLINK
        return !armed || static_cast<int32_t>(NOC_STATUS_READ_REG(noc, NIU_MST_WR_ACK_RECEIVED) - target) >= 0;
#else
        return true;
#endif
    }
    void wait(uint32_t noc) const {
        while (!ready(noc)) {
        }
    }
    // a chain just issued (non-posted): its acknowledgements are counted in noc_nonposted_writes_acked already
    void issued(uint32_t noc) {
        target = noc_nonposted_writes_acked[noc];
        armed = true;
    }
};

#ifdef WS_MCLINK
constexpr bool WS_MC_LINKED = true;
#else
constexpr bool WS_MC_LINKED = false;
#endif
