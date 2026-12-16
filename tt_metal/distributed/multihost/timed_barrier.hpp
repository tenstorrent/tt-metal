// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <string>
#include <vector>

#include "api/tt-metalium/mesh/multihost/distributed_context.hpp"

namespace tt::tt_metal::distributed::multihost {

// A barrier with a deadline that names the ranks that never arrived.
//
// Transport-independent: it uses only the context's nonblocking point-to-point calls and Request::test(), so a
// backend's own interruptions (a job stop, a peer exit) surface through test() as they do in any of its waits.
// `channel` must be reserved for timed barriers (a communicator of its own), so these messages can never match
// application traffic.
//
//     gather                               verdict
//     rank 1 --arrived-->\                 /--> proceed | missing {..} --> rank 1
//     rank 2 --arrived---+--> rank 0 -----+--> proceed | missing {..} --> rank 2
//     rank N --arrived-->/   (until all   \--> proceed | missing {..} --> rank N
//                           arrive, or the deadline)
//
// Rank 0 collects one arrival per rank until `timeout` passes, then tells every rank that arrived its verdict:
// proceed, or the ranks still missing. The ranks that arrived therefore get the same `missing` list (ascending, in
// the channel's numbering), and nothing of this call is left pending on the channel, so they can go on together
// without the missing ranks; the backend turns the list into its exception. A rank that receives no verdict within
// twice the timeout reports rank 0 as the missing rank, with a `note` saying so: either rank 0 never arrived, or it
// arrived more than a timeout after this rank did.
//
// `sequence` must advance identically on every rank. It keys the messages of one barrier, so a message from a
// rank that arrives after the verdict cannot be taken for the next barrier's.
struct TimedBarrierOutcome {
    std::vector<Rank> missing;
    std::string note;
};
TimedBarrierOutcome timed_barrier(
    const DistributedContext& channel, std::chrono::duration<double> timeout, unsigned sequence);

}  // namespace tt::tt_metal::distributed::multihost
