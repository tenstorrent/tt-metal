// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The polling loop behind every blocking MPI call of MPIContext, and the MPI helpers it shares with the context.
// Internal to the MPI backend: MPIContext and MPIRequest include it, nothing else does.

#include <mpi.h>
#include <mpi-ext.h>  // MPIX_ERR_PROC_FAILED, before the ULFM check below

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "mpi_distributed_context.hpp"

// Use MPIX_ERR_PROC_FAILED as a proxy to detect whether OpenMPI was built with ULFM extensions.
#if (defined(OPEN_MPI) && OPEN_MPI && defined(MPIX_ERR_PROC_FAILED))
#define OMPI_HAS_ULFM 1
#else
#define OMPI_HAS_ULFM 0
#endif

namespace tt::tt_metal::distributed::multihost {

// Throws MPIDistributedException with MPI's text for a failed call.
void mpi_check(int error_code, const char* call_text);
#define MPI_CHECK(call) ::tt::tt_metal::distributed::multihost::mpi_check((call), #call)

bool was_mpi_finalized() noexcept;

// `rc` reports a failed peer (ULFM): the call did not fail of its own.
bool peer_failed_error(int rc);

// A peer's wrapper reports its exit within this long of MPI noticing; an interrupted request gets this long to
// hand its buffer back.
constexpr auto wrapper_report_timeout = std::chrono::seconds{2};
constexpr auto buffer_release_timeout = std::chrono::seconds{2};

// How an interrupted request hands its buffer back to the caller. A barrier has no caller-owned buffer and is kept
// for revoke_and_shrink().
enum class Kind { PointToPoint, Collective, Barrier };

// Every blocking call polls in this loop: a request, a probe, or a helper thread running a call MPI has no
// nonblocking form of. The loop leaves in two ways. Peers are gone (MPI reported them, the wrapper reported one, a
// member is finalizing and the call cannot complete, or this rank's own deadline passed with a peer wedged):
// MPIDistributedException with peers() naming them. The job is stopping: the stop is claimed and the exception
// carries no peers. `members` bounds the peer exits that concern the call: a shrink passes MPI_GROUP_EMPTY, since
// it is already handling the failed peers.
class InterruptibleWait {
public:
    using Clock = std::chrono::steady_clock;
    using Peer = DistributedException::Peer;

    InterruptibleWait(
        MPI_Comm comm, const char* what, OperationTimeout timeout, Kind kind, MPI_Group members = MPI_GROUP_NULL);

    // One poll of the request. True when it completed; throws when the wait must end. `rc` is MPI's answer.
    // `request` is what give_back() releases on leaving; a caller that releases its own passes nullptr.
    bool step(MPI_Request* request, int rc, bool done, const char* call);

    // The interruptions alone, before a request is posted or while a helper thread runs.
    void check(MPI_Request* request = nullptr);

    bool test_once(MPI_Request& request, MPI_Status* status = MPI_STATUS_IGNORE);
    void wait_for(MPI_Request& request, MPI_Status* status = MPI_STATUS_IGNORE);

    // One poll of several requests the caller releases itself. True when every one completed.
    bool test_all(std::vector<MPI_Request>& requests);

    // A posting or communicator-creation error has no request to poll: wait for the wrapper's report the same way.
    void posted(int rc, const char* call);

    // A wait on a request that was polled before keeps what the polls observed and starts its clock afresh.
    void restart(const char* what, OperationTimeout timeout);

    // The pause between polls: a short spin for a call that completes at once, then a sleep that grows to a
    // millisecond, so a long wait costs no core.
    void pause();

private:
    struct PeersGone {
        std::vector<Peer> peers;
        std::string why;
    };
    struct Stopped {
        int code = 1;  // only read with a `why` of its own (a timeout); a plain stop takes the signal's code
        std::string why;
    };

    std::optional<int> member_rank(int world_rank) const;
    Rank my_rank() const;
    [[noreturn]] void leave(MPI_Request* request, PeersGone gone);
    [[noreturn]] void leave(MPI_Request* request, Stopped stopped, bool timed_out = false);

    MPI_Comm comm_;
    const char* what_;
    Kind kind_;
    MPI_Group members_;
    std::size_t events_before_;  // peer exits reported before this wait began
    std::size_t seen_ = 0;
    Clock::time_point start_ = Clock::now();
    Clock::time_point deadline_ = Clock::time_point::max();
    std::chrono::microseconds delay_{20};
    std::optional<Clock::time_point> mpi_failed_at_;
    const char* failed_call_ = "MPI_Test";
    std::vector<Peer> finalizing_;
    std::string finalizing_why_;
};

}  // namespace tt::tt_metal::distributed::multihost
