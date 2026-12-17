// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "mpi_wait.hpp"

#include <algorithm>
#include <numeric>
#include <thread>

#include <fmt/format.h>

#include "tt_run/mpi_rank_control.hpp"

namespace tt::tt_metal::distributed::multihost {

void mpi_check(int error_code, const char* call_text) {
    if (error_code != MPI_SUCCESS) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        throw MPIDistributedException(Rank{rank}, error_code, std::string(call_text) + " failed");
    }
}

bool was_mpi_finalized() noexcept {
    int flag = 0;
    MPI_Finalized(&flag);  // safe at any time, even before MPI_Init
    return flag != 0;
}

bool peer_failed_error(int rc) {
    int error_class = MPI_SUCCESS;
    MPI_Error_class(rc, &error_class);
#if OMPI_HAS_ULFM
    return error_class == MPIX_ERR_PROC_FAILED || error_class == MPIX_ERR_PROC_FAILED_PENDING ||
           error_class == MPIX_ERR_REVOKED;
#else
    return false;
#endif
}

namespace {

using Peer = DistributedException::Peer;

// The ranks MPI knows have failed on `comm`, in the comm's numbering (what peers() carries) and, for the message,
// as a list of world ranks. Querying for diagnostics leaves the communicator untouched.
std::vector<Peer> mpi_failed_peers(MPI_Comm comm, std::string& world_ranks) {
    std::vector<Peer> out;
#if OMPI_HAS_ULFM
    MPI_Group failed = MPI_GROUP_NULL;
    if (MPIX_Comm_get_failed(comm, &failed) != MPI_SUCCESS) {
        return out;
    }
    int n = 0;
    MPI_Group_size(failed, &n);
    if (n > 0) {
        MPI_Group world = MPI_GROUP_NULL, group = MPI_GROUP_NULL;
        MPI_Comm_group(MPI_COMM_WORLD, &world);
        MPI_Comm_group(comm, &group);
        std::vector<int> index(n), in_world(n, MPI_UNDEFINED), in_comm(n, MPI_UNDEFINED);
        std::iota(index.begin(), index.end(), 0);
        MPI_Group_translate_ranks(failed, n, index.data(), world, in_world.data());
        MPI_Group_translate_ranks(failed, n, index.data(), group, in_comm.data());
        for (int i = 0; i < n; ++i) {
            out.push_back(Peer{Rank{in_comm[i]}, -1, 0, "reported by MPI"});
            world_ranks += (i ? ", " : "") + (in_world[i] < 0 ? std::string("?") : std::to_string(in_world[i]));
        }
        MPI_Group_free(&world);
        MPI_Group_free(&group);
    }
    MPI_Group_free(&failed);
#else
    (void)comm;
    (void)world_ranks;
#endif
    return out;
}

// After an interruption, peers are already stopping or gone; give MPI bounded time to release its buffer.
bool completed_after_interrupt(MPI_Request& request, bool wait_for_peers) {
    const auto until = std::chrono::steady_clock::now() + buffer_release_timeout;
    do {
        int done = 0;
        const int rc = MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (request == MPI_REQUEST_NULL || (rc == MPI_SUCCESS && done)) {
            return true;
        }
        if (!wait_for_peers || rc != MPI_SUCCESS) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < until);
    return false;
}

// Returning to the caller can release its storage. Complete the request first, or exit with the buffer intact.
// After this rank's own timeout the peers are told to stop, so a collective can be revoked and drained.
void give_back(MPI_Request& request, Kind kind, MPI_Comm comm, const char* what, bool timed_out) {
    if (request == MPI_REQUEST_NULL) {
        return;
    }
    if (kind == Kind::PointToPoint) {
        if (MPI_Cancel(&request) == MPI_SUCCESS && completed_after_interrupt(request, timed_out)) {
            return;
        }
        rank_control::stop_job("unable to complete interrupted MPI point-to-point request");
    } else if (kind == Kind::Collective) {
#if OMPI_HAS_ULFM
        if (timed_out && MPIX_Comm_revoke(comm) == MPI_SUCCESS && completed_after_interrupt(request, true)) {
            return;
        }
#else
        (void)comm;
#endif
        rank_control::stop_job(std::string("cannot unwind pending MPI collective: ") + what);
    } else {
        return;
    }
    rank_process::exit_rank_immediately();
}

}  // namespace

InterruptibleWait::InterruptibleWait(
    MPI_Comm comm, const char* what, OperationTimeout timeout, Kind kind, MPI_Group members) :
    comm_(comm), what_(what), kind_(kind), members_(members), events_before_(rank_control::peer_exits().size()) {
    if (timeout) {
        deadline_ = start_ + std::chrono::duration_cast<Clock::duration>(*timeout);
    }
}

bool InterruptibleWait::step(MPI_Request* request, int rc, bool done, const char* call) {
    if (rc != MPI_SUCCESS) {
        if (!peer_failed_error(rc)) {
            mpi_check(rc, call);
        }
        failed_call_ = call;
        // MPI saw the failure first. A wrapper's report, with the peer's exit status, may follow within 2 s.
        if (!mpi_failed_at_) {
            mpi_failed_at_ = Clock::now();
            if (!job_stop::in_rank_wrapper()) {
                *mpi_failed_at_ -= wrapper_report_timeout;  // nobody will report: do not wait
            }
        }
    } else if (done) {
        if (rank_control::stop_requested()) {
            leave(request, Stopped{});
        }
        return true;
    }
    check(request);
    return false;
}

void InterruptibleWait::check(MPI_Request* request) {
    if (rank_control::stop_requested()) {
        leave(request, Stopped{});
    }
    const auto events = rank_control::peer_exits();
    for (; seen_ < events.size(); ++seen_) {
        const auto& event = events[seen_];  // the wrapper names world ranks; peers() carries this context's
        const auto member = member_rank(event.rank);
        if (!member) {
            continue;
        }
        const Peer peer{Rank{*member}, event.exit_code, event.signal, event.reason};
        // A finalizing member can still complete a call it already posted, so a running call gets 2 s; a
        // call that began after it left can never complete.
        if (event.exit_code != 0 || event.signal != 0 || seen_ < events_before_) {
            leave(request, PeersGone{{peer}, event.describe()});
        }
        if (finalizing_.empty()) {
            finalizing_why_ = event.describe();
        }
        finalizing_.push_back(peer);
        deadline_ = std::min(deadline_, Clock::now() + wrapper_report_timeout);
    }
    const auto now = Clock::now();
    if (mpi_failed_at_ && now - *mpi_failed_at_ >= wrapper_report_timeout) {
        // The peer's wrapper may be gone with it, so nobody else will stop the job: uncaught, this fails the rank.
        std::string world_ranks;
        auto peers = mpi_failed_peers(comm_, world_ranks);
        const std::string who = peers.empty() ? "" : ": world rank(s) " + world_ranks + " gone";
        leave(
            request,
            PeersGone{
                std::move(peers),
                fmt::format(
                    "{} failed{} and no stop reached this rank within {} s",
                    failed_call_,
                    who,
                    wrapper_report_timeout.count())});
    }
    if (now >= deadline_) {
        if (!finalizing_.empty()) {
            leave(request, PeersGone{finalizing_, finalizing_why_});
        }
        const auto timeout = std::chrono::duration<double>(deadline_ - start_).count();
        const std::string reason =
            fmt::format("{} did not complete within {} s (a peer is wedged or gone)", what_, timeout);
        rank_control::fail(1, reason);
        rank_control::stop_job(reason);
        leave(request, Stopped{1, reason}, /*timed_out=*/true);
    }
}

bool InterruptibleWait::test_once(MPI_Request& request, MPI_Status* status) {
    int done = 0;
    const int rc = mpi_failed_at_ ? MPI_SUCCESS : MPI_Test(&request, &done, status);
    return step(&request, rc, done != 0, "MPI_Test");
}

void InterruptibleWait::wait_for(MPI_Request& request, MPI_Status* status) {
    while (!test_once(request, status)) {
        pause();
    }
}

bool InterruptibleWait::test_all(std::vector<MPI_Request>& requests) {
    bool all_done = !mpi_failed_at_;
    int rc = MPI_SUCCESS;
    for (auto& request : requests) {
        if (mpi_failed_at_ || request == MPI_REQUEST_NULL) {
            continue;
        }
        int done = 0;
        rc = MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (rc != MPI_SUCCESS) {
            all_done = false;
            break;
        }
        all_done = all_done && done != 0;
    }
    return step(nullptr, rc, all_done, "MPI_Test");
}

void InterruptibleWait::posted(int rc, const char* call) {
    if (rc == MPI_SUCCESS) {
        return;
    }
    MPI_Request none = MPI_REQUEST_NULL;
    for (;; pause()) {
        step(&none, rc, false, call);  // leaves by throwing once the report, the stop or the deadline comes
    }
}

void InterruptibleWait::restart(const char* what, OperationTimeout timeout) {
    what_ = what;
    start_ = Clock::now();
    deadline_ = timeout ? start_ + std::chrono::duration_cast<Clock::duration>(*timeout) : Clock::time_point::max();
    delay_ = std::chrono::microseconds{20};
}

void InterruptibleWait::pause() {
    using namespace std::chrono_literals;
    if (Clock::now() - start_ < 200us) {
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(delay_);
        delay_ = std::min(delay_ * 2, std::chrono::microseconds{1000});
    }
}

// The world rank's number among the members the call concerns, or nothing if it is not one of them.
std::optional<int> InterruptibleWait::member_rank(int world_rank) const {
    MPI_Group world = MPI_GROUP_NULL, group = members_;
    MPI_CHECK(MPI_Comm_group(MPI_COMM_WORLD, &world));
    if (group == MPI_GROUP_NULL) {
        MPI_CHECK(MPI_Comm_group(comm_, &group));
    }
    int local = MPI_UNDEFINED;
    MPI_CHECK(MPI_Group_translate_ranks(world, 1, &world_rank, group, &local));
    MPI_Group_free(&world);
    if (members_ == MPI_GROUP_NULL) {
        MPI_Group_free(&group);
    }
    if (local == MPI_UNDEFINED) {
        return std::nullopt;
    }
    return local;
}

Rank InterruptibleWait::my_rank() const {
    int rank = 0;
    MPI_Comm_rank(comm_, &rank);
    return Rank{rank};
}

void InterruptibleWait::leave(MPI_Request* request, PeersGone gone) {
    if (request) {
        give_back(*request, kind_, comm_, what_, /*timed_out=*/false);
    }
    const auto rank = my_rank();
    throw MPIDistributedException(
        rank,
        std::move(gone.peers),
        "[MPIContext] rank " + std::to_string(*rank) + ": " + what_ + " abandoned, " + gone.why);
}

void InterruptibleWait::leave(MPI_Request* request, Stopped stopped, bool timed_out) {
    if (request) {
        give_back(*request, kind_, comm_, what_, timed_out);
    }
    rank_control::claim_stop();
    // A plain stop carries the signal's code (143, or 130 for a Ctrl-C at an unwrapped process).
    const int code = stopped.why.empty() ? job_stop::teardown_outcome().code : stopped.code;
    throw MPIDistributedException(
        my_rank(),
        "[MPIContext] " + (stopped.why.empty() ? std::string(what_) + " abandoned, the job is stopping" : stopped.why),
        code);
}

}  // namespace tt::tt_metal::distributed::multihost
