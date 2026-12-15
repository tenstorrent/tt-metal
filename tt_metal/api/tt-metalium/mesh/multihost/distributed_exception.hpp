// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cerrno>
#include <exception>
#include <string>
#include <utility>
#include <vector>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::distributed::multihost {

using Rank = ttsl::StrongType<int, struct RankTag>;

class DistributedException : public std::exception {
public:
    virtual Rank rank() const noexcept = 0;
    virtual int error_code() const noexcept = 0;
    virtual const std::string& message() const noexcept = 0;
    virtual const std::string& error_string() const noexcept = 0;

    const char* what() const noexcept override { return message().c_str(); }
    ~DistributedException() override = default;
};

/// Thrown by a context wait when another rank exited and the job goes on (tt-run-rank --on-peer-exit notify).
class PeerExitError : public DistributedException {
public:
    PeerExitError(Rank rank, int peer_rank, int peer_code, std::string msg) :
        rank_(rank), peer_rank_(peer_rank), peer_code_(peer_code), message_(std::move(msg)) {}
    Rank rank() const noexcept override { return rank_; }
    int error_code() const noexcept override { return peer_code_; }
    const std::string& message() const noexcept override { return message_; }
    const std::string& error_string() const noexcept override { return message_; }
    int peer_rank() const noexcept { return peer_rank_; }

private:
    Rank rank_;
    int peer_rank_;
    int peer_code_;
    std::string message_;
};

/// Thrown by a timed barrier when its deadline passed with some ranks still absent. Every rank that did arrive
/// throws this with the same `missing_ranks()`, numbered as in the barrier's context, and the barrier leaves
/// nothing pending on that context: the survivors can go on together, for example on a `create_sub_context()`
/// without the missing ranks. The job is not stopped unless the exception is left uncaught.
class BarrierTimeoutError : public DistributedException {
public:
    BarrierTimeoutError(Rank rank, std::vector<Rank> missing_ranks, std::string msg) :
        rank_(rank), missing_ranks_(std::move(missing_ranks)), message_(std::move(msg)) {}
    Rank rank() const noexcept override { return rank_; }
    int error_code() const noexcept override { return ETIMEDOUT; }
    const std::string& message() const noexcept override { return message_; }
    const std::string& error_string() const noexcept override { return message_; }
    /// The ranks that had not arrived at the deadline, in ascending order.
    const std::vector<Rank>& missing_ranks() const noexcept { return missing_ranks_; }

private:
    Rank rank_;
    std::vector<Rank> missing_ranks_;
    std::string message_;
};

}  // namespace tt::tt_metal::distributed::multihost
