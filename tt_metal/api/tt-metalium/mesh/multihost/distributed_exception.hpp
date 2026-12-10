// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <string>
#include <utility>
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

}  // namespace tt::tt_metal::distributed::multihost
