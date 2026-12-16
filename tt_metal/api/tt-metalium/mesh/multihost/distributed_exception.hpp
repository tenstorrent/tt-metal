// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <string>
#include <utility>
#include <vector>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::distributed::multihost {

using Rank = ttsl::StrongType<int, struct RankTag>;

/// The error a distributed context reports: its own (a transport error, a stop of the job) or the peers that
/// ended a wait. `peers()` names those peers in the context's numbering: a rank that exited (its exit code, the
/// signal that killed it and the wrapper's reason), one MPI reported failed, one that is finalizing (exit code 0)
/// or one that had not arrived at a timed barrier when this rank's deadline passed (exit code ETIMEDOUT). It is
/// empty when nothing can be shed: a stop (error code 128 + the signal) or a bug. Peers that exited or that MPI
/// reported can be shed, for example on `create_sub_context()` without them; a timed barrier's deadline stops the
/// job instead, like every other timed call.
class DistributedException : public std::exception {
public:
    struct Peer {
        Rank rank;
        int exit_code = 0;
        int signal = 0;
        std::string reason;
        bool operator==(const Peer& other) const = default;
    };

    Rank rank() const noexcept { return rank_; }
    int error_code() const noexcept { return error_code_; }
    const std::string& message() const noexcept { return message_; }
    const std::vector<Peer>& peers() const noexcept { return peers_; }
    const char* what() const noexcept override { return message_.c_str(); }

protected:
    DistributedException(Rank rank, int error_code, std::string message, std::vector<Peer> peers = {}) :
        rank_(rank), error_code_(error_code), message_(std::move(message)), peers_(std::move(peers)) {}
    void append_message(const std::string& text) { message_ += text; }

private:
    Rank rank_;
    int error_code_;
    std::string message_;
    std::vector<Peer> peers_;
};

}  // namespace tt::tt_metal::distributed::multihost
