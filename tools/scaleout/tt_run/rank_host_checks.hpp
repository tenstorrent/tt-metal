// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tt_run/mpi_rank_report.hpp"

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

namespace tt::scaleout {

class RankHostChecks {
    using RankReport = tt::tt_metal::distributed::multihost::RankReport;
    using Interrupted = bool (*)();
    using Broadcast = void (*)(const std::string&);
    using ReportFailure = void (*)(const std::string&, const RankReport&);

public:
    static bool required();
    RankHostChecks(int rank, std::size_t world_size);

    // Consumes check and have-all messages from the wrapper's PMIx event handler.
    bool on_peer(const std::string& message);
    bool passed(
        const char* rank_name,
        bool connected,
        Broadcast broadcast,
        ReportFailure report_failure,
        Interrupted interrupted);

private:
    bool exchange(Broadcast broadcast, Interrupted interrupted);

    int rank_;
    RankReport local_;
    std::mutex mutex_;
    std::condition_variable heard_more_;
    std::vector<RankReport> checks_;
    std::vector<char> heard_;
    std::vector<char> have_all_;
};

// Before the program runs on a RoCE rank: raise the soft locked-memory limit to the hard one, and for ob1 over the
// UCT BTL name this host's RDMA device as the memory domain (OMPI_MCA_btl_uct_memory_domains) unless one is set.
void prepare_roce_rank_env();

}  // namespace tt::scaleout
