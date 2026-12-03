// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// dnij ack-bridge CPU test stub (DS41F-0183): a no-op ShmResourceTracker. The real one scans /dev/shm on first use and
// unlinks segments of dead PIDs -- never on a host that runs other jobs' rings.
#pragma once
#include <string>

namespace tt::tt_metal::distributed {
class ShmResourceTracker {
public:
    static ShmResourceTracker& instance() {
        static ShmResourceTracker t;
        return t;
    }
    void track_shm(const std::string&) {}
    void untrack_shm(const std::string&) {}
};
}  // namespace tt::tt_metal::distributed
