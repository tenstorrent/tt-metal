// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/allocator/l1_allocation_recorder.hpp"

#include <mutex>
#include <utility>

namespace tt::tt_metal::l1_allocation_recorder {

namespace {

struct RecorderStore {
    std::mutex mutex;
    uint64_t next_sequence = 0;
    std::vector<Record> records;
};

// Never destroyed: an allocator torn down during static destruction may still record.
RecorderStore& recorder_store() {
    static auto* instance = new RecorderStore();
    return *instance;
}

}  // namespace

void record(Record record) {
    RecorderStore& s = recorder_store();
    std::lock_guard lock(s.mutex);
    if (!detail::enabled.load(std::memory_order_relaxed)) {
        return;
    }
    record.sequence = s.next_sequence++;
    s.records.push_back(std::move(record));
}

void start() {
    RecorderStore& s = recorder_store();
    std::lock_guard lock(s.mutex);
    s.records.clear();
    s.next_sequence = 0;
    detail::enabled.store(true, std::memory_order_relaxed);
}

void stop() {
    RecorderStore& s = recorder_store();
    std::lock_guard lock(s.mutex);
    detail::enabled.store(false, std::memory_order_relaxed);
}

std::vector<Record> records() {
    RecorderStore& s = recorder_store();
    std::lock_guard lock(s.mutex);
    return s.records;
}

uint64_t next_allocator_id() {
    static std::atomic<uint64_t> next_id{1};
    return next_id.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace tt::tt_metal::l1_allocation_recorder
