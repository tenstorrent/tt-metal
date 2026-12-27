// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "device/device_event_listener.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <map>
#include <set>
#include <string_view>
#include <utility>

#include <tt-logger/tt-logger.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd-workload/cluster_device_event_listener.hpp>
#include <tt-umd/device_events/device_event_reader.hpp>
#include <tt_stl/assert.hpp>

#include "hostdev/device_events.h"

namespace tt::tt_metal::internal {

namespace {

// Records taken per chip per read. Any count from 1 to 256 (KMD's queue) works, since KMD keeps unread records for the
// next read; a small one keeps a busy chip from delaying the other chips' events.
constexpr size_t events_per_read = 16;
// TENSTORRENT_EVENT_TYPE_FW_EVENTS_LOST in tt-kmd ioctl.h: ARC dropped records before KMD read them; data[0] counts
// them.
constexpr uint16_t fw_events_lost_event_type = 0x8000;

}  // namespace

DeviceEventListener::DeviceEventListener(
    umd::Cluster& cluster, const std::set<ChipId>& device_ids, std::vector<DeviceEventHandler> handlers) :
    handlers_(std::move(handlers)) {
    std::map<uint16_t, std::string_view> names;
    for (const DeviceEventHandler& handler : handlers_) {
        const auto [it, inserted] = names.emplace(handler.type, handler.name);
        TT_FATAL(
            inserted,
            "Device event handlers {} and {} both handle type 0x{:x}",
            it->second,
            handler.name,
            handler.type);
    }
    if (handlers_.empty()) {
        return;
    }
    std::set<ChipId> uncovered_chip_ids;
    try {
        listener_ = cluster.create_event_listener(device_ids, &uncovered_chip_ids);
    } catch (const std::exception& e) {
        log_debug(tt::LogMetal, "No device event listener: {}", e.what());
        return;
    }
    log_debug(
        tt::LogMetal,
        "Device events read from {} of {} chips",
        device_ids.size() - uncovered_chip_ids.size(),
        device_ids.size());
    if (uncovered_chip_ids.size() == device_ids.size()) {
        listener_.reset();
        return;
    }
    thread_ = std::thread([this] { run(); });
}

DeviceEventListener::~DeviceEventListener() {
    if (!thread_.joinable()) {
        return;
    }
    stop_.store(true, std::memory_order_release);
    listener_->cancel();
    thread_.join();
}

void DeviceEventListener::run() {
    try {
        while (!stop_.load(std::memory_order_acquire)) {
            for (const umd::ChipEventBatch& chip_batch : listener_->read(events_per_read)) {
                const ChipId device_id = chip_batch.chip_id;
                const umd::DeviceEventBatch& batch = chip_batch.batch;
                if (batch.lost != 0) {
                    log_warning(tt::LogMetal, "Chip {}: {} device events lost", device_id, batch.lost);
                }
                if (batch.device_lost) {
                    log_warning(
                        tt::LogMetal, "Chip {}: reset or removed; its device events are no longer read", device_id);
                }
                for (const umd::DeviceEvent& e : batch.events) {
                    if (e.type == fw_events_lost_event_type) {
                        log_warning(tt::LogMetal, "Chip {}: ARC lost {} device events", device_id, e.data[0]);
                        continue;
                    }
                    auto handler = std::find_if(handlers_.begin(), handlers_.end(), [&e](const DeviceEventHandler& h) {
                        return h.type == e.type;
                    });
                    if (handler == handlers_.end()) {
                        // tt-metal raised it, so it needs a handler; other producers' events may be of no interest.
                        if (e.type >= tt_metal_event_type_min && e.type <= tt_metal_event_type_max) {
                            log_warning(
                                tt::LogMetal, "Chip {}: no handler for device event type 0x{:x}", device_id, e.type);
                        } else {
                            log_debug(
                                tt::LogMetal, "Chip {}: no handler for device event type 0x{:x}", device_id, e.type);
                        }
                        continue;
                    }
                    // One failing handler must not stop the events of every other type.
                    try {
                        handler->on_event(device_id, e);
                    } catch (const std::exception& error) {
                        log_warning(
                            tt::LogMetal,
                            "Chip {}: device event handler {} failed: {}",
                            device_id,
                            handler->name,
                            error.what());
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        log_warning(tt::LogMetal, "Stopped reading device events: {}", e.what());
    }
}

}  // namespace tt::tt_metal::internal
