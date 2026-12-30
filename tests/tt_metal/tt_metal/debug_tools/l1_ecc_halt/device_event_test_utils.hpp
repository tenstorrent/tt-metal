// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <exception>
#include <memory>

#include <tt-logger/tt-logger.hpp>
#include <tt-umd/device_events/device_event_reader.hpp>
#include <tt-umd/firmware_telemetry/firmware_telemetry_reader.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/types/telemetry.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal {

// Bit 3 of telemetry FW_ACTIVE_CONFIG_0: ARC firmware publishes device events (firmware table device_events_en).
constexpr uint32_t fw_active_config_device_events = 1u << 3;

// Whether ARC firmware takes the tile records announced through the PMM: it does when it publishes device events and
// NOC translation is on, whatever KMD the host runs.
inline bool arc_handles_pmm(ChipId chip) {
    auto& cluster = MetalContext::instance().get_cluster();
    if (!cluster.get_cluster_desc()->get_noc_translation_table_en().at(chip)) {
        return false;
    }
    auto* telemetry = cluster.get_driver()->get_tt_device(chip)->get_firmware_telemetry_reader();
    return telemetry != nullptr && telemetry->is_entry_available(tt::umd::FW_ACTIVE_CONFIG_0) &&
           (telemetry->read_entry(tt::umd::FW_ACTIVE_CONFIG_0) & fw_active_config_device_events) != 0;
}

// A reader of chip's device events, or null when KMD does not deliver the events ARC firmware publishes. A reader sees
// only the events that arrive after it is created.
inline std::unique_ptr<tt::umd::DeviceEventReader> create_firmware_event_reader(ChipId chip) {
    try {
        auto events = MetalContext::instance().get_cluster().get_driver()->get_tt_device(chip)->create_event_reader();
        if (events != nullptr && events->is_firmware_attached()) {
            return events;
        }
    } catch (const std::exception& e) {
        log_info(tt::LogTest, "No device events from KMD: {}", e.what());
    }
    return nullptr;
}

}  // namespace tt::tt_metal
