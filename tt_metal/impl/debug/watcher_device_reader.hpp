// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "debug_helpers.hpp"
#include "impl/context/metal_env_impl.hpp"

namespace tt::tt_metal {

class WatcherServer;

constexpr uint64_t DEBUG_SANITIZE_SENTINEL_OK_64 = 0xbadabadabadabada;
constexpr uint32_t DEBUG_SANITIZE_SENTINEL_OK_32 = 0xbadabada;
constexpr uint16_t DEBUG_SANITIZE_SENTINEL_OK_16 = 0xbada;
constexpr uint8_t DEBUG_SANITIZE_SENTINEL_OK_8 = 0xda;

class WatcherDeviceReader {
public:
    WatcherDeviceReader(
        FILE* f,
        ChipId device_id,
        const std::vector<std::string>& kernel_names,
        std::mutex& kernel_names_mutex,
        tt::tt_metal::MetalEnvImpl& env,
        WatcherServer& watcher_server);
    ~WatcherDeviceReader();
    void Dump(FILE* file = nullptr);
    const std::vector<std::string>& get_cached_enable_symbols(HalProgrammableCoreType core_type) const {
        TT_FATAL(
            core_type < HalProgrammableCoreType::COUNT,
            "Invalid HalProgrammableCoreType {}",
            static_cast<int>(core_type));
        return symbols_info_cache_.at(core_type).symbols;
    }

private:
    class Core;
    struct DumpData;
    FILE* f;
    ChipId device_id;
    tt::tt_metal::MetalEnvImpl& env;
    WatcherServer& watcher_server;  // Reference to the parent object
    // Owned by the watcher server and appended to by kernel registration while a dump runs; read only through
    // kernel_name() / num_kernel_names(), which take kernel_names_mutex.
    const std::vector<std::string>& kernel_names;
    std::mutex& kernel_names_mutex;
    std::string kernel_name(size_t kernel_id) const;
    size_t num_kernel_names() const;
    std::map<CoreCoord, uint32_t> logical_core_to_eth_link_retraining_count;
    std::map<HalProgrammableCoreType, EnableSymbolsInfo> symbols_info_cache_;
    // Consecutive polls that saw a partially written NOC sanitize record, per (core, noc).
    mutable std::map<std::pair<CoreCoord, int>, uint32_t> partial_sanitize_polls_;
    // Consecutive polls that saw an assert record reported OK with non-sentinel fields, per core.
    mutable std::map<CoreCoord, uint32_t> partial_assert_polls_;
};

}  // namespace tt::tt_metal
