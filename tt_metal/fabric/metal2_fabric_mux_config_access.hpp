// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include <tt-metalium/experimental/fabric/fabric.hpp>

namespace tt::tt_fabric::detail {

// Access to the members of the fabric mux configs that only the Metal 2.0 fabric mux uses.
class Metal2FabricMuxConfigAccess {
public:
    // See FabricMuxConfig::place_in_caller_reserved_l1.
    static uint32_t place_in_caller_reserved_l1(FabricMuxConfig& config, uint32_t l1_base_semaphore_id) {
        return config.place_in_caller_reserved_l1(l1_base_semaphore_id);
    }

    // See FabricMuxV2Config::place_in_caller_reserved_l1.
    static uint32_t place_in_caller_reserved_l1(FabricMuxV2Config& config, uint32_t l1_base_semaphore_id) {
        return config.place_in_caller_reserved_l1(l1_base_semaphore_id);
    }

    // See FabricMuxV2Config::get_fabric_mux_v2_named_compile_time_args.
    static std::unordered_map<std::string, uint32_t> get_fabric_mux_v2_named_compile_time_args(
        const FabricMuxV2Config& config) {
        return config.get_fabric_mux_v2_named_compile_time_args();
    }
};

}  // namespace tt::tt_fabric::detail
