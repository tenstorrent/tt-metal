// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>

namespace tt::tt_fabric::detail {

// The two kernels of a V2 fabric mux on its mux core: the forwarder on RISCV_0 and the manager on RISCV_1.
struct FabricMuxV2Kernels {
    // The source that both kernels run.
    const char* kernel_source = nullptr;
    // The named compile-time args of both kernels, sorted by name.
    std::vector<std::pair<std::string, uint32_t>> named_compile_time_args;
    tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::RISCV_0_default;
    tt::tt_metal::NOC manager_noc = tt::tt_metal::NOC::RISCV_1_default;
};

// The kernels of a V2 mux on a mux core with the semaphores `forwarder_ready_semaphore_id` and
// `manager_init_done_semaphore_id`. `config_named_compile_time_args` are the named compile-time args of the mux's
// config (FabricMuxV2Config::get_fabric_mux_v2_named_compile_time_args). The forwarder uses `forwarder_noc`, and the
// manager uses the other NOC.
// Fails if `forwarder_noc` is not RISCV_0_default or RISCV_1_default.
FabricMuxV2Kernels describe_fabric_mux_v2_kernels(
    std::unordered_map<std::string, uint32_t> config_named_compile_time_args,
    uint32_t forwarder_ready_semaphore_id,
    uint32_t manager_init_done_semaphore_id,
    tt::tt_metal::NOC forwarder_noc);

}  // namespace tt::tt_fabric::detail
