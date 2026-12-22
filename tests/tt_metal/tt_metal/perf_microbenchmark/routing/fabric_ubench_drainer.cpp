// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_ubench_drainer.hpp"

#include <map>
#include <string>
#include <vector>

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "context/metal_context.hpp"
#include "tt_metal/fabric/builder/connection_writer_adapter.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"

namespace tt::tt_fabric::bench {
FabricDrainer::FabricDrainer(
    const tt_metal::distributed::MeshDevice& mesh, uint8_t depth, uint32_t slot_bytes, uint32_t base) :
    depth_(depth), slot_bytes_(slot_bytes) {
    TT_FATAL(
        depth && slot_bytes && slot_bytes <= get_tt_fabric_channel_buffer_size_bytes(mesh), "Invalid drainer ring");
    const auto& hal = tt_metal::MetalContext::instance().hal();
    const auto end = hal.get_dev_addr(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::BASE) +
                     hal.get_dev_size(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::BASE);
    const auto alignment = hal.get_alignment(tt_metal::HalMemType::L1);
    auto reserve = [&](uint32_t bytes) {
        const auto address = tt::align(base, alignment);
        TT_FATAL(address + bytes <= end, "Drainer exceeds worker L1");
        base = address + bytes;
        return address;
    };
    status_ = reserve(sizeof(uint32_t));
    info_ = reserve(sizeof(EDMChannelWorkerLocationInfo));
    handshake_ = reserve(sizeof(uint32_t));
    cursor_ = reserve(sizeof(SenderChannelProducerCursor));
    timestamps_ = reserve(sizeof(Timestamps));
    ring_ = reserve(depth * slot_bytes);
}

uint32_t FabricDrainer::credit_stream() { return connection_interface::sender_channel_0_free_slots_stream_id; }

SenderWorkerAdapterSpec FabricDrainer::connection(tt_metal::CoreCoord core) const {
    return {
        .edm_noc_x = core.x,
        .edm_noc_y = core.y,
        .edm_buffer_base_addr = ring_,
        .num_buffers_per_channel = depth_,
        .edm_l1_sem_addr = 0,
        .edm_connection_handshake_addr = handshake_,
        .edm_worker_location_info_addr = info_,
        .buffer_size_bytes = slot_bytes_,
        .buffer_index_semaphore_id = cursor_,
        .edm_direction = eth_chan_directions::EAST};
}

void FabricDrainer::reset(tt_metal::IDevice* device, tt_metal::CoreCoord core) const {
    // Includes the full saved producer cursor (counter AND index), even on reconnect.
    std::vector<uint32_t> zeros((ring_ - status_) / sizeof(uint32_t), 0);
    tt_metal::detail::WriteToDeviceL1(device, core, status_, zeros);
}

void FabricDrainer::add_kernel(
    tt_metal::Program& program,
    tt_metal::CoreCoord core,
    uint64_t packets,
    tt_metal::NOC noc,
    std::optional<uint32_t> warmup_packets,
    uint32_t credit_rtt_cycles,
    uint32_t credit_dither_cycles,
    uint32_t dither_seed) const {
    TT_FATAL(!warmup_packets || packets > *warmup_packets + 1ULL, "Device timing needs two measured packets");
    std::map<std::string, std::string> defines;
    if (credit_rtt_cycles != 0) {
        defines.emplace("DRAINER_CREDIT_RTT_CYCLES", std::to_string(credit_rtt_cycles));
    }
    if (credit_dither_cycles != 0) {
        defines.emplace("DRAINER_CREDIT_DITHER_CYCLES", std::to_string(credit_dither_cycles));
    }
    const auto kernel = tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/perf_microbenchmark/routing/kernels/tt_fabric_ubench_drainer.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = noc,
            .compile_args = {depth_, status_, info_, handshake_, credit_stream(), warmup_packets ? timestamps_ : 0},
            .defines = std::move(defines),
            .opt_level = tt_metal::KernelBuildOptLevel::O3});
    tt_metal::SetRuntimeArgs(
        program,
        kernel,
        core,
        {static_cast<uint32_t>(packets),
         static_cast<uint32_t>(packets >> 32),
         warmup_packets.value_or(0),
         dither_seed});
}

FabricDrainer::Timestamps FabricDrainer::timestamps(tt_metal::IDevice* device, tt_metal::CoreCoord core) const {
    std::vector<uint32_t> words;
    tt_metal::detail::ReadFromDeviceL1(device, core, timestamps_, sizeof(Timestamps), words);
    return {words.at(0) | (uint64_t{words.at(1)} << 32), words.at(2) | (uint64_t{words.at(3)} << 32)};
}
}  // namespace tt::tt_fabric::bench
