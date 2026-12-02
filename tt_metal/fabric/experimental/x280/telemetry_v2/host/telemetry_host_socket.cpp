// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host side of the X280 -> host D2HSocket experiment (iteration 1).
// Constructs the socket on chip 0's L2CPU tile, then polls for pages the firmware pushes.

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

#include "x280_metal_transport.hpp"
#include "x280_address_map.h"

#include "common/heart_beat.h"
#include "common/telemetry_protocol.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <thread>
#include <vector>

using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;

namespace {
constexpr uint32_t kPageSize = 64;                          // bytes per message
constexpr uint32_t kFifoSize = kPageSize * 1000;            // bytes; PCIe-aligned
constexpr uint32_t kConfigAddr = 0x08133000;                // LIM; must avoid 0x08131C00 (heartbeat) and 0x08132000 (table) TODO: Put this in a common spot, both sides need this.
//constexpr auto kRunTime = std::chrono::seconds(30);

std::optional<Heartbeat> read_heartbeat(
    const std::shared_ptr<x280::X280MetalTransport>& transport, 
    int chip_id, 
    const tt::umd::CoreCoord& core
) {
    Heartbeat beat;
    transport->read_block(chip_id, core, X280_STANDALONE_HEARTBEAT_ADDR, &beat, sizeof(Heartbeat));
    if (beat.magic == static_cast<uint64_t>(X280_STANDALONE_HEARTBEAT_MAGIC)) {
        return beat;
    }

    return std::nullopt;
}

void dump_page(const std::vector<uint8_t>& page) {
    for(int i = 0; i < 8; ++i) {
        for(int j = 0; j < 8; ++j) {
            auto index = (i*8) + j;
            std::cout << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(page[index]) << " ";
            if (std::isprint(page[index])) {
                std::cout << "[" << page[index] << "]" << " ";
            } else {
                std::cout << "[?] ";
            }
        }
        std::cout << "\n";
    }
}

}  // namespace

int main() {
    auto mesh = MeshDevice::create(MeshDeviceConfig(MeshShape(1, 1)));

    if (!experimental::GetMemoryPinningParameters(*mesh).can_map_to_noc) {
        std::cerr << "Host memory cannot be mapped to NOC on this system\n";
        mesh->close();
        return 1;
    }

    // Translated NOC coordinate of the first unharvested L2CPU (X280) tile on this chip.
    const ChipId chip = mesh->get_device(MeshCoordinate(0, 0))->id();
    auto l2cpu_cores = MetalContext::instance().get_cluster().get_soc_desc(chip).get_cores(
        tt::CoreType::L2CPU, tt::CoordSystem::TRANSLATED);
    if (l2cpu_cores.empty()) {
        std::cerr << "No L2CPU tiles on chip " << chip << "\n";
        mesh->close();
        return 1;
    }
    const MeshCoreCoord sender(MeshCoordinate(0, 0), CoreCoord(l2cpu_cores.front().x, l2cpu_cores.front().y));
    std::cout << "X280 tile (translated): " << l2cpu_cores.front().x << "," << l2cpu_cores.front().y << "\n";


    D2HSocket socket(*mesh, sender, kFifoSize, kConfigAddr);
    socket.set_page_size(kPageSize);
    std::cout << "Socket ready. Config block at LIM 0x" << std::hex << socket.get_config_buffer_address() << std::dec
              << ". Waiting for pages...\n";

    auto transport = x280::X280MetalTransport::bind(*mesh);

    auto heart_beat = read_heartbeat(
        transport,
        chip,
        l2cpu_cores.front()
    );

    // Check the hartbeat shit.
    if (!heart_beat.has_value()) {
        std::cout << "No heartbeat \n";
        return 1;
    }    

    // Get static strings header.
    std::vector<uint8_t> header_page(kPageSize);
    socket.read(header_page.data(), 1);
    dump_page(header_page);

    MetricsMessageHeader header;
    std::memcpy(&header, header_page.data(), sizeof(MetricsMessageHeader));
    std::cout << "Message Type: " << header.message_type << "\n";
    std::cout << "Message Pages: " << header.message_pages << "\n";
    

    std::vector<uint8_t> static_str_pages(kPageSize * header.message_pages);
    socket.read(static_str_pages.data(), header.message_pages);
    for(int i = 0; i < header.message_pages; ++i) {
        std::cout << "Page: " << i << "\n";
        dump_page(static_str_pages);
    }

    MetricsStaticStrings strs;
    std::memcpy(&strs, static_str_pages.data(), kPageSize * header.message_pages);
    std::cout << "Number of strings: " << strs.num_strs << "\n";
    for(int i = 0; i < strs.num_strs; ++i) {
        std::cout << "String Name: " << strs.strs[i].metric_name << "\n";
        std::cout << "String Value: " << strs.strs[i].str_value << "\n";
    }


    // std::vector<uint8_t> page(kPageSize);
    // //const auto deadline = std::chrono::steady_clock::now() + kRunTime;
    // uint32_t pages_read = 0;
    // for(;;) {
    //     if (socket.has_data()) {
    //         socket.read(page.data(), 1);
    //         ++pages_read;
    //         //std::cout << "page " << pages_read << ": word0=0x" << std::hex << page[0] << std::dec << "\n";
    //         std::cout << "page: " << pages_read << "\n";
    //         dump_page(page);  
    //     } else {
    //         std::this_thread::sleep_for(std::chrono::milliseconds(10));
    //     }
    // }

    // std::cout << "Read " << pages_read << " pages; device bytes_sent=" << socket.bytes_sent() << "\n";
    mesh->close();
    return 0;
}
