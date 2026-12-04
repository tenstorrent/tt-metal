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

#include "common/arc_info.h"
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


std::map<std::string, std::string> g_static_strs;

bool process_static_str_message(
    const MetricsMessageHeader& header,
    D2HSocket& socket
) {
    std::cout << "Message Type: " << header.message_type << "\n";
    std::cout << "Message Pages: " << header.message_pages << "\n";

    if (header.message_type != 1) {
        std::cout << "Hey wha happen, this is the wrong message type\n";
        return false;
    }

    if (header.message_pages == 0) {
        std::cout << "Empty message body\n";
        return false;
    }
    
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
        g_static_strs[strs.strs[i].metric_name] = strs.strs[i].str_value;
    }

    return true;
}

bool process_metrics_initial_message(
    const MetricsMessageHeader& header,
    D2HSocket& socket
) {
    std::cout << "Message Type: " << header.message_type << "\n";
    std::cout << "Message Pages: " << header.message_pages << "\n";

    
    if (header.message_pages == 0) {
        std::cout << "Empty message body\n";
        return false;
    }

    std::vector<uint8_t> pages(kPageSize * header.message_pages);
    socket.read(pages.data(), header.message_pages);
    for(int i = 0; i < header.message_pages; ++i) {
        std::cout << "Page: " << i << "\n";
        dump_page(pages);
    }

    MetricsInitial initial;
    std::memset(&initial, 0, sizeof(MetricsInitial));
    std::memcpy(&initial, pages.data(), kPageSize * header.message_pages);

    std::cout << "table version: " << initial.table_version << "\n";

    for(int i = 0; i < initial.num_metrics; ++i) {
        std::cout << "metric source: "      << initial.metrics[i].subsystem                     << "\n";
        std::cout << "metric tag:    "      << initial.metrics[i].metric_tag                    << "\n";
        std::cout << "metric value:  "      << initial.metrics[i].metric_value                  << "\n";
        std::cout << "metric tag name: "    << g_arc_tag_names[initial.metrics[i].metric_tag]   << "\n";
        std::cout << "---\n";
    }

    return true;
}

bool process_metrics_updated_message(
    const MetricsMessageHeader& header,
    D2HSocket& socket
) {
    std::cout << "Message Type: " << header.message_type << "\n";
    std::cout << "Message Pages: " << header.message_pages << "\n";

    if (header.message_pages == 0) {
        std::cout << "Empty message body\n";
        return false;
    }

    std::vector<uint8_t> pages(kPageSize * header.message_pages);
    socket.read(pages.data(), header.message_pages);
    for(int i = 0; i < header.message_pages; ++i) {
        std::cout << "Page: " << i << "\n";
        dump_page(pages);
    }

    MetricsUpdated updated;
    std::memset(&updated, 0, sizeof(MetricsUpdated));
    std::memcpy(&updated, pages.data(), kPageSize * header.message_pages);

    std::cout << "table version: " << updated.table_version << "\n";

    for(int i = 0; i < updated.num_metrics; ++i) {
        std::cout << "metric source: "      << updated.metrics[i].subsystem                     << "\n";
        std::cout << "metric tag:    "      << updated.metrics[i].metric_tag                    << "\n";
        std::cout << "metric value:  "      << updated.metrics[i].metric_value                  << "\n";
        std::cout << "metric tag name: "    << g_arc_tag_names[updated.metrics[i].metric_tag]   << "\n";
        std::cout << "---\n";
    }

    return true;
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
    
    // Get the hello message header, and then body.
    std::vector<uint8_t> header_page(kPageSize);
    socket.read(header_page.data(), 1);
    dump_page(header_page);

    MetricsMessageHeader header;
    std::memcpy(&header, header_page.data(), sizeof(MetricsMessageHeader));
    if (header.message_type != 0) {
        std::cout << "This is an unexpected message.  Expected hello\n";
        return 1;
    }

    std::vector<uint8_t> hello_pages(kPageSize * header.message_pages);
    socket.read(hello_pages.data(), header.message_pages);
    Bonjour hello;
    std::memcpy(&hello, hello_pages.data(), sizeof(Bonjour));

    std::cout << "page_size = " << hello.page_size << "\n";
    std::cout << "fifo_size = " << hello.fifo_size << "\n";


    for(;;) {
        std::vector<uint8_t> header_page(kPageSize);
        socket.read(header_page.data(), 1);
        dump_page(header_page);

        MetricsMessageHeader header;
        std::memcpy(&header, header_page.data(), sizeof(MetricsMessageHeader));

        bool result = false;
        if (header.message_type == 0) {
            std::cout << "Error: You already sent hello, knock it off\n";
        } else if (header.message_type == 1) {
            std::cout << "*** Received static string message, can occur more than once but string should not change.\n";
            result = process_static_str_message(
                header,
                socket
            );
        } else if (header.message_type == 2) {
            std::cout << "*** Received an initial metrics snapshot message.\n";
            result = process_metrics_initial_message(
                header,
                socket
            );
        } else if (header.message_type == 3) {
            std::cout << "*** Received metrics update.\n";
            result = process_metrics_updated_message(
                header,
                socket
            );
        } else {
            std::cout << "I have no idea what header.message_type = " << header.message_type << "\n";
        }

        if (!result) {
            std::cout << "Error processing message\n";
        }
    } // for()

    mesh->close();
    return 0;
}
