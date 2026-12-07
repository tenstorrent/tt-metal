// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Same as telemetry_host_socket.cpp, but with no tt-metal: the D2H socket host side is
// kmd_d2h::Receiver, which uses tt-kmd-lib only. The message parsing below is copied unchanged.
// Start the firmware first (the loader still uses Metal), then run this.

#include "kmd_d2h_receiver.hpp"

#include "common/arc_info.h"
#include "common/telemetry_protocol.h"

#include <cctype>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {
using D2HSocket = kmd_d2h::Receiver;
constexpr uint32_t kPageSize = 64;
constexpr uint32_t kFifoSize = kPageSize * 1000;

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
    try {
        kmd_d2h::Options options = kmd_d2h::options_from_environment();
        options.page_size = kPageSize;
        options.fifo_size = kFifoSize;
        kmd_d2h::Receiver socket(options);
        std::cout << "Using /dev/tenstorrent/" << socket.device_index() << "\n";
        std::cout << "Socket ready. Config block at LIM 0x" << std::hex << options.config_addr << std::dec
                  << ", FIFO IOVA 0x" << std::hex << socket.fifo_iova() << std::dec << ". Waiting for pages...\n";

        if (!socket.read_heartbeat().has_value()) {
            std::cout << "No heartbeat\n";
            return 1;
        }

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

        for (;;) {
            std::vector<uint8_t> next_page(kPageSize);
            socket.read(next_page.data(), 1);
            dump_page(next_page);

            std::memcpy(&header, next_page.data(), sizeof(MetricsMessageHeader));

            bool result = false;
            if (header.message_type == 0) {
                std::cout << "Error: You already sent hello, knock it off\n";
            } else if (header.message_type == 1) {
                std::cout << "*** Received static string message, can occur more than once but string should not change.\n";
                result = process_static_str_message(header, socket);
            } else if (header.message_type == 2) {
                std::cout << "*** Received an initial metrics snapshot message.\n";
                result = process_metrics_initial_message(header, socket);
            } else if (header.message_type == 3) {
                std::cout << "*** Received metrics update.\n";
                result = process_metrics_updated_message(header, socket);
            } else {
                std::cout << "I have no idea what header.message_type = " << header.message_type << "\n";
            }

            if (!result) {
                std::cout << "Error processing message\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Failed: " << e.what() << "\n";
        return 1;
    }
}
