// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// dnij ack-bridge CPU test tool (DS41F-0183): OUR InterProcessCounterChannel as tt-d-gen e3364b9df uses it
// (engine/src/pipeline/inter_process_counter_channel.cpp forwards to tt-metal-v41-main's
// tt_metal/distributed/inter_process_counter_channel.cpp, compiled unchanged here), connector side, line by line on
// stdin:
//   connect <shm_name> <timeout_ms>   -> ok <had_clean_prior_shutdown 0|1>
//   consume                           -> n <try_consume_all()>
//   pending                           -> n <pending()>
//   shutdown | quit
#include <internal/service/inter_process_counter_channel.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

using tt::tt_metal::distributed::InterProcessCounterChannel;

int main() {
    std::unique_ptr<InterProcessCounterChannel> ch;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        try {
            if (cmd == "connect") {
                std::string name;
                uint32_t ms = 0;
                in >> name >> ms;
                ch = InterProcessCounterChannel::connect(name, ms);
                std::cout << "ok " << (ch->had_clean_prior_shutdown() ? 1 : 0) << std::endl;
            } else if (cmd == "consume") {
                std::cout << "n " << ch->try_consume_all() << std::endl;
            } else if (cmd == "pending") {
                std::cout << "n " << ch->pending() << std::endl;
            } else if (cmd == "shutdown") {
                ch->shutdown();
                ch.reset();
                std::cout << "ok" << std::endl;
            } else if (cmd == "quit") {
                break;
            } else {
                std::cout << "error unknown command " << cmd << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "error " << e.what() << std::endl;
        }
    }
    return 0;
}
