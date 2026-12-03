// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// dnij ack-bridge CPU test tool (DS41F-0183): THEIR LayerCompletionQueue (this tree's
// tt_metal/distributed/layer_completion/layer_completion_queue.cpp, compiled unchanged) driven line by line on stdin:
//   create <shm_name> <completions_per_chunk>   owner, as the master LayerCompletionRouter creates the scheduler ring
//   connect <shm_name> <timeout_ms>             connector
//   push <slot> <pos_start> <pos_end> <layer_start> <layer_end>   -> ok | full
//   pop                                         -> msg <slot> <ps> <pe> <ls> <le> <flags> <ts> | empty
//   shutdown | quit
// Every reply is one line; an exception is "error <what>".
#include <internal/disaggregation/layer_completion_message.hpp>
#include <internal/disaggregation/layer_completion_queue.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

using tt::tt_metal::internal::LayerCompletionMessage;
using tt::tt_metal::internal::LayerCompletionQueue;

int main() {
    std::unique_ptr<LayerCompletionQueue> q;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        try {
            if (cmd == "create") {
                std::string name;
                uint32_t cpc = 0;
                in >> name >> cpc;
                q = LayerCompletionQueue::create(name, cpc);
                std::cout << "ok " << q->completions_per_chunk() << std::endl;
            } else if (cmd == "connect") {
                std::string name;
                uint32_t ms = 0;
                in >> name >> ms;
                q = LayerCompletionQueue::connect(name, ms);
                std::cout << "ok " << q->completions_per_chunk() << std::endl;
            } else if (cmd == "push") {
                LayerCompletionMessage m{};
                in >> m.slot_id >> m.pos_start >> m.pos_end >> m.layer_start >> m.layer_end;
                m.host_timestamp_ns = tt::tt_metal::internal::layer_completion_host_timestamp_ns();
                std::cout << (q->try_push(m) ? "ok" : "full") << std::endl;
            } else if (cmd == "pop") {
                LayerCompletionMessage m{};
                if (q->try_pop(m)) {
                    std::cout << "msg " << m.slot_id << ' ' << m.pos_start << ' ' << m.pos_end << ' ' << m.layer_start
                              << ' ' << m.layer_end << ' ' << m.flags << ' ' << m.host_timestamp_ns << std::endl;
                } else {
                    std::cout << "empty" << std::endl;
                }
            } else if (cmd == "shutdown") {
                q->shutdown();
                q.reset();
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
