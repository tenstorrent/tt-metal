// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <thread>
#include <vector>

#include <internal/fabric/inter_domain.hpp>
#include <tt_stl/span.hpp>

#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

// Router control block helpers shared by inter_domain.cpp, which defines them, and inter_domain_drain.cpp.
namespace tt::tt_fabric::internal::inter_domain_detail {

using Clock = std::chrono::steady_clock;

tt_cxy_pair router_core(const InterDomainPort& port);

uint64_t ctrl_addr(const InterDomainPort& port);

// The router control block's layout, from the HAL (codegen schema: fabric_telemetry_msgs.h)
using ControlBlock = fabric_telemetry::InterDomainRouterControl;

size_t control_offset(const InterDomainPort& port, ControlBlock::Field field);

void write_word(const InterDomainPort& port, size_t offset, uint32_t value);

// The router owning a plane that splits onto aux router `port` (scenario 3): its splits on or off.
void set_split(const InterDomainPort& port, bool enabled);

// Writes the request after `previous_request` into `word` and returns it. Numbering relies on a single host writer per
// port and word.
uint32_t send_command(
    const InterDomainPort& port,
    InterDomainCommand command,
    uint32_t previous_request,
    ControlBlock::Field word = ControlBlock::Field::command);

template <typename Done>
std::optional<InterDomainRouterControl> wait_for(const InterDomainPort& port, Clock::time_point deadline, Done done) {
    while (true) {
        const auto control = get_inter_domain_control(port);
        if (done(control)) {
            return control;
        }
        if (Clock::now() > deadline) {
            return std::nullopt;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// Whether `request` finished by `deadline` with the router in one of the states `settled` (any state if empty).
// A control block read can span a state transition. Callers that need the outcome must sample the state
// again after observing the acknowledgment.
bool wait_finished(
    const InterDomainPort& port,
    uint32_t request,
    Clock::time_point deadline,
    std::initializer_list<InterDomainState> settled);

enum class WaveStatus {
    // no wave: marker_target is 0
    None,
    // fewer markers counted than the target
    Pending,
    // A complete wave whose drop counters the host has not recorded: its markers came after the cleanup stopped
    // waiting.
    Unrecorded,
    // complete and recorded, but a drop counter differs from its confirmed value
    DropsMoved,
    Confirmed
};

// Throws if more markers were counted than the wave's target.
WaveStatus wave_status(const InterDomainPort& port, const InterDomainRouterControl& c);

// Reject a nonzero target from any configuration other than this domain. Reads no device memory.
void check_wave_target(const InterDomainPort& port, const InterDomainRouterControl& control, uint32_t target);

// The wave line goes first: a stale recorded word left by an interrupted call costs the new wave a restart, while a
// cleared word over the old complete wave would let a retry confirm it.
void write_wave(const InterDomainPort& port, uint32_t count, uint32_t target, uint32_t generation);

bool drained(const InterDomainRouterControl& c);

// Every router on `chips`, local to this process, that can hold a packet from another domain, named as a port: all but
// an inter-domain router whose link is down, which receives nothing and answers no source drop. Reads no device memory.
std::vector<InterDomainPort> source_drop_routers(int context, ttsl::Span<const FabricNodeId> chips);

// Logs the packets too large for the peer's slots that the router dropped since its last connect, if any.
void warn_oversized_drops(const InterDomainPort& port, uint32_t drops);

}  // namespace tt::tt_fabric::internal::inter_domain_detail
