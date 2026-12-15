// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What decode says about one router before analysis, beside its activity: what capture read of it
// (analysis.capture), each VC's connected and live directions (analysis.directions), whether each ERISC's handshake
// completed, which of its code profiling timers it has on, and which telemetry statistics it writes (their regions'
// analysis). None needs another router's values.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// How many of a router's regions decode has values for, has none for because the region is inactive, and couldn't
// read.
struct RegionCounts {
    size_t decoded = 0;
    size_t inactive = 0;
    size_t unread = 0;
};

// What capture read of a router, its analysis.capture: its full read's status, and how many of its regions decode has
// values for. This is coverage, which sets the exit status; a failed round read is a finding, not coverage.
struct CaptureCoverage {
    RouterReadStatus status = RouterReadStatus::NOT_READ;
    // Why the router is NOT_READ or PARTIAL. Null when it's COMPLETE.
    std::optional<Unread> reason;
    RegionCounts regions;
};

// One VC's directions, each list in eth_chan_directions order: what the router is connected to and forwards to, and
// the two differences, which can occur legitimately on a correct fabric.
struct VcDirections {
    uint32_t vc = 0;
    // The siblings the router has a downstream connection to (intra_chip_downstream_edges).
    std::vector<eth_chan_directions> connected;
    // The directions the router forwards packets to (live_downstreams).
    std::vector<eth_chan_directions> live;
    std::vector<eth_chan_directions> connected_not_live;
    std::vector<eth_chan_directions> live_not_connected;
};

// The router's analysis.directions: each VC with a downstream array, in VC order. Null in 1D, where the router has one
// downstream and no live mask.
std::optional<std::vector<VcDirections>> find_router_directions(const manifest::Router& router);

// Whether the peer's handshake reached this core: its local_value is MAGIC_HANDSHAKE_VALUE, which the peer writes.
bool is_handshake_complete(const erisc::datamover::handshake::handshake_info_t& info);

// An ERISC's handshake region's analysis.
struct HandshakeAnalysis {
    // is_handshake_complete of the region's full read.
    bool complete = false;
};

// One ERISC's handshake, from its handshake region's full read.
struct EriscHandshake {
    uint32_t erisc = 0;
    HandshakeAnalysis analysis;
};

// Each ERISC's handshake, in ERISC order: the ERISCs whose handshake region capture read in full.
std::vector<EriscHandshake> analyze_handshakes(const RouterCapture& capture);

// An ERISC's code_profiling region's analysis: which of its timers are on, element by element of the region.
struct CodeProfilingTimersAnalysis {
    // Element i is timer bit i: whether the bit is set in the ERISC's code_profiling_timers field.
    std::vector<bool> enabled;
};

// Which of one ERISC's code profiling timers are on.
struct EriscCodeProfilingTimers {
    uint32_t erisc = 0;
    CodeProfilingTimersAnalysis analysis;
};

// Each ERISC's code profiling timers, in ERISC order: the ERISCs with a code_profiling region. From the manifest
// alone.
std::vector<EriscCodeProfilingTimers> find_enabled_code_profiling_timers(const manifest::Router& router);

// Whether ERISC `erisc` of `router` writes `statistic` in the router's FabricTelemetry: its telemetry_enabled and
// telemetry_stats_mask fields, gated by the role(s) it runs (both roles on a single-ERISC router; on a two-ERISC
// router, sender and/or receiver according to serviced_by_eriscs, and nothing on an idle ERISC). False for an ERISC
// the router doesn't have.
bool writes_telemetry_statistic(const manifest::Router& router, uint32_t erisc, DynamicStatistics statistic);

// The statistics one ERISC writes in its own entry of the FabricTelemetry's dynamic_info.
struct EriscTelemetryStatistics {
    bool router_state = false;
    bool tx_heartbeat = false;
    bool rx_heartbeat = false;
};

// Which of the FabricTelemetry's dynamic statistics the router's ERISCs write, in dynamic_info's shape. The kernel
// leaves every other one as it was.
struct TelemetryStatistics {
    // The router's tx_bandwidth and rx_bandwidth: written when any of its ERISCs writes BANDWIDTH.
    bool bandwidth = false;
    // dynamic_info.erisc's entries, in order.
    std::vector<EriscTelemetryStatistics> erisc;
};

// Which statistics the router writes, from the manifest alone.
TelemetryStatistics find_written_telemetry_statistics(const manifest::Router& router);

// The fabric_telemetry area's analysis.
struct TelemetryAnalysis {
    TelemetryStatistics written;
};

}  // namespace tt::tt_fabric::decode
