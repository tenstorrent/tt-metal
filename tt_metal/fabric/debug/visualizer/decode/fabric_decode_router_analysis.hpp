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

// What capture read of a router: its full read's status, and how many of its regions decode has values for. This is
// coverage, which sets the exit status; a failed round read is a finding, not coverage.
struct CaptureCoverage {
    RouterReadStatus status = RouterReadStatus::NOT_READ;
    // Why the router is NOT_READ or PARTIAL. Null when it's COMPLETE.
    std::optional<Unread> reason;
    size_t num_decoded = 0;
    size_t num_inactive = 0;
    size_t num_unread = 0;
};

// The router's analysis.capture.
json make_capture_json(const CaptureCoverage& coverage);

// One VC's directions, one bit per eth_chan_directions, as Routing2DCodec's action bits are.
struct VcDirections {
    uint32_t vc = 0;
    // The siblings the router has a downstream connection to (intra_chip_downstream_edges).
    uint8_t connected = 0;
    // The directions the router forwards packets to (live_downstreams).
    uint8_t live = 0;
};

// Each VC with a downstream array, in VC order. Null in 1D, where the router has one downstream and no live mask.
std::optional<std::vector<VcDirections>> find_router_directions(const manifest::Router& router);

// The router's analysis.directions: each VC's connected and live directions, and the two differences, which
// legitimately happen (decision 20). Null in 1D.
json make_directions_json(const std::optional<std::vector<VcDirections>>& directions);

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
// telemetry_stats_mask fields. False for an ERISC the router doesn't have.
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
