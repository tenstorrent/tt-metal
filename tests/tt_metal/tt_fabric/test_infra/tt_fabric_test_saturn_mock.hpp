// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// TODO(saturn-mock): TEMPORARY TT-SIM-ONLY KLUDGE. Replace with a real FabricConfig::FABRIC_ALL_TO_ALL (control plane,
// persistent per-device DE router brought up by the normal fabric init) and delete this mode, its kernels
// (kernels/tt_fabric_saturn_mock_*.cpp) and its YAMLs (test_yamls/test_saturn_mock_*.yaml).
//
// saturn_mock mode of test_tt_fabric: runs the correctness side of the infra's YAML tests against the Saturn fabric
// router on the Quasar TT-sim, which has one chip and no DE cores. A test group opts in with
//
//   fabric_setup:
//     topology: AllToAll
//     saturn_mock:
//       axes: [Column, Row]   # mock module layout(s); every built test runs once per axis (default [Column])
//       num_modules: 4        # fabric nodes (default: as many as fit, 8 Column / 4 Row on TT-sim)
//       common_queue: false   # router common queue (spill) on
//       delay_max_steps: 0    # mock DMA seeded random per-queue delays (0 = off)
//
// and the whole YAML file must then be saturn_mock (main() hands such a file to run_saturn_mock_tests() before the
// normal fabric fixture is touched, so normal runs are unchanged).
//
// How the infra maps onto the mock:
// - Every mock module (one tensix column, or row, of the chip, see saturn_router_builder.hpp) is one fabric node /
//   "device": FabricNodeId(MeshId 0, module), mesh shape 1 x num_modules. SaturnMockTopology implements the infra's
//   IDeviceInfoProvider / IRouteManager over the modules, so the stock TestConfigBuilder expands the YAML (patterns,
//   parametrization, defaults). AllToAll: every node is a direct peer, nothing forwards.
// - Multicast destinations are peer sets. The builder's hop maps are reinterpreted: E:k = the k nodes after the
//   sender (mod num_modules), W:k = the k nodes before it; full_mcast hops = every other node.
// - Routers come from build_saturn_router() (router on DM0 / mock DMA on DM1 of each module's pretend DE) instead of
//   the normal fabric init; the program is enqueued non-blocking, the host polls every worker's done word and then
//   raises the router teardown (host-issued only, as in test_saturn_router_sim.cpp).
// - Each module's first worker cores send (tt_fabric_saturn_mock_{producer,sender}.cpp: the header-less a2a API,
//   tt_metal/fabric/hw/inc/a2a/api.h, one fabric_multicast_noc_* call per packet to the config's peers, through
//   SaturnWorkerSender::publish(), the one Saturn publish path), the rest receive
//   (tt_fabric_saturn_mock_receiver.cpp: the infra receiver's poll -> validate -> advance checks). A sender config of
//   the built test stays on one sender core; configs share sender cores round-robin when there are more than cores.
// - Without flow control every receive ring holds all of its config's packets. With the infra's
//   `enable_flow_control: true` the ring holds allocation_policies.default_payload_chunk_size bytes (16 KiB if unset)
//   and wraps; receivers return credits (the infra's sizing: ring capacity, returned half a ring at a time) by a2a
//   atomic inc through the Saturn router to 16 B-aligned counters in the sender's L1, and the sender waits for them
//   before reusing a slot. The host prefills each slot with the inverse of its first packet's bytes and, after the
//   run, reads every ring (last lap), semaphore and guard back and compares it byte for byte with the expected image,
//   besides the receivers' own verdicts, router status and mock DMA faults.
//
// Not supported (the group is skipped with the reason, or the YAML is rejected): bandwidth / latency modes, sync,
// telemetry, host_rdma, explicit cores or addresses, scatter writes with atomic_inc (Saturn scatter has no fused
// atomic chunk), patterns that need neighbors / rings / lines / 2D (neighbor_exchange, unidirectional_linear,
// full_ring, half_ring, ...), num_links > 1, multi-mesh.

#include <cstdint>
#include <optional>
#include <vector>

#include "tt_fabric_test_common_types.hpp"

namespace tt::tt_fabric::fabric_tests {

class CmdlineParser;

// True when any group of the file opts into saturn_mock (then every group must).
bool uses_saturn_mock(const std::vector<ParsedTestConfig>& configs);

// Runs every group of the file in saturn_mock mode. Returns the process exit code (0 = every test passed).
// payload_chunk_size: the YAML's allocation_policies.default_payload_chunk_size, the receive ring bytes per config
// under flow control (nullopt: the mock's default).
int run_saturn_mock_tests(
    std::vector<ParsedTestConfig> configs,
    CmdlineParser& cmdline_parser,
    std::optional<uint32_t> payload_chunk_size = std::nullopt);

}  // namespace tt::tt_fabric::fabric_tests
