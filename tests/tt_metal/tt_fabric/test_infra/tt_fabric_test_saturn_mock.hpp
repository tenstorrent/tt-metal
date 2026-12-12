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
//     topology: AllToAll      # or Linear / Ring / Mesh / Torus (a logical arrangement of the modules, see below)
//     saturn_mock:
//       axes: [Column, Row]   # mock module layout(s); every built test runs once per axis (default [Column])
//       num_modules: 4        # fabric nodes (default: as many as fit, 8 Column / 4 Row on TT-sim)
//       grid: [2, 4]          # Linear / Ring / Mesh / Torus: rows x columns (default 1 x N for Linear / Ring,
//                             # 2 x N/2 for Mesh / Torus); sets num_modules
//       common_queue: false   # router common queue (spill) on
//       delay_max_steps: 0    # mock DMA seeded random per-queue delays (0 = off)
//       api: a2a              # API surface the worker kernels call: a2a (default) or fabric; TT_FABRIC_SATURN_MOCK_API
//       overrides it
//
// and the whole YAML file must then be saturn_mock (main() hands such a file to run_saturn_mock_tests() before the
// normal fabric fixture is touched, so normal runs are unchanged).
//
// How the infra maps onto the mock:
// - Every mock module (one tensix column, or row, of the chip, see saturn_router_builder.hpp) is one fabric node /
//   "device": FabricNodeId(MeshId 0, module). SaturnMockTopology implements the infra's IDeviceInfoProvider /
//   IRouteManager over the modules, so the stock TestConfigBuilder expands the YAML (patterns, parametrization,
//   defaults). Nothing forwards underneath: the Saturn router reaches every node in one hop.
// - AllToAll: mesh shape 1 x num_modules, every node a direct peer. Multicast destinations are peer sets: the builder's
//   hop maps are reinterpreted, E:k = the k nodes after the sender (mod num_modules), W:k = the k nodes before it;
//   full_mcast hops = every other node. Workers send through the a2a API.
// - Linear / Ring / Mesh / Torus: the modules as a rows x columns grid (node = row * columns + col; Linear / Ring 1 x
// N,
//   Ring wraps along it; Torus wraps the axes torus_config names, both by default). Routes are those of a real fabric
//   of that shape (neighbors, lines, 1 x N rings, multicast hop ranges and start hops, 2D branches with teeth), and
//   workers send them through the linear (1D) / mesh (2D) fabric APIs, which translate them into peer masks from the
//   logical shape the router builder writes into every worker connection record. Not supported: rings around a 2D
//   mesh perimeter (wrap-around mesh), 2D mcast_start_hops, Z links.
// - Routers come from build_saturn_router() (router on DM0 / mock DMA on DM1 of each module's pretend DE) instead of
//   the normal fabric init; the program is enqueued non-blocking, the host polls every worker's done word and then
//   raises the router teardown (host-issued only, as in test_saturn_router_sim.cpp).
// - Each module's first worker cores send (tt_fabric_saturn_mock_{producer,sender}.cpp: with api: a2a the header-less
//   a2a API, tt_metal/fabric/hw/inc/a2a/api.h, one fabric_multicast_noc_* call per packet to the config's peers; with
//   api: fabric the Fabric worker API of fabric_pull.hpp on FabricDataflowBuffer entries; both go through
//   SaturnWorkerSender::publish(), the one Saturn publish path),
//   the rest receive
//   (tt_fabric_saturn_mock_receiver.cpp: the infra receiver's poll -> validate -> advance checks). A sender config of
//   the built test stays on one sender core; configs share sender cores round-robin when there are more than cores.
// - Without flow control every receive ring holds all of its config's packets. With the infra's
//   `enable_flow_control: true` the ring holds allocation_policies.default_payload_chunk_size bytes (16 KiB if unset)
//   and wraps; receivers return credits (the infra's sizing: ring capacity, returned half a ring at a time) by fabric
//   atomic inc (through the same API as the senders) through the Saturn router to 16 B-aligned counters in the sender's
//   L1, and the sender waits for them before reusing a slot. The host prefills each slot with the inverse of its first
//   packet's bytes and, after the run, reads every ring (last lap), semaphore and guard back and compares it byte for
//   byte with the expected image, besides the receivers' own verdicts, router status and mock DMA faults.
//
// Not supported (the group is skipped with the reason, or the YAML is rejected): bandwidth / latency modes, sync,
// telemetry, host_rdma, explicit cores or addresses, scatter writes with atomic_inc (Saturn scatter has no fused
// atomic chunk), patterns that need neighbors / rings / lines under AllToAll (use a Linear / Ring / Mesh / Torus
// arrangement), the Fabric API outside AllToAll, num_links > 1, multi-mesh.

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
