// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host builder for the Saturn router on a mocked multi-module system (TT-sim has no DE cores and one chip).
//
// Each mocked module is one tensix column (MockModuleAxis::Column) or row (MockModuleAxis::Row) of the chip. The
// first core of the module (row 0 of the column, or column 0 of the row) is its pretend DE: DM0 runs the router
// (saturn_fabric_router.cpp), DM1 the mock DMA engine (saturn_soft_dma.cpp). The rest of the module's cores are its
// workers. Node id = module index; node n uses DMA queue n.
//
// The builder writes every DE's L1 state (RouterConfig, worker records, AddressTable, SoftDmaShared, status,
// teardown) and returns kernel specs, work units and run args for the caller to place in its ProgramSpec beside its
// own worker kernels. Workers publish requests with the protocol described in saturn_fabric_router.cpp, using the
// addresses in SaturnWorkerConnection.
//
// Teardown is host-issued only (there is no runtime connect or teardown handshake, and workers never tear the router
// down): once the host has seen every worker finish, it calls raise_saturn_router_teardown(). The router then drains
// what was published and exits, and the mock DMA exits after it, which lets the program complete.
//
// Inbound slot sizing (deviation from the design's "largest of 32..1 slots per worker that fits router L1"):
//   slots_per_worker = min(8,
//                          largest of {32..1} with num_workers * slots * (64 B inbound slot + staging entry) within
//                          a fixed 24 KiB budget,
//                          kDeRouterMaxInboundSlots (128) / num_workers).
// The staging entries live in the RouterCore object, whose capacity is the compile-time kDeRouterMaxInboundSlots and
// whose L1 is a fixed 64 KiB region, so the slot count is bounded by that compile-time limit and the fixed budget
// rather than by the DE's remaining L1. The cap of 8 keeps every sender's ring short. On TT-sim this gives 4 slots
// per sender with Column modules (24 senders) and 2 with Row modules (56 senders).

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "tt_metal/fabric/hw/inc/saturn/address_patcher.hpp"
#include "tt_metal/fabric/hw/inc/saturn/route_translation.hpp"
#include "tt_metal/fabric/hw/inc/saturn/router_types.hpp"
#include "tt_metal/fabric/hw/inc/saturn/soft_dma_interface.hpp"

namespace tt::tt_metal {
class IDevice;
}

namespace tt::tt_fabric::saturn {

// A worker core of a mocked module. Its sender DMs find their router queues in the host-filled connection records
// at MEM_T6_NEO_WORKER_CONN_BASE(risc id) (owner decision R14); kernels need only saturn_worker_defines().
struct SaturnWorkerConnection {
    tt::tt_metal::CoreCoord logical;
    tt::tt_metal::CoreCoord noc;
    tt::tt_metal::CoreCoord router_noc;
};

struct SaturnModuleDe {
    tt::tt_metal::CoreCoord logical;  // pretend DE
    tt::tt_metal::CoreCoord noc;
    std::vector<SaturnWorkerConnection> workers;
};

struct SaturnRouterBuildResult {
    MockModuleAxis axis;
    std::vector<SaturnModuleDe> modules;
    uint32_t status_addr;                // DE L1, ErrorStatusBlock
    uint32_t teardown_addr;              // DE L1, host-written only: non-zero = router and mock DMA exit once drained
    uint32_t shared_addr;                // DE L1, SoftDmaShared
    uint32_t worker_user_base;           // first worker L1 address free for the caller
    uint32_t worker_txn_counters_addr;   // worker L1: every sender DM's transaction counter bank
    uint32_t worker_txn_counters_bytes;  // (MEM_FABRIC_TXN_COUNTERS_REGION / _SIZE)
    std::vector<tt::tt_metal::KernelSpec> kernels;
    std::vector<tt::tt_metal::WorkUnitSpec> work_units;
    std::vector<tt::tt_metal::KernelRunArgs> run_args;
};

// Compiler defines a worker kernel needs to publish to the Saturn router: SATURN_FABRIC_WORKER (fabric_pull.hpp sends
// to the Saturn router) and FABRIC_ALL_TO_ALL (Saturn's only fabric topology; a2a/api.h requires it).
std::map<std::string, std::string> saturn_worker_defines();

// Maximum modules the mock supports on the chip for the axis (8 columns or 4 rows on the TT-sim grid).
uint32_t max_mock_modules(tt::tt_metal::IDevice* device, MockModuleAxis axis);

// Per-module windows disjoint; atomics region disjoint from every normal window.
AddressTable make_mock_address_table(uint32_t num_modules);

// Mock modules have a single cluster.
ClusterOfNoc mock_cluster_of_noc(MockModuleAxis axis);

// `topology` is the logical shape the linear and mesh fabric APIs name nodes in (route_translation.hpp), written into
// every worker connection record. Its num_nodes must equal num_modules; left empty (num_nodes == 0) it defaults to a
// 1 x num_modules line that does not wrap.
SaturnRouterBuildResult build_saturn_router(
    tt::tt_metal::IDevice* device,
    MockModuleAxis axis,
    uint32_t num_modules,
    bool common_queue_enabled,
    LogicalTopology topology = {});

RouterStatus read_saturn_router_status(
    tt::tt_metal::IDevice* device, const SaturnRouterBuildResult& build, uint32_t module);

// Host-issued teardown: writes every module's teardown flag. Call only after every worker of the program is done
// publishing (the router drains what was published, then exits; a request published later would be lost).
void raise_saturn_router_teardown(tt::tt_metal::IDevice* device, const SaturnRouterBuildResult& build);

// Mock DMA sticky fault word (0 = none) for the module.
uint32_t read_saturn_mock_fault(tt::tt_metal::IDevice* device, const SaturnRouterBuildResult& build, uint32_t module);

// Sim-only mock DMA test knobs (SoftDmaShared); all off by default. Write after build_saturn_router, before launch.
struct SaturnMockOptions {
    uint32_t inject_error_on_seq = 0;    // error completion on the Nth completion (1-based, all queues); 0 = never
    bool module_relative_cores = false;  // one NoC address names the same core in every module (multicast tests)
    uint32_t delay_max_steps = 0;        // seeded per-queue delays, 0 = none
    uint32_t delay_seed = 0;
};
void set_saturn_mock_options(
    tt::tt_metal::IDevice* device,
    const SaturnRouterBuildResult& build,
    uint32_t module,
    const SaturnMockOptions& options);

}  // namespace tt::tt_fabric::saturn
