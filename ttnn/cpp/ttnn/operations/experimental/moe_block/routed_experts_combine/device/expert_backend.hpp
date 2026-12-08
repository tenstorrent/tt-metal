// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routed experts' half of routed_experts_combine's program, behind one interface: the combine plans and builds its
// own half around whatever expert backend computes the rows. Today's backend is the flat routed expert
// (flat_expert_backend.hpp).
//
// What a backend gives the combine:
//  * Its plan (host only, nothing created on the device): the cores it occupies (the combine takes the others), its
//    static CBs a core (they stay below the arena), the arena it needs a core, and fit_arena (re-plan inside the
//    arena the combine leaves it).
//  * Its free L1: the arena it leaves free on its own cores (the combine may land rows there, CombineLanding::
//    FlatCores), and the arena offsets that free L1 follows from (arena_layout): the backend the program builds must
//    leave the same L1 free as the one the landing pool was planned on.
//  * add_program: its kernels, CBs and semaphores on one chip's program descriptor, on its own cores; its address args
//    as patches (a source index into source_addresses, an offset), its y writers and where their report blocks start.
//  * The hand-off: set_report fills each y writer's report block (the collector's counts, then the L1 hand-off args).
//    The writers keep the contract of kernels/dataflow/expert_handoff.hpp (rows in writer order, slot grants, landed
//    counters, a 32 B trailer a row, counts[e] on the collector, the zero gate).
//
// A backend object is immutable once planned but for fit_arena; the device operation keeps the program's backend in
// its attributes (not hashed whole: hash() gives its share of the program hash).

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/reflection.hpp>

#include "combine_program.hpp"
#include "kernels/dataflow/expert_handoff.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::moe_block {
class MoEBlockResources;
}

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

struct RoutedExpertsCombineInputs;

// One address arg of the backend's kernels: the descriptor holds `offset`; the caller adds source `source`'s address
// (ExpertBackend::source_addresses) and rewrites it on every program-cache hit.
struct BackendAddrPatch {
    tt::tt_metal::KernelHandle kernel;
    tt::tt_metal::CoreCoord core;
    uint32_t index;
    uint32_t source;
    uint32_t offset;
};

// What add_program leaves for the caller (build time only, not kept with the cached program).
struct BackendProgramHandles {
    std::vector<BackendAddrPatch> patches;  // every address arg
    // the y writer kernels / cores in program order (a writer's index in the hand-off)
    std::vector<std::pair<tt::tt_metal::KernelHandle, tt::tt_metal::CoreCoord>> y_writers;
    uint32_t y_widx_arg = 0;  // the writers' own arg holding the writer index
    // each writer's report block's first arg (its own args): kReportArgs report args, then kL1Args hand-off args
    uint32_t y_report_arg = 0;
};

// Where the y writers report (filled into every writer's report block of one chip's descriptor, before its args move
// to DRAM): the collector's NoC coordinates (virtual), its counts array's L1 address, the L1 hand-off args (at most
// combine_handoff::kL1Args; the trailer writer count is the backend's to fill).
struct HandoffReport {
    tt::tt_metal::CoreCoord collector;
    uint32_t counts_addr = 0;
    std::vector<uint32_t> l1_args;
};

// The report block's args a caller rewrites from an address (moving the args to DRAM): the counts address, and the
// L1 hand-off args the combine gives as addresses (CombineHandles::l1_args) at report_first + kReportArgs + j.
inline constexpr uint32_t kReportCountsArg = combine_handoff::kReportCounts;
inline constexpr uint32_t kReportL1FirstArg = combine_handoff::kReportArgs;

class ExpertBackend {
public:
    ExpertBackend() = default;
    virtual ~ExpertBackend() = default;

    // ---- the plan (host only)
    // the cores it occupies (logical), the arena's cores
    virtual std::vector<tt::tt_metal::CoreCoord> cores() const = 0;
    // its static (non-arena) CBs, bytes a core
    virtual uint32_t static_l1_bytes() const = 0;
    // the arena it needs, bytes a core
    virtual uint32_t arena_bytes() const = 0;
    // Re-plan to fit an arena of arena_bytes a core. false: it keeps its plan (the caller fixed its own budget).
    virtual bool fit_arena(tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t arena_bytes) = 0;
    // the arena it leaves free on its own cores, up to arena_end (the combine's arena bytes a core)
    virtual std::vector<BackendFreeL1> free_l1(uint32_t arena_end) const = 0;
    // the arena offsets its free L1 follows from (compared between the planned and the program's backend)
    virtual std::vector<uint32_t> arena_layout() const = 0;

    // ---- running with the combine
    // The backend the program builds: the combine overlap on (y handed to the combine's L1, reports to its collector),
    // its persistent tensors made in `resources`.
    virtual std::shared_ptr<const ExpertBackend> with_combine(MoEBlockResources& resources) const = 0;
    // the y writers (logical), in program order
    virtual std::vector<tt::tt_metal::CoreCoord> y_writers() const = 0;
    // > 0: each y writer hands whole rows to its own ring of this many slots a destination (ExpertHandoff); 0: the
    // shared rings in writer order
    virtual uint32_t writer_ring_slots() const { return 0; }
    // The address sources of its args: their count, and their addresses for a call's tensors (0: absent). The
    // combine's own sources follow them.
    virtual uint32_t num_sources() const = 0;
    virtual std::vector<uint32_t> source_addresses(const RoutedExpertsCombineInputs& t) const = 0;
    // Its kernels, CBs and semaphores on one chip's program (the same fragment on every chip).
    virtual BackendProgramHandles add_program(
        tt::tt_metal::ProgramDescriptor& program,
        tt::tt_metal::distributed::MeshDevice& mesh_device,
        const RoutedExpertsCombineInputs& t) const = 0;
    // Every y writer's report block in `program` (and the trailer writer count, the writer index).
    virtual void set_report(
        tt::tt_metal::ProgramDescriptor& program,
        const BackendProgramHandles& handles,
        const HandoffReport& report) const = 0;
    // Checks on a call's tensors (program cache miss).
    virtual void check_inputs(const RoutedExpertsCombineInputs& t) const = 0;
    // Its share of the program hash: its per-call choices and its tensors' specs.
    virtual ttsl::hash::hash_t hash(const RoutedExpertsCombineInputs& t) const = 0;
    // What the caller asked for (the combine's state is planned once per resources: a later call must ask the same)
    virtual std::vector<uint32_t> request_key() const = 0;
    // one line for the logs
    virtual std::string str() const = 0;

protected:
    ExpertBackend(const ExpertBackend&) = default;
    ExpertBackend& operator=(const ExpertBackend&) = default;
};

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
