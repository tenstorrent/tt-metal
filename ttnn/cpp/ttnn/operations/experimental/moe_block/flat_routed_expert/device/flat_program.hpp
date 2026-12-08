// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The flat routed expert as a program fragment another op composes into its own program (one program per chip):
// routed_experts_combine builds each chip's Program, adds the flat expert's kernels / CBs / semaphores with
// add_flat_routed_expert_program, then its own kernels on the cores the flat plan leaves free. The descriptor holds the
// flat expert's address args as offsets only: the caller adds each source's address (FlatProgramHandles::patches) and
// writes them again on every program-cache hit, with the arena's CBs (common/args_table.hpp write_program_addresses).
//
// Contract (what the caller provides and may rely on):
//  * Cores: the flat expert occupies FlatRoutedExpertPlan::arena_cores() (gate/up, down, relays, idle gate/up cores).
//    The caller's kernels go on other cores. The flat expert creates 16 semaphores (ids 0..15) on its cores only, and
//    its CBs on its cores only (ids 0, 1, 2, 3, 6, 7, 16).
//  * L1: every arena-backed CB lies inside `tensors.arena` (>= plan.arena_tiles x 32 rows a core, sharded over at
//    least the plan's arena cores). The flat expert has no static CB (plan.static_l1_bytes is 0).
//    The caller may lay its own buffers in the same arena on its own cores (e.g. a persistent arena the caller owns).
//  * Combine overlap (config.cmb_rt > 0, see with_combine_overlap): every y writer's (y_writers, in program order) own
//    args end with its writer index (y_widx_arg), then its report block (y_report_arg): 4 report args (collector x,
//    y, counts address, unused) and, with config.y_l1, kFlatYL1Args L1 hand-off args (y_row_major.hpp combine_handoff)
//    - per-core args, not common args: the report's destinations differ by chip, and one program for the mesh needs
//    every chip's common args alike (a caller that moves the args to DRAM makes the address args fixups);
//    set_flat_combine_report fills them (before the args move). Each writer then adds 1
//    to counts[e] on the collector once local expert e's rows have landed (cumulative across calls, slot order, no
//    go handshake), so the collector waits for calls x writers.
//  * Hash: everything the fragment depends on is in the config (hash it), the plan (a function of the mesh device and
//    the config) and the tensors' specs. No buffer address is baked in except through the returned patch list.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt_stl/optional_reference.hpp>

#include "flat_routed_expert_device_operation_types.hpp"
#include "flat_routed_expert_plan.hpp"
#include "ttnn/operations/experimental/moe_block/routed_experts_combine/device/kernels/dataflow/expert_handoff.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

// Buffers whose addresses the flat expert's runtime args carry (re-applied on every program-cache hit).
enum class FlatAddr : uint8_t { X, Y, Counts, Regions, Ids, GateUp, Down, Done, Arena, Words, TokenIndex, Count };

struct FlatAddrPatch {
    tt::tt_metal::KernelHandle kernel;
    tt::tt_metal::CoreCoord core;
    uint32_t index;
    FlatAddr src;
    uint32_t offset;  // byte offset added to the buffer address
};

// What add_flat_routed_expert_program leaves for the caller. Build-time only: the address args (source, offset) and
// the report placement, which the caller turns into ProgramAddresses or args-table fixups. Not kept with the cached
// program.
struct FlatProgramHandles {
    std::vector<FlatAddrPatch> patches;  // every address arg (the descriptor holds its offset)
    // config.cmb_rt: the y writer kernels / cores whose report args the combine overlap fills, in program order (a
    // writer's index in the combine's L1 hand-off)
    std::vector<std::pair<tt::tt_metal::KernelHandle, tt::tt_metal::CoreCoord>> y_writers;
    uint32_t y_widx_arg = 0;    // the writers' own arg holding the writer index
    uint32_t y_report_arg = 0;  // the writers' report block's first arg (y_widx_arg + 1; kFlatReportArgs + L1 args)
};

// Every FlatAddr source's address of `tensors`, by FlatAddr (0 for an absent one).
std::array<uint32_t, static_cast<size_t>(FlatAddr::Count)> flat_source_addresses(const FlatRoutedExpertInputs& tensors);

// A y writer's report block: kFlatReportArgs report args (combine_done.hpp CombineProgress), then (config.y_l1)
// kFlatYL1Args L1 hand-off args (y_row_major.hpp combine_handoff), all per-core args after the writer index: the
// combine's hand-off contract (routed_experts_combine/device/kernels/dataflow/expert_handoff.hpp).
constexpr uint32_t kFlatReportArgs = combine_handoff::kReportArgs;
constexpr uint32_t kFlatYL1Args = combine_handoff::kL1Args;

// Adds the flat routed expert's kernels, circular buffers and semaphores to `program`, the program descriptor of one
// chip of `mesh_device` (every chip gets the same fragment: buffers are at lockstep addresses) for config `cfg` and
// plan `p`. `t.output` is y. Its arena CBs are backed by `t.arena` (common/args_table.hpp arena_backed_cbs finds them).
// `y_table` is the combine's hand-off row table, which the y writers read with cfg.y_l1.
FlatProgramHandles add_flat_routed_expert_program(
    tt::tt_metal::ProgramDescriptor& program,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& cfg,
    const FlatRoutedExpertPlan& p,
    const FlatRoutedExpertInputs& t,
    ttsl::optional_reference<const tt::tt_metal::MeshTensor> y_table = std::nullopt);

// `cfg` for a combine overlap: row-major bf16 y, the report args after the writers' own (cmb_rt), cumulative
// counts in slot order without a go handshake; `y_l1`: the writers hand rows to the combine's L1 instead of DRAM.
FlatRoutedExpertConfig with_combine_overlap(FlatRoutedExpertConfig cfg, const FlatRoutedExpertPlan& plan, bool y_l1);

// Where the y writers report (the combine overlap): the collector core's NoC coordinates (virtual), the counts
// array's L1 address there, and with cfg.y_l1 the L1 hand-off args (at most kFlatYL1Args; arg 4, the trailer writer
// count, is filled here: every y writer). Written into every writer's per-core args (y_report_arg on) of a chip's
// descriptor, before its programs merge: the caller's args table then holds them, their addresses as fixups.
struct FlatCombineReport {
    tt::tt_metal::CoreCoord collector;
    uint32_t counts_addr = 0;
    std::vector<uint32_t> l1_args;
};
void set_flat_combine_report(
    tt::tt_metal::ProgramDescriptor& program,
    const FlatProgramHandles& handles,
    const FlatRoutedExpertConfig& cfg,
    const FlatCombineReport& report);

// The schedule's local expert capacity (expert_schedule.hpp sizes its arrays by it): 16, 32 or 64.
inline uint32_t flat_max_experts(const FlatRoutedExpertPlan& plan) {
    return flat_schedule_max_experts(plan.experts_per_chip);
}

// The compile-time options that decide the schedule (kernels/flat_options.hpp, expert_schedule.hpp: expert capacity,
// sub-block rows, gate/up ring regions, pinning), as named compile-time args: every kernel of the program is built
// with them, so every core builds the same schedule.
std::vector<std::pair<std::string, uint32_t>> flat_schedule_options(
    const FlatRoutedExpertConfig& cfg, const FlatRoutedExpertPlan& p);

// The y writers (logical cores) in program order: the down cores grouped by column width.
std::vector<tt::tt_metal::CoreCoord> flat_y_writers(const FlatRoutedExpertPlan& plan);

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
