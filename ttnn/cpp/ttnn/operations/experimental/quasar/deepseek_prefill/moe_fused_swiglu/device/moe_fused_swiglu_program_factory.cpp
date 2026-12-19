// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "moe_fused_swiglu_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/assert.hpp>

#include "moe_fused_swiglu_geometry.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_fused_swiglu {
namespace {

using namespace tt::tt_metal;
using tt::DataFormat;
namespace geo = geometry;

bool stage_profile_enabled() {
    const char* value = std::getenv("MOE_FUSED_SWIGLU_STAGE_PROFILE");
    if (value == nullptr) {
        return false;
    }
    const std::string_view setting(value);
    return setting != "0" && setting != "false" && setting != "False" && setting != "off";
}

// DFB / scratchpad names, indexed by the geometry's CB id.
constexpr std::array<const char*, 25> CB_NAMES = {
    "x_in",      "x_tiles",     "tilize_done",    "w_gate",          "w_up",      "w_down",
    "h",         "idx_scratch", "counts_scratch", "gather_gate",     "gather_up", "slice_gate",
    "slice_up",  "h_slice",     "out_tiles",      "gate_acc",        "up_acc",    "gate_silu",
    "h_local",   "out_interm",  "mailbox_writer", "mailbox_compute", "gate_bias", "up_bias",
    "down_bias",
};

constexpr const char* KERNEL_ROOT =
    "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_fused_swiglu/device/kernels";

std::pair<uint32_t, uint32_t> virtual_core(const MeshDevice& device, uint32_t x, uint32_t y) {
    const auto core = device.worker_core_from_logical_core(CoreCoord{x, y});
    return {core.x, core.y};
}

// Host-side wire encoder for this operation's rotating multicasts. The device
// kernels consume a NOC-ordered rectangle followed by row-major senders.
std::vector<uint32_t> rotating_mcast_args(
    const MeshDevice& device, NOC noc, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    uint32_t xlo = UINT32_MAX;
    uint32_t ylo = UINT32_MAX;
    uint32_t xhi = 0;
    uint32_t yhi = 0;
    std::vector<std::pair<uint32_t, uint32_t>> senders;
    senders.reserve((x1 - x0 + 1) * (y1 - y0 + 1));
    for (uint32_t y = y0; y <= y1; ++y) {
        for (uint32_t x = x0; x <= x1; ++x) {
            const auto v = virtual_core(device, x, y);
            xlo = std::min(xlo, v.first);
            ylo = std::min(ylo, v.second);
            xhi = std::max(xhi, v.first);
            yhi = std::max(yhi, v.second);
            senders.push_back(v);
        }
    }
    std::vector<uint32_t> args;
    args.reserve(4 + 2 * senders.size());
    if (noc == NOC::NOC_1) {
        args.insert(args.end(), {xhi, yhi, xlo, ylo});
    } else {
        args.insert(args.end(), {xlo, ylo, xhi, yhi});
    }
    for (const auto& sender : senders) {
        args.push_back(sender.first);
        args.push_back(sender.second);
    }
    return args;
}

std::array<uint32_t, 4> mcast_rect_args(
    const MeshDevice& device, NOC noc, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    const auto args = rotating_mcast_args(device, noc, x0, y0, x1, y1);
    return {args[0], args[1], args[2], args[3]};
}

DataFormat format_for(
    geo::FormatKey key, DataFormat weight_format, DataFormat output_format, DataFormat activation_format) {
    switch (key) {
        case geo::FormatKey::Bfp8: return DataFormat::Bfp8_b;
        case geo::FormatKey::Bf16: return DataFormat::Float16_b;
        case geo::FormatKey::Weight: return weight_format;
        case geo::FormatKey::Out: return output_format;
        case geo::FormatKey::U32: return DataFormat::UInt32;
        case geo::FormatKey::XIn: return activation_format;
    }
    TT_THROW("moe_fused_swiglu: unknown CB format key");
}

KernelSpec::CompileTimeArgs make_reader_ct(
    const geo::Blocking& blocking,
    const OperationArguments& operation_arguments,
    bool activations_are_row_major,
    bool phase_alias,
    bool direct_write,
    uint32_t activation_slice,
    uint32_t counts_page,
    uint32_t idx_page,
    uint32_t num_global_experts,
    uint32_t start_page,
    uint32_t row_capacity,
    uint32_t weight_tile,
    uint32_t bfp8_tile,
    uint32_t wg_shard_w,
    uint32_t wd_shard_w) {
    return {
        {"INPUT_FORMAT", activations_are_row_major ? 0u : 1u},
        {"M_T_MAX", operation_arguments.m_tiles},
        {"EXPERTS_PER_CHIP", operation_arguments.experts_per_chip},
        {"EMB_T", blocking.emb_t},
        {"HID_T", blocking.hid_t},
        {"KR_PAD", blocking.kr_pad},
        {"HN_PAD", blocking.hn_pad},
        {"EC_MAX", blocking.ec_max},
        {"WD_EC_MAX", blocking.wd_ec_max},
        {"EC_GROUP_MAX", blocking.ec_group_max},
        {"M_BLOCK", geo::M_BLOCK},
        {"HGROUPS", blocking.hgroups},
        {"KGROUPS", blocking.kgroups},
        {"NUM_CORES", blocking.num_cores},
        {"PHASE_CB_ALIAS", phase_alias},
        {"H_ROUND_NOC1_MASK", geo::H_ROUND_NOC1_MASK},
        {"SCATTER_ONE_SIGNAL", geo::SCATTER_ONE_SIGNAL},
        {"X_SLICE", activation_slice},
        {"COUNTS_PAGE", counts_page},
        {"IDX_PAGE", idx_page},
        {"NUM_GLOBAL_EXPERTS", num_global_experts},
        {"W_TILE_BYTES", weight_tile},
        {"BFP8_TILE", bfp8_tile},
        {"MAILBOX_MAGIC", geo::MAILBOX_MAGIC},
        {"WD_AHEAD", blocking.wd_ahead},
        {"M_EFF_MIN", blocking.m_eff_min},
        {"W_RESIDENT", geo::W_RESIDENT},
        {"WD_RESIDENT", blocking.wd_resident},
        {"WD_MROW_ROUNDS", blocking.wd_mrow_rounds && blocking.wd_resident},
        {"WD_MGROUPS", blocking.wd_mgroups},
        {"MGROUP_ROWS", blocking.mgroup_rows},
        {"WD_MGROUP_MIN_BLOCKS", geo::WD_MGROUP_MIN_BLOCKS},
        {"GU_CHUNKS", blocking.gu_chunks},
        {"XPRIO", geo::XPRIO},
        {"HACK_AHEAD", blocking.hack_ahead},
        {"DEPTH_H", blocking.depth_h},
        {"DEPTH_X", blocking.depth_x},
        {"WD_SPLIT", blocking.wd_split},
        {"WG_SHARD_W", wg_shard_w},
        {"WD_SHARD_W", wd_shard_w},
        {"GATHER_PAGES", blocking.gather_pages},
        {"NEED_START", direct_write || operation_arguments.read_x_at_offset},
        {"READ_X_AT_OFFSET", operation_arguments.read_x_at_offset},
        {"START_PAGE", start_page},
        {"ROW_CAPACITY", row_capacity},
        {"MIN_ACTIVE_TOKENS", operation_arguments.min_active_tokens},
        {"MAX_ACTIVE_TOKENS", operation_arguments.max_active_tokens},
    };
}

KernelSpec::CompileTimeArgs make_writer_ct(
    const geo::Blocking& blocking,
    uint32_t experts_per_chip,
    bool phase_alias,
    bool direct_write,
    uint32_t output_m_tiles,
    uint32_t weight_tile,
    uint32_t bfp8_tile,
    uint32_t output_tile,
    uint32_t wg_shard_w,
    uint32_t wd_shard_w) {
    return {
        {"EXPERTS_PER_CHIP", experts_per_chip},
        {"EMB_T", blocking.emb_t},
        {"HID_T", blocking.hid_t},
        {"KR_PAD", blocking.kr_pad},
        {"HN_PAD", blocking.hn_pad},
        {"EC_MAX", blocking.ec_max},
        {"WD_EC_MAX", blocking.wd_ec_max},
        {"EC_GROUP_MAX", blocking.ec_group_max},
        {"M_BLOCK", geo::M_BLOCK},
        {"HGROUPS", blocking.hgroups},
        {"KGROUPS", blocking.kgroups},
        {"NUM_CORES", blocking.num_cores},
        {"PHASE_CB_ALIAS", phase_alias},
        {"W_TILE_BYTES", weight_tile},
        {"BFP8_TILE", bfp8_tile},
        {"OUT_TILE_BYTES", output_tile},
        {"MAILBOX_MAGIC", geo::MAILBOX_MAGIC},
        {"M_EFF_MIN", blocking.m_eff_min},
        {"W_RESIDENT", geo::W_RESIDENT},
        {"WD_RESIDENT", blocking.wd_resident},
        {"GU_CHUNKS", blocking.gu_chunks},
        {"XPRIO", geo::XPRIO},
        {"WD_MROW_ROUNDS", blocking.wd_mrow_rounds && blocking.wd_resident},
        {"WD_MGROUPS", blocking.wd_mgroups},
        {"MGROUP_ROWS", blocking.mgroup_rows},
        {"WD_MGROUP_MIN_BLOCKS", geo::WD_MGROUP_MIN_BLOCKS},
        {"DEPTH_H", blocking.depth_h},
        {"H_ROUND_NOC1_MASK", geo::H_ROUND_NOC1_MASK},
        {"SCATTER_ONE_SIGNAL", geo::SCATTER_ONE_SIGNAL},
        {"WD_SPLIT", blocking.wd_split},
        {"WG_SHARD_W", wg_shard_w},
        {"WD_SHARD_W", wd_shard_w},
        {"GATHER_PAGES", blocking.gather_pages},
        {"PHASE_ALIAS_PAGES", phase_alias ? blocking.phase_cb_alias_pages(output_tile) : 0},
        {"DIRECT_WRITE", direct_write},
        {"OUT_M_T", output_m_tiles},
    };
}

KernelSpec::CompileTimeArgs make_compute_ct(
    const geo::Blocking& blocking, uint32_t experts_per_chip, bool activations_are_row_major) {
    return {
        {"EXPERTS_PER_CHIP", experts_per_chip},
        {"M_BLOCK", geo::M_BLOCK},
        {"KR_PAD", blocking.kr_pad},
        {"HN_PAD", blocking.hn_pad},
        {"EC_MAX", blocking.ec_max},
        {"WD_EC_MAX", blocking.wd_ec_max},
        {"EC_GROUP_MAX", blocking.ec_group_max},
        {"HGROUPS", blocking.hgroups},
        {"KGROUPS", blocking.kgroups},
        {"HID_T", blocking.hid_t},
        {"INPUT_FORMAT", activations_are_row_major ? 0u : 1u},
        {"OUT_SUBBLOCK_H_GU", geo::OUT_SUBBLOCK_H_GU},
        {"OUT_SUBBLOCK_H_DN", blocking.out_subblock_h_dn},
        {"OUT_SUBBLOCK_H_DN_MAX", geo::OUT_SUBBLOCK_H_DN_MAX},
        {"MAILBOX_MAGIC", geo::MAILBOX_MAGIC},
        {"M_EFF_MIN", blocking.m_eff_min},
        {"DEPTH_X", blocking.depth_x},
        {"HN_BLOCK", blocking.hn_block},
        {"WD_RESIDENT", blocking.wd_resident},
        {"WD_MROW_ROUNDS", blocking.wd_mrow_rounds && blocking.wd_resident},
        {"WD_MGROUPS", blocking.wd_mgroups},
        {"MGROUP_ROWS", blocking.mgroup_rows},
        {"WD_MGROUP_MIN_BLOCKS", geo::WD_MGROUP_MIN_BLOCKS},
        {"GU_CHUNKS", blocking.gu_chunks},
        {"ELTWISE_BLK", geo::ELTWISE_BLK},
        {"DEST_LIMIT", geo::DEST_LIMIT},
        {"GATHER_PAGES", blocking.gather_pages},
        {"DEPTH_H", blocking.depth_h},
    };
}

// A gate/up weight run is ONE NoC transaction only while it stays inside a single shard. The reader
// and the writer walk each core's hidden slice in gu_chunk_w-wide chunks (read_weight_chunk in
// kernels/moe_fused_swiglu_dataflow.hpp), so a shard width that does not tile that walk splits every
// crossing chunk into two transactions -- correct, and half the coalescing an ND-sharded placement
// exists to buy. Counted against the real walk rather than a divisibility rule, because hn_starts is
// ragged whenever the hidden split is balanced.
//
// A warning, not a fatal: the width is the CALLER's, it is pinned to whatever grid the weights were
// built for, and this op takes a core_grid per call -- a mismatch here is slow, never wrong.
void warn_if_gate_up_shard_splits_runs(const geo::Blocking& blocking, uint32_t shard_w) {
    if (shard_w == 0) {
        return;
    }
    uint32_t split = 0;
    uint32_t total = 0;
    for (uint32_t x = 0; x < blocking.hgroups; ++x) {
        for (uint32_t chunk = 0; chunk < blocking.gu_chunks; ++chunk) {
            const uint32_t col0 = chunk * blocking.gu_chunk_w;
            if (col0 >= blocking.hn_sizes[x]) {
                continue;
            }
            const uint32_t width = std::min(blocking.gu_chunk_w, blocking.hn_sizes[x] - col0);
            const uint32_t start = blocking.hn_starts[x] + col0;
            ++total;
            split += static_cast<uint32_t>(start / shard_w != (start + width - 1) / shard_w);
        }
    }
    if (split != 0) {
        log_warning(
            tt::LogOp,
            "moe_fused_swiglu: gate/up DRAM ND shard width {} tiles does not tile this grid's chunk "
            "walk (hn_pad {}, chunk {} tiles): {} of {} weight reads per K-row cross a shard edge "
            "and issue as two transactions",
            shard_w,
            blocking.hn_pad,
            blocking.gu_chunk_w,
            split,
            total);
    }
}

}  // namespace

ttnn::device_operation::ProgramArtifacts MoeFusedSwiGluProgramFactory::create_program_artifacts(
    const OperationArguments& operation_arguments,
    const TensorArguments& tensor_arguments,
    Tensor& tensor_return_value) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName X{"x"};
    const TensorParamName COUNTS{"counts"};
    const TensorParamName IDX{"idx"};
    const TensorParamName START{"start"};
    const TensorParamName OUTPUT{"output"};

    auto* device = tensor_arguments.activations.device();
    const uint32_t hgroups = operation_arguments.grid_x;
    const uint32_t kgroups = operation_arguments.grid_y;
    const uint32_t origin_y = operation_arguments.origin_y;
    const uint32_t num_cores = hgroups * kgroups;
    const CoreRangeSet all_cores{CoreRange({0, origin_y}, {hgroups - 1, origin_y + kgroups - 1})};

    const uint32_t emb = tensor_arguments.activations.logical_shape()[-1];
    const uint32_t hidden = tensor_arguments.w_gates[0].logical_shape()[-1];
    const bool activations_are_row_major = tensor_arguments.activations.layout() == Layout::ROW_MAJOR;
    const DataFormat weight_format = datatype_to_dataformat_converter(tensor_arguments.w_gates[0].dtype());
    const DataFormat output_format = datatype_to_dataformat_converter(tensor_return_value.dtype());
    const DataFormat activation_format = datatype_to_dataformat_converter(tensor_arguments.activations.dtype());
    const uint32_t weight_tile = tile_size(weight_format);
    const uint32_t bfp8_tile = tile_size(DataFormat::Bfp8_b);
    const uint32_t bf16_tile = tile_size(DataFormat::Float16_b);
    const uint32_t output_tile = tile_size(output_format);
    const uint32_t kr_pad = ((emb / geo::TILE) + kgroups - 1) / kgroups;
    const uint32_t activation_slice =
        activations_are_row_major ? kr_pad * geo::TILE * tensor_arguments.activations.element_size() : bfp8_tile;
    const auto props = tt::tt_metal::experimental::get_device_properties(*device);
    const uint32_t l1_max = props.max_worker_node_local_mem_unreserved_size();
    TT_FATAL(l1_max > geo::L1_CB_RESERVE, "moe_fused_swiglu: invalid worker L1 budget");

    geo::Blocking blocking(
        hgroups,
        kgroups,
        emb,
        hidden,
        operation_arguments.m_tiles,
        weight_tile,
        bfp8_tile,
        bf16_tile,
        activation_slice,
        l1_max - geo::L1_CB_RESERVE,
        output_tile,
        /*enable_phase_alias_=*/true,
        activations_are_row_major,
        operation_arguments.fuse_bias);

    const bool direct_write = tensor_arguments.expert_region_offsets.has_value();
    const Tensor& start_tensor = direct_write ? *tensor_arguments.expert_region_offsets : tensor_arguments.counts;
    const uint32_t dram_alignment = props.dram_alignment();
    const uint32_t idx_page =
        std::max<uint32_t>(tensor_arguments.global_expert_idx_table.mesh_buffer().aligned_page_size(), dram_alignment);
    const uint32_t start_page = std::max<uint32_t>(start_tensor.mesh_buffer().aligned_page_size(), dram_alignment);
    // aligned_page_size() is a 64-bit DeviceAddr, and a narrowing conversion inside a braced-init
    // list is ill-formed, so the cast is what lets the three bounds share one std::max.
    const uint32_t counts_page = std::max<uint32_t>(
        {static_cast<uint32_t>(tensor_arguments.counts.mesh_buffer().aligned_page_size()), dram_alignment, start_page});
    const bool phase_alias = blocking.phase_cb_alias(output_tile);
    const uint64_t l1_need = blocking.l1_bytes(activations_are_row_major, output_tile, true);
    TT_FATAL(
        l1_need <= blocking.l1_budget,
        "moe_fused_swiglu: needs {} bytes of CB L1 but budget is {} ({})",
        l1_need,
        blocking.l1_budget,
        blocking.describe());

    // With NEED_START the counts scratch holds two pages: counts, then `start` (the reader's
    // COUNTS_BCAST fills both once per dispatch, so start no longer reuses the counts page).
    const bool need_start = direct_write || operation_arguments.read_x_at_offset;
    const uint32_t counts_scratch_bytes = need_start ? 2 * counts_page : counts_page;
    // The kernels' L1 buffers. The idx / counts scratch and cb_h_local are raw L1 the kernels address directly (peers
    // write into cb_h_local), so they are scratchpads. w_down, h and gather_gate also take the writer's binding: it
    // derives remote landing addresses from their write pointer, which it never moves.
    Group<DataflowBufferSpec> dataflow_buffers;
    Group<ScratchpadSpec> scratchpads;
    for (const auto& allocation : blocking.cb_allocations(
             activations_are_row_major, output_tile, idx_page, counts_scratch_bytes, /*aliases_enabled=*/true)) {
        for (const auto& view : allocation.views) {
            const DFBSpecName name{CB_NAMES.at(view.index)};
            if (view.index == geo::CB_IDX_SCRATCH || view.index == geo::CB_COUNTS_SCRATCH ||
                view.index == geo::CB_H_LOCAL) {
                ScratchpadSpec scratchpad{
                    .unique_id = ScratchpadSpecName{CB_NAMES.at(view.index)}, .size_per_node = allocation.total_size};
                scratchpad.advanced_options.allow_instance_multi_binding = view.index == geo::CB_H_LOCAL;
                scratchpads.push_back(std::move(scratchpad));
                continue;
            }
            DataflowBufferSpec dfb{
                .unique_id = name,
                .entry_size = view.page_size,
                .num_entries = allocation.total_size / view.page_size,
                .data_format_metadata = format_for(view.format, weight_format, output_format, activation_format),
            };
            for (const auto& alias : allocation.views) {
                if (alias.index != view.index) {
                    dfb.advanced_options.alias_with.push_back(DFBSpecName{CB_NAMES.at(alias.index)});
                }
            }
            dfb.advanced_options.allow_instance_multi_binding =
                view.index == geo::CB_W_DOWN || view.index == geo::CB_H || view.index == geo::CB_GATHER_GATE;
            dataflow_buffers.push_back(std::move(dfb));
        }
    }

    // Every core binds every semaphore; h_rdy0..2 are the h all-gather's VALID cells (DEPTH_H <= 3).
    const std::array<std::pair<SemaphoreSpecName, const char*>, 13> semaphore_names{{
        {SemaphoreSpecName{"x_ready"}, "x_ready"},
        {SemaphoreSpecName{"x_free"}, "x_free"},
        {SemaphoreSpecName{"go"}, "go"},
        {SemaphoreSpecName{"data"}, "data"},
        {SemaphoreSpecName{"hslice"}, "hslice"},
        {SemaphoreSpecName{"xstaged"}, "xstaged"},
        {SemaphoreSpecName{"h_rdy0"}, "h_rdy0"},
        {SemaphoreSpecName{"h_rdy1"}, "h_rdy1"},
        {SemaphoreSpecName{"h_rdy2"}, "h_rdy2"},
        {SemaphoreSpecName{"h_free"}, "h_free"},
        {SemaphoreSpecName{"wdsplit"}, "wdsplit"},
        {SemaphoreSpecName{"phase_free"}, "phase_free"},
        {SemaphoreSpecName{"hrow_free"}, "hrow_free"},
    }};
    Group<SemaphoreSpec> semaphores;
    std::vector<SemaphoreBinding> semaphore_bindings;
    for (const auto& [name, accessor] : semaphore_names) {
        semaphores.push_back(SemaphoreSpec{.unique_id = name, .target_nodes = all_cores});
        semaphore_bindings.push_back(SemaphoreBinding{.semaphore_spec_name = name, .accessor_name = accessor});
    }

    const auto h_mcast_noc1_args =
        mcast_rect_args(*device, NOC::NOC_1, 0, origin_y, hgroups - 1, origin_y + kgroups - 1);

    std::vector<std::array<uint32_t, 4>> h_group_rect_args(
        (kgroups + blocking.mgroup_rows - 1) / blocking.mgroup_rows, {0, 0, 0, 0});
    if (blocking.wd_mgroups) {
        for (uint32_t group = 0; group < h_group_rect_args.size(); ++group) {
            const uint32_t y0 = group * blocking.mgroup_rows;
            h_group_rect_args[group] = mcast_rect_args(
                *device,
                NOC::NOC_0,
                0,
                origin_y + y0,
                hgroups - 1,
                origin_y + std::min(y0 + blocking.mgroup_rows - 1, kgroups - 1));
        }
    }

    // Every expert shares expert 0's layout (the device operation validates it), so ONE accessor
    // layout descriptor per role serves the whole loop and only the base address varies.
    const uint32_t wg = [&]() {
        const uint32_t gate_width = geo::nd_shard_n_tiles(tensor_arguments.w_gates[0]);
        const uint32_t up_width = geo::nd_shard_n_tiles(tensor_arguments.w_ups[0]);
        // Both tensors are read through ONE compile-time width, so widths that disagree leave no
        // correct value to take: a run sized to either one crosses the other's real shard boundary
        // and would issue a single transaction spanning two banks.
        TT_FATAL(
            gate_width == up_width,
            "moe_fused_swiglu: w_gate and w_up must share a weight placement; DRAM ND shard widths "
            "are {} and {} tiles",
            gate_width,
            up_width);
        return gate_width;
    }();
    // W_down carries no such check: its shard is deliberately WIDER than the ec slice one core
    // reads, which costs nothing (a slice inside a shard is still one transaction) and keeps the
    // shards-per-row count coprime with the bank count, which is what rotates a core's K-rows
    // across all DRAM banks.
    const uint32_t wd = geo::nd_shard_n_tiles(tensor_arguments.w_downs[0]);
    warn_if_gate_up_shard_splits_runs(blocking, wg);
    const uint32_t experts_per_chip = operation_arguments.experts_per_chip;

    // One TensorParameter per local expert and role, reached by the kernels positionally through a
    // TensorBindingSequence; the expert loop indexes it.
    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = X, .spec = tensor_arguments.activations.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = COUNTS, .spec = tensor_arguments.counts.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = IDX, .spec = tensor_arguments.global_expert_idx_table.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = START, .spec = start_tensor.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = tensor_return_value.mesh_tensor().tensor_spec()},
    };
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(X, tensor_arguments.activations.mesh_tensor());
    run_args.tensor_args.emplace(COUNTS, tensor_arguments.counts.mesh_tensor());
    run_args.tensor_args.emplace(IDX, tensor_arguments.global_expert_idx_table.mesh_tensor());
    run_args.tensor_args.emplace(START, start_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, tensor_return_value.mesh_tensor());
    auto bind_expert_list = [&](const std::vector<Tensor>& tensors, const std::string& role) {
        std::vector<std::string> members;
        for (uint32_t e = 0; e < tensors.size(); ++e) {
            const TensorParamName name{fmt::format("{}{}", role, e)};
            tensor_parameters.push_back(
                TensorParameter{.unique_id = name, .spec = tensors[e].mesh_tensor().tensor_spec()});
            run_args.tensor_args.emplace(name, tensors[e].mesh_tensor());
            members.push_back(*name);
        }
        return members;
    };
    const auto w_gate_names = bind_expert_list(tensor_arguments.w_gates, "w_gate");
    const auto w_up_names = bind_expert_list(tensor_arguments.w_ups, "w_up");
    const auto w_down_names = bind_expert_list(tensor_arguments.w_downs, "w_down");
    const auto gate_bias_names = bind_expert_list(tensor_arguments.gate_biases, "gate_bias");
    const auto up_bias_names = bind_expert_list(tensor_arguments.up_biases, "up_bias");
    const auto down_bias_names = bind_expert_list(tensor_arguments.down_biases, "down_bias");
    auto tensor_bindings_of = [](std::initializer_list<const std::vector<std::string>*> lists) {
        Group<TensorBinding> bindings;
        for (const auto* list : lists) {
            for (const auto& name : *list) {
                bindings.push_back(
                    TensorBinding{.tensor_parameter_name = TensorParamName{name}, .accessor_name = name});
            }
        }
        return bindings;
    };

    KernelSpec::CompilerOptions::Defines dataflow_defines;
    if (operation_arguments.fuse_bias) {
        dataflow_defines.emplace("FUSE_BIAS", "1");
    }
    KernelSpec::CompilerOptions::Defines compute_defines;
    if (stage_profile_enabled()) {
        dataflow_defines.emplace("MOE_FUSED_SWIGLU_STAGE_PROFILE", "1");
        compute_defines.emplace("MOE_FUSED_SWIGLU_STAGE_PROFILE", "1");
    }
    // SwiGlu-OAI's SFPU helper is templated on the dst-accumulator mode, which only the host knows;
    // SiTU-GLU reads DST_ACCUM_MODE itself and ignores this.
    const auto& compute_config = *operation_arguments.compute_kernel_config;
    compute_defines.emplace("FP32_DEST_ACC_EN", compute_config.fp32_dest_acc_en ? "1" : "0");
    // Exactly one variant define, so each activation caches as its own program. The kernel #errors
    // if both ever arrive.
    if (operation_arguments.fuse_bias) {
        compute_defines.emplace("FUSE_BIAS", "1");
    }
    if (operation_arguments.activation == RoutedExpertActivation::SituGlu) {
        compute_defines.emplace("SITU_GLU", "1");
    } else if (operation_arguments.activation == RoutedExpertActivation::SwiGluOai) {
        compute_defines.emplace("SWIGLU_OAI", "1");
    }

    auto reader_ct = make_reader_ct(
        blocking,
        operation_arguments,
        activations_are_row_major,
        phase_alias,
        direct_write,
        activation_slice,
        std::max<uint32_t>(tensor_arguments.counts.mesh_buffer().aligned_page_size(), dram_alignment),
        idx_page,
        static_cast<uint32_t>(tensor_arguments.counts.logical_shape()[-1]),
        start_page,
        static_cast<uint32_t>(tensor_arguments.activations.padded_shape()[-2]),
        weight_tile,
        bfp8_tile,
        wg,
        wd);
    // The row multicast (x) and the grid multicast (h) are always on; x has HGROUPS - 1 consumers.
    reader_ct.emplace("XMCAST_ACTIVE", hgroups - 1 == 0 ? 0u : 1u);
    reader_ct.emplace("XMCAST_CONSUMERS", hgroups - 1);
    reader_ct.emplace("HMCAST_ACTIVE", num_cores - 1 == 0 ? 0u : 1u);

    const auto h_mcast_args =
        rotating_mcast_args(*device, NOC::NOC_0, 0, origin_y, hgroups - 1, origin_y + kgroups - 1);
    const uint32_t x_mcast_size = 4 + 2 * hgroups;

    Group<DFBBinding> reader_dfbs = {
        ProducerOf(DFBSpecName{"x_in"}, "x_in"),
        ProducerOf(DFBSpecName{"x_tiles"}, "x_tiles"),
        ConsumerOf(DFBSpecName{"tilize_done"}, "tilize_done"),
        ProducerOf(DFBSpecName{"mailbox_writer"}, "mailbox_writer"),
        ProducerOf(DFBSpecName{"mailbox_compute"}, "mailbox_compute"),
        ProducerOf(DFBSpecName{"w_gate"}, "w_gate"),
        ProducerOf(DFBSpecName{"w_down"}, "w_down"),
        ProducerOf(DFBSpecName{"h"}, "h"),
        ProducerOf(DFBSpecName{"gather_gate"}, "gather_gate"),
        ProducerOf(DFBSpecName{"gather_up"}, "gather_up"),
        ConsumerOf(DFBSpecName{"up_acc"}, "up_acc"),
    };
    Group<TensorBinding> reader_tensors = {
        TensorBinding{.tensor_parameter_name = X, .accessor_name = "x"},
        TensorBinding{.tensor_parameter_name = COUNTS, .accessor_name = "counts"},
        TensorBinding{.tensor_parameter_name = IDX, .accessor_name = "idx"},
        TensorBinding{.tensor_parameter_name = START, .accessor_name = "start"},
    };
    for (auto& binding : tensor_bindings_of({&w_gate_names, &w_down_names})) {
        reader_tensors.push_back(std::move(binding));
    }
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(std::string(KERNEL_ROOT) + "/moe_fused_swiglu_reader.cpp"),
        .compiler_options = {.defines = dataflow_defines},
        .dfb_bindings = std::move(reader_dfbs),
        .semaphore_bindings = semaphore_bindings,
        .scratchpad_bindings =
            {
                ScratchpadBinding{
                    .scratchpad_spec_name = ScratchpadSpecName{"idx_scratch"}, .accessor_name = "idx_scratch"},
                ScratchpadBinding{
                    .scratchpad_spec_name = ScratchpadSpecName{"counts_scratch"}, .accessor_name = "counts_scratch"},
                ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"h_local"}, .accessor_name = "h_local"},
            },
        .tensor_bindings = std::move(reader_tensors),
        .compile_time_args = std::move(reader_ct),
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"kr_rows",
                     "kstart",
                     "hstart",
                     "hn_cols",
                     "ec",
                     "out_col_start",
                     "ec_group",
                     "jstart_group",
                     "my_col",
                     "my_row"},
                .runtime_array_args =
                    {
                        {.name = "peers", .size = 2 * kgroups},
                        {.name = "x_mcast", .size = x_mcast_size},
                        {.name = "h_group_rect", .size = 4},
                    },
                .common_runtime_array_args = {{.name = "h_mcast", .size = static_cast<uint32_t>(h_mcast_args.size())}},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    reader_spec.advanced_options.tensor_binding_sequences = {
        {.sequence_name = "w_gates", .members = w_gate_names},
        {.sequence_name = "w_downs", .members = w_down_names},
    };
    if (operation_arguments.fuse_bias) {
        // Bias DFBs and the per-expert bias sequences, bound only when the bias adds are compiled in.
        for (const char* name : {"gate_bias", "up_bias", "down_bias"}) {
            reader_spec.dfb_bindings.push_back(ProducerOf(DFBSpecName{name}, name));
        }
        for (auto& binding : tensor_bindings_of({&gate_bias_names, &up_bias_names, &down_bias_names})) {
            reader_spec.tensor_bindings.push_back(std::move(binding));
        }
        reader_spec.advanced_options.tensor_binding_sequences.push_back(
            {.sequence_name = "gate_biases", .members = gate_bias_names});
        reader_spec.advanced_options.tensor_binding_sequences.push_back(
            {.sequence_name = "up_biases", .members = up_bias_names});
        reader_spec.advanced_options.tensor_binding_sequences.push_back(
            {.sequence_name = "down_biases", .members = down_bias_names});
    }

    Group<TensorBinding> writer_tensors = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}};
    for (auto& binding : tensor_bindings_of({&w_up_names, &w_down_names})) {
        writer_tensors.push_back(std::move(binding));
    }
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(std::string(KERNEL_ROOT) + "/moe_fused_swiglu_writer.cpp"),
        .compiler_options = {.defines = std::move(dataflow_defines)},
        .dfb_bindings =
            {
                ProducerOf(DFBSpecName{"w_up"}, "w_up"),
                ProducerOf(DFBSpecName{"w_down"}, "w_down"),
                ProducerOf(DFBSpecName{"h"}, "h"),
                ProducerOf(DFBSpecName{"gather_gate"}, "gather_gate"),
                ConsumerOf(DFBSpecName{"mailbox_writer"}, "mailbox_writer"),
                ConsumerOf(DFBSpecName{"out_tiles"}, "out_tiles"),
                ConsumerOf(DFBSpecName{"gate_acc"}, "gate_acc"),
                ConsumerOf(DFBSpecName{"h_slice"}, "h_slice"),
            },
        .semaphore_bindings = semaphore_bindings,
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = ScratchpadSpecName{"h_local"}, .accessor_name = "h_local"}},
        .tensor_bindings = std::move(writer_tensors),
        .compile_time_args = make_writer_ct(
            blocking,
            experts_per_chip,
            phase_alias,
            direct_write,
            tensor_return_value.padded_shape()[-2] / geo::TILE,
            weight_tile,
            bfp8_tile,
            output_tile,
            wg,
            wd),
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"kr",
                     "kstart",
                     "hstart",
                     "hn",
                     "ec",
                     "jstart",
                     "ec_group",
                     "jstart_group",
                     "my_col",
                     "my_row",
                     "root_row",
                     "row_agg_vx",
                     "row_agg_vy"},
                .runtime_array_args = {{.name = "peers", .size = 2 * kgroups}},
                .common_runtime_array_args = {{.name = "h_rect", .size = 4}},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer_spec.advanced_options.tensor_binding_sequences = {
        {.sequence_name = "w_ups", .members = w_up_names},
        {.sequence_name = "w_downs", .members = w_down_names},
    };

    auto compute_hw = ttnn::to_compute_hardware_config(compute_config);
    compute_hw.config_1xx->bfp_pack_precision_mode = Precision::Precise;
    Group<DFBBinding> compute_dfbs = {
        ConsumerOf(DFBSpecName{"x_in"}, "x_in"),
        ConsumerOf(DFBSpecName{"x_tiles"}, "x_tiles"),
        ProducerOf(DFBSpecName{"tilize_done"}, "tilize_done"),
        ConsumerOf(DFBSpecName{"mailbox_compute"}, "mailbox_compute"),
        ConsumerOf(DFBSpecName{"w_gate"}, "w_gate"),
        ConsumerOf(DFBSpecName{"w_up"}, "w_up"),
        ConsumerOf(DFBSpecName{"w_down"}, "w_down"),
        ProducerOf(DFBSpecName{"gate_acc"}, "gate_acc"),
        ProducerOf(DFBSpecName{"up_acc"}, "up_acc"),
        ConsumerOf(DFBSpecName{"h"}, "h"),
        ProducerOf(DFBSpecName{"out_tiles"}, "out_tiles"),
        ConsumerOf(DFBSpecName{"gather_gate"}, "gather_gate"),
        ConsumerOf(DFBSpecName{"gather_up"}, "gather_up"),
        ProducerOf(DFBSpecName{"h_slice"}, "h_slice"),
    };
    // Compute-internal intermediates: produced and consumed by this kernel.
    for (const char* name : {"slice_gate", "slice_up", "gate_silu", "out_interm"}) {
        compute_dfbs.push_back(ProducerOf(DFBSpecName{name}, name));
        compute_dfbs.push_back(ConsumerOf(DFBSpecName{name}, name));
    }
    if (operation_arguments.fuse_bias) {
        for (const char* name : {"gate_bias", "up_bias", "down_bias"}) {
            compute_dfbs.push_back(ConsumerOf(DFBSpecName{name}, name));
        }
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(std::string(KERNEL_ROOT) + "/moe_fused_swiglu_compute.cpp"),
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfbs),
        .compile_time_args = make_compute_ct(blocking, experts_per_chip, activations_are_row_major),
        .runtime_arg_schema =
            {.runtime_arg_names = {"reserved", "kr_rows", "hn_cols", "ec", "ec_group", "my_col", "my_row"}},
        .hw_config = compute_hw,
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    // The full-grid multicast table is identical on every worker, so it is a common argument.
    reader_run_args.common_runtime_array_arg_values["h_mcast"] = h_mcast_args;
    writer_run_args.common_runtime_array_arg_values["h_rect"] =
        std::vector<uint32_t>(h_mcast_noc1_args.begin(), h_mcast_noc1_args.end());

    for (uint32_t y = 0; y < kgroups; ++y) {
        for (uint32_t x = 0; x < hgroups; ++x) {
            const CoreCoord core{x, origin_y + y};
            const uint32_t index = y * hgroups + x;
            const uint32_t group_index = (y % blocking.mgroup_rows) * hgroups + x;
            std::vector<uint32_t> peers;
            peers.reserve(2 * kgroups);
            for (uint32_t row = 0; row < kgroups; ++row) {
                const auto [vx, vy] = virtual_core(*device, x, origin_y + row);
                peers.push_back(vx);
                peers.push_back(vy);
            }
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {
                    {"kr_rows", blocking.kr_sizes[y]},
                    {"kstart", blocking.kr_starts[y]},
                    {"hstart", blocking.hn_starts[x]},
                    {"hn_cols", blocking.hn_sizes[x]},
                    {"ec", blocking.ec_sizes[index]},
                    {"out_col_start", blocking.ec_starts[index]},
                    {"ec_group", blocking.ec_group_sizes[group_index]},
                    {"jstart_group", blocking.ec_group_starts[group_index]},
                    {"my_col", x},
                    {"my_row", y},
                });
            reader_run_args.runtime_array_arg_values["peers"][core] = peers;
            reader_run_args.runtime_array_arg_values["x_mcast"][core] =
                rotating_mcast_args(*device, NOC::NOC_0, 0, origin_y + y, hgroups - 1, origin_y + y);
            const auto& group_rect = h_group_rect_args[y / blocking.mgroup_rows];
            reader_run_args.runtime_array_arg_values["h_group_rect"][core] =
                std::vector<uint32_t>(group_rect.begin(), group_rect.end());

            const auto [diag_x, diag_y] = virtual_core(*device, y, origin_y + y);
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {
                    {"kr", blocking.kr_sizes[y]},
                    {"kstart", blocking.kr_starts[y]},
                    {"hstart", blocking.hn_starts[x]},
                    {"hn", blocking.hn_sizes[x]},
                    {"ec", blocking.ec_sizes[index]},
                    {"jstart", blocking.ec_starts[index]},
                    {"ec_group", blocking.ec_group_sizes[group_index]},
                    {"jstart_group", blocking.ec_group_starts[group_index]},
                    {"my_col", x},
                    {"my_row", y},
                    {"root_row", x % kgroups},
                    {"row_agg_vx", diag_x},
                    {"row_agg_vy", diag_y},
                });
            writer_run_args.runtime_array_arg_values["peers"][core] = peers;

            AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values,
                core,
                {
                    {"reserved", 0u},
                    {"kr_rows", blocking.kr_sizes[y]},
                    {"hn_cols", blocking.hn_sizes[x]},
                    {"ec", blocking.ec_sizes[index]},
                    {"ec_group", blocking.ec_group_sizes[group_index]},
                    {"my_col", x},
                    {"my_row", y},
                });
        }
    }

    ProgramSpec spec{
        .name = "moe_fused_swiglu",
        .kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .semaphores = std::move(semaphores),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER, COMPUTE},
                    .target_nodes = all_cores,
                },
            },
    };

    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_fused_swiglu
