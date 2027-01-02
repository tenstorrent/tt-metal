// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp"
#include "indexer_score_host_common.hpp"

namespace ttnn::operations::experimental::indexer_score::program::detail {

// Full 4x4 mesh only. Chip numbers here are row-major coordinates, independent of K tensor order.
// Each cylinder edge carries at most two cycles, one link each. The torus cycles are
// edge-disjoint, so each stripes its bands over both links. Transpose when only rows wrap.
constexpr uint32_t side = 4;
using Cycle = std::array<uint32_t, side * side>;
constexpr std::array<Cycle, 3> cylinder{{
    {0, 3, 2, 1, 5, 9, 8, 11, 15, 12, 13, 14, 10, 6, 7, 4},
    {0, 1, 2, 6, 10, 11, 8, 12, 15, 14, 13, 9, 5, 4, 7, 3},
    {0, 1, 5, 6, 2, 3, 7, 11, 15, 14, 10, 9, 13, 12, 8, 4},
}};
constexpr std::array<Cycle, 2> torus{{
    {0, 3, 2, 1, 13, 14, 15, 12, 8, 11, 7, 6, 10, 9, 5, 4},
    {0, 12, 13, 9, 8, 4, 7, 3, 15, 11, 10, 14, 2, 6, 5, 1},
}};

struct BandPlan {
    static constexpr uint32_t ranks = std::tuple_size_v<Cycle>;
    static uint32_t index(const MeshCoordinate& chip) { return chip[0] * side + chip[1]; }
    static MeshCoordinate coord(uint32_t i) { return MeshCoordinate(i / side, i % side); }

    struct Port {
        uint32_t downstream;
        uint32_t link;
        CoreCoord core;
        CoreCoord noc;
    };
    struct Chip {
        std::vector<Port> ports;                 // (ring, direction, link), matching the consumer's semaphore order
        std::array<uint32_t, ranks> arrivals{};  // one byte of tensor rank per ring
    };
    std::array<Chip, ranks> chips;
    uint32_t rings;
    uint32_t links_per_direction;
    uint32_t pages_per_band;
    uint32_t pages_per_packet;
    uint32_t banks;
    CoreRangeSet cores;

    uint32_t worker_count() const { return 2 * rings * links_per_direction; }

    // Each port takes the closest still-free worker on the Ethernet-facing row or reserved column.
    // Exchange the actual translated addresses so peer signals also work on harvested chips.
    void place_ports(MeshDevice& mesh, const std::vector<CoreCoord>& workers) {
        namespace ccl = ttnn::operations::ccl::common;
        namespace Device = tt::tt_metal::experimental::Device;
        constexpr auto noc = tt::tt_metal::NOC::NOC_0;
        const uint32_t words = 4 * worker_count();
        const auto records = ccl::exchange_chip_records(
            mesh, ccl::mesh_distributed_context(mesh), words, [&](const MeshCoordinate& chip) {
                auto* device = tt::tt_metal::internal::get_device(mesh, chip);
                auto available = workers;
                ccl::RecordWriter record(words);
                for (const auto& port : chips[index(chip)].ports) {
                    const auto eth = tt::tt_fabric::get_forwarding_eth_core(
                        mesh,
                        mesh.get_fabric_node_id(chip),
                        mesh.get_fabric_node_id(coord(port.downstream)),
                        port.link);
                    const auto nearest = Device::get_closest_worker_to_eth_core(*device, eth, noc).logical_coord;
                    const auto distance = [&](const CoreCoord& core) {
                        return core == nearest ? 0u : Device::get_worker_noc_hop_distance(device, core, nearest, noc);
                    };
                    const auto best = std::ranges::min_element(available, {}, distance);
                    record.put_core(*best);
                    record.put_core(device->worker_core_from_logical_core(*best));
                    available.erase(best);
                }
                return record.finish();
            });
        for (uint32_t i = 0; i < ranks; ++i) {
            ccl::RecordReader record(records.at(i));
            for (auto& port : chips[i].ports) {
                port.core = record.get_core();
                port.noc = record.get_core();
            }
        }
    }

    static std::optional<BandPlan> make(
        const FusedRingConfig& fused, const Tensor& local, uint32_t band_pages, bool row_ports) {
        auto& mesh = *local.device();
        const auto config = tt::tt_fabric::GetFabricConfig(mesh);
        const bool wrap_rows = ttnn::ccl::get_axis_topology(local, config, 0) == tt::tt_fabric::Topology::Ring;
        const bool wrap_cols = ttnn::ccl::get_axis_topology(local, config, 1) == tt::tt_fabric::Topology::Ring;
        const bool both = wrap_rows && wrap_cols;
        const uint32_t links_per_cycle = both ? 2 : 1;
        const uint32_t banks = mesh.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const uint32_t max_pages =
            tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / local.mesh_buffer().aligned_page_size();
        // One packet is a run within one bank of one score band. The opposite rank splits
        // every bank row evenly between the two directions.
        if ((!wrap_rows && !wrap_cols) || banks % (2 * links_per_cycle) != 0 || band_pages == 0 ||
            band_pages % banks != 0 || max_pages == 0) {
            return std::nullopt;
        }
        const std::span<const Cycle> cycles = both ? std::span<const Cycle>(torus) : std::span<const Cycle>(cylinder);
        BandPlan plan;
        plan.rings = cycles.size();
        plan.links_per_direction = links_per_cycle;
        plan.banks = banks;
        plan.pages_per_band = band_pages;
        plan.pages_per_packet = std::min(band_pages / banks, max_pages);
        while ((band_pages / banks) % plan.pages_per_packet != 0) {
            --plan.pages_per_packet;
        }

        // Convert position to chip, then chip to tensor rank. Local comes first, followed by
        // the two sources at each hop, with the opposite source listed only once.
        const auto transpose = [](uint32_t i) { return (i % side) * side + i / side; };
        for (uint32_t r = 0; r < plan.rings; ++r) {
            const auto physical = [&](uint32_t p) {
                const auto i = cycles[r][p % ranks];
                return wrap_cols ? i : transpose(i);
            };
            for (uint32_t p = 0; p < ranks; ++p) {
                const auto i = physical(p);
                auto& chip = plan.chips[i];
                for (uint32_t w = 0; w < ranks; ++w) {
                    const auto src = physical(w % 2 == 0 ? p + w / 2 : p + ranks - (w + 1) / 2);
                    chip.arrivals[w] |= (fused.column_major ? transpose(src) : src) << (8 * r);
                }
                for (const auto next : {physical(p + 1), physical(p + ranks - 1)}) {
                    const auto links = tt::tt_fabric::get_forwarding_link_indices(
                        mesh, mesh.get_fabric_node_id(coord(i)), mesh.get_fabric_node_id(coord(next)));
                    const uint32_t used = std::ranges::count(chip.ports, next, &Port::downstream);
                    if (links.size() < fused.num_links || used + plan.links_per_direction > links.size()) {
                        return std::nullopt;
                    }
                    for (uint32_t l = 0; l < plan.links_per_direction; ++l) {
                        chip.ports.push_back({next, links[used + l], {}, {}});
                    }
                }
            }
        }

        const auto grid = mesh.compute_with_storage_grid_size();
        std::vector<CoreCoord> workers;
        const uint32_t half = plan.worker_count() / 2;
        for (uint32_t i = 0; i < plan.worker_count(); ++i) {
            const auto along = i < half ? i : (row_ports ? grid.x : grid.y) - plan.worker_count() + i;
            workers.push_back(row_ports ? CoreCoord{along, 0} : CoreCoord{grid.x - 1, along});
        }
        plan.cores = CoreRangeSet(workers);
        const auto subdevice = fused.ag_sub_device_id.value_or(mesh.get_sub_device_ids().at(0));
        if (!mesh.worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice).contains(plan.cores)) {
            return std::nullopt;
        }
        // Callers may have scoped their semaphores to the single ring's reserved column.
        if (!fused.semaphore_covers(0, plan.cores) || !fused.semaphore_covers(1, plan.cores)) {
            return std::nullopt;
        }
        plan.place_ports(mesh, workers);
        return plan;
    }

    void append(
        tt::tt_metal::ProgramDescriptor& desc,
        const operation_attributes_t& args,
        const tensor_args_t& tensors,
        const MeshCoordinate& chip_coord,
        uint32_t valid_pages,
        const std::string& kernel_dir,
        uint32_t first_semaphore,
        const std::vector<CoreCoord>& receivers) const {
        using tt::tt_metal::CBDescriptor;
        using tt::tt_metal::CBFormatDescriptor;
        using tt::tt_metal::DataMovementConfigDescriptor;
        using tt::tt_metal::DataMovementProcessor;
        using tt::tt_metal::KernelDescriptor;
        using tt::tt_metal::NOC;
        const auto& local = *tensors.k_local;
        const auto& scratch = tensors.k;
        const auto& sems = args.fused_ring->ag_semaphore;
        auto& mesh = *local.device();
        const uint32_t page_bytes = local.mesh_buffer().aligned_page_size();
        // Keep one row of bank runs in flight. With two links per direction, batches
        // of three avoid both premature read barriers and long waits for the sender.
        const uint32_t batch = std::max(3u, banks / (2 * links_per_direction));
        constexpr uint32_t meta_bytes = 64;
        auto cb = [&](uint8_t id, uint32_t pages, uint32_t size, tt::DataFormat format) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = pages * size,
                .core_ranges = cores,
                .format_descriptors = {
                    {CBFormatDescriptor{.buffer_index = id, .data_format = format, .page_size = size}}}});
        };
        cb(tt::CBIndex::c_0, banks * pages_per_packet, page_bytes, matmul_input_format(local));
        cb(tt::CBIndex::c_1, 1, meta_bytes, tt::DataFormat::UInt32);
        cb(tt::CBIndex::c_2, 1, meta_bytes, tt::DataFormat::UInt32);

        KernelDescriptor reader{}, sender{};
        reader.kernel_source = kernel_dir + "ring_indexer_gather_reader.cpp";
        sender.kernel_source = kernel_dir + "ring_indexer_gather_sender.cpp";
        reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
        sender.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
        const auto add_accessor = [](KernelDescriptor& kernel, const Tensor& t) {
            tt::tt_metal::TensorAccessorArgs(t.mesh_tensor()).append_to(kernel.compile_time_args);
        };
        const auto slab_rows = args.block_cyclic->chunk_local;
        for (auto* k : {&reader, &sender}) {
            k->core_ranges = cores;
            k->named_compile_time_args = {
                {"cb_data", tt::CBIndex::c_0},
                {"cb_meta", k == &reader ? tt::CBIndex::c_1 : tt::CBIndex::c_2},
                {"banks", banks},
                {"batch", batch},
                {"page_bytes", page_bytes},
                {"packet_pages", pages_per_packet},
                {"band_pages", pages_per_band},
                {"rings", rings},
                {"links", links_per_direction},
                {"hops", ranks / 2},
                {"shard_pages", cache_slot_pages(local)},
                {"slab_pages",
                 (slab_rows / tt::constants::TILE_HEIGHT) * (local.logical_shape()[3] / tt::constants::TILE_WIDTH)},
                {"slab_rows", slab_rows * ranks},
                {"prefix_metadata", tensors.has_chunk_start_metadata()}};
            add_accessor(*k, scratch);
            add_accessor(*k, tensors.has_chunk_start_metadata() ? *tensors.chunk_start_idx_tensor : scratch);
        }
        add_accessor(reader, local);
        add_accessor(reader, tensors.has_cache_slot_metadata() ? *tensors.cache_batch_idx_tensor : scratch);
        reader.named_compile_time_args.emplace_back(
            "cache_slots", tensors.has_cache_slot_metadata() ? local.logical_shape()[0] : 0u);
        sender.named_compile_time_args.emplace_back("receivers", receivers.size());
        sender.named_compile_time_args.emplace_back("first_semaphore", first_semaphore);

        // Tensor bindings are owned by the indexer descriptor, including trace metadata.
        KernelDescriptor::RTArgList common;
        common.push_back(scratch.mesh_tensor());
        common.push_back(static_cast<uint32_t>(sems[1].address()));
        common.push_back(static_cast<uint32_t>(sems[0].address()));
        common.push_back(valid_pages);
        if (tensors.has_chunk_start_metadata()) {
            common.push_back(tensors.chunk_start_idx_tensor->mesh_tensor());
        } else {
            common.push_back(0u);
        }
        auto reader_args = common;
        reader_args.push_back(local.mesh_tensor());
        reader_args.push_back(args.cache_batch_idx.value_or(0u) * cache_slot_pages(local));
        reader_args.push_back(args.index_cache_num_layers);
        reader_args.push_back(args.index_cache_layer_idx);
        if (tensors.has_cache_slot_metadata()) {
            reader_args.push_back(tensors.cache_batch_idx_tensor->mesh_tensor());
        } else {
            reader_args.push_back(0u);
        }
        reader.emplace_common_runtime_args(reader_args);
        for (const auto& core : receivers) {
            common.push_back(uint32_t(core.x));
            common.push_back(uint32_t(core.y));
        }
        sender.emplace_common_runtime_args(common);

        // Keep descriptor construction in core order so every chip has identical semaphore
        // allocation and the descriptor adapter can merge their programs.
        const auto& chip = chips[index(chip_coord)];
        for (const auto& core : corerange_to_cores(cores, std::nullopt, true)) {
            const auto it = std::ranges::find(chip.ports, core, &Port::core);
            TT_ASSERT(it != chip.ports.end());
            const uint32_t port = it - chip.ports.begin();
            const uint32_t direction = (port / links_per_direction) % 2;
            const uint32_t ring = port / (2 * links_per_direction);
            std::vector<uint32_t> rt{port};
            for (uint32_t hop = 0; hop < ranks / 2; ++hop) {
                const auto arrival = hop == 0 ? 0 : 2 * hop - 1 + direction;
                rt.push_back((chip.arrivals[arrival] >> (8 * ring)) & 0xff);
            }
            reader.runtime_args.emplace_back(core, rt);
            const auto& peer = chips[it->downstream].ports;
            // Signal the opposite worker to start, then write data to the same-direction worker.
            const auto reverse = direction == 0 ? port + links_per_direction : port - links_per_direction;
            const auto start = peer[reverse].noc;
            const auto arrive = peer[port].noc;
            const auto dest = mesh.get_fabric_node_id(coord(it->downstream));
            rt.insert(
                rt.end(),
                {uint32_t(start.x),
                 uint32_t(start.y),
                 uint32_t(arrive.x),
                 uint32_t(arrive.y),
                 uint32_t(*dest.mesh_id),
                 dest.chip_id});
            tt::tt_fabric::append_fabric_connection_rt_args(
                mesh, mesh.get_fabric_node_id(chip_coord), dest, it->link, desc, core, rt);
            sender.runtime_args.emplace_back(core, std::move(rt));
        }
        desc.kernels.push_back(std::move(reader));
        desc.kernels.push_back(std::move(sender));
    }
};

}  // namespace ttnn::operations::experimental::indexer_score::program::detail
