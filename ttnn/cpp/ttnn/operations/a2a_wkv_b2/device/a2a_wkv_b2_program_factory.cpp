// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "a2a_wkv_b2_program_factory.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <internal/fabric.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/indestructible.hpp>

#include "a2a_wkv_b2_planner.hpp"
#include "kernels/a2a_wkv_b2_args.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/kernel_lib/ccl/ccl_helpers_dataflow_host.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

using namespace tt::tt_metal;
using namespace ::a2a_wkv_b2;

namespace {

constexpr const char* kA2aKernelDir = "ttnn/cpp/ttnn/operations/a2a_wkv_b2/device/kernels/";

std::string a2a_kernel_path(const char* name) { return std::string(kA2aKernelDir) + name; }

using MeshStateKey = std::pair<int, std::vector<uint32_t>>;

MeshStateKey mesh_state_key(const distributed::MeshDevice& mesh_device) {
    const auto& shape = mesh_device.shape();
    std::vector<uint32_t> dims;
    dims.reserve(shape.dims());
    for (size_t i = 0; i < shape.dims(); ++i) {
        dims.push_back(shape[i]);
    }
    return {mesh_device.id(), std::move(dims)};
}

CBDescriptor a2a_cb(uint32_t index, DataType dtype, uint32_t page_size, uint32_t num_pages, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    };
}

// One SemaphoreDescriptor per (id, initial value, core type), its cores merged into rectangles (the fabric
// connection args add one single-core semaphore per tx core).
void merge_semaphores(ProgramDescriptor& desc) {
    using Key = std::tuple<uint32_t, uint32_t, tt::CoreType>;
    std::vector<Key> order;
    std::map<Key, std::vector<CoreRange>> ranges;
    for (const auto& sd : desc.semaphores) {
        const Key key{sd.id, sd.initial_value, sd.core_type};
        auto [it, inserted] = ranges.try_emplace(key);
        if (inserted) {
            order.push_back(key);
        }
        for (const auto& range : sd.core_ranges.ranges()) {
            it->second.push_back(range);
        }
    }
    ProgramDescriptor::SemaphoreDescriptors merged;
    for (const auto& key : order) {
        merged.push_back(SemaphoreDescriptor{
            .id = std::get<0>(key),
            .core_type = std::get<2>(key),
            .core_ranges = CoreRangeSet(ranges.at(key)).merge_ranges(),
            .initial_value = std::get<1>(key),
        });
    }
    desc.semaphores = std::move(merged);
}

}  // namespace

namespace {

std::map<MeshStateKey, MeshSemaphores>& mesh_semaphore_map() {
    static ttsl::Indestructible<std::map<MeshStateKey, MeshSemaphores>> cache;
    return cache.get();
}

}  // namespace

bool has_mesh_semaphores(const distributed::MeshDevice* mesh_device) {
    return mesh_semaphore_map().contains(mesh_state_key(*mesh_device));
}

const MeshSemaphores& get_mesh_semaphores(distributed::MeshDevice* mesh_device, uint32_t num_counters) {
    auto& map = mesh_semaphore_map();
    const auto key = mesh_state_key(*mesh_device);
    auto it = map.find(key);
    if (it == map.end()) {
        auto ready = ttnn::ccl::dataflow::make_ccl_semaphore(mesh_device, 0);
        auto done = ttnn::ccl::dataflow::make_ccl_semaphore(mesh_device, 0);
        it = map.emplace(key, MeshSemaphores{std::move(ready), std::move(done), {}}).first;
    }
    auto& counters = it->second.counters;
    while (counters.size() < num_counters) {
        counters.push_back(ttnn::ccl::dataflow::make_ccl_semaphore(mesh_device, 0));
    }
    return it->second;
}

ProgramDescriptor A2aWkvB2ProgramFactory::create_descriptor(
    const A2aWkvB2Params& attrs,
    const A2aWkvB2Inputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "a2a_wkv_b2: one program per mesh coordinate");
    TT_FATAL(
        cb::LAST < hal::get_num_dataflow_buffers(),
        "a2a_wkv_b2: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::LAST,
        hal::get_num_dataflow_buffers());
    const ttnn::MeshCoordinate& coord = *mesh_dispatch_coordinate;
    const Tensor& input = tensor_args.input_tensor;
    const Tensor& weight = tensor_args.weight;
    auto* mesh_device = input.device();
    const auto axis = static_cast<uint32_t>(attrs.cluster_axis);
    const uint32_t n = mesh_device->shape()[attrs.cluster_axis];

    const detail::Geometry geom = detail::make_geometry(input, weight, n);
    const auto num_links = static_cast<uint32_t>(attrs.num_links);
    const detail::RingPlan ring_plan = detail::solve_ring_plan(*mesh_device, axis, geom, num_links);
    const auto& streams = ring_plan.streams;
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    const detail::CorePlan core_plan = detail::plan_cores(grid, geom.H, static_cast<uint32_t>(streams.size()));
    const uint32_t heads_per_core = core_plan.heads_per_core;
    const MeshSemaphores& sems = get_mesh_semaphores(mesh_device, heads_per_core);
    TT_FATAL(sems.counters.size() >= heads_per_core, "a2a_wkv_b2: too few block counters for the plan");
    std::vector<uint32_t> counter_addrs;
    counter_addrs.reserve(heads_per_core);
    for (uint32_t i = 0; i < heads_per_core; ++i) {
        counter_addrs.push_back(static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(
            sems.counters[i])));  // smuggled-rta-ok: persistent per-mesh GlobalSemaphore
    }
    const auto sem_ready_addr = static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(
        sems.ready));  // smuggled-rta-ok: persistent per-mesh GlobalSemaphore
    const auto sem_done_addr = static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(
        sems.done));  // smuggled-rta-ok: persistent per-mesh GlobalSemaphore

    const detail::ChipPlan chip = detail::plan_chip(*mesh_device, coord, axis, geom, ring_plan, core_plan);
    const uint32_t r = chip.r;
    const auto my_node = mesh_device->get_fabric_node_id(coord);
    const CoreRangeSet& program_set = core_plan.program_set;

    ProgramDescriptor desc;
    // ---------------- CBs (uniform addresses on every program core) ----------------
    desc.cbs.push_back(a2a_cb(
        cb::TX_ADDRS,
        DataType::UINT32,
        detail::kAddrEntryBytes * geom.tiles_per_packet,
        ring_plan.max_stream_packets,
        program_set));
    desc.cbs.push_back(a2a_cb(cb::TX_META, DataType::UINT32, geom.meta_page_bytes, detail::kTxBuffers, program_set));
    desc.cbs.push_back(a2a_cb(cb::WEIGHT, DataType::BFLOAT8_B, geom.w_tile_bytes, geom.Kt * geom.Nt, program_set));
    desc.cbs.push_back(a2a_cb(
        cb::ATTN_RM,
        DataType::BFLOAT16,
        geom.attn_tile_bytes,
        detail::kAttnRmDepth * detail::kMtBlock * geom.Kt,
        program_set));
    desc.cbs.push_back(
        a2a_cb(cb::ATTN_TILED, DataType::BFLOAT16, geom.attn_tile_bytes, detail::kMtBlock * geom.Kt, program_set));
    desc.cbs.push_back(
        a2a_cb(cb::OUT, DataType::BFLOAT8_B, geom.out_tile_bytes, heads_per_core * geom.Mt * geom.Nt, program_set));
    desc.cbs.push_back(a2a_cb(
        cb::TX_STAGE,
        DataType::BFLOAT8_B,
        geom.out_tile_bytes,
        detail::kTxBuffers * detail::kTxBatch * geom.tiles_per_packet,
        program_set));

    // ---------------- worker tables ----------------
    std::vector<uint32_t> core_table(core_plan.table_size, 0u);
    auto table_index = [&](const CoreCoord& c) { return (c.y * grid.x) + c.x; };
    for (const auto& wa : chip.worker_assign) {
        TT_FATAL(
            wa.head_start <= table_word::FIELD_MASK && wa.num_heads <= table_word::FIELD_MASK,
            "a2a_wkv_b2: head index does not fit the table word");
        core_table[table_index(wa.core)] =
            (wa.head_start << table_word::HEAD_START_SHIFT) | (wa.num_heads << table_word::NUM_HEADS_SHIFT);
    }
    std::vector<uint32_t> reader_table = core_table;
    std::vector<uint32_t> writer_table = core_table;
    for (const auto& c : core_plan.worker_cores) {
        reader_table[table_index(c)] |= detail::noc1_bank_mask(c, grid, core_plan.worker_cores)
                                        << table_word::NOC_SHIFT;
        writer_table[table_index(c)] |= (detail::reads_on_noc1(c, grid) ? 0u : 1u) << table_word::NOC_SHIFT;
    }

    // ---------------- worker reader ----------------
    KernelDescriptor reader;
    reader.kernel_source = a2a_kernel_path("a2a_wkv_b2_reader.cpp");
    reader.core_ranges = core_plan.worker_set;
    reader.compile_time_args.assign(reader_ct::COUNT, 0u);
    reader.compile_time_args[reader_ct::CB_WEIGHT] = cb::WEIGHT;
    reader.compile_time_args[reader_ct::CB_ATTN_RM] = cb::ATTN_RM;
    reader.compile_time_args[reader_ct::KT] = geom.Kt;
    reader.compile_time_args[reader_ct::NT] = geom.Nt;
    reader.compile_time_args[reader_ct::MT] = geom.Mt;
    reader.compile_time_args[reader_ct::MT_BLOCK] = detail::kMtBlock;
    reader.compile_time_args[reader_ct::TOKENS] = geom.T;
    reader.compile_time_args[reader_ct::STICK_BYTES] = geom.stick_bytes;
    reader.compile_time_args[reader_ct::ATTN_PAGE_BYTES] = geom.attn_page_bytes;
    reader.compile_time_args[reader_ct::W_TILE_BYTES] = geom.w_tile_bytes;
    reader.compile_time_args[reader_ct::TILE_H] = tt::constants::TILE_HEIGHT;
    TensorAccessorArgs(input.buffer()).append_to(reader.compile_time_args);
    TensorAccessorArgs(weight.buffer()).append_to(reader.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(input.buffer());                 // reader_common::ATTN_ADDR
        common.push_back(weight.buffer());                // reader_common::W_ADDR
        common.push_back(static_cast<uint32_t>(grid.x));  // reader_common::GRID_X
        common.append(reader_table);                      // reader_common::TABLE
        uint32_t common_len = reader_common::TABLE + static_cast<uint32_t>(reader_table.size());

        // Local-head read gate.
        uint32_t n_remote = 0;
        std::optional<CoreCoord> gate_core;
        for (const auto& wa : chip.worker_assign) {
            if (wa.head_start / geom.hpc == r) {
                if (!gate_core.has_value()) {
                    gate_core = wa.core;
                }
            } else {
                ++n_remote;
            }
        }
        const uint32_t gate_k = detail::read_gate_k(n_remote);
        if (gate_k > 0 && n_remote < chip.worker_assign.size()) {
            const auto gate_sem = desc.find_available_semaphore_id(*gate_core, tt::CoreType::WORKER);
            TT_FATAL(gate_sem.has_value(), "a2a_wkv_b2: no free semaphore id on the gate core");
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = *gate_sem,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = CoreRangeSet(CoreRange(*gate_core, *gate_core)),
                .initial_value = 0,
            });
            const CoreCoord gv = mesh_device->worker_core_from_logical_core(*gate_core);
            reader.defines.emplace_back("A2A_READ_GATE_OFF", std::to_string(common_len + reader_gate::ROLES));
            reader.defines.emplace_back("A2A_READ_GATE_SEM", std::to_string(*gate_sem));
            std::vector<uint32_t> gate_block(reader_gate::ROLES, 0u);
            gate_block[reader_gate::NOC_X] = static_cast<uint32_t>(gv.x);
            gate_block[reader_gate::NOC_Y] = static_cast<uint32_t>(gv.y);
            gate_block[reader_gate::GATE_K] = gate_k;
            common.append(gate_block);
            std::vector<uint32_t> roles(core_table.size(), gate_role::NONE);
            for (const auto& wa : chip.worker_assign) {
                roles[table_index(wa.core)] = (wa.head_start / geom.hpc == r) ? gate_role::WAIT : gate_role::SIGNAL;
            }
            common.append(roles);
            common_len += reader_gate::ROLES + static_cast<uint32_t>(roles.size());
        }
        TT_FATAL(common_len <= detail::kMaxCommonRuntimeArgs, "a2a_wkv_b2: reader common args exceed the cap");
        reader.emplace_common_runtime_args(common);
    }
    reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    // ---------------- worker writer ----------------
    KernelDescriptor writer;
    writer.kernel_source = a2a_kernel_path("a2a_wkv_b2_writer.cpp");
    writer.core_ranges = core_plan.worker_set;
    writer.compile_time_args.assign(writer_ct::COUNT, 0u);
    writer.compile_time_args[writer_ct::CB_OUT] = cb::OUT;
    writer.compile_time_args[writer_ct::MT] = geom.Mt;
    writer.compile_time_args[writer_ct::NT] = geom.Nt;
    writer.compile_time_args[writer_ct::MT_BLOCK] = detail::kMtBlock;
    writer.compile_time_args[writer_ct::HEADS_PER_CHIP] = geom.hpc;
    writer.compile_time_args[writer_ct::RING_SIZE] = n;
    writer.compile_time_args[writer_ct::OUT_TILE_BYTES] = geom.out_tile_bytes;
    TensorAccessorArgs(output.buffer()).append_to(writer.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(output.buffer());                           // writer_common::OUT_ADDR
        common.push_back(r);                                         // writer_common::MY_POS
        common.push_back(static_cast<uint32_t>(grid.x));             // writer_common::GRID_X
        common.push_back(writer_common::COUNTERS + heads_per_core);  // writer_common::TABLE_BASE
        common.append(counter_addrs);                                // writer_common::COUNTERS
        common.append(writer_table);
        TT_FATAL(
            writer_common::COUNTERS + heads_per_core + writer_table.size() <= detail::kMaxCommonRuntimeArgs,
            "a2a_wkv_b2: writer common args exceed the cap");
        writer.emplace_common_runtime_args(common);
    }
    writer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    // ---------------- worker compute ----------------
    KernelDescriptor compute;
    compute.kernel_source = a2a_kernel_path("a2a_wkv_b2_compute.cpp");
    compute.core_ranges = core_plan.worker_set;
    compute.compile_time_args.assign(compute_ct::COUNT, 0u);
    compute.compile_time_args[compute_ct::CB_ATTN_RM] = cb::ATTN_RM;
    compute.compile_time_args[compute_ct::CB_ATTN_TILED] = cb::ATTN_TILED;
    compute.compile_time_args[compute_ct::CB_WEIGHT] = cb::WEIGHT;
    compute.compile_time_args[compute_ct::CB_OUT] = cb::OUT;
    compute.compile_time_args[compute_ct::KT] = geom.Kt;
    compute.compile_time_args[compute_ct::NT] = geom.Nt;
    compute.compile_time_args[compute_ct::MT] = geom.Mt;
    compute.compile_time_args[compute_ct::MT_BLOCK] = detail::kMtBlock;
    compute.common_runtime_args.reserve(compute_common::TABLE + core_table.size());
    compute.common_runtime_args.push_back(static_cast<uint32_t>(grid.x));  // compute_common::GRID_X
    compute.common_runtime_args.insert(compute.common_runtime_args.end(), core_table.begin(), core_table.end());
    compute.config = attrs.compute_config;

    // ---------------- fabric_tx reader ----------------
    KernelDescriptor tx_reader;
    tx_reader.kernel_source = a2a_kernel_path("a2a_wkv_b2_tx_reader.cpp");
    tx_reader.core_ranges = core_plan.tx_set;
    tx_reader.compile_time_args.assign(tx_reader_ct::COUNT, 0u);
    tx_reader.compile_time_args[tx_reader_ct::CB_TX_STAGE] = cb::TX_STAGE;
    tx_reader.compile_time_args[tx_reader_ct::CB_OUT] = cb::OUT;
    tx_reader.compile_time_args[tx_reader_ct::MT] = geom.Mt;
    tx_reader.compile_time_args[tx_reader_ct::NT] = geom.Nt;
    tx_reader.compile_time_args[tx_reader_ct::MT_BLOCK] = detail::kMtBlock;
    tx_reader.compile_time_args[tx_reader_ct::TILES_PER_PACKET] = geom.tiles_per_packet;
    tx_reader.compile_time_args[tx_reader_ct::TILE_BYTES] = geom.out_tile_bytes;
    tx_reader.compile_time_args[tx_reader_ct::TX_BATCH] = detail::kTxBatch;
    tx_reader.compile_time_args[tx_reader_ct::MAX_STREAM_HEADS] = ring_plan.max_stream_heads;
    tx_reader.compile_time_args[tx_reader_ct::CB_TX_META] = cb::TX_META;
    tx_reader.compile_time_args[tx_reader_ct::POLL_STRIDE] = geom.l1_alignment;
    tx_reader.compile_time_args[tx_reader_ct::READY_ORDER] = 1u;
    tx_reader.config = ReaderConfigDescriptor{};

    // ---------------- fabric_tx writer ----------------
    KernelDescriptor tx_writer;
    tx_writer.kernel_source = a2a_kernel_path("a2a_wkv_b2_tx_writer.cpp");
    tx_writer.core_ranges = core_plan.tx_set;
    tx_writer.compile_time_args.assign(tx_writer_ct::COUNT, 0u);
    tx_writer.compile_time_args[tx_writer_ct::CB_TX_STAGE] = cb::TX_STAGE;
    tx_writer.compile_time_args[tx_writer_ct::MT] = geom.Mt;
    tx_writer.compile_time_args[tx_writer_ct::NT] = geom.Nt;
    tx_writer.compile_time_args[tx_writer_ct::MT_BLOCK] = detail::kMtBlock;
    tx_writer.compile_time_args[tx_writer_ct::TILES_PER_PACKET] = geom.tiles_per_packet;
    tx_writer.compile_time_args[tx_writer_ct::TILE_BYTES] = geom.out_tile_bytes;
    tx_writer.compile_time_args[tx_writer_ct::RING_SIZE] = n;
    tx_writer.compile_time_args[tx_writer_ct::L1_ALIGN_BYTES] = geom.l1_alignment;
    tx_writer.compile_time_args[tx_writer_ct::TX_BATCH] = detail::kTxBatch;
    tx_writer.compile_time_args[tx_writer_ct::CB_TX_ADDRS] = cb::TX_ADDRS;
    tx_writer.compile_time_args[tx_writer_ct::CB_TX_META] = cb::TX_META;
    TensorAccessorArgs(output.buffer()).append_to(tx_writer.compile_time_args);
    {
        // The same on every tx core of this chip.
        static_assert(
            tx_writer_common::OUT_ADDR == 0 && tx_writer_common::MY_POS == 1 && tx_writer_common::SEM_READY_ADDR == 2 &&
                tx_writer_common::SEM_DONE_ADDR == 3 && tx_writer_common::COUNT == 4,
            "a2a_wkv_b2: tx writer common args out of sync with the args header");
        tx_writer.emplace_common_runtime_args({output.buffer(), r, sem_ready_addr, sem_done_addr});
    }
    for (const auto& [name, value] :
         tt::tt_metal::internal::get_fabric_kernel_defines(tt::tt_fabric::FabricApiType::Linear)) {
        tx_writer.defines.emplace_back(name, value);
    }
    tx_writer.config = WriterConfigDescriptor{};

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    desc.kernels.push_back(std::move(tx_reader));
    desc.kernels.push_back(std::move(tx_writer));
    TT_FATAL(desc.kernels.size() == kernel_index::COUNT, "a2a_wkv_b2: kernel order out of sync with the args header");

    // Per stream: tx reader and tx writer per-core args (the writer's fabric connection block first).
    TT_FATAL(chip.connections.size() == streams.size(), "a2a_wkv_b2: one fabric connection per stream");
    for (size_t i = 0; i < streams.size(); ++i) {
        const detail::Stream& s = streams[i];
        const CoreCoord& tx_core = core_plan.tx_cores[i];
        const uint32_t d = detail::ring_dst(r, s.offset, n, chip.ring);
        const auto dst_node = mesh_device->get_fabric_node_id(detail::coord_with(coord, axis, d));
        const auto peer = detail::peer_key(s, ring_plan, n);
        const auto peer_it = std::find_if(streams.begin(), streams.end(), [&](const detail::Stream& t) {
            return std::make_tuple(t.dir, t.link, t.slot) == peer;
        });
        TT_FATAL(peer_it != streams.end(), "a2a_wkv_b2: stream has no peer on its destination");
        const CoreCoord peer_virt =
            mesh_device->worker_core_from_logical_core(core_plan.tx_cores[peer_it - streams.begin()]);
        const auto num_heads = static_cast<uint32_t>(s.heads.size());

        std::vector<uint32_t> reader_args(tx_reader_rt::HEADS + (num_heads * tx_reader_head::COUNT), 0u);
        reader_args[tx_reader_rt::NUM_HEADS] = num_heads;
        for (uint32_t j = 0; j < num_heads; ++j) {
            const auto& [wcore, hi] = chip.head_owner.at((d * geom.hpc) + s.heads[j]);
            const CoreCoord wv = mesh_device->worker_core_from_logical_core(wcore);
            const uint32_t base = tx_reader_rt::HEADS + (j * tx_reader_head::COUNT);
            reader_args[base + tx_reader_head::WORKER_NOC_X] = static_cast<uint32_t>(wv.x);
            reader_args[base + tx_reader_head::WORKER_NOC_Y] = static_cast<uint32_t>(wv.y);
            reader_args[base + tx_reader_head::HEAD_IDX] = hi;
            reader_args[base + tx_reader_head::COUNTER_ADDR] = counter_addrs.at(hi);
        }
        desc.kernels[kernel_index::TX_READER].runtime_args.emplace_back(tx_core, std::move(reader_args));

        const auto& [nbr_node, phys_link] = chip.connections[i];
        const std::vector<uint32_t> conn_args = ttnn::ccl::dataflow::build_ccl_fabric_rt_args(
            *mesh_device, my_node, nbr_node, phys_link, desc, tx_core, /*is_forward=*/true);

        std::vector<uint32_t> fixed(tx_writer_rt::COUNT, 0u);
        fixed[tx_writer_rt::DST_MESH_ID] = static_cast<uint32_t>(*dst_node.mesh_id);
        fixed[tx_writer_rt::DST_CHIP_ID] = static_cast<uint32_t>(dst_node.chip_id);
        fixed[tx_writer_rt::PEER_NOC_X] = static_cast<uint32_t>(peer_virt.x);
        fixed[tx_writer_rt::PEER_NOC_Y] = static_cast<uint32_t>(peer_virt.y);
        fixed[tx_writer_rt::NUM_HEADS] = num_heads;

        std::vector<uint32_t> writer_args;
        writer_args.reserve(conn_args.size() + tx_writer_rt::COUNT + num_heads);
        writer_args.insert(writer_args.end(), conn_args.begin(), conn_args.end());
        writer_args.insert(writer_args.end(), fixed.begin(), fixed.end());
        writer_args.insert(writer_args.end(), s.heads.begin(), s.heads.end());
        desc.kernels[kernel_index::TX_WRITER].runtime_args.emplace_back(tx_core, std::move(writer_args));
    }

    merge_semaphores(desc);
    return desc;
}

A2aWkvB2MeshWorkloadFactory::cached_mesh_workload_t A2aWkvB2MeshWorkloadFactory::create_mesh_workload(
    const A2aWkvB2Params& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const A2aWkvB2Inputs& tensor_args,
    Tensor& output) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    // The programs hold the miss's addresses; the first hit writes and sets the record.
    auto last_written = std::make_shared<std::optional<WrittenAddresses>>();
    for (const auto& coord : tensor_coords.coords()) {
        Program program{A2aWkvB2ProgramFactory::create_descriptor(attrs, tensor_args, output, coord)};
        shared_variables_t sv{
            .reader = std::ref(GetCommonRuntimeArgs(program, kernel_index::READER)),
            .writer = std::ref(GetCommonRuntimeArgs(program, kernel_index::WRITER)),
            .tx_writer = std::ref(GetCommonRuntimeArgs(program, kernel_index::TX_WRITER)),
            .last_written = last_written,
        };
        const ttnn::MeshCoordinateRange range(coord);
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(sv));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void A2aWkvB2MeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const A2aWkvB2Params& /*attrs*/,
    const A2aWkvB2Inputs& tensor_args,
    Tensor& output) {
    // The key (attributes + tensor specs) pins every compile-time arg, CB, table, gate block, head list and
    // fabric connection; the semaphore addresses are per-mesh state. Only the tensor addresses move, and every
    // one of them is a common arg.
    if (cached_workload.shared_variables.empty()) {
        return;
    }
    const WrittenAddresses call{
        .attn = static_cast<uint32_t>(tensor_args.input_tensor.buffer()->address()),
        .w = static_cast<uint32_t>(tensor_args.weight.buffer()->address()),
        .out = static_cast<uint32_t>(output.buffer()->address()),
    };
    auto& record = *cached_workload.shared_variables.begin()->second.last_written;
    if (record == call) {
        return;
    }
    record.reset();
    for (auto& [range, sv] : cached_workload.shared_variables) {
        sv.reader.get()[reader_common::ATTN_ADDR] = call.attn;
        sv.reader.get()[reader_common::W_ADDR] = call.w;
        sv.writer.get()[writer_common::OUT_ADDR] = call.out;
        sv.tx_writer.get()[tx_writer_common::OUT_ADDR] = call.out;
    }
    record = call;
}

}  // namespace ttnn::operations::a2a_wkv_b2
