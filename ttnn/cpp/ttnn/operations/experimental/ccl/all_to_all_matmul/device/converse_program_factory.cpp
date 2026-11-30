// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "converse_program_factory.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <internal/fabric.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt_stl/indestructible.hpp>

#include "converse_planner.hpp"
#include "kernels/converse_args.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/per_device_program_merge.hpp"

namespace ttnn::operations::experimental::ccl::all_to_all_matmul {

using namespace tt::tt_metal;
// The kernels' arg names, qualified: the forward factory's `using namespace ::all_to_all_matmul` shares the unity TU.
namespace cv = ::all_to_all_matmul_converse;

namespace {

constexpr const char* kConverseKernelDir = "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_matmul/device/kernels/";

std::string converse_kernel_path(const char* name) { return std::string(kConverseKernelDir) + name; }

using MeshStateKey = std::pair<int, std::vector<uint32_t>>;

MeshStateKey mesh_state_key(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto& shape = mesh_device.shape();
    std::vector<uint32_t> dims;
    dims.reserve(shape.dims());
    for (size_t i = 0; i < shape.dims(); ++i) {
        dims.push_back(shape[i]);
    }
    return {mesh_device.id(), std::move(dims)};
}

std::map<MeshStateKey, ConverseMeshSemaphores>& converse_semaphore_map() {
    static ttsl::Indestructible<std::map<MeshStateKey, ConverseMeshSemaphores>> cache;
    return cache.get();
}

std::mutex& converse_semaphore_mutex() {
    static ttsl::Indestructible<std::mutex> mutex;
    return mutex.get();
}

// A GlobalSemaphore on every worker core of the mesh's first sub-device.
GlobalSemaphore make_mesh_semaphore(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const auto sub_device = mesh_device->get_sub_device_ids().at(0);
    const auto cores = mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device);
    return ttnn::global_semaphore::create_global_semaphore(mesh_device, cores, 0);
}

uint32_t semaphore_address(const GlobalSemaphore& sem) {
    return static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(sem));
}

CBDescriptor converse_cb(
    uint32_t index, DataType dtype, uint32_t page_size, uint32_t num_pages, const CoreRangeSet& cores) {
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

// What every chip's program shares: the geometry, the ring plan (a fabric walk over every chip) and the core plan.
struct ConverseMeshPlan {
    converse::Geometry geom;
    converse::RingPlan ring_plan;
    converse::CorePlan core_plan;
};

// The program of the chip at `coord`.
ProgramDescriptor build_converse_chip_program(
    const AllToAllMatmulParams& attrs,
    const AllToAllMatmulInputs& tensor_args,
    Tensor& output,
    const ConverseMeshPlan& mesh_plan,
    const ConverseMeshSemaphores& sems,
    const ttnn::MeshCoordinate& coord) {
    const Tensor& input = tensor_args.input;
    const Tensor& weight = tensor_args.weight;
    auto* mesh_device = input.device();
    const uint32_t axis = attrs.cluster_axis;
    const converse::Geometry& geom = mesh_plan.geom;
    const converse::RingPlan& ring_plan = mesh_plan.ring_plan;
    const converse::CorePlan& core_plan = mesh_plan.core_plan;
    const uint32_t n = geom.n;
    const auto& streams = ring_plan.streams;
    const CoreCoord grid = core_plan.grid;
    const uint32_t heads_per_core = core_plan.heads_per_core;
    const std::vector<uint32_t> counter_addrs(sems.counter_addrs.begin(), sems.counter_addrs.begin() + heads_per_core);

    const converse::ChipPlan chip = converse::plan_chip(*mesh_device, coord, axis, geom, ring_plan, core_plan);
    const uint32_t r = chip.r;
    const auto my_node = mesh_device->get_fabric_node_id(coord);
    const CoreRangeSet& program_set = core_plan.program_set;

    ProgramDescriptor desc;
    // ---------------- CBs (the same on every program core of every chip) ----------------
    desc.cbs.push_back(converse_cb(
        cv::cb::TX_ADDRS,
        DataType::UINT32,
        converse::kAddrEntryBytes * geom.tiles_per_packet,
        ring_plan.max_stream_packets,
        program_set));
    desc.cbs.push_back(
        converse_cb(cv::cb::TX_META, DataType::UINT32, geom.meta_page_bytes, converse::kTxBuffers, program_set));
    desc.cbs.push_back(
        converse_cb(cv::cb::WEIGHT, DataType::BFLOAT8_B, geom.w_tile_bytes, geom.Kt * geom.Nt, program_set));
    desc.cbs.push_back(converse_cb(
        cv::cb::ATTN_RM,
        DataType::BFLOAT16,
        geom.attn_tile_bytes,
        converse::kAttnRmDepth * converse::kMtBlock * geom.Kt,
        program_set));
    desc.cbs.push_back(converse_cb(
        cv::cb::ATTN_TILED, DataType::BFLOAT16, geom.attn_tile_bytes, converse::kMtBlock * geom.Kt, program_set));
    desc.cbs.push_back(converse_cb(
        cv::cb::OUT, DataType::BFLOAT8_B, geom.out_tile_bytes, heads_per_core * geom.Mt * geom.Nt, program_set));
    desc.cbs.push_back(converse_cb(
        cv::cb::TX_STAGE,
        DataType::BFLOAT8_B,
        geom.out_tile_bytes,
        converse::kTxBuffers * converse::kTxBatch * geom.tiles_per_packet,
        program_set));

    // ---------------- worker tables ----------------
    std::vector<uint32_t> core_table(core_plan.table_size, 0u);
    auto table_index = [&](const CoreCoord& c) { return (c.y * grid.x) + c.x; };
    for (const auto& wa : chip.worker_assign) {
        TT_FATAL(
            wa.head_start <= cv::table_word::FIELD_MASK && wa.num_heads <= cv::table_word::FIELD_MASK,
            "all_to_all_matmul (converse): head index does not fit the table word");
        core_table[table_index(wa.core)] =
            (wa.head_start << cv::table_word::HEAD_START_SHIFT) | (wa.num_heads << cv::table_word::NUM_HEADS_SHIFT);
    }
    std::vector<uint32_t> reader_table = core_table;
    std::vector<uint32_t> writer_table = core_table;
    for (const auto& c : core_plan.worker_cores) {
        reader_table[table_index(c)] |= converse::noc1_bank_mask(c, grid, core_plan.worker_cores)
                                        << cv::table_word::NOC_SHIFT;
        writer_table[table_index(c)] |= (converse::reads_on_noc1(c, grid) ? 0u : 1u) << cv::table_word::NOC_SHIFT;
    }

    // ---------------- worker reader ----------------
    KernelDescriptor reader;
    reader.kernel_source = converse_kernel_path("converse_reader.cpp");
    reader.core_ranges = core_plan.worker_set;
    reader.compile_time_args.assign(cv::reader_ct::COUNT, 0u);
    reader.compile_time_args[cv::reader_ct::CB_WEIGHT] = cv::cb::WEIGHT;
    reader.compile_time_args[cv::reader_ct::CB_ATTN_RM] = cv::cb::ATTN_RM;
    reader.compile_time_args[cv::reader_ct::KT] = geom.Kt;
    reader.compile_time_args[cv::reader_ct::NT] = geom.Nt;
    reader.compile_time_args[cv::reader_ct::MT] = geom.Mt;
    reader.compile_time_args[cv::reader_ct::MT_BLOCK] = converse::kMtBlock;
    reader.compile_time_args[cv::reader_ct::TOKENS] = geom.T;
    reader.compile_time_args[cv::reader_ct::STICK_BYTES] = geom.stick_bytes;
    reader.compile_time_args[cv::reader_ct::ATTN_PAGE_BYTES] = geom.attn_page_bytes;
    reader.compile_time_args[cv::reader_ct::W_TILE_BYTES] = geom.w_tile_bytes;
    reader.compile_time_args[cv::reader_ct::TILE_H] = tt::constants::TILE_HEIGHT;
    TensorAccessorArgs(*input.buffer()).append_to(reader.compile_time_args);
    TensorAccessorArgs(*weight.buffer()).append_to(reader.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(input.buffer());                 // cv::reader_common::ATTN_ADDR
        common.push_back(weight.buffer());                // cv::reader_common::W_ADDR
        common.push_back(static_cast<uint32_t>(grid.x));  // cv::reader_common::GRID_X
        common.append(reader_table);                      // cv::reader_common::TABLE
        uint32_t common_len = cv::reader_common::TABLE + static_cast<uint32_t>(reader_table.size());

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
        const uint32_t gate_k = converse::read_gate_k(n_remote);
        if (gate_k > 0 && n_remote < chip.worker_assign.size()) {
            const auto gate_sem = desc.find_available_semaphore_id(*gate_core, tt::CoreType::WORKER);
            TT_FATAL(gate_sem.has_value(), "all_to_all_matmul (converse): no free semaphore id on the gate core");
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = *gate_sem,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = CoreRangeSet(CoreRange(*gate_core, *gate_core)),
                .initial_value = 0,
            });
            const CoreCoord gv = mesh_device->worker_core_from_logical_core(*gate_core);
            reader.defines.emplace_back("A2A_READ_GATE_OFF", std::to_string(common_len + cv::reader_gate::ROLES));
            reader.defines.emplace_back("A2A_READ_GATE_SEM", std::to_string(*gate_sem));
            std::vector<uint32_t> gate_block(cv::reader_gate::ROLES, 0u);
            gate_block[cv::reader_gate::NOC_X] = static_cast<uint32_t>(gv.x);
            gate_block[cv::reader_gate::NOC_Y] = static_cast<uint32_t>(gv.y);
            gate_block[cv::reader_gate::GATE_K] = gate_k;
            common.append(gate_block);
            std::vector<uint32_t> roles(core_table.size(), cv::gate_role::NONE);
            for (const auto& wa : chip.worker_assign) {
                roles[table_index(wa.core)] =
                    (wa.head_start / geom.hpc == r) ? cv::gate_role::WAIT : cv::gate_role::SIGNAL;
            }
            common.append(roles);
            common_len += cv::reader_gate::ROLES + static_cast<uint32_t>(roles.size());
        }
        TT_FATAL(
            common_len <= converse::kMaxCommonRuntimeArgs,
            "all_to_all_matmul (converse): reader common args exceed the cap");
        reader.emplace_common_runtime_args(common);
    }
    reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    // ---------------- worker writer ----------------
    KernelDescriptor writer;
    writer.kernel_source = converse_kernel_path("converse_writer.cpp");
    writer.core_ranges = core_plan.worker_set;
    writer.compile_time_args.assign(cv::writer_ct::COUNT, 0u);
    writer.compile_time_args[cv::writer_ct::CB_OUT] = cv::cb::OUT;
    writer.compile_time_args[cv::writer_ct::MT] = geom.Mt;
    writer.compile_time_args[cv::writer_ct::NT] = geom.Nt;
    writer.compile_time_args[cv::writer_ct::MT_BLOCK] = converse::kMtBlock;
    writer.compile_time_args[cv::writer_ct::HEADS_PER_CHIP] = geom.hpc;
    writer.compile_time_args[cv::writer_ct::RING_SIZE] = n;
    writer.compile_time_args[cv::writer_ct::OUT_TILE_BYTES] = geom.out_tile_bytes;
    TensorAccessorArgs(*output.buffer()).append_to(writer.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(output.buffer());                               // cv::writer_common::OUT_ADDR
        common.push_back(r);                                             // cv::writer_common::MY_POS
        common.push_back(static_cast<uint32_t>(grid.x));                 // cv::writer_common::GRID_X
        common.push_back(cv::writer_common::COUNTERS + heads_per_core);  // cv::writer_common::TABLE_BASE
        common.append(counter_addrs);                                    // cv::writer_common::COUNTERS
        common.append(writer_table);
        TT_FATAL(
            cv::writer_common::COUNTERS + heads_per_core + writer_table.size() <= converse::kMaxCommonRuntimeArgs,
            "all_to_all_matmul (converse): writer common args exceed the cap");
        writer.emplace_common_runtime_args(common);
    }
    writer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    // ---------------- worker compute ----------------
    KernelDescriptor compute;
    compute.kernel_source = converse_kernel_path("converse_compute.cpp");
    compute.core_ranges = core_plan.worker_set;
    compute.compile_time_args.assign(cv::compute_ct::COUNT, 0u);
    compute.compile_time_args[cv::compute_ct::CB_ATTN_RM] = cv::cb::ATTN_RM;
    compute.compile_time_args[cv::compute_ct::CB_ATTN_TILED] = cv::cb::ATTN_TILED;
    compute.compile_time_args[cv::compute_ct::CB_WEIGHT] = cv::cb::WEIGHT;
    compute.compile_time_args[cv::compute_ct::CB_OUT] = cv::cb::OUT;
    compute.compile_time_args[cv::compute_ct::KT] = geom.Kt;
    compute.compile_time_args[cv::compute_ct::NT] = geom.Nt;
    compute.compile_time_args[cv::compute_ct::MT] = geom.Mt;
    compute.compile_time_args[cv::compute_ct::MT_BLOCK] = converse::kMtBlock;
    compute.common_runtime_args.reserve(cv::compute_common::TABLE + core_table.size());
    compute.common_runtime_args.push_back(static_cast<uint32_t>(grid.x));  // cv::compute_common::GRID_X
    compute.common_runtime_args.insert(compute.common_runtime_args.end(), core_table.begin(), core_table.end());
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = attrs.fp32_dest_acc_en,
        .math_approx_mode = attrs.math_approx_mode,
    };

    // ---------------- fabric_tx reader ----------------
    KernelDescriptor tx_reader;
    tx_reader.kernel_source = converse_kernel_path("converse_tx_reader.cpp");
    tx_reader.core_ranges = core_plan.tx_set;
    tx_reader.compile_time_args.assign(cv::tx_reader_ct::COUNT, 0u);
    tx_reader.compile_time_args[cv::tx_reader_ct::CB_TX_STAGE] = cv::cb::TX_STAGE;
    tx_reader.compile_time_args[cv::tx_reader_ct::CB_OUT] = cv::cb::OUT;
    tx_reader.compile_time_args[cv::tx_reader_ct::MT] = geom.Mt;
    tx_reader.compile_time_args[cv::tx_reader_ct::NT] = geom.Nt;
    tx_reader.compile_time_args[cv::tx_reader_ct::MT_BLOCK] = converse::kMtBlock;
    tx_reader.compile_time_args[cv::tx_reader_ct::TILES_PER_PACKET] = geom.tiles_per_packet;
    tx_reader.compile_time_args[cv::tx_reader_ct::TILE_BYTES] = geom.out_tile_bytes;
    tx_reader.compile_time_args[cv::tx_reader_ct::TX_BATCH] = converse::kTxBatch;
    tx_reader.compile_time_args[cv::tx_reader_ct::MAX_STREAM_HEADS] = ring_plan.max_stream_heads;
    tx_reader.compile_time_args[cv::tx_reader_ct::CB_TX_META] = cv::cb::TX_META;
    tx_reader.compile_time_args[cv::tx_reader_ct::POLL_STRIDE] = geom.l1_alignment;
    tx_reader.compile_time_args[cv::tx_reader_ct::READY_ORDER] = 1u;
    tx_reader.config = ReaderConfigDescriptor{};

    // ---------------- fabric_tx writer ----------------
    KernelDescriptor tx_writer;
    tx_writer.kernel_source = converse_kernel_path("converse_tx_writer.cpp");
    tx_writer.core_ranges = core_plan.tx_set;
    tx_writer.compile_time_args.assign(cv::tx_writer_ct::COUNT, 0u);
    tx_writer.compile_time_args[cv::tx_writer_ct::CB_TX_STAGE] = cv::cb::TX_STAGE;
    tx_writer.compile_time_args[cv::tx_writer_ct::MT] = geom.Mt;
    tx_writer.compile_time_args[cv::tx_writer_ct::NT] = geom.Nt;
    tx_writer.compile_time_args[cv::tx_writer_ct::MT_BLOCK] = converse::kMtBlock;
    tx_writer.compile_time_args[cv::tx_writer_ct::TILES_PER_PACKET] = geom.tiles_per_packet;
    tx_writer.compile_time_args[cv::tx_writer_ct::TILE_BYTES] = geom.out_tile_bytes;
    tx_writer.compile_time_args[cv::tx_writer_ct::RING_SIZE] = n;
    tx_writer.compile_time_args[cv::tx_writer_ct::L1_ALIGN_BYTES] = geom.l1_alignment;
    tx_writer.compile_time_args[cv::tx_writer_ct::TX_BATCH] = converse::kTxBatch;
    tx_writer.compile_time_args[cv::tx_writer_ct::CB_TX_ADDRS] = cv::cb::TX_ADDRS;
    tx_writer.compile_time_args[cv::tx_writer_ct::CB_TX_META] = cv::cb::TX_META;
    TensorAccessorArgs(*output.buffer()).append_to(tx_writer.compile_time_args);
    {
        static_assert(
            cv::tx_writer_common::OUT_ADDR == 0 && cv::tx_writer_common::MY_POS == 1 &&
                cv::tx_writer_common::SEM_READY_ADDR == 2 && cv::tx_writer_common::SEM_DONE_ADDR == 3 &&
                cv::tx_writer_common::COUNT == 4,
            "all_to_all_matmul (converse): tx writer common args out of sync with the args header");
        tx_writer.emplace_common_runtime_args({output.buffer(), r, sems.ready_addr, sems.done_addr});
    }
    for (const auto& [name, value] :
         tt::tt_metal::internal::get_fabric_kernel_defines(*mesh_device, tt::tt_fabric::FabricApiType::Linear)) {
        tx_writer.defines.emplace_back(name, value);
    }
    tx_writer.config = WriterConfigDescriptor{};

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    desc.kernels.push_back(std::move(tx_reader));
    desc.kernels.push_back(std::move(tx_writer));
    TT_FATAL(
        desc.kernels.size() == cv::kernel_index::COUNT,
        "all_to_all_matmul (converse): kernel order out of sync with the args header");

    // Per stream: tx reader and tx writer per-core args (the writer's fabric connection block first).
    TT_FATAL(
        chip.connections.size() == streams.size(), "all_to_all_matmul (converse): one fabric connection per stream");
    for (size_t i = 0; i < streams.size(); ++i) {
        const converse::Stream& s = streams[i];
        const CoreCoord& tx_core = core_plan.tx_cores[i];
        const uint32_t d = converse::ring_dst(r, s.offset, n, chip.ring);
        const auto dst_node = mesh_device->get_fabric_node_id(converse::coord_with(coord, axis, d));
        const auto peer = converse::peer_key(s, ring_plan, n);
        const auto peer_it = std::find_if(streams.begin(), streams.end(), [&](const converse::Stream& t) {
            return std::make_tuple(t.dir, t.link, t.slot) == peer;
        });
        TT_FATAL(peer_it != streams.end(), "all_to_all_matmul (converse): stream has no peer on its destination");
        const CoreCoord peer_virt =
            mesh_device->worker_core_from_logical_core(core_plan.tx_cores[peer_it - streams.begin()]);
        const auto num_heads = static_cast<uint32_t>(s.heads.size());

        std::vector<uint32_t> reader_args(cv::tx_reader_rt::HEADS + (num_heads * cv::tx_reader_head::COUNT), 0u);
        reader_args[cv::tx_reader_rt::NUM_HEADS] = num_heads;
        for (uint32_t j = 0; j < num_heads; ++j) {
            const auto& [wcore, hi] = chip.head_owner.at((d * geom.hpc) + s.heads[j]);
            const CoreCoord wv = mesh_device->worker_core_from_logical_core(wcore);
            const uint32_t base = cv::tx_reader_rt::HEADS + (j * cv::tx_reader_head::COUNT);
            reader_args[base + cv::tx_reader_head::WORKER_NOC_X] = static_cast<uint32_t>(wv.x);
            reader_args[base + cv::tx_reader_head::WORKER_NOC_Y] = static_cast<uint32_t>(wv.y);
            reader_args[base + cv::tx_reader_head::HEAD_IDX] = hi;
            reader_args[base + cv::tx_reader_head::COUNTER_ADDR] = counter_addrs.at(hi);
        }
        desc.kernels[cv::kernel_index::TX_READER].runtime_args.emplace_back(tx_core, std::move(reader_args));

        // [has_forward = 1][connection][has_backward = 0]: the kernel's FabricConnectionManager cursor eats it.
        const auto& [nbr_node, phys_link] = chip.connections[i];
        std::vector<uint32_t> writer_args{1u};
        tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
            *mesh_device, my_node, nbr_node, phys_link, desc, tx_core, writer_args, tt::CoreType::WORKER);
        writer_args.push_back(0u);

        std::vector<uint32_t> fixed(cv::tx_writer_rt::COUNT, 0u);
        fixed[cv::tx_writer_rt::DST_MESH_ID] = static_cast<uint32_t>(*dst_node.mesh_id);
        fixed[cv::tx_writer_rt::DST_CHIP_ID] = static_cast<uint32_t>(dst_node.chip_id);
        fixed[cv::tx_writer_rt::PEER_NOC_X] = static_cast<uint32_t>(peer_virt.x);
        fixed[cv::tx_writer_rt::PEER_NOC_Y] = static_cast<uint32_t>(peer_virt.y);
        fixed[cv::tx_writer_rt::NUM_HEADS] = num_heads;
        writer_args.insert(writer_args.end(), fixed.begin(), fixed.end());
        writer_args.insert(writer_args.end(), s.heads.begin(), s.heads.end());
        desc.kernels[cv::kernel_index::TX_WRITER].runtime_args.emplace_back(tx_core, std::move(writer_args));
    }

    merge_semaphores(desc);
    return desc;
}

}  // namespace

bool has_converse_mesh_semaphores(const tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const std::lock_guard lock(converse_semaphore_mutex());
    return converse_semaphore_map().contains(mesh_state_key(*mesh_device));
}

const ConverseMeshSemaphores& converse_mesh_semaphores(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_counters) {
    const std::lock_guard lock(converse_semaphore_mutex());
    auto& map = converse_semaphore_map();
    const auto key = mesh_state_key(*mesh_device);
    auto it = map.find(key);
    bool changed = false;
    if (it == map.end()) {
        auto ready = make_mesh_semaphore(mesh_device);
        auto done = make_mesh_semaphore(mesh_device);
        it = map.emplace(key, ConverseMeshSemaphores{.ready = std::move(ready), .done = std::move(done)}).first;
        it->second.ready_addr = semaphore_address(it->second.ready);
        it->second.done_addr = semaphore_address(it->second.done);
        changed = true;
    }
    auto& sems = it->second;
    while (sems.counters.size() < num_counters) {
        sems.counters.push_back(make_mesh_semaphore(mesh_device));
        sems.counter_addrs.push_back(semaphore_address(sems.counters.back()));
        changed = true;
    }
    if (changed) {
        // every chip's semaphores are zero before any chip's first increment can arrive
        tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt);
    }
    return sems;
}

WorkloadDescriptor AllToAllMatmulConverseProgramFactory::create_workload_descriptor(
    const AllToAllMatmulParams& attrs,
    const AllToAllMatmulInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    TT_FATAL(
        cv::cb::LAST < hal::get_num_dataflow_buffers(),
        "all_to_all_matmul (converse): circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cv::cb::LAST,
        hal::get_num_dataflow_buffers());
    TT_FATAL(outputs.size() == 1, "all_to_all_matmul (converse): one output, got {}", outputs.size());
    const Tensor& input = tensor_args.input;
    auto* mesh_device = input.device();
    const uint32_t n = mesh_device->shape()[attrs.cluster_axis];

    ConverseMeshPlan mesh_plan;
    mesh_plan.geom = converse::make_geometry(input, tensor_args.weight, n);
    mesh_plan.ring_plan = converse::solve_ring_plan(*mesh_device, attrs.cluster_axis, mesh_plan.geom, attrs.num_links);
    mesh_plan.core_plan = converse::plan_cores(
        mesh_device->compute_with_storage_grid_size(),
        mesh_plan.geom.H,
        static_cast<uint32_t>(mesh_plan.ring_plan.streams.size()));
    const ConverseMeshSemaphores& sems = converse_mesh_semaphores(mesh_device, mesh_plan.core_plan.heads_per_core);

    WorkloadDescriptor workload;
    workload.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        workload.programs.push_back(
            {ttnn::MeshCoordinateRange(coord),
             build_converse_chip_program(attrs, tensor_args, outputs.at(0), mesh_plan, sems, coord)});
    }
    // Diagnostic (TT_A2AMM_CHECK_MERGE=1): whether the chips' programs merge into one (the framework falls back to one
    // program per chip, silently, when they do not).
    if (std::getenv("TT_A2AMM_CHECK_MERGE") != nullptr && workload.programs.size() > 1) {
        std::vector<ProgramDescriptor> descriptors;
        for (const auto& p : workload.programs) {
            descriptors.push_back(p.descriptor);
        }
        const auto merged = ttnn::merge_per_device_program_descriptors(
            descriptors, ttnn::ProgramMergeOptions{.pad_runtime_args = pad_per_device_runtime_args});
        log_info(
            tt::LogOp,
            "all_to_all_matmul (converse): {} per-chip programs {}",
            descriptors.size(),
            merged.has_value()
                ? fmt::format("merge into one ({} per-device fields)", merged->per_device_runtime_args.size())
                : std::string("do NOT merge (one program per chip)"));
    }
    return workload;
}

}  // namespace ttnn::operations::experimental::ccl::all_to_all_matmul
