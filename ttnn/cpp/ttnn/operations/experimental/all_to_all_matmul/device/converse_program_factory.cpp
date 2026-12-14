// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "converse_program_factory.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <internal/fabric.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "converse_planner.hpp"
#include "kernels/converse_args.hpp"

namespace ttnn::operations::experimental::all_to_all_matmul {

using namespace tt::tt_metal;
// The kernels' arg names, qualified: the forward factory's `using namespace ::all_to_all_matmul` shares the unity TU.
namespace cv = ::all_to_all_matmul_converse;

namespace {

constexpr const char* kConverseKernelDir = "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/";

std::string converse_kernel_path(const char* name) { return std::string(kConverseKernelDir) + name; }

// The circular buffers of every program core: (index, data format, page size, pages).
struct ConverseCb {
    uint32_t index;
    DataType dtype;
    uint32_t page_size;
    uint32_t num_pages;
};

// Row blocks: cb_out tiles of one row block of a core's heads (heads_per_core: cores with fewer heads pad).
uint32_t converse_slot_tiles(const ConverseMeshPlan& plan) {
    const converse::Geometry& geom = plan.geom;
    return plan.core_plan.heads_per_core * (geom.Mt / geom.row_blocks) * geom.Nt;
}

std::vector<ConverseCb> converse_cbs(const ConverseMeshPlan& plan) {
    const converse::Geometry& geom = plan.geom;
    return {
        {cv::cb::TX_ADDRS,
         DataType::UINT32,
         converse::kAddrEntryBytes * geom.tiles_per_packet,
         plan.ring_plan.max_stream_packets},
        {cv::cb::TX_META, DataType::UINT32, geom.meta_page_bytes, converse::kTxBuffers},
        {cv::cb::WEIGHT, DataType::BFLOAT8_B, geom.w_tile_bytes, geom.Kt * geom.Nt},
        {cv::cb::ATTN_RM,
         DataType::BFLOAT16,
         geom.attn_tile_bytes,
         converse::kAttnRmDepth * converse::kMtBlock * geom.Kt},
        {cv::cb::ATTN_TILED, DataType::BFLOAT16, geom.attn_tile_bytes, converse::kMtBlock * geom.Kt},
        // every block of the core's heads; with row blocks, two row blocks of them (slot_tiles each)
        {cv::cb::OUT,
         DataType::BFLOAT8_B,
         geom.out_tile_bytes,
         geom.row_blocks > 1 ? 2 * converse_slot_tiles(plan) : plan.core_plan.heads_per_core * geom.Mt * geom.Nt},
        {cv::cb::TX_STAGE,
         DataType::BFLOAT8_B,
         geom.out_tile_bytes,
         converse::kTxBuffers * converse::kTxBatch * geom.tiles_per_packet},
    };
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

// The program of the chip at `coord`.
ProgramDescriptor build_converse_chip_program(
    const AllToAllMatmulParams& attrs,
    const AllToAllMatmulInputs& tensor_args,
    Tensor& output,
    const ConverseMeshPlan& mesh_plan,
    const ConverseSemaphoreAddrs& sems,
    const ttnn::MeshCoordinate& coord) {
    const Tensor& input = tensor_args.input;
    const Tensor& weight = tensor_args.weight;
    auto* mesh_device = input.device();
    const uint32_t axis = attrs.cluster_axis;
    const converse::Geometry& geom = mesh_plan.geom;
    const converse::RingPlan& ring_plan = mesh_plan.ring_plan;
    const converse::CorePlan& core_plan = mesh_plan.core_plan;
    const uint32_t n = geom.n;
    const CoreCoord grid = core_plan.grid;
    const uint32_t heads_per_core = core_plan.heads_per_core;
    const std::vector<uint32_t> counter_addrs(sems.counter_addrs.begin(), sems.counter_addrs.begin() + heads_per_core);

    const converse::ChipPlan chip = converse::plan_chip(*mesh_device, coord, axis, geom, ring_plan, core_plan);
    const uint32_t r = chip.r;
    const auto my_node = mesh_device->get_fabric_node_id(coord);
    const CoreRangeSet& program_set = core_plan.program_set;

    ProgramDescriptor desc;
    // ---------------- CBs (the same on every program core of every chip) ----------------
    for (const ConverseCb& cb : converse_cbs(mesh_plan)) {
        desc.cbs.push_back(converse_cb(cb.index, cb.dtype, cb.page_size, cb.num_pages, program_set));
    }
    // Row blocks: two "row block pulled" counters per program core (bumped by the fabric_tx readers on a worker),
    // first among the program's semaphores so their ids are the same on every core.
    const uint32_t slot_tiles = converse_slot_tiles(mesh_plan);
    // Output tile (h_local, token tile row, column) strides: (1, H/G, T*G, V) per head, or (1, 1, T*G, H/G*V) with the
    // heads concatenated.
    const uint32_t head_stride = attrs.concat_heads ? geom.Nt : n * geom.Mt * geom.Nt;
    const uint32_t row_stride = attrs.concat_heads ? geom.hpc * geom.Nt : geom.Nt;
    std::array<uint32_t, 2> consumed_sems{0, 0};
    if (geom.row_blocks > 1) {
        for (auto& id : consumed_sems) {
            const auto free_id = desc.find_available_semaphore_id(core_plan.worker_cores.at(0), tt::CoreType::WORKER);
            TT_FATAL(free_id.has_value(), "all_to_all_matmul (converse): no free semaphore id for row blocks");
            id = *free_id;
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = program_set, .initial_value = 0});
        }
    }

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
    // Every worker reads DRAM on NoC 0 and writes on NoC 1 (kernel configs below), so reads and writes never share a
    // NoC link: the reader and writer tables carry the same per-core word.
    const std::vector<uint32_t>& reader_table = core_table;
    const std::vector<uint32_t>& writer_table = core_table;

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
    reader.compile_time_args[cv::reader_ct::ROW_BLOCKS] = geom.row_blocks;
    TensorAccessorArgs(input.mesh_tensor()).append_to(reader.compile_time_args);
    TensorAccessorArgs(weight.mesh_tensor()).append_to(reader.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(input.mesh_tensor());            // cv::reader_common::ATTN_ADDR
        common.push_back(weight.mesh_tensor());           // cv::reader_common::W_ADDR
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
    reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0};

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
    writer.compile_time_args[cv::writer_ct::OUT_TILE_BYTES] = geom.out_tile_bytes;
    writer.compile_time_args[cv::writer_ct::ROW_BLOCKS] = geom.row_blocks;
    writer.compile_time_args[cv::writer_ct::SLOT_TILES] = slot_tiles;
    writer.compile_time_args[cv::writer_ct::CONSUMED_SEM0] = consumed_sems[0];
    writer.compile_time_args[cv::writer_ct::CONSUMED_SEM1] = consumed_sems[1];
    writer.compile_time_args[cv::writer_ct::HEAD_STRIDE] = head_stride;
    writer.compile_time_args[cv::writer_ct::ROW_STRIDE] = row_stride;
    TensorAccessorArgs(output.mesh_tensor()).append_to(writer.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(output.mesh_tensor());                          // cv::writer_common::OUT_ADDR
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
    writer.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1};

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
    compute.compile_time_args[cv::compute_ct::ROW_BLOCKS] = geom.row_blocks;
    compute.compile_time_args[cv::compute_ct::HEADS_PER_CORE] = heads_per_core;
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
    tx_reader.compile_time_args[cv::tx_reader_ct::ROW_BLOCKS] = geom.row_blocks;
    tx_reader.compile_time_args[cv::tx_reader_ct::SLOT_TILES] = slot_tiles;
    tx_reader.compile_time_args[cv::tx_reader_ct::CONSUMED_SEM0] = consumed_sems[0];
    tx_reader.compile_time_args[cv::tx_reader_ct::CONSUMED_SEM1] = consumed_sems[1];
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
    tx_writer.compile_time_args[cv::tx_writer_ct::MAX_DESTS] = ring_plan.max_dests_per_tx;
    tx_writer.compile_time_args[cv::tx_writer_ct::HEAD_STRIDE] = head_stride;
    tx_writer.compile_time_args[cv::tx_writer_ct::ROW_STRIDE] = row_stride;
    TensorAccessorArgs(output.mesh_tensor()).append_to(tx_writer.compile_time_args);
    {
        static_assert(
            cv::tx_writer_common::OUT_ADDR == 0 && cv::tx_writer_common::MY_POS == 1 &&
                cv::tx_writer_common::SEM_READY_ADDR == 2 && cv::tx_writer_common::SEM_DONE_ADDR == 3 &&
                cv::tx_writer_common::COUNT == 4,
            "all_to_all_matmul (converse): tx writer common args out of sync with the args header");
        tx_writer.emplace_common_runtime_args({output.mesh_tensor(), r, sems.ready_addr, sems.done_addr});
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

    // Per tx core: tx reader and tx writer per-core args (the writer's fabric connection block first). The peer of a
    // destination is the tx core there that sends back to this chip; it exchanges one ready and one done with this
    // core.
    TT_FATAL(
        chip.tx.size() == core_plan.tx_cores.size() && chip.connections.size() == chip.tx.size(),
        "all_to_all_matmul (converse): one fabric connection per tx core");
    std::map<uint32_t, std::vector<converse::TxStream>> dst_tx;  // destination position -> its tx streams
    for (size_t i = 0; i < chip.tx.size(); ++i) {
        const converse::TxStream& s = chip.tx[i];
        const CoreCoord& tx_core = core_plan.tx_cores[i];
        const uint32_t num_heads = s.num_heads();

        std::vector<uint32_t> reader_args(cv::tx_reader_rt::HEADS + (num_heads * cv::tx_reader_head::COUNT), 0u);
        reader_args[cv::tx_reader_rt::NUM_HEADS] = num_heads;
        std::vector<uint32_t> dest_words;
        std::vector<uint32_t> head_words;
        uint32_t j = 0;
        for (uint32_t di = 0; di < s.subs.size(); ++di) {
            const converse::TxSub& sub = s.subs[di];
            const auto dst_node = mesh_device->get_fabric_node_id(converse::coord_with(coord, axis, sub.dst));
            auto dit = dst_tx.find(sub.dst);
            if (dit == dst_tx.end()) {
                dit = dst_tx.emplace(sub.dst, converse::chip_tx_streams(ring_plan, sub.dst, n, geom.hpc, chip.ring))
                          .first;
            }
            const CoreCoord peer_virt = mesh_device->worker_core_from_logical_core(
                core_plan.tx_cores.at(converse::peer_tx_index(dit->second, r, s.link)));
            std::array<uint32_t, cv::tx_writer_dest::COUNT> dw{};
            dw[cv::tx_writer_dest::DST_MESH_ID] = static_cast<uint32_t>(*dst_node.mesh_id);
            dw[cv::tx_writer_dest::DST_CHIP_ID] = static_cast<uint32_t>(dst_node.chip_id);
            dw[cv::tx_writer_dest::PEER_NOC_X] = static_cast<uint32_t>(peer_virt.x);
            dw[cv::tx_writer_dest::PEER_NOC_Y] = static_cast<uint32_t>(peer_virt.y);
            dest_words.insert(dest_words.end(), dw.begin(), dw.end());
            for (uint32_t h : sub.heads) {
                const auto& [wcore, hi] = chip.head_owner.at((sub.dst * geom.hpc) + h);
                const CoreCoord wv = mesh_device->worker_core_from_logical_core(wcore);
                const uint32_t base = cv::tx_reader_rt::HEADS + (j * cv::tx_reader_head::COUNT);
                reader_args[base + cv::tx_reader_head::WORKER_NOC_X] = static_cast<uint32_t>(wv.x);
                reader_args[base + cv::tx_reader_head::WORKER_NOC_Y] = static_cast<uint32_t>(wv.y);
                reader_args[base + cv::tx_reader_head::HEAD_IDX] = hi;
                reader_args[base + cv::tx_reader_head::COUNTER_ADDR] = counter_addrs.at(hi);
                TT_FATAL(h <= cv::head_word::H_LOCAL_MASK, "all_to_all_matmul (converse): head index does not fit");
                head_words.push_back(h | (di << cv::head_word::DEST_SHIFT));
                ++j;
            }
        }
        desc.kernels[cv::kernel_index::TX_READER].runtime_args.emplace_back(tx_core, std::move(reader_args));

        // [has_forward][connection][has_backward = 0] (an idle core: [0][0]): the kernel's FabricConnectionManager
        // cursor eats it.
        std::vector<uint32_t> writer_args;
        if (chip.connections[i].has_value()) {
            const auto& [nbr_node, phys_link] = *chip.connections[i];
            writer_args.push_back(1u);
            tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
                *mesh_device, my_node, nbr_node, phys_link, desc, tx_core, writer_args, tt::CoreType::WORKER);
        } else {
            writer_args.push_back(0u);
        }
        writer_args.push_back(0u);
        writer_args.push_back(static_cast<uint32_t>(s.subs.size()));  // cv::tx_writer_rt::NUM_DESTS
        writer_args.push_back(num_heads);                             // cv::tx_writer_rt::NUM_HEADS
        writer_args.insert(writer_args.end(), dest_words.begin(), dest_words.end());
        writer_args.insert(writer_args.end(), head_words.begin(), head_words.end());
        desc.kernels[cv::kernel_index::TX_WRITER].runtime_args.emplace_back(tx_core, std::move(writer_args));
    }

    merge_semaphores(desc);
    return desc;
}

}  // namespace

tt::tt_metal::CoreRangeSet converse_semaphore_cores(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const auto sub_device = mesh_device->get_sub_device_ids().at(0);
    return mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device);
}

ConverseSemaphoreAddrs converse_semaphore_addrs(const std::vector<uint32_t>& addresses, uint32_t heads_per_core) {
    TT_FATAL(
        addresses.size() == 2u + heads_per_core,
        "all_to_all_matmul (converse): {} semaphore addresses for ready, done and {} block counters",
        addresses.size(),
        heads_per_core);
    return ConverseSemaphoreAddrs{
        .ready_addr = addresses[0],
        .done_addr = addresses[1],
        .counter_addrs = std::vector<uint32_t>(addresses.begin() + 2, addresses.end()),
    };
}

ConverseMeshPlan plan_converse(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t cluster_axis,
    uint32_t num_links,
    const Tensor& input,
    const Tensor& weight,
    bool line,
    uint32_t row_blocks) {
    ConverseMeshPlan plan;
    plan.geom = converse::make_geometry(mesh_device, input, weight, mesh_device.shape()[cluster_axis], row_blocks);
    plan.ring_plan = converse::solve_ring_plan(plan.geom, num_links, line);
    plan.core_plan =
        converse::plan_cores(mesh_device.compute_with_storage_grid_size(), plan.geom.H, plan.ring_plan.num_tx);
    return plan;
}

uint64_t converse_cb_bytes_per_core(const ConverseMeshPlan& plan) {
    uint64_t bytes = 0;
    for (const ConverseCb& cb : converse_cbs(plan)) {
        bytes += static_cast<uint64_t>(cb.page_size) * cb.num_pages;
    }
    return bytes;
}

WorkloadDescriptor AllToAllMatmulConverseProgramFactory::create_workload_descriptor(
    const AllToAllMatmulParams& attrs,
    const AllToAllMatmulInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const uint32_t num_dataflow_buffers =
        tt::tt_metal::experimental::get_device_properties(*tensor_args.input.device()).num_dataflow_buffers();
    TT_FATAL(
        cv::cb::LAST < num_dataflow_buffers,
        "all_to_all_matmul (converse): circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cv::cb::LAST,
        num_dataflow_buffers);
    TT_FATAL(outputs.size() == 1, "all_to_all_matmul (converse): one output, got {}", outputs.size());
    const Tensor& input = tensor_args.input;
    auto* mesh_device = input.device();
    const ConverseMeshPlan mesh_plan = plan_converse(
        *mesh_device,
        attrs.cluster_axis,
        attrs.num_links,
        input,
        tensor_args.weight,
        attrs.topology == tt::tt_fabric::Topology::Linear,
        attrs.row_blocks);
    const ConverseSemaphoreAddrs sems =
        converse_semaphore_addrs(attrs.semaphore_addresses, mesh_plan.core_plan.heads_per_core);

    WorkloadDescriptor workload;
    workload.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        workload.programs.push_back(
            {ttnn::MeshCoordinateRange(coord),
             build_converse_chip_program(attrs, tensor_args, outputs.at(0), mesh_plan, sems, coord)});
    }
    return workload;
}

}  // namespace ttnn::operations::experimental::all_to_all_matmul
