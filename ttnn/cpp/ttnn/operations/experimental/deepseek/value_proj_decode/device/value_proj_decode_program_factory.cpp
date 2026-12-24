// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "value_proj_decode_program.hpp"

#include <algorithm>
#include <memory>
#include <variant>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek::value_proj_decode {

using namespace tt::tt_metal;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

namespace {

const std::string kKernels = "ttnn/cpp/ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/";

// The sum works on runs of 32 datums ("faces"), whatever the tile height: raw bytes in shard order.
constexpr uint32_t kFaceBytes = TILE_WIDTH * 2;
constexpr uint32_t kHeaderSlots = 4;  // per direction

// Circular buffers, from the caller's first index.
constexpr uint8_t k_cb_a = 0;         // this core's head of the input, K order
constexpr uint8_t k_cb_w_uv = 1;      // on w_uv's shard
constexpr uint8_t k_cb_v = 2;         // this core's columns of input @ W_uv
constexpr uint8_t k_cb_v_all = 3;     // every core's, multicast by the hub: o_proj's in0
constexpr uint8_t k_cb_w_o = 4;       // on w_o's shard
constexpr uint8_t k_cb_o = 5;         // this core's columns of the partial
constexpr uint8_t k_cb_v_stage = 6;   // hub: gathers cb_v
constexpr uint8_t k_cb_o_stage = 7;   // senders: gathers their link's cb_o
constexpr uint8_t k_cb_parts = 8;     // reducers: the chips' groups (two steps' worth), on the scratch
constexpr uint8_t k_cb_sum = 9;       // reducers: their sum
constexpr uint8_t k_cb_meta = 10;     // reducers: which half of cb_parts this step fills
constexpr uint8_t k_cb_headers = 11;  // senders: packet headers

// Semaphores, from the caller's first id.
constexpr uint32_t kStageSem = 0;  // hub: cores whose cb_v landed
constexpr uint32_t kDoneSem = 1;   // the hub's multicast landed
constexpr uint32_t kLinkSem = 2;   // senders: cores whose cb_o landed

CoreRangeSet to_set(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

KernelDescriptor make_kernel(
    const std::string& file,
    const CoreRangeSet& cores,
    KernelDescriptor::ConfigDescriptor config,
    const Pieces& pieces) {
    KernelDescriptor k;
    k.kernel_source = kKernels + file;
    k.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k.core_ranges = cores;
    k.config = std::move(config);
    k.named_compile_time_args = pieces.named_args;
    return k;
}

}  // namespace

Plan make_plan(
    const operation_attributes_t& args, const Tensor& w_uv, const Tensor& w_o, uint32_t heads, uint32_t tokens) {
    Plan p;
    const auto& uv_shard = *w_uv.memory_config().shard_spec();
    const auto& o_shard = *w_o.memory_config().shard_spec();
    p.tokens = tokens;
    p.heads = heads;
    p.k_uv = uv_shard.shape[0] / TILE_HEIGHT;
    p.grid = o_shard.grid;
    p.cores = p.grid.num_cores();
    p.uv_n = uv_shard.shape[1] / TILE_WIDTH;
    p.o_n = o_shard.shape[1] / TILE_WIDTH;
    p.core_faces = p.o_n * p.tokens;
    p.core_list = corerange_to_cores(p.grid, std::nullopt, true);

    // Each link carries the partial of cores / num_links consecutive cores in groups of one packet, a reducer core
    // each: the fewest, largest packets.
    TT_FATAL(
        p.cores % args.num_links == 0,
        "value_proj_decode: {} weight cores do not split over {} links",
        p.cores,
        args.num_links);
    p.link_cores = p.cores / args.num_links;
    const uint32_t link_faces = p.link_cores * p.core_faces;
    const uint32_t max_bytes = std::min<uint32_t>(
        args.max_packet_bytes, static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes()));
    for (uint32_t r = 1; r <= p.link_cores && p.reducers_per_link == 0; ++r) {
        if (link_faces % r == 0 && link_faces / r * kFaceBytes <= max_bytes) {
            p.reducers_per_link = r;
            p.group_faces = link_faces / r;
        }
    }
    TT_FATAL(
        p.reducers_per_link > 0,
        "value_proj_decode: a link's {} faces do not split into packets of at most {} B over {} cores",
        link_faces,
        max_bytes,
        p.link_cores);
    const uint32_t num_reducers = args.num_links * p.reducers_per_link;
    p.reducers = to_set({p.core_list.begin(), p.core_list.begin() + num_reducers});

    const auto device_grid = w_o.device()->compute_with_storage_grid_size();
    const auto box = p.grid.bounding_box();
    for (uint32_t y = 0; y < device_grid.y && p.senders.size() < args.num_links; ++y) {
        for (uint32_t x = 0; x < device_grid.x && p.senders.size() < args.num_links; ++x) {
            if (!box.contains(CoreCoord(x, y))) {
                p.senders.emplace_back(x, y);
            }
        }
    }
    TT_FATAL(
        p.senders.size() == args.num_links,
        "value_proj_decode: {} links need as many cores outside the weights' {}, the {}x{} grid leaves {}",
        args.num_links,
        box.str(),
        device_grid.x,
        device_grid.y,
        p.senders.size());
    p.sender_set = to_set(p.senders);
    return p;
}

Pieces add_program(
    ProgramDescriptor& desc,
    const operation_attributes_t& args,
    const Tensor* input,
    const Tensor& w_uv,
    const Tensor& w_o,
    const Tensor& output,
    const ttnn::MeshCoordinate& coord,
    const Plan& p,
    const Persistent& keep,
    uint8_t first_cb,
    uint32_t first_sem) {
    const bool token_tiles = input == nullptr;
    auto* device = w_o.device();
    const auto noc_of = [&](const CoreCoord& c) { return device->worker_core_from_logical_core(c); };
    const uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(w_o, coord, args.cluster_axis);
    const auto forward =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(w_o, coord, 1, args.topology, args.cluster_axis);
    const auto backward =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(w_o, coord, -1, args.topology, args.cluster_axis);
    const auto [num_forward, num_backward] =
        ::ttnn::ccl::get_forward_backward_line_mcast_distance(args.ring_size, ring_index, args.topology, true);
    const auto [forward_route, backward_route] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
        coord, forward, backward, num_forward, num_backward, device);

    const auto bf16 = tt::DataFormat::Float16_b;
    const Tile row_tile({p.tokens, TILE_WIDTH});
    const Tile a_tile = token_tiles ? Tile({p.heads, TILE_WIDTH}) : row_tile;
    const uint32_t a_rows = token_tiles ? p.tokens : 1;
    const Tile full_tile({TILE_HEIGHT, TILE_WIDTH});
    const uint32_t row_tile_bytes = row_tile.get_tile_size(bf16);
    // The sum is elementwise over raw bytes: a group is viewed as the tallest tiles that divide it.
    uint32_t sum_faces = TILE_HEIGHT;
    while (p.group_faces % sum_faces != 0) {
        sum_faces /= 2;
    }
    const Tile sum_tile({sum_faces, TILE_WIDTH});
    const uint32_t group_tiles = p.group_faces / sum_faces;
    const uint32_t group_bytes = p.group_faces * kFaceBytes;
    const uint32_t k_o = p.cores * p.uv_n;
    const uint32_t header_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_packet_header_size_bytes());

    const auto add_cb = [&](uint8_t index,
                            const CoreRangeSet& cores,
                            uint32_t pages,
                            tt::DataFormat df,
                            uint32_t page_size,
                            std::optional<Tile> tile,
                            Buffer* buffer = nullptr) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = pages * page_size,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(first_cb + index),
                .data_format = df,
                .page_size = page_size,
                .tile = tile ? std::optional<TileDescriptor>{TileDescriptor{*tile}} : std::nullopt}}},
            .buffer = buffer,
        });
    };
    const auto weight_df = [](const Tensor& w) { return datatype_to_dataformat_converter(w.dtype()); };
    add_cb(k_cb_a, p.grid, a_rows * p.k_uv, bf16, a_tile.get_tile_size(bf16), a_tile);
    add_cb(
        k_cb_w_uv,
        p.grid,
        p.k_uv * p.uv_n,
        weight_df(w_uv),
        full_tile.get_tile_size(weight_df(w_uv)),
        full_tile,
        w_uv.buffer());
    add_cb(k_cb_v, p.grid, a_rows * p.uv_n, bf16, a_tile.get_tile_size(bf16), a_tile);
    add_cb(k_cb_v_all, p.grid, k_o, bf16, row_tile_bytes, row_tile);
    add_cb(
        k_cb_w_o,
        p.grid,
        k_o * p.o_n,
        weight_df(w_o),
        full_tile.get_tile_size(weight_df(w_o)),
        full_tile,
        w_o.buffer());
    add_cb(k_cb_o, p.grid, p.o_n, bf16, row_tile_bytes, row_tile);
    add_cb(k_cb_v_stage, p.grid, k_o, bf16, row_tile_bytes, row_tile);
    // Also on the weight cores, which write into the senders' at their own CB's address.
    add_cb(k_cb_o_stage, p.grid.merge(p.sender_set), p.link_cores * p.o_n, bf16, row_tile_bytes, row_tile);
    add_cb(
        k_cb_parts,
        p.reducers,
        2 * args.ring_size * group_tiles,
        bf16,
        sum_tile.get_tile_size(bf16),
        sum_tile,
        keep.scratch_buffer);
    add_cb(k_cb_sum, p.reducers, group_tiles, bf16, sum_tile.get_tile_size(bf16), sum_tile);
    add_cb(k_cb_meta, p.reducers, 1, tt::DataFormat::UInt32, 64, std::nullopt);
    add_cb(k_cb_headers, p.sender_set, 2 * kHeaderSlots, tt::DataFormat::RawUInt32, header_bytes, std::nullopt);

    for (const auto& [id, cores] :
         {std::pair{kStageSem, p.grid}, std::pair{kDoneSem, p.grid}, std::pair{kLinkSem, p.sender_set}}) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = first_sem + id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }
    for (uint32_t token = 0; token < (token_tiles ? p.tokens : 0u); ++token) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = first_sem + kNumSems + token,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = p.grid,
            .initial_value = 0});
    }

    Pieces pieces;
    pieces.cb_a = first_cb + k_cb_a;
    pieces.named_args = {
        {"cb_a", static_cast<uint32_t>(first_cb + k_cb_a)},
        {"cb_w_uv", static_cast<uint32_t>(first_cb + k_cb_w_uv)},
        {"cb_v", static_cast<uint32_t>(first_cb + k_cb_v)},
        {"cb_v_all", static_cast<uint32_t>(first_cb + k_cb_v_all)},
        {"cb_w_o", static_cast<uint32_t>(first_cb + k_cb_w_o)},
        {"cb_o", static_cast<uint32_t>(first_cb + k_cb_o)},
        {"cb_v_stage", static_cast<uint32_t>(first_cb + k_cb_v_stage)},
        {"cb_o_stage", static_cast<uint32_t>(first_cb + k_cb_o_stage)},
        {"cb_parts", static_cast<uint32_t>(first_cb + k_cb_parts)},
        {"cb_sum", static_cast<uint32_t>(first_cb + k_cb_sum)},
        {"cb_meta", static_cast<uint32_t>(first_cb + k_cb_meta)},
        {"cb_headers", static_cast<uint32_t>(first_cb + k_cb_headers)},
        {"stage_sem", first_sem + kStageSem},
        {"done_sem", first_sem + kDoneSem},
        {"link_sem", first_sem + kLinkSem},
        {"token_sem", first_sem + kNumSems},
        {"tokens", p.tokens},
        {"k_uv", p.k_uv},
        {"uv_n", p.uv_n},
        {"k_o", k_o},
        {"o_n", p.o_n},
        {"a_cores", token_tiles ? 0u : input->memory_config().shard_spec()->grid.num_cores()},
        {"a_k_tiles", token_tiles ? 0u : input->memory_config().shard_spec()->shape[1] / TILE_WIDTH},
        {"num_cores", p.cores},
        {"link_cores", p.link_cores},
        {"ring_size", args.ring_size},
        {"ring_index", ring_index},
        {"reducers_per_link", p.reducers_per_link},
        {"group_tiles", group_tiles},
        {"group_bytes", group_bytes},
        {"header_bytes", header_bytes},
        {"header_slots", kHeaderSlots},
    };
    const DataMovementConfigDescriptor riscv1{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
    const DataMovementConfigDescriptor riscv0{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};

    std::vector<CoreCoord> in_cores;
    if (!token_tiles) {
        in_cores = corerange_to_cores(input->memory_config().shard_spec()->grid, std::nullopt, true);
    }
    const auto hub = p.grid.bounding_box().start_coord;
    const auto hub_noc = noc_of(hub);
    const auto end_noc = noc_of(p.grid.bounding_box().end_coord);
    for (uint32_t i = 0; i < p.cores; ++i) {
        const auto& c = p.core_list[i];
        const uint32_t head = i / (p.cores / p.heads);
        Args reader_args;
        if (!token_tiles) {
            reader_args.emplace_back(input->buffer());
            reader_args.emplace_back(head);
        }
        for (const auto& a : in_cores) {
            const auto n = noc_of(a);
            reader_args.emplace_back(static_cast<uint32_t>(n.x));
            reader_args.emplace_back(static_cast<uint32_t>(n.y));
        }
        const auto sender = noc_of(p.senders[i / p.link_cores]);
        Args writer_args{
            i,
            c == hub ? 1u : 0u,
            static_cast<uint32_t>(hub_noc.x),
            static_cast<uint32_t>(hub_noc.y),
            static_cast<uint32_t>(end_noc.x),
            static_cast<uint32_t>(end_noc.y),
            static_cast<uint32_t>(sender.x),
            static_cast<uint32_t>(sender.y)};
        if (token_tiles) {
            writer_args.emplace_back(head);
        }
        if (p.reducers.contains(c)) {
            // smuggled-rta-ok: global semaphores
            reader_args.insert(reader_args.end(), {keep.even, keep.odd, keep.iter0});
            writer_args.emplace_back(output.buffer());
            // reducer i sums faces [i * group, (i + 1) * group) of the row and scatters them to the output shards
            const size_t count_at = writer_args.size();
            writer_args.emplace_back(0u);
            uint32_t chunks = 0;
            for (uint32_t at = i * p.group_faces, left = p.group_faces; left > 0; ++chunks) {
                const uint32_t in_shard = at % p.core_faces;
                const uint32_t take = std::min(left, p.core_faces - in_shard);
                const auto n = noc_of(p.core_list[at / p.core_faces]);
                writer_args.insert(
                    writer_args.end(),
                    {static_cast<uint32_t>(n.x), static_cast<uint32_t>(n.y), in_shard * kFaceBytes, take * kFaceBytes});
                at += take;
                left -= take;
            }
            writer_args[count_at] = chunks;
        }
        pieces.reader_args.push_back(std::move(reader_args));
        pieces.writer_args.push_back(std::move(writer_args));
    }

    // The links' senders
    auto local = make_kernel("dataflow/sender_local.cpp", p.sender_set, riscv1, pieces);
    auto fabric = make_kernel("dataflow/sender_fabric.cpp", p.sender_set, riscv0, pieces);
    fabric.compile_time_args.insert(fabric.compile_time_args.end(), forward_route.begin(), forward_route.end());
    fabric.compile_time_args.insert(fabric.compile_time_args.end(), backward_route.begin(), backward_route.end());
    for (uint32_t link = 0; link < args.num_links; ++link) {
        // smuggled-rta-ok: global semaphores and the workload's scratch
        std::vector<uint32_t> common = {keep.scratch, keep.even, keep.odd};
        std::vector<uint32_t> reducers;
        for (uint32_t r = 0; r < p.reducers_per_link; ++r) {
            const auto n = noc_of(p.core_list[link * p.reducers_per_link + r]);
            reducers.push_back(n.x);
            reducers.push_back(n.y);
        }
        std::vector<uint32_t> local_args = common;
        local_args.push_back(keep.iter1);
        local_args.insert(local_args.end(), reducers.begin(), reducers.end());
        std::vector<uint32_t> fabric_args = common;
        fabric_args.push_back(keep.iter0);
        fabric_args.insert(fabric_args.end(), reducers.begin(), reducers.end());
        for (const auto& n : {forward, backward}) {
            fabric_args.push_back(n.has_value());
            if (n.has_value()) {
                tt::tt_fabric::append_fabric_connection_rt_args(
                    *device,
                    device->get_fabric_node_id(coord),
                    device->get_fabric_node_id(*n),
                    link,
                    desc,
                    p.senders[link],
                    fabric_args);
            }
        }
        local.runtime_args.emplace_back(p.senders[link], std::move(local_args));
        fabric.runtime_args.emplace_back(p.senders[link], std::move(fabric_args));
    }
    desc.kernels.push_back(std::move(local));
    desc.kernels.push_back(std::move(fabric));
    return pieces;
}

void add_kernels(
    ProgramDescriptor& desc,
    const operation_attributes_t& args,
    const Pieces& pieces,
    const Plan& plan,
    const CoreRangeSet& cores,
    bool reduces,
    bool token_tiles) {
    if (cores.empty()) {
        return;
    }
    const auto [fidelity, approx, fp32_dest, l1_acc, full_sync] =
        get_compute_kernel_config_args(tt::ARCH::WORMHOLE_B0, args.compute_kernel_config);
    auto reader = make_kernel(
        "dataflow/reader.cpp",
        cores,
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1},
        pieces);
    auto writer = make_kernel(
        "dataflow/writer.cpp",
        cores,
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
        pieces);
    // the kernel sums in 32-bit DST
    auto math = make_kernel(
        "compute/compute.cpp",
        cores,
        ComputeConfigDescriptor{.math_fidelity = fidelity, .fp32_dest_acc_en = true, .math_approx_mode = approx},
        pieces);
    math.opt_level = KernelBuildOptLevel::O3;
    for (auto* k : {&reader, &writer, &math}) {
        if (reduces) {
            k->defines.emplace_back("REDUCES", "1");
        }
        if (token_tiles) {
            k->defines.emplace_back("VALUE_PROJ_TOKEN_TILES", "1");
        }
    }
    for (uint32_t i = 0; i < plan.cores; ++i) {
        if (cores.contains(plan.core_list[i])) {
            reader.emplace_runtime_args(plan.core_list[i], pieces.reader_args[i]);
            writer.emplace_runtime_args(plan.core_list[i], pieces.writer_args[i]);
        }
    }
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(math));
}

Persistent make_persistent(
    WorkloadDescriptor& workload, distributed::MeshDevice* device, const Plan& plan, uint32_t ring_size) {
    // The long-lived buffers go to L1_SMALL when they fit there, so they do not fragment L1.
    const auto& allocator = device->allocator();
    const auto persistent_type = [&](uint64_t bytes) {
        return allocator->get_bank_size(BufferType::L1_SMALL) > 0 &&
                       allocator->get_statistics(BufferType::L1_SMALL).largest_free_block_bytes >=
                           tt::align(bytes, allocator->get_alignment(BufferType::L1_SMALL))
                   ? BufferType::L1_SMALL
                   : BufferType::L1;
    };
    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    for (uint32_t s = 0; s < 4; ++s) {
        workload.semaphores.push_back(
            ttnn::global_semaphore::create_global_semaphore(device, all, 0, persistent_type(4)));
    }
    const uint32_t rows = 2 * ring_size * plan.group_faces;
    const uint32_t num_reducers = plan.reducers.num_cores();
    auto scratch = std::make_shared<Tensor>(create_device_tensor(
        TensorSpec(
            ttnn::Shape({1, 1, rows, num_reducers * TILE_WIDTH}),
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::ROW_MAJOR),
                MemoryConfig(
                    TensorMemoryLayout::WIDTH_SHARDED,
                    persistent_type(static_cast<uint64_t>(rows) * kFaceBytes),
                    ShardSpec(plan.reducers, {rows, TILE_WIDTH}, ShardOrientation::ROW_MAJOR)))),
        device));
    workload.buffers.push_back({scratch, scratch->buffer()});
    tt::tt_metal::distributed::Synchronize(*device, std::nullopt);

    const auto addr = [&](uint32_t s) { return static_cast<uint32_t>(workload.semaphores[s].address()); };
    return Persistent{
        .scratch = static_cast<uint32_t>(scratch->buffer()->address()),
        .even = addr(0),
        .odd = addr(1),
        .iter0 = addr(2),
        .iter1 = addr(3),
        .scratch_buffer = scratch->buffer()};
}

TensorSpec output_spec(const Tensor& w_o, uint32_t tokens) {
    const auto& shard = *w_o.memory_config().shard_spec();
    return TensorSpec(
        ttnn::Shape({1, 1, tokens, shard.shape[1] * shard.grid.num_cores()}),
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE, Tile({tokens, TILE_WIDTH})),
            MemoryConfig(
                TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::L1,
                ShardSpec(shard.grid, {tokens, shard.shape[1]}, ShardOrientation::ROW_MAJOR))));
}

TensorTopology output_topology(const Tensor& like, uint32_t cluster_axis) {
    const auto& in = like.tensor_topology();
    auto placements = in.placements();
    if (cluster_axis < placements.size()) {
        placements[cluster_axis] = tt::tt_metal::distributed::MeshMapperConfig::Replicate{};
    }
    return TensorTopology(in.distribution_shape(), std::move(placements), in.mesh_coords());
}

WorkloadDescriptor ValueProjDecodeDeviceOperation::WorkloadFactory::create_workload_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& t,
    tensor_return_value_t& output,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const uint32_t tokens = t.input.tensor_spec().tile().get_height();
    const uint32_t heads = t.input.memory_config().shard_spec()->shape[0] / tokens;
    const Plan plan = make_plan(args, t.w_uv, t.w_o, heads, tokens);
    WorkloadDescriptor workload;
    const Persistent keep = make_persistent(workload, t.input.device(), plan, args.ring_size);
    for (const auto& coord : tensor_coords.coords()) {
        ProgramDescriptor desc;
        const auto pieces = add_program(
            desc, args, &t.input, t.w_uv, t.w_o, output, coord, plan, keep, /*first_cb=*/0, /*first_sem=*/0);
        add_kernels(desc, args, pieces, plan, plan.reducers, /*reduces=*/true, /*token_tiles=*/false);
        add_kernels(desc, args, pieces, plan, plan.grid.subtract(plan.reducers), false, false);
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return workload;
}

}  // namespace ttnn::operations::experimental::deepseek::value_proj_decode
