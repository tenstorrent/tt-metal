// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include "all_to_all_matmul_program_factory.hpp"

#include <array>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "all_to_all_matmul_device_operation.hpp"
#include "all_to_all_matmul_planner.hpp"
#include "kernels/all_to_all_matmul_args.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::experimental::all_to_all_matmul {

using namespace tt::tt_metal;
using namespace ::all_to_all_matmul;

namespace {

constexpr const char* kFactoryKernelDir = "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/";

std::string factory_kernel_path(const char* name) { return std::string(kFactoryKernelDir) + name; }

CBDescriptor plain_cb(
    uint32_t id, uint32_t total_size, const CoreRangeSet& cores, DataType dtype, uint32_t page_size, const Tile& tile) {
    return CBDescriptor{
        .total_size = total_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
            .tile = TileDescriptor(tile)}},
    };
}

uint32_t pack_nbw(const SlotWork& s) {
    TT_FATAL(
        s.nb0 <= nbw_bits::FIELD_MASK && s.nb1 <= nbw_bits::FIELD_MASK && s.m0 <= nbw_bits::FIELD_MASK &&
            s.m1 <= nbw_bits::FIELD_MASK,
        "all_to_all_matmul: slot fields exceed 8 bits");
    return (s.nb0 << nbw_bits::NB0_SHIFT) | (s.nb1 << nbw_bits::NB1_SHIFT) | (s.m0 << nbw_bits::M0_SHIFT) |
           (s.m1 << nbw_bits::M1_SHIFT);
}

}  // namespace

namespace {

// The program of the chip at `coord`.
ProgramDescriptor build_chip_program(
    const AllToAllMatmulParams& attrs,
    const AllToAllMatmulInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const ttnn::MeshCoordinate& coord) {
    const uint32_t num_dataflow_buffers =
        tt::tt_metal::experimental::get_device_properties(*tensor_args.input.device()).num_dataflow_buffers();
    TT_FATAL(
        cb::LAST < num_dataflow_buffers,
        "all_to_all_matmul: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::LAST,
        num_dataflow_buffers);

    const Tensor& input = tensor_args.input;
    const Tensor& weight = tensor_args.weight;
    Tensor& output = outputs.at(0);
    auto* mesh_device = input.device();

    const MeshTopology& topology = mesh_topology(
        mesh_device,
        attrs.cluster_axis,
        attrs.num_links,
        attrs.topology == tt::tt_fabric::Topology::Ring,
        attrs.core_grid);
    const PlanInputs inputs = plan_inputs_of(attrs, topology, input, weight);
    const Plan& plan = solve_plan(topology, inputs);
    const ChipPlan& chip = plan.chips.at(coord);
    TT_FATAL(
        topology.G <= kMaxReadyPositions,
        "all_to_all_matmul: {} chips along cluster_axis exceed the ready_semaphore's {} fields",
        topology.G,
        kMaxReadyPositions);
    // cb_sync slots: the arrival counters [0, slots_per_core_max), then the rope counter
    const uint32_t rope_slot = plan.slots_per_core_max;
    // The landing ring: one block's slots of a core. Row blocks wait for the whole ring to be consumed before
    // signalling "slots freed" (else the ports refill slots compute still reads) and pad each block to the ring's end
    // (so the next block starts at the landing base, where the senders write).
    const uint32_t landing_tiles = plan.cap_tiles;
    const bool qstem = plan.Rt > 0;
    TT_FATAL(
        outputs.size() == (qstem ? 2u : 1u), "all_to_all_matmul: {} outputs for q-stem mode {}", outputs.size(), qstem);
    // rope_seq (q-stem mode); otherwise the kernels' rope accessors take a placeholder and never use it
    Buffer* rope_buffer = qstem ? outputs[1].buffer() : nullptr;

    const uint32_t in_tile = inputs.in_tile_bytes;
    const uint32_t w_tile = inputs.w_tile_bytes;
    const Tile& in_tile_shape = input.tensor_spec().tile();
    const Tile& w_tile_shape = weight.tensor_spec().tile();
    const auto virt = [&](const CoreCoord& c) { return mesh_device->worker_core_from_logical_core(c); };

    ProgramDescriptor desc;

    // ---- circular buffers ----
    // The landing ring is the program's first circular buffer, so it sits at the circular-buffer base, the same L1
    // address on every core of every chip: a port sender writes a remote core's slot at its own cb_a_landed base plus
    // the slot offset. It exists only while the program runs; the senders write into it only after the destination
    // chip's ready, which that chip sends from inside this program. It spans the port cores too (they read the base
    // from it; a port core that does not compute never touches the space).
    const CoreRangeSet exchange_cores = plan.active_cores.merge(plan.all_port_cores);
    desc.cbs.push_back(
        plain_cb(cb::A_LANDED, landing_tiles * in_tile, exchange_cores, input.dtype(), in_tile, in_tile_shape));
    // cb_sync, right after it on the same cores, so it too sits at one address on every core of every chip: this call's
    // arrival counters (a remote port bumps a slot's at its own cb_sync base plus the slot offset) and rope counter.
    // Each owner zeroes its slots at the start of the call, before its chip sends a ready (ZEROED_SEM).
    {
        const uint32_t sync_bytes = (rope_slot + 1) * kSyncSlotBytes;
        desc.cbs.push_back(CBDescriptor{
            .total_size = sync_bytes,
            .core_ranges = exchange_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::SYNC),
                .data_format = datatype_to_dataformat_converter(DataType::UINT32),
                .page_size = sync_bytes}},
        });
    }
    desc.cbs.push_back(plain_cb(
        cb::WEIGHT,
        plan.weight_depth * plan.Kt * plan.block_n * w_tile,
        plan.active_cores,
        weight.dtype(),
        w_tile,
        w_tile_shape));
    desc.cbs.push_back(plain_cb(
        cb::OUT,
        kOutDepth * plan.out_subblock_h * plan.block_n * in_tile,
        plan.active_cores,
        input.dtype(),
        in_tile,
        in_tile_shape));
    desc.cbs.push_back(CBDescriptor{
        .total_size = 2 * plan.batch_chunks * plan.packet_bytes,
        .core_ranges = plan.all_port_cores,  // every chip's port cores: the merged program's buffers are shared
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb::PORT_CHUNKS),
            .data_format = datatype_to_dataformat_converter(input.dtype()),
            .page_size = plan.packet_bytes}},
    });
    if (plan.retile) {
        // One descriptor per core set (the compute and port cores do not form one rectangle).
        for (const CoreRangeSet* crs : {&plan.active_cores, &plan.all_port_cores}) {
            desc.cbs.push_back(
                plain_cb(cb::RETILE_STAGE, plan.stage_tiles * in_tile, *crs, input.dtype(), in_tile, in_tile_shape));
        }
    }
    if (qstem) {
        desc.cbs.push_back(plain_cb(
            cb::ROPE_STAGE, plan.rope_stage_tiles * in_tile, plan.active_cores, input.dtype(), in_tile, in_tile_shape));
    }

    // ---- compute-core reader ----
    KernelDescriptor reader;
    reader.kernel_source = factory_kernel_path("all_to_all_matmul_reader.cpp");
    reader.core_ranges = plan.active_cores;
    reader.compile_time_args.assign(reader_ct::COUNT, 0u);
    {
        auto& ct = reader.compile_time_args;
        ct[reader_ct::CB_A_LANDED] = cb::A_LANDED;
        ct[reader_ct::CB_WEIGHT] = cb::WEIGHT;
        ct[reader_ct::KT] = plan.Kt;
        ct[reader_ct::NT] = plan.Nt;
        ct[reader_ct::BLOCK_N] = plan.block_n;
        ct[reader_ct::NUM_N_BLOCKS] = plan.num_n_blocks;
        ct[reader_ct::B] = inputs.B;
        ct[reader_ct::MQ_T] = plan.Mq_t;
        ct[reader_ct::ST] = plan.St;
        ct[reader_ct::HL] = inputs.Hl;
        ct[reader_ct::IN_TILE_BYTES] = in_tile;
        ct[reader_ct::W_TILE_BYTES] = w_tile;
        ct[reader_ct::MQ] = plan.Mq;
        ct[reader_ct::CB_RETILE_STAGE] = cb::RETILE_STAGE;
        ct[reader_ct::WEIGHT_CHUNK_TILES] = plan.weight_chunk_tiles;
        ct[reader_ct::W_PREFETCH_BLOCKS] = plan.w_prefetch;
        ct[reader_ct::IN_BATCH_STRIDE] = plan.in_batch_stride;
        ct[reader_ct::IN_HEAD_STRIDE] = plan.in_head_stride;
        ct[reader_ct::IN_ROW_STRIDE] = plan.in_row_stride;
        ct[reader_ct::RT] = plan.Rt;
        ct[reader_ct::H] = inputs.H;
        ct[reader_ct::CB_ROPE_STAGE] = cb::ROPE_STAGE;
        ct[reader_ct::ROPE_STAGE_TILES] = plan.rope_stage_tiles;
        ct[reader_ct::ROW_BLOCKS] = plan.row_blocks;
        ct[reader_ct::MQ_T_FULL] = plan.Mq_t_full;
        ct[reader_ct::CAP_TILES] = landing_tiles;
        ct[reader_ct::CB_SYNC] = cb::SYNC;
    }
    TensorAccessorArgs(input.mesh_tensor()).append_to(reader.compile_time_args);
    TensorAccessorArgs(weight.mesh_tensor()).append_to(reader.compile_time_args);
    TensorAccessorArgs(qstem ? *rope_buffer : *input.buffer()).append_to(reader.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.reserve(reader_common::COUNT);
        common.push_back(input.mesh_tensor());   // IN_ADDR
        common.push_back(weight.mesh_tensor());  // W_ADDR
        common.push_back(chip.q);            // MY_Q
        if (qstem) {
            common.push_back(rope_buffer);  // ROPE_ADDR
        } else {
            common.push_back(0u);
        }
        reader.emplace_common_runtime_args(common);
    }
    TT_FATAL(
        reader.common_runtime_args.size() == reader_common::COUNT,
        "all_to_all_matmul: reader common args out of sync with all_to_all_matmul_args.hpp");
    reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = kComputeReaderNoc};

    // ---- compute ----
    KernelDescriptor compute;
    compute.kernel_source = factory_kernel_path("all_to_all_matmul_compute.cpp");
    compute.core_ranges = plan.active_cores;
    compute.compile_time_args.assign(compute_ct::COUNT, 0u);
    {
        auto& ct = compute.compile_time_args;
        ct[compute_ct::CB_A_LANDED] = cb::A_LANDED;
        ct[compute_ct::CB_WEIGHT] = cb::WEIGHT;
        ct[compute_ct::CB_OUT] = cb::OUT;
        ct[compute_ct::BLOCK_M] = plan.block_m;
        ct[compute_ct::KT] = plan.Kt;
        ct[compute_ct::BLOCK_N] = plan.block_n;
        ct[compute_ct::NUM_N_BLOCKS] = plan.num_n_blocks;
        ct[compute_ct::OUT_SUBBLOCK_H] = plan.out_subblock_h;
        ct[compute_ct::OUT_SUBBLOCK_W] = plan.out_subblock_w;
        ct[compute_ct::ROW_BLOCKS] = plan.row_blocks;
        ct[compute_ct::CAP_TILES] = landing_tiles;
    }
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = attrs.fp32_dest_acc_en,
        .math_approx_mode = attrs.math_approx_mode,
    };

    // ---- compute-core writer ----
    KernelDescriptor writer;
    writer.kernel_source = factory_kernel_path("all_to_all_matmul_writer.cpp");
    writer.core_ranges = plan.active_cores;
    writer.compile_time_args.assign(writer_ct::COUNT, 0u);
    {
        auto& ct = writer.compile_time_args;
        ct[writer_ct::CB_OUT] = cb::OUT;
        ct[writer_ct::TILE_BYTES] = in_tile;
        ct[writer_ct::BLOCK_M] = plan.block_m;
        ct[writer_ct::MQ_T] = plan.Mq_t;
        ct[writer_ct::NT] = plan.Nt;
        ct[writer_ct::BLOCK_N] = plan.block_n;
        ct[writer_ct::NUM_N_BLOCKS] = plan.num_n_blocks;
        ct[writer_ct::OUT_SUBBLOCK_H] = plan.out_subblock_h;
        ct[writer_ct::H] = inputs.H;
        ct[writer_ct::ROW_BLOCKS] = plan.row_blocks;
        ct[writer_ct::MQ_T_FULL] = plan.Mq_t_full;
    }
    TensorAccessorArgs(output.mesh_tensor()).append_to(writer.compile_time_args);
    writer.emplace_common_runtime_args({output.mesh_tensor()});
    writer.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = kComputeWriterNoc};
    TT_FATAL(
        writer.common_runtime_args.size() == writer_common::COUNT,
        "all_to_all_matmul: writer common args out of sync with all_to_all_matmul_args.hpp");

    // per-core args of the compute cores
    const size_t n_active = chip.cores.size();
    // Only cores with a slot written by another core (a remote head, a helper or M-split piece) zero their arrival
    // counters and signal ZEROED_SEM, and with row blocks "slots freed" (FREED_SEM) per block. A core with only local
    // heads (or none) is not held back by the exchange and would run ahead through the blocks, so its signals would let
    // a sender start the next block while others still compute.
    auto receives = [](const CoreWork& cw) {
        return std::any_of(cw.slots.begin(), cw.slots.end(), [](const SlotWork& sw) { return sw.wait; });
    };
    const auto n_signal = static_cast<uint32_t>(std::count_if(chip.cores.begin(), chip.cores.end(), receives));
    // The connected ports of this chip (virtual): every one awaits ZEROED_SEM before its first ready.
    std::vector<uint32_t> conn_port_xy;
    for (const PortWork& pw : chip.ports) {
        if (pw.has_conn) {
            const CoreCoord pv = virt(pw.core);
            conn_port_xy.push_back(pv.x);
            conn_port_xy.push_back(pv.y);
        }
    }
    // ports[0] holds the chip's rope counter (q-stem, when rope groups land here) and signals ZEROED_SEM too
    const uint32_t rope_signal = (qstem && chip.rope_expected > 0) ? 1u : 0u;
    reader.runtime_args.reserve(n_active);
    compute.runtime_args.reserve(n_active);
    writer.runtime_args.reserve(n_active);
    for (const CoreWork& cw : chip.cores) {
        const auto n_slots = static_cast<uint32_t>(cw.slots.size());
        std::vector<uint32_t> rd(reader_rt::SLOTS_BASE + (n_slots * reader_slot::COUNT), 0u);
        std::vector<uint32_t> cp(compute_rt::NBW_BASE + n_slots, 0u);
        std::vector<uint32_t> wr(writer_rt::SLOTS_BASE + (n_slots * writer_slot::COUNT), 0u);
        rd[reader_rt::N_SLOTS] = n_slots;
        cp[compute_rt::N_SLOTS] = n_slots;
        wr[writer_rt::N_SLOTS] = n_slots;
        for (uint32_t s = 0; s < n_slots; ++s) {
            const SlotWork& sw = cw.slots[s];
            const uint32_t nbw = pack_nbw(sw);
            const uint32_t r0 = reader_rt::SLOTS_BASE + (s * reader_slot::COUNT);
            rd[r0 + reader_slot::WORD] = (sw.h & reader_slot::HEAD_MASK) |
                                         (static_cast<uint32_t>(sw.wait) << reader_slot::WAIT_SHIFT) |
                                         (sw.pre << reader_slot::PRE_SHIFT);
            rd[r0 + reader_slot::NBW] = nbw;
            if (sw.helper.has_value()) {
                const CoreCoord hv = virt(*sw.helper);
                rd[r0 + reader_slot::FWD] = 1;
                rd[r0 + reader_slot::FWD_X] = hv.x;
                rd[r0 + reader_slot::FWD_Y] = hv.y;
                rd[r0 + reader_slot::FWD_SLOT_OFFSET] = sw.helper_slot * plan.slot_bytes;
                rd[r0 + reader_slot::FWD_ARRIVAL_OFFSET] = sw.helper_slot * kSyncSlotBytes;
            }
            cp[compute_rt::NBW_BASE + s] = nbw;
            const uint32_t w0 = writer_rt::SLOTS_BASE + (s * writer_slot::COUNT);
            wr[w0 + writer_slot::HEAD] = sw.h;
            wr[w0 + writer_slot::NBW] = nbw;
        }
        if (receives(cw)) {
            TT_FATAL(!conn_port_xy.empty(), "all_to_all_matmul: a core receives rows on a chip without a connected port");
            rd.push_back(static_cast<uint32_t>(conn_port_xy.size() / 2));  // N_PORTS
            rd.insert(rd.end(), conn_port_xy.begin(), conn_port_xy.end());
        } else {
            rd.push_back(0u);
        }
        reader.runtime_args.emplace_back(cw.core, std::move(rd));
        compute.runtime_args.emplace_back(cw.core, std::move(cp));
        writer.runtime_args.emplace_back(cw.core, std::move(wr));
    }

    // ---- port reader ----
    KernelDescriptor port_reader;
    port_reader.kernel_source = factory_kernel_path("all_to_all_matmul_port_reader.cpp");
    port_reader.core_ranges = chip.port_cores;
    port_reader.compile_time_args.assign(port_reader_ct::COUNT, 0u);
    {
        auto& ct = port_reader.compile_time_args;
        ct[port_reader_ct::CB_PORT_CHUNKS] = cb::PORT_CHUNKS;
        ct[port_reader_ct::TILE_BYTES] = in_tile;
        ct[port_reader_ct::PACKET_TILES] = plan.packet_tiles;
        ct[port_reader_ct::BATCH_CHUNKS] = plan.batch_chunks;
        ct[port_reader_ct::B] = inputs.B;
        ct[port_reader_ct::MQ_T] = plan.Mq_t;
        ct[port_reader_ct::KT] = plan.Kt;
        ct[port_reader_ct::ST] = plan.St;
        ct[port_reader_ct::HL] = inputs.Hl;
        ct[port_reader_ct::MQ] = plan.Mq;
        ct[port_reader_ct::CB_RETILE_STAGE] = cb::RETILE_STAGE;
        ct[port_reader_ct::PACK] = static_cast<uint32_t>(plan.pack);
        ct[port_reader_ct::WINDOW] = plan.port_window;
        ct[port_reader_ct::IN_BATCH_STRIDE] = plan.in_batch_stride;
        ct[port_reader_ct::IN_HEAD_STRIDE] = plan.in_head_stride;
        ct[port_reader_ct::IN_ROW_STRIDE] = plan.in_row_stride;
        ct[port_reader_ct::RT] = plan.Rt;
        ct[port_reader_ct::ROPE_PACKET_TILES] = plan.rope_packet_tiles;
        ct[port_reader_ct::ROW_BLOCKS] = plan.row_blocks;
        ct[port_reader_ct::MQ_T_FULL] = plan.Mq_t_full;
    }
    TensorAccessorArgs(input.mesh_tensor()).append_to(port_reader.compile_time_args);
    port_reader.emplace_common_runtime_args({input.mesh_tensor()});
    port_reader.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = kPortReaderNoc};
    TT_FATAL(
        port_reader.common_runtime_args.size() == port_reader_common::COUNT,
        "all_to_all_matmul: port reader common args out of sync with all_to_all_matmul_args.hpp");

    // ---- port sender ----
    KernelDescriptor port_sender;
    port_sender.kernel_source = factory_kernel_path("all_to_all_matmul_port_sender.cpp");
    port_sender.core_ranges = chip.port_cores;
    port_sender.compile_time_args.assign(port_sender_ct::COUNT, 0u);
    {
        auto& ct = port_sender.compile_time_args;
        ct[port_sender_ct::CB_PORT_CHUNKS] = cb::PORT_CHUNKS;
        ct[port_sender_ct::TILE_BYTES] = in_tile;
        ct[port_sender_ct::PACKET_TILES] = plan.packet_tiles;
        ct[port_sender_ct::BATCH_CHUNKS] = plan.batch_chunks;
        ct[port_sender_ct::SLOT_TILES] = plan.slot_tiles;
        ct[port_sender_ct::MAX_HEADERS] = kMaxPacketHeaders;
        ct[port_sender_ct::PACK] = static_cast<uint32_t>(plan.pack);
        ct[port_sender_ct::RT] = plan.Rt;
        ct[port_sender_ct::ROPE_PACKET_TILES] = plan.rope_packet_tiles;
        ct[port_sender_ct::B] = inputs.B;
        ct[port_sender_ct::H] = inputs.H;
        ct[port_sender_ct::MQ_T] = plan.Mq_t;
        ct[port_sender_ct::ROW_BLOCKS] = plan.row_blocks;
        ct[port_sender_ct::MQ_T_FULL] = plan.Mq_t_full;
        ct[port_sender_ct::CB_A_LANDED] = cb::A_LANDED;
        ct[port_sender_ct::CB_SYNC] = cb::SYNC;
        ct[port_sender_ct::ROPE_SLOT] = rope_slot;
    }
    TensorAccessorArgs(qstem ? *rope_buffer : *output.buffer()).append_to(port_sender.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        if (qstem) {
            common.push_back(rope_buffer);  // ROPE_ADDR
        } else {
            common.push_back(0u);
        }
        common.push_back(attrs.ready_semaphore_address);  // READY_ADDR
        common.push_back(chip.q);                         // MY_Q
        port_sender.emplace_common_runtime_args(common);
    }
    port_sender.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = kPortSenderNoc};
    TT_FATAL(
        port_sender.common_runtime_args.size() == port_sender_common::COUNT,
        "all_to_all_matmul: port sender common args out of sync with all_to_all_matmul_args.hpp");

    const auto src_node = mesh_device->get_fabric_node_id(coord);
    // Program semaphores of the port cores (sem::ZEROED, sem::FREED), before the fabric connections take theirs.
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = sem::ZEROED, .core_type = tt::CoreType::WORKER, .core_ranges = plan.all_port_cores, .initial_value = 0});
    if (plan.row_blocks > 1) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem::FREED, .core_type = tt::CoreType::WORKER, .core_ranges = plan.all_port_cores, .initial_value = 0});
    }
    // Fabric connections are appended to the descriptor (they may add semaphores to it): collect the args first.
    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> sender_args;
    sender_args.reserve(chip.ports.size());
    for (const PortWork& pw : chip.ports) {
        std::vector<uint32_t> rd(port_reader_rt::ENTRIES_BASE, 0u);
        rd[port_reader_rt::N_ENTRIES] = static_cast<uint32_t>(pw.entries.size());
        rd.insert(rd.end(), pw.entries.begin(), pw.entries.end());
        rd.push_back(static_cast<uint32_t>(pw.rope_entries.size()));  // N_ROPE
        rd.insert(rd.end(), pw.rope_entries.begin(), pw.rope_entries.end());
        port_reader.runtime_args.emplace_back(pw.core, std::move(rd));

        TT_FATAL(
            pw.dests.size() <= kMaxPacketHeaders,
            "all_to_all_matmul: a port with {} destinations exceeds the header pool",
            pw.dests.size());
        std::vector<uint32_t> args(port_sender_rt::DESTS_BASE, 0u);
        args[port_sender_rt::HAS_CONN] = static_cast<uint32_t>(pw.has_conn);
        args[port_sender_rt::N_DEST] = static_cast<uint32_t>(pw.dests.size());
        args[port_sender_rt::HDRS_PER_DEST] = pw.hdrs_per_dest;
        // the chip's rope arrival counter sits on its ports[0]
        args[port_sender_rt::ROPE_WAIT] =
            (qstem && pw.core == topology.chips.at(coord).ports[0]) ? chip.rope_expected : 0u;
        for (const PortDest& dest : pw.dests) {
            const auto node = mesh_device->get_fabric_node_id(dest.coord);
            std::array<uint32_t, port_sender_dest::COUNT> rec{};
            rec[port_sender_dest::CHIP_ID] = static_cast<uint32_t>(node.chip_id);
            rec[port_sender_dest::MESH_ID] = static_cast<uint32_t>(*node.mesh_id);
            // the field the destination's ready lands in: its ring position
            rec[port_sender_dest::READY] = dest.ready_index.has_value() ? 1u + topology.chips.at(dest.coord).p : 0u;
            const CoreCoord rope_core = virt(topology.chips.at(dest.coord).ports[0]);
            rec[port_sender_dest::ROPE_X] = rope_core.x;
            rec[port_sender_dest::ROPE_Y] = rope_core.y;
            if (dest.via.has_value()) {
                const auto via_node = mesh_device->get_fabric_node_id(*dest.via);
                const auto dir_in = tt::tt_fabric::get_eth_forwarding_direction(*mesh_device, src_node, via_node);
                const auto dir_on = tt::tt_fabric::get_eth_forwarding_direction(*mesh_device, via_node, node);
                TT_FATAL(
                    via_node.mesh_id == node.mesh_id && dir_in.has_value() && dir_in == dir_on,
                    "all_to_all_matmul: the long-way route {}->{}->{} does not continue straight ({} then {})",
                    src_node.chip_id,
                    via_node.chip_id,
                    node.chip_id,
                    dir_in.has_value() ? static_cast<int>(*dir_in) : -1,
                    dir_on.has_value() ? static_cast<int>(*dir_on) : -1);
                rec[port_sender_dest::VIA] = 1u + static_cast<uint32_t>(via_node.chip_id);
            }
            args.insert(args.end(), rec.begin(), rec.end());
        }
        args.push_back(static_cast<uint32_t>(pw.readies.size()));
        for (const PortReady& ready : pw.readies) {
            const CoreCoord rc = virt(ready.target_port_core);
            std::array<uint32_t, port_sender_ready::COUNT> rec{};
            rec[port_sender_ready::DEST_INDEX] = ready.dest_index;
            rec[port_sender_ready::X] = rc.x;
            rec[port_sender_ready::Y] = rc.y;
            args.insert(args.end(), rec.begin(), rec.end());
        }
        args.push_back(static_cast<uint32_t>(pw.subs.size()));
        for (const PortSub& sub : pw.subs) {
            const CoreCoord cv = virt(sub.core);
            std::array<uint32_t, port_sender_sub::COUNT> rec{};
            rec[port_sender_sub::WORD0] =
                (sub.dest_index & port_sender_sub::DEST_MASK) | (sub.tiles << port_sender_sub::TILES_SHIFT);
            rec[port_sender_sub::X] = cv.x;
            rec[port_sender_sub::Y] = cv.y;
            rec[port_sender_sub::SLOT_OFFSET] = sub.slot * plan.slot_bytes;
            rec[port_sender_sub::ARRIVAL_OFFSET] = sub.slot * kSyncSlotBytes;
            args.insert(args.end(), rec.begin(), rec.end());
        }
        args.push_back(static_cast<uint32_t>(pw.rope_entries.size()));  // N_ROPE
        for (size_t e = 0; e < pw.rope_entries.size(); ++e) {
            TT_FATAL(pw.rope_heads[e] <= port_sender_rope::HEAD_MASK, "all_to_all_matmul: head index exceeds 16 bits");
            args.push_back(pw.rope_heads[e] | (pw.rope_dest_index[e] << port_sender_rope::DEST_SHIFT));
        }
        const bool rope_holder = args[port_sender_rt::ROPE_WAIT] != 0;
        args.push_back(rope_holder ? static_cast<uint32_t>(conn_port_xy.size() / 2) : 0u);  // N_ZERO_SIGNAL
        if (rope_holder) {
            args.insert(args.end(), conn_port_xy.begin(), conn_port_xy.end());
        }
        if (pw.has_conn) {
            args.push_back(n_signal + rope_signal);  // ZEROED_WAIT
            args.push_back(n_signal);                // N_FREED: compute cores that signal FREED_SEM per block
            const auto dst_node = mesh_device->get_fabric_node_id(pw.peer);
            tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
                *mesh_device, src_node, dst_node, pw.link, desc, pw.core, args, tt::CoreType::WORKER);
        }
        sender_args.emplace_back(pw.core, std::move(args));
    }
    for (auto& [core, args] : sender_args) {
        port_sender.runtime_args.emplace_back(core, std::move(args));
    }

    // Kernel order is kernel_index::{READER, COMPUTE, WRITER, PORT_READER, PORT_SENDER}.
    desc.kernels.reserve(kernel_index::COUNT);
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(compute));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(port_reader));
    desc.kernels.push_back(std::move(port_sender));
    return desc;
}

}  // namespace

WorkloadDescriptor AllToAllMatmulProgramFactory::create_workload_descriptor(
    const AllToAllMatmulParams& attrs,
    const AllToAllMatmulInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    WorkloadDescriptor workload;
    workload.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        workload.programs.push_back(
            {ttnn::MeshCoordinateRange(coord), build_chip_program(attrs, tensor_args, outputs, coord)});
    }
    return workload;
}

std::optional<std::vector<uint32_t>> AllToAllMatmulProgramFactory::idle_runtime_args(
    size_t kernel_index, const CoreCoord& /*core*/) {
    switch (kernel_index) {
        case kernel_index::PORT_READER: {
            std::vector<uint32_t> args(port_reader_rt::ENTRIES_BASE + 1, 0u);  // N_ENTRIES = 0, N_ROPE = 0
            return args;
        }
        case kernel_index::PORT_SENDER: {
            // HAS_CONN = 0 returns before anything else (ROPE_WAIT = 0); the zero ready, sub, rope and zero-signal counts
            // keep the layout whole.
            std::vector<uint32_t> args(port_sender_rt::DESTS_BASE + 4, 0u);
            return args;
        }
        default: return std::nullopt;  // the compute cores are the same on every chip
    }
}

}  // namespace ttnn::operations::experimental::all_to_all_matmul
