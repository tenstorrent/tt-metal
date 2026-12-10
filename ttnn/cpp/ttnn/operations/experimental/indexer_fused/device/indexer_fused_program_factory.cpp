// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/runtime_args_data.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt_stl/indestructible.hpp>

#include "indexer_fused_device_operation.hpp"
#include "indexer_fused_planner.hpp"
#include "kernels/indexer_fused_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/per_device_program_merge.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::experimental::indexer_fused {

using namespace tt::tt_metal;

namespace {

namespace ifa = ::indexer_fused;
namespace pl = planner;
using ArgVec = std::vector<std::variant<uint32_t, Buffer*>>;

constexpr const char* kIndexerFusedKernelDir = "ttnn/cpp/ttnn/operations/experimental/indexer_fused/device/kernels/";
using pl::kTileRowTiles;

std::string indexer_fused_kernel(const char* name) { return std::string(kIndexerFusedKernelDir) + name; }

uint32_t dtype_tile_bytes(DataType dt) { return tt::tile_size(datatype_to_dataformat_converter(dt)); }

CBDescriptor local_cb(uint32_t id, DataType dt, uint32_t pages, const CoreRangeSet& cores, uint32_t page_size = 0) {
    const uint32_t page = page_size != 0 ? page_size : dtype_tile_bytes(dt);
    return CBDescriptor{
        .total_size = pages * page,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id),
            .data_format = datatype_to_dataformat_converter(dt),
            .page_size = page}},
    };
}

KernelDescriptor::RTArgList as_arg_list(const ArgVec& values) {
    KernelDescriptor::RTArgList list;
    list.reserve(values.size());
    for (const auto& v : values) {
        std::visit([&list](auto x) { list.push_back(x); }, v);
    }
    return list;
}

Buffer* optional_buffer(const std::optional<Tensor>& t) { return t.has_value() ? t->buffer() : nullptr; }

// The neighbour of `coord` along its TP group in direction dir, if any.
std::optional<ttnn::MeshCoordinate> tp_peer(const pl::Plan& plan, const ttnn::MeshCoordinate& coord, uint32_t dir) {
    const auto st = pl::st_of(coord[0], coord[1], plan.in.sp_axis);
    const uint32_t s = st[0];
    const uint32_t t = st[1];
    const uint32_t G = plan.G;
    uint32_t nt = 0;
    if (plan.ring) {
        nt = dir == pl::FWD ? (t + 1) % G : (t + G - 1) % G;
    } else if (dir == pl::FWD) {
        if (t + 1 >= G) {
            return std::nullopt;
        }
        nt = t + 1;
    } else {
        if (t == 0) {
            return std::nullopt;
        }
        nt = t - 1;
    }
    return plan.in.sp_axis == 0 ? ttnn::MeshCoordinate(s, nt) : ttnn::MeshCoordinate(nt, s);
}

DataMovementConfigDescriptor dm_config(DataMovementProcessor risc, NOC noc) {
    return DataMovementConfigDescriptor{.processor = risc, .noc = noc};
}

NOC other_noc(NOC noc) { return noc == NOC::NOC_0 ? NOC::NOC_1 : NOC::NOC_0; }

}  // namespace

CoreRangeSet resources_a_region(const distributed::MeshDevice& mesh) {
    const CoreCoord grid = mesh.compute_with_storage_grid_size();
    return CoreRangeSet(CoreRange(CoreCoord(pl::kQGridX, 1), CoreCoord(grid.x - 1, grid.y - 1)));
}

CoreRangeSet resources_port_row(const distributed::MeshDevice& mesh) {
    const CoreCoord grid = mesh.compute_with_storage_grid_size();
    return CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, 0)));
}

TensorSpec resources_mailbox_spec(const distributed::MeshDevice& mesh, BufferType buffer_type) {
    const CoreCoord grid = mesh.compute_with_storage_grid_size();
    const auto gx = static_cast<uint32_t>(grid.x);
    const auto gy = static_cast<uint32_t>(grid.y);
    const uint32_t words = (gx - pl::kQGridX) * (gy - 1) * pl::kMailboxSlotBytes / sizeof(uint32_t);
    const MemoryConfig mb_mc(
        TensorMemoryLayout::HEIGHT_SHARDED,
        buffer_type,
        ShardSpec(resources_port_row(mesh), {1, words}, ShardOrientation::ROW_MAJOR));
    return TensorSpec(ttnn::Shape({gx, words}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), mb_mc));
}

IndexerFusedResources create_resources(distributed::MeshDevice& mesh, BufferType type) {
    const TensorSpec spec = resources_mailbox_spec(mesh, type);
    Tensor mailbox = Tensor::from_vector(std::vector<uint32_t>(spec.logical_shape().volume(), 0u), spec, &mesh);
    const CoreRangeSet a_region = resources_a_region(mesh);
    std::array<GlobalSemaphore, 4> arrive{
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0, type),
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0, type),
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0, type),
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0, type)};
    GlobalSemaphore ready = ttnn::global_semaphore::create_global_semaphore(&mesh, resources_port_row(mesh), 0, type);
    // Every counter is zero before any chip's first call increments a neighbour's.
    tt::tt_metal::distributed::Synchronize(&mesh, std::nullopt);
    return IndexerFusedResources{.mailbox = std::move(mailbox), .arrive = std::move(arrive), .ready = std::move(ready)};
}

ProgramDescriptor IndexerFusedProgramFactory::create_descriptor(
    const IndexerFusedParams& attrs,
    const IndexerFusedInputs& tensors,
    IndexerFusedOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const uint32_t num_dataflow_buffers =
        tt::tt_metal::experimental::get_device_properties(*tensors.hidden_states.device()).num_dataflow_buffers();
    TT_FATAL(
        ifa::cb::MAX_ID < num_dataflow_buffers,
        "indexer_fused: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ifa::cb::MAX_ID,
        num_dataflow_buffers);
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "indexer_fused: one program per mesh coordinate");
    const ttnn::MeshCoordinate& coord = *mesh_dispatch_coordinate;

    const auto plan_held = plan_of(attrs, tensors);
    const pl::Plan& plan = *plan_held;
    auto* mesh = tensors.hidden_states.device();

    const Tensor& hidden = tensors.hidden_states;
    const Tensor& qr = tensors.qr;
    const Tensor& wk = tensors.wk;
    const Tensor& gamma = tensors.k_norm_weight;
    const Tensor& beta = tensors.k_norm_bias;
    const Tensor& wq_b = tensors.wq_b;
    const Tensor& wp = tensors.weights_proj;
    const Tensor& cache = tensors.index_kv_cache;
    // Positions: tensor mode reads element 0 of the three position tensors on device; scalar mode passes the values in
    // the same common-arg slots, and a placeholder accessor (gamma) keeps the accessor chains' offsets.
    const bool pos_scalar = attrs.pos_scalar;
    Buffer* const pos_ta = pos_scalar ? gamma.buffer() : tensors.kv_actual_global->buffer();
    auto pos_arg = [pos_scalar](const std::optional<Tensor>& x, uint32_t value) -> std::variant<uint32_t, Buffer*> {
        if (pos_scalar) {
            return value;
        }
        return x->buffer();
    };
    const auto kv_arg = pos_arg(tensors.kv_actual_global, attrs.kv_value);
    const Tensor& q_out = outputs.at(0);
    const Tensor& w_out = outputs.at(1);

    const bool rope = plan.in.rope;
    const uint32_t rope_flag = rope ? 1u : 0u;
    const uint32_t R = plan.R;
    const uint32_t Hw = plan.Hw;
    const uint32_t kb_q = plan.blocking.kb_q;
    const uint32_t rope_rows = plan.blocking.rope_rows;
    const uint32_t depth_wp = plan.blocking.depth_wp;
    const uint32_t row_blocks = plan.blocking.row_blocks;
    const uint32_t num_kb_q = plan.Kt_q / kb_q;
    const uint32_t ring_flag = plan.ring ? 1u : 0u;
    const uint32_t pos_page = pos_scalar ? 0u : static_cast<uint32_t>(pos_ta->aligned_page_size());
    const uint32_t bf16_tile = dtype_tile_bytes(DataType::BFLOAT16);
    const uint32_t bf8_tile = dtype_tile_bytes(DataType::BFLOAT8_B);
    const uint32_t xtile = dtype_tile_bytes(pl::kExchangeDtype);
    const uint32_t rope_tile = bf16_tile;
    const uint32_t T_local_tiles = cache.logical_shape()[2] / tt::constants::TILE_HEIGHT;
    const uint32_t payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    const uint32_t eps_bits = std::bit_cast<uint32_t>(static_cast<float>(attrs.epsilon));
    const auto st = pl::st_of(coord[0], coord[1], plan.in.sp_axis);
    const uint32_t s = st[0];
    const uint32_t t = st[1];

    // nope: placeholder accessors (k_norm_weight's layout, never constructed by the kernels) and zero addresses.
    Buffer* cos_buf = optional_buffer(tensors.cos_matrix);
    Buffer* sin_buf = optional_buffer(tensors.sin_matrix);
    Buffer* trans_buf = optional_buffer(tensors.trans_matrix);
    Buffer* rot_buf = optional_buffer(tensors.rotation);
    Buffer* cos_ta = rope ? cos_buf : gamma.buffer();
    Buffer* sin_ta = rope ? sin_buf : gamma.buffer();
    Buffer* trans_ta = rope ? trans_buf : gamma.buffer();
    Buffer* rot_ta = rope ? rot_buf : gamma.buffer();

    const CoreRangeSet q_inj_crs = pl::merged(plan.qr_senders);
    const CoreRangeSet kw_inj_crs = pl::merged(plan.kw_senders);
    const CoreRangeSet q_group = q_inj_crs.merge(plan.q_crs);
    const CoreRangeSet a_group = kw_inj_crs.merge(plan.cells_crs);

    // Q subblock: one head (4 tiles) per subblock row under rope_hadamard, else the widest that fits fp32 DEST.
    uint32_t q_sb_h = 1;
    uint32_t q_sb_w = kTileRowTiles;
    if (!rope) {
        q_sb_w = pl::largest_divisor_le(plan.C, pl::kQSubblockDestLimit);
        q_sb_h = pl::largest_divisor_le(plan.Rb / row_blocks, std::max(1u, pl::kQSubblockDestLimit / q_sb_w));
    }
    const uint32_t q_wr_rows = rope ? plan.q_out_rows : q_sb_h;

    ProgramDescriptor desc;

    // ---- circular buffers: exchange (first), Q group (+ qr injector), A group (+ [wk | wp] injector), ports ----
    // The exchange CBs are the program's first, on the A group and the ports, so each sits at the same L1 address on
    // every core of every chip: a port reads a cell's cb_kw_send and writes a neighbour's landing zone at its own
    // CB's address. They exist only while the program runs; a port sends into a neighbour's landing zones only after
    // that chip's ready, which it sends from inside this program. The [wk | wp] injector holds them too, so the
    // A-group CBs it multicasts into sit at its own addresses on the cells.
    const CoreRangeSet exchange_crs = a_group.merge(plan.ports_crs);
    for (const auto& c : pl::exchange_cbs(plan, row_blocks)) {
        desc.cbs.push_back(local_cb(c.id, c.dtype, c.pages, exchange_crs, c.page_size));
    }
    for (const auto& c : pl::q_cbs(plan, kb_q, rope_rows, row_blocks)) {
        desc.cbs.push_back(local_cb(c.id, c.dtype, c.pages, q_group, c.page_size));
    }
    for (const auto& c : pl::a_cbs(plan, depth_wp, row_blocks)) {
        desc.cbs.push_back(local_cb(c.id, c.dtype, c.pages, a_group, c.page_size));
    }
    for (const auto& c : pl::port_cbs(plan, row_blocks)) {
        desc.cbs.push_back(local_cb(c.id, c.dtype, c.pages, plan.ports_crs, c.page_size));
    }

    // Virtual coordinates of the ports (index port_index(d, l)) and of the A cells.
    std::vector<uint32_t> port_coords;
    port_coords.reserve(2 * plan.ports.size());
    for (const auto& p : plan.ports) {
        const CoreCoord v = mesh->worker_core_from_logical_core(p);
        port_coords.push_back(static_cast<uint32_t>(v.x));
        port_coords.push_back(static_cast<uint32_t>(v.y));
    }
    std::vector<uint32_t> cell_coords;
    cell_coords.reserve(2 * plan.cells.size());
    for (const auto& c : plan.cells) {
        const CoreCoord v = mesh->worker_core_from_logical_core(c);
        cell_coords.push_back(static_cast<uint32_t>(v.x));
        cell_coords.push_back(static_cast<uint32_t>(v.y));
    }
    // The caller's resources: their addresses are in the program key.
    const std::array<uint32_t, 4> arrive{
        attrs.arrive_k_fwd_addr, attrs.arrive_k_bwd_addr, attrs.arrive_w_fwd_addr, attrs.arrive_w_bwd_addr};
    const uint32_t ready_addr = attrs.ready_addr;

    // ---- qr injector ----
    KernelDescriptor qr_inj;
    {
        namespace ct = ifa::qr_inj_ct;
        namespace cm = ifa::qr_inj_common;
        qr_inj.kernel_source = indexer_fused_kernel("qr_injector.cpp");
        qr_inj.core_ranges = q_inj_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_QR_BLOCK] = ifa::cb::QR_BLOCK;
        c[ct::RB] = plan.Rb;
        c[ct::KB_Q] = kb_q;
        c[ct::KT_Q] = plan.Kt_q;
        c[ct::TILE_BYTES] = dtype_tile_bytes(qr.dtype());
        c[ct::DEPTH] = pl::kDepthQ;
        c[ct::ROPE] = rope_flag;
        c[ct::CB_ROPE_CS] = ifa::cb::Q_ROPE_CS;
        c[ct::CB_ROT] = ifa::cb::Q_ROT;
        c[ct::CB_TRANS] = ifa::cb::Q_TRANS;
        c[ct::ROPE_TILE_BYTES] = rope_tile;
        c[ct::S] = plan.in.S;
        c[ct::SP] = plan.sp;
        c[ct::POS_PAGE_BYTES] = pos_page;
        c[ct::POS_IS_SCALAR] = pos_scalar ? 1u : 0u;
        c[ct::ROPE_ROWS] = plan.q_out_rows;
        c[ct::CS_DEPTH] = plan.q_out_depth;
        c[ct::ROW_BLOCKS] = row_blocks;
        TensorAccessorArgs(*qr.buffer()).append_to(c);
        TensorAccessorArgs(*pos_ta).append_to(c);
        TensorAccessorArgs(*cos_ta).append_to(c);
        TensorAccessorArgs(*sin_ta).append_to(c);
        TensorAccessorArgs(*rot_ta).append_to(c);
        TensorAccessorArgs(*trans_ta).append_to(c);
        qr_inj.compile_time_args = std::move(c);
        ArgVec common(cm::COUNT, 0u);
        common[cm::QR_ADDR] = qr.buffer();
        common[cm::KV_ADDR] = kv_arg;
        common[cm::COS_ADDR] = cos_buf;
        common[cm::SIN_ADDR] = sin_buf;
        common[cm::ROT_ADDR] = rot_buf;
        common[cm::TRANS_ADDR] = trans_buf;
        common[cm::P] = t;
        common[cm::S] = s;
        qr_inj.emplace_common_runtime_args(as_arg_list(common));
        qr_inj.config = dm_config(DataMovementProcessor::RISCV_1, pl::kQrMcastNoc);
    }

    auto q_n0_of = [&plan](const CoreCoord& core) {
        for (size_t i = 0; i < plan.q_cores.size(); ++i) {
            if (plan.q_cores[i] == core) {
                return plan.q_n0[i];
            }
        }
        TT_THROW("indexer_fused: {} is not a Q core", core);
    };

    // ---- Q readers / writers (one per NoC group), Q compute ----
    std::vector<KernelDescriptor> q_readers;
    std::vector<KernelDescriptor> q_writers;
    q_readers.reserve(plan.q_noc_groups.size());
    q_writers.reserve(plan.q_noc_groups.size());
    for (const auto& group : plan.q_noc_groups) {
        KernelDescriptor rd;
        {
            namespace ct = ifa::q_reader_ct;
            rd.kernel_source = indexer_fused_kernel("q_reader.cpp");
            rd.core_ranges = group.crs;
            std::vector<uint32_t> c(ct::COUNT);
            c[ct::CB_QR_BLOCK] = ifa::cb::QR_BLOCK;
            c[ct::CB_WQB_BLOCK] = ifa::cb::WQB_BLOCK;
            c[ct::RB] = plan.Rb;
            c[ct::KB_Q] = kb_q;
            c[ct::C] = plan.C;
            c[ct::KT_Q] = plan.Kt_q;
            c[ct::NQ_T] = plan.Nq_t;
            c[ct::WQB_TILE_BYTES] = dtype_tile_bytes(wq_b.dtype());
            c[ct::ROPE] = rope_flag;
            c[ct::CB_ROPE_CS] = ifa::cb::Q_ROPE_CS;
            c[ct::CB_ROT] = ifa::cb::Q_ROT;
            c[ct::CB_TRANS] = ifa::cb::Q_TRANS;
            c[ct::ROPE_ROWS] = plan.q_out_rows;
            c[ct::COL_STRIDE] = plan.col_stride;
            c[ct::ROW_BLOCKS] = row_blocks;
            TensorAccessorArgs(*wq_b.buffer()).append_to(c);
            rd.compile_time_args = std::move(c);
            ArgVec common(ifa::q_reader_common::COUNT, 0u);
            common[ifa::q_reader_common::WQB_ADDR] = wq_b.buffer();
            rd.emplace_common_runtime_args(as_arg_list(common));
            rd.config = dm_config(DataMovementProcessor::RISCV_1, group.noc);
        }
        KernelDescriptor wr;
        {
            namespace ct = ifa::q_writer_ct;
            wr.kernel_source = indexer_fused_kernel("q_writer.cpp");
            wr.core_ranges = group.crs;
            std::vector<uint32_t> c(ct::COUNT);
            c[ct::CB_Q_OUT] = ifa::cb::Q_OUT;
            c[ct::RB] = plan.Rb;
            c[ct::C] = plan.C;
            c[ct::SB_H] = q_sb_h;
            c[ct::SB_W] = q_sb_w;
            c[ct::Q_TILE_BYTES] = bf8_tile;
            c[ct::OUT_ROWS] = q_wr_rows;
            c[ct::COL_STRIDE] = plan.col_stride;
            TensorAccessorArgs(*q_out.buffer()).append_to(c);
            wr.compile_time_args = std::move(c);
            ArgVec common(ifa::q_writer_common::COUNT, 0u);
            common[ifa::q_writer_common::Q_ADDR] = q_out.buffer();
            wr.emplace_common_runtime_args(as_arg_list(common));
            wr.config = dm_config(DataMovementProcessor::RISCV_0, other_noc(group.noc));
        }
        for (const auto& core : group.cores) {
            ArgVec per_core(ifa::q_core_rt::COUNT, 0u);
            per_core[ifa::q_core_rt::N0] = q_n0_of(core);
            rd.emplace_runtime_args(core, per_core);
            wr.emplace_runtime_args(core, per_core);
        }
        q_readers.push_back(std::move(rd));
        q_writers.push_back(std::move(wr));
    }

    KernelDescriptor q_compute;
    {
        namespace ct = ifa::q_compute_ct;
        q_compute.kernel_source = indexer_fused_kernel("q_compute.cpp");
        q_compute.core_ranges = plan.q_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_QR_BLOCK] = ifa::cb::QR_BLOCK;
        c[ct::CB_WQB_BLOCK] = ifa::cb::WQB_BLOCK;
        c[ct::CB_Q_INTERM] = ifa::cb::Q_INTERM;
        c[ct::CB_Q_OUT] = ifa::cb::Q_OUT;
        c[ct::RB] = plan.Rb;
        c[ct::C] = plan.C;
        c[ct::KB_Q] = kb_q;
        c[ct::NUM_K_BLOCKS] = num_kb_q;
        c[ct::SB_H] = q_sb_h;
        c[ct::SB_W] = q_sb_w;
        c[ct::ROPE] = rope_flag;
        c[ct::CB_ROPE_CS] = ifa::cb::Q_ROPE_CS;
        c[ct::CB_ROT] = ifa::cb::Q_ROT;
        c[ct::CB_TRANS] = ifa::cb::Q_TRANS;
        c[ct::CB_ROT_EXT] = ifa::cb::Q_ROT_EXT;
        c[ct::CB_ROPE_IN] = ifa::cb::Q_ROPE_IN;
        c[ct::ROPE_ROWS] = rope_rows;
        c[ct::ROW_BLOCKS] = row_blocks;
        q_compute.compile_time_args = std::move(c);
        q_compute.config = ComputeConfigDescriptor{
            .math_fidelity = attrs.math_fidelity,
            .fp32_dest_acc_en = true,  // Q_FP32_ACCUMULATE: the Q matmul accumulates in fp32 whatever the floor
            .math_approx_mode = false,
        };
    }

    // ---- [wk | wp] injector ----
    KernelDescriptor kw_inj;
    {
        namespace ct = ifa::kw_inj_ct;
        namespace cm = ifa::kw_inj_common;
        kw_inj.kernel_source = indexer_fused_kernel("wkwp_injector.cpp");
        kw_inj.core_ranges = kw_inj_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_WK_BLOCK] = ifa::cb::WK_BLOCK;
        c[ct::CB_WP_BLOCK] = ifa::cb::WP_BLOCK;
        c[ct::KB_A] = plan.kb_a;
        c[ct::KT_A] = plan.Kt_a;
        c[ct::HW] = Hw;
        c[ct::WK_TILE_BYTES] = dtype_tile_bytes(wk.dtype());
        c[ct::WP_TILE_BYTES] = dtype_tile_bytes(wp.dtype());
        c[ct::DEPTH_WK] = pl::kDepthA;
        c[ct::ROPE] = rope_flag;
        c[ct::CB_ROT] = ifa::cb::A_ROT;
        c[ct::CB_TRANS] = ifa::cb::A_TRANS;
        c[ct::ROPE_TILE_BYTES] = rope_tile;
        c[ct::DEPTH_WP] = depth_wp;
        c[ct::ROW_BLOCKS] = row_blocks;
        TensorAccessorArgs(*wk.buffer()).append_to(c);
        TensorAccessorArgs(*wp.buffer()).append_to(c);
        TensorAccessorArgs(*rot_ta).append_to(c);
        TensorAccessorArgs(*trans_ta).append_to(c);
        kw_inj.compile_time_args = std::move(c);
        ArgVec common(cm::COUNT, 0u);
        common[cm::WK_ADDR] = wk.buffer();
        common[cm::WP_ADDR] = wp.buffer();
        common[cm::ROT_ADDR] = rot_buf;
        common[cm::TRANS_ADDR] = trans_buf;
        kw_inj.emplace_common_runtime_args(as_arg_list(common));
        kw_inj.config = dm_config(DataMovementProcessor::RISCV_1, pl::kKwMcastNoc);
    }

    // ---- A reader, compute, writer ----
    KernelDescriptor a_reader;
    KernelDescriptor a_compute;
    KernelDescriptor a_writer;
    {
        namespace ct = ifa::a_reader_ct;
        namespace cm = ifa::a_reader_common;
        a_reader.kernel_source = indexer_fused_kernel("indexer_fused_reader.cpp");
        a_reader.core_ranges = plan.cells_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_HIDDEN_BAND] = ifa::cb::HIDDEN_BAND;
        c[ct::CB_WK_BLOCK] = ifa::cb::WK_BLOCK;
        c[ct::CB_WP_BLOCK] = ifa::cb::WP_BLOCK;
        c[ct::CB_META] = ifa::cb::META;
        c[ct::CB_GAMMA] = ifa::cb::GAMMA;
        c[ct::CB_BETA] = ifa::cb::BETA;
        c[ct::CB_REDUCE_SCALER] = ifa::cb::REDUCE_SCALER;
        c[ct::R] = R;
        c[ct::KT_A] = plan.Kt_a;
        c[ct::KB_A] = plan.kb_a;
        c[ct::HW] = Hw;
        c[ct::S_T] = plan.S_t;
        c[ct::RB] = plan.Rb;
        c[ct::G] = plan.G;
        c[ct::RING] = ring_flag;
        c[ct::SP] = plan.sp;
        c[ct::S] = plan.in.S;
        c[ct::HIDDEN_TILE_BYTES] = dtype_tile_bytes(hidden.dtype());
        c[ct::AFFINE_TILE_BYTES] = dtype_tile_bytes(gamma.dtype());
        c[ct::POS_PAGE_BYTES] = pos_page;
        c[ct::POS_IS_SCALAR] = pos_scalar ? 1u : 0u;
        c[ct::ROPE] = rope_flag;
        c[ct::CB_ROPE_CS] = ifa::cb::A_ROPE_CS;
        c[ct::CB_ROT] = ifa::cb::A_ROT;
        c[ct::CB_TRANS] = ifa::cb::A_TRANS;
        c[ct::ROPE_TILE_BYTES] = rope_tile;
        c[ct::ROW_BLOCKS] = row_blocks;
        TensorAccessorArgs(*hidden.buffer()).append_to(c);
        TensorAccessorArgs(*gamma.buffer()).append_to(c);
        TensorAccessorArgs(*beta.buffer()).append_to(c);
        TensorAccessorArgs(*pos_ta).append_to(c);
        TensorAccessorArgs(*cos_ta).append_to(c);
        TensorAccessorArgs(*sin_ta).append_to(c);
        a_reader.compile_time_args = std::move(c);
        ArgVec common(cm::COUNT, 0u);
        common[cm::HIDDEN_ADDR] = hidden.buffer();
        common[cm::GAMMA_ADDR] = gamma.buffer();
        common[cm::BETA_ADDR] = beta.buffer();
        common[cm::KV_ADDR] = kv_arg;
        common[cm::P] = t;
        common[cm::S] = s;
        common[cm::COS_ADDR] = cos_buf;
        common[cm::SIN_ADDR] = sin_buf;
        a_reader.emplace_common_runtime_args(as_arg_list(common));
        a_reader.config = dm_config(DataMovementProcessor::RISCV_1, NOC::NOC_0);
    }
    {
        namespace ct = ifa::a_compute_ct;
        a_compute.kernel_source = indexer_fused_kernel("indexer_fused_compute.cpp");
        a_compute.core_ranges = plan.cells_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_HIDDEN_BAND] = ifa::cb::HIDDEN_BAND;
        c[ct::CB_WK_BLOCK] = ifa::cb::WK_BLOCK;
        c[ct::CB_WP_BLOCK] = ifa::cb::WP_BLOCK;
        c[ct::CB_META] = ifa::cb::META;
        c[ct::CB_GAMMA] = ifa::cb::GAMMA;
        c[ct::CB_BETA] = ifa::cb::BETA;
        c[ct::CB_REDUCE_SCALER] = ifa::cb::REDUCE_SCALER;
        c[ct::CB_LAND_K_FWD] = ifa::cb::LAND_K_FWD;
        c[ct::CB_K_PARTIAL] = ifa::cb::K_PARTIAL;
        c[ct::CB_W_PARTIAL] = ifa::cb::W_PARTIAL;
        c[ct::CB_KW_SEND] = ifa::cb::KW_SEND;
        c[ct::CB_LN_STAT] = ifa::cb::LN_STAT;
        c[ct::CB_K_CACHE] = ifa::cb::K_CACHE;
        c[ct::CB_WEIGHTS_OUT] = ifa::cb::WEIGHTS_OUT;
        c[ct::R] = R;
        c[ct::KT_A] = plan.Kt_a;
        c[ct::KB_A] = plan.kb_a;
        c[ct::HW] = Hw;
        c[ct::S_T] = plan.S_t;
        c[ct::RB] = plan.Rb;
        c[ct::G] = plan.G;
        c[ct::RING] = ring_flag;
        c[ct::EPS_BITS] = eps_bits;
        c[ct::ROPE] = rope_flag;
        c[ct::CB_ROPE_CS] = ifa::cb::A_ROPE_CS;
        c[ct::CB_ROT] = ifa::cb::A_ROT;
        c[ct::CB_TRANS] = ifa::cb::A_TRANS;
        c[ct::CB_ROT_EXT] = ifa::cb::A_ROT_EXT;
        c[ct::CB_ROPE_IN] = ifa::cb::A_ROPE_IN;
        c[ct::CB_K_NORM] = ifa::cb::K_NORM;
        c[ct::CB_RELAY_ACC] = ifa::cb::RELAY_ACC;
        c[ct::ROW_BLOCKS] = row_blocks;
        a_compute.compile_time_args = std::move(c);
        std::vector<uint32_t> common(ifa::a_compute_common::COUNT);
        common[ifa::a_compute_common::P] = t;
        a_compute.common_runtime_args = std::move(common);
        ComputeConfigDescriptor cfg{
            .math_fidelity = attrs.math_fidelity,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
        };
        cfg.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[ifa::cb::K_PARTIAL] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[ifa::cb::W_PARTIAL] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[ifa::cb::RELAY_ACC] = UnpackToDestMode::UnpackToDestFp32;
        a_compute.config = std::move(cfg);
    }
    {
        namespace ct = ifa::a_writer_ct;
        namespace cm = ifa::a_writer_common;
        a_writer.kernel_source = indexer_fused_kernel("indexer_fused_writer.cpp");
        a_writer.core_ranges = plan.cells_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_KW_SEND] = ifa::cb::KW_SEND;
        c[ct::CB_K_CACHE] = ifa::cb::K_CACHE;
        c[ct::CB_WEIGHTS_OUT] = ifa::cb::WEIGHTS_OUT;
        c[ct::CB_META_WRITER] = ifa::cb::META_WRITER;
        c[ct::R] = R;
        c[ct::HW] = Hw;
        c[ct::S_T] = plan.S_t;
        c[ct::RB] = plan.Rb;
        c[ct::G] = plan.G;
        c[ct::RING] = ring_flag;
        c[ct::SP] = plan.sp;
        c[ct::S] = plan.in.S;
        c[ct::L] = plan.L;
        c[ct::CACHE_TILE_BYTES] = bf8_tile;
        c[ct::WEIGHTS_TILE_BYTES] = bf16_tile;
        c[ct::POS_PAGE_BYTES] = pos_page;
        c[ct::POS_IS_SCALAR] = pos_scalar ? 1u : 0u;
        c[ct::T_LOCAL_TILES] = T_local_tiles;
        c[ct::CACHE_BATCHES] = cache.logical_shape()[0];
        c[ct::MAILBOX_SLOT_BYTES] = pl::kMailboxSlotBytes;
        c[ct::META_STRIDE] = pl::kMetaStride;
        c[ct::CB_LAND_FIRST] = ifa::cb::LAND_K_FWD;
        c[ct::ROW_BLOCKS] = row_blocks;
        TensorAccessorArgs(*cache.buffer()).append_to(c);
        TensorAccessorArgs(*w_out.buffer()).append_to(c);
        TensorAccessorArgs(*pos_ta).append_to(c);
        a_writer.compile_time_args = std::move(c);
        ArgVec common(cm::PORTS, 0u);
        common[cm::CACHE_ADDR] = cache.buffer();
        common[cm::WEIGHTS_ADDR] = w_out.buffer();
        common[cm::SLOT_ADDR] = pos_arg(tensors.slot_idx, attrs.slot_value);
        common[cm::KV_ADDR] = kv_arg;
        common[cm::VALID_ADDR] = pos_arg(tensors.valid_global, attrs.valid_value);
        common[cm::LAYER_IDX] = attrs.layer_idx;
        common[cm::NUM_LAYERS] = attrs.num_layers;
        common[cm::P] = t;
        common[cm::S] = s;
        common[cm::MAILBOX_ADDR] = tensors.mailbox.buffer();
        common[cm::ARRIVE_K_FWD] = arrive[0];
        common[cm::ARRIVE_K_BWD] = arrive[1];
        common[cm::ARRIVE_W_FWD] = arrive[2];
        common[cm::ARRIVE_W_BWD] = arrive[3];
        common[cm::NUM_CELLS] = plan.num_cells;
        auto list = as_arg_list(common);
        list.append(port_coords);
        a_writer.emplace_common_runtime_args(list);
        a_writer.config = dm_config(DataMovementProcessor::RISCV_0, NOC::NOC_1);
    }
    for (uint32_t c = 0; c < plan.num_cells; ++c) {
        const CoreCoord& core = plan.cells[c];
        const auto [r0, rows] = plan.rows_of(c);
        ArgVec a_args(ifa::a_core_rt::COUNT, 0u);
        a_args[ifa::a_core_rt::R0] = r0;
        a_args[ifa::a_core_rt::ROWS] = rows;
        a_reader.emplace_runtime_args(core, a_args);
        a_compute.emplace_runtime_args(core, a_args);
        ArgVec w_args(ifa::a_writer_rt::COUNT, 0u);
        w_args[ifa::a_writer_rt::R0] = r0;
        w_args[ifa::a_writer_rt::ROWS] = rows;
        w_args[ifa::a_writer_rt::CELL] = c;
        a_writer.emplace_runtime_args(core, w_args);
    }

    // ---- multicast channels first (their semaphore ids), then the fabric connections ----
    const ttnn::kernel_lib::host::Mcast mc_qr(
        *mesh,
        ttnn::kernel_lib::host::McastConfig{.noc = pl::kQrMcastNoc, .handshake = true},
        plan.q_crs,
        plan.num_q,
        ttnn::kernel_lib::host::McastExplicitFixedSenderConfig{.senders_per_group = plan.qr_senders});
    {
        std::vector<std::reference_wrapper<KernelDescriptor>> targets{std::ref(qr_inj)};
        for (auto& k : q_readers) {
            targets.emplace_back(k);
        }
        const auto first_id = desc.find_available_semaphore_id(plan.qr_senders.front(), tt::CoreType::WORKER);
        TT_FATAL(first_id.has_value(), "indexer_fused: no free semaphore id for the qr multicast");
        mc_qr.attach(desc, "qr", targets, *first_id);
    }
    const ttnn::kernel_lib::host::Mcast mc_kw(
        *mesh,
        ttnn::kernel_lib::host::McastConfig{.noc = pl::kKwMcastNoc, .handshake = true},
        plan.cells_crs,
        plan.num_cells,
        ttnn::kernel_lib::host::McastExplicitFixedSenderConfig{.senders_per_group = plan.kw_senders});
    {
        const std::array<std::reference_wrapper<KernelDescriptor>, 2> targets{std::ref(kw_inj), std::ref(a_reader)};
        mc_kw.attach(desc, "kw", targets, mc_qr.next_semaphore_id());
    }
    // Row-block flow control (program semaphores, zero at every launch; only with more than one block): PULLED on the
    // A cells (entries the ports have pulled), FREED on the ports (cells that freed their landing zones for the next
    // block).
    const uint32_t pulled_sem = mc_kw.next_semaphore_id();
    const uint32_t freed_sem = pulled_sem + 1;
    if (row_blocks > 1) {
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = pulled_sem, .core_ranges = plan.cells_crs, .initial_value = 0});
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = freed_sem, .core_ranges = plan.ports_crs, .initial_value = 0});
    }
    a_writer.compile_time_args[ifa::a_writer_ct::PULLED_SEM] = pulled_sem;
    a_writer.compile_time_args[ifa::a_writer_ct::FREED_SEM] = freed_sem;
    uint32_t active_cells = 0;
    for (uint32_t c = 0; c < plan.num_cells; ++c) {
        active_cells += plan.rows_of(c)[1] > 0 ? 1 : 0;
    }

    // ---- ports ----
    KernelDescriptor port_reader;
    KernelDescriptor port_sender;
    {
        namespace ct = ifa::port_reader_ct;
        namespace cm = ifa::port_reader_common;
        port_reader.kernel_source = indexer_fused_kernel("port_reader.cpp");
        port_reader.core_ranges = plan.ports_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_PORT_STAGE] = ifa::cb::PORT_STAGE;
        c[ct::CB_PORT_DESC] = ifa::cb::PORT_DESC;
        c[ct::CB_PORT_META] = ifa::cb::PORT_META;
        c[ct::R] = R;
        c[ct::HW] = Hw;
        c[ct::S_T] = plan.S_t;
        c[ct::RB] = plan.Rb;
        c[ct::G] = plan.G;
        c[ct::RING] = ring_flag;
        c[ct::SP] = plan.sp;
        c[ct::S] = plan.in.S;
        c[ct::L] = plan.L;
        c[ct::XTILE_BYTES] = xtile;
        c[ct::SLOT_TILES] = plan.slot_tiles;
        c[ct::POS_PAGE_BYTES] = pos_page;
        c[ct::POS_IS_SCALAR] = pos_scalar ? 1u : 0u;
        c[ct::MAILBOX_SLOT_BYTES] = pl::kMailboxSlotBytes;
        c[ct::META_HEAD_BYTES] = pl::kMetaStride;
        c[ct::DEPTH] = pl::kDepthPort;
        c[ct::ROW_BLOCKS] = row_blocks;
        c[ct::PULLED_SEM] = pulled_sem;
        TensorAccessorArgs(*pos_ta).append_to(c);
        port_reader.compile_time_args = std::move(c);
        ArgVec common(cm::CELLS, 0u);
        common[cm::KV_ADDR] = kv_arg;
        common[cm::P] = t;
        common[cm::S] = s;
        common[cm::MAILBOX_ADDR] = tensors.mailbox.buffer();
        common[cm::ARRIVE_K_FWD] = arrive[0];
        common[cm::ARRIVE_K_BWD] = arrive[1];
        common[cm::ARRIVE_W_FWD] = arrive[2];
        common[cm::ARRIVE_W_BWD] = arrive[3];
        common[cm::NUM_CELLS] = plan.num_cells;
        auto list = as_arg_list(common);
        list.append(cell_coords);
        port_reader.emplace_common_runtime_args(list);
        port_reader.config = dm_config(DataMovementProcessor::RISCV_1, NOC::NOC_0);
    }
    {
        namespace ct = ifa::port_sender_ct;
        port_sender.kernel_source = indexer_fused_kernel("port_sender.cpp");
        port_sender.core_ranges = plan.ports_crs;
        std::vector<uint32_t> c(ct::COUNT);
        c[ct::CB_PORT_STAGE] = ifa::cb::PORT_STAGE;
        c[ct::CB_PORT_DESC] = ifa::cb::PORT_DESC;
        c[ct::PAYLOAD] = payload;
        c[ct::SLOT_TILES] = plan.slot_tiles;
        c[ct::XTILE_BYTES] = xtile;
        c[ct::DEPTH] = pl::kDepthPort;
        c[ct::ROW_BLOCKS] = row_blocks;
        c[ct::FREED_SEM] = freed_sem;
        c[ct::ACTIVE_CELLS] = active_cells;
        port_sender.compile_time_args = std::move(c);
        port_sender.config = dm_config(DataMovementProcessor::RISCV_0, NOC::NOC_1);
    }
    const auto self_node = mesh->get_fabric_node_id(coord);
    // Ports in (direction, link) order.
    for (uint32_t d : {pl::FWD, pl::BWD}) {
        for (uint32_t l = 0; l < plan.L; ++l) {
            const CoreCoord& core = plan.ports[pl::port_index(d, l)];
            const auto peer = tp_peer(plan, coord, d);
            ArgVec pr(ifa::port_reader_rt::COUNT, 0u);
            pr[ifa::port_reader_rt::DIR] = d;
            pr[ifa::port_reader_rt::LINK] = l;
            pr[ifa::port_reader_rt::ACTIVE] = peer.has_value() ? 1u : 0u;
            port_reader.emplace_runtime_args(core, pr);
            if (!peer.has_value()) {
                port_sender.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{0u});
                continue;
            }
            const CoreCoord opp = mesh->worker_core_from_logical_core(plan.ports[pl::port_index(1 - d, l)]);
            const auto peer_node = mesh->get_fabric_node_id(*peer);
            const auto link_ids = tt::tt_fabric::get_forwarding_link_indices(*mesh, self_node, peer_node);
            TT_FATAL(l < link_ids.size(), "indexer_fused: link {} has no forwarding link to {}", l, *peer);
            std::vector<uint32_t> ps(ifa::port_sender_rt::FABRIC);
            ps[ifa::port_sender_rt::ACTIVE] = 1;
            ps[ifa::port_sender_rt::READY_ADDR] = ready_addr;
            ps[ifa::port_sender_rt::READY_X] = static_cast<uint32_t>(opp.x);
            ps[ifa::port_sender_rt::READY_Y] = static_cast<uint32_t>(opp.y);
            ps[ifa::port_sender_rt::DST_CHIP] = static_cast<uint32_t>(peer_node.chip_id);
            ps[ifa::port_sender_rt::DST_MESH] = static_cast<uint32_t>(*peer_node.mesh_id);
            tt::tt_fabric::append_fabric_connection_rt_args(*mesh, self_node, peer_node, link_ids[l], desc, core, ps);
            port_sender.runtime_args.emplace_back(core, std::move(ps));
        }
    }

    // Kernel order of indexer_fused_args.hpp kernel_index.
    desc.kernels.push_back(std::move(qr_inj));
    for (auto& k : q_readers) {
        desc.kernels.push_back(std::move(k));
    }
    desc.kernels.push_back(std::move(q_compute));
    for (auto& k : q_writers) {
        desc.kernels.push_back(std::move(k));
    }
    desc.kernels.push_back(std::move(kw_inj));
    desc.kernels.push_back(std::move(a_reader));
    desc.kernels.push_back(std::move(a_compute));
    desc.kernels.push_back(std::move(a_writer));
    desc.kernels.push_back(std::move(port_reader));
    desc.kernels.push_back(std::move(port_sender));
    const auto n = static_cast<uint32_t>(plan.q_noc_groups.size());
    TT_FATAL(
        desc.kernels.size() == ifa::kernel_index::count(n),
        "indexer_fused: {} kernels, kernel_index expects {}",
        desc.kernels.size(),
        ifa::kernel_index::count(n));
    return desc;
}

void IndexerFusedProgramFactory::override_runtime_arguments(
    Program& program,
    const IndexerFusedParams& attrs,
    const IndexerFusedInputs& tensors,
    IndexerFusedOutputs& outputs) {
    // The key pins every compile-time arg, the per-core args (work split, ports, fabric connections), (p, s) and
    // the mailbox and counter addresses (per-mesh, stable). A hit writes every tensor address, layer_idx,
    // num_layers and the positions (their tensors' addresses, or in scalar mode their values: a value left unwritten
    // here would write the next call's rows at the last call's positions). Every slot below holds what the miss or the
    // last hit wrote, so a call whose values all equal them writes nothing.
    const auto plan_held = plan_of(attrs, tensors);
    const pl::Plan& plan = *plan_held;
    const auto n = static_cast<uint32_t>(plan.q_noc_groups.size());
    auto addr_of = [](const Tensor& x) { return static_cast<uint32_t>(x.buffer()->address()); };
    auto opt_addr_of = [](const std::optional<Tensor>& x) {
        return x.has_value() ? static_cast<uint32_t>(x->buffer()->address()) : 0u;
    };
    auto pos_of = [&attrs](const std::optional<Tensor>& x, uint32_t value) {
        return attrs.pos_scalar ? value : static_cast<uint32_t>(x->buffer()->address());
    };
    const uint32_t kv = pos_of(tensors.kv_actual_global, attrs.kv_value);
    const uint32_t cos = opt_addr_of(tensors.cos_matrix);
    const uint32_t sin = opt_addr_of(tensors.sin_matrix);
    const uint32_t rot = opt_addr_of(tensors.rotation);
    const uint32_t trans = opt_addr_of(tensors.trans_matrix);
    const uint32_t wqb = addr_of(tensors.wq_b);
    const uint32_t q_addr = addr_of(outputs.at(0));

    // Calls f(common args, slot, value) for every common-arg slot the hook writes.
    auto for_each_slot = [&](const auto& f) {
        auto add = [&program, &f](uint32_t kernel, std::initializer_list<std::pair<uint32_t, uint32_t>> slots) {
            RuntimeArgsData& args = GetCommonRuntimeArgs(program, kernel);
            for (const auto& [slot, value] : slots) {
                f(args, slot, value);
            }
        };
        {
            namespace cm = ifa::qr_inj_common;
            add(ifa::kernel_index::QR_INJ,
                {{cm::QR_ADDR, addr_of(tensors.qr)},
                 {cm::KV_ADDR, kv},
                 {cm::COS_ADDR, cos},
                 {cm::SIN_ADDR, sin},
                 {cm::ROT_ADDR, rot},
                 {cm::TRANS_ADDR, trans}});
        }
        for (uint32_t g = 0; g < n; ++g) {
            add(ifa::kernel_index::q_reader(g), {{ifa::q_reader_common::WQB_ADDR, wqb}});
            add(ifa::kernel_index::q_writer(n, g), {{ifa::q_writer_common::Q_ADDR, q_addr}});
        }
        {
            namespace cm = ifa::kw_inj_common;
            add(ifa::kernel_index::kw_inj(n),
                {{cm::WK_ADDR, addr_of(tensors.wk)},
                 {cm::WP_ADDR, addr_of(tensors.weights_proj)},
                 {cm::ROT_ADDR, rot},
                 {cm::TRANS_ADDR, trans}});
        }
        {
            namespace cm = ifa::a_reader_common;
            add(ifa::kernel_index::a_reader(n),
                {{cm::HIDDEN_ADDR, addr_of(tensors.hidden_states)},
                 {cm::GAMMA_ADDR, addr_of(tensors.k_norm_weight)},
                 {cm::BETA_ADDR, addr_of(tensors.k_norm_bias)},
                 {cm::KV_ADDR, kv},
                 {cm::COS_ADDR, cos},
                 {cm::SIN_ADDR, sin}});
        }
        {
            namespace cm = ifa::a_writer_common;
            add(ifa::kernel_index::a_writer(n),
                {{cm::CACHE_ADDR, addr_of(tensors.index_kv_cache)},
                 {cm::WEIGHTS_ADDR, addr_of(outputs.at(1))},
                 {cm::SLOT_ADDR, pos_of(tensors.slot_idx, attrs.slot_value)},
                 {cm::KV_ADDR, kv},
                 {cm::VALID_ADDR, pos_of(tensors.valid_global, attrs.valid_value)},
                 {cm::LAYER_IDX, attrs.layer_idx},
                 {cm::NUM_LAYERS, attrs.num_layers}});
        }
        add(ifa::kernel_index::port_reader(n), {{ifa::port_reader_common::KV_ADDR, kv}});
    };
    bool args_changed = false;
    for_each_slot([&args_changed](const RuntimeArgsData& args, uint32_t slot, uint32_t value) {
        args_changed = args_changed || args[slot] != value;
    });
    if (args_changed) {
        for_each_slot([](RuntimeArgsData& args, uint32_t slot, uint32_t value) { args[slot] = value; });
    }
}

IndexerFusedMeshWorkloadFactory::cached_mesh_workload_t IndexerFusedMeshWorkloadFactory::create_mesh_workload(
    const IndexerFusedParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const IndexerFusedInputs& tensors,
    IndexerFusedOutputs& outputs) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    auto& mesh = *tensors.hidden_states.device();
    // Every chip runs the same kernels on the same cores; an inactive port's sender args are shorter ({ACTIVE = 0}).
    ttnn::ProgramMergeOptions options;
    options.pad_runtime_args = true;
    for (const auto& range : tensor_coords.ranges()) {
        std::vector<ProgramDescriptor> descriptors;
        descriptors.reserve(range.shape().mesh_size());
        for (const auto& coord : range) {
            descriptors.push_back(IndexerFusedProgramFactory::create_descriptor(attrs, tensors, outputs, coord));
        }
        std::optional<ttnn::MergedProgramDescriptor> merged;
        if (descriptors.size() > 1 && tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(mesh, range)) {
            merged = ttnn::merge_per_device_program_descriptors(descriptors, options);
            if (!merged.has_value()) {
                log_warning(
                    tt::LogOp,
                    "indexer_fused: the programs of the {} chips of range {} do not merge; one program per chip",
                    descriptors.size(),
                    range);
            }
        }
        if (merged.has_value()) {
            workload.add_program(range, Program{mesh, merged->descriptor});
            ttnn::apply_per_device_runtime_args(workload, range, merged->per_device_runtime_args);
            shared.emplace(range, shared_variables_t{});
            continue;
        }
        size_t i = 0;
        for (const auto& coord : range) {
            const ttnn::MeshCoordinateRange one(coord);
            workload.add_program(one, Program{mesh, descriptors[i++]});
            shared.emplace(one, shared_variables_t{});
        }
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void IndexerFusedMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const IndexerFusedParams& attrs,
    const IndexerFusedInputs& tensors,
    IndexerFusedOutputs& outputs) {
    for (auto& [range, program] : cached.workload.get_programs()) {
        IndexerFusedProgramFactory::override_runtime_arguments(program, attrs, tensors, outputs);
    }
}

}  // namespace ttnn::operations::experimental::indexer_fused
