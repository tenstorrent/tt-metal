// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_program_factory.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt_stl/indestructible.hpp>

#include "indexer_fused_planner.hpp"
#include "kernels/indexer_fused_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::indexer_fused {

using namespace tt::tt_metal;

namespace {

namespace ifa = ::indexer_fused;
namespace pl = planner;
using ArgVec = std::vector<std::variant<uint32_t, Buffer*>>;

constexpr const char* kIndexerFusedKernelDir = "ttnn/cpp/ttnn/operations/indexer_fused/device/kernels/";
constexpr uint32_t kRopeTiles = 16;          // rotation: 4 x 4 tiles
constexpr uint32_t kRopeExtTiles = 24;       // ROPE_K x 4 tiles
constexpr uint32_t kTileRowTiles = 4;        // D / 32 tiles of one 128-wide row
constexpr uint32_t kQSubblockDestLimit = 4;  // fp32 DEST (the Q matmul always accumulates in fp32)

std::string indexer_fused_kernel(const char* name) { return std::string(kIndexerFusedKernelDir) + name; }

uint32_t dtype_tile_bytes(DataType dt) { return tt::tile_size(datatype_to_dataformat_converter(dt)); }

uint32_t largest_divisor_at_most(uint32_t n, uint32_t cap) {
    for (uint32_t d = std::min(n, cap); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

CoreRangeSet merged_cores(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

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

// One scratch-backed CB of the exchange: its id, tile offset in the cell's scratch shard and its tiles.
struct ExchangeCb {
    uint32_t id;
    uint32_t offset_tiles;
    uint32_t tiles;
};

std::array<ExchangeCb, 5> exchange_cbs(const pl::Plan& plan) {
    const uint32_t k_tiles = plan.R * kTileRowTiles;
    const uint32_t w_tiles = plan.R * plan.Hw;
    return {{
        {ifa::cb::KW_SEND, pl::kSendOffsetTiles, plan.R * plan.E},
        {ifa::cb::LAND_K_FWD, pl::landing_offset_tiles(plan, 0, pl::FWD), k_tiles},
        {ifa::cb::LAND_K_BWD, pl::landing_offset_tiles(plan, 0, pl::BWD), k_tiles},
        {ifa::cb::LAND_W_FWD, pl::landing_offset_tiles(plan, 1, pl::FWD), w_tiles},
        {ifa::cb::LAND_W_BWD, pl::landing_offset_tiles(plan, 1, pl::BWD), w_tiles},
    }};
}

// The memoized plan of this call (plan_for returns the cached solve; nothing is re-planned on a hit).
const pl::Plan& indexer_fused_plan(const IndexerFusedParams& a, const IndexerFusedInputs& t) {
    auto* mesh = t.hidden_states.device();
    const CoreCoord grid = mesh->compute_with_storage_grid_size();
    const auto& hs = t.hidden_states.logical_shape();
    const auto& wqb = t.wq_b.logical_shape();
    const pl::PlanInputs in{
        .mesh_rows = a.mesh_rows,
        .mesh_cols = a.mesh_cols,
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .dram_banks = static_cast<uint32_t>(mesh->allocator()->get_num_banks(BufferType::DRAM)),
        .S = hs[2],
        .Hs = hs[3],
        .Q = wqb[-2],
        .H = wqb[-1] / pl::kHeadDim,
        .sp_axis = a.sp_axis,
        .ring = a.ring,
        .num_links = a.num_links,
        .dtypes =
            pl::CallDtypes{
                .act = t.hidden_states.dtype(),
                .qr = t.qr.dtype(),
                .weight = t.wk.dtype(),
                .wp = t.weights_proj.dtype(),
                .affine = t.k_norm_weight.dtype()},
        .rope = a.rope,
    };
    return pl::plan_for(in, pl::Blocking{.kb_q = a.kb_q, .rope_rows = a.rope_rows, .depth_wp = a.depth_wp});
}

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

const MeshResources& mesh_resources(distributed::MeshDevice& mesh) {
    using Key = std::pair<uint32_t, std::vector<uint32_t>>;
    static ttsl::Indestructible<std::map<Key, MeshResources>> cache;
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    const auto& shape = mesh.shape();
    Key key{static_cast<uint32_t>(mesh.id()), std::vector<uint32_t>(shape.cbegin(), shape.cend())};
    auto& map = cache.get();
    if (auto it = map.find(key); it != map.end()) {
        return it->second;
    }
    const CoreCoord grid = mesh.compute_with_storage_grid_size();
    const auto gx = static_cast<uint32_t>(grid.x);
    const auto gy = static_cast<uint32_t>(grid.y);
    const CoreRangeSet a_region(CoreRange(CoreCoord(pl::kQGridX, 1), CoreCoord(gx - 1, gy - 1)));
    const CoreRangeSet port_row(CoreRange(CoreCoord(0, 0), CoreCoord(gx - 1, 0)));
    const uint32_t words = (gx - pl::kQGridX) * (gy - 1) * pl::kMailboxSlotBytes / sizeof(uint32_t);
    const MemoryConfig mb_mc(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(port_row, {1, words}, ShardOrientation::ROW_MAJOR));
    const TensorSpec spec(
        ttnn::Shape({gx, words}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), mb_mc));
    Tensor mailbox = Tensor::from_vector(std::vector<uint32_t>(static_cast<size_t>(gx) * words, 0u), spec, &mesh);
    std::array<GlobalSemaphore, 4> arrive{
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0),
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0),
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0),
        ttnn::global_semaphore::create_global_semaphore(&mesh, a_region, 0)};
    GlobalSemaphore ready = ttnn::global_semaphore::create_global_semaphore(&mesh, port_row, 0);
    // Every counter is zero before any chip's first call increments a neighbour's.
    tt::tt_metal::distributed::Synchronize(&mesh, std::nullopt);
    auto [it, inserted] = map.emplace(
        std::move(key),
        MeshResources{.mailbox = std::move(mailbox), .arrive = std::move(arrive), .ready = std::move(ready)});
    return it->second;
}

ProgramDescriptor IndexerFusedProgramFactory::create_descriptor(
    const IndexerFusedParams& attrs,
    const IndexerFusedInputs& tensors,
    IndexerFusedOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(
        ifa::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "indexer_fused: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ifa::cb::MAX_ID,
        hal::get_num_dataflow_buffers());
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "indexer_fused: one program per mesh coordinate");
    const ttnn::MeshCoordinate& coord = *mesh_dispatch_coordinate;

    const pl::Plan& plan = indexer_fused_plan(attrs, tensors);
    auto* mesh = tensors.hidden_states.device();
    const MeshResources& res = mesh_resources(*mesh);

    const Tensor& hidden = tensors.hidden_states;
    const Tensor& qr = tensors.qr;
    const Tensor& wk = tensors.wk;
    const Tensor& gamma = tensors.k_norm_weight;
    const Tensor& beta = tensors.k_norm_bias;
    const Tensor& wq_b = tensors.wq_b;
    const Tensor& wp = tensors.weights_proj;
    const Tensor& cache = tensors.index_kv_cache;
    const Tensor& kv = tensors.kv_actual_global;
    const Tensor& scratch = tensors.scratch;
    const Tensor& q_out = outputs.at(0);
    const Tensor& w_out = outputs.at(1);

    const bool rope = plan.in.rope;
    const uint32_t rope_flag = rope ? 1u : 0u;
    const uint32_t R = plan.R;
    const uint32_t Hw = plan.Hw;
    const uint32_t kb_q = plan.blocking.kb_q;
    const uint32_t rope_rows = plan.blocking.rope_rows;
    const uint32_t depth_wp = plan.blocking.depth_wp;
    const uint32_t num_kb_q = plan.Kt_q / kb_q;
    const uint32_t ring_flag = plan.ring ? 1u : 0u;
    const uint32_t early_flag = pl::kEarlyKRelay ? 1u : 0u;
    const uint32_t wqb_on_writer = pl::kWqbOnWriter ? 1u : 0u;
    const uint32_t pos_page = static_cast<uint32_t>(kv.buffer()->aligned_page_size());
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

    const CoreRangeSet q_inj_crs = merged_cores(plan.qr_senders);
    const CoreRangeSet kw_inj_crs = merged_cores(plan.kw_senders);
    const CoreRangeSet q_group = q_inj_crs.merge(plan.q_crs);
    const CoreRangeSet a_group = kw_inj_crs.merge(plan.cells_crs);

    // Q subblock: one head (4 tiles) per subblock row under rope_hadamard, else the widest that fits fp32 DEST.
    uint32_t q_sb_h = 1;
    uint32_t q_sb_w = kTileRowTiles;
    if (!rope) {
        q_sb_w = largest_divisor_at_most(plan.C, kQSubblockDestLimit);
        q_sb_h = largest_divisor_at_most(plan.Rb, std::max(1u, kQSubblockDestLimit / q_sb_w));
    }
    const uint32_t q_wr_rows = rope ? plan.q_out_rows : q_sb_h;

    ProgramDescriptor desc;

    // ---- circular buffers: Q group (+ qr injector), A group (+ [wk | wp] injector), exchange scratch, ports ----
    const auto& dt = plan.in.dtypes;
    desc.cbs.push_back(local_cb(ifa::cb::QR_BLOCK, dt.qr, pl::kDepthQ * plan.Rb * kb_q, q_group));
    desc.cbs.push_back(local_cb(ifa::cb::WQB_BLOCK, dt.weight, pl::kDepthQ * kb_q * plan.C, q_group));
    desc.cbs.push_back(local_cb(ifa::cb::Q_INTERM, DataType::FLOAT32, plan.Rb * plan.C, q_group));
    desc.cbs.push_back(
        local_cb(ifa::cb::Q_OUT, DataType::BFLOAT8_B, plan.q_out_depth * plan.q_out_rows * plan.C, q_group));
    if (rope) {
        desc.cbs.push_back(local_cb(
            ifa::cb::Q_ROPE_CS, DataType::BFLOAT16, plan.q_out_depth * kTileRowTiles * plan.q_out_rows, q_group));
        desc.cbs.push_back(local_cb(ifa::cb::Q_ROT, DataType::BFLOAT16, kRopeTiles, q_group));
        desc.cbs.push_back(local_cb(ifa::cb::Q_TRANS, DataType::BFLOAT16, 1, q_group));
        desc.cbs.push_back(local_cb(ifa::cb::Q_ROT_EXT, DataType::BFLOAT16, kRopeExtTiles, q_group));
        desc.cbs.push_back(local_cb(
            ifa::cb::Q_ROPE_IN, DataType::BFLOAT16, plan.q_out_rows * plan.C / kTileRowTiles * pl::kRopeK, q_group));
    }
    desc.cbs.push_back(local_cb(ifa::cb::HIDDEN_BAND, dt.act, R * plan.Kt_a, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::WK_BLOCK, dt.weight, pl::kDepthA * plan.kb_a * kTileRowTiles, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::WP_BLOCK, dt.wp, depth_wp * plan.kb_a * Hw, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::META, DataType::UINT32, 1, a_group, pl::kMetaStride));
    desc.cbs.push_back(local_cb(ifa::cb::GAMMA, dt.affine, kTileRowTiles, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::BETA, dt.affine, kTileRowTiles, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::REDUCE_SCALER, DataType::BFLOAT16, 1, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::K_PARTIAL, DataType::FLOAT32, R * kTileRowTiles, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::W_PARTIAL, DataType::FLOAT32, R * Hw, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::LN_STAT, DataType::FLOAT32, 1, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::K_CACHE, DataType::BFLOAT8_B, R * kTileRowTiles, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::WEIGHTS_OUT, DataType::BFLOAT16, R * Hw, a_group));
    desc.cbs.push_back(local_cb(ifa::cb::META_WRITER, DataType::UINT32, 1, a_group, 3 * pl::kMetaStride));
    desc.cbs.push_back(local_cb(ifa::cb::RELAY_ACC, DataType::FLOAT32, kTileRowTiles, a_group));
    if (rope) {
        desc.cbs.push_back(local_cb(ifa::cb::K_NORM, DataType::FLOAT32, R * kTileRowTiles, a_group));
        desc.cbs.push_back(local_cb(ifa::cb::A_ROPE_CS, DataType::BFLOAT16, kTileRowTiles * R, a_group));
        desc.cbs.push_back(local_cb(ifa::cb::A_ROT, DataType::BFLOAT16, kRopeTiles, a_group));
        desc.cbs.push_back(local_cb(ifa::cb::A_TRANS, DataType::BFLOAT16, 1, a_group));
        desc.cbs.push_back(local_cb(ifa::cb::A_ROT_EXT, DataType::BFLOAT16, kRopeExtTiles, a_group));
        desc.cbs.push_back(local_cb(ifa::cb::A_ROPE_IN, DataType::BFLOAT16, pl::kRopeK * R, a_group));
    }
    for (const auto& x : exchange_cbs(plan)) {
        desc.cbs.push_back(ttnn::cb_descriptor_from_sharded_tensor(
            static_cast<uint8_t>(x.id), scratch, x.offset_tiles * xtile, x.tiles * xtile, plan.cells_crs));
    }
    const uint32_t port_meta_bytes = pl::kMetaStride + (plan.mailbox_slots * 16 * (1 + (2 * R)));
    desc.cbs.push_back(
        local_cb(ifa::cb::PORT_STAGE, pl::kExchangeDtype, pl::kDepthPort * plan.slot_tiles, plan.ports_crs));
    desc.cbs.push_back(local_cb(ifa::cb::PORT_DESC, DataType::UINT32, pl::kDepthPort, plan.ports_crs, pl::kDescBytes));
    desc.cbs.push_back(local_cb(ifa::cb::PORT_META, DataType::UINT32, 1, plan.ports_crs, port_meta_bytes));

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
    // Persistent per-mesh semaphores: stable for the mesh's (and its program cache's) life.
    std::array<uint32_t, 4> arrive{};
    for (size_t i = 0; i < arrive.size(); ++i) {
        arrive[i] = static_cast<uint32_t>(
            ttnn::global_semaphore::get_global_semaphore_address(res.arrive[i]));  // smuggled-rta-ok: persistent
    }
    const uint32_t ready_addr = static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(
        res.ready));  // smuggled-rta-ok: persistent GlobalSemaphore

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
        c[ct::ROPE_ROWS] = plan.q_out_rows;
        c[ct::CS_DEPTH] = plan.q_out_depth;
        TensorAccessorArgs(*qr.buffer()).append_to(c);
        TensorAccessorArgs(*kv.buffer()).append_to(c);
        TensorAccessorArgs(*cos_ta).append_to(c);
        TensorAccessorArgs(*sin_ta).append_to(c);
        TensorAccessorArgs(*rot_ta).append_to(c);
        TensorAccessorArgs(*trans_ta).append_to(c);
        qr_inj.compile_time_args = std::move(c);
        ArgVec common(cm::COUNT, 0u);
        common[cm::QR_ADDR] = qr.buffer();
        common[cm::KV_ADDR] = kv.buffer();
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
            c[ct::WQB_ON_WRITER] = wqb_on_writer;
            c[ct::WQB_READ_AHEAD] = pl::kWqbReadAhead;
            c[ct::COL_STRIDE] = plan.col_stride;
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
            c[ct::WQB_ON_WRITER] = wqb_on_writer;
            c[ct::CB_WQB_BLOCK] = ifa::cb::WQB_BLOCK;
            c[ct::KB_Q] = kb_q;
            c[ct::NQ_T] = plan.Nq_t;
            c[ct::NUM_K_BLOCKS] = num_kb_q;
            c[ct::WQB_TILE_BYTES] = dtype_tile_bytes(wq_b.dtype());
            c[ct::WQB_DEPTH] = pl::kDepthWqb;
            c[ct::COL_STRIDE] = plan.col_stride;
            TensorAccessorArgs(*q_out.buffer()).append_to(c);
            TensorAccessorArgs(*wq_b.buffer()).append_to(c);
            wr.compile_time_args = std::move(c);
            ArgVec common(ifa::q_writer_common::COUNT, 0u);
            common[ifa::q_writer_common::Q_ADDR] = q_out.buffer();
            common[ifa::q_writer_common::WQB_ADDR] = wq_b.buffer();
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
        q_compute.compile_time_args = std::move(c);
        q_compute.config = ComputeConfigDescriptor{
            .math_fidelity = attrs.math_fidelity,
            .fp32_dest_acc_en = attrs.fp32_dest_acc_en || pl::kQFp32Accumulate,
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
        c[ct::ROPE] = rope_flag;
        c[ct::CB_ROPE_CS] = ifa::cb::A_ROPE_CS;
        c[ct::CB_ROT] = ifa::cb::A_ROT;
        c[ct::CB_TRANS] = ifa::cb::A_TRANS;
        c[ct::ROPE_TILE_BYTES] = rope_tile;
        TensorAccessorArgs(*hidden.buffer()).append_to(c);
        TensorAccessorArgs(*gamma.buffer()).append_to(c);
        TensorAccessorArgs(*beta.buffer()).append_to(c);
        TensorAccessorArgs(*kv.buffer()).append_to(c);
        TensorAccessorArgs(*cos_ta).append_to(c);
        TensorAccessorArgs(*sin_ta).append_to(c);
        a_reader.compile_time_args = std::move(c);
        ArgVec common(cm::COUNT, 0u);
        common[cm::HIDDEN_ADDR] = hidden.buffer();
        common[cm::GAMMA_ADDR] = gamma.buffer();
        common[cm::BETA_ADDR] = beta.buffer();
        common[cm::KV_ADDR] = kv.buffer();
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
        c[ct::CB_K_SUM] = ifa::cb::K_SUM;
        c[ct::CB_K_CENT] = ifa::cb::K_CENT;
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
        c[ct::EARLY_K_RELAY] = early_flag;
        c[ct::CB_RELAY_ACC] = ifa::cb::RELAY_ACC;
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
        c[ct::T_LOCAL_TILES] = T_local_tiles;
        c[ct::MAILBOX_SLOT_BYTES] = pl::kMailboxSlotBytes;
        c[ct::META_STRIDE] = pl::kMetaStride;
        c[ct::CB_LAND_FIRST] = ifa::cb::LAND_K_FWD;
        c[ct::EARLY_K_RELAY] = early_flag;
        TensorAccessorArgs(*cache.buffer()).append_to(c);
        TensorAccessorArgs(*w_out.buffer()).append_to(c);
        TensorAccessorArgs(*kv.buffer()).append_to(c);
        a_writer.compile_time_args = std::move(c);
        ArgVec common(cm::PORTS, 0u);
        common[cm::CACHE_ADDR] = cache.buffer();
        common[cm::WEIGHTS_ADDR] = w_out.buffer();
        common[cm::SLOT_ADDR] = tensors.slot_idx.buffer();
        common[cm::KV_ADDR] = kv.buffer();
        common[cm::VALID_ADDR] = tensors.valid_global.buffer();
        common[cm::LAYER_IDX] = attrs.layer_idx;
        common[cm::NUM_LAYERS] = attrs.num_layers;
        common[cm::P] = t;
        common[cm::S] = s;
        common[cm::MAILBOX_ADDR] = res.mailbox.buffer();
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
        c[ct::MAILBOX_SLOT_BYTES] = pl::kMailboxSlotBytes;
        c[ct::META_HEAD_BYTES] = pl::kMetaStride;
        c[ct::DEPTH] = pl::kDepthPort;
        c[ct::EARLY_K_RELAY] = early_flag;
        TensorAccessorArgs(*kv.buffer()).append_to(c);
        port_reader.compile_time_args = std::move(c);
        // SEND_BASE and LAND_* are the scratch address plus a fixed offset: plain scalars that
        // override_runtime_arguments rewrites on every hit. The miss writes them here, the only other place.
        const uint32_t scratch_base = scratch.buffer()->address();
        const auto xcbs = exchange_cbs(plan);
        ArgVec common(cm::CELLS, 0u);
        common[cm::KV_ADDR] = kv.buffer();
        common[cm::P] = t;
        common[cm::S] = s;
        common[cm::MAILBOX_ADDR] = res.mailbox.buffer();
        common[cm::SEND_BASE] = scratch_base + (xcbs[0].offset_tiles * xtile);
        common[cm::LAND_K_FWD] = scratch_base + (xcbs[1].offset_tiles * xtile);
        common[cm::LAND_K_BWD] = scratch_base + (xcbs[2].offset_tiles * xtile);
        common[cm::LAND_W_FWD] = scratch_base + (xcbs[3].offset_tiles * xtile);
        common[cm::LAND_W_BWD] = scratch_base + (xcbs[4].offset_tiles * xtile);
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
        port_sender.compile_time_args = std::move(c);
        port_sender.config = dm_config(DataMovementProcessor::RISCV_0, NOC::NOC_1);
    }
    const auto self_node = mesh->get_fabric_node_id(coord);
    // Ports in (direction, link) order, as the Python's sorted port map.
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
    IndexerFusedOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every compile-time arg, the per-core args (work split, ports, fabric connections), (p, s),
    // the mailbox and counter addresses (per-mesh, stable). A hit writes every tensor address, the scratch-derived
    // addresses and CBs, layer_idx and num_layers.
    const pl::Plan& plan = indexer_fused_plan(attrs, tensors);
    const auto n = static_cast<uint32_t>(plan.q_noc_groups.size());
    auto addr_of = [](const Tensor& x) { return x.buffer()->address(); };
    auto opt_addr_of = [](const std::optional<Tensor>& x) { return x.has_value() ? x->buffer()->address() : 0u; };
    const uint32_t kv = addr_of(tensors.kv_actual_global);
    const uint32_t cos = opt_addr_of(tensors.cos_matrix);
    const uint32_t sin = opt_addr_of(tensors.sin_matrix);
    const uint32_t rot = opt_addr_of(tensors.rotation);
    const uint32_t trans = opt_addr_of(tensors.trans_matrix);
    const uint32_t wqb = addr_of(tensors.wq_b);

    {
        namespace cm = ifa::qr_inj_common;
        auto& c = GetCommonRuntimeArgs(program, ifa::kernel_index::QR_INJ);
        c[cm::QR_ADDR] = addr_of(tensors.qr);
        c[cm::KV_ADDR] = kv;
        c[cm::COS_ADDR] = cos;
        c[cm::SIN_ADDR] = sin;
        c[cm::ROT_ADDR] = rot;
        c[cm::TRANS_ADDR] = trans;
    }
    for (uint32_t g = 0; g < n; ++g) {
        GetCommonRuntimeArgs(program, ifa::kernel_index::q_reader(g))[ifa::q_reader_common::WQB_ADDR] = wqb;
        auto& w = GetCommonRuntimeArgs(program, ifa::kernel_index::q_writer(n, g));
        w[ifa::q_writer_common::Q_ADDR] = addr_of(outputs.at(0));
        w[ifa::q_writer_common::WQB_ADDR] = wqb;
    }
    {
        namespace cm = ifa::kw_inj_common;
        auto& c = GetCommonRuntimeArgs(program, ifa::kernel_index::kw_inj(n));
        c[cm::WK_ADDR] = addr_of(tensors.wk);
        c[cm::WP_ADDR] = addr_of(tensors.weights_proj);
        c[cm::ROT_ADDR] = rot;
        c[cm::TRANS_ADDR] = trans;
    }
    {
        namespace cm = ifa::a_reader_common;
        auto& c = GetCommonRuntimeArgs(program, ifa::kernel_index::a_reader(n));
        c[cm::HIDDEN_ADDR] = addr_of(tensors.hidden_states);
        c[cm::GAMMA_ADDR] = addr_of(tensors.k_norm_weight);
        c[cm::BETA_ADDR] = addr_of(tensors.k_norm_bias);
        c[cm::KV_ADDR] = kv;
        c[cm::COS_ADDR] = cos;
        c[cm::SIN_ADDR] = sin;
    }
    {
        namespace cm = ifa::a_writer_common;
        auto& c = GetCommonRuntimeArgs(program, ifa::kernel_index::a_writer(n));
        c[cm::CACHE_ADDR] = addr_of(tensors.index_kv_cache);
        c[cm::WEIGHTS_ADDR] = addr_of(outputs.at(1));
        c[cm::SLOT_ADDR] = addr_of(tensors.slot_idx);
        c[cm::KV_ADDR] = kv;
        c[cm::VALID_ADDR] = addr_of(tensors.valid_global);
        c[cm::LAYER_IDX] = attrs.layer_idx;
        c[cm::NUM_LAYERS] = attrs.num_layers;
    }
    const Buffer& scratch = *tensors.scratch.buffer();
    const uint32_t scratch_base = scratch.address();
    const uint32_t xtile = dtype_tile_bytes(pl::kExchangeDtype);
    const auto xcbs = exchange_cbs(plan);
    {
        namespace cm = ifa::port_reader_common;
        auto& c = GetCommonRuntimeArgs(program, ifa::kernel_index::port_reader(n));
        c[cm::KV_ADDR] = kv;
        c[cm::SEND_BASE] = scratch_base + (xcbs[0].offset_tiles * xtile);
        c[cm::LAND_K_FWD] = scratch_base + (xcbs[1].offset_tiles * xtile);
        c[cm::LAND_K_BWD] = scratch_base + (xcbs[2].offset_tiles * xtile);
        c[cm::LAND_W_FWD] = scratch_base + (xcbs[3].offset_tiles * xtile);
        c[cm::LAND_W_BWD] = scratch_base + (xcbs[4].offset_tiles * xtile);
    }
    // Scratch-backed CBs, found by CB index; re-pointed only when the scratch moved.
    for (const auto& circular_buffer : program.circular_buffers()) {
        if (!circular_buffer->globally_allocated()) {
            continue;
        }
        const auto& indices = circular_buffer->buffer_indices();
        for (const auto& x : xcbs) {
            if (!indices.contains(x.id)) {
                continue;
            }
            // CircularBuffer exposes no address to compare against here, so the CB is re-pointed on every hit.
            UpdateDynamicCircularBufferAddress(program, circular_buffer->id(), scratch, x.offset_tiles * xtile);
            break;
        }
    }
}

}  // namespace ttnn::operations::indexer_fused
