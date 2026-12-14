// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_program_factory.hpp"

#include <array>
#include <bit>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "kernels/groupnorm_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::normalization::group_norm {

using namespace tt::tt_metal;
namespace args = ::groupnorm_kernel_args;
namespace cb = ::groupnorm_kernel_args::cb;

namespace {

constexpr const char* kFactoryKernelDir = "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/";
// unpack_to_dest_mode vector length (covers Wormhole 32 / Blackhole 64 CB slots).
constexpr uint32_t kUnpackModeSlots = 64;

std::string factory_kernel_path(const char* name) { return std::string(kFactoryKernelDir) + name; }

using RtArgs = std::vector<std::variant<uint32_t, Buffer*>>;

CBDescriptor plain_cb(
    uint32_t total,
    const CoreRangeSet& cores,
    std::initializer_list<std::pair<uint32_t, std::pair<tt::DataFormat, uint32_t>>> formats) {
    CBDescriptor d{.total_size = total, .core_ranges = cores};
    for (const auto& [idx, fp] : formats) {
        d.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(idx), .data_format = fp.first, .page_size = fp.second});
    }
    return d;
}

// Zero-copy CB over the core's own shard: tile-sized pages spanning the shard's whole tiles.
CBDescriptor shard_backed_cb(
    const Tensor& tensor, const planner::Plan& plan, std::initializer_list<uint32_t> indices, tt::DataFormat df) {
    const auto& spec = *tensor.memory_config().shard_spec();
    const uint32_t in_tile = plan.fmt.in_tile;
    const uint32_t shard_bytes = spec.shape[0] * spec.shape[1] * plan.fmt.in_elem;
    const uint32_t total = (shard_bytes / in_tile) * in_tile;
    CBDescriptor d = ttnn::cb_descriptor_from_sharded_tensor(static_cast<uint8_t>(*indices.begin()), tensor, 0, total);
    d.format_descriptors.clear();
    for (uint32_t idx : indices) {
        d.format_descriptors.push_back(
            CBFormatDescriptor{.buffer_index = static_cast<uint8_t>(idx), .data_format = df, .page_size = in_tile});
    }
    return d;
}

CoreRangeSet merged(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

}  // namespace

uint64_t l1_budget_before_output(const Tensor& input, const std::optional<Tensor>& output) {
    // The budget is measured before the output exists. The entry runs before the prim allocates one, so only
    // a caller's output_tensor exists yet: when it is an L1 buffer that is not the input, it is left out of the
    // lowest-live-buffer scan.
    const Buffer* exclude = nullptr;
    if (output.has_value() && output->buffer() != input.buffer() && output->buffer()->buffer_type() == BufferType::L1) {
        exclude = output->buffer();
    }
    return planner::l1_cb_budget(input.device(), exclude);
}

planner::PlanInputs plan_inputs(const GroupNormParams& attrs, const GroupNormInputs& t) {
    const Tensor& input = t.input;
    const auto& shape = input.logical_shape();
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    planner::PlanInputs in{
        .N = static_cast<uint32_t>(shape[0]),
        .HW = static_cast<uint32_t>(shape[2]),
        .C = static_cast<uint32_t>(shape[3]),
        .G = attrs.num_groups,
        .is_rm = input.layout() == Layout::ROW_MAJOR,
        .has_gamma = t.gamma.has_value() || t.beta.has_value(),
        .has_beta = t.beta.has_value(),
        .gamma_one = !t.gamma.has_value() && t.beta.has_value(),
        .in_place = attrs.in_place,
        .out_l1 = attrs.out_l1,
        .fmt = planner::formats_of(input, t.gamma, t.beta),
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .l1_budget = attrs.l1_budget,
        .l1_num_banks = attrs.out_l1 ? static_cast<uint32_t>(device->allocator()->get_num_banks(BufferType::L1)) : 0u,
        .l1_alignment = attrs.out_l1 ? device->allocator()->get_alignment(BufferType::L1) : 0u,
    };
    const auto& mc = input.memory_config();
    if (input.is_sharded() && mc.shard_spec().has_value()) {
        const auto& spec = *mc.shard_spec();
        const CoreRange bbox = spec.grid.bounding_box();
        in.sharded = true;
        in.height_sharded = mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
        in.col_major = spec.orientation == ShardOrientation::COL_MAJOR;
        in.shard_in_l1 = mc.buffer_type() == BufferType::L1;
        in.shard_h = spec.shape[0];
        in.shard_w = spec.shape[1];
        in.shard_x0 = static_cast<uint32_t>(bbox.start_coord.x);
        in.shard_y0 = static_cast<uint32_t>(bbox.start_coord.y);
        in.shard_bw = static_cast<uint32_t>(bbox.end_coord.x - bbox.start_coord.x + 1);
        in.shard_bh = static_cast<uint32_t>(bbox.end_coord.y - bbox.start_coord.y + 1);
        in.shard_num_cores = static_cast<uint32_t>(spec.grid.num_cores());
    }
    return in;
}

ProgramDescriptor GroupNormProgramFactory::create_descriptor(
    const GroupNormParams& attrs, const GroupNormInputs& t, Tensor& output) {
    TT_FATAL(
        cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "group_norm: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::MAX_ID,
        hal::get_num_dataflow_buffers());
    const Tensor& input = t.input;
    auto* device = input.device();
    const planner::PlanInputs inputs = plan_inputs(attrs, t);
    const planner::Plan plan = planner::solve_plan(inputs);
    // A program is being compiled for this budget: a later trace capture may reuse it (planner::stable_budget).
    planner::record_budget(
        inputs, device->id(), plan, ttnn::core::current_mesh_command_queue(*device).trace_id().has_value());
    const std::vector<planner::CoreWork> work = planner::distribute_work(plan, inputs);
    const auto& fmt = plan.fmt;
    TT_FATAL(output.dtype() == input.dtype(), "group_norm: output dtype must be the input dtype");
    TT_FATAL(!plan.in_place || output.buffer() == input.buffer(), "group_norm: in place writes the input");
    TT_FATAL(
        !plan.map_aliased || (plan.sharded && plan.has_gamma && plan.NSEG == 1),
        "group_norm: the group map is aliased onto the gamma map only on a sharded core with one image segment");

    const uint32_t W = plan.W, T = plan.T, R = plan.R, h = plan.h;
    const bool is_rm = plan.is_rm, sharded = plan.sharded;
    const uint32_t hg = plan.has_gamma ? 1 : 0, hb = plan.has_beta ? 1 : 0;
    const tt::DataFormat in_df = datatype_to_dataformat_converter(fmt.in_dtype);
    const tt::DataFormat bf16_df = datatype_to_dataformat_converter(DataType::BFLOAT16);
    const tt::DataFormat f32_df = datatype_to_dataformat_converter(DataType::FLOAT32);
    const tt::DataFormat u32_df = datatype_to_dataformat_converter(DataType::UINT32);
    const uint32_t in_tile = fmt.in_tile;
    const CoreRangeSet cores = planner::used_cores(plan, inputs, work.size());
    const uint32_t map_period = plan.map_period;
    const uint32_t NU = plan.NU, NSEG = plan.NSEG;
    using planner::BF16_TILE_BYTES;
    using planner::F32_TILE_BYTES;

    ProgramDescriptor desc;
    // ---------------- Circular buffers ----------------
    if (is_rm) {
        if (sharded) {
            desc.cbs.push_back(shard_backed_cb(input, plan, {cb::INPUT_RM}, in_df));
            desc.cbs.push_back(shard_backed_cb(output, plan, {cb::OUTPUT_RM}, in_df));
        } else {
            desc.cbs.push_back(plain_cb(planner::D_RM * T * in_tile, cores, {{cb::INPUT_RM, {in_df, in_tile}}}));
        }
    }
    if (sharded && !is_rm) {
        if (plan.sfpu_shift) {
            // Float32: compute's UnpackToDestFp32 view of the shard (f32_view_at reads it at the walked view's
            // read pointer, so it must share the shard's base, size and page).
            desc.cbs.push_back(shard_backed_cb(input, plan, {cb::INPUT_TILES, cb::INPUT_KEEP, cb::INPUT_F32}, in_df));
        } else {
            desc.cbs.push_back(shard_backed_cb(input, plan, {cb::INPUT_TILES, cb::INPUT_KEEP}, in_df));
        }
        desc.cbs.push_back(shard_backed_cb(output, plan, {cb::OUTPUT_TILES}, in_df));
    } else {
        const uint32_t ring_pages = plan.ring_pages != 0 ? plan.ring_pages : planner::input_ring_pages(plan);
        CBDescriptor ring = plain_cb(
            ring_pages * in_tile, cores, {{cb::INPUT_TILES, {in_df, in_tile}}, {cb::INPUT_KEEP, {in_df, in_tile}}});
        if (plan.sfpu_shift) {
            // Float32: compute's UnpackToDestFp32 view of the same bytes (no L1).
            ring.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::INPUT_F32), .data_format = in_df, .page_size = in_tile});
        }
        desc.cbs.push_back(std::move(ring));
        if (!sharded) {
            const uint32_t chunk_bytes = T * in_tile;
            const uint32_t seq_bytes = planner::OUT_SEQ_PAGES * planner::OUT_SEQ_PAGE_BYTES;
            desc.cbs.push_back(
                plain_cb(plan.out_writer_chunks * chunk_bytes, cores, {{cb::OUTPUT_TILES, {in_df, in_tile}}}));
            desc.cbs.push_back(
                plain_cb(planner::OUT_READER_CHUNKS * chunk_bytes, cores, {{cb::OUTPUT_B, {in_df, in_tile}}}));
            desc.cbs.push_back(plain_cb(seq_bytes, cores, {{cb::OUT_SEQ_A, {u32_df, planner::OUT_SEQ_PAGE_BYTES}}}));
            desc.cbs.push_back(plain_cb(seq_bytes, cores, {{cb::OUT_SEQ_B, {u32_df, planner::OUT_SEQ_PAGE_BYTES}}}));
        }
    }
    desc.cbs.push_back(plain_cb(
        W * F32_TILE_BYTES,
        cores,
        {{cb::SUM_ACC, {f32_df, F32_TILE_BYTES}}, {cb::CHAN_SCALE, {f32_df, F32_TILE_BYTES}}}));
    desc.cbs.push_back(plain_cb(
        W * F32_TILE_BYTES,
        cores,
        {{cb::SUMSQ_ACC, {f32_df, F32_TILE_BYTES}}, {cb::CHAN_WORK, {f32_df, F32_TILE_BYTES}}}));
    if (!plan.map_aliased) {
        desc.cbs.push_back(plain_cb(W * BF16_TILE_BYTES, cores, {{cb::GROUP_MAP, {bf16_df, BF16_TILE_BYTES}}}));
    }
    // SFPU shift: the pilot rows hold a Float32 k (compute copies them to DEST; planner::pilot_tile_bytes).
    const uint32_t pilot_tile = planner::pilot_tile_bytes(plan.sfpu_shift);
    desc.cbs.push_back(
        plain_cb(W * pilot_tile, cores, {{cb::PILOT_ROWS, {plan.sfpu_shift ? f32_df : bf16_df, pilot_tile}}}));
    desc.cbs.push_back(plain_cb(BF16_TILE_BYTES, cores, {{cb::NEG_ONE, {bf16_df, BF16_TILE_BYTES}}}));
    desc.cbs.push_back(plain_cb(F32_TILE_BYTES, cores, {{cb::GROUP_SHIFT, {f32_df, F32_TILE_BYTES}}}));
    if (hg != 0) {
        CBDescriptor gamma_rows = plain_cb(
            (hg + hb) * W * fmt.amap_tile,
            cores,
            {{cb::GAMMA_ROWS, {datatype_to_dataformat_converter(fmt.amap_dtype), fmt.amap_tile}}});
        if (plan.map_aliased) {
            // The group map over the first W bf16 tiles (amap_tile >= BF16_TILE_BYTES, so they fit). The kernels
            // hand the bytes over (GN_MAP_ALIASED): the reader builds the gamma / beta maps after compute pops the map.
            gamma_rows.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::GROUP_MAP),
                .data_format = bf16_df,
                .page_size = BF16_TILE_BYTES});
        }
        desc.cbs.push_back(std::move(gamma_rows));
    }
    desc.cbs.push_back(plain_cb(2 * NSEG * F32_TILE_BYTES, cores, {{cb::LOCAL_PARTIALS, {f32_df, F32_TILE_BYTES}}}));
    desc.cbs.push_back(
        plain_cb(2 * R * NU * F32_TILE_BYTES, cores, {{cb::GATHERED_PARTIALS, {f32_df, F32_TILE_BYTES}}}));
    desc.cbs.push_back(plain_cb(2 * NU * F32_TILE_BYTES, cores, {{cb::STATS_OUT, {f32_df, F32_TILE_BYTES}}}));
    desc.cbs.push_back(plain_cb((2 * NU + 1) * F32_TILE_BYTES, cores, {{cb::GROUP_STATS, {f32_df, F32_TILE_BYTES}}}));
    const uint32_t stage = planner::staging_bytes(plan);
    desc.cbs.push_back(plain_cb(stage, cores, {{cb::AFFINE_STAGING, {bf16_df, stage}}}));
    const bool has_stage = plan.stage_pages > 0;
    if (has_stage) {
        desc.cbs.push_back(plain_cb(
            plan.stage_pages * in_tile,
            cores,
            {{cb::RM_STAGE_IN, {in_df, in_tile}}, {cb::RM_STAGE_OUT, {in_df, in_tile}}}));
    }

    if (plan.out_l1) {
        // Now that the L1 output exists, hold the static CBs to the real lowest live L1 buffer.
        const uint64_t live_budget = planner::l1_cb_budget(device, nullptr);
        uint64_t static_bytes = 0;
        for (const auto& d : desc.cbs) {
            if (d.buffer == nullptr) {
                static_bytes += d.total_size;
            }
        }
        if (static_bytes > live_budget) {
            throw PlanNotImplemented(fmt::format(
                "group_norm: the static CBs ({} B) exceed the L1 left below the L1 interleaved output "
                "({} B)",
                static_bytes,
                live_budget));
        }
    }

    // ---------------- Kernel args ----------------
    const auto in_page_bytes = static_cast<uint32_t>(input.buffer()->page_size());
    const auto out_page_bytes = static_cast<uint32_t>(output.buffer()->page_size());
    const std::optional<Tensor>& aff_ref = t.gamma.has_value() ? t.gamma : t.beta;
    const uint32_t aff_page_bytes = aff_ref.has_value() ? static_cast<uint32_t>(aff_ref->buffer()->page_size()) : 0u;
    Buffer* gamma_buf = t.gamma.has_value() ? t.gamma->buffer() : nullptr;
    Buffer* beta_buf = t.beta.has_value() ? t.beta->buffer() : nullptr;
    const uint32_t vc_last = plan.vc_last != 0 ? plan.vc_last : map_period;

    std::vector<uint32_t> reader_ct(args::reader_ct::COUNT);
    reader_ct[args::reader_ct::W] = W;
    reader_ct[args::reader_ct::CHUNK_HT] = h;
    reader_ct[args::reader_ct::IS_RM] = is_rm ? 1 : 0;
    reader_ct[args::reader_ct::HAS_GAMMA] = plan.gamma_one ? args::GAMMA_ONES : hg;
    reader_ct[args::reader_ct::HAS_BETA] = hb;
    reader_ct[args::reader_ct::R] = R;
    reader_ct[args::reader_ct::CG] = plan.Cg;
    reader_ct[args::reader_ct::WT_TOTAL] = plan.Wt;
    reader_ct[args::reader_ct::HT] = plan.Ht;
    reader_ct[args::reader_ct::GX] = plan.gx;
    reader_ct[args::reader_ct::IN_PAGE_BYTES] = in_page_bytes;
    reader_ct[args::reader_ct::MAP_PERIOD] = map_period;
    reader_ct[args::reader_ct::SHARDED] = sharded ? 1 : 0;
    reader_ct[args::reader_ct::HAS_STAGE] = has_stage ? 1 : 0;
    reader_ct[args::reader_ct::OPS] = plan.ops_path ? 1 : 0;
    reader_ct[args::reader_ct::IN_TILE_BYTES] = in_tile;
    reader_ct[args::reader_ct::AFF_ELEM] = fmt.aff_elem;
    reader_ct[args::reader_ct::AFF_TILE] = fmt.aff_tile ? 1 : 0;
    reader_ct[args::reader_ct::AFF_PAGE_BYTES] = aff_page_bytes;
    reader_ct[args::reader_ct::HW] = plan.HW;
    reader_ct[args::reader_ct::VC_LAST] = vc_last;
    reader_ct[args::reader_ct::IN_BFP8] = fmt.in_bfp8 ? 1 : 0;
    reader_ct[args::reader_ct::AFF_BFP8] = fmt.aff_bfp8 ? 1 : 0;
    reader_ct[args::reader_ct::SFPU_SHIFT] = plan.sfpu_shift ? 1 : 0;
    TensorAccessorArgs(input.buffer()).append_to(reader_ct);
    TensorAccessorArgs(gamma_buf).append_to(reader_ct);
    TensorAccessorArgs(beta_buf).append_to(reader_ct);
    reader_ct.push_back(out_page_bytes);
    TensorAccessorArgs(output.buffer()).append_to(reader_ct);

    auto compute_ct = [&](bool is_root) {
        std::vector<uint32_t> ct(args::compute_ct::COUNT);
        ct[args::compute_ct::W] = W;
        ct[args::compute_ct::CHUNK_HT] = h;
        ct[args::compute_ct::IS_RM] = is_rm ? 1 : 0;
        ct[args::compute_ct::HAS_GAMMA] = hg;
        ct[args::compute_ct::HAS_BETA] = hb;
        ct[args::compute_ct::R] = R;
        ct[args::compute_ct::SHARDED] = sharded ? 1 : 0;
        ct[args::compute_ct::IS_ROOT] = is_root ? 1 : 0;
        ct[args::compute_ct::NU] = NU;
        ct[args::compute_ct::MAP_PERIOD] = map_period;
        ct[args::compute_ct::COL_MASK] = plan.col_mask ? 1 : 0;
        ct[args::compute_ct::HAS_STAGE] = has_stage ? 1 : 0;
        ct[args::compute_ct::OPS] = plan.ops_path ? 1 : 0;
        ct[args::compute_ct::GX] = plan.gx;
        ct[args::compute_ct::VC_LAST] = vc_last;
        ct[args::compute_ct::GATHER_ROWS] = plan.gather_rows;
        ct[args::compute_ct::EXACT_MOMENTS] = plan.exact_moments ? 1 : 0;
        ct[args::compute_ct::SFPU_SHIFT] = plan.sfpu_shift ? 1 : 0;
        ct[args::compute_ct::GATHERED_ROWS] = plan.gather_rows * plan.cpi;
        return ct;
    };
    auto writer_ct = [&](bool is_root) {
        std::vector<uint32_t> ct(args::writer_ct::COUNT);
        ct[args::writer_ct::W] = W;
        ct[args::writer_ct::CHUNK_HT] = h;
        ct[args::writer_ct::R] = R;
        ct[args::writer_ct::WT_TOTAL] = plan.Wt;
        ct[args::writer_ct::HT] = plan.Ht;
        ct[args::writer_ct::GX] = plan.gx;
        ct[args::writer_ct::OUT_PAGE_BYTES] = out_page_bytes;
        ct[args::writer_ct::IS_ROOT] = is_root ? 1 : 0;
        ct[args::writer_ct::IS_RM] = is_rm ? 1 : 0;
        ct[args::writer_ct::SHARDED] = sharded ? 1 : 0;
        ct[args::writer_ct::NU] = NU;
        ct[args::writer_ct::HAS_STAGE] = has_stage ? 1 : 0;
        ct[args::writer_ct::OPS] = plan.ops_path ? 1 : 0;
        ct[args::writer_ct::MAP_PERIOD] = map_period;
        ct[args::writer_ct::VC_LAST] = vc_last;
        ct[args::writer_ct::GATHER_ROWS_PER_CORE] = plan.gather_rows;
        TensorAccessorArgs(output.buffer()).append_to(ct);
        return ct;
    };

    // Compute in double, round to fp32 where the value is packed.
    const uint32_t inv_n_bits =
        std::bit_cast<uint32_t>(static_cast<float>(1.0 / (static_cast<double>(plan.HW) * plan.Cg)));
    const uint32_t eps_bits = std::bit_cast<uint32_t>(static_cast<float>(attrs.eps));

    // The staged-row tails below take their length from the work list's entry type.
    static_assert(std::tuple_size_v<decltype(planner::CoreWork::staged)::value_type> == args::STAGED_ROW_WORDS);

    // Kernel groups: readers by NoC pairing (sw), writers / compute by (role, sw) / role.
    std::array<KernelDescriptor, 2> readers{};
    std::array<std::vector<CoreCoord>, 2> reader_cores;
    std::array<std::array<KernelDescriptor, 2>, 2> writers{};  // [root ? 0 : 1][sw]
    std::array<std::array<std::vector<CoreCoord>, 2>, 2> writer_cores_sw;
    std::array<KernelDescriptor, 2> computes{};  // [root ? 0 : 1]
    std::array<std::vector<CoreCoord>, 2> role_cores;

    for (const auto& wk : work) {
        const uint32_t sw = (!sharded && !wk.is_root && wk.core.x % 2 == 1) ? 1 : 0;
        const uint32_t role = wk.is_root ? 0 : 1;
        const uint32_t B_core = tt::div_up(wk.rows_core, h);
        const uint32_t K_core = std::min(plan.K_alloc, B_core);
        const CoreCoord root_virt = device->worker_core_from_logical_core(wk.root);

        RtArgs r(args::reader_rt::COUNT, 0u);
        r[args::reader_rt::IN_ADDR] = input.buffer();
        r[args::reader_rt::GAMMA_ADDR] = gamma_buf;
        r[args::reader_rt::BETA_ADDR] = beta_buf;
        r[args::reader_rt::UNIT_START] = wk.unit_start;
        r[args::reader_rt::NUM_BLOCKS] = wk.num_blocks;
        r[args::reader_rt::ROW_START] = wk.row_start;
        r[args::reader_rt::ROWS_CORE] = wk.rows_core;
        r[args::reader_rt::RESIDENT_CHUNKS] = K_core;
        r[args::reader_rt::IS_ROOT] = wk.is_root ? 1u : 0u;
        r[args::reader_rt::ROOT_X] = static_cast<uint32_t>(root_virt.x);
        r[args::reader_rt::ROOT_Y] = static_cast<uint32_t>(root_virt.y);
        r[args::reader_rt::OUT_ADDR] = output.buffer();
        r[args::reader_rt::XS] = wk.xs;
        r[args::reader_rt::VC] = wk.vc;
        r[args::reader_rt::L0] = wk.l0;
        r[args::reader_rt::OFF0] = wk.off0;
        r[args::reader_rt::G_UNIT] = wk.g_unit;
        r[args::reader_rt::RM_CREDIT_PAGES] = wk.rm_credit_pages;
        r[args::reader_rt::N_COLS] = static_cast<uint32_t>(wk.pilot_cores.size());
        for (const auto& pc : wk.pilot_cores) {
            const CoreCoord v = device->worker_core_from_logical_core(pc);
            r.emplace_back(static_cast<uint32_t>(v.x));
            r.emplace_back(static_cast<uint32_t>(v.y));
        }
        r.emplace_back(static_cast<uint32_t>(wk.staged.size()));
        for (const auto& trip : wk.staged) {
            for (uint32_t v : trip) {
                r.emplace_back(v);
            }
        }
        readers[sw].emplace_runtime_args(wk.core, r);
        reader_cores[sw].push_back(wk.core);

        RtArgs c(args::compute_rt::COUNT, 0u);
        c[args::compute_rt::NUM_BLOCKS] = wk.num_blocks;
        c[args::compute_rt::ROWS_CORE] = wk.rows_core;
        c[args::compute_rt::RESIDENT_CHUNKS] = K_core;
        c[args::compute_rt::INV_N_BITS] = inv_n_bits;
        c[args::compute_rt::EPS_BITS] = eps_bits;
        c[args::compute_rt::N_IMG] = wk.n_img;
        c[args::compute_rt::SEG_IMG0] = wk.seg_img0;
        c[args::compute_rt::W_VALID] = wk.w_valid;
        c[args::compute_rt::VC] = wk.vc;
        c[args::compute_rt::UNIT_START] = wk.unit_start;
        c[args::compute_rt::N_OPS] = static_cast<uint32_t>(wk.ops.size());
        for (uint32_t op : wk.ops) {
            c.emplace_back(op);
        }
        computes[role].emplace_runtime_args(wk.core, c);
        role_cores[role].push_back(wk.core);

        RtArgs w(args::writer_rt::COUNT, 0u);
        w[args::writer_rt::OUT_ADDR] = output.buffer();
        w[args::writer_rt::UNIT_START] = wk.unit_start;
        w[args::writer_rt::NUM_BLOCKS] = wk.num_blocks;
        w[args::writer_rt::ROW_START] = wk.row_start;
        w[args::writer_rt::ROWS_CORE] = wk.rows_core;
        w[args::writer_rt::RESIDENT_CHUNKS] = K_core;
        w[args::writer_rt::SLOT] = wk.slot;
        w[args::writer_rt::ROOT_X] = static_cast<uint32_t>(root_virt.x);
        w[args::writer_rt::ROOT_Y] = static_cast<uint32_t>(root_virt.y);
        w[args::writer_rt::CPI] = plan.cpi;
        w[args::writer_rt::N_IMG] = wk.n_img;
        w[args::writer_rt::N_SEG] = wk.n_seg;
        w[args::writer_rt::SEG_IMG0] = wk.seg_img0;
        w[args::writer_rt::RM_CREDIT_PAGES] = wk.rm_credit_pages;
        w[args::writer_rt::N_STAGED] = static_cast<uint32_t>(wk.staged.size());
        for (const auto& trip : wk.staged) {
            for (uint32_t v : trip) {
                w.emplace_back(v);
            }
        }
        writers[role][sw].emplace_runtime_args(wk.core, w);
        writer_cores_sw[role][sw].push_back(wk.core);
    }

    std::vector<KernelDescriptor> reader_kernels;
    for (uint32_t sw = 0; sw < 2; ++sw) {
        if (reader_cores[sw].empty()) {
            continue;
        }
        auto& k = readers[sw];
        k.kernel_source = factory_kernel_path("groupnorm_reader.cpp");
        k.core_ranges = reader_cores[1].empty() ? cores : merged(reader_cores[sw]);
        k.compile_time_args = reader_ct;
        k.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_1, .noc = sw != 0 ? NOC::NOC_1 : NOC::NOC_0};
        // Defines, not compile-time args (as GN_PAD_HR): plans without the alias keep their kernel binaries.
        if (plan.map_aliased) {
            k.defines.emplace_back("GN_MAP_ALIASED", "1");
        }
        reader_kernels.push_back(std::move(k));
    }
    std::vector<KernelDescriptor> writer_kernels;
    for (uint32_t role = 0; role < 2; ++role) {
        for (uint32_t sw = 0; sw < 2; ++sw) {
            if (writer_cores_sw[role][sw].empty()) {
                continue;
            }
            auto& k = writers[role][sw];
            k.kernel_source = factory_kernel_path("groupnorm_writer.cpp");
            k.core_ranges = merged(writer_cores_sw[role][sw]);
            k.compile_time_args = writer_ct(role == 0);
            k.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0, .noc = sw != 0 ? NOC::NOC_0 : NOC::NOC_1};
            writer_kernels.push_back(std::move(k));
        }
    }
    ComputeConfigDescriptor compute_config{
        .math_fidelity = MathFidelity::HiFi3,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = false,
        .math_approx_mode = false,
    };
    compute_config.unpack_to_dest_mode.assign(kUnpackModeSlots, UnpackToDestMode::Default);
    compute_config.unpack_to_dest_mode[cb::SUM_ACC] = UnpackToDestMode::UnpackToDestFp32;
    compute_config.unpack_to_dest_mode[cb::SUMSQ_ACC] = UnpackToDestMode::UnpackToDestFp32;
    if (plan.sfpu_shift) {
        // Float32 input: x and -k reach DEST whole (the FPU reads both only after the SFPU has shifted x), and so does
        // the root's k (mean, which the folded normalize's b' carries).
        compute_config.unpack_to_dest_mode[cb::INPUT_F32] = UnpackToDestMode::UnpackToDestFp32;
        compute_config.unpack_to_dest_mode[cb::PILOT_ROWS] = UnpackToDestMode::UnpackToDestFp32;
        compute_config.unpack_to_dest_mode[cb::GROUP_SHIFT] = UnpackToDestMode::UnpackToDestFp32;
        if (is_rm) {
            // Lossless tilize: through srcA the ring would already hold x as tf32. Sharded staged rows tilize from
            // RM_STAGE_IN; its alias RM_STAGE_OUT is only packed to, so the unpack mode is RM_STAGE_IN's alone.
            compute_config.unpack_to_dest_mode[cb::INPUT_RM] = UnpackToDestMode::UnpackToDestFp32;
            if (has_stage) {
                compute_config.unpack_to_dest_mode[cb::RM_STAGE_IN] = UnpackToDestMode::UnpackToDestFp32;
            }
        }
    }
    std::vector<KernelDescriptor> compute_kernels;
    for (uint32_t role = 0; role < 2; ++role) {
        if (role_cores[role].empty()) {
            continue;
        }
        auto& k = computes[role];
        k.kernel_source = factory_kernel_path("groupnorm_compute.cpp");
        k.core_ranges = merged(role_cores[role]);
        k.compile_time_args = compute_ct(role == 0);
        k.config = compute_config;
        // A define, not a compile-time arg: tile-aligned shapes keep their compile args and defines, so their compute
        // binaries are unchanged.
        if (plan.pad_hr != 0) {
            k.defines.emplace_back("GN_PAD_HR", std::to_string(plan.pad_hr));
        }
        if (plan.map_aliased) {
            k.defines.emplace_back("GN_MAP_ALIASED", "1");
        }
        compute_kernels.push_back(std::move(k));
    }

    // Gather semaphore first: its id is the writer's GATHER_SEMAPHORE_ID.
    const CoreCoord first_core = cores.ranges().front().start_coord;
    const auto gather_id = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
    TT_FATAL(
        gather_id.has_value() && *gather_id == args::GATHER_SEMAPHORE_ID,
        "group_norm: the gather semaphore must take id {}",
        args::GATHER_SEMAPHORE_ID);
    desc.semaphores.push_back(SemaphoreDescriptor{.id = *gather_id, .core_ranges = cores, .initial_value = 0});
    const auto mcast_first_id = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
    TT_FATAL(mcast_first_id.has_value(), "group_norm: no semaphore id left for the stats multicast");

    // Stats multicast: groups of cpi consecutive cores, sender = slot 0 (the unit root).
    const ttnn::kernel_lib::host::Mcast mcast(
        *device,
        ttnn::kernel_lib::host::McastConfig{.noc = NOC::NOC_1, .handshake = true},
        cores,
        plan.cpi,
        ttnn::kernel_lib::host::McastFixedSenderConfig{.sender_index = 0},
        sharded && !plan.mcast_row_major ? ttnn::kernel_lib::host::McastCoreOrder::ColumnMajor
                                         : ttnn::kernel_lib::host::McastCoreOrder::RowMajor);
    std::vector<std::reference_wrapper<KernelDescriptor>> writer_refs(writer_kernels.begin(), writer_kernels.end());
    mcast.attach(
        desc, "mcast", std::span<const std::reference_wrapper<KernelDescriptor>>(writer_refs), *mcast_first_id);

    for (auto& k : reader_kernels) {
        desc.kernels.push_back(std::move(k));
    }
    for (auto& k : writer_kernels) {
        desc.kernels.push_back(std::move(k));
    }
    for (auto& k : compute_kernels) {
        desc.kernels.push_back(std::move(k));
    }
    return desc;
}

GroupNormMeshWorkloadFactory::cached_mesh_workload_t GroupNormMeshWorkloadFactory::create_mesh_workload(
    const GroupNormParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const GroupNormInputs& t,
    Tensor& output) {
    // Every placed core's args of kernel `k`, appended to its role's list.
    using PlacedArgs = std::vector<std::reference_wrapper<RuntimeArgsData>>;
    const auto append_placed_args = [](Program& program, uint32_t k, PlacedArgs& placed) {
        auto& grid = GetRuntimeArgs(program, k);
        for (auto& column : grid) {
            for (auto& a : column) {
                if (a.size() > 0) {
                    placed.emplace_back(a);
                }
            }
        }
    };

    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& range : tensor_coords.ranges()) {
        const ProgramDescriptor desc = GroupNormProgramFactory::create_descriptor(attrs, t, output);
        Program program{desc};
        // A kernel's handle is its index in desc.kernels; its role is its processor (args header: kernel order):
        // the readers run on NCRISC (RISCV_1), the writers on BRISC (RISCV_0), the rest are the compute kernels.
        shared_variables_t sv;
        for (uint32_t k = 0; k < desc.kernels.size(); ++k) {
            const auto* dm = std::get_if<DataMovementConfigDescriptor>(&desc.kernels[k].config);
            if (dm == nullptr) {
                append_placed_args(program, k, sv.compute_args);
            } else if (dm->processor == DataMovementProcessor::RISCV_1) {
                append_placed_args(program, k, sv.reader_args);
            } else {
                append_placed_args(program, k, sv.writer_args);
            }
        }
        for (const auto& circular_buffer : program.circular_buffers()) {
            if (!circular_buffer->globally_allocated()) {
                continue;
            }
            const auto& idx = circular_buffer->buffer_indices();
            const bool is_input = idx.contains(cb::INPUT_RM) || idx.contains(cb::INPUT_TILES);
            std::optional<CBHandle>& slot = is_input ? sv.input_cb : sv.output_cb;
            TT_FATAL(!slot.has_value(), "group_norm: two shard-backed CBs over one tensor");
            slot = circular_buffer->id();
        }
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(sv));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void GroupNormMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached, const GroupNormParams& attrs, const GroupNormInputs& t, Tensor& output) {
    // The key pins every slot but these: the tensor address slots (reader IN / GAMMA / BETA / OUT_ADDR, writer
    // OUT_ADDR), compute EPS_BITS (eps is left out of the key) and the shard-backed CBs' addresses. The call's values,
    // once for every program.
    const HitValues values{
        .in_addr = static_cast<uint32_t>(t.input.buffer()->address()),
        .gamma_addr = t.gamma.has_value() ? static_cast<uint32_t>(t.gamma->buffer()->address()) : 0u,
        .beta_addr = t.beta.has_value() ? static_cast<uint32_t>(t.beta->buffer()->address()) : 0u,
        .out_addr = static_cast<uint32_t>(output.buffer()->address()),
        .eps_bits = std::bit_cast<uint32_t>(static_cast<float>(attrs.eps)),
    };
    for (auto& [range, program] : cached.workload.get_programs()) {
        auto& sv = cached.shared_variables.at(range);
        for (auto& a : sv.reader_args) {
            a.get()[args::reader_rt::IN_ADDR] = values.in_addr;
            a.get()[args::reader_rt::GAMMA_ADDR] = values.gamma_addr;
            a.get()[args::reader_rt::BETA_ADDR] = values.beta_addr;
            a.get()[args::reader_rt::OUT_ADDR] = values.out_addr;
        }
        for (auto& a : sv.writer_args) {
            a.get()[args::writer_rt::OUT_ADDR] = values.out_addr;
        }
        for (auto& a : sv.compute_args) {
            a.get()[args::compute_rt::EPS_BITS] = values.eps_bits;
        }
        // Re-point on every hit, even at an unchanged address: the CB config holds a Buffer*, and a new tensor can
        // reuse a freed tensor's address.
        if (sv.input_cb.has_value()) {
            UpdateDynamicCircularBufferAddress(program, *sv.input_cb, *t.input.buffer());
        }
        if (sv.output_cb.has_value()) {
            UpdateDynamicCircularBufferAddress(program, *sv.output_cb, *output.buffer());
        }
    }
}

}  // namespace ttnn::operations::normalization::group_norm
