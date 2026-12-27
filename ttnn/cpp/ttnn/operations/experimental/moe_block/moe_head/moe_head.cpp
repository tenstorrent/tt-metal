// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_head.hpp"
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <stdexcept>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/operations/experimental/moe_block/common/host_floats.hpp"
#include "ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/operations/experimental/moe_block/common/l1_budget.hpp"
#include "ttnn/operations/experimental/moe_block/common/mesh_routing.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"

#include "ttnn/operations/experimental/moe_block/moe_tail/moe_tail.hpp"

#include "device/head_model.hpp"
#include "device/moe_head_device_operation.hpp"

namespace ttnn::operations::experimental::moe_block::moe_head {

namespace moe_head_plan_detail {

// The model-level requirements of the MoE head: why not, or "".
std::string model_checks(const MoEModelDims& dims, const MoEDtypes& dtypes) {
    using tt::tt_metal::DataType;
    if (!dims.shared_expert_hidden_dim) {
        return "no shared expert (the MoE head is built around the shared expert's matmul cores)";
    }
    const auto weights_dtype = dtypes.shared_weights;
    if (weights_dtype != DataType::BFLOAT4_B && weights_dtype != DataType::BFLOAT8_B &&
        weights_dtype != DataType::BFLOAT16) {
        return "shared expert weights: bf4 / bf8 / bf16";
    }
    return "";
}

// The HeadShape (device/head_plan.hpp) of a block's head: grid = the compute grid (x at most 12), payload = the
// fabric's packet payload bytes, accumulators = the combine's, row_blocks = the rows of a call (one split's) as that
// many blocks of rows (the head's kernels block over them; plan_moe_head picks it).
HeadShape head_shape_of(
    MoEBlockResources& resources, uint32_t accumulators, tt::tt_metal::DataType shared_weights, uint32_t row_blocks) {
    using tt::tt_metal::DataType;
    const auto& dims = resources.dims();
    const auto& config = resources.config();
    const auto& topology = resources.topology();
    const auto& first_hops = resources.first_hops();
    const auto grid = resources.mesh_device().compute_with_storage_grid_size();
    // (the port senders' packet-header budget is Blackhole's, moe_head_port_headers::kHeadersPerRisc: Wormhole has 8
    // a RISC)
    TT_FATAL(resources.mesh_device().arch() == tt::ARCH::BLACKHOLE, "moe_head: Blackhole only (fabric packet headers)");
    HeadShape shape;
    shape.rows = config.split_tokens() / topology.R / row_blocks;
    shape.row_blocks = row_blocks;
    shape.splits = config.splits();
    shape.row_tokens = config.chunk_tokens / topology.R;  // (the caller's SP row: its real rows' closed form)
    shape.forward_chunks = std::max<uint32_t>(1, config.forward_chunks);
    shape.chunk_aligned = config.aligns_chunks(row_blocks);
    shape.hidden_dim = dims.emb_dim;
    shape.shared_expert_dim = dims.shared_expert_hidden_dim.value_or(0) / topology.C;
    shape.tp_size = topology.C;
    shape.router_candidates = dims.num_experts * dims.router.fold;
    shape.top_k = dims.top_k;
    shape.latent = dims.latent_dim;
    shape.fold = dims.router.fold;
    shape.remap_experts = dims.router.remap_experts;
    shape.nongated =
        dims.shared_expert_activation.value_or(ExpertActivation{}).kind == ExpertActivationKind::Relu2Softcap;
    shape.gate_up_holds_dest =
        dims.shared_expert_activation.value_or(ExpertActivation{}).kind == ExpertActivationKind::Situ;
    shape.links = config.num_links;
    shape.ring = topology.wrap_x;
    shape.grid = {uint32_t(grid.x), uint32_t(grid.y)};
    shape.sp_rows = topology.R;
    shape.sp_ring = topology.wrap_y;
    shape.transposed = topology.transposed;
    TT_FATAL(
        first_hops.N == topology.num_chips(),
        "moe_head: first hops for {} chips, the mesh has {}",
        first_hops.N,
        topology.num_chips());
    shape.first_hops = first_hops.dirs;
    shape.payload = uint32_t(resources.fabric_max_payload_bytes());
    shape.accumulators = accumulators;
    shape.w_dtype = shared_weights == DataType::BFLOAT4_B  ? WeightDtype::Bf4
                    : shared_weights == DataType::BFLOAT16 ? WeightDtype::Bf16
                                                           : WeightDtype::Bf8;
    return shape;
}

}  // namespace moe_head_plan_detail

namespace moe_head_l1_detail {

// The free L1 a core the head plans on when none is given: the block's rule (common/l1_budget.hpp
// free_l1_span_bytes: the L1 from the allocator's base up to the lowest occupied address now, with nothing allocated
// the allocator's L1 bank), less the planner's margin (what the block allocates in L1 after planning: 128 B a bank with
// its persistent words in L1_SMALL).
int64_t measured_free_l1(const tt::tt_metal::distributed::MeshDevice& mesh) {
    return int64_t(free_l1_span_bytes(mesh)) - kL1Margin;
}

// The other static CBs under the head's arena: the caller's, else the block's L1 plan's.
int64_t cb_floor_of(const MoEBlockResources& resources, std::optional<int64_t> cb_floor) {
    if (cb_floor) {
        return *cb_floor;
    }
    const auto l1_plan = block_l1_plan(resources);
    return l1_plan ? int64_t(l1_plan->head_cb_floor) : 0;
}

// The row-block counts a call's rows allow: whole tile rows a block, and (more than one block) whole pages of every
// DRAM bank a block for x and the shared expert's output, which the kernels step a block's stride a bank.
// MoEBlockConfig.force_head_row_blocks restricts the search to that count.
std::vector<uint32_t> row_block_counts(MoEBlockResources& resources, bool align_chunks) {
    const auto& config = resources.config();
    if (config.force_head_row_blocks) {
        return {config.force_head_row_blocks};
    }
    const auto& topology = resources.topology();
    const uint32_t rows = config.split_tokens() / topology.R, tp_size = topology.C, hidden = resources.dims().emb_dim;
    const uint32_t banks = resources.mesh_device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const bool latent = resources.dims().latent_dim.has_value();
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    std::vector<uint32_t> out;
    for (uint32_t k = 1; k <= 64; ++k) {
        if (rows % (k * tile) != 0) {
            continue;
        }
        const uint32_t block_rows = rows / k;
        if (k > 1) {
            if (!latent && block_rows % (tp_size * tile) != 0) {
                continue;
            }
            const uint64_t x_pages = uint64_t(block_rows / tile) * (hidden / tp_size / tile);
            const uint64_t y_pages = latent ? x_pages : uint64_t(block_rows / tp_size / tile) * (hidden / tile);
            if (x_pages % banks != 0 || y_pages % banks != 0) {
                continue;
            }
        }
        // Try one block per chunk first, then equal subdivisions when a whole chunk does not fit.
        if (align_chunks && (!config.aligns_chunks(k) || block_rows % (tp_size * tile) != 0)) {
            continue;
        }
        out.push_back(k);
    }
    return out;
}

}  // namespace moe_head_l1_detail

namespace moe_head_entry_detail {

using tt::tt_metal::DataType;

std::string key_of(uint32_t accumulators, int64_t free_l1, int64_t floor, DataType shared_weights) {
    return "A" + std::to_string(accumulators) + "/l1_" + std::to_string(free_l1) + "/floor_" + std::to_string(floor) +
           "/w" + std::to_string(static_cast<int>(shared_weights));
}

}  // namespace moe_head_entry_detail

int64_t moe_head_l1_free(MoEBlockResources& resources, std::optional<int64_t> l1_free) {
    if (l1_free) {
        return *l1_free;
    }
    // (measured once, at the block's first head: later calls keep its plan whatever L1 the block took since)
    return resources.plan<int64_t>(
        "moe_head/l1_free", [&] { return moe_head_l1_detail::measured_free_l1(resources.mesh_device()); });
}

static const HeadFit& plan_head(
    MoEBlockResources& resources,
    const MoEDtypes& dtypes,
    uint32_t accumulators,
    std::optional<int64_t> l1_free,
    std::optional<int64_t> cb_floor,
    bool align_chunks) {
    TT_FATAL(
        !resources.config().sp_traffic_only,
        "moe_head: MoEBlockConfig.sp_traffic_only - the head gathers x over the TP axis, which then has no ports");
    const int64_t free_l1 = moe_head_l1_free(resources, l1_free);
    const int64_t floor = moe_head_l1_detail::cb_floor_of(resources, cb_floor);
    const std::string name = (align_chunks ? "moe_head/aligned_plan/" : "moe_head/plan/") +
                             moe_head_entry_detail::key_of(accumulators, free_l1, floor, dtypes.shared_weights);
    const HeadFit& planned = resources.plan<HeadFit>(name, [&] {
        HeadFit refusal;
        refusal.reason = moe_head_plan_detail::model_checks(resources.dims(), dtypes);
        if (!refusal.reason.empty()) {
            return refusal;
        }
        HeadFitOptions options;
        options.l1_free = free_l1;
        options.cb_floor = floor;
        options.min_router_iterations = std::max<uint32_t>(1, resources.config().head_router_iterations);
        // The row blocks. The pick: the call's rows at once wherever they fit, else the count whose plan fits with the
        // least predicted time (blocks x a block's). A pick of more than kMaxRowChunks row chunks a block gives way to
        // the least predicted layout of at most kMaxRowChunks chunks a block, over every count, within kRowChunksSlack
        // of the pick's predicted time - unless the config forces the row blocks or the router iterations. Past two
        // chunks a block the head runs slower than head_cost predicts (with more than two router iterations, the
        // router's logits wait on its chain: the engine runs one iteration ahead). The kernels loop over the blocks in
        // one program.
        constexpr uint32_t kMaxRowChunks = 2;
        constexpr double kRowChunksSlack = 1.3;  // (head_cost's error between the two kinds of layout)
        const bool prefer_few_chunks =
            !resources.config().force_head_row_blocks && resources.config().head_router_iterations <= 1;
        std::optional<HeadFit> first, pick, preferred;
        double pick_us = 0, preferred_us = 0;
        bool preferred_moved = false;  // (its layout not its count's least predicted: its L1 note is another's)
        for (const uint32_t k : moe_head_l1_detail::row_block_counts(resources, align_chunks)) {
            const HeadShape shape =
                moe_head_plan_detail::head_shape_of(resources, accumulators, dtypes.shared_weights, k);
            HeadFit fit = head_plan_fit(shape, options);
            fit.row_blocks = k;
            if (!first) {
                first = fit;
            }
            if (!fit.ok || fit.planned.empty()) {
                continue;
            }
            if (align_chunks) {
                return fit;
            }
            // (this count's least predicted layout of at most kMaxRowChunks chunks, a copy with it in front)
            const auto few = std::find_if(fit.planned.begin(), fit.planned.end(), [&](const HeadPlanned& p) {
                return p.layout.row_chunks <= kMaxRowChunks;
            });
            if (prefer_few_chunks && few != fit.planned.end() && (!preferred || k * few->predicted_us < preferred_us)) {
                preferred = fit;
                preferred_moved = few != fit.planned.begin();
                std::rotate(
                    preferred->planned.begin(),
                    preferred->planned.begin() + (few - fit.planned.begin()),
                    preferred->planned.begin() + (few - fit.planned.begin()) + 1);
                preferred_us = k * few->predicted_us;
            }
            const bool one_block_fits = pick && pick->row_blocks == 1;
            if (!one_block_fits && (!pick || k * fit.planned[0].predicted_us < pick_us)) {
                pick_us = k * fit.planned[0].predicted_us;
                pick = std::move(fit);
            }
            if (pick && pick->row_blocks == 1 &&
                (!prefer_few_chunks || pick->planned[0].layout.row_chunks <= kMaxRowChunks)) {
                break;  // (one block of few enough chunks, or no preference: the pick)
            }
        }
        if (pick && pick->planned[0].layout.row_chunks > kMaxRowChunks && preferred &&
            preferred_us <= kRowChunksSlack * pick_us) {
            const std::string l1_note = preferred_moved || preferred->note.empty() ? "" : "; " + preferred->note;
            preferred->note = "at most " + std::to_string(kMaxRowChunks) +
                              " row chunks a block preferred: " + std::to_string(preferred->row_blocks) + " x " +
                              describe_layout(preferred->planned[0].layout) + " over " +
                              std::to_string(pick->row_blocks) + " x " + describe_layout(pick->planned[0].layout) +
                              l1_note;
            return *preferred;
        }
        if (pick) {
            return *pick;
        }
        if (!first) {
            first = HeadFit{};
            first->reason = "no row-block count divides the call's rows into whole tiles a block";
        } else {
            first->reason += " (and no row-block count of the call's rows fits either)";
        }
        return *first;
    });
    return planned;
}

const HeadFit& plan_moe_head(
    MoEBlockResources& resources,
    const MoEDtypes& dtypes,
    uint32_t accumulators,
    std::optional<int64_t> l1_free,
    std::optional<int64_t> cb_floor) {
    // If chunk alignment fails, try ordinary grouping before adding a split
    // that would reread all expert weights.
    if (resources.config().chunks_per_split()) {
        const auto& aligned = plan_head(resources, dtypes, accumulators, l1_free, cb_floor, true);
        if (aligned.ok && !aligned.planned.empty()) {
            return aligned;
        }
    }
    return plan_head(resources, dtypes, accumulators, l1_free, cb_floor, false);
}

namespace moe_head_entry_detail {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::TensorSpec;

TensorSpec dram_spec(uint32_t rows, uint32_t columns, DataType dtype, Layout layout) {
    return TensorSpec(
        ttnn::Shape({1, 1, rows, columns}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG));
}

// The head's persistent tensors (its outputs and the routing exchange's), in an inputs template: the shared expert's
// output holds every row block's rows, block after block.
MoEHeadInputs persistent_inputs(MoEBlockResources& resources, const HeadModel& model, uint32_t row_blocks) {
    const auto shapes = head_tensor_shapes(model);
    auto tensor = [&](const std::string& name, const TensorSpec& spec) {
        return resources.persistent_tensor("moe_head/" + name, spec);
    };
    // (the combine plan's tensors: plan_outputs[i] rows x columns uint32)
    auto plan_output = [&](const std::string& name, uint32_t i) {
        const auto [rows, columns] = shapes.plan_outputs[i];
        return tensor(name, dram_spec(rows, columns, DataType::UINT32, Layout::ROW_MAJOR));
    };
    MoEHeadInputs inputs{
        .y = tensor("y", dram_spec(shapes.y_rows * row_blocks, shapes.y_columns, DataType::BFLOAT16, Layout::TILE)),
        .rows = tensor(
            "rows",
            dram_spec(shapes.routing_rows_rows, shapes.routing_rows_columns, DataType::UINT16, Layout::ROW_MAJOR)),
        .dispatch_buffer = tensor(
            "xbuf",
            dram_spec(
                shapes.dispatch_buffer_rows, shapes.dispatch_buffer_columns, DataType::BFLOAT16, Layout::ROW_MAJOR)),
        .route = tensor("route", dram_spec(1, shapes.route_words, DataType::UINT32, Layout::ROW_MAJOR)),
        .slots = tensor("slots", dram_spec(shapes.slots_rows, shapes.slot_words, DataType::UINT32, Layout::ROW_MAJOR)),
        .counts = plan_output("counts", 0),
        .regions = plan_output("regions", 1),
        .token_index = plan_output("token_index", 2),
        .table = plan_output("table", 3),
        .plan = plan_output("plan", 4),
    };
    return inputs;
}

// A call's inputs: the template's persistent tensors with this call's x and weights.
MoEHeadInputs call_inputs(const MoEHeadSetup& setup, const Tensor& x, const MoEHeadWeights& weights) {
    ZoneScopedN("moe_head: call inputs");
    MoEHeadInputs inputs = setup.inputs;
    inputs.x = x;
    inputs.w = weights.w;
    inputs.w_router = weights.w_router;
    inputs.router_bias = weights.router_bias;
    inputs.router_index = weights.router_index;
    return inputs;
}

// The arena when the caller gives none: an L1 tensor the resources keep (the arena cores, a shard of arena_bytes
// each) - it holds the L1 for good; a block whose other ops need that L1 passes one arena it shares between them.
Tensor default_arena(MoEBlockResources& resources, const MoEHeadSetup& setup) {
    const auto& arena = setup.arena;
    if (arena.has_value()) {
        return *arena;
    }
    const auto cores = head_arena_cores(*setup.primary.model);
    const uint32_t words = setup.arena_bytes / 4;
    const MemoryConfig memory_config{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(cores, {1, words}, tt::tt_metal::ShardOrientation::ROW_MAJOR)};
    const TensorSpec spec(
        ttnn::Shape({cores.num_cores(), words}),
        tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), memory_config));
    setup.arena = resources.persistent_tensor("moe_head/arena", spec);
    return *setup.arena;
}

// Bind the same persistent words by name in both schedules. An iterated
// router also needs the iteration barrier (rit).
void bind_words(MoEBlockResources& resources, const std::string& key, HeadSchedule& schedule, uint32_t mailbox_words) {
    for (const auto& spec : head_words(*schedule.model, mailbox_words)) {
        const auto& tensor =
            resources.persistent_words("moe_head/" + key + "/" + spec.name, spec.cores, spec.words, spec.align);
        schedule.words.push_back(static_cast<uint32_t>(tensor.buffer()->address()));
    }
}

// The persistent tensors span every row block. Only the transient L1 arena
// can grow to the larger of the two schedules.
bool can_share_buffers(const HeadModel& primary, const HeadModel& full) {
    auto persistent_shapes = [](const HeadModel& model) {
        auto shapes = head_tensor_shapes(model);
        shapes.y_rows *= model.row_blocks;
        shapes.arena_bytes = 0;
        return shapes;
    };
    if (persistent_shapes(primary) != persistent_shapes(full)) {
        return false;
    }
    const auto words = head_words(primary, full.mailbox_words);
    for (const auto& spec : head_words(full, primary.mailbox_words)) {
        const auto it = std::find_if(words.begin(), words.end(), [&](const auto& w) { return w.name == spec.name; });
        if (it != words.end() && (it->words != spec.words || it->align != spec.align || it->cores != spec.cores)) {
            return false;
        }
    }
    return true;
}

// Group adjacent chunks only when the automatic schedule can use the same
// packed weights, routing buffers and persistent handshakes as the prefix loop.
std::optional<HeadSchedule> grouped_schedule(
    MoEBlockResources& resources, const HeadSchedule& primary, const HeadFit& fit) {
    const auto chunks = resources.config().chunks_per_split();
    if (!fit.ok || fit.planned.empty() || fit.row_blocks >= chunks || chunks % fit.row_blocks != 0) {
        return std::nullopt;
    }
    const auto& single = primary.config.layout;
    HeadSchedule full;
    full.config = primary.config;
    full.config.shape = moe_head_plan_detail::head_shape_of(
        resources, primary.config.shape.accumulators, primary.config.w_dtype, fit.row_blocks);
    auto compatible = [&](const HeadLayout& grouped) {
        return grouped.engine_columns == single.engine_columns && grouped.engine_rows == single.engine_rows &&
               grouped.row_tiles_per_core == single.row_tiles_per_core && grouped.k_step_tiles == single.k_step_tiles &&
               grouped.row_chunks > 1 &&
               grouped.row_chunks * single.router_iterations == single.row_chunks * grouped.router_iterations;
    };
    full.config.layout = fit.planned.front().layout;
    if (!compatible(full.config.layout)) {
        // The automatic layout can route several chunks at once. Keep its block
        // count but try one router iteration per prefix-sized group so the two
        // schedules use the same router cores and persistent barrier words.
        const uint32_t iterations = primary.config.shape.row_blocks * single.router_iterations;
        if (iterations % fit.row_blocks != 0) {
            return std::nullopt;
        }
        const auto alternative = head_plan_fit(
            full.config.shape,
            {.l1_free = full.config.l1_free,
             .cb_floor = full.config.cb_floor,
             .largest = false,
             .explain = false,
             .min_router_iterations = iterations / fit.row_blocks});
        const auto& plans = alternative.planned;
        auto it = std::find_if(plans.begin(), plans.end(), [&](const auto& p) { return compatible(p.layout); });
        if (it == plans.end()) {
            return std::nullopt;
        }
        full.config.layout = it->layout;
    }
    full.model = make_head_model(resources.mesh_device(), full.config, resources.port_luts());
    if (full.model->planner_instances != primary.model->planner_instances ||
        full.model->planner_cores != primary.model->planner_cores ||
        full.model->router_cores != primary.model->router_cores || !can_share_buffers(*primary.model, *full.model)) {
        return std::nullopt;
    }
    // A larger tail iteration can exceed L1 even when the prefix schedule fits.
    // Keep the primary schedule in that case, at the same split count.
    try {
        moe_tail::plan_moe_tail(resources, fit.row_blocks, DataType::BFLOAT8_B);
    } catch (const std::runtime_error& error) {
        log_debug(tt::LogOp, "moe_head: grouped tail plan rejected: {}", error.what());
        return std::nullopt;
    }
    return full;
}

}  // namespace moe_head_entry_detail

const MoEHeadSetup& setup_moe_head(
    MoEBlockResources& resources, const MoEDtypes& dtypes, uint32_t accumulators, std::optional<int64_t> l1_free) {
    ZoneScopedN("moe_head: setup lookup");
    using namespace moe_head_entry_detail;
    const int64_t free_l1 = moe_head_l1_free(resources, l1_free);
    const int64_t floor = moe_head_l1_detail::cb_floor_of(resources, std::nullopt);
    const std::string key = key_of(accumulators, free_l1, floor, dtypes.shared_weights);
    return resources.plan<MoEHeadSetup>("moe_head/setup/" + key, [&] {
        const HeadFit& fit = plan_moe_head(resources, dtypes, accumulators, free_l1, floor);
        TT_FATAL(fit.ok, "moe_head: the head does not fit: {}", fit.reason);
        const auto& dims = resources.dims();
        const auto& block_config = resources.config();
        auto& mesh = resources.mesh_device();
        MoEHeadSetup setup;
        HeadProgramConfig& program_config = setup.primary.config;
        program_config.shape =
            moe_head_plan_detail::head_shape_of(resources, accumulators, dtypes.shared_weights, fit.row_blocks);
        program_config.layout = fit.planned[0].layout;
        program_config.activation = dims.shared_expert_activation.value_or(ExpertActivation{});
        program_config.fidelity = dtypes.shared_fidelity;
        program_config.w_dtype = dtypes.shared_weights;
        program_config.route_scale = dims.router.route_scale;
        program_config.score_func = dims.router.score_func;
        program_config.handoff_bytes = block_config.handoff_bytes();
        program_config.l1_free = free_l1;
        program_config.cb_floor = floor;
        setup.primary.model = make_head_model(mesh, program_config, resources.port_luts());
        uint32_t mailbox_words = setup.primary.model->mailbox_words;
        setup.inputs = persistent_inputs(resources, *setup.primary.model, fit.row_blocks);
        setup.arena_bytes = head_tensor_shapes(*setup.primary.model).arena_bytes;
        if (program_config.shape.chunk_aligned) {
            const auto& automatic = plan_head(resources, dtypes, accumulators, free_l1, floor, false);
            setup.grouped = grouped_schedule(resources, setup.primary, automatic);
            if (automatic.ok && automatic.row_blocks < block_config.chunks_per_split() && !setup.grouped) {
                log_warning(
                    tt::LogOp,
                    "moe_head: automatic layout cannot share the packed plan, keeping {} row blocks for full packs",
                    fit.row_blocks);
            }
            if (setup.grouped) {
                const auto grouped =
                    resources.plan<uint32_t>(moe_tail::kGroupedRowBlocks, [&] { return automatic.row_blocks; });
                TT_FATAL(
                    grouped == automatic.row_blocks,
                    "moe_head: a resource cannot share tail schedules with different grouped block counts ({} and {})",
                    grouped,
                    automatic.row_blocks);
                mailbox_words = std::max(mailbox_words, setup.grouped->model->mailbox_words);
                setup.arena_bytes = std::max(setup.arena_bytes, head_tensor_shapes(*setup.grouped->model).arena_bytes);
            }
        }
        bind_words(resources, key, setup.primary, mailbox_words);
        if (setup.grouped) {
            bind_words(resources, key, *setup.grouped, mailbox_words);
        }
        return setup;
    });
}

MoEHeadWeights prepare_moe_head_weights(
    const std::optional<Tensor>& gate,
    const Tensor& up,
    const Tensor& down,
    const std::optional<Tensor>& latent_down,
    const Tensor& router_weight,
    const Tensor& router_bias,
    MoEBlockResources& resources,
    const MoEDtypes& dtypes,
    uint32_t accumulators,
    std::optional<int64_t> l1_free,
    const std::vector<uint32_t>& router_to_expert) {
    using namespace moe_head_entry_detail;
    const auto& setup = setup_moe_head(resources, dtypes, accumulators, l1_free);
    TT_FATAL(
        gate.has_value() != setup.primary.config.shape.nongated,
        "moe_head: gate weights must be provided exactly for gated shared experts");
    auto device_weights = prepare_head_weights(
        *setup.primary.model,
        gate ? to_floats(*gate, "moe_head") : std::vector<float>{},
        to_floats(up, "moe_head"),
        to_floats(down, "moe_head"),
        latent_down ? to_floats(*latent_down, "moe_head") : std::vector<float>{},
        to_floats(router_weight, "moe_head"),
        to_floats(router_bias, "moe_head"),
        router_to_expert);
    return MoEHeadWeights{
        .w = device_weights.w,
        .w_router = device_weights.router_w,
        .router_bias = device_weights.router_bias,
        .router_index = device_weights.router_index};
}

MoEHeadOutputs moe_head(
    const Tensor& x,
    const MoEHeadWeights& weights,
    MoEBlockResources& resources,
    const MoEDtypes& dtypes,
    uint32_t accumulators,
    std::optional<int64_t> l1_free,
    const std::optional<Tensor>& arena,
    const std::optional<Tensor>& actual_start,
    const std::optional<Tensor>& actual_end,
    uint32_t split,
    const std::optional<Tensor>& metadata,
    uint32_t live_chunks,
    bool allow_grouping,
    const std::optional<Tensor>& shared_input) {
    ZoneScopedN("moe_head: entry");
    using namespace moe_head_entry_detail;
    TT_FATAL(
        resources.config().pad_tokens == 0 || actual_start.has_value() || metadata.has_value(),
        "moe_head: a chunk with padding rows (MoEBlockConfig.pad_tokens) takes actual_start / actual_end");
    TT_FATAL(split < resources.config().splits(), "moe_head: split {} of {}", split, resources.config().splits());
    const auto& setup = setup_moe_head(resources, dtypes, accumulators, l1_free);
    const auto chunks = resources.config().chunks_per_split();
    const bool aligned = setup.primary.config.shape.chunk_aligned;
    TT_FATAL(
        !live_chunks || (metadata && aligned && live_chunks <= chunks),
        "moe_head: live_chunks requires a chunk-aligned split and packed metadata");
    // Only group a prefix ending at a block boundary. The primary plan divides
    // each chunk into one or more blocks, so it can execute any prefix.
    const auto live = live_chunks ? live_chunks : chunks;
    const bool group = allow_grouping && setup.grouped && (live * setup.grouped->config.shape.row_blocks) % chunks == 0;
    const auto& schedule = group ? *setup.grouped : setup.primary;
    const auto blocks = schedule.config.shape.row_blocks;
    const auto active = aligned ? live * blocks / chunks : blocks;
    MoEHeadParams params{
        .config = schedule.config,
        .plan_key = resources.plan_key(),
        .model = schedule.model,
        .words = schedule.words,
        .arena = arena ? *arena : default_arena(resources, setup),
        .split = split,
        .active_blocks = active};
    auto inputs = call_inputs(setup, x, weights);
    inputs.actual_start = actual_start;
    inputs.metadata = metadata;
    inputs.shared_input = shared_input;
    inputs.actual_end = actual_end;
    MoEHeadOutputs out{
        .shared_expert_output = inputs.y,
        .routing_rows = inputs.rows,
        .dispatch_buffer = inputs.dispatch_buffer,
        .route_words = inputs.route,
        .counts = inputs.counts,
        .regions = inputs.regions,
        .token_index = inputs.token_index,
        .table = inputs.table,
        .plan = inputs.plan,
        .row_blocks = blocks,
        .active_blocks = active};
    ttnn::prim::moe_block_head(params, inputs);
    return out;
}

}  // namespace ttnn::operations::experimental::moe_block::moe_head
