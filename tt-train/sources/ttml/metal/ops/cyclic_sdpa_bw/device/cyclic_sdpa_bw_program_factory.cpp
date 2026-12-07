// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include "cyclic_sdpa_bw_program_factory.hpp"

#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "cyclic_schedule.hpp"
#include "metal/common/program_utils.hpp"
#include "parity_snake.hpp"

namespace ttml::metal::ops::cyclic_sdpa_bw::device {

namespace {

constexpr auto kReaderPath =
    "tt-train/sources/ttml/metal/ops/cyclic_sdpa_bw/device/kernels/dataflow/"
    "cyclic_sdpa_bw_relay_reader.cpp";
constexpr auto kWriterPath =
    "tt-train/sources/ttml/metal/ops/cyclic_sdpa_bw/device/kernels/dataflow/"
    "cyclic_sdpa_bw_relay_writer.cpp";
constexpr auto kComputePath =
    "tt-train/sources/ttml/metal/ops/cyclic_sdpa_bw/device/kernels/compute/"
    "cyclic_sdpa_bw_compute.cpp";

constexpr uint32_t kTile = 32U;

// Where the buffer addresses sit in each kernel's runtime arguments, so that
// a cached program can be re-pointed at new tensors without rebuilding.
constexpr uint32_t kReaderFirstAddressArg = 2U;
constexpr uint32_t kReaderAddressCount = 9U;
constexpr uint32_t kWriterFirstAddressArg = 2U;
constexpr uint32_t kWriterAddressCount = 2U;

}  // namespace

CyclicLayout plan_layout(
    const tt::tt_metal::CoreCoord& compute_grid,
    uint32_t sequence_length,
    uint32_t rows_per_block_tiles,
    uint32_t slices,
    uint32_t max_groups,
    uint32_t max_block_tiles) {
    const uint32_t block_rows = rows_per_block_tiles * kTile;
    TT_FATAL(
        rows_per_block_tiles >= 1U && rows_per_block_tiles <= max_block_tiles,
        "cyclic_sdpa_bw: rows_per_block_tiles must be 1 to {}; got {}. Score tiles occupy "
        "contiguous DST registers with two shared scratch registers above them, which is "
        "rows_per_block_tiles + 2 of the eight Float32 registers.",
        max_block_tiles,
        rows_per_block_tiles);
    TT_FATAL(
        sequence_length % (2U * block_rows) == 0U,
        "cyclic_sdpa_bw: sequence length {} must be a multiple of 2 * {} = {}, because the "
        "schedule has T = 2C blocks of {} rows and C must come out a whole number of cores.",
        sequence_length,
        block_rows,
        2U * block_rows,
        block_rows);

    CyclicLayout layout;
    layout.cores_per_group = sequence_length / (2U * block_rows);
    layout.slices = slices;
    TT_FATAL(slices >= 1U, "cyclic_sdpa_bw: at least one (batch x head) slice is needed");
    const uint32_t C = layout.cores_per_group;
    TT_FATAL(C >= 1U, "cyclic_sdpa_bw: the schedule needs at least one core, got {}", C);

    // The group rectangle must have area exactly C: the parity snake is laid
    // along a serpentine path through it, and that is what makes every edge of
    // the snake a single hop. A rectangle with spare cells would break the
    // embedding, not merely waste cores.
    const auto grid_x = static_cast<uint32_t>(compute_grid.x);
    const auto grid_y = static_cast<uint32_t>(compute_grid.y);
    uint32_t best_capacity = 0U;
    for (uint32_t h = 1U; h <= grid_y; ++h) {
        if (C % h != 0U) {
            continue;
        }
        const uint32_t w = C / h;
        if (w > grid_x) {
            continue;
        }
        if (!placement_is_nearest_neighbor(C, w, h)) {
            continue;
        }
        const uint32_t across = grid_x / w;
        const uint32_t down = grid_y / h;
        const uint32_t capacity = across * down;
        // Prefer the shape that holds the most groups; among equals prefer the
        // wider one, which keeps the groups' rows shorter and the whole
        // footprint closer to square.
        if (capacity > best_capacity || (capacity == best_capacity && w > layout.group_width)) {
            best_capacity = capacity;
            layout.group_width = w;
            layout.group_height = h;
            layout.groups_across = across;
        }
    }
    TT_FATAL(
        best_capacity > 0U,
        "cyclic_sdpa_bw: no rectangle of area C = {} fits a {}x{} compute grid with every parity "
        "snake edge a single hop. C follows from the sequence length and the block height, so "
        "either change the sequence length or the block height.",
        C,
        grid_x,
        grid_y);
    // As many groups as fit and are useful, capped if asked; the slices they
    // do not cover side by side, they take in turn.
    layout.groups = std::min(slices, best_capacity);
    if (max_groups != 0U) {
        layout.groups = std::min(layout.groups, max_groups);
    }

    std::vector<tt::tt_metal::CoreRange> ranges;
    for (uint32_t g = 0; g < layout.groups; ++g) {
        const tt::tt_metal::CoreCoord origin{
            (g % layout.groups_across) * layout.group_width,
            (g / layout.groups_across) * layout.group_height};
        layout.group_origin.push_back(origin);
        ranges.emplace_back(
            origin,
            tt::tt_metal::CoreCoord{
                origin.x + layout.group_width - 1U, origin.y + layout.group_height - 1U});
    }
    // The union of the rectangles, never their bounding box: when the groups
    // do not tile that box, the cores in the gap receive the kernels but no
    // runtime arguments, and then wait forever on semaphores nobody posts to.
    layout.region = tt::tt_metal::CoreRangeSet(ranges);
    return layout;
}

CyclicSDPABackwardProgramFactory::cached_program_t CyclicSDPABackwardProgramFactory::create(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    using namespace tt::tt_metal;

    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    const auto& grad_output = tensor_args.grad_output;
    const auto& lse = tensor_args.log_sum_exp;
    const auto& row_scalar = tensor_args.row_scalar;
    const auto& grad_query = output[0];
    const auto& grad_key = output[1];
    const auto& grad_value = output[2];

    auto* device = query.device();
    const auto shape = query.logical_shape();
    // Sub-problems: chunk pairs of the local sequence, each one slice. The
    // schedule's N is a chunk, not the whole sequence.
    const uint32_t chunks = std::max(1U, args.sequence_chunks);
    const uint32_t pairs = static_cast<uint32_t>(std::max<size_t>(1, args.row_chunks.size()));
    const uint32_t batch = static_cast<uint32_t>(shape[0]);
    const uint32_t q_heads = static_cast<uint32_t>(shape[1]);
    const uint32_t heads = batch * q_heads;
    const uint32_t slices = heads * pairs;
    // Grouped-query attention: K and V carry kv_heads heads, each shared by
    // heads_per_group query heads (validated to divide). Every query head is
    // still its own slice -- its dQ is its own -- but the heads of a group add
    // into one dK and one dV, so they must run in turn on one core group, and
    // every visit of a column starts from what DRAM holds (the seeded path,
    // as in a ring step). kv_slices is the number of (batch, key head) slices
    // the key-side tensors are addressed by.
    //
    // With kv_partials > 1 the unit is the partial, not the key head: the
    // query heads of a key head are split into kv_partials subgroups, each
    // adding into its own dK / dV partial (grad_key and grad_value then have
    // kv_heads * kv_partials heads). heads_per_group is the query heads per
    // partial and kv_slices the (batch, partial) slices the dK / dV tensors
    // are addressed by; K and V themselves are still read by key head.
    const uint32_t kv_heads = static_cast<uint32_t>(key.logical_shape()[1]);
    const uint32_t kv_partials = std::max(1U, args.kv_partials);
    const uint32_t partial_heads = kv_heads * kv_partials;
    TT_FATAL(
        q_heads % partial_heads == 0U,
        "cyclic_sdpa_bw: kv_partials {} must divide the {} query heads per key head ({} query, {} key heads)",
        kv_partials,
        q_heads / kv_heads,
        q_heads,
        kv_heads);
    const uint32_t heads_per_group = q_heads / partial_heads;
    const uint32_t kv_slices = batch * partial_heads;
    // Chunk pairs that share a row chunk (dQ) or a column chunk (dK, dV) write
    // the same gradient rows; run side by side as slices of different groups
    // they would accumulate into them at once. Slices are dealt pair-major
    // (slice = pair * heads + idx, idx = sub * kv_slices + bg; see the relay
    // reader), so with a group count that divides kv_slices every query head
    // of one key head, and every pair of it, lands in the same group, in
    // turn: a divisor of kv_slices divides heads too.
    bool pairs_share_outputs = false;
    for (uint32_t p = 0; p < pairs; ++p) {
        for (uint32_t q = p + 1U; q < pairs; ++q) {
            pairs_share_outputs |=
                (args.row_chunks[p] == args.row_chunks[q]) || (args.col_chunks[p] == args.col_chunks[q]);
        }
    }
    const bool slices_share_outputs = pairs_share_outputs || heads_per_group > 1U;
    const uint32_t N = static_cast<uint32_t>(shape[2]) / chunks;
    const uint32_t d = static_cast<uint32_t>(shape[3]);

    auto layout = plan_layout(
        device->compute_with_storage_grid_size(), N, args.rows_per_block_tiles, slices, args.max_groups);
    if (slices_share_outputs) {
        uint32_t g = std::min(layout.groups, kv_slices);
        while (kv_slices % g != 0U) {
            --g;
        }
        if (g != layout.groups) {
            layout = plan_layout(device->compute_with_storage_grid_size(), N, args.rows_per_block_tiles, slices, g);
        }
    }
    // The pair table the kernels decode a slice with: the head arithmetic,
    // then pairs x (row chunk, column chunk). Appended after everything else
    // so the address slots that override_runtime_arguments patches stay where
    // they are.
    std::vector<uint32_t> pair_table = {chunks, pairs, heads, kv_slices, q_heads, kv_heads, heads_per_group};
    for (uint32_t p = 0; p < pairs; ++p) {
        pair_table.push_back(args.row_chunks.empty() ? 0U : args.row_chunks[p]);
        pair_table.push_back(args.col_chunks.empty() ? 0U : args.col_chunks[p]);
    }
    // After the pairs: the relay reader needs it to find a partial's key head.
    pair_table.push_back(kv_partials);
    const uint32_t C = layout.cores_per_group;
    const uint32_t Bt = args.rows_per_block_tiles;
    const uint32_t qWt = d / kTile;
    const uint32_t vWt = d / kTile;
    const uint32_t block_size = get_block_size(qWt, 4U);
    const uint32_t rowT = Bt * qWt;
    const uint32_t valT = Bt * vWt;
    const uint32_t scoreT = Bt * Bt;
    const auto& region = layout.region;

    auto program = CreateProgram();

    const uint32_t bf16_tile = 2U * kTile * kTile;
    const uint32_t fp32_tile = 4U * kTile * kTile;
    const auto make_cb = [&](uint32_t index, uint32_t tiles, tt::DataFormat format) {
        const uint32_t page = (format == tt::DataFormat::Float32) ? fp32_tile : bf16_tile;
        CreateCircularBuffer(
            program, region, CircularBufferConfig(tiles * page, {{index, format}}).set_page_size(index, page));
    };
    // Two packet slots for the row-side fields, one resident column.
    make_cb(tt::CBIndex::c_0, 2U * rowT, tt::DataFormat::Float16_b);   // Q_i
    make_cb(tt::CBIndex::c_3, 2U * valT, tt::DataFormat::Float16_b);   // dO_i
    // The packet's statistic block (512 bytes a row tile, two slots), and the
    // L / D scratch a streak start loads into (two slots of each).
    CreateCircularBuffer(
        program, region,
        CircularBufferConfig(2U * Bt * 512U, {{tt::CBIndex::c_4, tt::DataFormat::Float32}})
            .set_page_size(tt::CBIndex::c_4, 512U));
    make_cb(tt::CBIndex::c_5, 4U * Bt, tt::DataFormat::Float32);       // L_i, D_i scratch
    // dQ_i, travels along: two slots, and two views of them -- the compute
    // kernel reads the seed through c_15 and packs the updated packet through
    // c_17, onto the same memory (see the compute kernel's UPDATE-DQ).
    CreateCircularBuffer(
        program,
        region,
        CircularBufferConfig(
            2U * rowT * fp32_tile,
            {{tt::CBIndex::c_15, tt::DataFormat::Float32}, {tt::CBIndex::c_17, tt::DataFormat::Float32}})
            .set_page_size(tt::CBIndex::c_15, fp32_tile)
            .set_page_size(tt::CBIndex::c_17, fp32_tile));
    make_cb(tt::CBIndex::c_1, rowT, tt::DataFormat::Float16_b);        // K_j
    make_cb(tt::CBIndex::c_2, valT, tt::DataFormat::Float16_b);        // V_j
    make_cb(tt::CBIndex::c_6, 2U, tt::DataFormat::Float16_b);          // causal mask: triangle, all -inf
    make_cb(tt::CBIndex::c_10, scoreT, tt::DataFormat::Float32);       // P^T
    make_cb(tt::CBIndex::c_8, 1, tt::DataFormat::Float16_b);           // transpose fence
    // The statistics' remainders (see cyclic_dataflow_utils.hpp) and the
    // ones column that carries -D's into the matmul.
    make_cb(tt::CBIndex::c_9, 2U * Bt, tt::DataFormat::Float16_b);     // -L remainder, column 0
    make_cb(tt::CBIndex::c_29, 2U * Bt, tt::DataFormat::Float16_b);    // -D remainder, column 0
    make_cb(tt::CBIndex::c_28, 1, tt::DataFormat::Float16_b);          // ones column
    // The reader's "statistics are in L1" signal to the writer: two pages of
    // nothing, one per packet slot.
    CreateCircularBuffer(
        program, region,
        CircularBufferConfig(2U * 64U, {{tt::CBIndex::c_31, tt::DataFormat::Float16_b}})
            .set_page_size(tt::CBIndex::c_31, 64U));
    make_cb(tt::CBIndex::c_12, scoreT, tt::DataFormat::Float32);       // dS^T
    make_cb(tt::CBIndex::c_13, 2U * Bt, tt::DataFormat::Float32);      // L_i, row layout
    make_cb(tt::CBIndex::c_14, 2U * Bt, tt::DataFormat::Float32);      // D_i, row layout
    make_cb(tt::CBIndex::c_16, rowT, tt::DataFormat::Float16_b);       // K_j^T (scaled where exact)
    // dK and dV: the seed from DRAM and the output share one slot each (two
    // views), the accumulator sits between them; see the compute kernel.
    CreateCircularBuffer(
        program,
        region,
        CircularBufferConfig(
            rowT * fp32_tile, {{tt::CBIndex::c_18, tt::DataFormat::Float32}, {tt::CBIndex::c_20, tt::DataFormat::Float32}})
            .set_page_size(tt::CBIndex::c_18, fp32_tile)
            .set_page_size(tt::CBIndex::c_20, fp32_tile));
    make_cb(tt::CBIndex::c_19, rowT, tt::DataFormat::Float32);
    CreateCircularBuffer(
        program,
        region,
        CircularBufferConfig(
            valT * fp32_tile, {{tt::CBIndex::c_21, tt::DataFormat::Float32}, {tt::CBIndex::c_23, tt::DataFormat::Float32}})
            .set_page_size(tt::CBIndex::c_21, fp32_tile)
            .set_page_size(tt::CBIndex::c_23, fp32_tile));
    make_cb(tt::CBIndex::c_22, valT, tt::DataFormat::Float32);
    make_cb(tt::CBIndex::c_24, 1U, tt::DataFormat::Float32);           // readiness scratch
    make_cb(tt::CBIndex::c_25, 1U, tt::DataFormat::Float32);           // release word
    make_cb(tt::CBIndex::c_26, 1U, tt::DataFormat::Float32);           // column-gradient progress
    make_cb(tt::CBIndex::c_7, 2U, tt::DataFormat::Float32);            // slot-release tokens

    const uint32_t arrive_sem = CreateSemaphore(program, region, 0);
    const uint32_t release_sem = CreateSemaphore(program, region, 0);
    // Two readiness words per slot: the immutable fields and dQ arrive, and
    // are needed, at different times.
    const uint32_t ready_imm0_sem = CreateSemaphore(program, region, 0);
    const uint32_t ready_imm1_sem = CreateSemaphore(program, region, 0);
    const uint32_t ready_dq0_sem = CreateSemaphore(program, region, 0);
    const uint32_t ready_dq1_sem = CreateSemaphore(program, region, 0);
    const uint32_t credit_prev_sem = CreateSemaphore(program, region, 0);
    const uint32_t credit_next_sem = CreateSemaphore(program, region, 0);
    const uint32_t credit_self_sem = CreateSemaphore(program, region, 0);
    const uint32_t endpoint1_sem = CreateSemaphore(program, region, 0);
    const uint32_t endpoint2_sem = CreateSemaphore(program, region, 0);

    std::map<std::string, std::string> sync_defines;
    if (!args.use_barrier) {
        sync_defines["ENDPOINT_SYNC"] = "1";
    }
    // Each NoC routes in one direction only (NoC 0 towards +x, +y; NoC 1
    // towards -x, -y), so a hop to a grid neighbour on the wrong NoC goes
    // round the torus. The relay chooses the NoC per hop; both data movement
    // kernels therefore run in dynamic NoC mode, where either may use either.
    // TTML_CYCLIC_OWN_NOC=1 keeps each kernel on its own NoC (for A/B timing).
    const bool own_noc = std::getenv("TTML_CYCLIC_OWN_NOC") != nullptr;
    if (!own_noc) {
        sync_defines["DIRECTIONAL_NOC"] = "1";
    }
    const auto kNocMode = own_noc ? NOC_MODE::DM_DEDICATED_NOC : NOC_MODE::DM_DYNAMIC_NOC;
    // The unmasked schedule: every block pair live, 2T timesteps in two
    // passes. All three kernels need it, since it changes the timestep count
    // and which pair each core takes; the compute kernel additionally stops
    // applying the intra-block triangular mask.
    const bool dense = args.mask_type == ttml::metal::AttentionMaskType::None;
    if (dense) {
        sync_defines["DENSE_MODE"] = "1";
    }
    // Seed every column's gradients from DRAM: when accumulating into the
    // outputs, and whenever several query heads share a key head, since the
    // second head of a group must add to what the first left there.
    if (args.accumulate_into_outputs || heads_per_group > 1U) {
        sync_defines["SEED_COLUMN_GRADIENTS"] = "1";
    }
    std::map<std::string, std::string> compute_defines = sync_defines;
    compute_defines["COLUMN_RESIDENT"] = "1";
    compute_defines["RELEASE_TOKEN"] = "1";
    if (args.grad_query_in_tile_transposed) {
        compute_defines["DQ_IN_TILE_TRANSPOSED"] = "1";
    }
    if (args.grad_query_out_tile_transposed) {
        compute_defines["DQ_OUT_TILE_TRANSPOSED"] = "1";
    }
    // The softmax scale lives in the exponential and in the writer's score
    // seed, -(L + ln sqrt(d)) sqrt(d) (see the compute kernel).
    {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "0x%08Xu", std::bit_cast<uint32_t>(std::sqrt(static_cast<float>(d))));
        sync_defines["L_SEED_SCALE_BITS"] = buf;
    }

    std::vector<uint32_t> reader_args = {
        C, qWt, vWt, release_sem, ready_imm0_sem, ready_imm1_sem, ready_dq0_sem,
        ready_dq1_sem, credit_prev_sem, credit_next_sem, credit_self_sem, endpoint1_sem,
        endpoint2_sem, Bt};
    for (const auto* t : {&query, &key, &value, &grad_output, &lse, &row_scalar, &grad_query,
                          &grad_key, &grad_value}) {
        tt::tt_metal::TensorAccessorArgs(*t->buffer()).append_to(reader_args);
    }
    const auto reader = CreateKernel(
        program, kReaderPath, region,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .noc_mode = kNocMode,
            .compile_args = reader_args,
            .defines = sync_defines});

    std::vector<uint32_t> writer_args = {C, qWt, vWt, arrive_sem, release_sem, Bt};
    for (const auto* t : {&grad_key, &grad_value}) {
        tt::tt_metal::TensorAccessorArgs(*t->buffer()).append_to(writer_args);
    }
    // After the accessor args, where the kernel finds them by offset: the
    // packet-readiness semaphores, which the writer polls to start on a
    // timestep's statistics as soon as they land.
    writer_args.push_back(ready_imm0_sem);
    writer_args.push_back(ready_imm1_sem);
    const auto writer = CreateKernel(
        program, kWriterPath, region,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .noc_mode = kNocMode,
            .compile_args = writer_args,
            .defines = sync_defines});

    const uint32_t scaler = std::bit_cast<uint32_t>(1.0F / std::sqrt(static_cast<float>(d)));
    const uint32_t minus_one = std::bit_cast<uint32_t>(-1.0F);
    // sqrt(d): the exponential applies the softmax scale to its whole
    // argument, so the statistic it subtracts is divided by this first.
    const uint32_t inv_scaler = std::bit_cast<uint32_t>(std::sqrt(static_cast<float>(d)));
    // The exponential's bias constant, 127 - log2(sqrt d): ln sqrt(d) folded
    // in, so it computes exp(a x) / sqrt(d) (see the compute kernel).
    const uint32_t exp_bias = std::bit_cast<uint32_t>(127.0F - 0.5F * std::log2(static_cast<float>(d)));
    const uint32_t custom_inf = std::bit_cast<uint32_t>(tt::tt_metal::hal::get_inf());
    // The dQ seed -- the packet's running accumulator, and its transposed
    // scratch copy -- is unpacked straight into DST, so it keeps all 32 bits
    // at every hop; through a Src register it would lose 13 of them per
    // timestep, which was the dominant dQ error. Nothing else may take this
    // mode: a buffer in it cannot also be read by a matmul, and these two are
    // read only by copies.
    std::vector<UnpackToDestMode> unpack_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_mode[tt::CBIndex::c_15] = UnpackToDestMode::UnpackToDestFp32;
    // The column gradients' seeds and accumulators too: read only by the
    // reload and handover copies, so the running sums keep all 32 bits
    // across a handover and a reload rather than the register's 19.
    unpack_mode[tt::CBIndex::c_19] = UnpackToDestMode::UnpackToDestFp32;  // EXACT-ACCUM
    unpack_mode[tt::CBIndex::c_22] = UnpackToDestMode::UnpackToDestFp32;  // EXACT-ACCUM
    const auto compute = CreateKernel(
        program, kComputePath, region,
        ComputeConfig{
            .fp32_dest_acc_en = true,
            // Half-sync: the pass works in groups of at most two key tiles,
            // four Float32 registers, so the math and pack threads alternate
            // halves of the file and overlap. Nothing needs more than four.
            .dst_full_sync_en = false,
            .unpack_to_dest_mode = unpack_mode,
            .compile_args = {C, qWt, vWt, scaler, minus_one, custom_inf, block_size, Bt, inv_scaler, exp_bias},
            .defines = compute_defines});

    // Everything below is per group: the snake, and the barrier's coordinator
    // and multicast rectangle, all live inside one group's rectangle, which is
    // why several schedules share a grid without knowing about each other.
    for (uint32_t g = 0; g < layout.groups; ++g) {
        const auto origin = layout.group_origin[g];
        const auto logical_of = [&](uint32_t core) {
            const auto xy = placement_of(C, layout.group_width, core);
            return CoreCoord{origin.x + xy.x, origin.y + xy.y};
        };
        const auto noc_of_core = [&](uint32_t core) {
            return device->worker_core_from_logical_core(logical_of(core));
        };
        const auto coordinator = noc_of_core(1U);
        const auto mcast_start = device->worker_core_from_logical_core(origin);
        const auto mcast_end = device->worker_core_from_logical_core(
            CoreCoord{origin.x + layout.group_width - 1U, origin.y + layout.group_height - 1U});

        for (uint32_t c = 1U; c <= C; ++c) {
            const auto core = logical_of(c);
            const auto neighbors = snake_neighbors(C, c);
            const auto prev = noc_of_core(neighbors.prev != kNoCore ? neighbors.prev : c);
            const auto next = noc_of_core(neighbors.next != kNoCore ? neighbors.next : c);
            std::vector<uint32_t> rt = {
                c,
                g,
                query.buffer()->address(),
                key.buffer()->address(),
                value.buffer()->address(),
                grad_output.buffer()->address(),
                lse.buffer()->address(),
                row_scalar.buffer()->address(),
                grad_query.buffer()->address(),
                grad_key.buffer()->address(),
                grad_value.buffer()->address(),
                static_cast<uint32_t>(prev.x),
                static_cast<uint32_t>(prev.y),
                static_cast<uint32_t>(next.x),
                static_cast<uint32_t>(next.y)};
            // Every core of this group, for the endpoint reads.
            for (uint32_t r = 1U; r <= C; ++r) {
                const auto rc = noc_of_core(r);
                rt.push_back(static_cast<uint32_t>(rc.x));
                rt.push_back(static_cast<uint32_t>(rc.y));
            }
            // The slices this group runs in sequence, and the stride to the
            // next one. Appended after the coordinates so the address slots
            // that override_runtime_arguments patches stay where they are.
            const uint32_t slice_count = slices_of_group(layout, g);
            rt.push_back(slice_count);
            rt.push_back(layout.groups);
            rt.insert(rt.end(), pair_table.begin(), pair_table.end());
            SetRuntimeArgs(program, reader, core, rt);
            std::vector<uint32_t> wt = {
                c, g, grad_key.buffer()->address(), grad_value.buffer()->address(),
                static_cast<uint32_t>(coordinator.x), static_cast<uint32_t>(coordinator.y),
                static_cast<uint32_t>(mcast_start.x), static_cast<uint32_t>(mcast_start.y),
                static_cast<uint32_t>(mcast_end.x), static_cast<uint32_t>(mcast_end.y),
                c == 1U ? 1U : 0U, slice_count, layout.groups};
            wt.insert(wt.end(), pair_table.begin(), pair_table.end());
            SetRuntimeArgs(program, writer, core, wt);
            SetRuntimeArgs(program, compute, core, {c, slice_count});
        }
    }

    return cached_program_t{std::move(program), {reader, writer, compute, layout}};
}

void CyclicSDPABackwardProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const operation_attributes_t& /*args*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    auto& shared = cached_program.shared_variables;
    auto& program = cached_program.program;
    const auto& layout = shared.layout;

    const std::array<uint32_t, kReaderAddressCount> reader_addresses = {
        tensor_args.query.buffer()->address(),
        tensor_args.key.buffer()->address(),
        tensor_args.value.buffer()->address(),
        tensor_args.grad_output.buffer()->address(),
        tensor_args.log_sum_exp.buffer()->address(),
        tensor_args.row_scalar.buffer()->address(),
        output[0].buffer()->address(),
        output[1].buffer()->address(),
        output[2].buffer()->address()};
    const std::array<uint32_t, kWriterAddressCount> writer_addresses = {
        output[1].buffer()->address(), output[2].buffer()->address()};

    auto& reader_args = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (uint32_t g = 0; g < layout.groups; ++g) {
        const auto origin = layout.group_origin[g];
        for (uint32_t c = 1U; c <= layout.cores_per_group; ++c) {
            const auto xy = placement_of(layout.cores_per_group, layout.group_width, c);
            const tt::tt_metal::CoreCoord core{origin.x + xy.x, origin.y + xy.y};
            auto& rt = reader_args[core.x][core.y];
            for (uint32_t i = 0; i < kReaderAddressCount; ++i) {
                rt[kReaderFirstAddressArg + i] = reader_addresses[i];
            }
            auto& wt = writer_args[core.x][core.y];
            for (uint32_t i = 0; i < kWriterAddressCount; ++i) {
                wt[kWriterFirstAddressArg + i] = writer_addresses[i];
            }
        }
    }
}

}  // namespace ttml::metal::ops::cyclic_sdpa_bw::device
