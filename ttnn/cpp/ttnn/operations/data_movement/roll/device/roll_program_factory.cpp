// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "roll_program_factory.hpp"
#include "roll_device_operation.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

// Why ROW_MAJOR sharded roll needs a dedicated kernel instead of the slice + concat composite
// used for interleaved roll:
//
//   * slice cuts a tensor into two unequal halves (e.g. widths W-shift and shift). Re-sharding
//     those odd-shaped halves with the original shard spec produces invalid shards — the shard
//     dims no longer divide the sliced shape ("page size must equal buffer size").
//   * concat's sharded program factories only accept specific (axis, layout) pairs (width concat
//     on height/block-sharded, height concat on width/block-sharded, ...). The slice→concat
//     decomposition of an arbitrary roll does not fit those combinations across HEIGHT/WIDTH/
//     BLOCK sharding and every dim.
//
// So a roll on a sharded tensor cannot be expressed as composite slice + concat for the general
// case. This factory instead performs the roll as a single per-core gather directly over the
// sharded buffers: it stays in one shard spec (no intermediate slices) and is not bound by
// slice's or concat's sharded constraints.

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {

// Spec names. The cache-hit override addresses the same reader and tensor parameters that
// create_program_artifacts declares.
const KernelSpecName ROLL_READER{"reader"};
const TensorParamName ROLL_INPUT{"input"};
const TensorParamName ROLL_OUTPUT{"output"};
const DFBSpecName ROLL_INPUT_SHARD{"input"};
const DFBSpecName ROLL_OUTPUT_SHARD{"output"};
const ScratchpadSpecName ROLL_SCRATCH{"scratch"};
const ScratchpadSpecName ROLL_DRAM_SRC0{"dram_src0"};
const ScratchpadSpecName ROLL_DRAM_SRC1{"dram_src1"};
const ScratchpadSpecName ROLL_DRAM_DST{"dram_dst"};

struct RollTransferDesc {
    // L1 mode: source identified by (src_physical_core, src_l1_offset).
    // DRAM mode: source identified by (src_dram_shard_idx, src_l1_offset used as intra-shard offset).
    CoreCoord src_physical_core;  // L1 mode only; zeroed in DRAM mode
    uint32_t src_dram_shard_idx;  // DRAM mode only; the linear shard index of the source
    uint32_t src_l1_offset;
    uint32_t dst_offset;
    uint32_t copy_size;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t num_rows;
};

// A contiguous cell-column run: dst cells [dst_col, dst_col+len) <- src cells [src_col, ...).
// The same column structure repeats for every cell-row, so it is computed once.
struct ColPiece {
    uint32_t dst_col;
    uint32_t src_col;
    uint32_t len;
};

// Everything create_program_artifacts() and override_runtime_arguments() need, computed once from the
// (hashed) shape/shift/dim/memory-config so the two paths can never disagree on layout or indices.
struct RollPlan {
    bool is_dram = false;
    bool is_dram_rm = false;
    bool is_tile = false;
    tt::DataFormat dfb_data_format{};
    CoreRangeSet grid;

    // DFB and scratchpad sizing (create_program_artifacts builds their specs from these).
    uint32_t shard_l1_size = 0;
    uint32_t dfb_page_size = 0;
    uint32_t scratch_size = 0;

    KernelSpec::CompileTimeArgs compile_time_args;
    // Fully-resolved per-core reader args: named fields plus a per-core vararg block of transfers. They
    // hold no buffer addresses: DRAM modes carry bank ids and offsets into each tensor's region of a bank,
    // which the kernel reaches through a BankView of the input/output. override_runtime_arguments
    // re-applies these and re-binds the input and output tensors on a hit.
    KernelRunArgs reader_run_args{.kernel = ROLL_READER};
};

RollPlan compute_roll_plan(
    const RollParams& operation_attributes, const RollInputs& tensor_args, const Tensor& output) {
    const Tensor& input = tensor_args.input;

    TT_FATAL(input.is_sharded() && output.is_sharded(), "Native sharded roll requires sharded input and output");

    const auto props = tt::tt_metal::experimental::get_device_properties(*input.device());
    const bool is_dram = input.memory_config().buffer_type() == BufferType::DRAM;
    const bool is_dram_rm = is_dram && input.layout() == Layout::ROW_MAJOR;
    // DRAM-RM mode uses full-shard L1 staging: read whole source shard(s) from DRAM into L1,
    // assemble the rolled result in L1 via element-level local copies (no DRAM alignment
    // constraint on L1 ops), then write the complete shard from L1 back to DRAM.
    // This avoids the NOC DRAM write alignment problem (32-byte minimum) that would arise
    // from per-row/per-element NOC writes. The write is always one full shard = shard_size
    // bytes, which we validate is 32-byte aligned below.
    if (is_dram_rm) {
        // Each shard cell-row is a buffer page padded up to the backing memory's alignment.
        // For DRAM this is the DRAM alignment (64B on Blackhole, 32B on Wormhole), NOT the L1
        // alignment — using the wrong alignment here desyncs the staged layout from the actual
        // in-DRAM layout and corrupts the gather.
        const uint32_t dram_alignment = props.dram_alignment();
        const uint32_t shard_size_check =
            (input.shard_spec().value().shape[0] *
             ((input.shard_spec().value().shape[1] * input.element_size() + dram_alignment - 1) / dram_alignment) *
             dram_alignment);
        TT_FATAL(
            shard_size_check % dram_alignment == 0,
            "DRAM-sharded RM roll requires shard_size ({} bytes) to be {}-byte aligned for NOC DRAM writes. "
            "Adjust shard dimensions so shard_h × align_up(shard_w × elem_size, {}) is a multiple of {}.",
            shard_size_check,
            dram_alignment,
            dram_alignment,
            dram_alignment);
    }

    const auto& shape = input.padded_shape();
    const uint32_t rank = shape.rank();
    const uint32_t shift = operation_attributes.shift;
    const int32_t dim = operation_attributes.dim;
    const bool is_last_dim = (static_cast<uint32_t>(dim) == rank - 1);

    // The gather works in "cells": a cell is one element for ROW_MAJOR, one tile for TILE.
    // Tile cells are contiguous in L1 and naturally aligned, so a tile-aligned roll is just a
    // permutation/rotation of whole tiles — identical to the row-major element gather.
    const bool is_tile = input.layout() == Layout::TILE;
    const tt::DataFormat dfb_data_format = datatype_to_dataformat_converter(output.dtype());
    const uint32_t cell_h = is_tile ? tt::constants::TILE_HEIGHT : 1;
    const uint32_t cell_w = is_tile ? tt::constants::TILE_WIDTH : 1;
    const uint32_t cell_size = is_tile ? tt::tile_size(dfb_data_format) : input.element_size();

    // Tile-aligned shift is required along the last two dims when tilized.
    if (is_tile) {
        if (is_last_dim) {
            TT_FATAL(shift % cell_w == 0, "Native tilized roll on the width dim requires a tile-aligned shift");
        } else if (static_cast<uint32_t>(dim) == rank - 2) {
            TT_FATAL(shift % cell_h == 0, "Native tilized roll on the height dim requires a tile-aligned shift");
        }
    }

    const uint32_t W_cells = shape[rank - 1] / cell_w;

    const auto& out_ss = output.shard_spec().value();
    const auto& in_ss = input.shard_spec().value();
    const uint32_t shard_cells_h = out_ss.shape[0] / cell_h;
    const uint32_t shard_cells_w = out_ss.shape[1] / cell_w;
    TT_FATAL(
        in_ss.shape[0] == out_ss.shape[0] && in_ss.shape[1] == out_ss.shape[1],
        "Native sharded roll expects identical input/output shard shapes");
    TT_FATAL(W_cells % shard_cells_w == 0, "Shard width must evenly divide the tensor");

    // Cell-row dim sizes (dims 0..rank-2 collapsed): the height dim is measured in tile-rows.
    std::vector<uint32_t> rd(rank, 1);
    uint32_t H_cells = 1;
    for (uint32_t i = 0; i + 1 < rank; i++) {
        rd[i] = (i == rank - 2) ? shape[i] / cell_h : shape[i];
        H_cells *= rd[i];
    }
    TT_FATAL(H_cells % shard_cells_h == 0, "Shard height must evenly divide the tensor");

    auto* device = input.device();

    // Support both ROW_MAJOR and COL_MAJOR shard orientations. The orientation does not change
    // how the tensor is cut into shards, only the order in which those shards are walked over the
    // core grid: ROW_MAJOR walks it x-inner, COL_MAJOR y-inner. See shard_to_core below.
    const bool row_major_orient = out_ss.orientation == ShardOrientation::ROW_MAJOR;
    TT_FATAL(
        out_ss.grid.ranges().size() == 1, "Native sharded roll requires a single contiguous rectangular CoreRange");
    const auto& grid_range = *out_ss.grid.ranges().begin();
    const uint32_t grid_cols = grid_range.end_coord.x - grid_range.start_coord.x + 1;
    const uint32_t grid_rows = grid_range.end_coord.y - grid_range.start_coord.y + 1;

    // Shard-grid extent: how many shard positions the tensor spans in each direction.
    const uint32_t n_shard_cols = W_cells / shard_cells_w;
    const uint32_t n_shard_rows = H_cells / shard_cells_h;

    // Pre-compute physical core map indexed by [gy][gx]. Cores enumerated y-outer, x-inner.
    std::vector<std::vector<CoreCoord>> physical_cores(grid_rows, std::vector<CoreCoord>(grid_cols));
    for (uint32_t gy = 0; gy < grid_rows; gy++) {
        for (uint32_t gx = 0; gx < grid_cols; gx++) {
            physical_cores[gy][gx] = device->worker_core_from_logical_core(
                CoreCoord(grid_range.start_coord.x + gx, grid_range.start_coord.y + gy));
        }
    }

    const uint32_t num_cores = grid_rows * grid_cols;
    // A shard index past the last core would index off the end of all_transfers/physical_cores.
    TT_FATAL(
        n_shard_rows * n_shard_cols <= num_cores,
        "Native sharded roll: tensor spans {}x{} shards but the core grid only has {} cores",
        n_shard_rows,
        n_shard_cols,
        num_cores);

    // shard_index maps (cell_row, cell_col) → the buffer's linear shard index. Legacy sharding
    // numbers shards row-major over the shard grid for every layout and both orientations
    // (`core_to_host_pages` in tt_metal/impl/buffers/buffer.cpp), so orientation plays no part
    // here — it only decides which core that shard index lands on (see shard_to_core).
    auto shard_index = [&](uint32_t row, uint32_t col) -> uint32_t {
        const uint32_t sr = row / shard_cells_h;
        const uint32_t sc = col / shard_cells_w;
        return sr * n_shard_cols + sc;
    };

    // tt_metal places shard i on `corerange_to_cores(grid, n, row_wise=(orientation == ROW_MAJOR))[i]`,
    // i.e. (gx = i % grid_cols, gy = i / grid_cols) for ROW_MAJOR and (gx = i / grid_rows,
    // gy = i % grid_rows) for COL_MAJOR. all_transfers, physical_cores and the per-core arg loop all
    // enumerate the grid y-outer, x-inner (c = gy * grid_cols + gx), which makes ROW_MAJOR the
    // identity and COL_MAJOR a transpose. Conflating the two is only harmless when the shard grid
    // happens to match the core grid (BLOCK_SHARDED); for HEIGHT/WIDTH it picks the wrong core.
    auto shard_to_core = [&](uint32_t idx) -> uint32_t {
        return row_major_orient ? idx : (idx % grid_rows) * grid_cols + idx / grid_rows;
    };
    // Inverse of shard_to_core: which shard the core at enumeration index c owns.
    auto core_to_shard = [&](uint32_t c) -> uint32_t {
        return row_major_orient ? c : (c % grid_cols) * grid_rows + c / grid_cols;
    };

    const uint32_t l1_alignment = props.node_local_mem_alignment();
    // Sharded buffers store one shard cell-row per page, padded up to the backing memory's
    // alignment. DRAM pages use the (larger) DRAM alignment — 64B on Blackhole, 32B on Wormhole —
    // whereas L1 pages use the L1 alignment. The row pitch must match whichever memory actually
    // holds the data, otherwise the staged copy and the host-computed offsets disagree.
    const uint32_t page_alignment = is_dram ? props.dram_alignment() : l1_alignment;
    const uint32_t row_pitch_bytes =
        ((shard_cells_w * cell_size + page_alignment - 1) / page_alignment) * page_alignment;

    auto local_offset = [&](uint32_t row, uint32_t col) {
        const uint32_t local_r = row % shard_cells_h;
        const uint32_t local_c = col % shard_cells_w;
        return local_r * row_pitch_bytes + local_c * cell_size;
    };

    // Strides over the cell-row dims (all dims except the last), row-major, for higher-dim rolls.
    std::vector<uint32_t> row_stride(rank, 0);
    if (!is_last_dim) {
        uint32_t s = 1;
        for (int32_t k = static_cast<int32_t>(rank) - 2; k >= 0; k--) {
            row_stride[k] = s;
            s *= rd[k];
        }
    }
    // Coordinate shift for the rolled dim, in cell-row units (tile-rows for the height dim).
    const uint32_t dim_size_cells = (static_cast<uint32_t>(dim) == rank - 2) ? rd[dim] : shape[dim];
    const uint32_t shift_cells = (static_cast<uint32_t>(dim) == rank - 2) ? shift / cell_h : shift;

    auto rolled_src_row = [&](uint32_t r) -> uint32_t {
        // Decrement the dim-th coordinate by shift (mod dim_size); other coords unchanged.
        const uint32_t coord_d = (r / row_stride[dim]) % dim_size_cells;
        const uint32_t src_coord_d = (coord_d + dim_size_cells - (shift_cells % dim_size_cells)) % dim_size_cells;
        return r + (src_coord_d - coord_d) * row_stride[dim];
    };

    // --- Column-piece structure (identical for every cell-row) ---
    // Last-dim roll rotates columns within a row; higher-dim rolls keep columns identity.
    auto split_into_pieces = [&](uint32_t dst_col0, uint32_t src_col0, uint32_t len, std::vector<ColPiece>& out) {
        uint32_t done = 0;
        while (done < len) {
            const uint32_t dcol = dst_col0 + done;
            const uint32_t scol = src_col0 + done;
            const uint32_t dst_boundary = (dcol / shard_cells_w + 1) * shard_cells_w;
            const uint32_t src_boundary = (scol / shard_cells_w + 1) * shard_cells_w;
            const uint32_t piece = std::min({len - done, dst_boundary - dcol, src_boundary - scol});
            out.push_back(ColPiece{.dst_col = dcol, .src_col = scol, .len = piece});
            done += piece;
        }
    };

    std::vector<ColPiece> col_pieces;
    if (is_last_dim) {
        const uint32_t s = (shift / cell_w) % W_cells;
        if (s > 0) {
            split_into_pieces(0, W_cells - s, s, col_pieces);  // out[:, 0:s)   <- in[:, W-s:W)
        }
        split_into_pieces(s, 0, W_cells - s, col_pieces);  // out[:, s:W)   <- in[:, 0:W-s)
    } else {
        split_into_pieces(0, 0, W_cells, col_pieces);  // identity columns, permuted rows
    }

    // --- Build transfers, coalescing consecutive cell-rows into strided runs ---
    std::vector<std::vector<RollTransferDesc>> all_transfers(num_cores);

    for (const auto& p : col_pieces) {
        const uint32_t copy_bytes = p.len * cell_size;
        bool have_run = false;
        uint32_t run_dst_core = 0, run_src_core = 0, run_src_shard = 0;
        uint32_t run_src_off = 0, run_dst_off = 0, run_num = 0;
        auto flush = [&]() {
            if (!have_run) {
                return;
            }
            all_transfers[run_dst_core].push_back(RollTransferDesc{
                .src_physical_core = physical_cores[run_src_core / grid_cols][run_src_core % grid_cols],
                .src_dram_shard_idx = run_src_shard,
                .src_l1_offset = run_src_off,
                .dst_offset = run_dst_off,
                .copy_size = copy_bytes,
                .src_stride = row_pitch_bytes,
                .dst_stride = row_pitch_bytes,
                .num_rows = run_num,
            });
            have_run = false;
        };
        for (uint32_t r = 0; r < H_cells; r++) {
            const uint32_t src_row = is_last_dim ? r : rolled_src_row(r);
            const uint32_t src_shard = shard_index(src_row, p.src_col);
            const uint32_t dst_core = shard_to_core(shard_index(r, p.dst_col));
            const uint32_t src_core = shard_to_core(src_shard);
            const uint32_t src_off = local_offset(src_row, p.src_col);
            const uint32_t dst_off = local_offset(r, p.dst_col);
            // Extend the run only if cores match and both offsets advance by exactly one pitch.
            if (have_run && dst_core == run_dst_core && src_core == run_src_core &&
                dst_off == run_dst_off + run_num * row_pitch_bytes &&
                src_off == run_src_off + run_num * row_pitch_bytes) {
                run_num++;
            } else {
                flush();
                have_run = true;
                run_dst_core = dst_core;
                run_src_core = src_core;
                run_src_shard = src_shard;
                run_src_off = src_off;
                run_dst_off = dst_off;
                run_num = 1;
            }
        }
        flush();
    }

    // --- DFB and scratchpad sizing ---
    // L1 mode: an input DFB on the input shard, an output DFB on the output shard, and the scratch.
    // DRAM mode: only the scratch is allocated in L1. Input/output DFBs are not used
    // because DRAM data is addressed via bank IDs in the runtime args, not DFB read ptrs.
    const uint32_t dfb_page_size = is_tile ? cell_size : row_pitch_bytes;

    const uint32_t shard_l1_size = shard_cells_h * row_pitch_bytes;
    // Scratch: L1 mode uses it double-buffered; DRAM TILE uses it single-buffered.
    // DRAM RM allocates separate staging scratchpads (src0/src1/dst) instead, so scratch is L1-only.
    const uint32_t scratch_half = row_pitch_bytes + 2 * l1_alignment;
    const uint32_t scratch_size = (is_dram && !is_dram_rm) ? shard_l1_size : 2 * scratch_half;

    // --- DRAM shard address helpers ---
    // A DRAM shard grid is a single row whose x-coordinate is the bank id, and shard i sits on the
    // grid's i-th core in either orientation, so shard i lives in bank grid_start_x + i. The input and
    // output may sit on different grids, so each tensor's bank comes from its own grid.
    auto dram_first_bank = [](const tt::tt_metal::ShardSpec& ss) {
        TT_FATAL(
            ss.grid.ranges().size() == 1, "Native sharded roll requires a single contiguous rectangular CoreRange");
        return static_cast<uint32_t>(ss.grid.ranges().begin()->start_coord.x);
    };
    const uint32_t src_first_bank = is_dram ? dram_first_bank(in_ss) : 0;
    const uint32_t dst_first_bank = is_dram ? dram_first_bank(out_ss) : 0;
    auto src_bank_id = [&](uint32_t shard_idx) { return src_first_bank + shard_idx; };
    auto dst_bank_id = [&](uint32_t shard_idx) { return dst_first_bank + shard_idx; };
    // With one shard per bank, every shard starts at the start of its tensor's region of its bank.
    // The per-core args below carry only offsets into those regions, never a base with an offset folded in.

    // --- Kernel arg budget ---
    uint32_t max_num_transfers = 0;
    for (const auto& t : all_transfers) {
        max_num_transfers = std::max(max_num_transfers, static_cast<uint32_t>(t.size()));
    }
    constexpr uint32_t runtime_args_limit = 256;
    // L1 mode:       1 + 9*N args.
    // DRAM modes also take 2 common args (the input and output binding addresses), counted in their overhead.
    // DRAM TILE:     2 + 2 + 7*N args (dst_bank_id, count, then 7 per transfer).
    // DRAM RM:       2 + 2 + max_2_src_banks + 1 + 7*N args (dst_bank_id, num_src≤2, src0, src1?,
    //                count, 7*N). Worst case: 2 + 2 + 2 + 1 + 7*N = 7 + 7*N.
    const uint32_t args_per_transfer = is_dram_rm ? 7u : (is_dram ? 7u : 9u);
    const uint32_t args_overhead = is_dram_rm ? 7u : (is_dram ? 4u : 1u);
    TT_FATAL(
        args_overhead + max_num_transfers * args_per_transfer <= runtime_args_limit,
        "Native sharded roll: too many copy segments per core ({}). Reduce grid/shape.",
        max_num_transfers);

    // The L1 transfer layout keeps the field that carried the input CB id; the kernel reads its source through
    // the input DFB, so the field holds 0.
    constexpr uint32_t unused_src_field = 0;
    KernelSpec::CompileTimeArgs compile_time_args = {
        {"alignment", l1_alignment},
        {"scratch_half", scratch_half},
        {"shard_size", shard_l1_size},
    };

    RollPlan plan;
    plan.is_dram = is_dram;
    plan.is_dram_rm = is_dram_rm;
    plan.is_tile = is_tile;
    plan.dfb_data_format = dfb_data_format;
    plan.grid = out_ss.grid;
    plan.shard_l1_size = shard_l1_size;
    plan.dfb_page_size = dfb_page_size;
    plan.scratch_size = scratch_size;
    plan.compile_time_args = std::move(compile_time_args);

    // --- Per-core runtime args ---
    // The three builders emit each core's named fields and its transfer block, a vararg block the reader
    // kernel reads positionally. None holds a buffer address, so every value is fixed by the hashed
    // shape, shift, dim and shard grids.
    auto& run_args = plan.reader_run_args;
    auto build_runtime_args_l1 = [&](const CoreCoord& core, const std::vector<RollTransferDesc>& descs) {
        std::vector<uint32_t> args;
        args.reserve(descs.size() * 9);
        for (const auto& td : descs) {
            args.push_back(td.src_physical_core.x);
            args.push_back(td.src_physical_core.y);
            args.push_back(unused_src_field);
            args.push_back(td.src_l1_offset);
            args.push_back(td.dst_offset);
            args.push_back(td.copy_size);
            args.push_back(td.src_stride);
            args.push_back(td.dst_stride);
            args.push_back(td.num_rows);
        }
        AddRuntimeArgsForNode(
            run_args.runtime_arg_values, core, {{"num_transfers", static_cast<uint32_t>(descs.size())}});
        run_args.advanced_options.runtime_varargs[core] = std::move(args);
    };

    auto build_runtime_args_dram =
        [&](const CoreCoord& core, uint32_t dst_shard_idx, const std::vector<RollTransferDesc>& descs) {
            std::vector<uint32_t> args;
            args.reserve(descs.size() * 7);
            for (const auto& td : descs) {
                // src_bank_id, src_offset (intra-shard, into the input's bank region), dst_offset,
                // copy_size, src_stride, dst_stride, num_rows
                args.push_back(src_bank_id(td.src_dram_shard_idx));
                args.push_back(td.src_l1_offset);
                args.push_back(td.dst_offset);
                args.push_back(td.copy_size);
                args.push_back(td.src_stride);
                args.push_back(td.dst_stride);
                args.push_back(td.num_rows);
            }
            AddRuntimeArgsForNode(
                run_args.runtime_arg_values,
                core,
                {{"dst_bank_id", dst_bank_id(dst_shard_idx)}, {"num_transfers", static_cast<uint32_t>(descs.size())}});
            run_args.advanced_options.runtime_varargs[core] = std::move(args);
        };

    // DRAM RM mode: full-shard L1 staging.
    // Per core: dst_bank_id, num_src, num_xfers, then the vararg block
    //           [src0_bank_id, ..., (src_slot, src_off, dst_off, copy_size, src_stride, dst_stride, num_rows) x N]
    auto build_runtime_args_dram_rm = [&](const CoreCoord& core,
                                          uint32_t dst_shard_idx,
                                          const std::vector<RollTransferDesc>& descs) {
        // Reader hard-codes 2 staging scratchpads (src0/src1) and `src_base[2]`; higher-dim rolls whose
        // shard band straddles an outer-dim period can need 3+ sources. `roll.cpp` filters those
        // via `dram_rm_roll_needs_extra_source_shards` before dispatch — assert as belt-and-braces.
        std::vector<uint32_t> src_shards;
        std::unordered_map<uint32_t, uint32_t> src_to_slot;
        for (const auto& td : descs) {
            if (!src_to_slot.contains(td.src_dram_shard_idx)) {
                src_to_slot[td.src_dram_shard_idx] = static_cast<uint32_t>(src_shards.size());
                src_shards.push_back(td.src_dram_shard_idx);
            }
        }
        // Not TT_ASSERT: that compiles out in Release, and exceeding 2 sources does not trap — the
        // reader would index past `src_base[2]` and emit silently wrong data.
        TT_FATAL(
            src_shards.size() <= 2,
            "Native sharded roll DRAM RM: dst shard {} needs {} src shards; caller should have filtered via "
            "dram_rm_roll_needs_extra_source_shards.",
            dst_shard_idx,
            src_shards.size());
        std::vector<uint32_t> args;
        args.reserve(src_shards.size() + descs.size() * 7);
        for (uint32_t s : src_shards) {
            args.push_back(src_bank_id(s));
        }
        for (const auto& td : descs) {
            args.push_back(src_to_slot.at(td.src_dram_shard_idx));
            args.push_back(td.src_l1_offset);
            args.push_back(td.dst_offset);
            args.push_back(td.copy_size);
            args.push_back(td.src_stride);
            args.push_back(td.dst_stride);
            args.push_back(td.num_rows);
        }
        AddRuntimeArgsForNode(
            run_args.runtime_arg_values,
            core,
            {{"dst_bank_id", dst_bank_id(dst_shard_idx)},
             {"num_src", static_cast<uint32_t>(src_shards.size())},
             {"num_transfers", static_cast<uint32_t>(descs.size())}});
        run_args.advanced_options.runtime_varargs[core] = std::move(args);
    };

    for (uint32_t c = 0; c < num_cores; c++) {
        CoreCoord logical(grid_range.start_coord.x + c % grid_cols, grid_range.start_coord.y + c / grid_cols);
        if (is_dram_rm) {
            build_runtime_args_dram_rm(logical, core_to_shard(c), all_transfers[c]);
        } else if (is_dram) {
            build_runtime_args_dram(logical, core_to_shard(c), all_transfers[c]);
        } else {
            // L1 mode: data rides on the input/output DFBs borrowed from the tensors, whose addresses
            // follow the tensor arguments on every cache hit (no placeholder rt-arg needed).
            build_runtime_args_l1(logical, all_transfers[c]);
        }
    }

    return plan;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts RollShardedProgramFactory::create_program_artifacts(
    const RollParams& operation_attributes, const RollInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input_mesh_tensor = tensor_args.input.mesh_tensor();
    const auto& output_mesh_tensor = tensor_return_value.mesh_tensor();
    RollPlan plan = compute_roll_plan(operation_attributes, tensor_args, tensor_return_value);

    // --- Kernel ---
    KernelSpec reader{
        .unique_id = ROLL_READER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/roll/device/kernels/dataflow/roll_sharded_reader.cpp",
        .compile_time_args = plan.compile_time_args,
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    // Each mode binds different resources, and a kernel may not name a resource it has not bound, so the
    // mode reaches the kernel as a define that gates every mode-specific reference.
    if (plan.is_dram_rm) {
        reader.compiler_options.defines.emplace("ROLL_DRAM_RM", "1");
    } else if (plan.is_dram) {
        reader.compiler_options.defines.emplace("ROLL_DRAM_TILE", "1");
    }

    // --- Dataflow buffers and scratchpads ---
    // L1 mode: an input DFB on the input shard, an output DFB on the output shard, and the scratch.
    // DRAM mode: only the scratch is allocated in L1. Input/output DFBs are not used
    // because DRAM data is addressed via bank IDs in the runtime args, not DFB read ptrs.
    Group<DataflowBufferSpec> dataflow_buffers;
    Group<ScratchpadSpec> scratchpads;
    if (!plan.is_dram) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = ROLL_INPUT_SHARD,
            .entry_size = plan.dfb_page_size,
            .num_entries = plan.shard_l1_size / plan.dfb_page_size,
            .data_format_metadata = plan.dfb_data_format,
            .borrowed_from = ROLL_INPUT,
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = ROLL_OUTPUT_SHARD,
            .entry_size = plan.dfb_page_size,
            .num_entries = plan.shard_l1_size / plan.dfb_page_size,
            .data_format_metadata = plan.dfb_data_format,
            .borrowed_from = ROLL_OUTPUT,
        });
        // The reader is the only kernel touching either shard, by address with no FIFO ops, so it binds
        // each DFB as both producer and consumer.
        reader.dfb_bindings = {
            DFBBinding{
                .dfb_spec_name = ROLL_INPUT_SHARD,
                .accessor_name = "input",
                .endpoint_type = DFBEndpointType::PRODUCER,
            },
            DFBBinding{
                .dfb_spec_name = ROLL_INPUT_SHARD,
                .accessor_name = "input",
                .endpoint_type = DFBEndpointType::CONSUMER,
            },
            DFBBinding{
                .dfb_spec_name = ROLL_OUTPUT_SHARD,
                .accessor_name = "output",
                .endpoint_type = DFBEndpointType::PRODUCER,
            },
            DFBBinding{
                .dfb_spec_name = ROLL_OUTPUT_SHARD,
                .accessor_name = "output",
                .endpoint_type = DFBEndpointType::CONSUMER,
            },
        };
    } else {
        // DRAM modes address the input and output by bank id + offset through BankViews of these bindings.
        reader.tensor_bindings = {
            TensorBinding{
                .tensor_parameter_name = ROLL_INPUT,
                .accessor_name = "input",
            },
            TensorBinding{
                .tensor_parameter_name = ROLL_OUTPUT,
                .accessor_name = "output",
            },
        };
    }
    // Scratch: L1 mode uses it double-buffered; DRAM TILE uses it single-buffered.
    // DRAM RM allocates separate staging scratchpads (src0/src1/dst) instead, so scratch is L1-only.
    if (!plan.is_dram_rm) {
        scratchpads.push_back(ScratchpadSpec{
            .unique_id = ROLL_SCRATCH,
            .size_per_node = plan.scratch_size,
        });
        reader.scratchpad_bindings.push_back(ScratchpadBinding{
            .scratchpad_spec_name = ROLL_SCRATCH,
            .accessor_name = "scratch",
        });
    }

    // DRAM RM staging scratchpads: two sources + one destination, each = full shard size.
    if (plan.is_dram_rm) {
        for (const ScratchpadSpecName& name : {ROLL_DRAM_SRC0, ROLL_DRAM_SRC1, ROLL_DRAM_DST}) {
            scratchpads.push_back(ScratchpadSpec{
                .unique_id = name,
                .size_per_node = plan.shard_l1_size,
            });
            reader.scratchpad_bindings.push_back(ScratchpadBinding{
                .scratchpad_spec_name = name,
                .accessor_name = name.get(),
            });
        }
    }

    // --- Runtime args ---
    // Named per-core fields, then each core's transfer block as varargs: the block's length is the core's
    // transfer count, which differs between cores, so the count is set per node.
    if (plan.is_dram_rm) {
        reader.runtime_arg_schema.runtime_arg_names = {"dst_bank_id", "num_src", "num_transfers"};
    } else if (plan.is_dram) {
        reader.runtime_arg_schema.runtime_arg_names = {"dst_bank_id", "num_transfers"};
    } else {
        reader.runtime_arg_schema.runtime_arg_names = {"num_transfers"};
    }
    for (const auto& [core, varargs] : plan.reader_run_args.advanced_options.runtime_varargs) {
        reader.advanced_options.num_runtime_varargs_per_node[Nodes{core}] = static_cast<uint32_t>(varargs.size());
    }

    ProgramSpec spec{
        .name = "roll_sharded",
        .kernels = {std::move(reader)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                // The cache key holds the input's padded shape and the rest of its TensorLayout fixed, but not
                // its logical shape or alignment; the factory reads only padded values, so these relaxations
                // match the key exactly and such a hit is accepted.
                TensorParameter{
                    .unique_id = ROLL_INPUT,
                    .spec = input_mesh_tensor.tensor_spec(),
                    .relaxations = {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true},
                },
                TensorParameter{.unique_id = ROLL_OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "roll_sharded",
                    .kernels = {ROLL_READER},
                    .target_nodes = plan.grid,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(plan.reader_run_args)};
    run_args.tensor_args = {
        {ROLL_INPUT, input_mesh_tensor},
        {ROLL_OUTPUT, output_mesh_tensor},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs RollShardedProgramFactory::override_runtime_arguments(
    const RollParams& operation_attributes,
    const RollInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Re-run the planner -- create_program_artifacts' own source of truth -- and re-apply every per-core
    // arg. The per-core vararg count encodes the transfer count, which padded_shape fixes and the hash keys
    // on; the program checks each core's count against the one it was built with, so a mismatch means the
    // key stopped matching the program and fails loudly instead of writing a prefix.
    RollPlan plan = compute_roll_plan(operation_attributes, tensor_args, tensor_return_value);

    // L1 mode addresses data through the DFBs borrowed from the input/output; DRAM mode through the
    // input/output tensor bindings. Both follow these tensor arguments.
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(plan.reader_run_args)};
    run_args.tensor_args = {
        {ROLL_INPUT, tensor_args.input.mesh_tensor()},
        {ROLL_OUTPUT, tensor_return_value.mesh_tensor()},
    };
    return run_args;
}

bool sharded_roll_input_has_padding(const Tensor& input) {
    if (!input.is_sharded() || !input.shard_spec().has_value()) {
        return false;
    }
    if (input.logical_shape() != input.padded_shape()) {
        return true;
    }
    const auto& shard_shape = input.shard_spec()->shape;
    const uint32_t width = input.padded_shape()[-1];
    const uint32_t height = input.physical_volume() / width;
    return height % shard_shape[0] != 0 || width % shard_shape[1] != 0;
}

bool dram_rm_roll_needs_extra_source_shards(const Tensor& input, uint32_t shift, int32_t dim) {
    // Only DRAM ROW_MAJOR sharded input can hit the reader's `src_base[2]` limit. Everything
    // else routes through kernels that don't have this shape-dependent staging cap.
    if (!input.is_sharded() || input.memory_config().buffer_type() != BufferType::DRAM ||
        input.layout() != Layout::ROW_MAJOR || !input.shard_spec().has_value()) {
        return false;
    }
    const auto& shape = input.padded_shape();
    const uint32_t rank = shape.rank();
    if (dim < 0 || static_cast<uint32_t>(dim) >= rank) {
        return false;
    }
    // Last-dim rolls rotate columns within a fixed row → at most 2 src column-shards, never 3+.
    if (static_cast<uint32_t>(dim) == rank - 1) {
        return false;
    }

    const auto& ss = input.shard_spec().value();
    const uint32_t shard_cells_h = ss.shape[0];
    const uint32_t shard_cells_w = ss.shape[1];
    const uint32_t W_cells = shape[rank - 1];
    std::vector<uint32_t> rd(rank, 1);
    uint32_t H_cells = 1;
    for (uint32_t i = 0; i + 1 < rank; i++) {
        rd[i] = shape[i];
        H_cells *= rd[i];
    }
    // Not a valid native shape; the real fatal will fire in compute_roll_plan.
    if (shard_cells_w == 0 || shard_cells_h == 0 || W_cells % shard_cells_w != 0 ||
        H_cells % shard_cells_h != 0) {
        return false;
    }

    std::vector<uint32_t> row_stride(rank, 0);
    {
        uint32_t s = 1;
        for (int32_t k = static_cast<int32_t>(rank) - 2; k >= 0; k--) {
            row_stride[k] = s;
            s *= rd[k];
        }
    }
    const uint32_t dim_size_cells = (static_cast<uint32_t>(dim) == rank - 2) ? rd[dim] : shape[dim];
    if (dim_size_cells == 0 || (shift % dim_size_cells) == 0) {
        return false;  // No-op roll: every dst row's source is itself → 1 src shard per dst core.
    }
    const uint32_t shift_cells = shift;  // cell_h == 1 for RM.
    auto rolled_src_row = [&](uint32_t r) -> uint32_t {
        const uint32_t coord_d = (r / row_stride[dim]) % dim_size_cells;
        const uint32_t src_coord_d = (coord_d + dim_size_cells - (shift_cells % dim_size_cells)) % dim_size_cells;
        return r + (src_coord_d - coord_d) * row_stride[dim];
    };

    // Higher-dim roll: src_col == dst_col, so a dst shard's src shards differ only in row.
    // Walk cell-rows within each dst shard row-band, count unique src shard rows.
    const uint32_t n_shard_rows = H_cells / shard_cells_h;
    for (uint32_t dst_sr = 0; dst_sr < n_shard_rows; ++dst_sr) {
        std::unordered_set<uint32_t> unique_src_shard_rows;
        for (uint32_t r_local = 0; r_local < shard_cells_h; ++r_local) {
            const uint32_t r = dst_sr * shard_cells_h + r_local;
            unique_src_shard_rows.insert(rolled_src_row(r) / shard_cells_h);
            if (unique_src_shard_rows.size() > 2) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace ttnn::prim
