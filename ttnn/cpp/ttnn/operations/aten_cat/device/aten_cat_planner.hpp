// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "kernels/aten_cat_args.hpp"

// The planner of aten_cat_program_descriptor.py (create_program_descriptor up to the kernel descriptors): regime,
// geometry, core split and DRAM bank classes, as integers. One solve serves the three places that need it: the cache
// key (what builds the program), the cache miss (which also builds the core set) and the cache hit (the values of the
// common runtime args the key leaves out: sizes along dim, the split's page counts, the per-input table). The solve is
// memoized (solve_aten_cat), so one call solves at most once and a call that repeats the last one's shapes not at all.
namespace ttnn::operations::aten_cat {

// One DRAM bank class (tile_runs with a DRAM output): the banks of one DRAM column and the logical worker columns
// [x0, x0 + cols) just east of it. x0, cols, mask and count follow from the device; base, extra and used from the
// bank-affine split (all 0 without it).
struct BankClass {
    uint32_t x0 = 0;
    uint32_t cols = 0;
    uint32_t base = 0;   // bank-affine split: class pages per core
    uint32_t extra = 0;  // ... and how many cores hold one more
    uint32_t mask = 0;   // bit b: bank b belongs to this class
    uint32_t count = 0;  // banks in the class
    uint32_t used = 0;   // bank-affine split: the class's cores that hold pages (its part of the core set)
};

struct AtenCatPlan {
    // What builds the program (compile-time args, CB sizes, the core set): AtenCatDeviceOperation's cache key.
    uint32_t regime = 0;  // ::aten_cat::regime
    bool mask_padding = false;
    bool writer_zeros = false;
    bool writer_shares = false;
    bool bank_split = false;     // the bank-affine split (tile_runs, DRAM output, every input page in its output bank)
    uint32_t staging_tiles = 0;  // STAGING_SOURCES_PER_TILE * BLOCK_TILES
    uint32_t staging_cb_tiles = 0;  // assemble: staging_tiles + (assemble_w ? 1 : 0); tile_runs: 0 (no CB)
    uint32_t num_cores = 0;         // the contiguous row-wise split's cores (the core set without the bank split)
    uint32_t num_classes = 0;       // DRAM bank classes of the device (0 without them)

    // The common runtime args (aten_cat_args.hpp common_arg / tile_runs_arg / assemble_arg) but the addresses.
    tt::tt_metal::CoreCoord grid;
    uint32_t ht_count = 0;
    uint32_t wt_count = 0;
    uint32_t valid_rows_last = 0;
    uint32_t valid_cols_last = 0;
    uint32_t base_tiles = 0;
    uint32_t extra_tiles = 0;
    uint32_t total_tiles = 0;

    // tile_runs
    uint32_t run_out = 0;
    std::vector<uint32_t> runs;                                     // per kept input
    uint32_t banks = 1;                                             // 1 without bank classes
    std::array<BankClass, ::aten_cat::MAX_BANK_CLASSES> classes{};  // unused entries all 0

    // assemble
    uint32_t out_along_tiles = 0;
    uint32_t inner = 0;
    uint32_t total_along = 0;
    std::vector<uint32_t> along;  // per kept input
    std::vector<uint32_t> offs;   // per kept input

    // The reader's common runtime args with every input-address slot 0 (input_address_slot); the writer's are
    // [writer_arg::OUT_ADDR] followed by these.
    std::vector<uint32_t> reader_values;
};

// kept: the inputs with elements (in order, repeats kept); dim: canonical; output_buffer_type: where the output lives.
// Reads the grid and, for a tile_runs cat into DRAM, the device's DRAM bank classes (queried once per device). The
// last solve of the calling thread is kept: the same device, dim, output buffer type, kept[0] shape and sizes along dim
// return it without solving (the cache key's solve, then the hit's or the miss's, of one call), anything else replaces
// it. The reference is valid until the thread's next solve of other inputs.
const AtenCatPlan& solve_aten_cat(
    const std::vector<Tensor>& kept, uint32_t dim, tt::tt_metal::BufferType output_buffer_type);

// The cores of the kernels and CBs (merged rectangles): the first num_cores of the grid row by row, or with the
// bank-affine split each class's first `used` cores of its columns. Cache miss only.
tt::tt_metal::CoreRangeSet aten_cat_core_set(const AtenCatPlan& plan);

// The slot of input k's address in the reader's common runtime args.
uint32_t input_address_slot(const AtenCatPlan& plan, size_t k);

}  // namespace ttnn::operations::aten_cat
