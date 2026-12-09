// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>

#include "ttnn/tensor/tensor.hpp"

// The planner of aten_cat_program_descriptor.py (create_program_descriptor up to the kernel descriptors): regime,
// geometry, core split and DRAM bank classes. Runs on a cache miss only.
namespace ttnn::operations::aten_cat {

struct BankClass {
    uint32_t x0 = 0;
    uint32_t cols = 0;
    uint32_t base = 0;   // bank-affine split: class pages per core
    uint32_t extra = 0;  // ... and how many cores hold one more
    uint32_t mask = 0;   // bit b: bank b belongs to this class
    uint32_t count = 0;  // banks in the class
};

struct AtenCatPlan {
    uint32_t regime = 0;  // ::aten_cat::regime
    bool mask_padding = false;
    bool writer_zeros = false;
    bool writer_shares = false;
    bool bank_split = false;     // the bank-affine split (tile_runs, DRAM output, every input page in its output bank)
    uint32_t tile_bytes = 0;     // output.buffer_page_size()
    uint32_t elem_bytes = 0;     // output.element_size()
    uint32_t staging_tiles = 0;  // STAGING_SOURCES_PER_TILE * BLOCK_TILES
    uint32_t staging_cb_tiles = 0;  // assemble: staging_tiles + (assemble_w ? 1 : 0); tile_runs: 0 (no CB)

    // shared geometry (common_arg)
    uint32_t ht_count = 0;
    uint32_t wt_count = 0;
    uint32_t valid_rows_last = 0;
    uint32_t valid_cols_last = 0;
    uint32_t grid_x = 0;
    uint32_t base_tiles = 0;
    uint32_t extra_tiles = 0;
    uint32_t total_tiles = 0;

    // tile_runs
    uint32_t run_out = 0;
    std::vector<uint32_t> runs;          // per kept input
    uint32_t banks = 1;                  // 1 without bank classes
    std::array<BankClass, 2> classes{};  // MAX_BANK_CLASSES; unused entries all 0 (base / extra 0 without the split)

    // assemble
    uint32_t out_along_tiles = 0;
    uint32_t inner = 0;
    uint32_t total_along = 0;
    std::vector<uint32_t> along;  // per kept input
    std::vector<uint32_t> offs;   // per kept input

    tt::tt_metal::CoreRangeSet core_set;  // kernels and CBs (merged rectangles)
};

// kept: the inputs with elements; dim: canonical; output: the allocated output (page size, element size, buffer
// type, page count). Reads the grid and, for a DRAM output, the device's optimal DRAM-bank worker columns.
AtenCatPlan plan_aten_cat(const std::vector<Tensor>& kept, uint32_t dim, const Tensor& output);

}  // namespace ttnn::operations::aten_cat
