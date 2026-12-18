// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Regime COLUMNS of the codegen conv2d: the column streams of a ColumnsPlan and its cores. The plan rule
// is columns_choice (conv2d_codegen_plan.cpp), the program Conv2dCodegenColumnsProgramFactory
// (conv2d_codegen_program_factory.hpp), the kernels device/kernels_codegen/conv2d_columns* and, for the weights,
// LANES' reader and sender as column streams (conv2d_codegen_stream.hpp).
//
// The call is a 3x3 convolution at stride 1 with one zero of padding whose input lies in L1 in tile layout, one
// tile-row a shard on the grid's first cores row by row; the output takes the same shards. Its weights are more than
// a cluster's interface takes while the DRAM's banks give them, so no cluster takes them all: the output's channel
// tiles are dealt to the grid's columns, a pair a column (one channel tile of each bank). The core of a column in
// the grid's last row is its INJECTOR: it reads the column's weight tiles from the banks and sends them to the
// column's other cores. Every core of a column COMPUTES, the injector too: it takes a part of the zero-padded output
// positions on the column's channel tiles. Every core that holds a shard of the input copies it row-major into its
// store first (the twin); a core gathers the band of its part from the twins, computes on the padded grid and packs
// into its store (the staging); the real output rows go from the stagings into the output's shards, read by the
// cores of the shards.

#include <vector>

#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_stream.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

// The output of a ColumnsPlan: height-sharded in L1 on the cores of the input's shards, a tile-row a shard.
tt::tt_metal::MemoryConfig columns_output_memory_config(const Plan& plan);

// The store of a ColumnsPlan: a tensor that only reserves Plan::columns_store_tiles() tiles at one address of the L1
// of every core of the grid, which the route allocates for the call.
tt::tt_metal::TensorSpec columns_store_spec(const Plan& plan, const CoreCoord& grid, tt::tt_metal::DataType dtype);

// A ColumnsPlan's column streams: its K tiles, a pair of channel tiles a column.
ColumnStreams columns_streams(const Plan& plan);

// A ColumnsPlan's columns on a grid: column j's injector is the core (j, last row), its rectangle the column's other
// cores, (j, 0) .. (j, last row - 1); part y of the padded tile-rows is on the core (j, y), the injector's the last.
std::vector<Column> columns_of(const Plan& plan, const CoreCoord& grid);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
