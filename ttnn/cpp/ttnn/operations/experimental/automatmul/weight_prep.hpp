// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Weight preparation (port of automatmul.prepare_weight / _bands.AutoMatmulWeight.__init__, _wrap_dram_sharded,
// _wrap_interleaved, _pair_columns and _hw.probe_coords / endpoint_row_readers): a [K, N] host weight into the strip
// layout (8 DRAM channels x 4 contiguous K-major strips, bank-interleaved columns) as a DRAM HEIGHT_SHARDED device
// tensor, or an existing tt-metal DRAM-sharded / interleaved weight wrapped in place; plus the die geometry the
// program factories and the cost model read (translated core map, per-bank endpoint readers).

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "device/automatmul_weight_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

using LayoutPtr = std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>;

// the strip layout of a [K, N] weight (device-free): strips, sizes; pairs: N = 2 x whole tiles of gate / up pairs
ttnn::experimental::prim::automatmul::WeightLayout strip_layout(
    uint32_t K, uint32_t N, tt::tt_metal::DataType dtype, ttnn::experimental::prim::automatmul::Fidelity fid,
    bool pairs = false, uint32_t n_half = 0);
// host [K, N] row-major -> [8 * T * 32, 32] row-major in strip order (to_strips)
std::vector<float> to_strips(const ttnn::experimental::prim::automatmul::WeightLayout& w, const std::vector<float>& wt);
// gate [K, n], up [K, n] -> [K, 2 n32] in gate / up tile pairs (_pair_columns)
std::vector<float> pair_columns(const std::vector<float>& g, const std::vector<float>& u, uint32_t K, uint32_t n);

// the die geometry of a device (_finish_init): translated core map, grid, endpoint readers
void probe_geometry(tt::tt_metal::distributed::MeshDevice* device, ttnn::experimental::prim::automatmul::WeightLayout& w);

// prepare_weight: -> (device weight, layout)
std::pair<Tensor, LayoutPtr> prepare_weight(
    tt::tt_metal::distributed::MeshDevice* device, const std::vector<float>& wt, uint32_t K, uint32_t N,
    tt::tt_metal::DataType dtype, ttnn::experimental::prim::automatmul::Fidelity fid);
std::pair<Tensor, LayoutPtr> prepare_swiglu_weight(
    tt::tt_metal::distributed::MeshDevice* device, const std::vector<float>& gate, const std::vector<float>& up,
    uint32_t K, uint32_t n, tt::tt_metal::DataType dtype, ttnn::experimental::prim::automatmul::Fidelity fid);
// one weight per die of a mesh (row-major mesh order), all [K, N] (a paired SwiGLU weight: pairs, n_half): the strip
// layout stacked and sharded over the mesh (prepare_weight with a list of per-device tensors)
std::pair<Tensor, LayoutPtr> prepare_weight_dies(
    tt::tt_metal::distributed::MeshDevice* device, const std::vector<std::vector<float>>& per_die, uint32_t K,
    uint32_t N, tt::tt_metal::DataType dtype, ttnn::experimental::prim::automatmul::Fidelity fid, bool pairs = false,
    uint32_t n_half = 0);
// an existing DRAM WIDTH_SHARDED (tt-metal's DRAM-sharded) or DRAM-interleaved (Nt % 8 == 0) weight, read in place
// sparse (SPM2): sparse_matmul's experts [1, E, K, N]: also L1-sharded in any layout (read tile by tile through the
// TensorAccessor, as tt-metal's sparse in1 reader; not the NWT-3 in-place batched layout matmul refuses)
// natural (GCL4 F22): a DRAM-interleaved weight is read tile by tile in natural column order even at Nt % 8 == 0 (no
// strips, no output permutation): tt-metal's fuse_swiglu gate / up tile pairs stay adjacent columns
LayoutPtr wrap_weight(
    const Tensor& t, ttnn::experimental::prim::automatmul::Fidelity fid, bool transposed = false, bool sparse = false,
    bool natural = false);

}  // namespace ttnn::experimental::automatmul
