// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// ttnn.experimental.automatmul_*: the op's registered entry points (bound with ttnn::bind_function, as the other
// experimental ops). The Python package ttnn.experimental.automatmul (ttnn/ttnn/_experimental/automatmul) is the
// user-facing API over these: weight objects, argument checks and the torch-side weight split.
//
//   automatmul_prepare_weight / _swiglu_weight / _weight_dies / automatmul_wrap_weight: a weight in automatmul's layout
//     (device tensor + AutomatmulWeightLayout: strips, die geometry, the per-weight plan cache)
//   automatmul_matmul: y = act(a @ W), planned per call signature in C++ (cost models, the clock contour, the CB room
//     the caller's L1 leaves), run by the program factories (BANDS, 2D, 1D, ROWS, L1S GATHER, the converted fallback)
//   automatmul_mlp_call: the decode MLP (fused program or the split pair)
//   automatmul_prepare_ag_weight / _ag_swiglu_weight / _rs_weight, automatmul_all_gather_matmul,
//   automatmul_matmul_reduce_scatter: the fused collectives on one mesh axis (GCL: any group)

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ccl_ops.hpp"
#include "device/automatmul_weight_layout.hpp"
#include "native_matmul.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental {

using AutomatmulLayout = std::shared_ptr<ttnn::experimental::prim::automatmul::WeightLayout>;
using AutomatmulCollectiveWeight = std::shared_ptr<ttnn::experimental::automatmul::CollectiveWeight>;

std::pair<Tensor, AutomatmulLayout> automatmul_prepare_weight(
    tt::tt_metal::distributed::MeshDevice* device, const Tensor& host, tt::tt_metal::DataType dtype,
    const std::string& fidelity);
std::pair<Tensor, AutomatmulLayout> automatmul_prepare_swiglu_weight(
    tt::tt_metal::distributed::MeshDevice* device, const Tensor& gate, const Tensor& up, tt::tt_metal::DataType dtype,
    const std::string& fidelity);
std::pair<Tensor, AutomatmulLayout> automatmul_prepare_weight_dies(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& per_die, tt::tt_metal::DataType dtype,
    const std::string& fidelity, bool pairs, uint32_t n_half);
AutomatmulLayout automatmul_wrap_weight(
    const Tensor& weight, const std::string& fidelity, bool transposed = false, bool sparse = false);

Tensor automatmul_matmul(
    const Tensor& a,
    const Tensor& w,
    const AutomatmulLayout& layout,
    const std::optional<std::string>& activation,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<std::string>& plan,
    const std::string& kernel_dir,
    bool arg_tables,
    const std::optional<Tensor>& bias,
    bool transpose_a,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id = std::nullopt,  // NAT-4
    std::optional<uint32_t> in0_column_offset = std::nullopt,               // NAT5: read in place
    bool untilize_out = false,  // NAT12b: a row-major output (program_config.untilize_out)
    const std::optional<Tensor>& a2 = std::nullopt);  // GCL4: a two-tensor input's K suffix (a the prefix), in place
// NWT R1: ttnn.sparse_matmul's semantics (native_matmul.hpp sparse_matmul)
Tensor automatmul_sparse_matmul(
    const Tensor& a,
    const Tensor& b,
    const AutomatmulLayout& layout,
    const std::optional<Tensor>& sparsity,
    const std::optional<Tensor>& indices,
    std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::string& kernel_dir,
    bool arg_tables,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt);
Tensor automatmul_mlp_call(
    const Tensor& a,
    const Tensor& w_gu,
    const AutomatmulLayout& layout_gu,
    const Tensor& w_dn,
    const AutomatmulLayout& layout_dn,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<std::string>& plan,
    const std::string& kernel_dir,
    bool arg_tables);

AutomatmulCollectiveWeight automatmul_prepare_ag_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& per_die, tt::tt_metal::DataType dtype,
    const std::string& fidelity, uint32_t kbw, uint32_t ilv, std::optional<uint32_t> cluster_axis = std::nullopt);
AutomatmulCollectiveWeight automatmul_prepare_ag_swiglu_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& gates, const std::vector<Tensor>& ups,
    tt::tt_metal::DataType dtype, const std::string& fidelity, uint32_t kbw, uint32_t ilv,
    std::optional<uint32_t> cluster_axis = std::nullopt);
AutomatmulCollectiveWeight automatmul_prepare_rs_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& per_die, tt::tt_metal::DataType dtype,
    const std::string& fidelity, std::optional<uint32_t> cluster_axis = std::nullopt);
// GCL2 (DESIGN.md 2.52): a ttnn weight read in place (its natural K order): the layout only; each call passes the
// tensor as w_tensor
AutomatmulCollectiveWeight automatmul_wrap_ag_weight(
    const Tensor& w, const std::string& fidelity, uint32_t kbw = 0, std::optional<uint32_t> cluster_axis = std::nullopt,
    bool swiglu = false);
AutomatmulCollectiveWeight automatmul_wrap_rs_weight(
    const Tensor& w, const std::string& fidelity, std::optional<uint32_t> cluster_axis = std::nullopt);
Tensor automatmul_all_gather_matmul(
    const Tensor& x, const AutomatmulCollectiveWeight& w, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir,
    const std::optional<tt::tt_metal::DataType>& dtype = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt, const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<Tensor>& gather_buffer = std::nullopt, const std::optional<Tensor>& w_tensor = std::nullopt,
    // GCL5 (C9): tt-metal's fused addcmul y = a + s (x W + bias) b
    const std::optional<Tensor>& addcmul_a = std::nullopt, const std::optional<Tensor>& addcmul_b = std::nullopt,
    std::optional<float> scalar = std::nullopt);
// GCL4 (C8): all_gather_matmul whose output is `chunks` equal column chunks (tt-metal's chunks), each its own tensor
// (GCL5: with the addcmul too)
std::vector<Tensor> automatmul_all_gather_matmul_chunks(
    const Tensor& x, const AutomatmulCollectiveWeight& w, uint32_t chunks, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir,
    const std::optional<tt::tt_metal::DataType>& dtype = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt, const std::optional<Tensor>& gather_buffer = std::nullopt,
    const std::optional<Tensor>& w_tensor = std::nullopt, const std::optional<Tensor>& addcmul_a = std::nullopt,
    const std::optional<Tensor>& addcmul_b = std::nullopt, std::optional<float> scalar = std::nullopt);
Tensor automatmul_matmul_reduce_scatter(
    const Tensor& x, const AutomatmulCollectiveWeight& w, const std::optional<std::string>& path,
    const std::string& kernel_dir, const std::optional<tt::tt_metal::DataType>& dtype = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt, const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<Tensor>& gather_buffer = std::nullopt, const std::optional<Tensor>& w_tensor = std::nullopt);

}  // namespace ttnn::operations::experimental
