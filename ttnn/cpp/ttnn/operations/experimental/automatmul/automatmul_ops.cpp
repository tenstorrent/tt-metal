// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "automatmul_ops.hpp"

#include <stdexcept>

#include "native_matmul.hpp"
#include "weight_prep.hpp"

namespace ttnn::operations::experimental {

namespace amm = ttnn::experimental::automatmul;
namespace prim = ttnn::experimental::prim::automatmul;

namespace {
prim::Fidelity fid_of(const std::string& f) {
    if (f == "LoFi") {
        return prim::Fidelity::LoFi;
    }
    if (f == "HiFi2") {
        return prim::Fidelity::HiFi2;
    }
    if (f == "HiFi4") {
        return prim::Fidelity::HiFi4;
    }
    throw std::invalid_argument("automatmul: math_fidelity must be LoFi, HiFi2 or HiFi4, got " + f);
}

std::vector<std::vector<float>> hosts(const std::vector<Tensor>& v) {
    std::vector<std::vector<float>> out;
    out.reserve(v.size());
    for (const auto& t : v) {
        out.push_back(t.to_vector<float>());
    }
    return out;
}

std::pair<Tensor, AutomatmulLayout> unconst(std::pair<Tensor, amm::LayoutPtr> p) {
    return {std::move(p.first), std::const_pointer_cast<prim::WeightLayout>(p.second)};
}

}  // namespace

std::pair<Tensor, AutomatmulLayout> automatmul_prepare_weight(
    tt::tt_metal::distributed::MeshDevice* device, const Tensor& host, tt::tt_metal::DataType dtype,
    const std::string& fidelity) {
    const auto& sh = host.logical_shape();
    return unconst(amm::prepare_weight(device, host.to_vector<float>(), sh[-2], sh[-1], dtype, fid_of(fidelity)));
}

std::pair<Tensor, AutomatmulLayout> automatmul_prepare_swiglu_weight(
    tt::tt_metal::distributed::MeshDevice* device, const Tensor& gate, const Tensor& up, tt::tt_metal::DataType dtype,
    const std::string& fidelity) {
    const auto& sh = gate.logical_shape();
    return unconst(amm::prepare_swiglu_weight(device, gate.to_vector<float>(), up.to_vector<float>(), sh[-2], sh[-1],
                                              dtype, fid_of(fidelity)));
}

std::pair<Tensor, AutomatmulLayout> automatmul_prepare_weight_dies(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& per_die, tt::tt_metal::DataType dtype,
    const std::string& fidelity, bool pairs, uint32_t n_half) {
    if (per_die.empty()) {  // USE2: user input
        throw std::invalid_argument("automatmul: prepare_weight_dies needs one weight per device, got none");
    }
    const auto& sh = per_die.at(0).logical_shape();
    return unconst(amm::prepare_weight_dies(mesh, hosts(per_die), sh[-2], sh[-1], dtype, fid_of(fidelity), pairs,
                                            n_half));
}

AutomatmulLayout automatmul_wrap_weight(const Tensor& weight, const std::string& fidelity, bool transposed, bool sparse) {
    return std::const_pointer_cast<prim::WeightLayout>(amm::wrap_weight(weight, fid_of(fidelity), transposed, sparse));
}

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
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    std::optional<uint32_t> in0_column_offset,
    bool untilize_out,
    const std::optional<Tensor>& a2) {
    return amm::matmul_io(a, w, layout, activation, dtype, memory_config, output_tensor, bias, transpose_a, plan,
                          kernel_dir, arg_tables, sub_device_id, in0_column_offset, untilize_out, std::nullopt, a2);
}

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
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    const std::optional<Tensor>& bias) {
    return amm::sparse_matmul(a, b, layout, sparsity, indices, nnz, is_input_a_sparse, is_input_b_sparse, dtype,
                              memory_config, output_tensor, kernel_dir, arg_tables, sub_device_id, bias);
}

Tensor automatmul_mlp_call(
    const Tensor& a,
    const Tensor& w_gu,
    const AutomatmulLayout& layout_gu,
    const Tensor& w_dn,
    const AutomatmulLayout& layout_dn,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<std::string>& plan,
    const std::string& kernel_dir,
    bool arg_tables) {
    return amm::mlp(a, w_gu, layout_gu, w_dn, layout_dn, memory_config, plan, kernel_dir, arg_tables);
}

AutomatmulCollectiveWeight automatmul_prepare_ag_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& per_die, tt::tt_metal::DataType dtype,
    const std::string& fidelity, uint32_t kbw, uint32_t ilv, std::optional<uint32_t> cluster_axis) {
    const auto& sh = per_die.at(0).logical_shape();
    return amm::prepare_ag_weight(mesh, hosts(per_die), sh[-2], sh[-1], dtype, fid_of(fidelity), kbw, ilv, cluster_axis);
}

AutomatmulCollectiveWeight automatmul_prepare_ag_swiglu_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& gates, const std::vector<Tensor>& ups,
    tt::tt_metal::DataType dtype, const std::string& fidelity, uint32_t kbw, uint32_t ilv,
    std::optional<uint32_t> cluster_axis) {
    const auto& sh = gates.at(0).logical_shape();
    return amm::prepare_ag_swiglu_weight(mesh, hosts(gates), hosts(ups), sh[-2], sh[-1], dtype, fid_of(fidelity), kbw,
                                         ilv, cluster_axis);
}

AutomatmulCollectiveWeight automatmul_prepare_rs_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<Tensor>& per_die, tt::tt_metal::DataType dtype,
    const std::string& fidelity, std::optional<uint32_t> cluster_axis) {
    const auto& sh = per_die.at(0).logical_shape();
    return amm::prepare_rs_weight(mesh, hosts(per_die), sh[-2], sh[-1], dtype, fid_of(fidelity), cluster_axis);
}

AutomatmulCollectiveWeight automatmul_wrap_ag_weight(
    const Tensor& w, const std::string& fidelity, uint32_t kbw, std::optional<uint32_t> cluster_axis, bool swiglu) {
    return amm::wrap_ag_weight(w, fid_of(fidelity), kbw, cluster_axis, swiglu);
}

AutomatmulCollectiveWeight automatmul_wrap_rs_weight(
    const Tensor& w, const std::string& fidelity, std::optional<uint32_t> cluster_axis) {
    return amm::wrap_rs_weight(w, fid_of(fidelity), cluster_axis);
}

namespace {
amm::CclOpts ccl_opts(
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& gather_buffer, const std::optional<Tensor>& w_tensor) {
    amm::CclOpts o;
    o.dtype = dtype;
    o.memory_config = memory_config;
    o.bias = bias;
    o.output = output_tensor;
    o.gather_buffer = gather_buffer;
    o.w_tensor = w_tensor;
    return o;
}
}  // namespace

Tensor automatmul_all_gather_matmul(
    const Tensor& x, const AutomatmulCollectiveWeight& w, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& gather_buffer, const std::optional<Tensor>& w_tensor,
    const std::optional<Tensor>& addcmul_a, const std::optional<Tensor>& addcmul_b, std::optional<float> scalar) {
    auto o = ccl_opts(dtype, memory_config, bias, output_tensor, gather_buffer, w_tensor);
    o.tern_a = addcmul_a;  // GCL5 (C9)
    o.tern_b = addcmul_b;
    o.tern_s = scalar.value_or(1.0f);
    return amm::all_gather_matmul(x, *w, activation, path, kernel_dir, o);
}

std::vector<Tensor> automatmul_all_gather_matmul_chunks(
    const Tensor& x, const AutomatmulCollectiveWeight& w, uint32_t chunks, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config, const std::optional<Tensor>& bias,
    const std::optional<Tensor>& gather_buffer, const std::optional<Tensor>& w_tensor,
    const std::optional<Tensor>& addcmul_a, const std::optional<Tensor>& addcmul_b, std::optional<float> scalar) {
    std::vector<Tensor> outs;
    auto o = ccl_opts(dtype, memory_config, bias, std::nullopt, gather_buffer, w_tensor);
    o.tern_a = addcmul_a;  // GCL5 (C9)
    o.tern_b = addcmul_b;
    o.tern_s = scalar.value_or(1.0f);
    o.chunks = chunks;
    o.chunk_outs = &outs;
    Tensor y = amm::all_gather_matmul(x, *w, activation, path, kernel_dir, o);
    if (outs.empty()) {  // (chunks 1)
        outs.push_back(y);
    }
    return outs;
}

Tensor automatmul_matmul_reduce_scatter(
    const Tensor& x, const AutomatmulCollectiveWeight& w, const std::optional<std::string>& path,
    const std::string& kernel_dir, const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& gather_buffer, const std::optional<Tensor>& w_tensor) {
    if (gather_buffer) {
        throw std::invalid_argument("automatmul: matmul_reduce_scatter takes no gather buffer");
    }
    return amm::matmul_reduce_scatter(
        x, *w, path, kernel_dir, ccl_opts(dtype, memory_config, bias, output_tensor, gather_buffer, w_tensor));
}

}  // namespace ttnn::operations::experimental
