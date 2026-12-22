// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_device_operation.hpp"

#include <bit>
#include <fmt/format.h>
#include <stdexcept>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/host_api.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::prim {

namespace {

constexpr uint32_t kSupportedQHeads = 16;
constexpr uint32_t kSupportedKvHeads = 2;
constexpr uint32_t kSupportedHeadDim = 192;
constexpr uint32_t kSupportedVHeadDim = 128;
constexpr uint32_t kSupportedWindow = 128;
constexpr uint32_t kSupportedSp = 2;

bool is_dram_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return mc.buffer_type() == tt::tt_metal::BufferType::DRAM &&
           mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

}  // namespace

void check_swa_halo_attention_support_and_contract(
    const SwaHaloAttentionParams& a, const SwaHaloAttentionInputs& t) {
    // 1. Registry support gate (UnsupportedAxisValue -> NotImplementedError subclass)
    if (t.q.dtype() != tt::tt_metal::DataType::BFLOAT16) {
        throw UnsupportedAxisValue(
            fmt::format("swa_halo_attention: dtype={} not in SUPPORTED [BFLOAT16]", t.q.dtype()));
    }
    if (t.key_ring.dtype() != tt::tt_metal::DataType::BFLOAT8_B) {
        throw UnsupportedAxisValue(
            fmt::format("swa_halo_attention: ring_dtype={} not in SUPPORTED [BFLOAT8_B]", t.key_ring.dtype()));
    }
    if (!a.compute_kernel_config.fp32_dest_acc_en) {
        throw UnsupportedAxisValue("swa_halo_attention: fp32_dest_acc_en=False not in SUPPORTED [True]");
    }
    if (t.kv.dtype() != t.q.dtype() || t.value_ring.dtype() != t.key_ring.dtype()) {
        throw UnsupportedAxisValue("swa_halo_attention: kv must match q's dtype and value_ring key_ring's");
    }

    // 2. Shape / placement / mesh contract (std::invalid_argument -> ValueError)
    if (a.num_kv_heads < 1 || a.num_q_heads % a.num_kv_heads != 0) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: num_q_heads={} is not a multiple of num_kv_heads={}", a.num_q_heads, a.num_kv_heads));
    }
    const auto& qs = t.q.logical_shape();
    const auto& kvs = t.kv.logical_shape();
    const auto& krs = t.key_ring.logical_shape();
    const auto& vrs = t.value_ring.logical_shape();
    const auto& ss = t.sink.logical_shape();
    if (qs.rank() != 4 || qs[0] != 1 || qs[1] != a.num_q_heads || qs[3] != a.head_dim) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: q must be [1, {}, R, {}], got {}", a.num_q_heads, a.head_dim, qs));
    }
    const uint32_t rows = qs[2];
    if (kvs.rank() != 4 || kvs[0] != 1 || kvs[1] != a.num_kv_heads || kvs[2] != rows ||
        kvs[3] != a.head_dim + a.v_head_dim) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: kv must be [1, {}, {}, {}], got {}",
            a.num_kv_heads, rows, a.head_dim + a.v_head_dim, kvs));
    }
    if (krs.rank() != 4 || krs[1] != a.num_kv_heads || krs[2] != a.window || krs[3] != a.head_dim) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: key_ring must be [slots, {}, {}, {}], got {}",
            a.num_kv_heads, a.window, a.head_dim, krs));
    }
    if (vrs.rank() != 4 || vrs[0] != krs[0] || vrs[1] != a.num_kv_heads || vrs[2] != a.window ||
        vrs[3] != a.v_head_dim) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: value_ring must be [{}, {}, {}, {}], got {}",
            krs[0], a.num_kv_heads, a.window, a.v_head_dim, vrs));
    }
    if (ss.rank() != 4 || ss[0] != 1 || ss[1] != a.num_q_heads || ss[2] != 1 || ss[3] != 1) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: sink must be [1, {}, 1, 1], got {}", a.num_q_heads, ss));
    }
    auto check_scalar = [](const char* nm, const Tensor& sc) {
        const auto& s = sc.logical_shape();
        if (s.rank() != 4 || s[0] != 1 || s[1] != 1 || s[2] != 1 || s[3] != 1 ||
            sc.dtype() != tt::tt_metal::DataType::UINT32) {
            throw std::invalid_argument(fmt::format(
                "swa_halo_attention: {} must be a [1, 1, 1, 1] uint32 device scalar, got {} {}", nm, s, sc.dtype()));
        }
    };
    check_scalar("slot", t.slot);
    check_scalar("start", t.start);
    check_scalar("end", t.end);

    auto* mesh_device = t.q.device();
    if (mesh_device == nullptr) {
        throw std::invalid_argument("swa_halo_attention: q must be on a mesh device");
    }
    const auto mesh_shape = mesh_device->shape();
    if (a.cluster_axis >= mesh_shape.dims()) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: cluster_axis={} is not an axis of mesh {}", a.cluster_axis, mesh_shape));
    }
    const uint32_t sp = mesh_shape[a.cluster_axis];
    if (sp != kSupportedSp) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: mesh axis {} must be {} chips long, got {}", a.cluster_axis, kSupportedSp, sp));
    }
    if (rows * sp != a.chunk) {
        throw std::invalid_argument(fmt::format(
            "swa_halo_attention: R * SP = {} * {} != chunk={}", rows, sp, a.chunk));
    }
    if (a.num_links < 1) {
        throw std::invalid_argument(fmt::format("swa_halo_attention: num_links must be >= 1, got {}", a.num_links));
    }
    auto check_dram_tile = [](const char* nm, const Tensor& x, bool interleaved) {
        if (x.layout() != tt::tt_metal::Layout::TILE ||
            (interleaved ? !is_dram_interleaved(x)
                         : x.memory_config().buffer_type() != tt::tt_metal::BufferType::DRAM)) {
            throw std::invalid_argument(fmt::format(
                "swa_halo_attention: {} must be TILE in DRAM{}", nm, interleaved ? " interleaved" : ""));
        }
    };
    check_dram_tile("q", t.q, true);
    check_dram_tile("kv", t.kv, true);
    check_dram_tile("sink", t.sink, true);
    check_dram_tile("key_ring", t.key_ring, false);
    check_dram_tile("value_ring", t.value_ring, false);
    if (t.sink.dtype() != tt::tt_metal::DataType::FLOAT32) {
        throw std::invalid_argument(fmt::format("swa_halo_attention: sink must be float32, got {}", t.sink.dtype()));
    }
    if (a.num_q_heads != kSupportedQHeads || a.num_kv_heads != kSupportedKvHeads ||
        a.head_dim != kSupportedHeadDim || a.v_head_dim != kSupportedVHeadDim || a.window != kSupportedWindow ||
        (rows % 32 != 0)) {
        throw UnsupportedAxisValue(fmt::format(
            "swa_halo_attention: kernels are built for q_heads={}, kv_heads={}, head_dim={}, v_head_dim={}, window={}",
            kSupportedQHeads, kSupportedKvHeads, kSupportedHeadDim, kSupportedVHeadDim, kSupportedWindow));
    }
}

SwaHaloAttentionDeviceOperation::program_factory_t SwaHaloAttentionDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return SwaHaloAttentionProgramFactory{};
}

void SwaHaloAttentionDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& a, const tensor_args_t& t) {
    check_swa_halo_attention_support_and_contract(a, t);
}

void SwaHaloAttentionDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t&, const tensor_args_t& t) {
    // Cheap hit check: key pins every shape/dtype/memory_config/param; only confirm preallocated output if provided.
    if (t.output_tensor.has_value()) {
        TT_FATAL(t.output_tensor->device() == t.q.device(), "swa_halo_attention: output_tensor must be on q's device");
    }
}

ttsl::hash::hash_t SwaHaloAttentionDeviceOperation::compute_program_hash(
    const operation_attributes_t& a, const tensor_args_t& t) {
    // Lightweight integer-only cache key: pins all structural parameters, shapes, dtypes, layouts, and buffer types
    // without reflecting full MemoryConfig structs on every cache hit.
    const uint32_t scale_bits = std::bit_cast<uint32_t>(a.scale);
    const auto mc_bits = [](const Tensor& x) -> uint32_t {
        const auto& mc = x.memory_config();
        return (static_cast<uint32_t>(x.dtype()) & 0xFFu) | ((static_cast<uint32_t>(x.layout()) & 0xFu) << 8) |
               ((static_cast<uint32_t>(mc.buffer_type()) & 0xFu) << 12) |
               ((static_cast<uint32_t>(mc.memory_layout()) & 0xFu) << 16) |
               (static_cast<uint32_t>(mc.is_sharded()) << 20);
    };
    return ttsl::hash::hash_objects_with_default_seed(
        a.num_q_heads,
        a.num_kv_heads,
        a.head_dim,
        a.v_head_dim,
        scale_bits,
        a.window,
        a.chunk,
        a.cluster_axis,
        a.num_links,
        a.compute_kernel_config.math_fidelity,
        a.compute_kernel_config.fp32_dest_acc_en,
        a.compute_kernel_config.math_approx_mode,
        t.q.logical_shape()[2],
        t.key_ring.logical_shape()[0],
        mc_bits(t.q),
        mc_bits(t.kv),
        mc_bits(t.key_ring),
        mc_bits(t.value_ring),
        mc_bits(t.sink),
        mc_bits(t.slot),
        mc_bits(t.start),
        mc_bits(t.end));
}

SwaHaloAttentionDeviceOperation::spec_return_value_t SwaHaloAttentionDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const uint32_t rows = t.q.logical_shape()[2];
    const tt::tt_metal::Shape out_shape({1, 1, rows, a.num_q_heads * a.v_head_dim});
    return tt::tt_metal::TensorSpec(
        out_shape,
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            tt::tt_metal::MemoryConfig(
                tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM)));
}

SwaHaloAttentionDeviceOperation::tensor_return_value_t SwaHaloAttentionDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    if (t.output_tensor.has_value()) {
        return *t.output_tensor;
    }
    return ttnn::create_device_tensor(compute_output_specs(a, t), t.q.device());
}

Tensor swa_halo_attention_prim(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& tensors) {
    return ttnn::device_operation::launch<SwaHaloAttentionDeviceOperation>(attrs, tensors);
}

}  // namespace ttnn::experimental::prim
