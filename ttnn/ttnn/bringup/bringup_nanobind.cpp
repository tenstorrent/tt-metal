// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Python bindings of the derived bring-up ops (INDEX.md): ttnn._ttnn.operations.bringup, re-exported as
// ttnn.bringup. fork_op.py adds one declaration and one call per fork between the markers.

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace nb = nanobind;

// BEGIN FORKED OPS (fork_op.py)
namespace ttnn::operations::bringup::moe_block {
void bind_moe_block(nb::module_& mod);
}
namespace ttnn::operations::bringup::slice_write {
void bind_slice_write(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_nlp_create_qkv_heads(nb::module_& mod);
}
namespace ttnn::operations::bringup::topk_large_indices::detail {
void bind_topk_large_indices(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_rotary_embedding_indexed(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_update_padded_kv_cache(nb::module_& mod);
}
namespace ttnn::operations::bringup::prepare_chunk_recurrence::detail {
void bind_prepare_chunk_recurrence(nb::module_& mod);
}
namespace ttnn::operations::bringup::moe_ag::detail {
void bind_moe_ag(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_flat_routed_expert(nb::module_& mod);
}
namespace ttnn::operations::bringup::indexer_score::detail {
void bind_indexer_score(nb::module_& mod);
}
namespace ttnn::operations::bringup {
void bind_sdpa(nb::module_& mod);
}
namespace ttnn::operations::bringup::offset_cumsum::detail {
void bind_experimental_offset_cumsum_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_combine(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_dispatch(nb::module_& mod);
}
namespace ttnn::operations::bringup::detail {
void bind_unified_routed_expert_ffn(nb::module_& mod);
}
namespace ttnn::operations::bringup::rms_norm_ttnn::detail {
void bind_rms_norm_ttnn(nb::module_& mod);
}
namespace ttnn::operations::bringup::mhc_post_ttnn::detail {
void bind_mhc_post_ttnn(nb::module_& mod);
}
namespace ttnn::operations::bringup::mhc_pre_ttnn::detail {
void bind_mhc_pre_ttnn(nb::module_& mod);
}
namespace ttnn::operations::bringup::nlp_concat_heads::detail {
void bind_nlp_concat_heads(nb::module_& mod);
}
namespace ttnn::operations::bringup::embedding {
void bind_embedding(nb::module_& mod);
}
// END FORKED OPS (fork_op.py)
// New ops (not made by fork_op.py)
namespace ttnn::operations::bringup::prepared_program::detail {
void bind_prepared_program(nb::module_& mod);
}
namespace ttnn::operations::bringup::moe_block_main {
void bind_moe_block(nb::module_& bringup);
}

namespace ttnn::bringup {

namespace tensor_view_detail {

using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::TensorMemoryLayout;

// A tensor of (shape, dtype, layout) over base's DRAM bytes from its start, not owning them (moe_block_resources.cpp
// view_at, with base's topology): base's allocation stays base's. The view is a prefix of base: same interleaved DRAM
// pages (TILE: same dtype and tile; ROW_MAJOR: same row bytes), at most base's bytes.
Tensor tensor_view(const Tensor& base, const ttnn::Shape& shape, DataType dtype, Layout layout) {
    TT_FATAL(
        base.storage_type() == ttnn::StorageType::DEVICE && base.is_allocated() && base.device() != nullptr,
        "tensor_view: base must be an allocated device tensor");
    const auto& base_spec = base.tensor_spec();
    const auto& base_memory = base.memory_config();
    TT_FATAL(
        base_memory.memory_layout() == TensorMemoryLayout::INTERLEAVED && base_memory.buffer_type() == BufferType::DRAM,
        "tensor_view: base must be interleaved DRAM (got {} in {})",
        base_memory.memory_layout(),
        base_memory.buffer_type());
    TT_FATAL(layout == base.layout(), "tensor_view: the view's layout {} is not base's {}", layout, base.layout());
    if (layout == Layout::TILE) {
        TT_FATAL(
            dtype == base.dtype(), "tensor_view: a TILE view takes base's dtype ({}), got {}", base.dtype(), dtype);
    }
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout, base_spec.tile()), base_memory));
    const auto& base_buffer = base.mesh_buffer();
    const uint64_t page_size = spec.compute_page_size_bytes();
    TT_FATAL(
        page_size == base_buffer.page_size(),
        "tensor_view: the view's page is {} B, base's {} B ({}: {})",
        page_size,
        base_buffer.page_size(),
        layout == Layout::TILE ? "TILE pages: base's dtype and tile" : "ROW_MAJOR pages: base's row width in bytes",
        layout == Layout::TILE ? "same tile and dtype expected" : "same row bytes expected");
    const uint64_t bytes = spec.compute_packed_buffer_size_bytes();
    TT_FATAL(
        bytes <= base_buffer.device_local_size(),
        "tensor_view: the view takes {} B a device, base holds {} B (shape {})",
        bytes,
        base_buffer.device_local_size(),
        shape);
    auto& mesh = *base.device();
    const auto address = base_buffer.address();
    const tt::tt_metal::distributed::DeviceLocalBufferConfig local{
        .page_size = page_size,
        .buffer_type = base_memory.buffer_type(),
        .sharding_args = spec.compute_buffer_sharding_args(),
    };
    const tt::tt_metal::distributed::ReplicatedBufferConfig replicated{.size = bytes};
    // (created at an address: the mesh buffer does not own the memory and never frees it)
    auto buffer = tt::tt_metal::distributed::MeshBuffer::create(replicated, local, &mesh, address);
    TT_FATAL(buffer->address() == address, "tensor_view: the view is not at base's address");
    return Tensor(
        tt::tt_metal::mesh_tensor_from_buffer_with_topology(std::move(*buffer), spec, base.tensor_topology()));
}

void bind_tensor_view(nb::module_& mod) {
    const char* doc = R"doc(
        tensor_view(base, shape, dtype, layout) -> Tensor: a tensor of shape / dtype / layout over the first bytes of
        base's DRAM buffer (a prefix alias: e.g. a 3072-row buffer over the 5120-row one), not owning them.

        base: an allocated interleaved DRAM device tensor. TILE: the view takes base's dtype and tile; ROW_MAJOR: its
        rows the same bytes as base's (the same page size). The view's bytes a device: at most base's. The view keeps
        base's tensor topology. Writes through the view land in base and the other way round.

        The view does not own the memory: base must stay allocated while the view is used. The returned tensor holds a
        reference to the base Python object (keep_alive), but ttnn.deallocate(base) or base's deallocation still frees
        the memory under the view.)doc";
    mod.def(
        "tensor_view",
        [](const Tensor& base, const std::vector<uint32_t>& shape, DataType dtype, Layout layout) {
            return tensor_view(base, ttnn::Shape(shape), dtype, layout);
        },
        nb::arg("base"),
        nb::arg("shape"),
        nb::arg("dtype"),
        nb::arg("layout"),
        nb::keep_alive<0, 1>(),
        doc);
    mod.def(
        "tensor_view",
        [](const Tensor& base, const ttnn::Shape& shape, DataType dtype, Layout layout) {
            return tensor_view(base, shape, dtype, layout);
        },
        nb::arg("base"),
        nb::arg("shape"),
        nb::arg("dtype"),
        nb::arg("layout"),
        nb::keep_alive<0, 1>(),
        doc);
}

}  // namespace tensor_view_detail

void py_module(nb::module_& mod) {
    tensor_view_detail::bind_tensor_view(mod);
    // BEGIN FORKED OPS (fork_op.py)
    ::ttnn::operations::bringup::moe_block::bind_moe_block(mod);
    ::ttnn::operations::bringup::slice_write::bind_slice_write(mod);
    ::ttnn::operations::bringup::detail::bind_nlp_create_qkv_heads(mod);
    ::ttnn::operations::bringup::detail::bind_rotary_embedding_indexed(mod);
    ::ttnn::operations::bringup::topk_large_indices::detail::bind_topk_large_indices(mod);
    ::ttnn::operations::bringup::detail::bind_update_padded_kv_cache(mod);
    ::ttnn::operations::bringup::prepare_chunk_recurrence::detail::bind_prepare_chunk_recurrence(mod);
    ::ttnn::operations::bringup::moe_ag::detail::bind_moe_ag(mod);
    ::ttnn::operations::bringup::detail::bind_flat_routed_expert(mod);
    ::ttnn::operations::bringup::indexer_score::detail::bind_indexer_score(mod);
    ::ttnn::operations::bringup::bind_sdpa(mod);
    ::ttnn::operations::bringup::offset_cumsum::detail::bind_experimental_offset_cumsum_operation(mod);
    ::ttnn::operations::bringup::detail::bind_combine(mod);
    ::ttnn::operations::bringup::detail::bind_dispatch(mod);
    ::ttnn::operations::bringup::detail::bind_unified_routed_expert_ffn(mod);
    ::ttnn::operations::bringup::rms_norm_ttnn::detail::bind_rms_norm_ttnn(mod);
    ::ttnn::operations::bringup::mhc_post_ttnn::detail::bind_mhc_post_ttnn(mod);
    ::ttnn::operations::bringup::mhc_pre_ttnn::detail::bind_mhc_pre_ttnn(mod);
    ::ttnn::operations::bringup::nlp_concat_heads::detail::bind_nlp_concat_heads(mod);
    ::ttnn::operations::bringup::embedding::bind_embedding(mod);
    // END FORKED OPS (fork_op.py)
    ::ttnn::operations::bringup::prepared_program::detail::bind_prepared_program(mod);
    // ttnn.bringup.moe_block_main: Marko Staletovic's C++ MoE block ops (moe_block_main_ttnn/, a submodule)
    ::ttnn::operations::bringup::moe_block_main::bind_moe_block(mod);
}

}  // namespace ttnn::bringup
