// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Python bindings of deepseek_v41_flash_d_p's forks: the nanobind submodule ttnn._ttnn.operations.bringup.ds41
// (bringup_nanobind.cpp makes it), attached as ttnn.bringup.ds41. fork_op.py adds one declaration and one call per fork
// between the markers.

#include <cstdint>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/events.hpp"

namespace nb = nanobind;

// BEGIN FORKED OPS (fork_op.py)
namespace ttnn::operations::bringup::ds41::high_bw_all_gather::detail {
void bind_experimental_high_bw_all_gather_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::bfp_pack {
void bind_bfp_pack_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::moe_block {
void bind_moe_block(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::indexer_score::detail {
void bind_indexer_score(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41 {
void bind_sdpa(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::mhc_post_ttnn::detail {
void bind_mhc_post_ttnn(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::mhc_pre_ttnn::detail {
void bind_mhc_pre_ttnn(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::rms_norm_ttnn::detail {
void bind_rms_norm_ttnn(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::fabric_reduce_scatter {
void bind_fabric_reduce_scatter_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::grouped_matmul {
void bind_grouped_matmul_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::ckv_bfp4_rows {
void bind_ckv_bfp4_rows_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::block_max_bf16 {
void bind_block_max_bf16_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::block_keys {
void bind_block_keys_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::block_gather {
void bind_block_gather_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::unpack_fp8_rows {
void bind_unpack_fp8_rows_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::pack_fp8_rows {
void bind_pack_fp8_rows_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::pair_pool {
void bind_pair_pool_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::gather_engine {
void bind_gather_engine(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::layer_send {
void bind_layer_send_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::chunk_program {
void bind_chunk_program_operation(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::detail {
void bind_rotary_embedding_indexed(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::embedding {
void bind_embedding(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::detail {
void bind_update_padded_kv_cache(nb::module_& mod);
}
namespace ttnn::operations::bringup::ds41::topk_large_indices::detail {
void bind_topk_large_indices(nb::module_& mod);
}
// END FORKED OPS (fork_op.py)

namespace ttnn::bringup::ds41 {

namespace {

// ttnn.bringup.ds41.get_neighbor_eth_directions (DS.4: was a binding in ttnn-nanobind/fabric.cpp that main does not
// have; tt/mesh_plan.py reads it to find a chip pair's direct links).
void bind_fabric_helpers(nb::module_& mod) {
    mod.def(
        "get_neighbor_eth_directions",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device,
           const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const tt::tt_fabric::FabricNodeId& dst_fabric_node_id) -> std::vector<int> {
            std::vector<int> out;
            for (auto dir :
                 tt::tt_fabric::get_neighbor_eth_directions(mesh_device, src_fabric_node_id, dst_fabric_node_id)) {
                out.push_back(static_cast<int>(dir));
            }
            return out;
        },
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_fabric_node_id"),
        R"(
            The ethernet directions of the direct links from src to dst, resolved in the mesh device's context (EAST=0,
            WEST=1, NORTH=2, SOUTH=3, Z=4); empty when the two chips are not direct neighbours (a packet would need
            more than one hop).
        )");
}

// event_synchronize behind a plain C signature, for native code that waits on a mesh event off the Python thread (no
// GIL): the caller passes the MeshEvent address from ``mesh_event_wait_handle``. Returns 0 when the event completed,
// 1 when the wait raised (the completion-queue reader failed).
int mesh_event_synchronize_c(const void* event) noexcept {
    try {
        ::ttnn::events::event_synchronize(*static_cast<const ::ttnn::MeshEvent*>(event));
        return 0;
    } catch (...) {
        return 1;
    }
}

// ttnn.bringup.ds41.mesh_event_wait_handle (MT.1: was a binding in ttnn-nanobind/events.cpp that main does not have;
// tt/ids_read.py hands it to the engram chain thread, tt/csrc/engram_host.cpp chain_start).
void bind_event_helpers(nb::module_& mod) {
    mod.def(
        "mesh_event_wait_handle",
        [](const ::ttnn::MeshEvent& event) {
            return std::make_pair(
                reinterpret_cast<uintptr_t>(&mesh_event_synchronize_c), reinterpret_cast<uintptr_t>(&event));
        },
        nb::arg("mesh_event"),
        R"doc(
            A GIL-free wait on a mesh event for native code: (address of ``int fn(const void* event)``, address of
            this event). ``fn(event)`` blocks like ``event_synchronize`` (a host poll, no device command) and returns
            0 when the event completed, 1 when the wait raised. The event object must outlive every call.

            Args:
                mesh_event (MeshEvent): The mesh event to wait on.

            Returns:
                Tuple[int, int]: (function address, event address).
        )doc");
}

}  // namespace

void py_module(nb::module_& mod) {
    bind_fabric_helpers(mod);
    bind_event_helpers(mod);
    // BEGIN FORKED OPS (fork_op.py)
    ::ttnn::operations::bringup::ds41::high_bw_all_gather::detail::bind_experimental_high_bw_all_gather_operation(mod);
    ::ttnn::operations::bringup::ds41::bfp_pack::bind_bfp_pack_operation(mod);
    ::ttnn::operations::bringup::ds41::moe_block::bind_moe_block(mod);
    ::ttnn::operations::bringup::ds41::indexer_score::detail::bind_indexer_score(mod);
    ::ttnn::operations::bringup::ds41::bind_sdpa(mod);
    ::ttnn::operations::bringup::ds41::mhc_post_ttnn::detail::bind_mhc_post_ttnn(mod);
    ::ttnn::operations::bringup::ds41::mhc_pre_ttnn::detail::bind_mhc_pre_ttnn(mod);
    ::ttnn::operations::bringup::ds41::rms_norm_ttnn::detail::bind_rms_norm_ttnn(mod);
    ::ttnn::operations::bringup::ds41::fabric_reduce_scatter::bind_fabric_reduce_scatter_operation(mod);
    ::ttnn::operations::bringup::ds41::grouped_matmul::bind_grouped_matmul_operation(mod);
    ::ttnn::operations::bringup::ds41::ckv_bfp4_rows::bind_ckv_bfp4_rows_operation(mod);
    ::ttnn::operations::bringup::ds41::block_max_bf16::bind_block_max_bf16_operation(mod);
    ::ttnn::operations::bringup::ds41::block_keys::bind_block_keys_operation(mod);
    ::ttnn::operations::bringup::ds41::block_gather::bind_block_gather_operation(mod);
    ::ttnn::operations::bringup::ds41::unpack_fp8_rows::bind_unpack_fp8_rows_operation(mod);
    ::ttnn::operations::bringup::ds41::pack_fp8_rows::bind_pack_fp8_rows_operation(mod);
    ::ttnn::operations::bringup::ds41::pair_pool::bind_pair_pool_operation(mod);
    ::ttnn::operations::bringup::ds41::gather_engine::bind_gather_engine(mod);
    ::ttnn::operations::bringup::ds41::layer_send::bind_layer_send_operation(mod);
    ::ttnn::operations::bringup::ds41::chunk_program::bind_chunk_program_operation(mod);
    ::ttnn::operations::bringup::ds41::detail::bind_rotary_embedding_indexed(mod);
    ::ttnn::operations::bringup::ds41::embedding::bind_embedding(mod);
    ::ttnn::operations::bringup::ds41::detail::bind_update_padded_kv_cache(mod);
    ::ttnn::operations::bringup::ds41::topk_large_indices::detail::bind_topk_large_indices(mod);
    // END FORKED OPS (fork_op.py)
}

}  // namespace ttnn::bringup::ds41
