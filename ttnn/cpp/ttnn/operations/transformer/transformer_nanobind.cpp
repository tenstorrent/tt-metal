// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "transformer_nanobind.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tt_stl/reflection.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "attention_softmax/attention_softmax_nanobind.hpp"
#include "concatenate_heads/concatenate_heads_nanobind.hpp"
#include "gated_delta_attn/gated_delta_attn_nanobind.hpp"
#include "chunk_gated_delta_rule/chunk_gated_delta_rule_nanobind.hpp"
#include "fused_recurrent_gated_delta_rule/fused_recurrent_gated_delta_rule_nanobind.hpp"
#include "sdpa/sdpa_nanobind.hpp"
#include "sdpa_config.hpp"
#include "sdpa_decode/sdpa_decode_nanobind.hpp"
#include "split_query_key_value_and_split_heads/split_query_key_value_and_split_heads_nanobind.hpp"

namespace ttnn::operations::transformer {

void py_module(nb::module_& mod) {
    nb::class_<SDPAProgramConfig>(mod, "SDPAProgramConfig")
        .def(
            nb::init<
                tt::tt_metal::CoreCoord,
                std::optional<tt::tt_metal::CoreRangeSet>,
                std::size_t,
                std::size_t,
                std::optional<bool>,
                uint32_t,
                uint32_t,
                std::optional<tt::tt_metal::MathFidelity>,
                bool,
                std::optional<uint32_t>,
                bool,
                std::optional<uint32_t>,
                std::optional<float>,
                bool,
                bool,
                bool,
                uint32_t,
                bool>(),
            nb::kw_only(),
            nb::arg("compute_with_storage_grid_size"),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("q_chunk_size").noconvert(),
            nb::arg("k_chunk_size").noconvert(),
            nb::arg("exp_approx_mode") = nb::none(),
            nb::arg("max_cores_per_head_batch") = 16,
            nb::arg("k_splits") = 1,
            nb::arg("matmul_math_fidelity") = nb::none(),
            nb::arg("segmented_accumulation") = false,
            nb::arg("min_blocked_pack_tiles") = nb::none(),
            nb::arg("streaming_fp32_dest") = false,
            nb::arg("ccl_row_sdpa_start_x") = nb::none(),
            nb::arg("score_bound") = nb::none(),
            nb::arg("interleave_pv") = false,
            nb::arg("stream_scores") = false,
            nb::arg("matmul_row_sums") = false,
            nb::arg("math_exp_tiles") = 0,
            nb::arg("accumulate_in_place") = false)
        .def_rw("compute_with_storage_grid_size", &SDPAProgramConfig::compute_with_storage_grid_size)
        .def_rw("sub_core_grids", &SDPAProgramConfig::sub_core_grids)
        .def_rw("q_chunk_size", &SDPAProgramConfig::q_chunk_size)
        .def_rw("k_chunk_size", &SDPAProgramConfig::k_chunk_size)
        .def_rw("exp_approx_mode", &SDPAProgramConfig::exp_approx_mode)
        .def_rw("max_cores_per_head_batch", &SDPAProgramConfig::max_cores_per_head_batch)
        .def_rw("k_splits", &SDPAProgramConfig::k_splits)
        .def_rw("matmul_math_fidelity", &SDPAProgramConfig::matmul_math_fidelity)
        .def_rw("segmented_accumulation", &SDPAProgramConfig::segmented_accumulation)
        .def_rw("min_blocked_pack_tiles", &SDPAProgramConfig::min_blocked_pack_tiles)
        .def_rw("streaming_fp32_dest", &SDPAProgramConfig::streaming_fp32_dest)
        .def_rw("ccl_row_sdpa_start_x", &SDPAProgramConfig::ccl_row_sdpa_start_x)
        .def_rw(
            "score_bound",
            &SDPAProgramConfig::score_bound,
            R"doc(
            Ring joint SDPA, non-causal, Blackhole only. A bound B on every attention score: |scale * q.k| <= B, with
            B <= 40. The softmax then skips the running row max. If a score exceeds B the results are wrong and no
            error is raised (the op cannot check it cheaply). Leave it unset (online softmax) without such a bound,
            e.g. without q/k norms.
            )doc")
        .def_rw(
            "interleave_pv",
            &SDPAProgramConfig::interleave_pv,
            R"doc(
            Ring joint SDPA with score_bound only: run each row group's softmax @ V inside the QK^T phase, one row
            group behind, so the exp overlaps those matmuls. Outputs are byte-identical; faster where the exp limits
            the QK^T phase (e.g. LoFi).
            )doc")
        .def_rw(
            "stream_scores",
            &SDPAProgramConfig::stream_scores,
            R"doc(
            Ring joint SDPA with interleave_pv only: keep a few row groups of the score block in L1 instead of the
            whole Q chunk, leaving room for larger Q / K chunks. Outputs are byte-identical.
            )doc")
        .def_rw(
            "matmul_row_sums",
            &SDPAProgramConfig::matmul_row_sums,
            R"doc(
            Ring joint SDPA with score_bound only: the softmax row sums come from a matmul of P with a column of ones
            (math thread) instead of packs of every exp tile (pack thread). Faster where the pack thread limits the
            op (e.g. LoFi); the sums round differently.
            )doc")
        .def_rw(
            "math_exp_tiles",
            &SDPAProgramConfig::math_exp_tiles,
            R"doc(
            Ring joint SDPA with score_bound only: the math thread runs the exp of this many tiles of each Q@K^T DEST
            block, the pack thread the rest (they take turns on the SFPU). Faster where the pack thread limits the op
            and the math thread has room (e.g. LoFi); 0 keeps every exp on the pack thread. Outputs are
            byte-identical.
            )doc")
        .def_rw(
            "accumulate_in_place",
            &SDPAProgramConfig::accumulate_in_place,
            R"doc(
            Ring joint SDPA with score_bound only (single Q chunk per core): each K chunk's softmax @ V and row sums
            are L1-accumulated straight onto the running output and sums, without a separate pass adding the previous
            chunk's state.
            )doc")
        .def("__repr__", [](const SDPAProgramConfig& config) {
            return fmt::format(
                "SDPAProgramConfig(compute_with_storage_grid_size={}, sub_core_grids={}, q_chunk_size={}, "
                "k_chunk_size={}, exp_approx_mode={}, max_cores_per_head_batch={}, k_splits={}, "
                "matmul_math_fidelity={}, segmented_accumulation={}, min_blocked_pack_tiles={}, "
                "streaming_fp32_dest={}, ccl_row_sdpa_start_x={}, score_bound={}, interleave_pv={}, "
                "stream_scores={}, matmul_row_sums={}, math_exp_tiles={}, accumulate_in_place={})",
                config.compute_with_storage_grid_size,
                config.sub_core_grids,
                config.q_chunk_size,
                config.k_chunk_size,
                config.exp_approx_mode,
                config.max_cores_per_head_batch,
                config.k_splits,
                config.matmul_math_fidelity,
                config.segmented_accumulation,
                config.min_blocked_pack_tiles,
                config.streaming_fp32_dest,
                config.ccl_row_sdpa_start_x,
                config.score_bound,
                config.interleave_pv,
                config.stream_scores,
                config.matmul_row_sums,
                config.math_exp_tiles,
                config.accumulate_in_place);
        });

    nb::class_<PagedCacheGeometryOverride>(mod, "PagedCacheGeometryOverride")
        .def(nb::init<>())
        .def(nb::init<uint32_t, uint32_t>(), nb::kw_only(), nb::arg("block_size") = 0, nb::arg("num_kv_heads") = 0)
        .def_rw("block_size", &PagedCacheGeometryOverride::block_size)
        .def_rw("num_kv_heads", &PagedCacheGeometryOverride::num_kv_heads)
        .def("active", &PagedCacheGeometryOverride::active)
        .def("__repr__", [](const PagedCacheGeometryOverride& geo) {
            return fmt::format(
                "PagedCacheGeometryOverride(block_size={}, num_kv_heads={})", geo.block_size, geo.num_kv_heads);
        });

    bind_attention_softmax(mod);
    bind_concatenate_heads(mod);
    bind_split_query_key_value_and_split_heads(mod);

    bind_sdpa(mod);
    bind_sdpa_decode(mod);
    bind_gated_delta_attn_seq(mod);
    bind_chunk_gated_delta_rule(mod);
    bind_fused_recurrent_gated_delta_rule(mod);
}

}  // namespace ttnn::operations::transformer
