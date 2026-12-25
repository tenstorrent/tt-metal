// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flash_cache_nanobind.hpp"
#include "flash_cache.hpp"
#include <nanobind/stl/optional.h>
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_flash_cache(nb::module_& mod) {
    ttnn::bind_function<"pack_flash_bfp4_rows", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Pack interleaved row-major BF16 [1,1,n,512] in DRAM to UINT8 [1,1,n,320]. Each group of 16 shares a "
        "biased exponent. The 32 exponents repeat, followed by 256 low-nibble-first sign-magnitude bytes. "
        "Use finite groups with floor(log2(max(abs(x)))) in [-121, 106] or all zeros. "
        "Rounds to nearest even and clips magnitudes at 7.",
        &pack_flash_bfp4_rows,
        nb::arg("values").noconvert());
    ttnn::bind_function<"prepare_flash_input", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Restore rotated input groups and update history, local IDs, positions, prefix, compute record and expert span "
        "in place. Retain complete 32-token pages and compute through the last complete 64-token block.",
        &prepare_flash_input,
        nb::arg("groups").noconvert(),
        nb::arg("record").noconvert(),
        nb::arg("history").noconvert(),
        nb::arg("tokens").noconvert(),
        nb::arg("positions").noconvert(),
        nb::arg("preceding").noconvert(),
        nb::arg("compute_record").noconvert(),
        nb::arg("committed").noconvert(),
        nb::arg("expert_span").noconvert());
    ttnn::bind_function<"update_flash_window", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Update the selected 5248-row BF16 ring. Return local causal indices if supplied, otherwise the ring.",
        &update_flash_window,
        nb::arg("record").noconvert(),
        nb::arg("values").noconvert(),
        nb::arg("ring").noconvert(),
        nb::arg("indices").noconvert() = nb::none());
    ttnn::bind_function<"plan_flash_window", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Build per-chip requests for window attention, publication, and slot retention.",
        &plan_flash_window,
        nb::arg("record").noconvert(),
        nb::arg("ids").noconvert(),
        nb::arg("slot").noconvert());
    ttnn::bind_function<"stage_flash_window", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Stage the current local rotary projection into the active slot.",
        &stage_flash_window,
        nb::arg("record").noconvert(),
        nb::arg("values").noconvert(),
        nb::arg("shard").noconvert());
    ttnn::bind_function<"land_flash_window", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Land selected rows for local attention and snapshot publication, and commit owned rows.",
        &land_flash_window,
        nb::arg("record").noconvert(),
        nb::arg("compact").noconvert(),
        nb::arg("offsets").noconvert(),
        nb::arg("shard").noconvert(),
        nb::arg("ring").noconvert(),
        nb::arg("indices").noconvert() = nb::none());
    ttnn::bind_function<"stage_flash_history", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Commit 2560 BF16 index or KV rows, or 320-byte packed KV rows, by stripe and stage the slot prefix. "
        "Capacity counts logical pairs. Prefix supplies the all-gather prefix or, with rank_bound, the positive top-k "
        "search length.",
        &stage_flash_history,
        nb::arg("record").noconvert(),
        nb::arg("values").noconvert(),
        nb::arg("storage").noconvert(),
        nb::arg("shard").noconvert(),
        nb::arg("prefix").noconvert(),
        nb::arg("capacity"),
        nb::kw_only(),
        nb::arg("rank_bound") = false);
    ttnn::bind_function<"stage_flash_index_keys", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Decode served E4M3 key rows and their FP32 scales into striped persistent and active BFP8_B tiles. "
        "The device record selects the slot and live interval on every replay.",
        &stage_flash_index_keys,
        nb::arg("record").noconvert(),
        nb::arg("values").noconvert(),
        nb::arg("scales").noconvert(),
        nb::arg("storage").noconvert(),
        nb::arg("shard").noconvert(),
        nb::arg("rank_length").noconvert(),
        nb::arg("capacity"));
    ttnn::bind_function<"compose_flash_indices", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Compose the window and 512 pairs from 512, 1024 or 2048 ranked indices returned by topk_large_indices over "
        "finite "
        "scores. native_ties=True retains the native 512 winners on cutoff ties. With striped=True, translate absolute "
        "winners to chip-major KV addresses at the score width. "
        "An unstriped 512-column output instead receives just the absolute pair IDs for sparse_kv_plan. "
        "Before dispatch or replay, validate the device record [slot, start, end] against score capacity and "
        "the allocated window count slots (0 <= slot < slots). The slot is used directly as an offset.",
        &compose_flash_indices,
        nb::arg("record").noconvert(),
        nb::arg("scores").noconvert(),
        nb::arg("ranked").noconvert(),
        nb::arg("indices").noconvert(),
        nb::arg("slots"),
        nb::arg("striped") = false,
        nb::arg("native_ties") = false);
    ttnn::bind_function<"attach_flash_window", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Prepend the current slot's local window to sparse_kv_plan compact IDs, retaining masked entries. "
        "Validate the slot against slots and supply the matching plan for this record before launch or replay.",
        &attach_flash_window,
        nb::arg("record").noconvert(),
        nb::arg("compact").noconvert(),
        nb::arg("indices").noconvert(),
        nb::arg("slots"));
    ttnn::bind_function<"publish_flash_cache", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Write decoder snapshots or striped KV and FP8 index records to caller-owned pages. "
        "Use the current compute chunk for both KV and keys.",
        &publish_flash_cache,
        nb::arg("record").noconvert(),
        nb::arg("values").noconvert(),
        nb::arg("pages").noconvert(),
        nb::arg("capacity"),
        nb::arg("layer"),
        nb::arg("snapshot"),
        nb::arg("scales") = nb::none());
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
