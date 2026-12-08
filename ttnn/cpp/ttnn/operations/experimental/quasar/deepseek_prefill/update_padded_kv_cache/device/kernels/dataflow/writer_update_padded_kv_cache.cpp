// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/cache_dataflow_helpers.hpp"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/pack_scaled_fp8_kv_cache/shared_with_host/packed_kv_layout.hpp"

namespace packed = ttnn::operations::experimental::quasar::deepseek_prefill::pack_scaled_fp8_kv_cache;

namespace {

// A global prefix maps to a staircase of local offsets in block-cyclic cache storage.
inline uint32_t local_cache_offset(uint32_t prefix, uint32_t coordinate, uint32_t factor, uint32_t chunk) {
    const uint32_t slab = prefix / (factor * chunk);
    const uint32_t boundary = (prefix / chunk) % factor;
    const uint32_t offset = prefix % chunk;
    return slab * chunk + (coordinate < boundary ? chunk : (coordinate == boundary ? offset : 0));
}

}  // namespace

// DFB -> cache writer for the per-chip-offset kv-cache update op.
//
// The per-request `slot_idx` and `kv_actual_global` reach the kernel one of two ways, selected by HAS_METADATA
// (the op sets it from whether the metadata tensors were supplied):
//   - metadata path: read on-device from two 1-element uint32 DRAM tensors (tensor::slot_idx and
//     tensor::kv_actual_global) -> slot_idx = slot_idx tensor's element [0], kv_actual_global (tokens) =
//     kv_actual_global tensor's element [0]. The values stay off the host dispatch path, so the op is
//     traceable and one cached program per layer is reused across users/chunks.
//   - scalar path: read from the slot_idx / kv_actual_global common runtime args (patched on cache hits by the
//     op's override_runtime_arguments). Kept out of the program hash the same way.
// `layer_idx`, `num_layers` and `cluster_axis` stay in the hash (structural) in both paths.
//
// Optional `valid_global` (end of the chunk's REAL tokens) arrives the same two ways (tensor::valid_global or the
// valid_global common arg). Set, the chip writes only the page-rows holding real tokens; unset, the whole padded
// slab.
//
// tile_height divides kv tokens into the page-row unit (TILE_HEIGHT for TILE, 1 for ROW_MAJOR), so one kernel
// handles both layouts. HAS_METADATA, HAS_VALID, HAS_ROPE (BF16 untilize), HAS_SCALED (scaled-FP8 packing) and
// TILED_ROPE are 0/1 defines; the bindings they gate are #if-ed, the rest of the code branches on them with
// `if constexpr`, so the no-clamp program keeps the original loop.
void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t core_blocks_written = get_arg(args::core_blocks_written);

    // Common runtime args (same for all cores on this chip): structural, then (scalar path) the per-request
    // values resolved below.
    const uint32_t my_sp_coord = kv_cache_dataflow::linear_coord_from_chip_table();
    const uint32_t sp_factor = get_arg(args::sp_factor);
    const uint32_t chunk_local_t = get_arg(args::chunk_local_t);
    const uint32_t layer_idx = get_arg(args::layer_idx);
    const uint32_t num_layers = get_arg(args::num_layers);
    const uint32_t Wt = get_arg(args::Wt);
    const uint32_t cache_HtWt = get_arg(args::cache_HtWt);
    const uint32_t cache_CHtWt = get_arg(args::cache_CHtWt);

    constexpr uint32_t tile_height = get_arg(args::tile_height);

    Noc noc;

    // Resolve the per-request values (in page-row units) from whichever source this program was
    // compiled for.
    uint32_t slot_idx;
    uint32_t kv_actual_global_t;
    // Real tokens as page-rows, rounded up to 32 (zero_padded_kv_cache clears the partial block).
    uint32_t valid_tokens = 0;
    constexpr uint32_t kClampGranularityTokens = 32;
#if HAS_METADATA
    // Metadata path: NoC-read element [0] (page 0, 4 bytes) of each 1-element uint32 tensor into
    // the scratchpad. Each read targets dst offset 0 (DRAM-read dst-alignment: a 4-byte read into
    // a non-16B-aligned dst offset lands wrong), so we read slot, barrier+extract, then overwrite the
    // same word with kv_actual_global.
    Scratchpad<uint32_t> meta(scratch::meta);
    slot_idx = kv_cache_dataflow::read_metadata(noc, TensorAccessor(tensor::slot_idx), meta);
    kv_actual_global_t =
        kv_cache_dataflow::read_metadata(noc, TensorAccessor(tensor::kv_actual_global), meta) / tile_height;
#if HAS_VALID
    valid_tokens = kv_cache_dataflow::read_metadata(noc, TensorAccessor(tensor::valid_global), meta);
#endif
#else
    // Scalar path: per-call values arrive as common runtime args (patched on cache hits).
    slot_idx = get_arg(args::slot_idx);
    kv_actual_global_t = get_arg(args::kv_actual_global) / tile_height;
#if HAS_VALID
    valid_tokens = get_arg(args::valid_global);
#endif
#endif

    const uint32_t valid_global_t = kClampGranularityTokens *
                                    ((valid_tokens + kClampGranularityTokens - 1) / kClampGranularityTokens) /
                                    tile_height;

    // Cache linearization: users outer, layers inner.
    const uint32_t batch_idx = slot_idx * num_layers + layer_idx;

    const uint32_t update_idxt = local_cache_offset(kv_actual_global_t, my_sp_coord, sp_factor, chunk_local_t);

    const uint32_t input_Ht = chunk_local_t;

    // Real rows are a prefix on every chip, so their end is the staircase above at valid_global_t.
    uint32_t rows_to_write = input_Ht;
    if constexpr (HAS_VALID) {
        const uint32_t end_idxt = local_cache_offset(valid_global_t, my_sp_coord, sp_factor, chunk_local_t);
        rows_to_write = (end_idxt > update_idxt) ? (end_idxt - update_idxt) : 0;
        if (rows_to_write > input_Ht) {
            rows_to_write = input_Ht;
        }
    }

    const uint32_t start_idx = batch_idx * cache_CHtWt + update_idxt * Wt;

    DataflowBuffer cb(dfb::out);
    const uint32_t page_bytes = cb.get_entry_size();
#if TILED_ROPE
    DataflowBuffer rope_cb(dfb::rope);
#endif

    constexpr uint32_t onepage = 1;
    // `noc` is declared above (shared with the optional metadata read).
    const auto s = TensorAccessor(tensor::cache);

    // One block is one page-row (Wt pages) of one head, head-major / row-minor as the reader streams
    // them. The cache's head stride (cache_HtWt) exceeds the input's (input_Ht * Wt) once the cache is
    // deeper than one chunk, so each page id is recomputed from (head, row) rather than walked with ++,
    // which would cross into the previous head's rows. Only reachable at C > 1.
    // Exact: the program factory passes num_pages as num_blocks_per_core * Wt, so there is never a
    // partial block to drop here.
    const uint32_t num_blocks = num_pages / Wt;
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const uint32_t block = core_blocks_written + blk;
        const uint32_t row = block % input_Ht;
        const uint32_t page0 = start_idx + (block / input_Ht) * cache_HtWt + row * Wt;
        const bool keep = !HAS_VALID || row < rows_to_write;
        // The copy path consumes one page at a time; untilize publishes a complete tile-row block.
        constexpr uint32_t pages_per_batch = (HAS_ROPE || HAS_SCALED) ? get_arg(args::block_pages) : onepage;
        constexpr uint32_t rows_per_batch = (HAS_ROPE || TILED_ROPE) ? tile_height : 1;
        const uint32_t row_bytes = pages_per_batch * page_bytes / rows_per_batch;
        const uint32_t first_page = (HAS_ROPE || TILED_ROPE) ? page0 * tile_height : page0;
        const uint32_t num_batches = (HAS_ROPE || TILED_ROPE) ? 1 : Wt;
        for (uint32_t batch = 0; batch < num_batches; ++batch) {
            cb.wait_front(pages_per_batch);
#if TILED_ROPE
            constexpr uint32_t rope_tiles = packed::ROPE_WIDTH / tile_height;
            rope_cb.wait_front(rope_tiles);
#endif
            if (keep) {
                if constexpr (HAS_SCALED) {
                    constexpr uint32_t scale_bytes = packed::SCALE_WIDTH * sizeof(float);
                    constexpr uint32_t rope_bytes = packed::ROPE_WIDTH * sizeof(uint16_t);
                    for (uint32_t row = 0; row < rows_per_batch; ++row) {
                        const uint32_t destination_row = first_page + batch * rows_per_batch + row;
                        const uint32_t latent_offset = TILED_ROPE ? 2 * row * page_bytes : 0;
                        const uint32_t scale_offset = TILED_ROPE ? (2 * row + 1) * page_bytes : page_bytes;
                        noc.async_write(
                            cb, s, packed::LATENT_WIDTH, {.offset_bytes = latent_offset}, {.page_id = destination_row});
                        noc.async_write(
                            cb,
                            s,
                            scale_bytes,
                            {.offset_bytes = scale_offset},
                            {.page_id = destination_row, .offset_bytes = packed::LATENT_WIDTH});
#if TILED_ROPE
                        noc.async_write(
                            rope_cb,
                            s,
                            rope_bytes,
                            {.offset_bytes = row * rope_bytes},
                            {.page_id = destination_row, .offset_bytes = packed::LATENT_WIDTH + scale_bytes});
#else
                        noc.async_write(
                            cb,
                            s,
                            rope_bytes,
                            {.offset_bytes = 2 * page_bytes},
                            {.page_id = destination_row, .offset_bytes = packed::LATENT_WIDTH + scale_bytes});
#endif
                    }
                } else {
                    for (uint32_t r = 0; r < rows_per_batch; ++r) {
                        noc.async_write(
                            cb,
                            s,
                            row_bytes,
                            {.offset_bytes = r * row_bytes},
                            {.page_id = first_page + batch * rows_per_batch + r});
                    }
                }
            }
            if constexpr (HAS_ROPE || HAS_SCALED) {
                noc.async_write_barrier();
            } else if (keep) {
                noc.async_writes_flushed();
            }
            // Consume skipped batches too: the reader streams the complete padded slab.
#if TILED_ROPE
            rope_cb.pop_front(rope_tiles);
#endif
            cb.pop_front(pages_per_batch);
        }
    }
    noc.async_write_barrier();
}
