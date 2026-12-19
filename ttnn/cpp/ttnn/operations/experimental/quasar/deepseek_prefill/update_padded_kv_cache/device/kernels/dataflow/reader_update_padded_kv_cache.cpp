// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// D2.0 fork of kv_cache/.../reader_fill_cache_interleaved_start_id.cpp, so deepseek_prefill can move to
// D2.0 without dragging the (still Device 1.x) kv_cache op along.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/cache_dataflow_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/pack_scaled_fp8_kv_cache/shared_with_host/packed_kv_layout.hpp"

namespace packed = ttnn::operations::experimental::quasar::deepseek_prefill::pack_scaled_fp8_kv_cache;

namespace {

// Append contiguous tensor pages to a reserved DFB range. Caller handles the barrier and DFB publication.
template <typename Accessor>
inline void read_pages(
    Noc& noc,
    const Accessor& source,
    const DataflowBuffer& cb,
    uint32_t first_page,
    uint32_t page_count,
    uint32_t page_bytes,
    uint32_t destination_page = 0) {
    for (uint32_t page = 0; page < page_count; ++page) {
        noc.async_read(
            source,
            cb,
            page_bytes,
            {.page_id = first_page + page},
            {.offset_bytes = (destination_page + page) * page_bytes});
    }
}

}  // namespace

// `kv_actual_global` reaches this kernel the same two ways the writer's does, selected by HAS_METADATA: read
// on-device from the 1-element uint32 tensor bound as tensor::kv_actual_global (metadata/traceable path), or the
// kv_actual_global common arg (scalar path). The reader NEEDS the real value even under tp_axis -- its source-row
// mapping is derived from the chunk start -- which is why the metadata path had to grow this read before tp_axis
// could be allowed on it.
//
// HAS_METADATA, HAS_ROPE (BF16 untilize), HAS_SCALED (scaled-FP8 packing) and TILED_ROPE are 0/1 defines; the
// bindings they gate are #if-ed, the rest of the code branches on them with `if constexpr`.
void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t core_blocks_written = get_arg(args::core_blocks_written);
#ifdef INPUT_ROW_STRIDE_T
    // Window's first page-row in every head.
    const uint32_t input_row_offset_t = get_arg(args::input_row_offset_t);
#endif

    const uint32_t linear_coord = kv_cache_dataflow::linear_coord_from_chip_table();
    const uint32_t linear_factor = get_arg(args::linear_factor);
    const uint32_t chunk_local_t = get_arg(args::chunk_local_t);  // stripe: page-rows THIS chip writes
    const uint32_t input_Ht = get_arg(args::input_Ht);            // page-rows per head this call writes
    const uint32_t sp_factor = get_arg(args::sp_factor);
    const uint32_t tp_factor = get_arg(args::tp_factor);
    const uint32_t Wt = get_arg(args::Wt);

    constexpr uint32_t tile_height = get_arg(args::tile_height);

    DataflowBuffer cb_in0(dfb::in0);

#ifdef INPUT_SHARDED
    cb_in0.reserve_back(num_pages);
    cb_in0.push_back(num_pages);
#else
    Noc noc;
#if HAS_METADATA
    // Same on-device read the writer performs, so both derive the chunk start from ONE value and
    // cannot disagree on a non-window-aligned start. Own scratchpad: the writer is doing its own
    // metadata reads concurrently on this core.
    Scratchpad<uint32_t> meta(scratch::meta);
    const uint32_t kv_actual_global =
        kv_cache_dataflow::read_metadata(noc, TensorAccessor(tensor::kv_actual_global), meta);
#else
    const uint32_t kv_actual_global = get_arg(args::kv_actual_global);  // per-call; patched on cache hits
#endif

    // Source-row mapping. The TP-replicated input holds one SP chip's whole window (input_Ht rows, in the
    // writer's rotated order) and this chip owns one chunk_local_t stripe of it. Inverting that rotation
    // gives src(j) = base + j, plus `jump` once j leaves the stripe -- two runs only on the start's chip.
    const uint32_t start_t = kv_actual_global / tile_height;  // chunk start, in page-rows
    // Chunk start within this chip's stripe / its SP group's window; nonzero only on the chip that holds it
    // (the stripe test is the writer's own expression, so this matches its update_idxt).
    const uint32_t start_in_stripe =
        (linear_coord == (start_t / chunk_local_t) % linear_factor) ? start_t % chunk_local_t : 0;
    const uint32_t start_in_window =
        (linear_coord / tp_factor == (start_t / input_Ht) % sp_factor) ? start_t % input_Ht : 0;
    // + input_Ht keeps the numerator positive (start_in_window < input_Ht); sum < 2*input_Ht, one mod.
    const uint32_t base =
        ((linear_coord % tp_factor) * chunk_local_t + start_in_stripe + input_Ht - start_in_window) % input_Ht;
    const uint32_t jump = chunk_local_t * (tp_factor - 1);  // skip the other TP stripes; 0 at tp_factor == 1

    constexpr uint32_t onetile = 1;
    const auto s = TensorAccessor(tensor::input);
    // DFB entry size, NOT get_tile_size(): in ROW_MAJOR a page is one token row, and a tile-size read
    // overruns the DFB. The writer derives its page bytes the same way.
    const uint32_t src_page_bytes = cb_in0.get_entry_size();
#if HAS_SCALED && TILED_ROPE
    DataflowBuffer rope_cb(dfb::rope);
#endif

    const uint32_t num_blocks = HAS_ROPE ? num_pages : num_pages / Wt;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t j = core_blocks_written + block;
#ifdef INPUT_ROW_STRIDE_T
        const uint32_t window_row = base + j + (j + start_in_stripe >= chunk_local_t ? jump : 0);
        const uint32_t source_row =
            (window_row / input_Ht) * INPUT_ROW_STRIDE_T + input_row_offset_t + window_row % input_Ht;
#else
        const uint32_t source_row = base + j + (j + start_in_stripe >= chunk_local_t ? jump : 0);
#endif
#if HAS_SCALED
        {
            const auto rope = TensorAccessor(tensor::rope);
            const auto scales = TensorAccessor(tensor::scales);
            // Field pages stay aligned; tiled RoPE uses its own untilize pipeline.
            constexpr uint32_t rows_per_block = TILED_ROPE ? tile_height : 1;
            constexpr uint32_t pages_per_row = TILED_ROPE ? 2 : 3;
            constexpr uint32_t block_pages = rows_per_block * pages_per_row;
            cb_in0.reserve_back(block_pages);
            for (uint32_t row = 0; row < rows_per_block; ++row) {
                const uint32_t token = source_row * rows_per_block + row;
                const uint32_t offset = row * pages_per_row * src_page_bytes;
                noc.async_read(s, cb_in0, packed::LATENT_WIDTH, {.page_id = token}, {.offset_bytes = offset});
                noc.async_read(
                    scales,
                    cb_in0,
                    packed::SCALE_WIDTH * sizeof(float),
                    {.page_id = token},
                    {.offset_bytes = offset + src_page_bytes});
                if constexpr (!TILED_ROPE) {
                    noc.async_read(
                        rope,
                        cb_in0,
                        packed::ROPE_WIDTH * sizeof(uint16_t),
                        {.page_id = token},
                        {.offset_bytes = offset + 2 * src_page_bytes});
                }
            }
#if TILED_ROPE
            constexpr uint32_t rope_tiles = get_arg(args::rope_wt);
            rope_cb.reserve_back(rope_tiles);
            read_pages(noc, rope, rope_cb, source_row * rope_tiles, rope_tiles, rope_cb.get_tile_size());
            noc.async_read_barrier();
            rope_cb.push_back(rope_tiles);
#else
            noc.async_read_barrier();
#endif
            cb_in0.push_back(block_pages);
        }
#elif HAS_ROPE
        {
            const auto rope = TensorAccessor(tensor::rope);
            constexpr uint32_t latent_wt = get_arg(args::latent_wt);
            constexpr uint32_t rope_wt = get_arg(args::rope_wt);
            constexpr uint32_t block_tiles = latent_wt + rope_wt;
            // Append both tile rows in L1 for the standard untilize compute kernel.
            cb_in0.reserve_back(block_tiles);
            read_pages(noc, s, cb_in0, source_row * latent_wt, latent_wt, src_page_bytes);
            read_pages(noc, rope, cb_in0, source_row * rope_wt, rope_wt, src_page_bytes, latent_wt);
            noc.async_read_barrier();
            cb_in0.push_back(block_tiles);
        }
#else
        {
            for (uint32_t page = 0; page < Wt; ++page) {
                cb_in0.reserve_back(onetile);
                read_pages(noc, s, cb_in0, source_row * Wt + page, onetile, src_page_bytes);
                noc.async_read_barrier();
                cb_in0.push_back(onetile);
            }
        }
#endif
    }
#endif  // INPUT_SHARDED
}
