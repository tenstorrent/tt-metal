// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// D2.0 fork of kv_cache/.../reader_fill_cache_interleaved_start_id.cpp, so deepseek_prefill can move to
// D2.0 without dragging the (still Device 1.x) kv_cache op along.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/cache_dataflow_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/per_token_cast_to_fp8/device/kernels/dataflow/fp8_block_quant_dataflow.hpp"

namespace {

// Append contiguous tensor pages to a reserved CB range. Caller handles the barrier and CB publication.
template <typename Accessor>
inline void read_pages(
    Noc& noc,
    const Accessor& source,
    const CircularBuffer& cb,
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

// `kv_actual_global` reaches this kernel the same two ways the writer's does, selected by the
// `has_metadata` compile-time flag: read on-device from the 1-element uint32 tensor whose raw address is
// common arg 7 (metadata/traceable path), or straight out of common arg 7 as a value (scalar path). The
// reader NEEDS the real value even under tp_axis -- its source-row mapping is derived from the chunk
// start -- which is why the metadata path had to grow this read before tp_axis could be allowed on it.
//
// Templated on HasMeta so `if constexpr` DISCARDS the unused branch: kernel_main is not a template, so
// an `if constexpr` there would still instantiate the metadata TensorAccessor and fail to compile the
// scalar program, which carries no metadata accessor args.
template <bool HasMeta, bool HasRope, bool Quantize>
static void run_reader() {
    // Index 8 follows the eight common args in update_padded_kv_cache_device_operation.cpp,
    // where reader_kernel.emplace_common_runtime_args({src_buffer}) appends the source binding.
    const uint32_t src_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t num_pages = get_arg_val<uint32_t>(0);
    const uint32_t core_blocks_written = get_arg_val<uint32_t>(1);
#ifdef INPUT_ROW_STRIDE_T
    // Window's first page-row in every head. A windowed call has no rope binding, so it follows src.
    const uint32_t input_row_offset_t = get_common_arg_val<uint32_t>(9);
#endif

    const uint32_t linear_coord = kv_cache_dataflow::linear_coord_from_chip_table();
    const uint32_t linear_factor = get_common_arg_val<uint32_t>(1);
    const uint32_t chunk_local_t = get_common_arg_val<uint32_t>(2);  // stripe: page-rows THIS chip writes
    const uint32_t input_Ht = get_common_arg_val<uint32_t>(3);       // page-rows per head this call writes
    const uint32_t sp_factor = get_common_arg_val<uint32_t>(4);
    const uint32_t tp_factor = get_common_arg_val<uint32_t>(5);
    const uint32_t Wt = get_common_arg_val<uint32_t>(6);
    // Common arg 7 is the value on the scalar path and the 1-element tensor's ADDRESS on the metadata
    // path; resolved below, next to the mapping that consumes it.

    constexpr uint32_t tile_height = get_compile_time_arg_val(0);
    // [1] = has_metadata (consumed as the HasMeta template param), [2] = metadata scratch CB (0 on the
    // scalar path), [3] = untilize, [4..5] = split widths in tiles. Accessors start at 6: source, optional RoPE, then
    // optional metadata.
    constexpr auto src_args = TensorAccessorArgs<6>();

    constexpr uint32_t cb_id_in0 = 0;
    CircularBuffer cb_in0(cb_id_in0);

#ifdef INPUT_SHARDED
    cb_in0.reserve_back(num_pages);
    cb_in0.push_back(num_pages);
#else
    Noc noc;
    uint32_t kv_actual_global;
    if constexpr (HasMeta) {
        // Same on-device read the writer performs, so both derive the chunk start from ONE value and
        // cannot disagree on a non-window-aligned start. Own scratch CB: the writer is doing its own
        // metadata reads into kMetaCbIndex concurrently on this core.
        constexpr uint32_t cb_id_meta = get_compile_time_arg_val(2);
        // Gate the offset on HasMeta so this is a *dependent* template-id -- the scalar program has no
        // metadata accessor and must not name a fixed out-of-range compile-arg offset here.
        constexpr uint32_t kMetaArgsOffset = [] {
            if constexpr (HasRope || Quantize) {
                constexpr auto rope_args = TensorAccessorArgs<
                    (HasRope || Quantize) ? decltype(src_args)::next_compile_time_args_offset() : 0>();
                return rope_args.next_compile_time_args_offset();
            } else {
                return decltype(src_args)::next_compile_time_args_offset();
            }
        }();
        CircularBuffer cb_meta(cb_id_meta);
        cb_meta.reserve_back(1);
        kv_actual_global =
            kv_cache_dataflow::read_metadata<kMetaArgsOffset>(noc, cb_meta, get_common_arg_val<uint32_t>(7));
        cb_meta.push_back(1);
    } else {
        kv_actual_global = get_common_arg_val<uint32_t>(7);  // per-call; patched on cache hits
    }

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
    const auto s = TensorAccessor(src_args, src_addr);
    // CB page size, NOT get_tile_size(): in ROW_MAJOR a page is one token row, and a tile-size read
    // overruns the CB into the writer's metadata scratch. The writer derives its page bytes the same way.
    const uint32_t src_page_bytes = get_local_cb_interface(cb_id_in0).fifo_page_size;

    if constexpr (Quantize) {
        // num_pages counts (tile row, 128-wide latent block) units; unit u covers tile row u / blocks_per_row.
        constexpr uint32_t blocks_per_row = get_named_compile_time_arg_val("quantize_blocks_per_row");
        constexpr uint32_t latent_wt = get_compile_time_arg_val(4);
        constexpr uint32_t block_wt = latent_wt / blocks_per_row;
        constexpr uint32_t rope_cb_id = get_named_compile_time_arg_val("quantize_rope_cb");
        constexpr uint32_t rope_wt = get_compile_time_arg_val(5);
        constexpr auto rope_args = TensorAccessorArgs<Quantize ? src_args.next_compile_time_args_offset() : 0>();
        const auto rope = TensorAccessor(rope_args, get_common_arg_val<uint32_t>(9));
        CircularBuffer rope_cb(rope_cb_id);
        CircularBuffer scaler_cb(get_named_compile_time_arg_val("quantize_scaler_cb"));
        fp8_block_quant::fill_reduce_max_scaler(noc, scaler_cb);
        const uint32_t first_unit = core_blocks_written;
        for (uint32_t unit = first_unit; unit < first_unit + num_pages; ++unit) {
            const uint32_t j = unit / blocks_per_row;
            const uint32_t column_block = unit % blocks_per_row;
            const uint32_t source_row = base + j + (j + start_in_stripe >= chunk_local_t ? jump : 0);
            cb_in0.reserve_back(block_wt);
            read_pages(noc, s, cb_in0, source_row * latent_wt + column_block * block_wt, block_wt, src_page_bytes);
            if (column_block == 0) {
                rope_cb.reserve_back(rope_wt);
                read_pages(noc, rope, rope_cb, source_row * rope_wt, rope_wt, get_tile_size(rope_cb_id));
                noc.async_read_barrier();
                rope_cb.push_back(rope_wt);
            } else {
                noc.async_read_barrier();
            }
            cb_in0.push_back(block_wt);
        }
        return;
    }

    const uint32_t num_blocks = HasRope ? num_pages : num_pages / Wt;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t j = core_blocks_written + block;
#ifdef INPUT_ROW_STRIDE_T
        const uint32_t window_row = base + j + (j + start_in_stripe >= chunk_local_t ? jump : 0);
        const uint32_t source_row =
            (window_row / input_Ht) * INPUT_ROW_STRIDE_T + input_row_offset_t + window_row % input_Ht;
#else
        const uint32_t source_row = base + j + (j + start_in_stripe >= chunk_local_t ? jump : 0);
#endif
        if constexpr (HasRope) {
            constexpr auto rope_args = TensorAccessorArgs<HasRope ? src_args.next_compile_time_args_offset() : 0>();
            const auto rope = TensorAccessor(rope_args, get_common_arg_val<uint32_t>(9));
            constexpr uint32_t latent_wt = get_compile_time_arg_val(4);
            constexpr uint32_t rope_wt = get_compile_time_arg_val(5);
            constexpr uint32_t block_tiles = latent_wt + rope_wt;
            // Append both tile rows in L1 for the standard untilize compute kernel.
            cb_in0.reserve_back(block_tiles);
            read_pages(noc, s, cb_in0, source_row * latent_wt, latent_wt, src_page_bytes);
            read_pages(noc, rope, cb_in0, source_row * rope_wt, rope_wt, src_page_bytes, latent_wt);
            noc.async_read_barrier();
            cb_in0.push_back(block_tiles);
        } else {
            for (uint32_t page = 0; page < Wt; ++page) {
                cb_in0.reserve_back(onetile);
                read_pages(noc, s, cb_in0, source_row * Wt + page, onetile, src_page_bytes);
                noc.async_read_barrier();
                cb_in0.push_back(onetile);
            }
        }
    }
#endif  // INPUT_SHARDED
}

void kernel_main() {
    constexpr bool has_metadata = get_compile_time_arg_val(1) != 0;
    constexpr bool has_rope = get_compile_time_arg_val(3) != 0;
    constexpr bool quantize = get_named_compile_time_arg_val("quantize_latent") != 0;
    run_reader<has_metadata, has_rope, quantize>();
}
