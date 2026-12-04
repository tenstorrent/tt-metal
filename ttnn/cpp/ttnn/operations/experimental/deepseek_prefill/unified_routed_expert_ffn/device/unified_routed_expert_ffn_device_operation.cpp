// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "unified_routed_expert_ffn_device_operation.hpp"

#include <initializer_list>
#include <tuple>
#include <utility>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn {

namespace {
bool is_dram_interleaved(const ttnn::Tensor& t) {
    const auto& mem = t.memory_config();
    return mem.buffer_type() == tt::tt_metal::BufferType::DRAM &&
           mem.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

// Weights may instead be DRAM ND-sharded, which lets a core fetch a whole (K-row x per-core-N)
// slice in ONE NoC request rather than one per tile: that slice is exactly one shard, hence
// contiguous in a single bank.
//
// The shard must be a whole number of tile-rows tall. Height is otherwise free — the reader walks
// shard-row runs, whose stride does not depend on it — but it decides how many DRAM banks a
// K-block touches: shards distribute ROUND_ROBIN_1D, so consecutive K-rows land in DIFFERENT
// banks, and a taller shard trades that rotation for fewer requests. Bank rotation is what buys
// the bandwidth (a core pinned to one bank saturates near 30 GB/s regardless of request size), so
// one tile-row is the height to ship; the program factory pins the WIDTH, which is the part
// correctness depends on.
bool is_dram_nd_sharded_by_tile_rows(const ttnn::Tensor& t) {
    const auto& mem = t.memory_config();
    if (mem.buffer_type() != tt::tt_metal::BufferType::DRAM || !mem.created_with_nd_shard_spec()) {
        return false;
    }
    const auto& spec = mem.nd_shard_spec();
    if (!spec.has_value() || spec->shard_shape.rank() < 2) {
        return false;
    }
    const auto& shard_shape = spec->shard_shape;
    return shard_shape[-2] >= tt::constants::TILE_HEIGHT && shard_shape[-2] % tt::constants::TILE_HEIGHT == 0 &&
           shard_shape[-1] % tt::constants::TILE_WIDTH == 0;
}

// The program factory builds the kernels for LoFi, a bf16 DEST and exact SFPU whatever the
// caller asks for, and compute_kernel_config is not in the program hash. Reject any other
// setting instead of silently running LoFi.
void validate_compute_kernel_config(const std::optional<ttnn::DeviceComputeKernelConfig>& config) {
    if (!config.has_value()) {
        return;
    }
    TT_FATAL(
        config->math_fidelity == tt::tt_metal::MathFidelity::LoFi,
        "unified_routed_expert_ffn runs at LoFi only; pass math_fidelity=LoFi");
    TT_FATAL(!config->fp32_dest_acc_en, "unified_routed_expert_ffn needs fp32_dest_acc_en=False (bf16 DEST)");
    TT_FATAL(!config->math_approx_mode, "unified_routed_expert_ffn needs math_approx_mode=False");
}

// Table-addressed weights (op.weights_from_pages): the table, the byte sources (gate/up, optional separate up, down)
// and the shape / stride args.
void validate_weight_pages(const UnifiedRoutedExpertFfnParams& op, const UnifiedRoutedExpertFfnInputs& t) {
    TT_FATAL(
        t.gate_projs.empty() && t.up_projs.empty() && t.down_projs.empty(),
        "with weight_pages the gate/up/down projection lists must be empty (got {}, {}, {})",
        t.gate_projs.size(),
        t.up_projs.size(),
        t.down_projs.size());
    TT_FATAL(
        t.weight_pages.has_value() && t.gate_up_weight_source.has_value() && t.down_weight_source.has_value(),
        "op.weights_from_pages needs weight_pages, gate_up_weight_source and down_weight_source");
    TT_FATAL(
        op.weights_n_gate_up > 0 && op.weights_n_down > 0 && op.weights_k_gate_up > 0 && op.weights_k_down > 0,
        "weight_pages needs weights_n_gate_up, weights_n_down, weights_k_gate_up and weights_k_down > 0 (got {}, {}, "
        "{}, {})",
        op.weights_n_gate_up,
        op.weights_n_down,
        op.weights_k_gate_up,
        op.weights_k_down);
    TT_FATAL(
        op.weights_dtype == tt::tt_metal::DataType::BFLOAT4_B ||
            op.weights_dtype == tt::tt_metal::DataType::BFLOAT8_B ||
            op.weights_dtype == tt::tt_metal::DataType::BFLOAT16,
        "weights_dtype must be BFLOAT4_B, BFLOAT8_B or BFLOAT16, got {}",
        op.weights_dtype);

    // The table: one page per local expert, read whole by the sender cores at the start of each expert.
    const auto& pages = *t.weight_pages;
    const uint32_t row_words = 2 * (2 * op.weights_n_gate_up + op.weights_n_down);
    TT_FATAL(pages.storage_type() == ttnn::StorageType::DEVICE, "weight_pages must be on device");
    TT_FATAL(pages.dtype() == tt::tt_metal::DataType::UINT32, "weight_pages must be UINT32, got {}", pages.dtype());
    TT_FATAL(pages.layout() == tt::tt_metal::Layout::ROW_MAJOR, "weight_pages must be ROW_MAJOR");
    TT_FATAL(pages.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM, "weight_pages must be in DRAM");
    TT_FATAL(pages.buffer() != nullptr, "weight_pages buffer must be allocated on device");
    const auto& pshape = pages.logical_shape();
    TT_FATAL(
        pshape.rank() >= 2 && static_cast<uint32_t>(pshape[-1]) == row_words &&
            pshape.volume() == static_cast<uint64_t>(op.experts_per_chip) * row_words,
        "weight_pages must be [experts_per_chip = {}, {}] (2 * (2 * weights_n_gate_up + weights_n_down) uint32 per "
        "expert), got shape {}",
        op.experts_per_chip,
        row_words,
        pshape);
    TT_FATAL(
        pages.buffer()->page_size() == row_words * sizeof(uint32_t),
        "weight_pages must hold one expert row per page ({} B), got {} B pages (memory config {})",
        row_words * sizeof(uint32_t),
        pages.buffer()->page_size(),
        pages.memory_config());

    const uint32_t tile_bytes = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(op.weights_dtype));
    const uint32_t dram_align = tt::tt_metal::hal::get_dram_alignment();
    for (const auto& [name, src, k_stride, k_tiles] :
         std::initializer_list<std::tuple<const char*, const ttnn::Tensor&, uint32_t, uint32_t>>{
             {"gate_up_weight_source", *t.gate_up_weight_source, op.gate_up_k_stride, op.weights_k_gate_up},
             // up_weight_source: up's tiles in their own allocation; the table's up entries are relative to it and
             // bounded by its per-bank size, at the gate / up k stride. Absent: gate_up_weight_source again (checked
             // above), so the check is a repeat.
             {"up_weight_source",
              t.up_weight_source.has_value() ? *t.up_weight_source : *t.gate_up_weight_source,
              op.gate_up_k_stride,
              op.weights_k_gate_up},
             {"down_weight_source", *t.down_weight_source, op.down_k_stride, op.weights_k_down}}) {
        TT_FATAL(src.storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
        TT_FATAL(src.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM, "{} must be in DRAM", name);
        TT_FATAL(src.buffer() != nullptr, "{} buffer must be allocated on device", name);
        // Tiles land in L1 at whole-tile offsets, so every DRAM source address must keep the DRAM alignment; the
        // table's byte offsets must be multiples of it too (they live on device and are not checked here).
        TT_FATAL(
            k_stride >= tile_bytes && k_stride % dram_align == 0,
            "{}: k stride ({} B) must be >= the {} tile size ({} B) and a multiple of the DRAM alignment ({} B)",
            name,
            k_stride,
            op.weights_dtype,
            tile_bytes,
            dram_align);
        // A column stays in one DRAM bank (tile k at byte_offset + k * k_stride), so it must fit in one bank's share
        // of the source, not in the whole buffer. This bounds the stride only: the table's byte offsets live on
        // device, so the kernels ASSERT (watcher builds only) that every table read ends inside this per-bank size.
        TT_FATAL(
            static_cast<uint64_t>(k_tiles - 1) * k_stride + tile_bytes <= src.buffer()->aligned_size_per_bank(),
            "{}: one column spans {} B ({} tiles at a {} B stride), more than the source's allocation per DRAM bank "
            "({} B)",
            name,
            static_cast<uint64_t>(k_tiles - 1) * k_stride + tile_bytes,
            k_tiles,
            k_stride,
            src.buffer()->aligned_size_per_bank());
    }
}
}  // namespace

void UnifiedRoutedExpertFfnDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    TT_FATAL(t.x.storage_type() == ttnn::StorageType::DEVICE, "x must be on device");
    validate_compute_kernel_config(op.compute_kernel_config);
    // Scoped to Blackhole, matching ttnn::softcap / ttnn::situ_glu. The underlying SFPU
    // primitives exist on Wormhole, but that combination is unverified.
    if (op.activation == RoutedExpertActivation::SituGlu || op.activation == RoutedExpertActivation::ClampedSiluGlu) {
        TT_FATAL(
            t.x.device()->arch() == tt::ARCH::BLACKHOLE,
            "unified_routed_expert_ffn: SiTU-GLU and clamped SiLU-GLU are implemented for Blackhole only, got arch {}",
            t.x.device()->arch());
    }
    // x layout/dtype depends on x_is_row_major:
    //   false (default): x is TILE BFLOAT8_B — the reader reads tile pages directly.
    //   true: x is ROW_MAJOR BFLOAT16 (the dispatch output) — the reader streams
    //     sticks and the compute kernel tilizes them to bf8_b before the matmul,
    //     fusing the standalone to_layout. Off preserves the pre-fusion path for
    //     standalone / Wormhole callers.
    if (op.x_is_row_major) {
        TT_FATAL(
            t.x.dtype() == tt::tt_metal::DataType::BFLOAT16,
            "x must be BFLOAT16 when x_is_row_major, got {}",
            t.x.dtype());
        TT_FATAL(
            t.x.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "x must be ROW_MAJOR when x_is_row_major, got {}",
            t.x.layout());
    } else {
        TT_FATAL(t.x.dtype() == tt::tt_metal::DataType::BFLOAT8_B, "x must be BFLOAT8_B, got {}", t.x.dtype());
        TT_FATAL(t.x.layout() == tt::tt_metal::Layout::TILE, "x must be TILE layout");
    }
    TT_FATAL(is_dram_interleaved(t.x), "x must be DRAM-interleaved");
    TT_FATAL(t.x.logical_shape().rank() >= 2, "x must have rank >= 2, got rank {}", t.x.logical_shape().rank());
    // For rank > 2, all leading dims must be 1 — we treat x as effectively
    // (M, K) using padded_shape[-2:].
    for (int i = 0; i < static_cast<int>(t.x.logical_shape().rank()) - 2; ++i) {
        TT_FATAL(t.x.logical_shape()[i] == 1, "x leading dim {} must be 1, got {}", i, t.x.logical_shape()[i]);
    }

    const auto& x_shape = t.x.padded_shape();
    constexpr uint32_t TILE = tt::constants::TILE_HEIGHT;
    TT_FATAL(x_shape[-2] % TILE == 0, "x M ({}) must be tile-aligned", x_shape[-2]);
    // m_tiles is this expert's M (grid/chunk/CB sizing). x may be a shared
    // buffer spanning many experts, so its allocated M only bounds m_tiles from
    // above — the reader/writer index into x at the region offset. With
    // x_row_index, x is the token-ordered input and the expert rows live in the
    // output's index space, so the output's M bounds m_tiles instead (an expert's
    // capacity can exceed the token count).
    TT_FATAL(op.m_tiles > 0, "m_tiles must be > 0");
    const uint32_t capacity_rows = op.x_indexed ? t.output.padded_shape()[-2] : x_shape[-2];
    TT_FATAL(
        op.m_tiles <= capacity_rows / TILE,
        "m_tiles ({}) must be <= the buffer capacity in tiles ({}, from {})",
        op.m_tiles,
        capacity_rows / TILE,
        op.x_indexed ? "the output" : "x");

    // gate / up (K = emb, N = hidden) and down (K = hidden, N = emb) weight dims, in elements.
    uint32_t gate_k = 0;
    uint32_t gate_n = 0;
    uint32_t down_k = 0;
    uint32_t down_n = 0;
    if (op.weights_from_pages) {
        validate_weight_pages(op, t);
        gate_k = op.weights_k_gate_up * TILE;
        gate_n = op.weights_n_gate_up * TILE;
        down_k = op.weights_k_down * TILE;
        down_n = op.weights_n_down * TILE;
    } else {
        // Per-local-expert weight lists: one entry per expert, all identical shape.
        // The kernels loop over experts and index a per-expert address array, so the
        // three lists must be non-empty, equal-length, and match experts_per_chip.
        TT_FATAL(
            !t.weight_pages.has_value() && !t.gate_up_weight_source.has_value() && !t.up_weight_source.has_value() &&
                !t.down_weight_source.has_value(),
            "weight_pages / weight sources given but op.weights_from_pages is false");
        TT_FATAL(
            !t.gate_projs.empty() && t.gate_projs.size() == t.up_projs.size() &&
                t.gate_projs.size() == t.down_projs.size(),
            "gate/up/down projection lists must be non-empty and equal length (got {}, {}, {})",
            t.gate_projs.size(),
            t.up_projs.size(),
            t.down_projs.size());
        TT_FATAL(
            t.gate_projs.size() == op.experts_per_chip,
            "weight-list length ({}) must equal experts_per_chip ({})",
            t.gate_projs.size(),
            op.experts_per_chip);

        const auto& gate_shape = t.gate_projs[0].padded_shape();
        const auto& up_shape = t.up_projs[0].padded_shape();
        const auto& down_shape = t.down_projs[0].padded_shape();
        TT_FATAL(
            gate_shape[-2] == up_shape[-2] && gate_shape[-1] == up_shape[-1],
            "gate_proj shape {} must equal up_proj shape {}",
            gate_shape,
            up_shape);
        gate_k = gate_shape[-2];
        gate_n = gate_shape[-1];
        down_k = down_shape[-2];
        down_n = down_shape[-1];

        // Every expert's gate/up/down tensor shares x's storage / layout / memory
        // contract AND must be identical in shape/dtype to expert 0 (the program is
        // built once for all experts, and the kernels reuse one accessor layout
        // descriptor per role with only the base address varying per expert).
        for (uint32_t e = 0; e < op.experts_per_chip; ++e) {
            for (const auto& [name, w, ref] :
                 std::initializer_list<std::tuple<const char*, const ttnn::Tensor&, const ttnn::Tensor&>>{
                     {"gate_proj", t.gate_projs[e], t.gate_projs[0]},
                     {"up_proj", t.up_projs[e], t.up_projs[0]},
                     {"down_proj", t.down_projs[e], t.down_projs[0]}}) {
                TT_FATAL(w.storage_type() == ttnn::StorageType::DEVICE, "{}[{}] must be on device", name, e);
                TT_FATAL(w.layout() == tt::tt_metal::Layout::TILE, "{}[{}] must be TILE layout", name, e);
                TT_FATAL(
                    is_dram_interleaved(w) || is_dram_nd_sharded_by_tile_rows(w),
                    "{}[{}] must be DRAM-interleaved or DRAM ND-sharded with a tile-aligned shard, got {}",
                    name,
                    e,
                    w.memory_config());
                TT_FATAL(
                    w.padded_shape() == ref.padded_shape() && w.dtype() == ref.dtype(),
                    "{}[{}] shape/dtype ({}, {}) must match expert 0 ({}, {}) — all experts share one program",
                    name,
                    e,
                    w.padded_shape(),
                    w.dtype(),
                    ref.padded_shape(),
                    ref.dtype());
                // The page->bank map lives in the accessor layout descriptor, which is built once from
                // expert 0; only the base address varies per expert. An expert placed differently would
                // be read through expert 0's map and give silently wrong numbers rather than fail.
                TT_FATAL(
                    w.memory_config() == ref.memory_config(),
                    "{}[{}] memory config ({}) must match expert 0 ({}) — all experts share one program",
                    name,
                    e,
                    w.memory_config(),
                    ref.memory_config());
            }
        }
    }

    TT_FATAL(x_shape[-1] == gate_k, "x's last dim {} must match gate/up's K dim ({})", x_shape[-1], gate_k);
    TT_FATAL(gate_n == down_k, "gate/up N ({}) must equal down K ({})", gate_n, down_k);
    TT_FATAL(down_n == x_shape[-1], "down N ({}) must equal x K ({})", down_n, x_shape[-1]);

    // Aux tensors: counts / global_expert_idx_table are small UINT32 vectors
    // the reader fetches via DRAM accessor. The reader does a single
    // noc_async_read_page(page=0, ...) and then indexes anywhere in
    // [0, num_global_experts), so the full vector must fit in one page. The
    // L1 scratch CB is sized to hold MAX_GLOBAL_EXPERTS UINT32 entries (see
    // the program factory), which covers DeepSeek V3 (256), Kimi (384) and any
    // model up to MAX_GLOBAL_EXPERTS routed experts. Validate the length here
    // so larger expert counts produce a clean assertion instead of silent OOB
    // reads at runtime.
    for (const auto& [name, a] : std::initializer_list<std::pair<const char*, const ttnn::Tensor&>>{
             {"counts", t.counts}, {"global_expert_idx_table", t.global_expert_idx_table}}) {
        TT_FATAL(a.storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
        TT_FATAL(a.dtype() == tt::tt_metal::DataType::UINT32, "{} must be UINT32", name);
        // The reader indexes page 0 as a flat uint32 vector; a TILE page is in face order, so
        // entries past the first face row would be read from the wrong expert.
        TT_FATAL(
            a.layout() == tt::tt_metal::Layout::ROW_MAJOR, "{} must be ROW_MAJOR layout, got {}", name, a.layout());
        TT_FATAL(is_dram_interleaved(a), "{} must be DRAM-interleaved", name);
        const uint32_t num_entries = a.logical_shape()[-1];
        TT_FATAL(
            num_entries <= MAX_GLOBAL_EXPERTS,
            "{} length ({}) exceeds the maximum supported number of experts ({}) — "
            "the reader fetches only page 0 of this tensor into a fixed-size L1 scratch",
            name,
            num_entries,
            MAX_GLOBAL_EXPERTS);
    }
    TT_FATAL(
        op.experts_per_chip <= t.global_expert_idx_table.logical_shape()[-1],
        "experts_per_chip ({}) must be <= idx_table size ({})",
        op.experts_per_chip,
        t.global_expert_idx_table.logical_shape()[-1]);
    // Past 256 a uint8_t local expert id would wrap (one expert skipped, another run twice). Tensor weights stop at
    // ~110 experts anyway (3 common runtime args each, 341 max), so this only bounds weight_pages.
    TT_FATAL(
        op.experts_per_chip <= MAX_LOCAL_EXPERTS,
        "experts_per_chip ({}) must be <= {} (local expert ids are 8-bit in the kernels)",
        op.experts_per_chip,
        MAX_LOCAL_EXPERTS);

    // An inverted band drops every expert down the same count-0 path a genuine skip takes, so the
    // op would run to completion and write nothing rather than fail.
    TT_FATAL(
        op.min_active_tokens <= op.max_active_tokens,
        "unified_routed_expert_ffn: active-token band is inverted: min_active_tokens {} > "
        "max_active_tokens {}",
        op.min_active_tokens,
        op.max_active_tokens);

    // The kernels always read each expert's x slice at its region offset
    // (fusing ttnn::extract) and write that expert's output into `output` at the
    // same offset (fusing ttnn::insert), so expert_region_offsets is mandatory.
    // This op just writes each expert's region into whatever `output` it was given.
    TT_FATAL(
        t.expert_region_offsets.has_value(),
        "expert_region_offsets is required (the kernels read/write per-expert regions)");
    {
        const auto& start = *t.expert_region_offsets;
        // These mirror ttnn::insert's validate_index_tensor for the `start`
        // tensor: by fusing insert into this op, the FFN now owns the
        // region-offset vector the writer fetches device-side, so it must
        // enforce the same invariants insert did. The writer does a single
        // noc_async_read_page(page 0) and indexes start[global_id], which is
        // only correct for a contiguous ROW_MAJOR single-page UINT32 vector.
        TT_FATAL(start.storage_type() == ttnn::StorageType::DEVICE, "expert_region_offsets must be on device");
        TT_FATAL(start.dtype() == tt::tt_metal::DataType::UINT32, "expert_region_offsets must be UINT32");
        TT_FATAL(
            start.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "expert_region_offsets must be ROW_MAJOR layout, got {}",
            start.layout());
        TT_FATAL(is_dram_interleaved(start), "expert_region_offsets must be DRAM-interleaved");
        const auto& start_shape = start.logical_shape();
        const bool start_valid_1d = start_shape.rank() == 1;
        const bool start_valid_2d = start_shape.rank() == 2 && start_shape[0] == 1;
        TT_FATAL(
            start_valid_1d || start_valid_2d,
            "expert_region_offsets must be 1D or 2D with first dimension == 1, got shape {}",
            start_shape);
        TT_FATAL(
            static_cast<uint32_t>(start_shape[-1]) <= MAX_GLOBAL_EXPERTS,
            "expert_region_offsets length ({}) exceeds the maximum supported number of experts ({})",
            start_shape[-1],
            MAX_GLOBAL_EXPERTS);
        // The writer reads start[global_id] and counts[global_id] from the same
        // global-expert index space, so the two vectors must be the same length
        // (mirrors ttnn::insert's start/counts last-dim check).
        TT_FATAL(
            start_shape[-1] == t.counts.logical_shape()[-1],
            "expert_region_offsets length ({}) must equal counts length ({})",
            start_shape[-1],
            t.counts.logical_shape()[-1]);
    }

    {
        const auto& out = t.output;
        TT_FATAL(out.storage_type() == ttnn::StorageType::DEVICE, "output must be on device");
        TT_FATAL(
            op.output_row_major == (out.layout() == tt::tt_metal::Layout::ROW_MAJOR),
            "op.output_row_major ({}) must match the output layout ({})",
            op.output_row_major,
            out.layout());
        if (op.output_row_major) {
            // The writer stores each core's untilized [32, per_core_N_d * 32] block as 32 row segments into a
            // separate bf16 buffer; reading x and writing the output in place is impossible across layouts.
            TT_FATAL(op.x_is_row_major, "a ROW_MAJOR output needs a ROW_MAJOR x");
            TT_FATAL(out.dtype() == tt::tt_metal::DataType::BFLOAT16, "a ROW_MAJOR output must be BFLOAT16");
            TT_FATAL(
                out.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0,
                "a ROW_MAJOR output needs a tile-aligned row width, got {}",
                out.logical_shape()[-1]);
        } else {
            TT_FATAL(out.layout() == tt::tt_metal::Layout::TILE, "output must be TILE layout");
            TT_FATAL(
                op.zero_output_row == std::numeric_limits<uint32_t>::max(), "zero_output_row needs a ROW_MAJOR output");
        }
        TT_FATAL(
            op.zero_output_row == std::numeric_limits<uint32_t>::max() ||
                op.zero_output_row < static_cast<uint32_t>(out.logical_shape()[-2]),
            "zero_output_row ({}) is outside the output's {} rows",
            op.zero_output_row,
            out.logical_shape()[-2]);
        TT_FATAL(is_dram_interleaved(out), "output must be DRAM-interleaved");
        // Output dtype must match x EXCEPT in row-major mode: there x is bf16
        // ROW_MAJOR but the tilized output is bf8_b TILE (for downstream
        // combine), so the two legitimately differ. The tilize/down-matmul packs
        // to the output's dtype regardless.
        TT_FATAL(
            op.x_is_row_major || out.dtype() == t.x.dtype(),
            "output dtype ({}) must match x dtype ({})",
            out.dtype(),
            t.x.dtype());
        const auto& out_shape = out.padded_shape();
        TT_FATAL(
            out_shape.rank() == x_shape.rank(),
            "output rank ({}) must match x rank ({})",
            out_shape.rank(),
            x_shape.rank());
        // Common to both modes: the N (emb) dim and all leading dims must match
        // x — the writer's tile-row stride is out_shape[-1]/TILE, and leading
        // dims index the same logical (1,..,1,M,N) tensor.
        TT_FATAL(
            out_shape[-1] == x_shape[-1],
            "output last dim ({}) must match x last dim ({})",
            out_shape[-1],
            x_shape[-1]);
        for (int i = 0; i < static_cast<int>(out_shape.rank()) - 2; ++i) {
            TT_FATAL(
                out_shape[i] == x_shape[i],
                "output leading dim {} ({}) must match x ({})",
                i,
                out_shape[i],
                x_shape[i]);
        }
        constexpr uint32_t TILE_H = tt::constants::TILE_HEIGHT;
        TT_FATAL(out_shape[-2] % TILE_H == 0, "output M ({}) must be tile-aligned", out_shape[-2]);
        // Without x_row_index buffer row r reads x row r; with it, x is the token-ordered input and the output can
        // have fewer rows than x (x_row_index covers every output row, checked below).
        TT_FATAL(
            op.x_indexed || out_shape[-2] >= x_shape[-2],
            "output M ({}) must be >= x M ({}) when x is not indexed",
            out_shape[-2],
            x_shape[-2]);
    }

    TT_FATAL(
        op.x_indexed == t.x_row_index.has_value(),
        "op.x_indexed ({}) must match the presence of x_row_index ({})",
        op.x_indexed,
        t.x_row_index.has_value());
    if (op.x_indexed) {
        const auto& idx = *t.x_row_index;
        TT_FATAL(op.x_is_row_major, "x_row_index needs a ROW_MAJOR x");
        TT_FATAL(idx.storage_type() == ttnn::StorageType::DEVICE, "x_row_index must be on device");
        TT_FATAL(idx.dtype() == tt::tt_metal::DataType::UINT32, "x_row_index must be UINT32, got {}", idx.dtype());
        TT_FATAL(idx.layout() == tt::tt_metal::Layout::ROW_MAJOR, "x_row_index must be ROW_MAJOR");
        TT_FATAL(is_dram_interleaved(idx), "x_row_index must be DRAM-interleaved");
        // The reader reads sub-ranges of page 0 only, so the whole vector must be one page.
        const auto& ishape = idx.logical_shape();
        TT_FATAL(
            static_cast<uint64_t>(ishape[-1]) == ishape.volume(),
            "x_row_index must be a single row (leading dims 1), got shape {}",
            ishape);
        TT_FATAL(
            static_cast<uint32_t>(ishape[-1]) >= static_cast<uint32_t>(t.output.padded_shape()[-2]),
            "x_row_index length ({}) must cover every output row ({})",
            ishape[-1],
            t.output.padded_shape()[-2]);
    }

    // Optional per-local-expert expert biases (gpt-oss). All-or-none: the three
    // lists are all empty or all length == experts_per_chip. gate/up bias last
    // dim == gate/up N (hidden); down bias last dim == down N (emb). Same device
    // / TILE / DRAM-interleaved contract as weights, and (like the weights) all
    // experts' biases share one shape/dtype.
    const int bias_lists = static_cast<int>(!t.gate_biases.empty()) + static_cast<int>(!t.up_biases.empty()) +
                           static_cast<int>(!t.down_biases.empty());
    TT_FATAL(
        bias_lists == 0 || bias_lists == 3,
        "gate/up/down bias lists must all be provided together or all omitted (got {} of 3)",
        bias_lists);
    const bool has_bias = bias_lists == 3;
    TT_FATAL(
        op.fuse_bias == has_bias, "op.fuse_bias ({}) must match presence of bias lists ({})", op.fuse_bias, has_bias);
    if (has_bias) {
        TT_FATAL(
            t.gate_biases.size() == op.experts_per_chip && t.up_biases.size() == op.experts_per_chip &&
                t.down_biases.size() == op.experts_per_chip,
            "each bias list must have experts_per_chip ({}) entries (got {}, {}, {})",
            op.experts_per_chip,
            t.gate_biases.size(),
            t.up_biases.size(),
            t.down_biases.size());
        for (uint32_t e = 0; e < op.experts_per_chip; ++e) {
            for (const auto& [name, b, expected_n] :
                 std::initializer_list<std::tuple<const char*, const ttnn::Tensor&, uint32_t>>{
                     {"gate_bias", t.gate_biases[e], gate_n},
                     {"up_bias", t.up_biases[e], gate_n},
                     {"down_bias", t.down_biases[e], down_n}}) {
                TT_FATAL(b.storage_type() == ttnn::StorageType::DEVICE, "{}[{}] must be on device", name, e);
                TT_FATAL(b.layout() == tt::tt_metal::Layout::TILE, "{}[{}] must be TILE layout", name, e);
                TT_FATAL(is_dram_interleaved(b), "{}[{}] must be DRAM-interleaved", name, e);
                // Exact LOGICAL shape: a single row of exactly `expected_n` columns. The
                // padded-width check below is necessary (the kernel/reader address tiles by
                // padded width) but not sufficient: shapes like (2, N) or (1, N-1) tile-pad
                // to the same width and would otherwise be accepted and silently mis-applied
                // (the reader loads only tile-row 0 and the compute kernel row-broadcasts it).
                const auto& lshape = b.logical_shape();
                TT_FATAL(
                    static_cast<uint32_t>(lshape[-1]) == expected_n && lshape.volume() == expected_n,
                    "{}[{}] logical shape {} must be a single row of its projection N ({})",
                    name,
                    e,
                    lshape,
                    expected_n);
                TT_FATAL(
                    static_cast<uint32_t>(b.padded_shape()[-1]) == expected_n,
                    "{}[{}] padded last dim ({}) must match its projection N ({})",
                    name,
                    e,
                    b.padded_shape()[-1],
                    expected_n);
            }
            // All bias CBs are configured from the gate-bias dtype (and the compute
            // kernel reuses one unpack format across gate/up), so every bias must share
            // a single dtype; a mixed-dtype call would read the wrong byte counts/formats.
            TT_FATAL(
                t.up_biases[e].dtype() == t.gate_biases[0].dtype() &&
                    t.down_biases[e].dtype() == t.gate_biases[0].dtype() &&
                    t.gate_biases[e].dtype() == t.gate_biases[0].dtype(),
                "all gate/up/down biases must share one dtype");
        }
        // ClampedSiluGlu is excluded because DeepSeek-V4's experts are bias-free, not
        // because the kernel lacks a bias branch.
        TT_FATAL(
            op.activation == RoutedExpertActivation::SwiGluOai || op.activation == RoutedExpertActivation::SituGlu,
            "unified_routed_expert_moe: expert biases are enabled only for SwiGluOai and SituGlu.");
    }
}

void UnifiedRoutedExpertFfnDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t&) {
    // compute_kernel_config is not in the program hash, so a hit can carry a config the
    // cached program never validated.
    validate_compute_kernel_config(op.compute_kernel_config);
}

UnifiedRoutedExpertFfnDeviceOperation::spec_return_value_t UnifiedRoutedExpertFfnDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.output.tensor_spec();
}

UnifiedRoutedExpertFfnDeviceOperation::tensor_return_value_t
UnifiedRoutedExpertFfnDeviceOperation::create_output_tensors(const operation_attributes_t&, const tensor_args_t& t) {
    return t.output;
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn

namespace ttnn::prim {

ttnn::Tensor unified_routed_expert_moe(
    const ttnn::Tensor& x,
    const std::vector<ttnn::Tensor>& gate_projs,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& output,
    uint32_t m_tiles,
    uint32_t experts_per_chip,
    bool x_is_row_major,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn::RoutedExpertActivation activation,
    const std::vector<ttnn::Tensor>& gate_biases,
    const std::vector<ttnn::Tensor>& up_biases,
    const std::vector<ttnn::Tensor>& down_biases,
    uint32_t min_active_tokens,
    uint32_t max_active_tokens,
    uint32_t l1_end,
    const std::optional<ttnn::Tensor>& x_row_index,
    uint32_t zero_output_row,
    const std::optional<ttnn::Tensor>& weight_pages,
    const std::optional<ttnn::Tensor>& gate_up_weight_source,
    const std::optional<ttnn::Tensor>& down_weight_source,
    const std::optional<ttnn::Tensor>& up_weight_source,
    uint32_t gate_up_k_stride,
    uint32_t down_k_stride,
    uint32_t weights_n_gate_up,
    uint32_t weights_n_down,
    uint32_t weights_k_gate_up,
    uint32_t weights_k_down,
    tt::tt_metal::DataType weights_dtype,
    const std::optional<tt::tt_metal::Tile>& weights_tile) {
    using OperationType =
        ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn::UnifiedRoutedExpertFfnDeviceOperation;
    // Checked here, not in validate_on_program_cache_miss, so it also runs on cache hits: the reader uses
    // x_row_index's DRAM address on x's chips, so an index tensor on another mesh device reads unrelated memory.
    if (x_row_index.has_value()) {
        TT_FATAL(x_row_index->storage_type() == ttnn::StorageType::DEVICE, "x_row_index must be on device");
        TT_FATAL(x_row_index->device() == x.device(), "x_row_index must be on the same mesh device as x");
    }
    // Same for table-addressed weights: the kernels read the page table and the sources by DRAM address.
    for (const auto& [name, tensor] : std::initializer_list<std::pair<const char*, const std::optional<ttnn::Tensor>&>>{
             {"weight_pages", weight_pages},
             {"gate_up_weight_source", gate_up_weight_source},
             {"up_weight_source", up_weight_source},
             {"down_weight_source", down_weight_source}}) {
        if (tensor.has_value()) {
            TT_FATAL(tensor->storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
            TT_FATAL(tensor->device() == x.device(), "{} must be on the same mesh device as x", name);
        }
    }
    // Weights stored in transposed tiles (ttnn.Tile(..., transpose_tile=True)): the matmuls transpose each weight tile
    // back as they unpack it, as ttnn.matmul does for a transposed in1 tile. Table-addressed weights are byte buffers, so
    // weights_tile describes them. The program hash holds only the setting, so every weight tensor's tile is checked
    // here, on cache hits too: a cached program would otherwise transpose a weight stored in normal tiles (or the
    // reverse). All or nothing, and the whole tile (faces and within them).
    const bool weights_tile_transposed =
        weight_pages.has_value()
            ? (weights_tile.has_value() && weights_tile->get_transpose_within_face())
            : (!gate_projs.empty() && gate_projs[0].tensor_spec().tile().get_transpose_within_face());
    if (!weight_pages.has_value()) {
        for (const auto& [name, weights] :
             std::initializer_list<std::pair<const char*, const std::vector<ttnn::Tensor>&>>{
                 {"gate_proj", gate_projs}, {"up_proj", up_projs}, {"down_proj", down_projs}}) {
            for (size_t e = 0; e < weights.size(); ++e) {
                const auto& tile = weights[e].tensor_spec().tile();
                // The factory sizes the weight CB pages with tt::tile_size, i.e. a 32x32 tile of 16x16 faces: a weight
                // in any other tile shape would not match those pages. Checked here so cache hits are covered too.
                TT_FATAL(
                    tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
                        tile.get_face_shape()[0] == tt::constants::FACE_HEIGHT &&
                        tile.get_face_shape()[1] == tt::constants::FACE_WIDTH,
                    "{}[{}] tile ({}) must be {}x{} with {}x{} faces",
                    name,
                    e,
                    tile,
                    tt::constants::TILE_HEIGHT,
                    tt::constants::TILE_WIDTH,
                    tt::constants::FACE_HEIGHT,
                    tt::constants::FACE_WIDTH);
                TT_FATAL(
                    tile.get_transpose_within_face() == weights_tile_transposed &&
                        tile.get_transpose_of_faces() == weights_tile_transposed,
                    "{}[{}] tile ({}) must be transposed like gate_proj[0]'s (transposed: {}): all weights share one "
                    "program",
                    name,
                    e,
                    tile,
                    weights_tile_transposed);
            }
        }
    }
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .m_tiles = m_tiles,
            .experts_per_chip = experts_per_chip,
            .x_is_row_major = x_is_row_major,
            .activation = activation,
            .fuse_bias = !gate_biases.empty(),
            .compute_kernel_config = compute_kernel_config,
            .min_active_tokens = min_active_tokens,
            .max_active_tokens = max_active_tokens,
            .l1_end = l1_end,
            .x_indexed = x_row_index.has_value(),
            .output_row_major = output.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            .zero_output_row = zero_output_row,
            .weights_tile_transposed = weights_tile_transposed,
            .weights_from_pages = weight_pages.has_value(),
            .gate_up_k_stride = gate_up_k_stride,
            .down_k_stride = down_k_stride,
            .weights_n_gate_up = weights_n_gate_up,
            .weights_n_down = weights_n_down,
            .weights_k_gate_up = weights_k_gate_up,
            .weights_k_down = weights_k_down,
            .weights_dtype = weights_dtype},
        OperationType::tensor_args_t{
            .x = x,
            .gate_projs = gate_projs,
            .up_projs = up_projs,
            .down_projs = down_projs,
            .counts = counts,
            .global_expert_idx_table = global_expert_idx_table,
            .output = output,
            .expert_region_offsets = expert_region_offsets,
            .gate_biases = gate_biases,
            .up_biases = up_biases,
            .down_biases = down_biases,
            .x_row_index = x_row_index,
            .weight_pages = weight_pages,
            .gate_up_weight_source = gate_up_weight_source,
            .up_weight_source = up_weight_source,
            .down_weight_source = down_weight_source});
}

}  // namespace ttnn::prim
