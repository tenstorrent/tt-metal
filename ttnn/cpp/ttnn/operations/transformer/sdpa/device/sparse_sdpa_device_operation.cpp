// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sparse_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/device.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <bit>
#include <cmath>
#include "ttnn/operations/transformer/sdpa/device/recipe/sdpa_recipe_program.hpp"

namespace ttnn::prim {

namespace {
// All input invariants the program hash does NOT key on, so they can vary while hitting the same cached
// program and must be re-checked on EVERY dispatch (miss AND hit). The hash keys only on q/indices shape+dtype,
// q's buffer type, and kv dtype+memory_config — NOT on tensor layout, padding, indices buffer type, q/indices
// sharding, the logical shape of a plain interleaved kv, cache_batch_idx (a dynamic runtime arg), or device
// placement. The accessors assume ROW_MAJOR, unpadded, interleaved q/indices (q in DRAM or L1, indices in DRAM), so
// a cache hit with a tiled/padded/sharded/L1-indices/off-device tensor would otherwise run on wrong assumptions. K_DIM
// comes from q, whose shape IS hashed, so it is pinned. Shared by validate_on_program_cache_miss and _hit.
void validate_non_hashed(const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    const auto& q = t.q;
    const auto& kv = t.kv;
    const auto& idx = t.indices;
    TT_FATAL(
        q.device() == kv.device() && q.device() == idx.device(), "sparse_sdpa: all inputs must be on the same device");
    // The hashed worker grid must still fit the first subdevice of whatever manager is active now.
    auto* device = q.device();
    const auto subdevice_cores =
        device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().at(0));
    TT_FATAL(attrs.worker_core_grid.num_cores() > 0, "sparse_sdpa requires at least one TENSIX worker core");
    TT_FATAL(
        subdevice_cores.contains(attrs.worker_core_grid),
        "sparse_sdpa worker grid {} must be contained in the TENSIX cores {}",
        attrs.worker_core_grid,
        subdevice_cores);
    if (t.attention_sink.has_value()) {
        const auto& sink = t.attention_sink.value();
        TT_FATAL(
            sink.storage_type() == StorageType::DEVICE && sink.is_allocated(),
            "Attention sink tensor must be on device");
        TT_FATAL(sink.device() == q.device(), "Attention sink must be on the same device as Q");
        TT_FATAL(sink.dtype() == DataType::BFLOAT16, "Attention sink must be BF16");
        TT_FATAL(sink.layout() == Layout::ROW_MAJOR, "Attention sink must be ROW_MAJOR");
        TT_FATAL(sink.memory_config().buffer_type() == BufferType::DRAM, "Attention sink must be in DRAM");
        TT_FATAL(!sink.memory_config().is_sharded(), "Attention sink must be interleaved");
        TT_FATAL(
            sink.logical_shape() == ttnn::Shape({1, 1, 1, q.logical_shape()[1]}),
            "Attention sink must have shape [1, 1, 1, H] matching Q heads");
        TT_FATAL(sink.padded_shape() == sink.logical_shape(), "Attention sink must not be padded");
    }

    // q and indices: ROW_MAJOR, interleaved, unpadded (row-major paged-accessor assumptions). Indices live in
    // DRAM; q may also sit in L1, where the reader's per-(head, token) row reads don't wait on DRAM latency.
    TT_FATAL(
        q.memory_config().buffer_type() == BufferType::DRAM || q.memory_config().buffer_type() == BufferType::L1,
        "sparse_sdpa q must be in DRAM or L1");
    TT_FATAL(idx.memory_config().buffer_type() == BufferType::DRAM, "sparse_sdpa indices must be in DRAM");
    TT_FATAL(
        attrs.output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
            (attrs.output_mem_config.buffer_type() == BufferType::DRAM ||
             attrs.output_mem_config.buffer_type() == BufferType::L1),
        "sparse_sdpa output must be interleaved in DRAM or L1, got {}",
        attrs.output_mem_config);
    for (const Tensor* tp : {&q, &idx}) {
        TT_FATAL(tp->layout() == Layout::ROW_MAJOR, "sparse_sdpa q/indices must be ROW_MAJOR");
        TT_FATAL(!tp->memory_config().is_sharded(), "sparse_sdpa q/indices must be interleaved");
        TT_FATAL(tp->padded_shape() == tp->logical_shape(), "sparse_sdpa q/indices must not be padded");
    }
    // kv: ROW_MAJOR and unpadded; may be interleaved OR ND-sharded DRAM (the accessor resolves the per-page
    // bank/shard either way — kv's DRAM/shard layout is pinned via the hashed kv.memory_config(), its
    // ROW_MAJOR layout and padding are not).
    TT_FATAL(kv.memory_config().buffer_type() == BufferType::DRAM, "sparse_sdpa KV cache must be in DRAM");
    const uint32_t K_DIM = q.logical_shape()[3];
    const auto kvs = kv.logical_shape();
    if (attrs.has_paged_kv()) {
        // Paged latent cache: [max_blocks, 1, 32, K_DIM] BF16 TILE, one 32-token block per tile row; the user's blocks
        // [slot_block0, slot_block0 + blocks_per_seq) must lie inside it (slot_block0 changes without a recompile).
        const auto& paged = attrs.paged_kv.value();
        TT_FATAL(kv.layout() == Layout::TILE, "sparse_sdpa paged_kv: the cache must be TILE");
        TT_FATAL(
            kvs.rank() == 4 && kvs[1] == 1 && kvs[2] == tt::constants::TILE_HEIGHT && kvs[3] == K_DIM,
            "sparse_sdpa paged_kv: the cache must be [max_blocks, 1, {}, {}] (got {})",
            tt::constants::TILE_HEIGHT,
            K_DIM,
            kvs);
        TT_FATAL(
            paged.blocks_per_seq > 0 && paged.slot_block0 + paged.blocks_per_seq <= kvs[0],
            "sparse_sdpa paged_kv: blocks [{}, {}) outside the cache's {} blocks",
            paged.slot_block0,
            paged.slot_block0 + paged.blocks_per_seq,
            kvs[0]);
        return;
    }
    TT_FATAL(kv.layout() == Layout::ROW_MAJOR, "sparse_sdpa KV cache must be ROW_MAJOR");
    TT_FATAL(kv.padded_shape() == kv.logical_shape(), "sparse_sdpa KV cache must not be padded");
    // kv is [B,1,T,K_DIM]: B == 1 normally; when indexed (cache_batch_idx set) B is the cache's batch slots
    // and cache_batch_idx selects one. q is always batch-1, so the selected slot serves the whole query.
    const uint32_t expected_kv_width =
        attrs.has_scaled_kv() ? ::sparse_sdpa::packed_kv_payload_bytes(K_DIM, attrs.v_dim) : K_DIM;
    TT_FATAL(
        kvs.rank() == 4 && kvs[1] == 1 && kvs[3] == expected_kv_width,
        "kv must be [B,1,T,{}] (got {})",
        expected_kv_width,
        kvs);
    TT_FATAL(kvs[2] > 0, "kv T (cache length) must be > 0");
    const uint32_t B = kvs[0];
    if (attrs.cache_batch_idx.has_value()) {
        TT_FATAL(
            attrs.cache_batch_idx.value() < B,
            "cache_batch_idx ({}) must be < kv batch slots ({})",
            attrs.cache_batch_idx.value(),
            B);
    } else {
        TT_FATAL(B == 1, "kv batch must be 1 unless cache_batch_idx is set (got {})", B);
    }
}
}  // namespace

void SparseSDPAOperation::validate_on_program_cache_hit(const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    validate_non_hashed(attrs, t);
}

void SparseSDPAOperation::validate_on_program_cache_miss(const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    const auto& q = t.q;
    const auto& kv = t.kv;
    const auto& idx = t.indices;

    TT_FATAL(q.device()->arch() == tt::ARCH::BLACKHOLE, "sparse_sdpa is Blackhole-only");

    // dtypes. q and kv may each be bf16 or fp8_e4m3 — fp8 halves that input's K/Q-gather bytes; the reader
    // gathers it row-major and compute tilizes fp8 -> bfp8_b (near-lossless, also halves the L1).
    // fp8 inputs run on a 32-bit DEST (the unpack-to-dest path) and accept every precision but FAST; enforced below.
    const bool kv_is_fp8 = (kv.dtype() == DataType::FP8_E4M3);
    const bool q_is_fp8 = (q.dtype() == DataType::FP8_E4M3);
    TT_FATAL(q.dtype() == DataType::BFLOAT16 || q_is_fp8, "q must be bf16 or fp8_e4m3");
    TT_FATAL(kv.dtype() == DataType::BFLOAT16 || kv_is_fp8, "kv must be bf16 or fp8_e4m3");
    switch (attrs.kv_format) {
        case transformer::SparseKVFormat::BF16:
            TT_FATAL(kv.dtype() == DataType::BFLOAT16, "BF16 sparse KV format requires bfloat16 storage");
            break;
        case transformer::SparseKVFormat::FP8_E4M3:
            TT_FATAL(kv_is_fp8, "FP8_E4M3 sparse KV format requires fp8_e4m3 storage");
            break;
        case transformer::SparseKVFormat::SCALED_FP8:
            TT_FATAL(kv_is_fp8, "SCALED_FP8 sparse KV format requires fp8_e4m3 byte storage");
            break;
    }
    if (attrs.has_scaled_kv()) {
        TT_FATAL(
            attrs.v_dim % ::sparse_sdpa::SCALE_BLOCK_WIDTH == 0,
            "scaled KV v_dim must be divisible by {}",
            ::sparse_sdpa::SCALE_BLOCK_WIDTH);
        TT_FATAL(
            ::sparse_sdpa::scaled_kv_rope_offset_is_aligned(attrs.v_dim),
            "scaled KV scale/RoPE boundary must be {}-byte aligned (got v_dim={})",
            ::sparse_sdpa::PACKED_FIELD_ADDRESS_UNIT_BYTES,
            attrs.v_dim);
    }
    TT_FATAL(idx.dtype() == DataType::UINT32, "indices must be uint32");
    if (attrs.has_paged_kv()) {
        const auto& paged = attrs.paged_kv.value();
        TT_FATAL(
            attrs.kv_format == transformer::SparseKVFormat::BF16 && q.dtype() == DataType::BFLOAT16,
            "sparse_sdpa paged_kv: BF16 q and cache only");
        TT_FATAL(
            !attrs.has_indexed_kv_cache() && !attrs.has_block_cyclic() && !t.attention_sink.has_value(),
            "sparse_sdpa paged_kv: no cache_batch_idx, block-cyclic layout or attention sink");
        TT_FATAL(
            paged.pool > 0 && tt::constants::FACE_HEIGHT % paged.pool == 0 && attrs.k_chunk_size % paged.pool == 0,
            "sparse_sdpa paged_kv: pool ({}) must divide a {}-row tile face and k_chunk_size ({})",
            paged.pool,
            tt::constants::FACE_HEIGHT,
            attrs.k_chunk_size);
    }

    const auto qs = q.logical_shape();
    const auto is = idx.logical_shape();
    TT_FATAL(qs.rank() == 4 && qs[0] == 1, "q must be [1,H,S,K_DIM]");
    const uint32_t H = qs[1];
    const uint32_t S = qs[2];
    const uint32_t K_DIM = qs[3];  // head dim, taken from the tensor (not hardcoded)
    // H heads map to H/TILE_HEIGHT query tile-rows (compute processes them in DST-sized groups, so DST
    // doesn't cap H). The upper bound is the per-core L1 budget — the flash state (out/max/sum) and Q both
    // scale with H — so a too-large H simply fails CB allocation at program creation rather than here.
    constexpr uint32_t tile_h = tt::constants::TILE_HEIGHT;
    TT_FATAL(H % tile_h == 0 && H >= tile_h, "sparse_sdpa: H must be a multiple of {} (got {})", tile_h, H);
    // Validate v_dim before validate_non_hashed derives the packed mixed-format row width. In particular,
    // reject v_dim > K_DIM before the unsigned RoPE-width subtraction.
    TT_FATAL(attrs.v_dim > 0 && attrs.v_dim <= K_DIM, "v_dim must be in (0, K_DIM={}] (got {})", K_DIM, attrs.v_dim);
    TT_FATAL(
        attrs.v_dim % tt::constants::TILE_WIDTH == 0,
        "v_dim must be a multiple of {} (got {})",
        tt::constants::TILE_WIDTH,
        attrs.v_dim);
    TT_FATAL(
        K_DIM % tt::constants::TILE_WIDTH == 0,
        "K_DIM (q/kv last dim) must be a multiple of {} (got {})",
        tt::constants::TILE_WIDTH,
        K_DIM);
    // All non-hashed invariants (q/indices/kv layout+memory+padding, kv shape, cache_batch_idx, same-device).
    // kv may be oversized: a persistent max-size cache whose logical T far exceeds the keys any query attends
    // to. No valid-length bound is needed — reads are index-driven (indices < populated length, sentinels mark
    // unused slots), so the unpopulated suffix is never addressed.
    validate_non_hashed(attrs, t);
    // Block-cyclic remap: indices are natural positions; the kernel maps them to physical pages with sp and
    // chunk_local. seq_len_local = T/sp and slabs = seq_len_local/chunk_local must be integral. (sp and
    // chunk_local were already resolved+cross-checked at the ttnn entry; these are the device-side backstops.)
    // Miss-only is sufficient: sp, chunk_local AND T are all folded into the program hash (see
    // compute_program_hash), so a cache HIT has identical values already validated by the miss that built it.
    if (attrs.has_block_cyclic()) {
        const auto& bc = attrs.block_cyclic.value();
        const uint32_t T = kv.logical_shape()[2];
        TT_FATAL(bc.sp > 0, "block_cyclic.sp must be > 0");
        TT_FATAL(bc.chunk_local > 0, "block_cyclic.chunk_local must be > 0");
        TT_FATAL(T % bc.sp == 0, "kv length T ({}) must be divisible by block_cyclic.sp ({})", T, bc.sp);
        TT_FATAL(
            (T / bc.sp) % bc.chunk_local == 0,
            "seq_len_local (T/sp = {}) must be divisible by block_cyclic.chunk_local ({})",
            T / bc.sp,
            bc.chunk_local);
    }
    TT_FATAL(is.rank() == 4 && is[0] == 1 && is[1] == 1 && is[2] == S, "indices must be [1,1,S,TOPK]");
    const uint32_t TOPK = is[3];
    TT_FATAL(S > 0 && TOPK > 0, "S/TOPK must be > 0");

    // k_chunk_size: multiple of the tile width (it tiles the key axis), divides TOPK
    constexpr uint32_t tile_w = tt::constants::TILE_WIDTH;
    TT_FATAL(
        attrs.k_chunk_size >= tile_w && attrs.k_chunk_size % tile_w == 0,
        "k_chunk_size must be a multiple of {} (got {})",
        tile_w,
        attrs.k_chunk_size);
    TT_FATAL(TOPK % attrs.k_chunk_size == 0, "k_chunk_size must divide TOPK");
    TT_FATAL(attrs.scale > 0.0f, "scale must be > 0");

    // Row-byte alignment: each Q/K/index/output row is a DRAM page the reader DMAs from / the writer DMAs
    // to (and tensors are unpadded, so the page == one row). The row byte count must be a multiple of the
    // DRAM access alignment; that also covers the in-L1 row offsets (DRAM alignment >= L1 alignment).
    // Each Q/K row is one DRAM page in its native dtype (fp8 -> 1 byte, bf16 -> 2). The output is BF16
    // (compute_output_specs).
    const uint32_t dram_align = tt::tt_metal::experimental::get_device_properties(*q.device()).dram_alignment();
    TT_FATAL((K_DIM * q.element_size()) % dram_align == 0, "Q row bytes must be {}B aligned", dram_align);
    if (!attrs.has_scaled_kv()) {
        TT_FATAL(
            (kv.logical_shape()[3] * kv.element_size()) % dram_align == 0,
            "K row bytes must be {}B aligned",
            dram_align);
    }
    TT_FATAL((TOPK * idx.element_size()) % dram_align == 0, "indices row bytes must be {}B aligned", dram_align);
    TT_FATAL((attrs.v_dim * sizeof(uint16_t)) % dram_align == 0, "output row bytes must be {}B aligned", dram_align);

    // fp8 q/kv tilizes through a 32-bit dest (fp8 unpacks to fp32 in DEST, packs to bf16/bfp8), so the recipe runs on
    // one (sparse_policy). FAST is not offered: its LoFi QK on the BF16 RoPE tiles of a real GLM-5.3 cache gave 17.8%
    // rel-L2 (STANDARD 3.6%, BALANCED 0.37%) for no time saved over STANDARD.
    TT_FATAL(
        !(kv_is_fp8 || q_is_fp8) || attrs.precision != transformer::SDPAPrecision::FAST,
        "sparse_sdpa: fp8 q/kv requires precision STANDARD, BALANCED or ACCURATE (FAST is not offered for fp8)");
    // The recipe exps fold the scale into FP32 coefficients and the key masks add -2^100 before it
    // (resolve_recipe_policy's bounds).
    TT_FATAL(
        std::isfinite(attrs.scale) && attrs.scale >= 0x1p-64f && attrs.scale <= 0x1p16f,
        "sparse_sdpa: scale must be finite and in [2^-64, 2^16], got {}",
        attrs.scale);
    ttnn::operations::transformer::sdpa::detail::require_recipe_sfploadmacro();
}

SparseSDPAOperation::spec_return_value_t SparseSDPAOperation::compute_output_specs(
    const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    auto shape = t.q.logical_shape();  // [1, H, S, K_DIM]
    shape[3] = attrs.v_dim;            // [1, H, S, v_dim]
    // BF16 output for BF16 and FP8 q alike: the normalized output packs to it through the output CB's untilize.
    // ROW_MAJOR and interleaved (DRAM or L1): the writer drains it with per-head-row paged noc writes through a
    // TensorAccessor.
    return tt::tt_metal::TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), attrs.output_mem_config));
}

SparseSDPAOperation::tensor_return_value_t SparseSDPAOperation::create_output_tensors(
    const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    return create_device_tensor(compute_output_specs(attrs, t), t.q.device());
}

ttsl::hash::hash_t SparseSDPAOperation::compute_program_hash(const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    // kv_format + dtypes + precision MUST be in the hash: q/kv may be bf16 or fp8_e4m3 (different CB
    // formats, row byte widths and fp32-dest/unpack modes), scaled FP8 changes row interpretation,
    // and the recipe changes the program. Same-shape-different-dtype (or -config) calls otherwise alias to one program
    // and the second silently reuses the first's kernel (wrong results).
    //
    // kv's shape is hashed ONLY when kv is sharded. For an INTERLEAVED kv the per-page address is
    // shape-independent (just page_id, page_size, num_banks), so T rides on the accessor's common runtime
    // args and may change without recompiling. For a SHARDED kv the per-page bank mapping derives from the
    // tensor shape (the shard-grid strides), which is baked into the accessor at create time and is NOT
    // re-emitted on a cache-hit fast path — so a sharded kv MUST recompile when its shape changes, else a hit
    // would reuse stale strides and read the wrong banks. (K_DIM is pinned via q's hashed shape regardless.)
    const auto inputs = SparseSDPAProgramFactory::input_hash(attrs, t);
    // The plan depends on the free L1 (live L1 tensors), which the inputs do not pin.
    const auto plan = SparseSDPAProgramFactory::select_plan(attrs, t, inputs);
    return ttsl::hash::hash_objects(inputs, plan.key(), plan.stage_pages, plan.block_shift);
}

ttsl::hash::hash_t SparseSDPAOperation::SparseSDPAProgramFactory::input_hash(
    const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    return tt::tt_metal::operation::hash_operation<SparseSDPAOperation>(
        std::bit_cast<uint32_t>(attrs.scale),
        attrs.v_dim,
        attrs.kv_format,
        attrs.k_chunk_size,
        attrs.precision,
        t.q.logical_shape(),
        t.q.dtype(),
        // q's buffer type: its TensorAccessor compile-time args differ between DRAM and L1.
        t.q.memory_config().buffer_type(),
        t.kv.dtype(),
        // kv.memory_config(): an ND-sharded kv produces different TensorAccessor compile-time args than an
        // interleaved one, so they must be distinct programs.
        t.kv.memory_config(),
        // kv.logical_shape() when sharded (see above) OR block-cyclic: the block-cyclic remap bakes its
        // T-dependent stride gap as a compile-time argument, so the cache length T must be in the hash (a
        // different cache size is a distinct program). A plain interleaved kv keeps T out of the hash by using
        // a sentinel shape, so changing only T does not recompile.
        (t.kv.memory_config().is_sharded() || attrs.has_block_cyclic()) ? t.kv.logical_shape() : tt::tt_metal::Shape{},
        // Only whether kv is indexed (not which slot): cache_batch_idx's VALUE is re-applied per dispatch
        // (see override_runtime_arguments), so indexing into a different slot reuses the same program.
        attrs.has_indexed_kv_cache(),
        // Block-cyclic remap configuration is compile-time; distinct sp/chunk_local/cache-size values produce
        // distinct programs (T is hashed above). No runtime remap arg.
        attrs.has_block_cyclic(),
        attrs.block_cyclic.has_value() ? attrs.block_cyclic->sp : 0u,
        attrs.block_cyclic.has_value() ? attrs.block_cyclic->chunk_local : 0u,
        t.indices.logical_shape(),
        t.indices.dtype(),
        t.attention_sink,
        attrs.worker_core_grid,
        // The writer's output accessor differs between DRAM and L1.
        attrs.output_mem_config,
        // Paged cache: the gather's form, the user's block count and the pool; slot_block0 is a runtime value.
        attrs.has_paged_kv(),
        attrs.has_paged_kv() ? attrs.paged_kv->blocks_per_seq : 0u,
        attrs.has_paged_kv() ? attrs.paged_kv->pool : 0u);
}

Tensor sparse_sdpa(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& indices,
    float scale,
    uint32_t v_dim,
    transformer::SparseKVFormat kv_format,
    uint32_t k_chunk_size,
    transformer::SDPAPrecision precision,
    std::optional<uint32_t> cache_batch_idx,
    std::optional<BlockCyclicLayout> block_cyclic,
    const std::optional<Tensor>& attention_sink,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    std::optional<transformer::SparsePagedKV> paged_kv) {
    using OperationType = ttnn::prim::SparseSDPAOperation;
    // Validated (non-empty, inside the first subdevice) in validate_non_hashed, on every dispatch.
    auto* device = q.device();
    const auto worker_core_grid = sub_core_grids.value_or(
        device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().at(0)));
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .scale = scale,
            .v_dim = v_dim,
            .kv_format = kv_format,
            .k_chunk_size = k_chunk_size,
            .precision = precision,
            .cache_batch_idx = cache_batch_idx,
            .block_cyclic = block_cyclic,
            .worker_core_grid = worker_core_grid,
            .output_mem_config = memory_config.value_or(tt::tt_metal::MemoryConfig{
                tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM}),
            .paged_kv = paged_kv,
        },
        OperationType::tensor_args_t{
            .q = q,
            .kv = kv,
            .indices = indices,
            .attention_sink = attention_sink,
        });
}

}  // namespace ttnn::prim
