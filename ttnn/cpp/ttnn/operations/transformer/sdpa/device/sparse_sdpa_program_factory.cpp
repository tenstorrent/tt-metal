// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sparse_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include <algorithm>
#include <iterator>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>  // preferred_noc_for_dram_read
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>  // NUM_CIRCULAR_BUFFERS
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>  // GetCommonRuntimeArgs (cache-hit in-place patch)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>  // corerange_to_cores
#include <array>
#include <cmath>
#include <bit>
#include <string>
#include <vector>

namespace ttnn::prim {

// Fixed CB id convention shared with the kernels.
// Flash/online-softmax keeps ping-pong (prev/cur) buffers for the running max, sum, and output.
enum SparseCB : uint32_t {
    cb_q_rm = 0,   // Q rows (row-major, reader -> compute tilize)
    cb_q_in,       // Q tiled [Sqt, DHt]
    cb_k_rm,       // K chunk rows (row-major)
    cb_k_in,       // K tiled [Skt,DHt], or scaled-cache latent [Skt,vDHt] in BFP8
    cb_neginf,     // all-(-inf) tile (writer-built once): bcast-added to fully-masked key tiles
    cb_mask_part,  // per-token partial-boundary mask tile (row 0: -inf for cols >= valid%32)
    cb_scale,      // reduce identity scaler (1 tile)
    cb_qk_im,      // scores [Sqt, Skt]
    cb_max_a,      // running max ping-pong [Sqt, 1]
    cb_max_b,
    cb_sum_a,  // running sum ping-pong [Sqt, 1]
    cb_sum_b,
    cb_out_a,  // running out ping-pong [Sqt, vDHt] (single-buffered for L1 accumulation)
    cb_out_b,
    cb_corr,            // exp(prev_max - cur_max) correction [Sqt, 1]
    cb_out_im,          // fixed pre-untilize copy of the final out [Sqt, vDHt]
    cb_out_rm,          // untilized row-major out (compute -> writer)
    cb_idx,             // reader-internal: one token's index row (uint32)
    cb_ctrl,            // reader -> compute: per-segment control_message (active chunk count is 0 for an empty HEAD)
    cb_col_identity,    // ones-in-col0 (writer-built): finalizes the partial row-sum via matmul_reduce
    cb_recip_scratch,   // 1-tile reciprocal scratch for normalize_row_streaming
    cb_kreq,            // reader->writer K-gather handoff (dual-NoC split)
    cb_kack,            // writer->reader ack that its half of the chunk landed in cb_k_rm
    cb_k_rope_rm,       // scaled FP8 only: format-only BF16 view of one packed row slab
    cb_k_scale_bcast,   // scaled FP8 only: per-row broadcast scale tiles (FP32, or FP16 with fused dequant)
    cb_k_latent_tile,   // scaled FP8 without fused dequant: one TILE_HEIGHT-row BFP8 latent slab
    cb_k_rope_tile,     // scaled FP8 only: one K chunk's BF16 RoPE tiles
    cb_attention_sink,  // persistent first-column vector: one sink scalar per head
    cb_sink_scratch,    // writer scratch for gathering sink scalars
    // split-K (sparse_sdpa_common.hpp seg_kind): this core's HEAD flash state out, the neighbour's HEAD state in
    cb_head_ready,  // compute -> writer: the HEAD state is in cb_out_b / cb_max_b / cb_sum_b
    cb_head_ack,    // writer -> compute: the HEAD state was sent, compute can pop it
    cb_recv_out,    // core i+1's HEAD state, NoC-written straight into these CBs' base
    cb_recv_max,
    cb_recv_sum,
    cb_merge_ctrl,  // writer -> compute: the neighbour's semaphore value (SPLIT_PARTIAL_*)
    cb_stage,       // this core's staged KV rows
    cb_zero_row,    // writer-only: one zero output row for the tokens past valid_tokens
    cb_count
};

namespace {

// Shapes and formats shared by make_cbs and create_descriptor.
struct OpDims {
    bool use_attention_sink;
    bool scaled_kv;
    // Fused FP8 dequant (one FPU pass for tilize x scale, see kernels/compute/sparse_sdpa_fused_dequant.hpp). The
    // attention-sink term is added to the row-sum unscaled, so the sink path keeps the two-pass dequant.
    bool fused_dequant;
    uint32_t H;             // head count, from the tensor (any multiple of TILE_HEIGHT)
    uint32_t S;             // query rows
    uint32_t valid_tokens;  // query rows [valid_tokens, S) get zero output rows
    uint32_t topk;          // indices per query row
    uint32_t k_dim;         // head dim, from the tensor (e.g. 576)
    uint32_t v_dim;         // V width (op arg; e.g. 512)
    uint32_t k_chunk;
    uint32_t DHt;
    uint32_t vDHt;
    uint32_t Skt;                // tiles per chunk along keys
    uint32_t Sqt;                // query tile-rows (32 heads each)
    uint32_t packed_page_bytes;  // scaled FP8 packed row stride (0 otherwise)
    tt::DataFormat q_df;         // native (row-major) Q format
    tt::DataFormat kv_df;        // native (row-major) KV format
};

OpDims op_dims(const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    const bool use_attention_sink = t.attention_sink.has_value();
    const bool scaled_kv = attrs.has_scaled_kv();
    const uint32_t H = t.q.logical_shape()[1];
    const uint32_t k_dim = t.q.logical_shape()[3];
    return OpDims{
        .use_attention_sink = use_attention_sink,
        .scaled_kv = scaled_kv,
        .fused_dequant = scaled_kv && !use_attention_sink,
        .H = H,
        .S = t.q.logical_shape()[2],
        .valid_tokens = attrs.valid_tokens == 0 ? t.q.logical_shape()[2] : attrs.valid_tokens,
        .topk = t.indices.logical_shape()[3],
        .k_dim = k_dim,
        .v_dim = attrs.v_dim,
        .k_chunk = attrs.k_chunk_size,
        .DHt = k_dim / TILE_WIDTH,
        .vDHt = attrs.v_dim / TILE_WIDTH,
        .Skt = attrs.k_chunk_size / TILE_WIDTH,
        .Sqt = H / TILE_HEIGHT,
        .packed_page_bytes = scaled_kv ? static_cast<uint32_t>(t.kv.mesh_buffer().aligned_page_size()) : 0u,
        .q_df = tt::tt_metal::datatype_to_dataformat_converter(t.q.dtype()),
        .kv_df = tt::tt_metal::datatype_to_dataformat_converter(t.kv.dtype()),
    };
}

// K tilize helpers (kernels/sparse_sdpa_common.hpp k_helper): one idle core per attended token (cores past the S
// one-token cores) gathers and tilizes its K chunks; the attending core only computes. Modes 2 and 4 also split the V
// columns of each attended token over that many cores (32-key chunks, q's zero prefix covering V); a split that does
// not fit falls back to the largest that does.
struct HelperPlan {
    bool on = false;
    bool pull = false;  // the partners read their tiles from the helper (else the helper writes them)
    bool pair = false;  // two helpers per attended token take alternate chunks (pull only)
    uint32_t v_split = 1;
    // A token's V parts 1.. and helpers are its aux cores: packed after the S token cores, or in the token's grid
    // column on the rows past them so the tokens' tile pulls do not share NoC links (one rectangle, row-major cores).
    uint32_t aux_base = 0;    // core index of token 0's aux slot 0
    uint32_t aux_stride = 0;  // cores between a token's aux slots

    uint32_t part_core(uint32_t token, uint32_t part) const {
        return part == 0 ? token : aux_base + (part - 1) * aux_stride + token;
    }
    uint32_t helper_core(uint32_t token, uint32_t index) const { return part_core(token, v_split + index); }
    // Chunks the K buffers hold, so that the gather, the tilize and the forward overlap.
    uint32_t k_rm_chunks() const { return on ? 2 : 1; }
    uint32_t k_in_chunks() const { return pull ? ::sparse_sdpa::k_helper::PULL_K_SLOTS : k_rm_chunks(); }
};

HelperPlan select_helpers(const SparseSDPAParams& attrs, const OpDims& d) {
    namespace kh = ::sparse_sdpa::k_helper;
    using ::sparse_sdpa::measurement_env;
    const uint32_t flags = std::max(attrs.k_tilize_helpers, measurement_env("SPARSE_SDPA_TILIZE_HELPERS"));
    const uint32_t mode = flags & (kh::PAIR_FLAG - 1);
    const uint32_t num_cores = attrs.worker_core_grid.num_cores();
    const uint32_t valid = d.valid_tokens;
    HelperPlan plan;
    plan.on = mode != 0 && !d.scaled_kv && d.S < num_cores && num_cores >= d.S + valid;
    if (!plan.on) {
        return plan;
    }
    plan.pull = measurement_env("SPARSE_SDPA_HELPER_PUSH") == 0;
    if (d.Skt == 1 && attrs.q_zero_prefix >= d.v_dim) {
        for (const uint32_t split : {2u, 4u}) {
            if (mode >= split && d.vDHt % split == 0 && num_cores >= d.S + split * valid) {
                plan.v_split = split;
            }
        }
    }
    plan.pair = (flags & kh::PAIR_FLAG) != 0 && plan.pull && num_cores >= d.S + (plan.v_split + 1) * valid;

    const uint32_t aux_per_token = plan.v_split + (plan.pair ? 1u : 0u);
    const auto& ranges = attrs.worker_core_grid.ranges();
    const uint32_t grid_width = ranges.size() == 1 ? ranges.front().grid_size().x : 0u;
    const uint32_t first_free_row = grid_width == 0 ? 0u : tt::div_up(d.S, grid_width) * grid_width;
    const bool column_aux = grid_width != 0 && valid <= grid_width &&
                            first_free_row + aux_per_token * grid_width <= num_cores &&
                            measurement_env("SPARSE_SDPA_HELPER_PACKED") == 0;
    plan.aux_base = column_aux ? first_free_row : d.S;
    plan.aux_stride = column_aux ? grid_width : valid;
    return plan;
}

// One core's part in the K tilize helpers; the other cores by index in the op's core order.
struct CoreRole {
    ::sparse_sdpa::k_helper::Role role = ::sparse_sdpa::k_helper::NONE;
    uint32_t token = 0;
    std::array<uint32_t, ::sparse_sdpa::k_helper::MAX_PARTNERS> partners{};  // fed: its helper; helper: the fed cores
    uint32_t num_partners = 0;
    uint32_t pair = 0;        // fed: the second helper of a pair
    uint32_t pair_index = 0;  // helper: its index in the pair
    uint32_t v_offset = 0;    // fed: first V tile of its output columns
};

std::vector<CoreRole> core_roles(const HelperPlan& plan, const OpDims& d, uint32_t num_cores) {
    namespace kh = ::sparse_sdpa::k_helper;
    std::vector<CoreRole> roles(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        roles[i].partners.fill(i);  // unused slots: the core itself
        roles[i].pair = i;
    }
    for (uint32_t token = 0; plan.on && token < d.valid_tokens; ++token) {
        for (uint32_t part = 0; part < plan.v_split; ++part) {
            CoreRole& fed = roles[plan.part_core(token, part)];
            fed.role = kh::FED;
            fed.token = token;
            fed.partners[0] = plan.helper_core(token, 0);
            fed.num_partners = 1;
            fed.v_offset = part * (d.vDHt / plan.v_split);
            if (plan.pair) {
                fed.pair = plan.helper_core(token, 1);
            }
        }
        for (uint32_t index = 0; index < (plan.pair ? kh::PAIR : 1u); ++index) {
            CoreRole& helper = roles[plan.helper_core(token, index)];
            helper.role = kh::HELPER;
            helper.token = token;
            helper.num_partners = plan.v_split;
            helper.pair_index = index;
            for (uint32_t part = 0; part < plan.v_split; ++part) {
                helper.partners[part] = plan.part_core(token, part);
            }
        }
    }
    return roles;
}

// The CB list (fixed ids = SparseCB enum; descriptor insertion order is irrelevant). select_plan sizes each candidate
// plan's L1 footprint from this same list.
tt::tt_metal::ProgramDescriptor::CBDescriptors make_cbs(
    const SparseSDPAParams& attrs,
    const SparseSDPAInputs& t,
    bool split_k,
    uint32_t k_slabs,
    uint32_t stage_pages = 0) {
    tt::tt_metal::ProgramDescriptor::CBDescriptors cbs;
    const OpDims d = op_dims(attrs, t);
    const HelperPlan helpers = select_helpers(attrs, d);
    const uint32_t Sqt = d.Sqt, Skt = d.Skt, DHt = d.DHt, vDHt = d.vDHt;

    constexpr tt::DataFormat bf = tt::DataFormat::Float16_b;
    constexpr tt::DataFormat fp32 = tt::DataFormat::Float32;
    constexpr uint32_t tile_bytes = tt::tile_size(bf);  // 2048
    const uint32_t scale_blocks = ::sparse_sdpa::scale_block_count(d.v_dim);
    // K and Q are read row-major in their native dtype (cb_k_rm / cb_q_rm) and tilized by compute. FP8 (and the
    // scaled cache's FP8 latent) tilizes into BFP8 (near-lossless, PCC 0.99998): it halves cb_k_in / cb_q_in L1 and
    // cheapens both matmuls (the HW within-face transpose works on block-float). BF16 stays BF16.
    const bool kv_is_fp8 = d.kv_df == tt::DataFormat::Fp8_e4m3;
    const tt::DataFormat k_in_df = (d.scaled_kv || kv_is_fp8) ? tt::DataFormat::Bfp8_b : bf;
    const uint32_t k_in_tile_bytes = tt::tile_size(k_in_df);
    const uint32_t k_in_width_tiles = d.scaled_kv ? vDHt : DHt;
    const tt::DataFormat q_in_df = d.q_df == tt::DataFormat::Fp8_e4m3 ? tt::DataFormat::Bfp8_b : bf;
    const auto& core_grid = attrs.worker_core_grid;
    const auto cb = [&](uint32_t id, uint32_t page_size, uint32_t num_pages, tt::DataFormat df) {
        cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = page_size * num_pages,
            .core_ranges = core_grid,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id), .data_format = df, .page_size = page_size}}},
        });
    };
    // Q rows and the untilized output move one 32-head block at a time (the reader pushes, and the writer drains,
    // TILE_HEIGHT rows per block), so each holds a single block rather than all H heads.
    cb(cb_q_rm, d.k_dim * t.q.element_size(), tt::constants::TILE_HEIGHT, d.q_df);
    cb(cb_q_in, tt::tile_size(q_in_df), Sqt * DHt, q_in_df);
    if (d.scaled_kv) {
        // One allocation of k_slabs 32-row slabs with an owning FP8 FIFO and a format-only BF16 RoPE alias. Both
        // use the physical packed-page stride. Only cb_k_rm advances FIFO state; compute derives the alias read
        // pointer from the owner before reading RoPE, so the alias cannot drift at the ring wrap. With a whole
        // chunk of slabs the reader gathers the next chunk while compute runs QK, softmax and PV on this one.
        cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = d.packed_page_bytes * tt::constants::TILE_HEIGHT * k_slabs,
            .core_ranges = core_grid,
            .format_descriptors = {{
                tt::tt_metal::CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(cb_k_rm),
                    .data_format = d.kv_df,
                    .page_size = d.packed_page_bytes},
                tt::tt_metal::CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(cb_k_rope_rm),
                    .data_format = bf,
                    .page_size = d.packed_page_bytes},
            }},
        });
    } else {
        cb(cb_k_rm, d.k_dim * t.kv.element_size(), d.k_chunk * helpers.k_rm_chunks(), d.kv_df);
    }
    cb(cb_k_in, k_in_tile_bytes, Skt * k_in_width_tiles * helpers.k_in_chunks(), k_in_df);
    cb(cb_neginf, tile_bytes, 1, bf);
    cb(cb_mask_part, tile_bytes, 1, bf);
    cb(cb_scale, tile_bytes, 1, bf);
    cb(cb_qk_im, tile_bytes, Sqt * Skt, bf);
    cb(cb_max_a, tile_bytes, Sqt, bf);
    cb(cb_max_b, tile_bytes, Sqt, bf);
    cb(cb_sum_a, tile_bytes, Sqt, bf);
    cb(cb_sum_b, tile_bytes, Sqt, bf);
    cb(cb_out_a, tile_bytes, Sqt * vDHt, bf);
    cb(cb_out_b, tile_bytes, Sqt * vDHt, bf);
    cb(cb_corr, tile_bytes, Sqt, bf);
    if (d.use_attention_sink) {
        // Only the sink path's normalize writes tiles here (then untilizes them); otherwise it packs row-major
        // output straight from DEST.
        cb(cb_out_im, tile_bytes, Sqt * vDHt, bf);
    }
    cb(cb_out_rm, tile_bytes, vDHt, bf);
    cb(cb_idx, d.topk * t.indices.element_size(), 1, bf);
    cb(cb_ctrl, ::sparse_sdpa::control_message::PAGE_BYTES, ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, bf);
    cb(cb_col_identity, tile_bytes, 1, bf);
    cb(cb_recip_scratch, tile_bytes, 1, bf);
    cb(cb_kreq, ::sparse_sdpa::gather_request::PAGE_BYTES, ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, bf);
    cb(cb_kack, ::sparse_sdpa::ACK_PAGE_BYTES, ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, bf);
    if (d.scaled_kv) {
        const uint32_t scale_pages = scale_blocks * k_slabs;  // one slab of scale tiles per K slab
        if (d.fused_dequant) {
            // FP16 scale tiles. Declared UInt16: the JIT rejects an FP16 (A-exponent) CB next to the BF16 ones, and
            // compute reprograms srcB to Float16 for the fused multiply.
            cb(cb_k_scale_bcast, tt::tile_size(tt::DataFormat::UInt16), scale_pages, tt::DataFormat::UInt16);
        } else {
            cb(cb_k_scale_bcast, tt::tile_size(fp32), scale_pages, fp32);
            cb(cb_k_latent_tile, k_in_tile_bytes, vDHt, tt::DataFormat::Bfp8_b);
        }
        cb(cb_k_rope_tile, tile_bytes, Skt * (DHt - vDHt), bf);
    }
    if (d.use_attention_sink) {
        cb(cb_attention_sink, tile_bytes, Sqt, bf);
        cb(cb_sink_scratch, d.H * sizeof(uint16_t), 1, bf);
    }
    if (split_k) {
        // Split-K merge state: core i+1's HEAD state in, the merge scratch, and the HEAD send handshake.
        cb(cb_recv_out, tile_bytes, Sqt * vDHt, bf);
        for (uint32_t id : {cb_recv_max, cb_recv_sum}) {
            cb(id, tile_bytes, Sqt, bf);
        }
        cb(cb_merge_ctrl, ::sparse_sdpa::control_message::PAGE_BYTES, 1, bf);
        for (uint32_t id : {cb_head_ready, cb_head_ack}) {
            cb(id, ::sparse_sdpa::ACK_PAGE_BYTES, 1, bf);
        }
    }
    if (stage_pages > 0) {
        cb(cb_stage, d.packed_page_bytes, stage_pages, d.kv_df);  // staging metadata, then the rows
    }
    if (d.valid_tokens < d.S) {
        // One BF16 output row plus the slack to start it at a DRAM-aligned L1 address.
        cb(cb_zero_row, d.v_dim * sizeof(uint16_t) + ::sparse_sdpa::ZERO_ROW_ALIGNMENT, 1, bf);
    }
    return cbs;
}

// The KV staging layout's alignments (kv_stage::Alignment), also passed to the reader and writer.
::sparse_sdpa::kv_stage::Alignment stage_alignment(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto props = tt::tt_metal::experimental::get_device_properties(device);
    return {props.node_local_mem_alignment(), props.dram_alignment()};
}

// CB bytes of a program, each CB rounded up as ProgramImpl::allocate_circular_buffers places it (at the DRAM
// alignment, not the L1 one).
uint64_t cb_footprint(const tt::tt_metal::ProgramDescriptor::CBDescriptors& cbs, uint64_t cb_align) {
    uint64_t bytes = 0;
    for (const auto& c : cbs) {
        bytes += (c.total_size + cb_align - 1) / cb_align * cb_align;
    }
    return bytes;
}

// KV staging: L1 left unused below the lowest L1 tensor, and the step its page count is rounded down to (both keep
// the program, a cache key, unchanged when that tensor moves a little).
constexpr uint64_t STAGE_L1_HEADROOM_BYTES = 16 * 1024;
constexpr uint32_t STAGE_PAGE_STEP = 32;
// Staged rows worth a shallower K FIFO: misses stall the gathers far more than a shallower FIFO costs.
constexpr uint32_t STAGE_MIN_ROWS = 16 * 1024;
// A cache this many times longer than the staged rows favors a shallower K FIFO staging twice the blocks.
constexpr uint32_t LONG_CACHE_FACTOR = 8;

}  // namespace

SparseSDPAOperation::SparseSDPAProgramFactory::Plan SparseSDPAOperation::SparseSDPAProgramFactory::select_plan(
    const SparseSDPAParams& attrs, const SparseSDPAInputs& t) {
    // Split-K: deal (token, chunk) units contiguously over the cores when whole tokens do not divide evenly. GLM per
    // chip has 160 query rows: on 96 cores the whole-token split leaves 64 cores with 2 tokens and 32 with 1
    // (makespan 2 tokens); split-K gives every core 26-27 of the 2560 chunk units (1.67 tokens). Merges are pairwise
    // between neighbouring cores, at most one per core (needs Sqt <= 4 so a merge fits DST once).
    const uint32_t S = t.q.logical_shape()[2];
    const uint32_t Sqt = t.q.logical_shape()[1] / tt::constants::TILE_HEIGHT;
    const uint32_t n_chunks = t.indices.logical_shape()[3] / attrs.k_chunk_size;
    const uint32_t num_cores = attrs.worker_core_grid.num_cores();
    // BF16 and plain FP8 KV: split-K only when every token gets two cores (2S <= cores); with more rows it was
    // slower in most measured shapes. Zero-row tokens and K tilize helpers keep whole tokens per core.
    const OpDims dims = op_dims(attrs, t);
    const bool whole_tokens = dims.valid_tokens < S || select_helpers(attrs, dims).on;
    const bool split_k_ok = !whole_tokens && !t.attention_sink.has_value() && Sqt <= 4 && n_chunks > 1 &&
                            (attrs.has_scaled_kv() || 2 * S <= num_cores);
    Plan plan{.split_k = split_k_ok && S > num_cores && (S % num_cores) != 0, .num_used = num_cores};
    // Small S (fewer query rows than cores, e.g. GLM chunk 1024/2048: 32/64 rows per chip on 96 cores): the
    // whole-token split leaves most cores idle at one token-time (~330 us, compute-bound). Deal the (token, chunk)
    // units over `num_used` <= min(num_cores, 2S) cores instead, so every token straddles at most two neighbouring
    // cores and the existing pairwise HEAD -> TAIL merge applies unchanged: every core range must start at a token
    // boundary or run to one (no range strictly inside a token). num_used is the largest such count; S=32 -> 64
    // cores (half a token each), S=64 on 96 cores -> 96 (2/3).
    if (split_k_ok && S < num_cores) {
        const uint64_t units = static_cast<uint64_t>(S) * n_chunks;
        const auto valid = [&](uint32_t m) {
            for (uint32_t i = 0; i < m; ++i) {
                const uint64_t b0 = units * i / m, b1 = units * (i + 1) / m;
                if (b1 == b0 || (b0 % n_chunks != 0 && b1 < (b0 / n_chunks + 1) * n_chunks)) {
                    return false;
                }
            }
            return true;
        };
        for (uint32_t m = std::min<uint32_t>(num_cores, 2 * S); m > S; --m) {
            if (valid(m)) {
                plan = Plan{.split_k = true, .num_used = m};
                break;
            }
        }
    }
    // The free L1 already excludes an L1 output: the op's outputs are allocated before its program is hashed or built.
    const uint64_t free_l1 = ttnn::operations::data_movement::get_max_l1_space(t.q);
    const uint64_t cb_align = t.q.device()->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
    const auto footprint = [&](bool split_k, uint32_t k_slabs) {
        return cb_footprint(make_cbs(attrs, t, split_k, k_slabs), cb_align);
    };
    // Scaled KV needs at least two 32-row slabs for double buffering.
    const uint32_t min_slabs = attrs.has_scaled_kv() ? ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH : 0u;
    // Keep the whole-token split when the merge CBs do not fit in the free L1 (e.g. large H with large k_chunk).
    if (plan.split_k && footprint(true, min_slabs) > free_l1) {
        plan = Plan{.split_k = false, .num_used = num_cores};
    }
    plan.k_slabs = min_slabs;
    if (!attrs.has_scaled_kv()) {
        return plan;
    }
    // KV staging (kv_stage in sparse_sdpa_common.hpp) takes the L1 left after the op's other CBs (scaled FP8 kv, in
    // the picks' logical rows, so block-cyclic caches stage too). The copy reads runs of one DRAM bank's consecutive
    // pages, so kv must be interleaved; staging is skipped when the cache or the L1 holds no whole block, or when the
    // grid is more worker rectangles than one hardware multicast covers (the staging plan is multicast to every core).
    namespace ks = ::sparse_sdpa::kv_stage;
    const bool bc = attrs.has_block_cyclic();
    const uint32_t chunk_local = bc ? attrs.block_cyclic->chunk_local : 0;
    const uint32_t banks = t.kv.device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    // kv's rows: the cache, or a dispatch buffer's capacity (at least the rows the picks span).
    const uint32_t kv_rows = t.kv.logical_shape()[2];
    const uint32_t shift = ks::block_shift(kv_rows);
    const bool can_stage =
        !t.kv.memory_config().is_sharded() &&
        attrs.worker_core_grid.merge_ranges().ranges().size() <= dataflow_kernel_lib::MAX_MCAST_RECTANGLES &&
        ks::supported(bc, chunk_local, banks) && (kv_rows >> shift) > 0;
    const uint32_t slot_bytes = dims.packed_page_bytes;
    const uint32_t run = ks::run_rows(bc, chunk_local, banks);
    const auto stage_align = stage_alignment(*t.q.device());
    const auto blocks_for = [&](uint32_t stage_pages) {
        return ks::cap_blocks(stage_pages, slot_bytes, num_cores, run, stage_align, shift);
    };
    // Staging pages beside a K FIFO whose plan has this L1 footprint (0: no staging).
    const auto stage_pages_for = [&](uint64_t used) {
        const uint64_t reserved = used + STAGE_L1_HEADROOM_BYTES + cb_align;
        const auto pages = static_cast<uint32_t>(free_l1 > reserved ? (free_l1 - reserved) / slot_bytes : 0);
        const uint32_t stage_pages = pages / STAGE_PAGE_STEP * STAGE_PAGE_STEP;
        return can_stage && blocks_for(stage_pages) > 0 ? stage_pages : 0u;
    };
    // Staged blocks worth a shallower K FIFO: STAGE_MIN_ROWS (at least one block), or every block of a smaller cache
    // (none when the cache cannot be staged).
    const uint32_t want = can_stage ? std::min(std::max(STAGE_MIN_ROWS >> shift, 1u), kv_rows >> shift) : 0u;
    // The K FIFO depths that fit beside Q and output, deepest first, with the staging beside each: the halvings of the
    // chunk that divide it, then min_slabs (also the fallback when no deeper FIFO fits). The dequant group divides both
    // chunk and FIFO depth.
    struct Depth {
        uint32_t slabs, stage_pages, blocks;
    };
    std::vector<Depth> depths;
    const auto add_depth = [&](uint32_t slabs, bool fallback) {
        const uint64_t used = footprint(plan.split_k, slabs);
        if (fallback || used <= free_l1) {
            const uint32_t stage_pages = stage_pages_for(used);
            depths.push_back({slabs, stage_pages, blocks_for(stage_pages)});
        }
    };
    const uint32_t chunk_slabs = attrs.k_chunk_size / tt::constants::TILE_HEIGHT;
    for (uint32_t slabs = chunk_slabs; slabs > min_slabs; slabs /= 2) {
        if (chunk_slabs % slabs == 0) {
            add_depth(slabs, false);
        }
    }
    add_depth(min_slabs, true);
    // The deepest FIFO, unless a shallower one stages `want` blocks. On a long cache a FIFO with room for few staged
    // blocks loses to the next shallower one with room for at least twice as many: step once when the cache is over
    // LONG_CACHE_FACTOR times the rows it stages.
    const auto met = std::find_if(depths.begin(), depths.end(), [&](const Depth& d) { return d.blocks >= want; });
    auto chosen = met != depths.end() ? met : depths.begin();
    if (met != depths.end() && std::next(met) != depths.end() && met->blocks > 0 &&
        std::next(met)->blocks >= 2 * met->blocks && kv_rows > LONG_CACHE_FACTOR * (met->blocks << shift)) {
        chosen = std::next(met);
    }
    plan.k_slabs = chosen->slabs;
    plan.stage_pages = chosen->stage_pages;
    plan.block_shift = plan.stage_pages > 0 ? shift : 0u;
    return plan;
}

tt::tt_metal::ProgramDescriptor SparseSDPAOperation::SparseSDPAProgramFactory::create_descriptor(
    const SparseSDPAParams& attrs, const SparseSDPAInputs& t, Tensor& output) {
    tt::tt_metal::ProgramDescriptor desc;

    const OpDims d = op_dims(attrs, t);
    const uint32_t H = d.H, S = d.S, topk = d.topk, k_dim = d.k_dim, v_dim = d.v_dim, k_chunk = d.k_chunk;
    const uint32_t DHt = d.DHt, vDHt = d.vDHt, Skt = d.Skt, Sqt = d.Sqt, packed_page_bytes = d.packed_page_bytes;
    const auto use_attention_sink = static_cast<uint32_t>(d.use_attention_sink);
    const auto scaled_kv = static_cast<uint32_t>(d.scaled_kv);
    const auto fused_dequant = static_cast<uint32_t>(d.fused_dequant);
    // Element sizes come from the tensors (no hardcoded byte counts); passed to the kernels as compile args.
    const uint32_t q_elem_bytes = t.q.element_size();
    const uint32_t kv_elem_bytes = t.kv.element_size();
    const uint32_t idx_elem_bytes = t.indices.element_size();  // uint32 -> 4
    const uint32_t out_elem_bytes = output.element_size();

    auto* device = t.q.device();
    const auto& core_grid = attrs.worker_core_grid;
    const auto cores = corerange_to_cores(core_grid, std::nullopt, /*row_wise=*/true);
    const uint32_t num_cores = cores.size();

    const uint32_t n_chunks = topk / k_chunk;
    const Plan plan = select_plan(attrs, t);
    const auto split_k = static_cast<uint32_t>(plan.split_k);
    const uint32_t num_used = plan.num_used;
    const uint32_t stage_pages = plan.stage_pages;
    desc.cbs = make_cbs(attrs, t, plan.split_k, plan.k_slabs, stage_pages);
    // Semaphores are re-initialized on every launch (trace replays too). Ids are fixed, so declare 0 whenever 1 is.
    if (plan.split_k || stage_pages > 0) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = 0, .core_type = tt::CoreType::WORKER, .core_ranges = core_grid, .initial_value = 0});
    }
    if (stage_pages > 0) {
        for (const uint32_t id :
             {::sparse_sdpa::kv_stage::COUNT_SEMAPHORE_ID, ::sparse_sdpa::kv_stage::WRITER_SEMAPHORE_ID}) {
            desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = core_grid, .initial_value = 0});
        }
    }
    // K tilize helpers (never with split-K or staging). FILLED: chunks a partner may take; FREE + k: chunks V part k
    // released (on the helper); FREE + MAX_PARTNERS: chunks the second helper of a pair filled.
    const HelperPlan helpers = select_helpers(attrs, d);
    constexpr uint32_t sem_k_filled = 0;
    constexpr uint32_t sem_k_free = 1;
    if (helpers.on) {
        for (uint32_t id = 0; id <= sem_k_free + ::sparse_sdpa::k_helper::MAX_PARTNERS; ++id) {
            desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = core_grid, .initial_value = 0});
        }
    }
    const uint32_t qk_skip_tiles = attrs.q_zero_prefix / tt::constants::TILE_WIDTH;
    const std::vector<uint32_t> helper_ct = {
        static_cast<uint32_t>(helpers.on),
        cb_k_in,
        Skt * (d.scaled_kv ? vDHt : DHt),
        sem_k_free,
        sem_k_filled,
        helpers.v_split,
        qk_skip_tiles};
    // KV staging (kv_stage): staged rows sit in slots of the kv page stride (DRAM-aligned, like the source).
    const auto stage_align = stage_alignment(*device);
    const std::vector<uint32_t> stage_ct = {
        stage_pages,
        num_cores,
        cb_stage,
        static_cast<uint32_t>(device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM)),
        stage_align.l1,
        stage_align.dram,
        plan.block_shift};

    // ---- compile-time args ----
    // CB ids are passed to each kernel as compile-time args (the SparseCB enum is the single source). Each block's
    // order is the kernel's *_ct_arg enum in sparse_sdpa_common.hpp; the TensorAccessorArgs chain last.
    // The cache layout is compile-time so the remap is fully optimized out for natural-order KV.
    std::array<uint32_t, 5> block_cyclic_ct{0, 1, 1, 0, 0};
    if (attrs.has_block_cyclic()) {
        const auto& bc = attrs.block_cyclic.value();
        const uint32_t seq_len_local = t.kv.logical_shape()[2] / bc.sp;
        block_cyclic_ct = {1, bc.chunk_local, bc.sp, seq_len_local - bc.chunk_local, bc.chunk_local * (bc.sp - 1)};
    }

    // The fused dequant reconstructs this many resident slabs per init (their latent fields, then their RoPE fields):
    // the largest divisor of the chunk's slabs that fills at most half of cb_k_rm, so the reader keeps gathering into
    // the other half meanwhile and a group never wraps the FIFO. With the whole-chunk cb_k_rm at k_chunk 128 that is 2
    // of 4 slabs; with the two-slab fallback it is 1. The reader gathers the same group per request (GATHER_SLABS).
    uint32_t dq_slab_group = 1;
    if (d.fused_dequant) {
        for (uint32_t g = std::min(Skt, plan.k_slabs / 2); g >= 1; --g) {
            if (Skt % g == 0 && plan.k_slabs % g == 0) {
                dq_slab_group = g;
                break;
            }
        }
    }

    std::vector<uint32_t> reader_ct = {H, S, topk, k_chunk, k_dim};
    reader_ct.insert(reader_ct.end(), {cb_q_rm, cb_k_rm, cb_mask_part, cb_idx, cb_ctrl});
    reader_ct.insert(reader_ct.end(), {q_elem_bytes, kv_elem_bytes, idx_elem_bytes});
    reader_ct.insert(reader_ct.end(), block_cyclic_ct.begin(), block_cyclic_ct.end());
    reader_ct.insert(
        reader_ct.end(),
        {scaled_kv, v_dim, cb_k_scale_bcast, packed_page_bytes, cb_kreq, cb_kack, split_k, fused_dequant});
    reader_ct.insert(reader_ct.end(), stage_ct.begin(), stage_ct.end());
    reader_ct.push_back(dq_slab_group);
    reader_ct.insert(reader_ct.end(), helper_ct.begin(), helper_ct.end());
    TT_FATAL(
        reader_ct.size() == ::sparse_sdpa::reader_ct_arg::END,
        "sparse_sdpa reader compile-time argument layout is out of sync");
    // kv (the K cache) uses a RUNTIME tensor shape: its T dimension (the cache length) is passed as common
    // runtime args, NOT compile-time args, so changing T alone does not recompile (unless it changes the plan: see
    // compute_program_hash). q/indices
    // stay compile-time — their dims define the program. The accessor's runtime metadata is the same on
    // every core, so it rides on the kernel's common (not per-core) runtime args.
    std::vector<uint32_t> reader_crt;
    tt::tt_metal::TensorAccessorArgs(t.q.mesh_tensor()).append_to(reader_ct, reader_crt);
    tt::tt_metal::TensorAccessorArgs(t.kv.mesh_tensor(), tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(reader_ct, reader_crt);
    tt::tt_metal::TensorAccessorArgs(t.indices.mesh_tensor()).append_to(reader_ct, reader_crt);

    // The writer is the lighter dataflow kernel, so it builds the three persistent compute-input tiles.
    std::vector<uint32_t> writer_ct = {H, S, vDHt, cb_out_rm, cb_scale, cb_col_identity, cb_neginf, out_elem_bytes};
    writer_ct.insert(writer_ct.end(), block_cyclic_ct.begin(), block_cyclic_ct.end());
    writer_ct.insert(writer_ct.end(), {scaled_kv, k_dim, kv_elem_bytes, cb_idx, cb_kreq, cb_kack, packed_page_bytes});
    writer_ct.insert(writer_ct.end(), {use_attention_sink, cb_attention_sink, cb_sink_scratch});
    writer_ct.insert(
        writer_ct.end(),
        {split_k,
         cb_out_b,
         cb_max_b,
         cb_sum_b,
         cb_head_ready,
         cb_head_ack,
         cb_recv_out,
         cb_recv_max,
         cb_recv_sum,
         cb_merge_ctrl,
         fused_dequant,
         q_elem_bytes});
    writer_ct.insert(writer_ct.end(), stage_ct.begin(), stage_ct.end());
    writer_ct.push_back(cb_zero_row);
    writer_ct.insert(writer_ct.end(), helper_ct.begin(), helper_ct.end());
    TT_FATAL(
        writer_ct.size() == ::sparse_sdpa::writer_ct_arg::END,
        "sparse_sdpa writer compile-time argument layout is out of sync");
    std::vector<uint32_t> writer_crt;
    tt::tt_metal::TensorAccessorArgs(output.mesh_tensor()).append_to(writer_ct, writer_crt);
    tt::tt_metal::TensorAccessorArgs(t.kv.mesh_tensor(), tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(writer_ct, writer_crt);
    tt::tt_metal::TensorAccessorArgs(d.use_attention_sink ? t.attention_sink->buffer() : nullptr)
        .append_to(writer_ct, writer_crt);
    tt::tt_metal::TensorAccessorArgs(t.q.mesh_tensor()).append_to(writer_ct, writer_crt);  // half of each Q block

    // packer_l1_acc has no ComputeConfigDescriptor field (this op does no L1 packer accumulation).
    [[maybe_unused]] auto [math_fidelity, math_approx, fp32_acc, packer_l1_acc, dst_full_sync] =
        get_compute_kernel_config_args(device->arch(), attrs.compute_kernel_config);
    // Query sub-blocking: the DST-bound primitives (matmuls, reduce, sub_exp, salad) hold `qsb` query
    // tile-rows live in DEST, so qsb must be <= dst_size (8 without fp32 acc, 4 with, half-sync). Process
    // Sqt rows in q_groups = Sqt/qsb passes. Pick the largest divisor of Sqt that fits so groups are
    // equal-height (salad's sbh is a compile-time template param). qsb==Sqt (one group) for small H.
    const uint32_t dst_size = fp32_acc ? 4u : 8u;
    uint32_t qsb = 1;
    for (uint32_t c = std::min(Sqt, dst_size); c >= 1; --c) {
        if (Sqt % c == 0) {
            qsb = c;
            break;
        }
    }
    // Scaled FP8 KV has power-of-two scales (an unchecked contract, see sparse_sdpa.hpp), so the dequantized latent
    // (K's latent and V) carries FP8's four significant bits. With BF16 q, QK's latent matmul and PV then give the same
    // results at LoFi as at HiFi2 and at HiFi3 as at HiFi4: bit-identical outputs, except values below 1e-30 in
    // magnitude (measured; FP8 q differs).
    const bool reduce_k_fidelity = d.scaled_kv && d.q_df != tt::DataFormat::Fp8_e4m3;
    using tt::tt_metal::MathFidelity;
    const MathFidelity k_matmul_fidelity = !reduce_k_fidelity                     ? math_fidelity
                                           : math_fidelity == MathFidelity::HiFi2 ? MathFidelity::LoFi
                                           : math_fidelity == MathFidelity::HiFi4 ? MathFidelity::HiFi3
                                                                                  : math_fidelity;
    // The fused dequant leaves every score 2^FUSED_DEQUANT_EXP_OFFSET times the true one (see prescale_q_rope); the
    // softmax scale takes the inverse power of two, so scale * score is unchanged bit for bit.
    const float compute_scale =
        d.fused_dequant ? std::ldexp(attrs.scale, -::sparse_sdpa::FUSED_DEQUANT_EXP_OFFSET) : attrs.scale;
    const std::vector<uint32_t> compute_ct = {
        H,
        DHt,
        vDHt,
        Skt,
        std::bit_cast<uint32_t>(compute_scale),
        cb_q_rm,
        cb_q_in,
        cb_k_rm,
        cb_k_in,
        cb_neginf,
        cb_mask_part,
        cb_scale,
        cb_qk_im,
        cb_max_a,
        cb_max_b,
        cb_sum_a,
        cb_sum_b,
        cb_out_a,
        cb_out_b,
        cb_corr,
        cb_out_im,
        cb_out_rm,
        cb_ctrl,
        cb_col_identity,
        cb_recip_scratch,
        scaled_kv,
        cb_k_rope_rm,
        cb_k_scale_bcast,
        cb_k_latent_tile,
        cb_k_rope_tile,
        static_cast<uint32_t>(math_approx),
        qsb,
        packed_page_bytes,
        use_attention_sink,
        cb_attention_sink,
        split_k,
        cb_head_ready,
        cb_head_ack,
        cb_recv_out,
        cb_recv_max,
        cb_recv_sum,
        cb_merge_ctrl,
        fused_dequant,
        static_cast<uint32_t>(k_matmul_fidelity),
        dq_slab_group,
        static_cast<uint32_t>(helpers.on),
        helpers.v_split,
        qk_skip_tiles};
    TT_FATAL(
        compute_ct.size() == ::sparse_sdpa::compute_ct_arg::END,
        "sparse_sdpa compute compile-time argument layout is out of sync");

    // ---- kernels ----
    const auto make_kernel =
        [&](const char* source, std::vector<uint32_t> ct, tt::tt_metal::KernelDescriptor::ConfigDescriptor config) {
            tt::tt_metal::KernelDescriptor k;
            k.kernel_source = std::string("ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/") + source;
            k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
            k.core_ranges = core_grid;
            k.compile_time_args = std::move(ct);
            k.config = std::move(config);
            return k;
        };
    // fp8 inputs must unpack into a 32-bit dest (fp8 -> fp32 in DEST, then packed to bfp8 cb_*_in).
    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    if (d.kv_df == tt::DataFormat::Fp8_e4m3) {
        unpack_to_dest_mode[cb_k_rm] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }
    if (d.q_df == tt::DataFormat::Fp8_e4m3) {
        unpack_to_dest_mode[cb_q_rm] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }
    auto reader_desc =
        make_kernel("dataflow/sparse_sdpa_reader.cpp", std::move(reader_ct), tt::tt_metal::ReaderConfigDescriptor{});
    auto writer_desc =
        make_kernel("dataflow/sparse_sdpa_writer.cpp", std::move(writer_ct), tt::tt_metal::WriterConfigDescriptor{});
    auto compute_desc = make_kernel(
        "compute/sparse_sdpa_compute.cpp",
        compute_ct,
        tt::tt_metal::ComputeConfigDescriptor{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_acc,
            .dst_full_sync_en = dst_full_sync,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = math_approx});
    using ::sparse_sdpa::measurement_env;
    if (helpers.on) {
        // A helper's gather does not compete with compute for its RISCs: more reads in flight per NoC (trids 1..15).
        const uint32_t ring = measurement_env("SPARSE_SDPA_HELPER_K_RING");
        for (auto* kernel : {&reader_desc, &writer_desc}) {
            kernel->defines.emplace_back("SPARSE_SDPA_K_RING", std::to_string(ring == 0 ? 8u : std::min(ring, 15u)));
            if (helpers.pull) {
                kernel->defines.emplace_back("SPARSE_SDPA_HELPER_PULL", "1");
            }
        }
    }
    // Measurement only (sparse_sdpa_compute.cpp): per-chunk phase zones and phase ablations.
    if (measurement_env("SPARSE_SDPA_PHASE_ZONES") != 0) {
        compute_desc.defines.emplace_back("SPARSE_SDPA_PHASE_ZONES", "1");
    }
    if (const uint32_t ablate = measurement_env("SPARSE_SDPA_ABLATE"); ablate != 0) {
        compute_desc.defines.emplace_back("SPARSE_SDPA_ABLATE", std::to_string(ablate));
    }

    // Indexed KV cache: the gather page ids are offset by cache_batch_idx * T to select the cache's batch
    // slot (0 when not indexed). The cache-hit override re-derives this from the current attrs/tensor T.
    const uint32_t kv_batch_page_offset = attrs.cache_batch_idx.value_or(0) * t.kv.logical_shape()[2];
    const uint32_t kv_rows = t.kv.logical_shape()[2];
    reader_desc.emplace_common_runtime_args(
        {t.q.mesh_tensor(), t.kv.mesh_tensor(), t.indices.mesh_tensor(), kv_batch_page_offset, kv_rows});
    writer_desc.emplace_common_runtime_args(
        {output.buffer(),
         t.kv.buffer(),
         kv_batch_page_offset,
         d.use_attention_sink ? t.attention_sink->buffer() : nullptr,
         t.q.buffer(),
         kv_rows});
    TT_FATAL(
        reader_desc.common_runtime_args.size() == ::sparse_sdpa::reader_common_arg::END &&
            writer_desc.common_runtime_args.size() == ::sparse_sdpa::writer_common_arg::END,
        "sparse_sdpa common runtime argument layout is out of sync");
    reader_desc.common_runtime_args.insert(reader_desc.common_runtime_args.end(), reader_crt.begin(), reader_crt.end());
    writer_desc.common_runtime_args.insert(writer_desc.common_runtime_args.end(), writer_crt.begin(), writer_crt.end());
    if (stage_pages > 0) {
        // The staging cores' NoC coordinates (kv_stage::pack_xy), in core order, after each kernel's accessor args.
        namespace ks = ::sparse_sdpa::kv_stage;
        std::vector<uint32_t> xy_words(ks::xy_words(num_cores), 0);
        for (uint32_t i = 0; i < num_cores; ++i) {
            const auto xy = device->worker_core_from_logical_core(cores[i]);
            TT_FATAL(
                xy.x <= ks::COORD_MASK && xy.y <= ks::COORD_MASK,
                "sparse_sdpa staging packs NoC coordinates in {} bits",
                ks::COORD_BITS);
            xy_words[i / ks::XY_PER_WORD] |= ks::xy_in_word(i, xy.x, xy.y);
        }
        for (auto* kernel : {&reader_desc, &writer_desc}) {
            kernel->common_runtime_args.insert(kernel->common_runtime_args.end(), xy_words.begin(), xy_words.end());
        }
    }

    // ---- per-core work: whole tokens, or split-K (token, chunk) unit ranges ----
    const uint32_t base = S / num_cores;
    const uint32_t extra = S % num_cores;
    const uint64_t total_units = static_cast<uint64_t>(S) * n_chunks;
    const std::vector<CoreRole> roles = core_roles(helpers, d, num_cores);
    const auto noc_xy = [&](uint32_t index) {
        const CoreCoord noc = device->worker_core_from_logical_core(cores[index]);
        return std::array<uint32_t, 2>{static_cast<uint32_t>(noc.x), static_cast<uint32_t>(noc.y)};
    };
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t tok_start = i * base + std::min(i, extra);
        uint32_t tok_count = base + (i < extra ? 1u : 0u);
        uint32_t head_c0 = 0, tail_c1 = 0, prev_x = 0, prev_y = 0;
        uint32_t pad_start = 0, pad_count = 0;
        const CoreRole& role = roles[i];
        if (role.role != ::sparse_sdpa::k_helper::NONE) {
            tok_start = role.token;
            tok_count = 1;
        } else if (d.valid_tokens < S) {
            // The valid tokens of [tok_start, tok_end) are attended, the rest get zero rows.
            const uint32_t tok_end = tok_start + tok_count;
            pad_start = std::clamp(d.valid_tokens, tok_start, tok_end);
            pad_count = tok_end - pad_start;
            tok_count = pad_start - tok_start;
        } else if (plan.split_k && i >= num_used) {
            tok_start = 0;  // small-S split-K: cores past num_used stay idle (no segments)
            tok_count = 0;
        } else if (plan.split_k) {
            // Core i owns units [b0, b1) of the token-major (token, chunk) order.
            const uint64_t b0 = total_units * i / num_used;
            const uint64_t b1 = total_units * (i + 1) / num_used;
            const uint32_t t0 = b0 / n_chunks, c0 = b0 % n_chunks, t1 = b1 / n_chunks, c1 = b1 % n_chunks;
            // S > cores: >= one token of units per core. S < cores: a range may be shorter than a token but must
            // touch a token boundary, so every token straddles at most two cores (pairwise merge).
            TT_FATAL(
                S < num_cores ? (c0 == 0 || b1 >= (static_cast<uint64_t>(t0) + 1) * n_chunks) : b1 - b0 >= n_chunks,
                "sparse_sdpa split-K: a core range lies strictly inside one token (would need a multi-way merge)");
            head_c0 = c0;                       // HEAD = token t0, chunks [c0, n_chunks)
            tok_start = c0 != 0 ? t0 + 1 : t0;  // FULL tokens [tok_start, t1)
            tok_count = t1 - tok_start;
            tail_c1 = c1;  // TAIL = token t1, chunks [0, c1)
            if (head_c0 != 0) {
                TT_FATAL(i > 0, "sparse_sdpa split-K: core 0 cannot have a HEAD segment");
                const auto prev = device->worker_core_from_logical_core(cores[i - 1]);
                prev_x = prev.x;
                prev_y = prev.y;
            }
        }
        // Argument order: split_rt_arg, then k_helper's reader_arg / writer_arg / compute_arg.
        const std::vector<uint32_t> shared = {tok_start, tok_count, head_c0, tail_c1, prev_x, prev_y, i};
        std::vector<uint32_t> reader_rt = shared, writer_rt = shared, compute_rt = shared;
        const auto partner = noc_xy(role.partners[0]);
        const auto pair = noc_xy(role.pair);
        reader_rt.insert(
            reader_rt.end(),
            {role.role,
             partner[0],
             partner[1],
             role.v_offset,
             pair[0],
             pair[1],
             role.pair_index,
             static_cast<uint32_t>(helpers.pair)});
        writer_rt.insert(
            writer_rt.end(),
            {pad_start, pad_count, role.role, partner[0], partner[1], role.v_offset, role.num_partners});
        for (uint32_t p = 1; p < role.partners.size(); ++p) {
            const auto xy = noc_xy(role.partners[p]);
            writer_rt.insert(writer_rt.end(), xy.begin(), xy.end());
        }
        writer_rt.push_back(role.pair_index);
        compute_rt.insert(compute_rt.end(), {role.role, role.v_offset});
        TT_FATAL(
            reader_rt.size() == ::sparse_sdpa::k_helper::reader_arg::END &&
                writer_rt.size() == ::sparse_sdpa::k_helper::writer_arg::END &&
                compute_rt.size() == ::sparse_sdpa::k_helper::compute_arg::END,
            "sparse_sdpa runtime argument layout is out of sync");
        reader_desc.runtime_args.emplace_back(core, std::move(reader_rt));
        writer_desc.runtime_args.emplace_back(core, std::move(writer_rt));
        compute_desc.runtime_args.emplace_back(core, std::move(compute_rt));
    }

    // KV staging: core 0's reader multicasts the staged block list with its count, then LIVE once every core's copy
    // landed (kv_stage::LIVE); every core's reader and writer (an observer: it uses the other NoC) observe the flag.
    if (stage_pages > 0) {
        namespace mcast = ttnn::kernel_lib::host;
        const mcast::Mcast stage_mcast(
            *device,
            mcast::McastConfig{
                .noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch()), .handshake = false},
            core_grid,
            num_cores,
            mcast::McastExplicitFixedSenderConfig{.senders_per_group = {cores[0]}});  // the op's core 0
        const std::array sender{std::ref(reader_desc)};
        const std::array observer{std::ref(writer_desc)};
        stage_mcast.attach(desc, "stage_mcast", sender, static_cast<uint32_t>(desc.semaphores.size()), observer);
    } else {
        ttnn::kernel_lib::host::attach_absent_mcast(reader_desc, "stage_mcast");
        ttnn::kernel_lib::host::attach_absent_mcast(writer_desc, "stage_mcast");
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));
    return desc;
}

void SparseSDPAOperation::SparseSDPAProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const SparseSDPAParams& operation_attributes,
    const SparseSDPAInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Token assignments are fixed by the hashed q shape and plan. Refresh only the uniform dispatch values;
    // tensor-accessor metadata follows these slots and remains unchanged under the cache key.
    const auto& t = tensor_args;
    const uint32_t offset = operation_attributes.cache_batch_idx.value_or(0) * t.kv.logical_shape()[2];
    const uint32_t kv_addr = t.kv.mesh_buffer().address();
    auto& reader_args = tt::tt_metal::GetCommonRuntimeArgs(program, 0);
    auto& writer_args = tt::tt_metal::GetCommonRuntimeArgs(program, 1);
    reader_args[::sparse_sdpa::reader_common_arg::Q_ADDRESS] = t.q.mesh_buffer().address();
    reader_args[::sparse_sdpa::reader_common_arg::KV_ADDRESS] = kv_addr;
    reader_args[::sparse_sdpa::reader_common_arg::INDICES_ADDRESS] = t.indices.mesh_buffer().address();
    reader_args[::sparse_sdpa::reader_common_arg::KV_BATCH_PAGE_OFFSET] = offset;
    writer_args[::sparse_sdpa::writer_common_arg::OUTPUT_ADDRESS] = tensor_return_value.mesh_buffer().address();
    writer_args[::sparse_sdpa::writer_common_arg::KV_ADDRESS] = kv_addr;
    writer_args[::sparse_sdpa::writer_common_arg::KV_BATCH_PAGE_OFFSET] = offset;
    writer_args[::sparse_sdpa::writer_common_arg::ATTENTION_SINK_ADDRESS] =
        t.attention_sink.has_value() ? t.attention_sink->mesh_buffer().address() : 0u;
    writer_args[::sparse_sdpa::writer_common_arg::Q_ADDRESS] = t.q.mesh_buffer().address();
    // kv's length rides on runtime args (it is not hashed for an interleaved kv) and bounds the KV staging.
    const uint32_t kv_rows = t.kv.logical_shape()[2];
    reader_args[::sparse_sdpa::reader_common_arg::KV_ROWS] = kv_rows;
    writer_args[::sparse_sdpa::writer_common_arg::KV_ROWS] = kv_rows;
}

}  // namespace ttnn::prim
