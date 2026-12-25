// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_interleaved_cb_ids.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sliding_window_geometry.hpp"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/gemma4_12b_p300_opt_in.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/operations/math.hpp"
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <hostdevcommon/common_values.hpp>
#include <algorithm>
#include <bit>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <cmath>
#include <cstdlib>
#include "ttnn/operations/nanbeige_opt_in.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

// Chain management structures for KV store-and-forward optimization
struct CoreHeadWork {
    uint32_t batch = 0;
    uint32_t head = 0;
    uint32_t q_chunk_count = 0;
    uint32_t global_start = 0;  // flat index of the segment's first chunk
};

struct CoreWork {
    CoreCoord logical_core;
    CoreCoord physical_core;
    uint32_t global_q_start = 0;
    uint32_t global_q_count = 0;
    std::vector<CoreHeadWork> head_work;
};

struct HeadSegmentRef {
    uint32_t core_idx = 0;
    uint32_t head_work_index = 0;
};

struct CoreChainInfo {
    bool participates = false;
    bool is_injector = false;
    bool is_sink = false;
    uint32_t batch = 0;
    uint32_t head = 0;
    uint32_t q_chunk_count = 0;
    CoreCoord prev_physical = CoreCoord{0, 0};
    CoreCoord next_physical = CoreCoord{0, 0};
    uint32_t next_core_q_chunks = 0;
    uint32_t prev_seg_global_start = 0;
    uint32_t prev_seg_count = 0;
    uint32_t next_seg_global_start = 0;
    uint32_t mcast_num_dests = 0;    // num_dests for mcast API (includes self if injector inside rect)
    uint32_t mcast_sender_wait = 0;  // number of actual receivers that signal back (always chain_size - 1)
};

namespace {

// Select the mask data format: user-provided mask dtype, or Float16_b for streaming (avoids Bfp4_b precision loss),
// or Bfp4_b for legacy path.
tt::DataFormat select_mask_dataformat(const std::optional<Tensor>& attn_mask, bool use_streaming_compute) {
    if (attn_mask.has_value()) {
        return tt::tt_metal::datatype_to_dataformat_converter(attn_mask.value().dtype());
    }
    return use_streaming_compute ? tt::DataFormat::Float16_b : tt::DataFormat::Bfp4_b;
}

// Streaming compute (v2) handles every SDPA variant; only fp32 dest-accumulate falls back to the
// legacy compute kernel.
bool can_use_streaming_compute(bool fp32_dest_acc_en) { return !fp32_dest_acc_en; }

uint32_t lightweight_mask_tile_count(bool is_causal, bool has_sliding_window, bool has_k_partial_mask) {
    uint32_t tiles = 1;  // neginf
    if (has_sliding_window) {
        tiles += kSlidingWindowEdgeTiles;
    } else if (is_causal) {
        tiles++;  // causal diagonal
    }
    if (has_k_partial_mask) {
        tiles++;  // partial K tile
    }
    return tiles;
}

// Compute the largest granularity that evenly divides both DHt and vDHt (up to dst_size).
uint32_t compute_dht_granularity(uint32_t DHt, uint32_t vDHt, uint32_t dst_size) {
    uint32_t g = std::min({DHt, vDHt, dst_size});
    while (g > 1 && (DHt % g != 0 || vDHt % g != 0)) {
        g--;
    }
    return g;
}

// Resolve exp_approx_mode from program config, defaulting to true.
bool get_exp_approx_mode(const std::optional<ttnn::operations::transformer::SDPAProgramConfig>& program_config) {
    if (program_config.has_value() && program_config->exp_approx_mode.has_value()) {
        return program_config->exp_approx_mode.value();
    }
    return true;
}

// Effective (num_kv_heads_k, num_kv_heads_v, block_size) for an HMA-shared paged buffer.
// Apply PagedCacheGeometryOverride only when !use_mla: MLA never passes overrides (validated
// upstream), and applying num_kv_heads to V under MLA would skip the elems/block check.
struct EffectiveKvGeometry {
    uint32_t nkh = 0;
    uint32_t nvh = 0;
    uint32_t block_size = 0;
};

EffectiveKvGeometry resolve_effective_kv_geometry(
    const ttnn::operations::transformer::PagedCacheGeometryOverride& geo,
    bool use_mla,
    uint32_t k_num_heads,
    uint32_t v_num_heads,
    uint32_t k_block_size) {
    if (use_mla || !geo.active()) {
        return {k_num_heads, v_num_heads, k_block_size};
    }
    return {geo.num_kv_heads, geo.num_kv_heads, geo.block_size};
}

// Chunked prefill parameters collected from page table layout.
struct ChunkedParams {
    uint32_t chunked_q_chunk_offset = 0;
    uint32_t block_size = 0;
    uint32_t block_size_t = 0;
    uint32_t max_blocks_per_seq = 0;
    uint32_t page_table_stick_size = 0;
};

// Compute chunked prefill parameters from the page table tensor.
ChunkedParams compute_chunked_params(
    bool is_chunked,
    bool is_chunked_legacy,
    bool flexible_chunked,
    const std::optional<int64_t>& chunk_start_idx,
    const std::optional<Tensor>& page_table,
    uint32_t k_seq_dim,
    std::size_t q_chunk_size) {
    ChunkedParams p;
    if (!is_chunked) {
        return p;
    }
    if (is_chunked_legacy) {
        p.chunked_q_chunk_offset = chunk_start_idx.value() / q_chunk_size;
    }
    const auto& page_table_tensor = page_table.value();
    p.block_size = k_seq_dim;
    p.block_size_t = p.block_size / TILE_HEIGHT;
    if (flexible_chunked) {
        p.max_blocks_per_seq = page_table_tensor.padded_shape()[1];
        p.page_table_stick_size = p.max_blocks_per_seq * sizeof(int32_t);
        TT_FATAL(p.page_table_stick_size % 32 == 0, "page table stick size must be a multiple of 32");
    } else {
        p.max_blocks_per_seq = page_table_tensor.padded_shape()[1];
        p.page_table_stick_size = page_table_tensor.mesh_buffer().aligned_page_size();
        TT_FATAL(
            p.page_table_stick_size % 32 == 0,
            "page table page size in bytes must be a multiple of 32 due to address alignment");
    }
    return p;
}

tt::DataFormat fp32_dest_intermediate_dataformat(bool fp32_dest_acc_en) {
    return fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
}

uint32_t attention_sink_tile_count(bool use_attention_sink, bool use_streaming_compute, uint32_t q_chunk_tiles) {
    if (!use_attention_sink) {
        return 0;
    }
    return use_streaming_compute ? 1 : q_chunk_tiles;
}

// A third K/V slot lets the reader run one forwarded chunk further ahead of the writer.
uint32_t kv_chain_slots(
    uint32_t kv_chain_mode,
    uint32_t Sk_chunk_t,
    uint32_t kv_chunk_bytes,
    uint32_t other_cb_bytes_bound,
    uint32_t l1_budget_bytes) {
    if (kv_chain_mode != 3 || Sk_chunk_t > 8) {
        return 2;
    }
    return other_cb_bytes_bound + 3 * kv_chunk_bytes <= l1_budget_bytes ? 3 : 2;
}

// TensorAccessorArgs placeholder rule for optional tensors: nullptr when absent, so the accessor
// chain stays intact and kernels compile against it but never read it.
tt::tt_metal::Buffer* buffer_or_null(const std::optional<Tensor>& t) {
    return t.has_value() ? t.value().buffer() : nullptr;
}

// Windowed (block-diagonal) CB allocation and runtime values, split out of create_descriptor (which
// sits at clang-tidy's cognitive-complexity limit). The allocators are create_descriptor's CB lambdas.
struct WindowedSetup {
    tt::tt_metal::Buffer* cu_window_buffer = nullptr;
    tt::tt_metal::Buffer* q_offset_buffer = nullptr;
    uint32_t cu_window_seqlens_eles = 0;
    // Global row index of Q row 0. Non-zero only when Q is a sequence-parallel shard of a longer
    // sequence: Q and the output are addressed locally, while cu_window_seqlens and K/V stay global,
    // so the writer's mask generator needs the shard's origin to find the right windows.
    uint32_t q_token_offset = 0;
};

// Chains need the K chunk counts of every zigzag pair to add up the same. q_chunk_offset: a chunked call's first Q
// chunk in the K sequence (0 otherwise).
bool causal_pairs_uniform(
    uint32_t q_num_chunks, uint32_t Sq_chunk_t, uint32_t Sk_chunk_t, uint32_t Skt, uint32_t q_chunk_offset) {
    auto needed = [&](uint32_t q) {
        return (std::min((q_chunk_offset + q + 1) * Sq_chunk_t, Skt) + Sk_chunk_t - 1) / Sk_chunk_t;
    };
    const uint32_t first = needed(0) + needed(q_num_chunks - 1);
    for (uint32_t j = 1; j < q_num_chunks / 2; ++j) {
        if (needed(j) + needed(q_num_chunks - 1 - j) != first) {
            return false;
        }
    }
    return true;
}

// Chains pay once the K/V stream is DRAM bound (measured on Blackhole; below that the relay costs up to 2 percent).
bool causal_chains_pay(uint32_t num_cores, uint32_t DHt, bool bf16_kv, bool fp32_dest_acc_en) {
    return num_cores >= 64 || (bf16_kv && !fp32_dest_acc_en && DHt >= 4 && num_cores >= 32);
}

// Opt-in switches for causal K/V prefix chains on chunked calls with one chunk start (chunk_start_idx, or a [1]
// chunk_start_idx tensor). Read when the program is built and not part of the program hash, so set them before the
// first call of a shape. Unset: chunked calls are built exactly as before (no chains).
const char* sdpa_env(const char* name) { return std::getenv(name); }
// TTNN_SDPA_CHUNKED_KV_CHAINS=1: build the chains.
bool chunked_kv_chains_enabled() {
    const char* v = sdpa_env("TTNN_SDPA_CHUNKED_KV_CHAINS");
    return v != nullptr && std::string_view(v) == "1";
}
// Chunked chains run their own configuration: the reader forwards (mode 2) at every Q chunk size up to 4 tiles, one
// chain set per Q head (no pooling across the Q heads of a KV head), every Q chunk forwarded (behind a prefix the light
// zigzag chunks read about as much K/V as the heavy ones). Blackhole, 16 Q heads x 1 KV head x 512, bf16 paged K/V,
// fp32 accumulation, k128, against no chains: q64 512@32768 23.0 -> 10.0 ms (pooled 16.3), q128 4096@28672 86.8 ->
// 61.1 ms (writer forwarding 95.9, pooled 68.9, heavy chunks only 80.8), q128 4096@0 6.3 -> 4.8 ms.
// TTNN_SDPA_CHUNKED_KV_CHAINS_MODE=3: forward in the writer at 4 Q tiles (the unchunked rule) instead.
uint32_t chunked_kv_chains_mode(uint32_t mode) {
    if (mode < 2) {
        return mode;
    }
    const char* v = sdpa_env("TTNN_SDPA_CHUNKED_KV_CHAINS_MODE");
    return v != nullptr && std::string_view(v) == "3" && mode == 3 ? 3u : 2u;
}
// TTNN_SDPA_CHUNKED_KV_CHAINS_POOL=1: pool the Q heads of a KV head into one chain set.
bool chunked_kv_chains_pool() {
    const char* v = sdpa_env("TTNN_SDPA_CHUNKED_KV_CHAINS_POOL");
    return v != nullptr && std::string_view(v) == "1";
}
// TTNN_SDPA_LEGACY_SLIDING_NARROW=1: causal sliding-window calls on the fp32-accumulating (legacy) kernel start each
// Q chunk's K loop at the first K chunk its window reaches, instead of at K chunk 0 (the streaming kernel already does
// this). The skipped K chunks are fully masked for every row of the Q chunk. The reader sends each Q chunk's K range to
// the compute over the K-range ctrl CB (as windowed mode does) and the writer generates masks for that range only.
// Unset: programs are built exactly as before.
bool legacy_sliding_narrow_enabled() {
    const char* v = sdpa_env("TTNN_SDPA_LEGACY_SLIDING_NARROW");
    return v != nullptr && std::string_view(v) == "1";
}
// TTNN_SDPA_LEGACY_FP32_ROW_SUM=1: the fp32-accumulating (legacy) kernel keeps its running softmax row sum exact. The
// sum CBs are Float32 already, but the stock kernel rescales and adds them on the FPU every K chunk, which unpacks them
// as tf32 (10-bit mantissa, truncated): the row sum loses up to 2^-10 of itself per K chunk and the output, divided by
// it, comes out too large (output gain 1.045 at 32K keys against fp32, measured; 1.011 at 8K). With the switch the sum
// CBs are unpacked to DEST in fp32 and the per-chunk update, the final row reduction and the final 1/sum scaling run on
// the SFPU (the stack's online-state helpers). The running output and the max/rescale statistics keep their formats.
// Unset: programs are built exactly as before.
bool legacy_fp32_row_sum_enabled() {
    const char* v = sdpa_env("TTNN_SDPA_LEGACY_FP32_ROW_SUM");
    return v != nullptr && std::string_view(v) == "1";
}
// TTNN_SDPA_LEGACY_FAST_EXP=1|2: score exponentiation of the fp32-accumulating (legacy) kernel without per-tile
// re-inits (and without the multiply by a unit scale); 2 also uses the exp_21f body (about 3 fp32 ulp) in place of the
// fp32-accurate one. 1 is bit-exact. Unset: programs are built exactly as before.
uint32_t legacy_fast_exp_level() {
    const char* v = sdpa_env("TTNN_SDPA_LEGACY_FAST_EXP");
    if (v == nullptr) {
        return 0;
    }
    const std::string_view s(v);
    return s == "1" ? 1u : (s == "2" ? 2u : 0u);
}
// TTNN_SDPA_CHUNKED_KV_CHAINS_ALLQ=0: forward only the heavy zigzag Q chunks, as unchunked calls do.
bool chunked_kv_chains_all_q() {
    const char* v = sdpa_env("TTNN_SDPA_CHUNKED_KV_CHAINS_ALLQ");
    return v == nullptr || std::string_view(v) != "0";
}

uint32_t kv_chain_mode_for(
    bool is_causal,
    bool blackhole,
    bool chains_pay,
    bool plain_kv_stream,
    bool kv_retained,
    bool causal_pairs,
    bool fp32_legacy_block_float_kv,
    uint32_t q_num_chunks,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t Skt,
    uint32_t q_chunk_offset) {
    if (!plain_kv_stream) {
        return 0;
    }
    if (!is_causal) {
        return 1;
    }
    // K/V retention keeps a causal call's one K chunk in place, which beats the prefix chains (Blackhole bs8 q128 k512:
    // 205 us against 496), and the two do not combine.
    if (kv_retained) {
        return 0;
    }
    // Causal chains were measured on Blackhole only.
    if (!blackhole || !chains_pay) {
        return 0;
    }
    // The fp32 DEST legacy kernel is compute bound: with block float K/V the relay costs more than the reads it saves.
    if (fp32_legacy_block_float_kv) {
        return 0;
    }
    if (!(causal_pairs && causal_pairs_uniform(q_num_chunks, Sq_chunk_t, Sk_chunk_t, Skt, q_chunk_offset))) {
        return 0;
    }
    // Measured on Blackhole: reader forwarding wins at 1-2 q tiles, writer at 4; from 8 a chain adds 1 to 5 percent.
    if (Sq_chunk_t > 4) {
        return 0;
    }
    return Sq_chunk_t <= 2 ? 2 : 3;
}

// Each hop adds a chunk of startup latency, so longer chains are cut into pieces with their own injectors.
constexpr std::size_t kMaxCausalChainCores = 8;
// Shorter head chains are pooled across the Q heads sharing the K/V head, which pays only from four q tiles per
// chunk (measured on Blackhole: -8 percent at four, +9 percent at one).
constexpr std::size_t kMinOwnHeadChain = 6;
constexpr uint32_t kMinQTilesToPool = 4;

void link_causal_chain(
    const std::vector<HeadSegmentRef>& segments,
    const std::vector<std::size_t>& order,
    std::size_t begin,
    std::size_t end,
    const std::vector<CoreWork>& core_work,
    std::vector<CoreChainInfo>& core_chain_info,
    uint32_t heads_per_group) {
    for (std::size_t pos = begin; pos < end; ++pos) {
        const auto& seg = segments[order[pos]];
        const auto& hw = core_work[seg.core_idx].head_work[seg.head_work_index];
        auto& chain = core_chain_info[seg.core_idx];
        chain.participates = true;
        chain.is_injector = pos == begin;
        chain.is_sink = pos + 1 == end;
        chain.batch = hw.batch;
        chain.head = hw.head / heads_per_group;
        chain.q_chunk_count = hw.q_chunk_count;
        if (pos > begin) {
            const auto& prev = segments[order[pos - 1]];
            const auto& prev_hw = core_work[prev.core_idx].head_work[prev.head_work_index];
            chain.prev_physical = core_work[prev.core_idx].physical_core;
            chain.prev_seg_global_start = prev_hw.global_start;
            chain.prev_seg_count = prev_hw.q_chunk_count;
        }
        if (pos + 1 < end) {
            const auto& next = segments[order[pos + 1]];
            const auto& next_hw = core_work[next.core_idx].head_work[next.head_work_index];
            chain.next_physical = core_work[next.core_idx].physical_core;
            chain.next_seg_global_start = next_hw.global_start;
            chain.next_core_q_chunks = next_hw.q_chunk_count;
        }
    }
}

void link_causal_chain_pieces(
    const std::vector<HeadSegmentRef>& segments,
    const std::vector<std::size_t>& order,
    const std::vector<CoreWork>& core_work,
    std::vector<CoreChainInfo>& core_chain_info,
    uint32_t heads_per_group,
    uint32_t& chains_built,
    uint32_t& chains_skipped) {
    if (order.size() < 2) {
        chains_skipped++;
        return;
    }
    for (std::size_t begin = 0; begin < order.size(); begin += kMaxCausalChainCores) {
        const std::size_t end = std::min(order.size(), begin + kMaxCausalChainCores);
        if (end - begin < 2) {
            break;
        }
        link_causal_chain(segments, order, begin, end, core_work, core_chain_info, heads_per_group);
        chains_built++;
    }
}

// Ascending pair order puts the longest heavy prefixes at the injector. Only a core's first segment joins: partners
// exchange chunk i together, so a segment reached after another head would idle its partner.
void build_causal_chains(
    const std::vector<HeadSegmentRef>& segments,
    const std::vector<CoreWork>& core_work,
    std::vector<CoreChainInfo>& core_chain_info,
    uint32_t q_num_chunks,
    uint32_t heads_per_group,
    bool pool_across_heads,
    uint32_t& chains_built,
    uint32_t& chains_skipped) {
    auto head_of = [&](std::size_t idx) {
        return core_work[segments[idx].core_idx].head_work[segments[idx].head_work_index].head;
    };
    auto pair_pos = [&](std::size_t idx) {
        return core_work[segments[idx].core_idx].head_work[segments[idx].head_work_index].global_start % q_num_chunks;
    };
    // With a Q head per chain core the pooled pieces hold equal pair positions, while an own head chain holds its
    // injector until the sink has finished its longer light chunk.
    const bool pool_every_head = pool_across_heads && heads_per_group >= kMaxCausalChainCores;
    std::vector<std::size_t> pool;
    std::size_t idx = 0;
    while (idx < segments.size()) {
        const uint32_t head = head_of(idx);
        std::vector<std::size_t> own;
        for (; idx < segments.size() && head_of(idx) == head; ++idx) {
            if (!core_chain_info[segments[idx].core_idx].participates && segments[idx].head_work_index == 0) {
                own.push_back(idx);
            }
        }
        if (!pool_across_heads || (own.size() >= kMinOwnHeadChain && !pool_every_head)) {
            link_causal_chain_pieces(
                segments, own, core_work, core_chain_info, heads_per_group, chains_built, chains_skipped);
        } else {
            pool.insert(pool.end(), own.begin(), own.end());
        }
    }
    std::stable_sort(pool.begin(), pool.end(), [&](std::size_t a, std::size_t b) { return pair_pos(a) < pair_pos(b); });
    link_causal_chain_pieces(segments, pool, core_work, core_chain_info, heads_per_group, chains_built, chains_skipped);
}

void build_grouped_causal_chains(
    const std::vector<std::vector<HeadSegmentRef>>& head_segments,
    const std::vector<CoreWork>& core_work,
    std::vector<CoreChainInfo>& core_chain_info,
    uint32_t q_num_chunks,
    uint32_t heads_per_group,
    bool pool_across_heads,
    uint32_t& chains_built,
    uint32_t& chains_skipped) {
    const auto num_groups = static_cast<uint32_t>(head_segments.size()) / heads_per_group;
    for (uint32_t group = 0; group < num_groups; ++group) {
        std::vector<HeadSegmentRef> group_segments;
        for (uint32_t h = group * heads_per_group; h < (group + 1) * heads_per_group; ++h) {
            group_segments.insert(group_segments.end(), head_segments[h].begin(), head_segments[h].end());
        }
        build_causal_chains(
            group_segments,
            core_work,
            core_chain_info,
            q_num_chunks,
            heads_per_group,
            pool_across_heads,
            chains_built,
            chains_skipped);
    }
}

// Blackhole serves DRAM slowest on the low rows of the full grid; moving the remainder off them pays in these cases.
bool remainder_goes_to_last_cores(
    bool is_causal,
    bool is_blackhole,
    uint32_t cores_doing_extra,
    uint32_t num_cores,
    uint32_t grid_cores,
    uint32_t kv_chain_mode,
    DataType q_dtype) {
    return is_causal && is_blackhole && 2 * cores_doing_extra <= num_cores &&
           (kv_chain_mode == 2 || q_dtype == DataType::BFLOAT8_B || q_dtype == DataType::BFLOAT4_B) &&
           num_cores == grid_cores;
}

std::pair<uint32_t, uint32_t> global_q_range(
    uint32_t i,
    uint32_t first_extra_core,
    uint32_t cores_doing_extra,
    uint32_t base_chunks_per_core,
    uint32_t extra_chunks_per_core,
    uint32_t total_q_chunks) {
    const uint32_t extras_before = std::min(i > first_extra_core ? i - first_extra_core : 0u, cores_doing_extra);
    uint32_t start = (i * base_chunks_per_core) + (extras_before * extra_chunks_per_core);
    uint32_t count = base_chunks_per_core;
    if (i >= first_extra_core && i < first_extra_core + cores_doing_extra) {
        count += extra_chunks_per_core;
    }
    if (start >= total_q_chunks) {
        start = total_q_chunks;
        count = 0;
    } else if (start + count > total_q_chunks) {
        count = total_q_chunks - start;
    }
    return {start, count};
}

void rotate_injector_to_spread_dram(
    std::vector<std::size_t>& chain_order,
    const std::vector<HeadSegmentRef>& segments,
    const std::vector<CoreWork>& core_work,
    const std::vector<uint32_t>& injector_phys_x) {
    std::size_t best_pos = 0;
    uint32_t best_dist = 0;
    for (std::size_t pos = 0; pos < chain_order.size(); ++pos) {
        const uint32_t phys_x = core_work[segments[chain_order[pos]].core_idx].physical_core.x;
        uint32_t min_dist = UINT32_MAX;
        for (uint32_t ix : injector_phys_x) {
            uint32_t d = (phys_x > ix) ? (phys_x - ix) : (ix - phys_x);
            min_dist = std::min(min_dist, d);
        }
        if (min_dist > best_dist) {
            best_dist = min_dist;
            best_pos = pos;
        }
    }
    if (best_pos != 0) {
        std::swap(chain_order[0], chain_order[best_pos]);
    }
}

template <typename AllocateTileCb, typename AllocateCb>
WindowedSetup setup_windowed_cbs(
    const SDPAParams& attrs,
    const SDPAInputs& tensors,
    sdpa_cb::CBIds& cb_ids,
    const AllocateTileCb& allocate_tile_cb,
    const AllocateCb& allocate_cb) {
    WindowedSetup w;
    // When NOT windowed, fall back to a valid CB id (q_in): the writer's windowed block is gated by
    // `if constexpr`, but in a non-template function the discarded branch is still compiled, so
    // get_tile_size/get_dataformat on this id must be well-formed (an inactive id would
    // constexpr-fault on unpack_tile_size[-1]).
    cb_ids.cu_window_seqlens = cb_ids.q_in;
    cb_ids.windowed_q_offset = cb_ids.q_in;
    cb_ids.windowed_cu_reader = cb_ids.q_in;
    cb_ids.windowed_k_range = cb_ids.q_in;
    // A mask block map feeds the compute its per Q chunk K count over the same ctrl CB windowed mode uses.
    if (tensors.attn_mask_block_map.has_value()) {
        cb_ids.windowed_k_range = allocate_cb(16, 2, tt::DataFormat::Int32);
    }
    if (!is_windowed_mode(attrs.windowed_mode)) {
        return w;
    }
    // 1-tile CB holding cu_window_seqlens, loaded once by the writer.
    const auto& cu = tensors.cu_window_seqlens.value();
    tt::DataFormat cu_df = tt::tt_metal::datatype_to_dataformat_converter(cu.dtype());
    cb_ids.cu_window_seqlens = allocate_tile_cb(1, tt::tile_size(cu_df), cu_df);
    // K-range narrowing: the reader gets its OWN cu_window copy (sharing the writer's CB would put
    // two producers on one CB), and a small reader->compute ctrl CB carrying each Q chunk's
    // {k_lo, k_hi} (double-buffered so the reader can run a Q chunk ahead; sparse_sdpa precedent).
    cb_ids.windowed_cu_reader = allocate_tile_cb(1, tt::tile_size(cu_df), cu_df);
    constexpr uint32_t k_range_page_size = 16;
    cb_ids.windowed_k_range = allocate_cb(k_range_page_size, 2, tt::DataFormat::Int32);
    w.cu_window_buffer = cu.buffer();
    w.cu_window_seqlens_eles = cu.logical_shape()[-1];
    w.q_token_offset = attrs.windowed_q_token_offset;
    if (tensors.windowed_q_token_offset_tensor.has_value()) {
        // Per-device form: the writer reads the value at runtime, so the scalar baked into the
        // program is unused. Kept identical across devices, which is the point -- one program.
        // The offset gets its own 1-tile CB: every other CB has a producer/consumer contract with
        // another kernel that a writer-side reserve/push would break (borrowing the reader-produced
        // chunk_start_idx_writer CB deadlocked).
        const auto& off = tensors.windowed_q_token_offset_tensor.value();
        tt::DataFormat off_df = tt::tt_metal::datatype_to_dataformat_converter(off.dtype());
        cb_ids.windowed_q_offset = allocate_tile_cb(1, tt::tile_size(off_df), off_df);
        w.q_offset_buffer = off.buffer();
    }
    return w;
}

template <typename AllocateCb>
uint32_t allocate_mask_block_map_cb(const SDPAInputs& tensors, sdpa_cb::CBIds& cb_ids, const AllocateCb& allocate_cb) {
    if (!tensors.attn_mask_block_map.has_value()) {
        return 0;
    }
    const uint32_t stick_size = tensors.attn_mask_block_map->mesh_buffer().aligned_page_size();
    cb_ids.mask_block_map = allocate_cb(stick_size, 1, tt::DataFormat::Int32);
    return stick_size;
}

// GQA Q-head crossing: Q [B, NQH, Sq, d] is scheduled as [B, NKH, gqa * Sq, d] (identical memory for a tile-aligned,
// unpadded Sq), so a Q chunk may run on into the next Q head of its group. Returns the Q heads per scheduled head (1:
// no crossing). `eligible` covers the call kind (non-causal GQA, no mask / sink / chunking / window / MLA, NKH == NVH,
// tile-aligned unpadded Sq). Crossing only changes the schedule when q_chunk does not divide Sq, and only pays when its
// fewer padded chunks lower the most Q chunks any core runs: a wave-quantization win (6-43% faster where it does,
// neutral or slower where it doesn't; Blackhole 32/8 S=512 d=128, bs1 and bs8). It can change the rounding of rows
// that move into or out of a chunk's first Q subblock with fp32_dest_acc_en=False, not the accuracy.
uint32_t gqa_crossing_factor(
    bool eligible, uint32_t B, uint32_t nqh, uint32_t nkh, uint32_t sq, uint32_t q_chunk_size, uint32_t num_cores) {
    if (!eligible || nqh == nkh || nkh == 0 || nqh % nkh != 0) {
        return 1;
    }
    const uint32_t gqa = nqh / nkh;
    if (sq % q_chunk_size == 0) {
        return 1;
    }
    // create_descriptor rejects an empty grid, but only further down; this runs first and divides by it.
    if (num_cores == 0) {
        return 1;
    }
    const auto per_core = [&](uint64_t chunks) { return (chunks + num_cores - 1) / num_cores; };
    const uint64_t padded_chunks = uint64_t{B} * nqh * ((sq + q_chunk_size - 1) / q_chunk_size);
    const uint64_t crossing_chunks = uint64_t{B} * nkh * ((uint64_t{gqa} * sq + q_chunk_size - 1) / q_chunk_size);
    return per_core(crossing_chunks) < per_core(padded_chunks) ? gqa : 1;
}

// Writer args 28 / 29. Q-head crossing with output_concat_heads: the writer maps packed row r of packed head g back to
// row r % head_sq_tiles of query head g * gqa_pack + r / head_sq_tiles in the [B, 1, Sq, NQH*vDH] output. 1 / 1
// otherwise, which reduces the writer's concat-heads layout to the unpacked one.
struct WriterGqaPackArgs {
    uint32_t gqa_pack = 1;
    uint32_t gqa_pack_sqt = 1;
};
WriterGqaPackArgs writer_gqa_pack_args(bool output_concat_heads, uint32_t gqa_pack, uint32_t head_sq_tiles) {
    if (output_concat_heads && gqa_pack > 1) {
        return {gqa_pack, head_sq_tiles};
    }
    return {};
}

// K/V forwarding chains (unchunked, unwindowed): cores whose Q chunks share a chain key read each K/V chunk once (the
// injector) and pass it along. The key is (batch, nq / key_q_heads). Non-causal chains run a key's Q chunks in lock
// step (multicast when every chain qualifies); causal prefix chains pool the key's per Q head segments
// (build_causal_chains).
struct KvChains {
    std::vector<CoreChainInfo> core_chain_info;
    uint32_t key_q_heads = 1;
    uint32_t chains_built = 0;
    uint32_t chains_skipped = 0;
    uint32_t multi_core_chains = 0;
    uint32_t mcast_chains = 0;
    // Non-causal chains only. Q chunks whose K/V sequence comes from DRAM (every segment except chain receivers): the
    // K/V DRAM traffic in units of one K+V sequence read.
    uint32_t kv_dram_q_chunks = 0;
    std::vector<uint32_t> chain_lengths;
};

// Q heads per K/V chain key. Chain members must share both the K head and the V head, so the key is the finer of the
// two GQA groupings when one nests in the other (GQA, NKH == NVH: the KV head), else the Q head.
uint32_t kv_chain_key_q_heads(uint32_t nqh, uint32_t nkh, uint32_t nvh) {
    const uint32_t q_per_k = nqh / nkh;
    const uint32_t q_per_v = nqh / nvh;
    const uint32_t lo = std::min(q_per_k, q_per_v);
    const uint32_t hi = std::max(q_per_k, q_per_v);
    return hi % lo == 0 ? lo : 1;
}

// Q heads per K/V chain key without retention (several K chunks). A chain shares K/V only while its members run their
// Q chunks of the key in step. Key by KV head while there are at most half as many keys (batch x KV heads) as cores:
// each key's Q chunks then cover at least two whole cores, which start it together, and one DRAM read serves the GQA
// group. With more keys a core holds parts of several keys but joins only one chain, and the members reach the key at
// different points in their work, so unicast chains stall them; keep the Q-head key there. The ratio does not depend on
// S or the Q chunk size. Blackhole, 32/8 and 32/4, S=512 and 2048, q128-512, grids 4x8 to 12x10: at <= 0.5 keys per
// core the KV-head key was at most 0.4% slower and up to 55% faster than the Q-head key; above, at most 6% faster and
// up to 65% slower.
uint32_t kv_chain_key_q_heads_unretained(uint32_t B, uint32_t nqh, uint32_t nkh, uint32_t nvh, uint32_t num_cores) {
    const uint32_t key_q_heads = kv_chain_key_q_heads(nqh, nkh, nvh);
    const uint64_t keys = static_cast<uint64_t>(B) * (nqh / key_q_heads);
    return 2 * keys <= num_cores ? key_q_heads : 1;
}

// K/V retention: with one K chunk, a core keeps K/V in its CBs across its consecutive Q chunks of one retention key
// (batch, nq / group) instead of re-reading them; a non-causal chain member takes its copy on the first Q chunk of its
// segment and forwards it once (causal chains are off under retention). The group is the finer of the K and V head
// groupings when one nests in the other (the K/V chain key), so consecutive chunks of a key share both heads. With one
// K chunk every Q chunk reads that whole chunk, so causal, sliding-window and windowed calls retain too (every Q row
// sees at least itself, so no Q chunk skips K). Off for chunked (paged) calls, MLA and the non-streaming kernel (which
// keeps no K/V). Returns Q heads per key, 0 = off.
uint32_t kv_retain_group(bool eligible, uint32_t k_num_chunks, uint32_t nqh, uint32_t nkh, uint32_t nvh) {
    return eligible && k_num_chunks == 1 ? kv_chain_key_q_heads(nqh, nkh, nvh) : 0;
}

// global_q_range_for_core(i) gives core i's [start, count) slice of the flat (B, NQH, q_num_chunks) Q chunk space.
template <typename GlobalQRangeFn>
KvChains build_kv_chains(
    MeshDevice* device,
    CoreCoord grid_size,
    uint32_t B,
    uint32_t NQH,
    uint32_t key_q_heads,
    uint32_t q_num_chunks,
    uint32_t k_num_chunks,
    bool retain_kv,
    bool causal,
    bool pool_causal_heads,
    const GlobalQRangeFn& global_q_range_for_core) {
    const uint32_t num_cores = grid_size.x * grid_size.y;
    // A segment is a core's run of Q chunks of one segment key. Non-causal segments span the chain key: it covers
    // key_q_heads consecutive Q heads (one KV head under GQA), whose Q chunks are contiguous in the flat
    // (B, NQH, q_num_chunks) order, so each core holds at most one segment per key. Causal segments stay one Q head.
    const uint32_t segment_q_heads = causal ? 1 : key_q_heads;
    const uint32_t num_keys = NQH / segment_q_heads;
    const uint32_t key_q_chunks = segment_q_heads * q_num_chunks;
    const uint32_t total_keys = B * num_keys;
    KvChains result;
    result.key_q_heads = key_q_heads;
    std::vector<CoreWork> core_work(num_cores);
    auto& core_chain_info = result.core_chain_info;
    core_chain_info.resize(num_cores);
    std::vector<std::vector<HeadSegmentRef>> head_segments;
    uint32_t& mcast_chains = result.mcast_chains;
    head_segments.resize(total_keys);

    log_debug(tt::LogOp, "=== Building KV chain forwarding topology ===");
    log_debug(tt::LogOp, "Segment keys (B * NQH / {} Q heads per key): {}", segment_q_heads, total_keys);
    log_debug(tt::LogOp, "Q chunks per segment key: {}", key_q_chunks);
    log_debug(tt::LogOp, "Grid size: {}x{} = {} cores", grid_size.x, grid_size.y, num_cores);

    // First pass: Record work distribution for each core
    for (uint32_t i = 0; i < num_cores; ++i) {
        CoreCoord core = {i % grid_size.x, i / grid_size.x};

        auto& work = core_work[i];
        work.logical_core = core;
        work.physical_core = device->worker_core_from_logical_core(core);

        auto push_head_work = [&](uint32_t nb, uint32_t key, uint32_t q_count, uint32_t flat_start) {
            if (q_count == 0) {
                return;
            }
            work.head_work.push_back(CoreHeadWork{
                .batch = nb,
                .head = key,
                .q_chunk_count = q_count,
                .global_start = flat_start,
            });
            const uint32_t head_id = (nb * num_keys) + key;
            if (head_id < head_segments.size()) {
                head_segments[head_id].push_back(
                    HeadSegmentRef{.core_idx = i, .head_work_index = static_cast<uint32_t>(work.head_work.size() - 1)});
            }
        };

        // Split the core's linear [g_start, g_start + g_count) range into contiguous (nb, key, q_chunk_range)
        // segments; the zigzag remap only reorders Q chunks within a head, so the segments hold for causal chains too.
        const auto [g_start, g_count] = global_q_range_for_core(i);
        work.global_q_start = g_start;
        work.global_q_count = g_count;

        uint32_t cursor = g_start;
        const uint32_t g_end = g_start + g_count;
        while (cursor < g_end) {
            const uint32_t nb = cursor / (NQH * q_num_chunks);
            const uint32_t key = (cursor / key_q_chunks) % num_keys;
            const uint32_t remaining_in_key = key_q_chunks - (cursor % key_q_chunks);
            const uint32_t remaining_in_range = g_end - cursor;
            const uint32_t span = std::min(remaining_in_key, remaining_in_range);
            push_head_work(nb, key, span, cursor);
            cursor += span;
        }

        if (!work.head_work.empty()) {
            log_debug(tt::LogOp, "Core {} ({}): handles {} segments", i, work.physical_core, work.head_work.size());
        }
    }

    // Second pass: Build chains for keys spanning multiple cores
    uint32_t& chains_built = result.chains_built;
    uint32_t& chains_skipped = result.chains_skipped;
    if (causal) {
        // Multicast needs uniform per iteration counts, which causal chains never have.
        build_grouped_causal_chains(
            head_segments,
            core_work,
            core_chain_info,
            q_num_chunks,
            key_q_heads,
            pool_causal_heads,
            chains_built,
            chains_skipped);
        return result;
    }
    // Track injector physical X columns for DRAM channel spreading
    std::vector<uint32_t> injector_phys_x;
    injector_phys_x.reserve(head_segments.size());

    for (uint32_t head_id = 0; head_id < head_segments.size(); ++head_id) {
        auto& segments = head_segments[head_id];
        if (segments.size() < 2) {
            continue;  // No chain needed for single core
        }

        // Find first non-conflicting single-segment core as chain start.
        // Exclude the last segment: it must remain as a chain tail since the
        // wrap-around build below needs at least one segment after start.
        std::optional<std::size_t> chain_start_idx;
        for (std::size_t idx = 0; idx + 1 < segments.size(); ++idx) {
            const auto& seg = segments[idx];
            const auto& work = core_work[seg.core_idx];
            if (seg.head_work_index >= work.head_work.size()) {
                continue;
            }
            if (core_chain_info[seg.core_idx].participates) {
                continue;
            }
            if (work.head_work.size() == 1) {
                chain_start_idx = idx;
                break;
            }
        }
        if (!chain_start_idx.has_value()) {
            for (std::size_t idx = 0; idx + 1 < segments.size(); ++idx) {
                const auto& seg = segments[idx];
                if (!core_chain_info[seg.core_idx].participates) {
                    chain_start_idx = idx;
                    break;
                }
            }
        }

        if (!chain_start_idx.has_value()) {
            chains_skipped++;
            continue;
        }

        const std::size_t start = chain_start_idx.value();

        // Build chain in wrap order: start, start+1, ..., N-1, 0, 1, ..., start-1.
        // Break on conflict (core already in a different chain).
        std::vector<std::size_t> chain_order;
        chain_order.reserve(segments.size());
        for (std::size_t step = 0; step < segments.size(); ++step) {
            std::size_t idx = (start + step) % segments.size();
            const auto& seg = segments[idx];
            const uint32_t core_idx = seg.core_idx;
            if (core_idx >= core_work.size() || seg.head_work_index >= core_work[core_idx].head_work.size()) {
                continue;
            }
            if (core_chain_info[core_idx].participates) {
                break;
            }
            chain_order.push_back(idx);
        }

        // A sender writes K/V to its own cb_k / cb_v write address on the receiver, so every chain core must
        // start the head in the same slot of the two-chunk K/V CBs. Each Q chunk pushes k_num_chunks K/V chunks,
        // so with an odd k_num_chunks the slot is the parity of the Q chunks done before the head; with K/V
        // retention a core pushes once per segment, so it is the parity of the segments before this one. A core
        // that starts in the other slot reads K/V from DRAM instead of joining (it would get the chunk in the wrong
        // slot, corrupting the one compute is reading).
        const auto start_slot = [&](std::size_t idx) {
            const auto& seg = segments[idx];
            if (retain_kv) {
                return seg.head_work_index % 2;
            }
            const auto& work = core_work[seg.core_idx];
            return ((work.head_work[seg.head_work_index].global_start - work.global_q_start) * k_num_chunks) % 2;
        };
        const uint32_t chain_slot = start_slot(chain_order[0]);
        std::erase_if(chain_order, [&](std::size_t idx) { return start_slot(idx) != chain_slot; });

        if (chain_order.size() < 2) {
            chains_skipped++;
            continue;
        }

        // Check if all chain cores have the same q_chunk_count.
        // Mixed q_chunk_count chains are safe in unicast mode when sorted in
        // descending q_chunk_count order: the kernel's should_forward condition
        // guards on (q_iter < next_core_q_chunks), so a heavier sender only
        // forwards for the lighter receiver's iteration count, and the receiver
        // receives for all of its own iterations.  Mcast mode requires uniform
        // q_chunk_count (checked separately in the mcast eligibility pass).
        const uint32_t ref_q = core_work[segments[chain_order[0]].core_idx]
                                   .head_work[segments[chain_order[0]].head_work_index]
                                   .q_chunk_count;
        bool uniform_q = true;
        for (std::size_t i = 1; i < chain_order.size(); ++i) {
            const auto& seg = segments[chain_order[i]];
            if (core_work[seg.core_idx].head_work[seg.head_work_index].q_chunk_count != ref_q) {
                uniform_q = false;
                break;
            }
        }

        if (uniform_q) {
            // Equal q_chunk_counts make any core a valid injector.
            rotate_injector_to_spread_dram(chain_order, segments, core_work, injector_phys_x);
        } else {
            // Mixed q_chunk_counts — sort descending so heavier cores come first.
            // Each sender forwards only for min(own_q_iters, next_core_q_chunks)
            // iterations, so a heavier sender safely serves a lighter receiver.
            // Stable sort preserves physical topology where q_counts are equal.
            std::stable_sort(chain_order.begin(), chain_order.end(), [&](std::size_t a, std::size_t b) {
                const auto& seg_a = segments[a];
                const auto& seg_b = segments[b];
                return core_work[seg_a.core_idx].head_work[seg_a.head_work_index].q_chunk_count >
                       core_work[seg_b.core_idx].head_work[seg_b.head_work_index].q_chunk_count;
            });
        }

        const auto& inj_seg = segments[chain_order[0]];
        injector_phys_x.push_back(core_work[inj_seg.core_idx].physical_core.x);
        uint32_t batch = core_work[inj_seg.core_idx].head_work[inj_seg.head_work_index].batch;
        uint32_t key = head_id % num_keys;

        log_debug(
            tt::LogOp,
            "Building chain for key {} (batch={}, key={}, {} Q heads per key): {} cores, uniform_q={}, injector "
            "phys_x={}",
            head_id,
            batch,
            key,
            key_q_heads,
            chain_order.size(),
            uniform_q,
            core_work[inj_seg.core_idx].physical_core.x);

        for (std::size_t pos = 0; pos < chain_order.size(); ++pos) {
            const std::size_t idx = chain_order[pos];
            const auto& seg = segments[idx];
            const uint32_t core_idx = seg.core_idx;
            const auto& hw = core_work[core_idx].head_work[seg.head_work_index];
            auto& chain = core_chain_info[core_idx];

            chain.participates = true;
            chain.batch = hw.batch;
            chain.head = hw.head;
            chain.q_chunk_count = hw.q_chunk_count;

            if (pos == 0) {
                chain.is_injector = true;
            }
            if (pos == chain_order.size() - 1) {
                chain.is_sink = true;
            }

            // Set prev core coordinates (previous in wrap order)
            if (pos > 0) {
                const uint32_t prev_core_idx = segments[chain_order[pos - 1]].core_idx;
                if (prev_core_idx < core_work.size()) {
                    chain.prev_physical = core_work[prev_core_idx].physical_core;
                }
            }

            // Set next core coordinates and q_chunk count (next in wrap order)
            if (pos + 1 < chain_order.size()) {
                const std::size_t next_idx = chain_order[pos + 1];
                const uint32_t next_core_idx = segments[next_idx].core_idx;
                if (next_core_idx < core_work.size() &&
                    segments[next_idx].head_work_index < core_work[next_core_idx].head_work.size()) {
                    chain.next_physical = core_work[next_core_idx].physical_core;
                    const auto& next_hw = core_work[next_core_idx].head_work[segments[next_idx].head_work_index];
                    chain.next_core_q_chunks = next_hw.q_chunk_count;
                }
            }

            log_debug(
                tt::LogOp,
                "  Core {} in chain: injector={}, sink={}, q_chunks={}, prev={}, next={}",
                core_idx,
                chain.is_injector,
                chain.is_sink,
                chain.q_chunk_count,
                chain.prev_physical,
                chain.next_physical);
        }

        chains_built++;
        result.chain_lengths.push_back(chain_order.size());
    }

    log_debug(
        tt::LogOp,
        "Chain construction complete: {} chains built, {} skipped due to conflicts",
        chains_built,
        chains_skipped);

    // Third pass: Check multicast eligibility — all-or-nothing policy.
    // First, check if ALL multi-core chains are eligible. Only if every chain
    // qualifies do we configure mcast (compile-time decision for the kernel).
    struct McastCandidate {
        std::vector<uint32_t> core_indices;
        uint32_t ref_q_chunks;
    };
    std::vector<McastCandidate> candidates;
    candidates.reserve(head_segments.size());
    bool all_eligible = true;
    uint32_t& total_multi_core_chains = result.multi_core_chains;

    for (uint32_t head_id = 0; head_id < head_segments.size(); ++head_id) {
        auto& segments = head_segments[head_id];
        if (segments.size() < 2) {
            continue;
        }

        // Collect chain core indices that actually participate in this head's chain
        std::vector<uint32_t> chain_core_indices;
        chain_core_indices.reserve(segments.size());
        for (const auto& seg : segments) {
            if (seg.core_idx < core_chain_info.size() && core_chain_info[seg.core_idx].participates &&
                core_chain_info[seg.core_idx].batch == (head_id / num_keys) &&
                core_chain_info[seg.core_idx].head == (head_id % num_keys)) {
                chain_core_indices.push_back(seg.core_idx);
            }
        }

        if (chain_core_indices.size() < 2) {
            continue;
        }

        total_multi_core_chains++;

        // Check eligibility condition 1: All physical cores share the same Y coordinate
        const uint32_t ref_y = core_work[chain_core_indices[0]].physical_core.y;
        bool same_row = true;
        for (size_t ci = 1; ci < chain_core_indices.size(); ++ci) {
            if (core_work[chain_core_indices[ci]].physical_core.y != ref_y) {
                same_row = false;
                break;
            }
        }

        if (!same_row) {
            all_eligible = false;
            log_debug(tt::LogOp, "Chain key {}: mcast ineligible - cores span multiple rows", head_id);
            break;
        }

        // Eligibility condition 2: no non-chain worker cores inside the mcast rectangle.
        // The mcast rectangle spans [min_x, max_x] on the same row. Any active worker
        // core in that range receives the multicast — if it's not part of the chain,
        // its K/V CB and semaphores get corrupted. This can happen when the q_chunk_count
        // filter creates "gaps" by excluding mid-chain segments with uneven tail work.
        uint32_t min_x = core_work[chain_core_indices[0]].physical_core.x;
        uint32_t max_x = min_x;
        for (const auto& ci : chain_core_indices) {
            uint32_t x = core_work[ci].physical_core.x;
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
        }

        bool has_gap = false;
        for (const auto& seg : segments) {
            if (seg.core_idx >= core_work.size()) {
                continue;
            }
            const auto& phys = core_work[seg.core_idx].physical_core;
            if (phys.y == ref_y && phys.x >= min_x && phys.x <= max_x) {
                bool in_chain = false;
                for (const auto& ci : chain_core_indices) {
                    if (ci == seg.core_idx) {
                        in_chain = true;
                        break;
                    }
                }
                if (!in_chain) {
                    has_gap = true;
                    break;
                }
            }
        }

        if (has_gap) {
            all_eligible = false;
            log_debug(
                tt::LogOp, "Chain key {}: mcast ineligible - non-chain worker core inside mcast rectangle", head_id);
            break;
        }

        // Eligibility condition 3: All chain cores must have the same q_chunk_count.
        // Mcast uses a single sender_wait count — receivers that finish their Q loop
        // early won't signal back, causing the injector to deadlock waiting for
        // missing semaphores.  (Unicast chains handle mixed q via descending sort,
        // but mcast requires strict uniformity.)
        const uint32_t ref_q_chunks = core_chain_info[chain_core_indices[0]].q_chunk_count;
        bool uniform_q_mcast = true;
        for (size_t ci = 1; ci < chain_core_indices.size(); ++ci) {
            if (core_chain_info[chain_core_indices[ci]].q_chunk_count != ref_q_chunks) {
                uniform_q_mcast = false;
                break;
            }
        }

        if (!uniform_q_mcast) {
            all_eligible = false;
            log_debug(tt::LogOp, "Chain key {}: mcast ineligible - mixed q_chunk_counts", head_id);
            break;
        }

        // Defensive: crash in all builds if a non-uniform chain slips past the check above.
        for (const auto& ci : chain_core_indices) {
            TT_FATAL(
                core_chain_info[ci].q_chunk_count == ref_q_chunks,
                "Mcast chain for key {} has non-uniform q_chunk_count: core {} has {} vs ref {}",
                head_id,
                ci,
                core_chain_info[ci].q_chunk_count,
                ref_q_chunks);
        }

        candidates.push_back(McastCandidate{std::move(chain_core_indices), ref_q_chunks});
    }

    // Only configure mcast if ALL multi-core chains are eligible (all-or-nothing)
    // Multicast only pays off on chains of at least 4 cores. On 2-3-core chains it was 6-39% slower than unicast
    // (Blackhole, bs1 32/8 S=512, K/V in L1); from 4 cores up it was 2-16% faster.
    constexpr std::size_t kMinMcastChainCores = 4;
    for (const auto& cand : candidates) {
        if (cand.core_indices.size() < kMinMcastChainCores) {
            all_eligible = false;
            log_debug(
                tt::LogOp, "Mcast off: a chain has {} cores (< {})", cand.core_indices.size(), kMinMcastChainCores);
            break;
        }
    }
    if (all_eligible && !candidates.empty()) {
        mcast_chains = candidates.size();
        for (const auto& cand : candidates) {
            const uint32_t chain_size = cand.core_indices.size();
            const uint32_t num_receivers = chain_size - 1;

            // Find the injector (may not be at index 0 due to rotation)
            uint32_t injector_idx = cand.core_indices[0];
            for (const auto& ci : cand.core_indices) {
                if (core_chain_info[ci].is_injector) {
                    injector_idx = ci;
                    break;
                }
            }

            // Mcast rect covers the full row (min to max physical X across all chain cores).
            // The mcast API excludes the source from destinations automatically.
            uint32_t min_x = core_work[cand.core_indices[0]].physical_core.x;
            uint32_t max_x = min_x;
            for (size_t ci = 1; ci < cand.core_indices.size(); ++ci) {
                uint32_t x = core_work[cand.core_indices[ci]].physical_core.x;
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
            }
            const uint32_t injector_y = core_work[injector_idx].physical_core.y;
            const CoreCoord rect_start = CoreCoord{min_x, injector_y};
            const CoreCoord rect_end = CoreCoord{max_x, injector_y};

            const uint32_t mcast_num_dests = num_receivers;

            // Configure injector
            auto& injector_chain = core_chain_info[injector_idx];
            injector_chain.prev_physical = rect_start;  // mcast rect start
            injector_chain.next_physical = rect_end;    // mcast rect end
            injector_chain.mcast_num_dests = mcast_num_dests;
            injector_chain.mcast_sender_wait = num_receivers;
            injector_chain.next_core_q_chunks = cand.ref_q_chunks;

            // Configure receivers (all non-injector cores)
            for (const auto& ci : cand.core_indices) {
                if (ci == injector_idx) {
                    continue;
                }
                auto& receiver_chain = core_chain_info[ci];
                receiver_chain.prev_physical = core_work[injector_idx].physical_core;
                receiver_chain.next_physical = CoreCoord{0, 0};
                receiver_chain.next_core_q_chunks = 0;
                receiver_chain.is_sink = true;
            }

            log_debug(
                tt::LogOp,
                "Chain: mcast enabled - {} receivers, injector core {} (phys_x={}), num_dests={} -> rect ({},{}) to "
                "({},{})",
                num_receivers,
                injector_idx,
                core_work[injector_idx].physical_core.x,
                mcast_num_dests,
                rect_start.x,
                rect_start.y,
                rect_end.x,
                rect_end.y);
        }
    }

    log_debug(
        tt::LogOp,
        "Multicast eligibility: {}/{} chains using mcast (all-or-nothing)",
        mcast_chains,
        total_multi_core_chains);

    for (uint32_t head_id = 0; head_id < head_segments.size(); ++head_id) {
        for (const auto& seg : head_segments[head_id]) {
            const auto& chain = core_chain_info[seg.core_idx];
            const bool receives = chain.participates && !chain.is_injector && chain.batch == head_id / num_keys &&
                                  chain.head == head_id % num_keys;
            if (!receives) {  // a retained K/V is read once per segment
                result.kv_dram_q_chunks +=
                    retain_kv ? 1 : core_work[seg.core_idx].head_work[seg.head_work_index].q_chunk_count;
            }
        }
    }
    return result;
}

}  // namespace

ProgramDescriptor SDPAOperation::SDPAProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    // Windowed (block-diagonal) attention reuses the regular reader/writer/compute kernels. The mask is
    // synthesized on-device in the writer from cu_window_seqlens (reader streams Q/K/V only) and consumed
    // by the compute via the provided-mask path. Like regular SDPA it honors the streaming-vs-standard
    // selection: streaming kernel when fp32_dest_acc_en is false (Blackhole default), standard otherwise.
    const WindowedMode windowed_mode = operation_attributes.windowed_mode;
    const bool is_windowed = is_windowed_mode(windowed_mode);
    const auto& input_tensor_q = tensor_args.q;
    const auto& input_tensor_k = tensor_args.k;
    const auto& input_tensor_v = tensor_args.v.value_or(tensor_args.k);
    const auto& output_tensor = tensor_return_value;
    const auto& attn_mask = tensor_args.attn_mask;
    const auto& page_table = tensor_args.page_table;
    const auto& attention_sink = tensor_args.attention_sink;
    auto scale = operation_attributes.scale;
    if (not scale.has_value()) {
        scale = 1.0f / std::sqrt(static_cast<float>(input_tensor_q.padded_shape()[-1]));
    }
    // Whether the kernels run their own causal paths (lightweight causal mask, zigzag balancing, causal K
    // bound, chain-forwarding exclusion). Off for windowed causal, which the windowed K range and mask
    // generator realize instead.
    const bool use_causal_kernel = operation_attributes.is_causal && !is_windowed;
    const auto& chunk_start_idx = operation_attributes.chunk_start_idx;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;
    const auto& program_config = operation_attributes.program_config;
    const bool use_mla = operation_attributes.use_mla;
    const bool mla_kv_overlap = use_mla && !tensor_args.v.has_value();
    const uint32_t head_dim_v = operation_attributes.head_dim_v.value_or(input_tensor_q.logical_shape()[3]);
    const auto& sliding_window_size = operation_attributes.sliding_window_size;

    std::size_t q_chunk_size =
        operation_attributes.program_config ? operation_attributes.program_config->q_chunk_size : 32;
    std::size_t k_chunk_size =
        operation_attributes.program_config ? operation_attributes.program_config->k_chunk_size : 32;

    /*
    Q: B x NQH x S x DH
    K: B x NKH x DH x S
    V: B x NKH x S x DH
    attn_mask: B x NQH x S x S  or  B x 1 x S x S
    */

    const auto& q_shape = input_tensor_q.logical_shape();
    const auto& k_shape = input_tensor_k.logical_shape();
    const auto& v_shape = input_tensor_v.logical_shape();
    const uint32_t B = q_shape[0], DH = q_shape[3];
    // Geometry overrides for an HMA-shared paged buffer (see PagedCacheGeometryOverride): when
    // the paged K/V cache was allocated for a different layer's view, the reader must address it
    // with this call's num_kv_heads / block_size (Q already drives head_dim via DHt) rather than
    // the cache's declared shape. Unset ⇒ the cache's own num_kv_heads / block_size. The reader
    // computes physical tile ids manually from these as compile-time args
    // (dataflow_common.hpp virtual_seq_tile_id_to_physical_tile_id).
    const auto kv_geo = resolve_effective_kv_geometry(
        operation_attributes.paged_cache_geometry, use_mla, k_shape[1], v_shape[1], k_shape[2]);
    const uint32_t NKH = kv_geo.nkh;
    const uint32_t NVH = kv_geo.nvh;
    const uint32_t effective_kv_block_size = kv_geo.block_size;
    // Q-head crossing (gqa_crossing_factor): only the concatenated output layout needs the true head and sequence
    // length (writer args 28 / 29).
    // Softmax-statistics output (SDPAParams::return_stats). Off: no define, no extra CB, compile-time or
    // runtime args, so the legacy kernels are unchanged.
    const bool return_stats = operation_attributes.return_stats;
    TT_FATAL(return_stats == tensor_args.stats_output.has_value(), "return_stats requires a stats_output tensor");
    const bool crossing_eligible = !return_stats && !operation_attributes.is_causal && !is_windowed &&
                                   !attn_mask.has_value() &&
                                   !page_table.has_value() && !attention_sink.has_value() &&
                                   !chunk_start_idx.has_value() && !tensor_args.chunk_start_idx_tensor.has_value() &&
                                   !sliding_window_size.has_value() && !use_mla && tensor_args.v.has_value() &&
                                   NKH == k_shape[1] && NVH == NKH && q_shape[2] % TILE_HEIGHT == 0 &&
                                   input_tensor_q.padded_shape()[2] == q_shape[2];
    const CoreCoord crossing_grid = program_config.has_value()
                                        ? program_config->compute_with_storage_grid_size
                                        : input_tensor_q.device()->compute_with_storage_grid_size();
    const uint32_t gqa_pack = gqa_crossing_factor(
        crossing_eligible, B, q_shape[1], NKH, q_shape[2], q_chunk_size, crossing_grid.x * crossing_grid.y);
    const uint32_t NQH = q_shape[1] / gqa_pack, Sq = q_shape[2] * gqa_pack;

    // In flash mla prefill, we have to support the case where NKH != NVH
    // We are calling op with the following shapes:
    // q - [B, NHQ, Sq, DH_qk]
    // k - [B, 1, Sk, DH_qk]
    // v - [B, NVH, Sk, DH_v]
    // k head is in latent space, and is reused across all q heads

    // Paged cache parameters when in chunked mode
    const bool flexible_chunked = operation_attributes.chunk_start_idx_tensor.has_value();
    const bool is_chunked_legacy = chunk_start_idx.has_value() && !flexible_chunked;
    const bool is_chunked = is_chunked_legacy || flexible_chunked;
    // For flexible chunked: max prefix length = page_table num_pages * block_size (from K/V layout).
    uint32_t max_prefix_tokens_flexible = 0;
    if (is_chunked && flexible_chunked) {
        const uint32_t block_size_for_sk = effective_kv_block_size;
        const uint32_t max_blocks = page_table.value().padded_shape()[1];
        max_prefix_tokens_flexible = max_blocks * block_size_for_sk;
    }
    // In chunked mode: legacy uses chunk_start_idx + Sq; flexible uses Sq + max prefix from page table.
    const uint32_t Sk = is_chunked
                            ? (flexible_chunked ? (Sq + max_prefix_tokens_flexible) : (chunk_start_idx.value() + Sq))
                            : k_shape[2];

    /*
    Note about tensor shapes:
    SDPA inputs may be padded on the sequence length dimension. In addition,
    q_chunk_size and k_chunk_size don't have to divide the valid sequence length.
    Internally, the kernels pad tensors up to nearest multiple of the larger chunk size
    and handle masking pad tokens when appropriate.
    */

    // Calculate padded sequence length
    const uint32_t padded_Sq = std::ceil(static_cast<float>(Sq) / q_chunk_size) * q_chunk_size;
    const uint32_t padded_Sk = std::ceil(static_cast<float>(Sk) / k_chunk_size) * k_chunk_size;

    const uint32_t Sqt = padded_Sq / TILE_HEIGHT;
    const uint32_t Skt = padded_Sk / TILE_HEIGHT;
    const uint32_t DHt = DH / TILE_WIDTH;
    const uint32_t vDHt = use_mla ? head_dim_v / TILE_WIDTH : DHt;

    const uint32_t valid_Sqt = std::ceil(static_cast<float>(Sq) / TILE_HEIGHT);
    const uint32_t valid_Skt = std::ceil(static_cast<float>(Sk) / TILE_HEIGHT);
    /*
    For non-causal case with Q/K padding:
    - If user provides a mask: reader reads unpadded mask and fills padded K positions with -inf
    - If no mask provided: writer generates a mask with 0 for valid K and -inf for padded K
    In causal case, the causal mask naturally handles masking of padded K tokens.
    */
    const bool use_padded_mask = (!use_causal_kernel) && ((padded_Sk != Sk) || (padded_Sq != Sq));

    const uint32_t Sq_chunk_t = q_chunk_size / TILE_HEIGHT;
    const uint32_t Sk_chunk_t = k_chunk_size / TILE_HEIGHT;
    const uint32_t q_num_chunks = padded_Sq / q_chunk_size;
    const uint32_t k_num_chunks = padded_Sk / k_chunk_size;
    const bool use_provided_mask = attn_mask.has_value();
    const bool broadcast_provided_mask_batch = use_provided_mask ? (attn_mask.value().logical_shape()[0] == 1) : false;
    const bool broadcast_provided_mask_heads = use_provided_mask ? (attn_mask.value().logical_shape()[1] == 1) : false;
    // Windowed mode synthesizes the mask in the writer; the compute consumes it through the provided-mask
    // path even though there is no attn_mask tensor (and the reader does not read one).
    const bool compute_use_provided_mask = use_provided_mask || is_windowed;
    // Windowed masks are complete dense masks synthesized from cu_window_seqlens. They already cover padding
    // positions outside the final boundary, so the generic generated-padding-mask paths must stay disabled.
    const bool generated_padding_mask = use_padded_mask && !is_windowed;
    const bool use_mask_block_map = tensor_args.attn_mask_block_map.has_value();
    const bool use_k_range_ctrl = is_windowed || use_mask_block_map;

    // log_debug all of the above
    log_debug(tt::LogOp, "B: {}", B);
    log_debug(tt::LogOp, "NQH: {}", NQH);
    log_debug(tt::LogOp, "NVH: {}", NVH);
    log_debug(tt::LogOp, "Sq: {}", Sq);
    log_debug(tt::LogOp, "Sk: {}", Sk);
    log_debug(tt::LogOp, "padded_Sq: {}", padded_Sq);
    log_debug(tt::LogOp, "padded_Sk: {}", padded_Sk);
    log_debug(tt::LogOp, "valid_Sqt: {}", valid_Sqt);
    log_debug(tt::LogOp, "valid_Skt: {}", valid_Skt);
    log_debug(tt::LogOp, "DH: {}", DH);
    log_debug(tt::LogOp, "Sqt: {}", Sqt);
    log_debug(tt::LogOp, "Skt: {}", Skt);
    log_debug(tt::LogOp, "DHt: {}", DHt);
    log_debug(tt::LogOp, "vDHt: {}", vDHt);
    log_debug(tt::LogOp, "Sq_chunk_t: {}", Sq_chunk_t);
    log_debug(tt::LogOp, "Sk_chunk_t: {}", Sk_chunk_t);
    log_debug(tt::LogOp, "q_chunk_size: {}", q_chunk_size);
    log_debug(tt::LogOp, "k_chunk_size: {}", k_chunk_size);
    log_debug(tt::LogOp, "q_num_chunks: {}", q_num_chunks);
    log_debug(tt::LogOp, "k_num_chunks: {}", k_num_chunks);
    log_debug(tt::LogOp, "NKH: {}", NKH);
    log_debug(tt::LogOp, "sliding_window_size: {}", sliding_window_size.has_value() ? sliding_window_size.value() : 0);

    const auto chunked = compute_chunked_params(
        is_chunked,
        is_chunked_legacy,
        flexible_chunked,
        chunk_start_idx,
        page_table,
        effective_kv_block_size,
        q_chunk_size);
    const uint32_t chunked_q_chunk_offset = chunked.chunked_q_chunk_offset;
    const uint32_t block_size = chunked.block_size;
    const uint32_t block_size_t = chunked.block_size_t;
    [[maybe_unused]] const uint32_t max_blocks_per_seq = chunked.max_blocks_per_seq;
    const uint32_t page_table_stick_size = chunked.page_table_stick_size;
    const tt::DataFormat page_table_df = tt::DataFormat::Int32;
    // Log page table info
    log_debug(tt::LogOp, "is_chunked: {}", is_chunked);
    if (is_chunked) {
        log_debug(tt::LogOp, "block_size: {}", block_size);
        log_debug(tt::LogOp, "block_size_t: {}", block_size_t);
        log_debug(tt::LogOp, "max_blocks_per_seq: {}", max_blocks_per_seq);
        log_debug(tt::LogOp, "page_table_stick_size: {}", page_table_stick_size);
        log_debug(tt::LogOp, "page_table_df: {}", page_table_df);
    }

    MeshDevice* device = input_tensor_q.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_kernel_config);

    auto* q_buffer = input_tensor_q.buffer();
    auto* k_buffer = input_tensor_k.buffer();
    auto* v_buffer = input_tensor_v.buffer();
    auto* mask_buffer = attn_mask.has_value() ? attn_mask.value().buffer() : nullptr;
    auto* attention_sink_buffer = attention_sink.has_value() ? attention_sink.value().buffer() : nullptr;
    // page_table and chunk_start_idx must be BufferBindings (not raw address writes);
    // otherwise their addresses go stale on descriptor cache hits.
    auto* page_table_buffer = is_chunked ? page_table.value().buffer() : nullptr;
    auto* chunk_start_idx_buffer = flexible_chunked ? tensor_args.chunk_start_idx_tensor.value().buffer() : nullptr;

    auto* out0_buffer = output_tensor.buffer();

    bool use_attention_sink = attention_sink.has_value();

    CoreCoord grid_size = program_config.has_value() ? program_config->compute_with_storage_grid_size
                                                     : device->compute_with_storage_grid_size();
    const bool exp_approx_mode = get_exp_approx_mode(program_config);

    auto core_grid = CoreRangeSet(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    uint32_t num_cores = grid_size.x * grid_size.y;

    TT_FATAL(
        num_cores <= device->compute_with_storage_grid_size().x * device->compute_with_storage_grid_size().y,
        "Provided grid must not contain more cores than the device. Got {} cores, expected at most {} cores.",
        num_cores,
        device->compute_with_storage_grid_size().x * device->compute_with_storage_grid_size().y);

    TT_FATAL(num_cores > 0, "SDPA requires a non-empty core grid; got num_cores=0.");

    // Global Q scheduling is the single-chip default: distribute the flat B*NQH*q_num_chunks
    // Q-chunk space evenly across cores. Pair-distribute when causal + even q_num_chunks so every
    // core gets balanced light/heavy work after the shared zigzag remap (reader/writer/compute CT 32/20/29).
    const uint32_t total_q_chunks = B * NQH * q_num_chunks;
    const bool chunked_single_q = is_chunked && use_causal_kernel && !is_windowed && ttnn::gemma4_12b_p300::chunked_single_q();
    const bool global_q_pair_distribute = use_causal_kernel && (q_num_chunks % 2 == 0) && !chunked_single_q;
    uint32_t global_q_base_chunks_per_core = 0;
    uint32_t global_q_cores_doing_extra = 0;
    uint32_t global_q_extra_chunks_per_core = 0;
    if (global_q_pair_distribute) {
        const uint32_t total_pairs = total_q_chunks / 2;
        global_q_base_chunks_per_core = (total_pairs / num_cores) * 2;
        global_q_cores_doing_extra = total_pairs % num_cores;
        global_q_extra_chunks_per_core = 2;
    } else {
        global_q_base_chunks_per_core = total_q_chunks / num_cores;
        global_q_cores_doing_extra = total_q_chunks % num_cores;
        global_q_extra_chunks_per_core = 1;
    }
    const uint32_t max_global_q_chunks_per_core =
        global_q_base_chunks_per_core + (global_q_cores_doing_extra > 0 ? global_q_extra_chunks_per_core : 0);

    const uint32_t q_buffer_factor = (max_global_q_chunks_per_core > 1) ? 2 : 1;

    // Host code is responsible for determining matmul configuration
    const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;
    const uint32_t qk_in0_block_w = DHt;

    auto [qk_out_subblock_h, qk_out_subblock_w] =
        detail::determine_largest_subblock_size(Sq_chunk_t, Sk_chunk_t, dst_size);

    const uint32_t fp32_tile_bytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t l1_budget_bytes =
        device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const bool use_streaming_compute = can_use_streaming_compute(fp32_dest_acc_en);
    // Opt-in (TTNN_NANBEIGE_PRECISION): preserve online attention state across long exact chunked prefill.
    // inkling_2_mini's chunked_scaled_dot_product_attention_ext (return_stats, or an attn_mask, which chunked
    // mode rejected before) keeps the program it was validated with under either switch.
    const bool fp32_online_state = ttnn::nanbeige::precision() && fp32_dest_acc_en && !exp_approx_mode &&
                                   flexible_chunked && !use_attention_sink && device->arch() == tt::ARCH::BLACKHOLE &&
                                   !return_stats && !use_provided_mask;

    // Opt-in exact running row sum on the legacy kernel (see legacy_fp32_row_sum_enabled). Its SFPU helpers are the
    // online-state ones, so the same arch and feature limits apply; the fp32 online state already includes it.
    const bool legacy_fp32_row_sum = legacy_fp32_row_sum_enabled() && fp32_dest_acc_en && !use_streaming_compute &&
                                     !fp32_online_state && !use_attention_sink && !return_stats &&
                                     device->arch() == tt::ARCH::BLACKHOLE;

    const bool has_sliding_window = sliding_window_size.value_or(0) != 0;
    // Opt-in K-loop narrowing of causal sliding-window chunked calls on the legacy kernel (see
    // legacy_sliding_narrow_enabled). No K/V chains here: sliding-window calls never build them.
    const bool legacy_sliding_narrow = legacy_sliding_narrow_enabled() && has_sliding_window && is_chunked &&
                                       use_causal_kernel && !use_streaming_compute && !is_windowed &&
                                       !use_mask_block_map && !use_provided_mask;
    // A user-provided dense mask on the streaming path takes its own per-chunk apply
    // (apply_provided_mask_streaming) and must win over the structured lightweight palette: forcing
    // lightweight_mask false (via !use_provided_mask below) routes cb_mask_in sizing/dtype to the
    // full Sq×Sk provided-mask branch instead of the 1–4-tile palette.
    const bool lightweight_causal = use_causal_kernel && !use_provided_mask && !is_windowed && !has_sliding_window;
    const bool lightweight_streaming_mask = use_streaming_compute && !use_provided_mask && !is_windowed &&
                                            (use_causal_kernel || has_sliding_window || generated_padding_mask);
    const bool lightweight_mask = lightweight_causal || lightweight_streaming_mask;
    // Non-causal partial-tile K (Sk % TILE != 0) needs a partial-tile mask in cb_mask_in.
    // Not used for a dense provided mask (the reader neginf-fills padded positions in the mask).
    const uint32_t k_partial_col =
        (use_streaming_compute && generated_padding_mask && !use_provided_mask && (Sk % TILE_HEIGHT != 0))
            ? (Sk % TILE_HEIGHT)
            : 0;
    const bool lw_partial_active = (k_partial_col > 0);
    const uint32_t kv_retain =
        kv_retain_group(use_streaming_compute && !is_chunked && !use_mla, k_num_chunks, NQH, NKH, NVH);
    // Causal chunked calls of one chunk start take the causal prefix chains when opted in (see
    // chunked_kv_chains_enabled); the reader counts each Q chunk's K chunks from the chunk start (a chunk_start_idx
    // tensor is read on the device, so pair uniformity is checked at start 0: with a start that is a multiple of the K
    // chunk both counts of a pair shift by the same amount; otherwise only the balance of the pairs differs).
    const bool chunked_kv_chains = is_chunked && use_causal_kernel && chunked_kv_chains_enabled() &&
                                   !(flexible_chunked && tensor_args.chunk_start_idx_tensor->logical_shape()[0] > 1);
    // 0: no K/V chains, 1: the non causal lock step chain, 2 and 3: causal prefix chains (see build_causal_chains).
    const bool block_float_kv =
        input_tensor_k.dtype() == DataType::BFLOAT8_B || input_tensor_k.dtype() == DataType::BFLOAT4_B;
    // Opt-in causal chains for chunked (paged) calls: the reader forwards paged K/V chunks and shares every Q chunk's
    // prefix (offset by the chunk start), not only the heavy zigzag halves. Measured (Blackhole, hd 512, 8 Q heads per
    // KV head, bfp8 K/V, fp32 DEST, 4096 rows at a 28672 prefix): the re-reads cost ~14 of 37 ms without chains, so
    // the fp32 DEST rule below (compute bound for a non-paged call) does not hold here.
    const bool chunked_chains = is_chunked && use_causal_kernel && !has_sliding_window && !is_windowed &&
                                !use_attention_sink && !use_mla && ttnn::gemma4_12b_p300::chunked_kv_chains();
    // With TTNN_SDPA_CHUNKED_KV_CHAINS (chunked_kv_chains above) the chains take its rules instead (mode, pooling, Q
    // chunks; the reader gets SDPA_CHUNKED_KV_CHAINS). Each switch is set by one adapter only, in its own process.
    const uint32_t kv_chain_mode_default = kv_chain_mode_for(
        use_causal_kernel,
        device->arch() == tt::ARCH::BLACKHOLE,
        causal_chains_pay(num_cores, DHt, input_tensor_k.dtype() == DataType::BFLOAT16, fp32_dest_acc_en),
        (!is_chunked || chunked_chains || chunked_kv_chains) && !has_sliding_window && !is_windowed,
        kv_retain != 0,
        (global_q_pair_distribute || chunked_chains) && !use_provided_mask,
        fp32_dest_acc_en && !use_streaming_compute && block_float_kv && !chunked_chains,
        q_num_chunks,
        Sq_chunk_t,
        Sk_chunk_t,
        Skt,
        chunked_kv_chains && is_chunked_legacy ? chunked_q_chunk_offset : 0u);
    const uint32_t kv_chain_mode =
        chunked_kv_chains ? chunked_kv_chains_mode(kv_chain_mode_default) : kv_chain_mode_default;
    const bool kv_chains_possible = kv_chain_mode != 0;
    const bool remainder_on_last_cores = remainder_goes_to_last_cores(
        use_causal_kernel,
        device->arch() == tt::ARCH::BLACKHOLE,
        global_q_cores_doing_extra,
        num_cores,
        device->compute_with_storage_grid_size().x * device->compute_with_storage_grid_size().y,
        kv_chain_mode,
        input_tensor_q.dtype());
    const uint32_t global_q_first_extra_core = remainder_on_last_cores ? (num_cores - global_q_cores_doing_extra) : 0u;
    auto global_q_range_for_core = [&](uint32_t i) {
        return global_q_range(
            i,
            global_q_first_extra_core,
            global_q_cores_doing_extra,
            global_q_base_chunks_per_core,
            global_q_extra_chunks_per_core,
            total_q_chunks);
    };
    const bool kv_chain_semaphores = !use_causal_kernel || kv_chains_possible;
    const uint32_t chain_heads_per_group = (NKH == NVH && NQH % NKH == 0) ? NQH / NKH : 1;
    uint32_t mask_tiles = lightweight_mask
                              ? lightweight_mask_tile_count(use_causal_kernel, has_sliding_window, lw_partial_active)
                              : Sq_chunk_t * Sk_chunk_t * 2;  // double buffer
    // Upper bound on the non K/V CBs, counting the mask, row maxes and small CBs at fp32.
    const uint32_t kv_chunk_bytes =
        Sk_chunk_t * (DHt * tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input_tensor_k.dtype())) +
                      vDHt * tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input_tensor_v.dtype())));
    const uint32_t other_cb_bytes_bound =
        Sq_chunk_t * DHt * q_buffer_factor *
            tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input_tensor_q.dtype())) +
        (Sq_chunk_t * Sk_chunk_t + 2 * Sq_chunk_t * vDHt + 2 * Sq_chunk_t) *
            tt::tile_size(fp32_dest_intermediate_dataformat(fp32_dest_acc_en)) +
        Sq_chunk_t * vDHt * tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype())) +
        (mask_tiles + 3 * Sq_chunk_t + 8) * fp32_tile_bytes;
    const uint32_t kv_slots =
        kv_chain_slots(kv_chain_mode, Sk_chunk_t, kv_chunk_bytes, other_cb_bytes_bound, l1_budget_bytes);
    // These tile capacity counts for CBs need to match the number of tiles expected by the kernel (softmax.cpp)
    uint32_t q_tiles = Sq_chunk_t * DHt * q_buffer_factor;
    uint32_t k_tiles = Sk_chunk_t * DHt * kv_slots;
    uint32_t v_tiles = Sk_chunk_t * vDHt * kv_slots;
    uint32_t qk_tiles = Sq_chunk_t * Sk_chunk_t;
    uint32_t out_im_tiles = Sq_chunk_t * vDHt;
    uint32_t out0_t = Sq_chunk_t * vDHt;  // finalized below once out_out_subblock_h is known
    uint32_t scale_tiles = 1;
    uint32_t statistics_tiles = Sq_chunk_t;  // Single column of values in each iteration
    // Streaming compute broadcasts the per-head scalar directly; legacy compute consumes one
    // expanded first-column tile per Q row.
    uint32_t attention_sink_tiles = attention_sink_tile_count(use_attention_sink, use_streaming_compute, Sq_chunk_t);

    // log all values
    log_debug(tt::LogOp, "q_tiles: {}", q_tiles);
    log_debug(tt::LogOp, "k_tiles: {}", k_tiles);
    log_debug(tt::LogOp, "v_tiles: {}", v_tiles);
    log_debug(tt::LogOp, "mask_tiles: {}", mask_tiles);
    log_debug(tt::LogOp, "qk_tiles: {}", qk_tiles);
    log_debug(tt::LogOp, "scale_tiles: {}", scale_tiles);
    log_debug(tt::LogOp, "statistics_tiles: {}", statistics_tiles);
    log_debug(tt::LogOp, "attention_sink_tiles: {}", attention_sink_tiles);

    const uint32_t qk_in0_num_subblocks = Sq_chunk_t / qk_out_subblock_h;
    const uint32_t qk_in1_num_subblocks = Sk_chunk_t / qk_out_subblock_w;

    // now for out0
    const uint32_t out_in0_block_w = Sk_chunk_t;

    auto [out_out_subblock_h, out_out_subblock_w] =
        detail::determine_largest_subblock_size(Sq_chunk_t, vDHt, dst_size, use_streaming_compute ? 2 : UINT32_MAX);

    const uint32_t out_in0_num_subblocks = Sq_chunk_t / out_out_subblock_h;
    const uint32_t out_in1_num_subblocks = vDHt / out_out_subblock_w;

    // Streaming: shrink cb_out to a 2-slot ping-pong (see sdpa_subblock_utils.hpp).
    if (use_streaming_compute) {
        out0_t = detail::streaming_cb_out_tiles(out_out_subblock_h, out_out_subblock_w, dst_size, Sq_chunk_t, vDHt);
        TT_FATAL(
            Sq_chunk_t % out_out_subblock_h == 0,
            "Streaming cb_out drain requires Sq_chunk_t ({}) divisible by out_out_subblock_h ({})",
            Sq_chunk_t,
            out_out_subblock_h);
    }
    log_debug(tt::LogOp, "out0_t: {}", out0_t);
    log_debug(tt::LogOp, "use_streaming_compute: {}", use_streaming_compute);

    // log all values
    log_debug(tt::LogOp, "dst_size: {}", dst_size);
    log_debug(tt::LogOp, "qk_in0_block_w: {}", qk_in0_block_w);
    log_debug(tt::LogOp, "qk_out_subblock_w: {}", qk_out_subblock_w);
    log_debug(tt::LogOp, "qk_out_subblock_h: {}", qk_out_subblock_h);
    log_debug(tt::LogOp, "qk_in0_num_subblocks: {}", qk_in0_num_subblocks);
    log_debug(tt::LogOp, "qk_in1_num_subblocks: {}", qk_in1_num_subblocks);
    log_debug(tt::LogOp, "out_in0_block_w: {}", out_in0_block_w);
    log_debug(tt::LogOp, "out_out_subblock_w: {}", out_out_subblock_w);
    log_debug(tt::LogOp, "out_out_subblock_h: {}", out_out_subblock_h);
    log_debug(tt::LogOp, "out_in0_num_subblocks: {}", out_in0_num_subblocks);
    log_debug(tt::LogOp, "out_in1_num_subblocks: {}", out_in1_num_subblocks);

    // Determine granularity for statistics computation
    // Each granularity must evenly divide its tile count to avoid dropping tiles
    const uint32_t stats_granularity = detail::find_valid_granularity(Sq_chunk_t, dst_size);
    const uint32_t sub_exp_granularity = detail::find_valid_granularity(Sk_chunk_t, dst_size);
    // DHT_GRANULARITY is used in the kernel with both DHt and vDHt as the cols parameter,
    // so the granularity must evenly divide both to avoid dropping tiles.
    const uint32_t dht_granularity = compute_dht_granularity(DHt, vDHt, dst_size);
    const uint32_t reduce_granularity = detail::find_valid_granularity(Sq_chunk_t, dst_size / 2);

    // Log these
    log_debug(tt::LogOp, "stats_granularity: {}", stats_granularity);
    log_debug(tt::LogOp, "sub_exp_granularity: {}", sub_exp_granularity);
    log_debug(tt::LogOp, "dht_granularity: {}", dht_granularity);
    log_debug(tt::LogOp, "reduce_granularity: {}", reduce_granularity);

    // Reduce ops need to multiply by a scalar. We always want to multiply by 1.0f
    class bfloat16 bfloat_identity_scalar(1.0f);
    uint32_t packed_identity_scalar = pack_two_bfloat16_into_uint32({bfloat_identity_scalar, bfloat_identity_scalar});

    const uint32_t scale_packed = std::bit_cast<uint32_t>(scale.value_or(1.0f));

    const bool use_zigzag_balancing = use_causal_kernel;

    const WriterGqaPackArgs writer_gqa_pack =
        writer_gqa_pack_args(operation_attributes.output_concat_heads, gqa_pack, q_shape[2] / TILE_HEIGHT);

    std::vector<uint32_t> reader_compile_time_args = {// interleaved accessor args
                                                      B,
                                                      NQH,
                                                      NKH,
                                                      NVH,
                                                      Skt,
                                                      valid_Sqt,
                                                      valid_Skt,
                                                      DHt,
                                                      vDHt,
                                                      Sq_chunk_t,
                                                      q_num_chunks,
                                                      Sk_chunk_t,
                                                      k_num_chunks,
                                                      num_cores,
                                                      static_cast<uint32_t>(use_causal_kernel),
                                                      static_cast<uint32_t>(use_provided_mask),
                                                      static_cast<uint32_t>(broadcast_provided_mask_batch),
                                                      static_cast<uint32_t>(broadcast_provided_mask_heads),
                                                      static_cast<uint32_t>(generated_padding_mask),
                                                      static_cast<uint32_t>(is_chunked),
                                                      block_size_t,
                                                      page_table_stick_size,
                                                      static_cast<uint32_t>(use_attention_sink),
                                                      static_cast<uint32_t>(use_mla),
                                                      static_cast<uint32_t>(mla_kv_overlap),
                                                      qk_out_subblock_h,
                                                      sliding_window_size.value_or(0),
                                                      static_cast<uint32_t>(use_streaming_compute)};

    // Placeholder semaphore IDs for KV chain forwarding (will be filled later if enabled)
    // Add these BEFORE TensorAccessorArgs to keep indexing consistent with kernel expectations
    const auto sem_args_offset = reader_compile_time_args.size();
    reader_compile_time_args.push_back(0);  // sender_semaphore_id placeholder
    reader_compile_time_args.push_back(0);  // receiver_semaphore_id placeholder
    reader_compile_time_args.push_back(0);  // valid_semaphore_id placeholder
    reader_compile_time_args.push_back(0);  // mcast_enabled placeholder
    reader_compile_time_args.push_back(static_cast<uint32_t>(use_zigzag_balancing));  // arg 32
    reader_compile_time_args.push_back(static_cast<uint32_t>(windowed_mode));         // arg 33: K-range narrowing
    reader_compile_time_args.push_back(kv_chain_mode);                                // arg 34
    reader_compile_time_args.push_back(static_cast<uint32_t>(use_mask_block_map));    // arg 35
    reader_compile_time_args.push_back(kv_slots);                                     // arg 36: K/V CB depth in chunks
    reader_compile_time_args.push_back(0);  // arg 37: fwd_done_semaphore_id placeholder
    reader_compile_time_args.push_back(kv_retain);  // arg 38: K/V retention, Q heads per retention key (0 = off)

    TensorAccessorArgs(input_tensor_q.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(input_tensor_k.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(input_tensor_v.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(attn_mask.has_value() ? attn_mask->buffer() : nullptr).append_to(reader_compile_time_args);
    TensorAccessorArgs(page_table.has_value() ? page_table->buffer() : nullptr).append_to(reader_compile_time_args);
    TensorAccessorArgs(attention_sink.has_value() ? attention_sink->buffer() : nullptr)
        .append_to(reader_compile_time_args);
    TensorAccessorArgs(flexible_chunked ? tensor_args.chunk_start_idx_tensor.value().buffer() : nullptr)
        .append_to(reader_compile_time_args);
    // Windowed K-range narrowing: the reader needs its own view of cu_window_seqlens and the per-device
    // Q-offset tensor to compute each Q chunk's [k_lo, k_hi) — same placeholder rule as the writer's pair.
    TensorAccessorArgs(buffer_or_null(tensor_args.cu_window_seqlens)).append_to(reader_compile_time_args);
    TensorAccessorArgs(buffer_or_null(tensor_args.windowed_q_token_offset_tensor)).append_to(reader_compile_time_args);
    TensorAccessorArgs(buffer_or_null(tensor_args.attn_mask_block_map)).append_to(reader_compile_time_args);

    // Set up semaphore IDs for KV chain forwarding.
    // In the descriptor pattern, semaphore IDs are explicit sequential integers
    // matching the order they are pushed into desc.semaphores below.
    uint32_t sender_semaphore_id = 0;
    uint32_t receiver_semaphore_id = 0;
    uint32_t valid_semaphore_id = 0;
    // Causal chains only: the writer counts finished forwards here, the reader waits on it before reusing a slot.
    uint32_t fwd_done_semaphore_id = 0;

    if (kv_chain_semaphores) {
        sender_semaphore_id = 0;
        receiver_semaphore_id = 1;
        valid_semaphore_id = 2;

        // Update the placeholder compile-time args with actual semaphore IDs
        reader_compile_time_args[sem_args_offset + 0] = sender_semaphore_id;
        reader_compile_time_args[sem_args_offset + 1] = receiver_semaphore_id;
        reader_compile_time_args[sem_args_offset + 2] = valid_semaphore_id;
        if (kv_chain_mode >= 2) {
            fwd_done_semaphore_id = 3;
            reader_compile_time_args[sem_args_offset + 9] = fwd_done_semaphore_id;
        }

        log_debug(
            tt::LogOp,
            "KV chain forwarding enabled - created semaphores: sender={}, receiver={}, valid={}",
            sender_semaphore_id,
            receiver_semaphore_id,
            valid_semaphore_id);
    }

    std::vector<uint32_t> writer_compile_time_args = {
        // interleaved accessor args
        B,
        NQH,
        valid_Sqt,
        Sk,
        vDHt,
        Sq_chunk_t,
        q_num_chunks,
        Sk_chunk_t,
        k_num_chunks,
        packed_identity_scalar,
        num_cores,
        static_cast<uint32_t>(use_causal_kernel),
        static_cast<uint32_t>(use_provided_mask),
        static_cast<uint32_t>(generated_padding_mask),
        static_cast<uint32_t>(is_chunked),
        sliding_window_size.value_or(0),
        static_cast<uint32_t>(lightweight_mask),       // arg 16: lightweight mask
        static_cast<uint32_t>(use_streaming_compute),  // arg 17: row-grouped cb_out drain
        out_out_subblock_h,                            // arg 18: drain group height
        k_partial_col,                                 // arg 19: K partial-tile col (0 = no partial)
        static_cast<uint32_t>(use_zigzag_balancing),   // arg 20
        static_cast<uint32_t>(windowed_mode),          // arg 21: windowed block-diagonal mask generation
        static_cast<uint32_t>(operation_attributes.output_concat_heads),  // arg 22: concat-heads output layout
        sender_semaphore_id,           // arg 23: causal chains, the writer forwards K/V
        receiver_semaphore_id,         // arg 24
        valid_semaphore_id,            // arg 25
        fwd_done_semaphore_id,         // arg 26
        kv_chain_mode,                 // arg 27
        writer_gqa_pack.gqa_pack,      // arg 28: query heads per packed head
        writer_gqa_pack.gqa_pack_sqt,  // arg 29: row tiles per query head
    };

    // out accessor, then the cu_window accessor chained right after it (before the CB-id block) so the
    // accessor offset chain stays intact. nullptr when not windowed (consistent placeholder).
    TensorAccessorArgs(output_tensor.buffer()).append_to(writer_compile_time_args);
    TensorAccessorArgs(buffer_or_null(tensor_args.cu_window_seqlens)).append_to(writer_compile_time_args);
    // Then the per-device Q-offset accessor. Same chain, same placeholder rule: nullptr when the caller
    // passed the offset as a scalar (or is not windowed), in which case the writer never reads it.
    TensorAccessorArgs(buffer_or_null(tensor_args.windowed_q_token_offset_tensor)).append_to(writer_compile_time_args);

    std::vector<uint32_t> compute_compile_time_args = {
        // matmul args
        Skt,  // Padded K tile count — used by standard SDPA path for loop bounds
        DHt,
        vDHt,
        Sq_chunk_t,
        q_num_chunks,
        Sk_chunk_t,
        k_num_chunks,
        qk_in0_block_w,
        qk_out_subblock_w,
        qk_out_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_in0_block_w,
        out_out_subblock_w,
        out_out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        static_cast<uint32_t>(use_causal_kernel),
        static_cast<uint32_t>(compute_use_provided_mask),
        static_cast<uint32_t>(generated_padding_mask),
        static_cast<uint32_t>(is_chunked),
        scale_packed,
        sliding_window_size.value_or(0),
        static_cast<std::uint32_t>(use_attention_sink),
        static_cast<std::uint32_t>(use_streaming_compute),  // arg 26
        valid_Skt,                                    // arg 27: unpadded K tile count for streaming padded_k_tiles
        k_partial_col,                                // arg 28: K partial-tile col (0 = no partial)
        static_cast<uint32_t>(use_zigzag_balancing),  // arg 29: unified zigzag remap
        static_cast<uint32_t>(use_k_range_ctrl || legacy_sliding_narrow),  // arg 28: K-range narrowing (windowed
                                                                           // mode, a mask block map, or legacy sliding)
        kv_retain,  // arg 29: K/V retention, Q heads per retention key (0 = off)
    };

    std::map<std::string, std::string> defines_map;
    // Per-row chunk starts: a [batch] chunk_start_idx tensor (validation accepted only [1] before).
    const bool batched_chunk_start = flexible_chunked && tensor_args.chunk_start_idx_tensor->logical_shape()[0] > 1;
    if (batched_chunk_start) {
        defines_map["BATCHED_CHUNK_START"] = "1";
    }
    if (chunked_kv_chains && kv_chain_mode >= 2) {
        // The reader's chunked chain rules for TTNN_SDPA_CHUNKED_KV_CHAINS (no minimum prefix; Q chunks per _ALLQ).
        defines_map["SDPA_CHUNKED_KV_CHAINS"] = "1";
        if (chunked_kv_chains_all_q()) {
            defines_map["SDPA_CHAIN_ALL_Q_CHUNKS"] = "1";
        }
    }
    if (legacy_sliding_narrow) {
        defines_map["SDPA_LEGACY_SLIDING_NARROW"] = "1";
    }
    // Opt-in exp of the scores on the legacy kernel (see legacy_fast_exp_level); not with the fp32 score math.
    if (const uint32_t fast_exp = legacy_fast_exp_level();
        fast_exp != 0 && fp32_dest_acc_en && !use_streaming_compute && !exp_approx_mode && !fp32_online_state &&
        device->arch() == tt::ARCH::BLACKHOLE) {
        defines_map["SDPA_FAST_EXP"] = std::to_string(fast_exp);
    }
    if (legacy_fp32_row_sum) {
        defines_map["SDPA_FP32_ROW_SUM"] = "1";
        if (output_tensor.dtype() == DataType::BFLOAT16) {
            defines_map["SDPA_FP32_ONLINE_BF16_OUTPUT"] = "1";
        }
    }
    defines_map["STATS_GRANULARITY"] = std::to_string(stats_granularity);
    defines_map["SUB_EXP_GRANULARITY"] = std::to_string(sub_exp_granularity);
    defines_map["DHT_GRANULARITY"] = std::to_string(dht_granularity);
    defines_map["REDUCE_GRANULARITY"] = std::to_string(reduce_granularity);
    defines_map["EXP_APPROX_MODE"] = std::to_string(exp_approx_mode);
    if (fp32_dest_acc_en) {
        // Matches the fp32 max CBs allocated below. Other factories sharing compute_common.hpp keep
        // bf16 max CBs, and ring-joint kernels have no kernel-config-buffer room for the SFPU row max.
        defines_map["SDPA_EXACT_FP32_ROW_MAX"] = "1";
    }
    if (program_config.has_value() && program_config->min_blocked_pack_tiles.has_value()) {
        defines_map["SDPA_MIN_BLOCKED_PACK_TILES"] = std::to_string(*program_config->min_blocked_pack_tiles);
    }
    if (fp32_online_state) {
        // Opt-in FP32 online state and score math (TTNN_NANBEIGE_PRECISION). The fp32 max CBs
        // below come with it, and its row max is reduced on the SFPU (reduce_max_row_fp32).
        defines_map["SDPA_FP32_ONLINE_STATE"] = "1";
        defines_map["SDPA_FP32_SCORE_MATH"] = "1";
        if (output_tensor.dtype() == DataType::BFLOAT16) {
            defines_map["SDPA_FP32_ONLINE_BF16_OUTPUT"] = "1";
        }
    }
    // Chunked (paged, causal) SDPA with an additive mask: the reader streams, for every K chunk, the mask
    // block of the local Q rows x virtual K columns with the causal mask stamped in (-inf above the
    // diagonal), and the compute adds it to every K chunk. Mask geometry in tiles: rows = local Q rows,
    // columns = page_table width x block_size.
    const bool chunked_ext_mask = is_chunked && use_provided_mask;
    if (chunked_ext_mask) {
        TT_FATAL(!use_streaming_compute, "Chunked SDPA with attn_mask needs fp32_dest_acc_en=True");
        TT_FATAL(use_causal_kernel, "Chunked SDPA with attn_mask must be causal");
        TT_FATAL(!has_sliding_window && !use_attention_sink, "Chunked SDPA mask excludes sliding window / sink");
        TT_FATAL(!batched_chunk_start, "Chunked SDPA with attn_mask takes a [1] chunk_start_idx tensor");
        const auto& mask_padded = attn_mask.value().padded_shape();
        TT_FATAL(
            mask_padded[2] / TILE_HEIGHT == valid_Sqt,
            "Chunked SDPA mask rows ({}) must match Q rows ({} tiles)",
            mask_padded[2],
            valid_Sqt);
        defines_map["SDPA_EXT_MASK_SQT"] = std::to_string(mask_padded[2] / TILE_HEIGHT);
        defines_map["SDPA_EXT_MASK_SKT"] = std::to_string(mask_padded[3] / TILE_WIDTH);
    }
    if (return_stats) {
        TT_FATAL(!use_streaming_compute, "return_stats needs fp32_dest_acc_en=True (standard compute kernel)");
        TT_FATAL(gqa_pack == 1 && !operation_attributes.output_concat_heads, "return_stats needs the plain layout");
        TT_FATAL(!use_attention_sink && !use_mla, "return_stats does not support attention_sink or MLA");
        TT_FATAL(!batched_chunk_start, "return_stats takes a [1] chunk_start_idx tensor");
        const auto& stats_padded = tensor_args.stats_output->padded_shape();
        TT_FATAL(
            stats_padded[0] == B && stats_padded[1] == NQH && stats_padded[2] == valid_Sqt * TILE_HEIGHT &&
                stats_padded[3] == 2 * TILE_WIDTH,
            "stats_output padded shape {} does not match [{}, {}, {}, {}]",
            stats_padded,
            B,
            NQH,
            valid_Sqt * TILE_HEIGHT,
            2 * TILE_WIDTH);
        TT_FATAL(
            fp32_dest_intermediate_dataformat(fp32_dest_acc_en) == tt::DataFormat::Float32,
            "return_stats needs fp32 statistics CBs");
    }
    log_debug(tt::LogOp, "use_zigzag_balancing: {}", use_zigzag_balancing);

    KernelDescriptor::Defines defines(defines_map.begin(), defines_map.end());

    // NOTE: Kernel descriptors are appended to the program descriptor after chain construction so that
    // the mcast_enabled compile-time arg can be determined first.

    // ---- Circular buffers ----

    ProgramDescriptor desc;

    tt::DataFormat q_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_q.dtype());
    tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_k.dtype());
    tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_v.dtype());
    // Windowed mask is generated on-device. Float16_b so it works on both the streaming path (which does
    // not decode block-float masks) and the standard path; windowed_mask_gen.hpp fills the right format.
    tt::DataFormat mask_df =
        is_windowed ? tt::DataFormat::Float16_b : select_mask_dataformat(attn_mask, use_streaming_compute);
    tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    tt::DataFormat scalar_df =
        (input_tensor_q.dtype() == DataType::FLOAT32) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat im_df = fp32_online_state ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat stats_df = im_df;
    // The row max must keep the fp32 scores' peak exactly, or (score - max) * scale overflows exp.
    tt::DataFormat max_df = fp32_dest_intermediate_dataformat(fp32_dest_acc_en);
    tt::DataFormat qk_im_df = fp32_dest_intermediate_dataformat(fp32_dest_acc_en);
    tt::DataFormat sum_df = fp32_dest_intermediate_dataformat(fp32_dest_acc_en);
    // salad_correct_fused inits mul_bcast_cols with out CB and applies it to sum CB too —
    // both must share the same data format for the unpack config to be correct.
    TT_ASSERT(
        !use_streaming_compute || sum_df == im_df,
        "SDPA fused SALAD correction requires out and sum CBs to share data format");

    uint32_t q_tile_size = tt::tile_size(q_df);
    uint32_t k_tile_size = tt::tile_size(k_df);
    uint32_t v_tile_size = tt::tile_size(v_df);
    uint32_t out_tile_size = tt::tile_size(out_df);
    uint32_t scalar_tile_size = tt::tile_size(scalar_df);
    uint32_t im_tile_size = tt::tile_size(im_df);
    uint32_t stats_tile_size = tt::tile_size(stats_df);
    uint32_t max_tile_size = tt::tile_size(max_df);
    uint32_t qk_im_tile_size = tt::tile_size(qk_im_df);
    uint32_t sum_tile_size = tt::tile_size(sum_df);

    log_debug(tt::LogOp, "q_data_format: {}", q_df);
    log_debug(tt::LogOp, "k_data_format: {}", k_df);
    log_debug(tt::LogOp, "v_data_format: {}", v_df);
    log_debug(tt::LogOp, "mask_data_format: {}", mask_df);
    log_debug(tt::LogOp, "out_data_format: {}", out_df);
    log_debug(tt::LogOp, "scalar_data_format: {}", scalar_df);
    log_debug(tt::LogOp, "intermediate_data_format: {}", im_df);
    log_debug(tt::LogOp, "statistics_data_format: {}", stats_df);
    log_debug(tt::LogOp, "qk_im_data_format: {}", qk_im_df);
    log_debug(tt::LogOp, "sum_data_format: {}", sum_df);

    sdpa_cb::CBIds cb_ids;
    uint32_t next_cb_index = 0;
    const auto allocate_cb = [&](uint32_t page_size_bytes, uint32_t num_pages, tt::DataFormat data_format) -> uint32_t {
        const uint32_t cb_index = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = page_size_bytes * num_pages,
            .core_ranges = core_grid,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_index),
                .data_format = data_format,
                .page_size = page_size_bytes,
            }}},
        });
        return cb_index;
    };
    const auto allocate_tile_cb = [&](uint32_t num_tiles, uint32_t tile_size, tt::DataFormat data_format) -> uint32_t {
        return allocate_cb(tile_size, num_tiles, data_format);
    };

    cb_ids.q_in = allocate_tile_cb(q_tiles, q_tile_size, q_df);
    cb_ids.k_in = allocate_tile_cb(k_tiles, k_tile_size, k_df);
    cb_ids.v_in = allocate_tile_cb(v_tiles, v_tile_size, v_df);
    // Deep enough that the reader runs out of K/V slots before it runs out of forward request entries.
    cb_ids.kv_fwd_ctrl = cb_ids.q_in;
    if (kv_chain_mode >= 2) {
        constexpr uint32_t kv_fwd_entry_bytes = 16;
        cb_ids.kv_fwd_ctrl = allocate_cb(kv_fwd_entry_bytes, 2 * kv_slots + 2, tt::DataFormat::Int32);
    }

    const bool needs_mask_cb = use_provided_mask || use_causal_kernel || generated_padding_mask ||
                               sliding_window_size.value_or(0) > 0 || is_windowed;
    // Only create mask buffer if it's going to be used.
    if (needs_mask_cb) {
        // Lightweight mask: Float16_b, mask_tiles already computed (1 for padding, 2 for causal).
        // Legacy: full Sq×Sk double-buffered matrix in Bfp4_b.
        tt::DataFormat actual_mask_df = lightweight_mask ? tt::DataFormat::Float16_b : mask_df;
        uint32_t actual_mask_tile_size = tt::tile_size(actual_mask_df);
        cb_ids.mask_in = allocate_tile_cb(mask_tiles, actual_mask_tile_size, actual_mask_df);
    }

    // Windowed (block-diagonal) CBs and runtime values; see setup_windowed_cbs above.
    const WindowedSetup windowed =
        setup_windowed_cbs(operation_attributes, tensor_args, cb_ids, allocate_tile_cb, allocate_cb);
    if (legacy_sliding_narrow) {
        // per Q chunk {k_lo, k_hi}, reader -> compute (the windowed mode's ctrl CB layout)
        cb_ids.windowed_k_range = allocate_cb(16, 2, tt::DataFormat::Int32);
    }
    tt::tt_metal::Buffer* const cu_window_buffer = windowed.cu_window_buffer;
    tt::tt_metal::Buffer* const windowed_q_offset_buffer = windowed.q_offset_buffer;
    const uint32_t cu_window_seqlens_eles = windowed.cu_window_seqlens_eles;
    const uint32_t windowed_q_token_offset = windowed.q_token_offset;

    cb_ids.identity_scale_in = allocate_tile_cb(scale_tiles, scalar_tile_size, scalar_df);
    cb_ids.col_identity = allocate_tile_cb(scale_tiles, scalar_tile_size, scalar_df);

    if (is_chunked) {
        cb_ids.page_table = allocate_cb(page_table_stick_size, 1, page_table_df);
    }
    const uint32_t block_map_stick_size = allocate_mask_block_map_cb(tensor_args, cb_ids, allocate_cb);
    if (flexible_chunked) {
        // A [batch] start vector is read whole; a [1] start keeps the 32-byte page.
        const uint32_t chunk_start_idx_page_size =
            batched_chunk_start
                ? std::max<uint32_t>(32, tensor_args.chunk_start_idx_tensor->buffer()->aligned_page_size())
                : 32;
        cb_ids.chunk_start_idx_compute = allocate_cb(chunk_start_idx_page_size, 1, tt::DataFormat::Int32);
        cb_ids.chunk_start_idx_writer = allocate_cb(chunk_start_idx_page_size, 1, tt::DataFormat::Int32);
    }

    if (use_attention_sink) {
        tt::DataFormat sink_df = tt::tt_metal::datatype_to_dataformat_converter(attention_sink.value().dtype());
        uint32_t sink_tile_size = tt::tile_size(sink_df);
        log_debug(tt::LogOp, "attention_sink_tiles: {}", attention_sink_tiles);
        log_debug(tt::LogOp, "sink_tile_size: {}", sink_tile_size);
        log_debug(tt::LogOp, "sink_df: {}", sink_df);
        cb_ids.attention_sink = allocate_tile_cb(attention_sink_tiles, sink_tile_size, sink_df);
    }

    // Streaming compute v2: 1-tile recip scratch CB for normalize_row_streaming.
    // No row buffers needed — cb_push_back_hold_wr_ptr writes directly to cb_qkt_im.
    if (use_streaming_compute) {
        cb_ids.recip_scratch = allocate_tile_cb(1, im_tile_size, im_df);
    }

    cb_ids.qk_im = allocate_tile_cb(qk_tiles, qk_im_tile_size, qk_im_df);
    cb_ids.out_im_A = allocate_tile_cb(out_im_tiles, im_tile_size, im_df);
    cb_ids.out_im_B = allocate_tile_cb(out_im_tiles, im_tile_size, im_df);
    cb_ids.max_A = allocate_tile_cb(statistics_tiles, max_tile_size, max_df);
    cb_ids.max_B = allocate_tile_cb(statistics_tiles, max_tile_size, max_df);
    cb_ids.sum_A = allocate_tile_cb(statistics_tiles, sum_tile_size, sum_df);
    cb_ids.sum_B = allocate_tile_cb(statistics_tiles, sum_tile_size, sum_df);
    cb_ids.exp_max_diff = allocate_tile_cb(statistics_tiles, stats_tile_size, stats_df);
    cb_ids.out = allocate_tile_cb(out0_t, out_tile_size, out_df);
    // Softmax statistics: compute copies each Q chunk's final M tiles then L tiles (Sq_chunk_t each, fp32)
    // one tile at a time through this 2-tile CB; the writer drains it to the stats tensor before the output.
    if (return_stats) {
        const uint32_t stats_out_cb = allocate_tile_cb(2, max_tile_size, max_df);
        defines.emplace_back("SDPA_RETURN_STATS_CB", std::to_string(stats_out_cb));
    }

    const auto reader_cb_compile_time_args = cb_ids.reader_compile_time_args();
    const auto writer_cb_compile_time_args = cb_ids.writer_compile_time_args();
    const auto compute_cb_compile_time_args = cb_ids.compute_compile_time_args();
    reader_compile_time_args.insert(
        reader_compile_time_args.end(), reader_cb_compile_time_args.begin(), reader_cb_compile_time_args.end());
    writer_compile_time_args.insert(
        writer_compile_time_args.end(), writer_cb_compile_time_args.begin(), writer_cb_compile_time_args.end());
    if (return_stats) {
        // Read by the writer only under SDPA_RETURN_STATS_CB, right after the CB-id block.
        TensorAccessorArgs(tensor_args.stats_output->buffer()).append_to(writer_compile_time_args);
    }
    compute_compile_time_args.insert(
        compute_compile_time_args.end(), compute_cb_compile_time_args.begin(), compute_cb_compile_time_args.end());
    TensorAccessorArgs(output_tensor.buffer()).append_to(compute_compile_time_args);

    // IDs match the order they were assigned above: sender=0, receiver=1, valid=2, fwd_done=3 (causal chains).
    if (kv_chain_semaphores) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sender_semaphore_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_grid,
            .initial_value = INVALID,
        });
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = receiver_semaphore_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_grid,
            .initial_value = INVALID,
        });
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = valid_semaphore_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_grid,
            .initial_value = VALID,
        });
        if (kv_chain_mode >= 2) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = fwd_done_semaphore_id,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = core_grid,
                .initial_value = 0,
            });
        }
    }

    uint32_t num_phases = 1;
    uint32_t read_offset = 0;
    uint32_t write_offset = 0;

    // Defense-in-depth: kernels place global_q runtime args past the max phase_2 slot,
    // but the host-side compute/writer arg packing only zeros the phase_2 slots when
    // num_phases==1. Any future change that raises num_phases on this path must rethink
    // the layout — assert early so the failure is loud rather than a slot reinterpretation.
    TT_FATAL(num_phases == 1, "Single-chip SDPA assumes num_phases == 1 under global Q scheduling");

    // Build chain topology for KV forwarding.
    std::vector<CoreChainInfo> core_chain_info(num_cores);
    uint32_t mcast_chains = 0;
    uint32_t chain_key_q_heads = 1;

    // Windowed is excluded like sliding-window: both narrow the per-Q-chunk K range, and chains
    // lock-step-forward K between cores whose Q chunks now need DIFFERENT K ranges — the semaphore
    // handshake counts diverge and the cores deadlock. Narrowing saves far more K reads than
    // forwarding did.
    // With K/V retention (one K chunk) a unicast chain cannot pipeline: each core takes the whole K/V before passing it
    // on, and the members reach the key at different points in their work, so they wait on each other. Chains then pay
    // only for the DRAM reads they save (K/V in DRAM) or when they multicast, and stop paying once a core holds many
    // Q chunks of a key. Blackhole 32/8 S=512 k512: chains win 1-14% at bs2-4 (DRAM), tie at bs8, and lose up to
    // 40% at bs16-32 (11x8, 12x10) and 13-14% at bs1 with L1-resident K/V and unicast chains. (Causal chains are
    // already off under retention, see kv_chain_mode_for.)
    constexpr uint32_t kMaxRetainChainBatch = 8;
    const bool kv_in_l1 = input_tensor_k.memory_config().buffer_type() == tt::tt_metal::BufferType::L1 &&
                          input_tensor_v.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    const bool retain_skips_chains = kv_retain != 0 && B > kMaxRetainChainBatch;
    if (kv_chains_possible && !retain_skips_chains) {
        // Causal chains pool the Q heads of a KV head. With K/V retention the non-causal chains share its key, so a
        // core's run of one key is one chain segment.
        const uint32_t key_q_heads = use_causal_kernel ? chain_heads_per_group
                                     : kv_retain != 0  ? kv_retain
                                                       : kv_chain_key_q_heads_unretained(B, NQH, NKH, NVH, num_cores);
        KvChains chains = build_kv_chains(
            device,
            grid_size,
            B,
            NQH,
            key_q_heads,
            q_num_chunks,
            k_num_chunks,
            kv_retain != 0,
            use_causal_kernel,
            chunked_kv_chains ? chunked_kv_chains_pool() : Sq_chunk_t >= kMinQTilesToPool,
            global_q_range_for_core);
        {
            std::string lengths;
            for (uint32_t len : chains.chain_lengths) {
                lengths += (lengths.empty() ? "" : ",") + std::to_string(len);
            }
            log_debug(
                tt::LogOp,
                "KV chains: {} Q heads per key, {} built (lengths {}), {} skipped, {}/{} mcast, {} K/V DRAM sequence "
                "reads",
                chains.key_q_heads,
                chains.chains_built,
                lengths,
                chains.chains_skipped,
                chains.mcast_chains,
                chains.chains_built,
                chains.kv_dram_q_chunks);
        }
        const bool drop_chains = kv_retain != 0 && kv_in_l1 && chains.mcast_chains == 0;
        if (!drop_chains) {
            core_chain_info = std::move(chains.core_chain_info);
            mcast_chains = chains.mcast_chains;
            chain_key_q_heads = chains.key_q_heads;
        }
    }

    // Update mcast_enabled compile-time arg now that chain construction is complete
    reader_compile_time_args[sem_args_offset + 3] = (mcast_chains > 0) ? 1 : 0;

    // ---- Kernels (deferred until after chain construction for mcast_enabled flag) ----

    KernelDescriptor reader_desc;
    reader_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/reader_interleaved.cpp";
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = core_grid;
    reader_desc.compile_time_args = reader_compile_time_args;
    reader_desc.defines = defines;
    reader_desc.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_desc;
    writer_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/writer_interleaved.cpp";
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = core_grid;
    writer_desc.compile_time_args = writer_compile_time_args;
    writer_desc.defines = defines;
    writer_desc.config = WriterConfigDescriptor{};

    KernelDescriptor compute_desc;
    compute_desc.kernel_source = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa.cpp";
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = core_grid;
    compute_desc.compile_time_args = compute_compile_time_args;
    compute_desc.defines = defines;
    std::vector<UnpackToDestMode> online_unpack_modes;
    if (fp32_online_state) {
        online_unpack_modes.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        // These buffers are consumed exclusively by the SFPU online-state helpers.
        // QK/max buffers retain their existing FPU intake; QK/PV matmuls are unchanged.
        for (const auto cb : {cb_ids.out_im_A, cb_ids.out_im_B, cb_ids.sum_A, cb_ids.sum_B, cb_ids.exp_max_diff}) {
            online_unpack_modes[cb] = UnpackToDestMode::UnpackToDestFp32;
        }
    } else if (legacy_fp32_row_sum) {
        online_unpack_modes.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        // The row-sum CBs are read only by the SFPU helpers under SDPA_FP32_ROW_SUM (copy_tile into DEST).
        for (const auto cb : {cb_ids.sum_A, cb_ids.sum_B}) {
            online_unpack_modes[cb] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = online_unpack_modes,
        .math_approx_mode = math_approx_mode,
    };

    // Set reader rt args
    for (uint32_t i = 0; i < num_cores; ++i) {
        CoreCoord core = {i % grid_size.x, i / grid_size.x};

        // Global Q scheduling per-core range: contiguous slice of the flat (B, NQH, q_num_chunks) space.
        const auto [global_q_start, global_q_count] = global_q_range_for_core(i);

        log_debug(
            tt::LogOp,
            "core: {} x={} y={} global_q_start={} global_q_count={}",
            i,
            core.x,
            core.y,
            global_q_start,
            global_q_count);

        // Get chain info for this core
        const auto& chain = core_chain_info[i];

        KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(q_buffer);
        reader_args.push_back(k_buffer);
        reader_args.push_back(v_buffer);
        reader_args.push_back(mask_buffer);
        reader_args.push_back(page_table_buffer);
        reader_args.push_back(attention_sink_buffer);
        reader_args.push_back(chunk_start_idx_buffer);
        reader_args.push_back(num_phases);
        reader_args.push_back(chunked_q_chunk_offset);
        reader_args.push_back(read_offset);  // read_offset

        if (!use_causal_kernel || kv_chain_mode >= 2) {
            reader_args.push_back(static_cast<uint32_t>(chain.participates));
            reader_args.push_back(static_cast<uint32_t>(chain.is_injector));
            reader_args.push_back(static_cast<uint32_t>(chain.is_sink));
            reader_args.push_back(chain.batch);
            reader_args.push_back(chain.head);
            reader_args.push_back(static_cast<uint32_t>(chain.prev_physical.x));
            reader_args.push_back(static_cast<uint32_t>(chain.prev_physical.y));
            reader_args.push_back(static_cast<uint32_t>(chain.next_physical.x));
            reader_args.push_back(static_cast<uint32_t>(chain.next_physical.y));
            reader_args.push_back(chain.next_core_q_chunks);
            reader_args.push_back(chain.mcast_num_dests);
            reader_args.push_back(chain.mcast_sender_wait);
            reader_args.push_back(chain_key_q_heads);
        }

        // Global-Q tail (read by kernel after chain block when non-causal, immediately when causal).
        reader_args.push_back(global_q_start);
        reader_args.push_back(global_q_count);

        // Windowed K-range narrowing tail: same four values the writer gets at slots 9-12, so the
        // reader resolves each Q chunk's global row range and windows identically.
        reader_args.push_back(cu_window_buffer);
        reader_args.push_back(cu_window_seqlens_eles);
        reader_args.push_back(windowed_q_token_offset);
        reader_args.push_back(windowed_q_offset_buffer);
        // Feature tails: the kernel reads them behind the same flags.
        if (use_mask_block_map) {
            reader_args.push_back(buffer_or_null(tensor_args.attn_mask_block_map));
            reader_args.push_back(block_map_stick_size);
        }
        if (kv_chain_mode >= 2) {
            reader_args.push_back(chain.prev_seg_global_start);
            reader_args.push_back(chain.prev_seg_count);
            reader_args.push_back(chain.next_seg_global_start);
        }

        reader_desc.emplace_runtime_args(core, reader_args);

        KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(out0_buffer);
        writer_args.push_back(num_phases);                                       // 1
        writer_args.push_back(static_cast<uint32_t>(flexible_chunked ? 1 : 0));  // 2
        writer_args.push_back(chunked_q_chunk_offset);                           // 3: phase_1
        writer_args.push_back(write_offset);                                     // 4
        writer_args.push_back(0u);                        // 5: phase_2 chunk_start (unused, num_phases==1)
        writer_args.push_back(0u);                        // 6: phase_2 write_offset (unused, num_phases==1)
        writer_args.push_back(global_q_start);            // 7
        writer_args.push_back(global_q_count);            // 8
        writer_args.push_back(cu_window_buffer);          // 9: windowed mask src (nullptr if unused)
        writer_args.push_back(cu_window_seqlens_eles);    // 10: window count + 1
        writer_args.push_back(windowed_q_token_offset);   // 11: global origin of this Q shard (scalar)
        writer_args.push_back(windowed_q_offset_buffer);  // 12: same, per-device (nullptr => use 11)
        // Causal chain tail, parsed by the writer at 13..15.
        if (kv_chain_mode >= 2) {
            writer_args.push_back(static_cast<uint32_t>(chain.participates));
            writer_args.push_back(static_cast<uint32_t>(chain.next_physical.x));
            writer_args.push_back(static_cast<uint32_t>(chain.next_physical.y));
        }
        if (return_stats) {
            // Stats address at fixed slot 16 (BufferBinding, re-patched on cache hits).
            if (kv_chain_mode < 2) {
                writer_args.push_back(0u);  // 13..15: causal chain tail (unused)
                writer_args.push_back(0u);
                writer_args.push_back(0u);
            }
            writer_args.push_back(tensor_args.stats_output->buffer());  // 16
        }
        writer_desc.emplace_runtime_args(core, writer_args);

        compute_desc.emplace_runtime_args(
            core,
            {num_phases,                                       // 0
             static_cast<uint32_t>(flexible_chunked ? 1 : 0),  // 1
             chunked_q_chunk_offset,                           // 2: phase_1
             0u,                                               // 3: phase_2 chunked offset (unused, num_phases==1)
             global_q_start,                                   // 4
             global_q_count});                                 // 5
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));

    return desc;
}

}  // namespace ttnn::prim
