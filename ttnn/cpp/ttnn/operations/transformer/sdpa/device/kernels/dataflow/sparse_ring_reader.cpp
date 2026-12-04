// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "dataflow_common.hpp"
#include "chunked_prefill_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_mla_packing_plan.hpp"
#include "ring_joint_kv_pad_derivation.hpp"
#include "chain_link.hpp"
#include "pooled_bias_gen.hpp"
#include "fused_op_receiver.hpp"
#include "ring_utils.hpp"
#if defined(SPARSE_LOGICAL_N_TENSOR)
#include "sparse_ring_length.hpp"
#endif

#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_chain_layout.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_balance_plan.hpp"

namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;

// The per-iteration mask-bit loops (one pass over the shard's blocks per ring iteration and per resident chunk), out
// of line at O2 (SPARSE_RING_HOT, pooled_bias_gen.hpp): the reader is built at Os. Block b is word b / 32, bit b % 32.
namespace sparse_ring_bits {

// The shard's blocks holding a real token.
template <uint32_t kWords, bool has_counts>
SPARSE_RING_HOT void live_bits(
    uint32_t (&live)[kWords],
    const pooled_bias_gen::Geometry& geo,
    const volatile tt_l1_ptr uint8_t* counts,
    uint32_t s) {
    for (uint32_t w = 0; w < kWords; ++w) {
        live[w] = 0;
    }
    for (uint32_t b = 0; b < geo.nb; ++b) {
        if (pooled_bias_gen::block_count<has_counts>(geo, counts, s, b) != 0) {
            live[b >> 5] |= 1u << (b & 31);
        }
    }
}

// The kept blocks of a mask row slice (nb words at row_addr) that hold a real token.
template <uint32_t kWords>
SPARSE_RING_HOT void row_bits(
    uint32_t (&words)[kWords], uint32_t row_addr, uint32_t nb, const uint32_t (&live)[kWords]) {
    CoreLocalMem<volatile uint32_t> row(row_addr);
    for (uint32_t w = 0; w < kWords; ++w) {
        words[w] = 0;
    }
    for (uint32_t b = 0; b < nb; ++b) {
        if (row[b] != 0) {
            words[b >> 5] |= 1u << (b & 31);
        }
    }
    for (uint32_t w = 0; w < kWords; ++w) {
        words[w] &= live[w];
    }
}

// Piece k (blocks [k * kBlocksPerPiece, (k + 1) * kBlocksPerPiece)) is kept when any of its blocks is: bit k of
// the kPieceWords words (word k / 32, bit k % 32), OR-ed into `bits`.
template <uint32_t kWords, uint32_t kPieces, uint32_t kBlocksPerPiece, uint32_t kPieceWords>
SPARSE_RING_HOT void piece_bits_or(const uint32_t (&words)[kWords], uint32_t nb, uint32_t* bits) {
    static_assert(kPieces <= 32 * kPieceWords, "piece bits");
    for (uint32_t k = 0; k < kPieces; ++k) {
        bool kept = false;
        for (uint32_t j = 0; j < kBlocksPerPiece && !kept; ++j) {
            const uint32_t b = k * kBlocksPerPiece + j;
            kept = b < nb && ((words[b >> 5] >> (b & 31)) & 1u) != 0;
        }
        if (kept) {
            bits[k >> 5] |= 1u << (k & 31);
        }
    }
}

// A unit's load-balancing cost before kUnitCost: its kept blocks holding a real token, over its whole mask row.
template <bool has_counts>
SPARSE_RING_HOT uint32_t row_cost(
    uint32_t row_addr,
    const pooled_bias_gen::Geometry& geo,
    const volatile tt_l1_ptr uint8_t* counts,
    uint32_t shards) {
    const uint32_t* row = reinterpret_cast<const uint32_t*>(row_addr);
    uint32_t n = 0;
    for (uint32_t s = 0; s < shards; ++s, row += geo.nb_pad) {
        if constexpr (has_counts) {
            const volatile tt_l1_ptr uint8_t* c = counts + s * geo.nb_pad;
            for (uint32_t b = 0; b < geo.nb; ++b) {
                n += (row[b] != 0 && c[b] != 0) ? 1u : 0u;
            }
        } else {
            // Geometric lengths: the blocks holding a real token are a prefix of the shard.
            const uint32_t s0 = s * geo.shard_tokens;
            const uint32_t real = geo.logical_n > s0 ? geo.logical_n - s0 : 0u;
            const uint32_t tokens = real < geo.shard_tokens ? real : geo.shard_tokens;
            const uint32_t live = (tokens + pooled_bias_gen::kBlockTokens - 1) / pooled_bias_gen::kBlockTokens;
            const uint32_t end = live < geo.nb ? live : geo.nb;
            for (uint32_t b = 0; b < end; ++b) {
                n += row[b] != 0 ? 1u : 0u;
            }
        }
    }
    return n;
}

}  // namespace sparse_ring_bits

// a73: fetch_block's reads without its barrier (the caller waits once for several blocks).
template <typename G>
__attribute__((noinline)) void issue_kv_block(
    const G& gen,
    const Slice& s,
    const uint32_t end_seq_tile,
    const uint32_t cb,
    const uint32_t addr,
    const uint32_t tile_bytes,
    const bool transpose) {
    const uint32_t rows = s.get_d2_size();
    const uint32_t cols = s.get_d3_size();
    gen.issue_reads(
        s, end_seq_tile, cb, addr, transpose ? tile_bytes : cols * tile_bytes, transpose ? tile_bytes * rows : tile_bytes, 0);
}

// Reader of the block-sparse ring SDPA: every core holds its Q blocks ("resident" chunks of
// block_size rows) in L1 for the whole op and streams each K/V piece of a ring iteration's shard once, for all of
// them. Per ring iteration it publishes one plan (each chunk's kept blocks of the shard and its head group's piece
// union), streams the pieces (own DRAM read, chain, or the head group's multicast), and on the first active iteration
// the pooled K/V entries with their generated column bias.
void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t NHK = get_compile_time_arg_val(2);
    constexpr uint32_t DHt = get_compile_time_arg_val(3);
    constexpr uint32_t vDHt = get_compile_time_arg_val(4);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(5);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(6);
    static_assert(Sq_chunk_t == pooled_bias_gen::kBlockTiles, "one Q block (q chunk) per mask row");
    static_assert(Sk_chunk_t % pooled_bias_gen::kBlockTiles == 0, "a K/V piece holds whole blocks");
    constexpr uint32_t q_local_padded_Nt = get_compile_time_arg_val(7);
    constexpr uint32_t kv_local_padded_Nt = get_compile_time_arg_val(8);
    // Slots 9-12 and 14 are the joint-token sizes (no joint tokens), 17-19 the subblock and causal flags.
    constexpr uint32_t num_local_k_chunks = get_compile_time_arg_val(13);
    constexpr uint32_t num_q_chunks = get_compile_time_arg_val(15);
    constexpr uint32_t ring_size = get_compile_time_arg_val(16);
    constexpr bool use_zigzag_balancing = get_compile_time_arg_val(20) == 1;
    constexpr bool chunked_enabled = get_compile_time_arg_val(21) == 1;
    constexpr uint32_t num_q_readers = get_compile_time_arg_val(22);
    constexpr uint32_t chunk_size_t = get_compile_time_arg_val(23);
    constexpr uint32_t kv_stripe_split = get_named_compile_time_arg_val("kv_stripe_split");
    static_assert(
        kv_stripe_split > 0 && q_local_padded_Nt % kv_stripe_split == 0, "Q slab must split into whole KV regions");
    constexpr uint32_t kv_region_Nt = q_local_padded_Nt / kv_stripe_split;
    static_assert(kv_region_Nt * ring_size == chunk_size_t, "chunk_size_t must span one KV region per ring rank");
    // Slots 24, 25, 27-29 are KV-cache, KV-pad rotation, latent V, attention sink and sliding window (all off).
    constexpr uint32_t NHV = get_compile_time_arg_val(26);
    constexpr bool v_shares_k_buffer = false;
    // Head-group K/V chains: on unless the host turned them off (TT_SPARSE_RING_KV_CHAINS=0).
    constexpr bool enable_kv_chains = get_named_compile_time_arg_val("kv_chains") == 1;
    constexpr uint32_t gathered_padded_Nt = get_compile_time_arg_val(30);
    // Slots 31-35 are the trace metadata and joint-token fields (unused).
    // MHA only (validated on the host): no GQA grouped chains.
    constexpr bool gqa_grouped_kv = false;
    constexpr bool k_uses_batch_chain = ring_joint::uses_shared_k_batch_chain(gqa_grouped_kv, NHK);
    constexpr bool use_head_chain = ring_joint::uses_v_head_chain(enable_kv_chains, gqa_grouped_kv, v_shares_k_buffer);
    constexpr uint32_t q_heads_per_v = NH / NHV;
    // Slots 36-39: transport-to-tensor rank mapping. Slots 40-42 (circular KV, logical-length tensors) are unused.
    constexpr bool full_mesh_rank_mapping = get_compile_time_arg_val(36) == 1;
    constexpr auto snake_orientation = static_cast<ttnn::ccl::snake_ring::Orientation>(get_compile_time_arg_val(37));
    constexpr uint32_t mesh_rows = get_compile_time_arg_val(38);
    constexpr uint32_t mesh_cols = get_compile_time_arg_val(39);

    // Tensor accessors from slot 43: Q, K, V, gathered K, gathered V, the (absent) attention sink's placeholder,
    // then the block mask, pooled K, pooled V and the block counts.
    constexpr uint32_t kFirstAccessorArgOffset = 43;
    constexpr auto q_args = TensorAccessorArgs<kFirstAccessorArgOffset>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto gathered_k_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto gathered_v_args = TensorAccessorArgs<gathered_k_args.next_compile_time_args_offset()>();
    constexpr auto attention_sink_args = TensorAccessorArgs<gathered_v_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<attention_sink_args.next_compile_time_args_offset()>();
    constexpr auto pooled_k_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto pooled_v_args = TensorAccessorArgs<pooled_k_args.next_compile_time_args_offset()>();
    constexpr auto block_counts_args = TensorAccessorArgs<pooled_v_args.next_compile_time_args_offset()>();
    constexpr auto balance_table_args = TensorAccessorArgs<block_counts_args.next_compile_time_args_offset()>();
#if defined(SPARSE_LOGICAL_N_TENSOR)
    constexpr bool kLogicalNTensor = true;
    constexpr uint32_t kLengthWordsOffset = SPARSE_LOGICAL_N_TENSOR;
    constexpr auto logical_n_args = TensorAccessorArgs<balance_table_args.next_compile_time_args_offset()>();
    constexpr uint32_t chains_base_offset = logical_n_args.next_compile_time_args_offset();
#else
    constexpr bool kLogicalNTensor = false;
    constexpr uint32_t kLengthWordsOffset = 0;
    constexpr uint32_t chains_base_offset = balance_table_args.next_compile_time_args_offset();
#endif

    uint32_t argidx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t k_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t v_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t gathered_k_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t gathered_v_addr = get_arg_val<uint32_t>(argidx++);
    argidx++;  // attention sink address (none)
    // With load balancing, replaced by positions in the core's unit table.
    uint32_t global_q_start = get_arg_val<uint32_t>(argidx++);
    uint32_t global_q_end = get_arg_val<uint32_t>(argidx++);
    argidx++;  // KV cache batch index (no KV cache)

    ChainConfig head_cfg;
    if constexpr (use_head_chain) {
        head_cfg = ChainConfig::read_from_args(argidx);
    }

    // Batch chain runtime args (only present with one local K head: shared K).
    ChainConfig batch_cfg;  // default zero-initialized
    if constexpr (enable_kv_chains && k_uses_batch_chain) {
        batch_cfg = ChainConfig::read_from_args(argidx);
        argidx++;  // max_q_per_core (dense loop only)
    }

    uint32_t logical_nt = get_arg_val<uint32_t>(argidx++);
    uint32_t active_ring_iter_mask = get_arg_val<uint32_t>(argidx++);
    argidx += 4;  // chunked-prefill Q mapping (not chunked)
    RingSDPAOpReceiver fused_op_receiver = RingSDPAOpReceiver(
        true, /* wait_for_op_signal */
        argidx);

    // The sparse runtime args follow the fused-op receiver block.
    const uint32_t sparse_args_base = argidx;
    // Compile-time semaphore ids and multicast flags of the head and shared-K chains, appended after all
    // TensorAccessorArgs() (ring_joint_chain_layout.hpp); a chain the op does not use has no args.
    using HeadChainArgs = ChainCompileArgs<use_head_chain, chains_base_offset>;
    using BatchChainArgs =
        ChainCompileArgs<enable_kv_chains && k_uses_batch_chain, chains_base_offset + HeadChainArgs::arg_count>;
    [[maybe_unused]] constexpr uint32_t head_sender_semaphore_id = HeadChainArgs::sender_semaphore_id;
    [[maybe_unused]] constexpr uint32_t head_receiver_semaphore_id = HeadChainArgs::receiver_semaphore_id;
    [[maybe_unused]] constexpr uint32_t head_valid_semaphore_id = HeadChainArgs::valid_semaphore_id;

    constexpr uint32_t cb_arg_offset = chains_base_offset + HeadChainArgs::arg_count + BatchChainArgs::arg_count;
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(cb_arg_offset + 0);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(cb_arg_offset + 1);
    constexpr uint32_t cb_v_in = get_compile_time_arg_val(cb_arg_offset + 2);

    const uint32_t mask_addr = get_arg_val<uint32_t>(sparse_args_base + 0);
    [[maybe_unused]] const uint32_t pooled_k_addr = get_arg_val<uint32_t>(sparse_args_base + 1);
    [[maybe_unused]] const uint32_t pooled_v_addr = get_arg_val<uint32_t>(sparse_args_base + 2);
    // +3: block counts address (none: geometric counts). Then (load balancing) the balance words, the packed bf16
    // bias-per-token-count table (pooled_bias_gen::kTableWords words) and the head group's delivery arguments.
    [[maybe_unused]] const uint32_t block_counts_addr = get_arg_val<uint32_t>(sparse_args_base + 3);
    // +4: side Q address (a63; 0 without side queries).
    // Balance args: +0 core index, +1 cost table, +2 / +3 balance core NoC x / y, +4 / +5 import Q / mask (remote).
    constexpr bool balance = get_named_compile_time_arg_val("balance") == 1;
    constexpr bool balance_remote = get_named_compile_time_arg_val("balance_remote") == 1;
    const uint32_t balance_base = sparse_args_base + 5;
    constexpr uint32_t kBalanceArgs = balance ? 6 : 0;
    const uint32_t pooled_bias_table_base = balance_base + kBalanceArgs;
    constexpr uint32_t mask_nb = get_named_compile_time_arg_val("mask_nb");
    constexpr uint32_t mask_nb_pad = get_named_compile_time_arg_val("mask_nb_pad");
    constexpr uint32_t mask_n_blocks_pad = get_named_compile_time_arg_val("mask_n_blocks_pad");
    constexpr uint32_t mask_nqb_pad = get_named_compile_time_arg_val("mask_nqb_pad");
    constexpr uint32_t pooled_chunks = get_named_compile_time_arg_val("pooled_chunks");
    constexpr uint32_t pooled_last_tiles = get_named_compile_time_arg_val("pooled_last_tiles");
    constexpr uint32_t mask_row_bytes = get_named_compile_time_arg_val("mask_row_bytes");
    constexpr uint32_t cb_sparse_plan = get_named_compile_time_arg_val("cb_sparse_plan");
    constexpr uint32_t cb_pooled_bias = get_named_compile_time_arg_val("cb_pooled_bias");
    // The pooled route (the correction for the dropped blocks): pooled K/V entries and their column bias on
    // each pass's first active ring iteration. Off: kept blocks only, the pooled accessors are null and unused.
    constexpr bool pooled_route = get_named_compile_time_arg_val("pooled_route") == 1;
    // Words of per-shard kept-block bits in every plan record (block-form mask).
    constexpr uint32_t plan_block_words = get_named_compile_time_arg_val("plan_block_words");
    static_assert(plan_block_words * 32 >= mask_nb, "block words cover the shard");
    constexpr uint32_t plan_piece_words = get_named_compile_time_arg_val("plan_piece_words");
    static_assert(plan_piece_words * 32 >= num_local_k_chunks, "piece words cover the shard's pieces");
    constexpr uint32_t plan_header_bytes = get_named_compile_time_arg_val("plan_header_words") * sizeof(uint32_t);
    // Head group delivery: one producer per head group reads each piece from DRAM and multicasts it to every other
    // member (no forwarding). The head chain's membership and semaphores are reused: sender = the producer's credit
    // count (+1 per consumer per piece), receiver = each consumer's delivered count (set to the running piece count
    // by multicast), valid = the producer's local source word for that set. Off when the factory builds no head
    // chains; the pieces then go over the chain or are read by each core.
    constexpr bool group_mcast = get_named_compile_time_arg_val("group_mcast") == 1;
    // With group delivery every head chain member is a group member (checked by the factory), so the head chain never
    // moves a piece: its transfers are left out (kernel config buffer). A shared-K chain would still move K.
    constexpr bool v_chain_moves = !group_mcast;
    constexpr bool k_chain_moves = v_chain_moves || k_uses_batch_chain;
    // rec_base != 0: one plan page per ring iteration holding every chunk's record from that word on (0 = one page
    // per chunk, when the records do not fit one page).
    constexpr uint32_t plan_rec_base = get_named_compile_time_arg_val("plan_rec_base");
    // Passes: the core's Q blocks are split evenly into num_q_passes passes of at most resident_slots blocks (the
    // factory gives every working core at least num_q_passes blocks). The first pass runs the ring with the
    // all-gather's arrival waits; later passes replay the same ring order over the gathered K/V without waits.
    constexpr uint32_t resident_slots = get_named_compile_time_arg_val("resident_slots");
    constexpr uint32_t num_q_passes = get_named_compile_time_arg_val("num_q_passes");
    static_assert(num_q_passes >= 1 && resident_slots >= 1 && resident_slots <= 32, "passes of 1..32 Q blocks");
    static_assert(GROUPED_KV_SOURCE_COUNT == 1, "no grouped K/V sources");
    // Float16_b 32x32 bias tiles (pooled_bias_gen.hpp); the CB only exists with the pooled route.
    constexpr uint32_t pooled_bias_tile_bytes = pooled_route ? get_tile_size(cb_pooled_bias) : 2048u;
    // Real tokens per block: the block_counts input (capped by the geometry) in a byte table this reader fills once,
    // or the geometric lengths. Key bias: one tile per block of a streamed piece whose real tokens end inside a tile
    // (key_bias_tiles = 0: no block can, and the CB does not exist).
    constexpr bool has_block_counts = get_named_compile_time_arg_val("has_block_counts") == 1;
    constexpr uint32_t cb_block_counts = get_named_compile_time_arg_val("cb_block_counts");
    constexpr uint32_t cb_key_bias = get_named_compile_time_arg_val("cb_key_bias");
    constexpr uint32_t key_bias_tiles = get_named_compile_time_arg_val("key_bias_tiles");
    constexpr uint32_t key_bias_tile_bytes = key_bias_tiles > 0 ? get_tile_size(cb_key_bias) : 2048u;

    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);

    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;
    constexpr uint32_t v_chunk_tiles = Sk_chunk_t * vDHt;

    Noc noc;

#if defined(SPARSE_LOGICAL_N_TENSOR)
    // The plan page is free until the first plan.
    uint32_t logical_n_tokens = 0;
    {
        CircularBuffer cb_plan(cb_sparse_plan);
        cb_plan.reserve_back(1);
        const auto len = sparse_ring_length::read<
            full_mesh_rank_mapping,
            ring_size,
            kv_local_padded_Nt,
            Sk_chunk_t,
            num_local_k_chunks,
            chunk_size_t,
            kv_region_Nt>(
            noc,
            logical_n_args,
            get_common_arg_val<uint32_t>(0),
            cb_plan.get_write_ptr(),
            fused_op_receiver.seq,
            mesh_rows,
            mesh_cols,
            snake_orientation);
        logical_n_tokens = len.logical_n;
        logical_nt = len.logical_nt;
        active_ring_iter_mask = len.active_ring_iter_mask;
    }
#else
    constexpr uint32_t logical_n_tokens = get_named_compile_time_arg_val("sparse_logical_n");
#endif

    // Head chain (query-head level): MHA uses it for K/V; separate-V shared-K uses it for V only.
    auto head_chain = make_chain_link<HeadChainArgs, true>(head_cfg, v_chunk_tiles, v_tile_bytes, head_cfg.head);
    // Shared-K chain used by K with one local K head (no chain head).
    auto batch_chain = make_chain_link<BatchChainArgs, false>(batch_cfg, k_chunk_tiles, k_tile_bytes, 0);

    // V uses the head chain.
    auto& v_chain = head_chain;

    // K uses the shared-K chain or the query-head chain.
    auto& k_chain = [&]() -> auto& {
        if constexpr (k_uses_batch_chain) {
            return batch_chain;
        } else {
            return head_chain;
        }
    }();

    constexpr uint32_t q_heads_per_k = NH / NHK;
    // a51: GQA K/V sharing: units in (kv head, Q block, q head) order, segments by kv head (one stream per piece for
    // the group's q heads). 1 = off (segments by q head).
    constexpr uint32_t kGqaShare = get_named_compile_time_arg_val("gqa_share");
    static_assert(kGqaShare == 1 || (kGqaShare == q_heads_per_k && !enable_kv_chains && !balance), "GQA sharing");
    static_assert(kGqaShare == 1 || !use_zigzag_balancing, "GQA sharing without zigzag");
    // a73 diagnosis (TT_SPARSE_RING_DIAG=1): K/V pages pushed without their DRAM reads.
    constexpr bool kDiagNoKv = get_named_compile_time_arg_val("diag_nokv") == 1;
    // a73 (TT_SPARSE_RING_KV_ONEBAR=1): a piece's K and V reads issued together under one barrier.
    constexpr bool kKvOneBarrier = get_named_compile_time_arg_val("kv_onebar") == 1;

    // Throttle Q DRAM reads so many readers don't saturate the NoC outstanding-read budget.
    constexpr uint32_t q_barrier_threshold = get_barrier_read_threshold<q_tile_bytes, num_q_readers>();

    const auto q_reader = TensorAccessor(q_args, q_addr);
    const auto local_k_reader = TensorAccessor(k_args, k_addr);
    const auto gathered_k_reader = TensorAccessor(gathered_k_args, gathered_k_addr);

    const auto input_q_tile_logical = TensorTileShape(B, NH, q_local_padded_Nt, DHt);
    // Packed KV: K/V rows can be wider than the head dims; V is the last vDHt columns of its row.
    constexpr uint32_t k_row_Wt = get_named_compile_time_arg_val("k_row_Wt");
    constexpr uint32_t v_row_Wt = get_named_compile_time_arg_val("v_row_Wt");
    constexpr uint32_t v_col_offset_t = v_row_Wt - vDHt;
    const auto input_k_tile_logical = TensorTileShape(B, NHK, kv_local_padded_Nt, k_row_Wt);
    const auto gathered_k_input_tile_logical = TensorTileShape(B, NHK, gathered_padded_Nt, k_row_Wt);

    const auto q_generator = PaddedAddrGenerator(q_reader, input_q_tile_logical);
    const auto local_k_generator = PaddedAddrGenerator(local_k_reader, input_k_tile_logical);
    const auto gathered_k_generator = PaddedAddrGenerator(gathered_k_reader, gathered_k_input_tile_logical);
    const auto local_v_reader = TensorAccessor(v_args, v_addr);
    const auto input_v_tile_logical = TensorTileShape(B, NHV, kv_local_padded_Nt, v_row_Wt);
    const auto gathered_v_reader = TensorAccessor(gathered_v_args, gathered_v_addr);
    const auto gathered_v_input_tile_logical = TensorTileShape(B, NHV, gathered_padded_Nt, v_row_Wt);
    const auto local_v_generator = PaddedAddrGenerator(local_v_reader, input_v_tile_logical);
    const auto gathered_v_generator = PaddedAddrGenerator(gathered_v_reader, gathered_v_input_tile_logical);
    // Sparse sources: mask [1, NH, nqc_pad, n_blocks_pad] uint32 row-major (one page per row); pooled K/V
    // [1, NH, n_blocks_pad, DH] tiles (pooled route only, their readers are built where they are used).
    const auto mask_reader = TensorAccessor(mask_args, mask_addr);
    // Q and mask rows swapped in from another device, laid out as Q and the mask.
    const auto import_q_generator = PaddedAddrGenerator(
        TensorAccessor(q_args, balance_remote ? get_arg_val<uint32_t>(balance_base + 4) : 0u), input_q_tile_logical);
    const auto import_mask_reader =
        TensorAccessor(mask_args, balance_remote ? get_arg_val<uint32_t>(balance_base + 5) : 0u);
    // a63: side queries: chunks >= side_first are side blocks, read from side_q (Q's layout and memory config, side_Nt
    // rows of tiles per head) at chunk - side_first.
    constexpr bool side_on = get_named_compile_time_arg_val("side_on") == 1;
    constexpr uint32_t side_first = get_named_compile_time_arg_val("side_first");
    constexpr uint32_t side_Nt = get_named_compile_time_arg_val("side_Nt");
    const auto side_q_generator = PaddedAddrGenerator(
        TensorAccessor(q_args, side_on ? get_arg_val<uint32_t>(sparse_args_base + 4) : 0u),
        TensorTileShape(B, NH, side_Nt, DHt));
    // Pooled chunks are consumed on the first active ring iteration of every pass.
    bool pooled_pending = true;
    // Real tokens of block b of shard s. Block b is computed exactly iff its mask bit is set and it holds a real
    // token; tokens past its count are never attended (compute trims the block's tiles and adds the key bias).
    const pooled_bias_gen::Geometry geo{kv_local_padded_Nt * 32, logical_n_tokens, mask_nb, mask_nb_pad};
    // Compute cannot read DRAM: it takes the length from the counts page.
    [[maybe_unused]] const auto write_length_words = [&](uint32_t page) {
        if constexpr (kLogicalNTensor) {
            CoreLocalMem<volatile uint32_t> r(page + kLengthWordsOffset);
            r[0] = logical_n_tokens;
            r[1] = logical_nt;
            r[2] = active_ring_iter_mask;
        }
    };
    [[maybe_unused]] volatile tt_l1_ptr uint8_t* counts_table = nullptr;
    if constexpr (has_block_counts) {
        // One byte per global block, read in place by compute for the whole op. The given counts (one uint32 page of
        // n_blocks_pad words) are staged in the plan page's scratch, which holds a whole mask row of the same size;
        // the plan's later reserves return the same page.
        CircularBuffer cb_counts(cb_block_counts);
        cb_counts.reserve_back(1);
        counts_table = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(cb_counts.get_write_ptr());
        CircularBuffer cb_plan(cb_sparse_plan);
        cb_plan.reserve_back(1);
        const uint32_t stage = cb_plan.get_write_ptr() + plan_header_bytes;
        noc.async_read(
            TensorAccessor(block_counts_args, block_counts_addr),
            CoreLocalMem<uint32_t>(stage),
            mask_row_bytes,
            {.page_id = 0},
            {});
        noc.async_read_barrier();
        CoreLocalMem<volatile uint32_t> given(stage);
        for (uint32_t s = 0; s < ring_size; ++s) {
            for (uint32_t b = 0; b < mask_nb_pad; ++b) {
                const uint32_t g = s * mask_nb_pad + b;
                const uint32_t len = pooled_bias_gen::block_len(geo, s, b);
                counts_table[g] = static_cast<uint8_t>(given[g] < len ? given[g] : len);
            }
        }
        write_length_words(cb_counts.get_write_ptr());
        cb_counts.push_back(1);
    } else if constexpr (kLogicalNTensor) {
        CircularBuffer cb_counts(cb_block_counts);
        cb_counts.reserve_back(1);
        write_length_words(cb_counts.get_write_ptr());
        cb_counts.push_back(1);
    }
    const auto block_count = [&](uint32_t s, uint32_t b) -> uint32_t {
        return pooled_bias_gen::block_count<has_block_counts>(geo, counts_table, s, b);
    };

    // Key-bias CB position in pages, carried across ring iterations and passes (compute tracks the same: kb_pos).
    [[maybe_unused]] uint32_t kb_pos = 0;
    // A pass's Q blocks are read once, on its first active ring iteration.
    bool q_pushed = false;
    // Pieces this core has pushed through the group stream since launch. The producer's delivered count and the
    // consumers' credits are running totals of it, never reset in a launch: every member streams the same pieces in
    // every pass, so the totals stay equal across passes.
    [[maybe_unused]] uint32_t res_group_pieces = 0;

    const uint32_t ring_index =
        ttnn::ring_attention_all_gather::tensor_rank_from_transport_rank<full_mesh_rank_mapping>(
            fused_op_receiver.seq.ring_index, mesh_rows, mesh_cols, snake_orientation);

    // Load balancing: publish this core's static unit costs, then wait for its unit table (units become positions).
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* unit_table = nullptr;
    [[maybe_unused]] bool imports_ready = false;
    if constexpr (balance) {
        constexpr uint32_t cost_words = get_named_compile_time_arg_val("balance_cost_words");
        // The plan pages are free before the first iteration: a mask row, then the costs (64-byte aligned).
        CircularBuffer cb_plan(cb_sparse_plan);
        cb_plan.reserve_back(2);
        const uint32_t row_addr = cb_plan.get_write_ptr() + plan_header_bytes;
        const uint32_t costs_addr = (row_addr + mask_row_bytes + 63) & ~63u;
        volatile tt_l1_ptr uint32_t* costs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(costs_addr);
        for (uint32_t f = global_q_start; f < global_q_end; ++f) {
            noc.async_read(
                mask_reader,
                CoreLocalMem<uint32_t>(row_addr),
                mask_row_bytes,
                {.page_id = (f / num_q_chunks) * mask_nqb_pad + f % num_q_chunks},
                {});
            noc.async_read_barrier();
            invalidate_l1_cache();
            const uint32_t c = sparse_ring_bits::row_cost<has_block_counts>(row_addr, geo, counts_table, ring_size) +
                               get_named_compile_time_arg_val("balance_unit_cost");
            costs[f - global_q_start] = c < sparse_balance::kMaxUnitCost ? c : sparse_balance::kMaxUnitCost;
        }
        if (global_q_end > global_q_start) {
            sparse_balance::flush_stores(costs, global_q_end - global_q_start - 1);
            noc.async_write(
                CoreLocalMem<uint32_t>(costs_addr),
                TensorAccessor(balance_table_args, get_arg_val<uint32_t>(balance_base + 1)),
                cost_words * sizeof(uint32_t),
                {},
                {.page_id = ring_index,
                 .offset_bytes = get_arg_val<uint32_t>(balance_base) * cost_words * sizeof(uint32_t)});
            noc.async_write_barrier();
            Semaphore<>(get_named_compile_time_arg_val("balance_sem_costs"))
                .up(noc, get_arg_val<uint32_t>(balance_base + 2), get_arg_val<uint32_t>(balance_base + 3), 1);
            noc.async_atomic_barrier();
        }
        Semaphore<>(get_named_compile_time_arg_val("balance_sem_table")).wait_min(1);
        CircularBuffer cb_table(get_named_compile_time_arg_val("cb_balance"));
        cb_table.reserve_back(1);
        unit_table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_table.get_write_ptr());
        invalidate_l1_cache();
        global_q_start = 0;
        global_q_end = unit_table[0];
        cb_table.push_back(1);
    }
    const uint32_t q_per_core = global_q_end - global_q_start;
    const auto unit_at = [&](uint32_t k) -> uint32_t {
        if constexpr (balance) {
            return sparse_balance::unit_of(unit_table[1 + k]);
        } else {
            return k;
        }
    };
    [[maybe_unused]] const auto swapped_in = [&](uint32_t k) -> bool {
        return balance_remote && sparse_balance::is_imported(unit_table[1 + k]);
    };
    // The ring order before any iteration, replayed by the passes after the first.
    const auto ring_seq_start = fused_op_receiver.seq;
    for (uint32_t q_pass = 0; q_pass < num_q_passes; ++q_pass) {
        // This pass's blocks: the core's [q_pass, q_pass + 1) share of [global_q_start, global_q_end).
        const uint32_t pass_q_start = global_q_start + (q_pass * q_per_core) / num_q_passes;
        const uint32_t pass_q_end = global_q_start + ((q_pass + 1) * q_per_core) / num_q_passes;
        auto ring_seq_replay = ring_seq_start;
        q_pushed = false;
        pooled_pending = true;
        for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
            const bool ring_iter_is_active = ((active_ring_iter_mask >> ring_iter) & 1u) != 0;
            const uint32_t ring_id = [&]() -> uint32_t {
                if (q_pass > 0 || !ring_iter_is_active) {
                    // Every shard arrived (and was read) in the first pass: replay the ring order without waits.
                    // a73: an inactive iteration's shard is never read, so the first pass does not wait for it either
                    // (the waits are thresholds: a later active shard's wait covers the arrivals before it).
                    if (q_pass == 0) {
                        return fused_op_receiver.seq.get_next_ring_id([](uint32_t, uint32_t) {});
                    }
                    return ttnn::ring_attention_all_gather::tensor_rank_from_transport_rank<full_mesh_rank_mapping>(
                        ring_seq_replay.get_next_ring_id([](uint32_t, uint32_t) {}),
                        mesh_rows,
                        mesh_cols,
                        snake_orientation);
                }
                return ttnn::ring_attention_all_gather::tensor_rank_from_transport_rank<full_mesh_rank_mapping>(
                    fused_op_receiver.get_next_ring_id_and_sync(), mesh_rows, mesh_cols, snake_orientation);
            }();
            // Host precomputes which ring iterations have useful SDPA work; sync/ring-id sequencing
            // still advances above so reader stays aligned with compute, writer, and all-gather.
            if (!ring_iter_is_active) {
                continue;
            }

            const uint32_t do_pooled = (pooled_route && pooled_pending) ? 1u : 0u;
            // Per ring iteration:
            //   1. on the pass's first active iteration, the pass's Q chunks into cb_q_in;
            //   2. one plan record per resident chunk [this shard's kept-block words, head-group piece union lo, hi,
            //      do_pooled]; a chunk keeps a piece when it keeps any block of it;
            //   3. the shard's pieces once each, heads interleaved per k, skipping a piece no head-group member keeps
            //      (compute mirrors both rules);
            //   4. on the pass's first active iteration, the pooled K/V chunks once per head, then one bias row per
            //      resident chunk of that head (K and V first, so compute never waits for V behind a bias row).
            constexpr uint32_t kResMax = 32;
            const uint32_t n_res = pass_q_end - pass_q_start;
            ASSERT(n_res <= resident_slots);
            uint32_t res_nb[kResMax];
            uint32_t res_nq[kResMax];
            uint32_t res_qc[kResMax];
            // Bit i: resident chunk i is swapped in from another device.
            uint32_t res_imported = 0;
            for (uint32_t i = 0; i < n_res; ++i) {
                const auto d =
                    kGqaShare > 1
                        ? decompose_global_q_index_gqa(unit_at(pass_q_start + i), num_q_chunks, NH, kGqaShare)
                        : decompose_global_q_index(unit_at(pass_q_start + i), num_q_chunks, NH, use_zigzag_balancing);
                res_nb[i] = d.nb;
                res_nq[i] = d.nq;
                res_qc[i] = d.q_chunk;
                if constexpr (kGqaShare > 1 && side_on) {
                    // a63 / a73: each side unit (side block, q head) at its own spread position of the GQA order
                    const uint32_t per_g = kGqaShare * num_q_chunks;
                    const uint32_t r = unit_at(pass_q_start + i) % (NH * num_q_chunks);
                    const auto u = sparse_balance::share_side_unit(r % per_g, num_q_chunks, side_first, kGqaShare);
                    res_qc[i] = u.q_chunk;
                    res_nq[i] = (r / per_g) * kGqaShare + u.head;
                }
                if constexpr (balance_remote) {
                    res_imported |= swapped_in(pass_q_start + i) ? 1u << i : 0u;
                }
            }
            const auto imported = [&](uint32_t i) { return ((res_imported >> i) & 1u) != 0; };
            // 1. Q, once per pass. The reserve waits until compute has popped the previous pass's Q.
            if (!q_pushed) {
                for (uint32_t i = 0; i < n_res; ++i) {
                    const bool is_side = side_on && res_qc[i] >= side_first;
                    const uint32_t qc = is_side ? res_qc[i] - side_first : res_qc[i];
                    const Slice q_slice(res_nb[i], res_nq[i], qc * Sq_chunk_t, qc * Sq_chunk_t + Sq_chunk_t, 0, DHt);
                    if constexpr (balance_remote) {
                        if (imported(i) && !imports_ready) {
                            Semaphore<>(get_named_compile_time_arg_val("balance_sem_import")).wait_min(1);
                            imports_ready = true;
                        }
                    }
                    read_block(
                        is_side ? side_q_generator : (imported(i) ? import_q_generator : q_generator),
                        q_slice,
                        is_side ? side_Nt : q_local_padded_Nt,
                        cb_q_in,
                        q_tile_bytes,
                        false,
                        q_barrier_threshold);
                }
                if constexpr (num_q_passes > 1) {
                    // Fill cb_q_in to its capacity (resident_slots blocks) so compute pops it whole at the end of the
                    // pass and every pass's Q starts at the buffer's base: compute addresses Q block i at i blocks past
                    // the read pointer, which must not wrap.
                    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
                    const uint32_t pad_tiles = (resident_slots - n_res) * q_chunk_tiles;
                    if (pad_tiles > 0) {
                        CircularBuffer cb_q(cb_q_in);
                        cb_q.reserve_back(pad_tiles);
                        cb_q.push_back(pad_tiles);
                    }
                }
                q_pushed = true;
            }
            // 2. Kept bits and plans. The plan page's scratch (past its header) holds one mask read at a time: a
            //    chunk's shard slice here, its whole row (n_blocks_pad words) for the pooled bias.
            CircularBuffer cb_plan(cb_sparse_plan);
            cb_plan.reserve_back(1);
            uint32_t scratch = cb_plan.get_write_ptr() + plan_header_bytes;
            const auto read_chunk_row = [&](uint32_t i) {
                noc.async_read(
                    imported(i) ? import_mask_reader : mask_reader,
                    CoreLocalMem<uint32_t>(scratch),
                    mask_row_bytes,
                    {.page_id = res_nq[i] * mask_nqb_pad + res_qc[i]},
                    {});
                noc.async_read_barrier();
            };
            // This shard's slice of a row (nb_pad words from block ring_id * nb_pad) into the scratch.
            const auto read_shard_slice = [&](uint32_t i) {
                noc.async_read(
                    imported(i) ? import_mask_reader : mask_reader,
                    CoreLocalMem<uint32_t>(scratch),
                    mask_nb_pad * sizeof(uint32_t),
                    {.page_id = res_nq[i] * mask_nqb_pad + res_qc[i],
                     .offset_bytes = ring_id * mask_nb_pad * sizeof(uint32_t)},
                    {});
                noc.async_read_barrier();
            };
            // This shard's kept blocks of the slice in the scratch, as bits (block b: word b/32, bit b%32): the mask's
            // blocks that hold a real token, so a (Q chunk, shard) may keep none (compute creates a chunk's state at
            // its first kept block, wherever that is).
            constexpr uint32_t kBlockWords = plan_block_words;
            constexpr uint32_t kBlocksPerPiece = Sk_chunk_t / pooled_bias_gen::kBlockTiles;
            uint32_t live_bits[kBlockWords];  // the shard's blocks holding a real token, once per ring iteration
            sparse_ring_bits::live_bits<kBlockWords, has_block_counts>(live_bits, geo, counts_table, ring_id);
            const auto row_block_bits = [&](uint32_t(&words)[kBlockWords]) {
                sparse_ring_bits::row_bits<kBlockWords>(words, scratch, mask_nb, live_bits);
            };
            // Piece k is kept when any of its blocks is: the streaming / chain-union granularity. kPW words of piece
            // bits (a45: was two words, at most 64 pieces per shard).
            constexpr uint32_t kPW = plan_piece_words;
            const auto piece_bits_or = [&](const uint32_t(&words)[kBlockWords], uint32_t* bits) {
                sparse_ring_bits::piece_bits_or<kBlockWords, num_local_k_chunks, kBlocksPerPiece, kPW>(
                    words, mask_nb, bits);
            };
            // One-page plan (plan_rec_base != 0): every chunk's record [kept-block words][union piece words][do_pooled]
            // from word plan_rec_base (past the shard slice in the scratch), pushed once per iteration; the streaming
            // below reads the unions back from the page (compute pops it only after the last piece).
            constexpr uint32_t kPlanRec = kBlockWords + kPW + 1;
            const uint32_t plan_page_addr = cb_plan.get_write_ptr();
            [[maybe_unused]] const auto plan_rec = [&](uint32_t i) {
                return CoreLocalMem<volatile uint32_t>(plan_page_addr + (plan_rec_base + i * kPlanRec) * sizeof(uint32_t));
            };
            // A page per chunk (plan_rec_base == 0, a one-shard ring): the unions on the stack.
            [[maybe_unused]] uint32_t seg_stack[plan_rec_base == 0 ? kResMax * kPW : 1];
            const auto seg_union = [&](uint32_t i) -> volatile uint32_t* {
                if constexpr (plan_rec_base != 0) {
                    return reinterpret_cast<volatile uint32_t*>(
                        plan_page_addr + (plan_rec_base + i * kPlanRec + kBlockWords) * sizeof(uint32_t));
                } else {
                    return reinterpret_cast<volatile uint32_t*>(&seg_stack[i * kPW]);
                }
            };
            // Head segments and their chain-wide unions. The chain members cover the head this core participates
            // in; a segment of another head is a non-participant there (it reads its own K/V), so union = own.
            for (uint32_t i0 = 0; i0 < n_res;) {
                uint32_t i1 = i0;
                uint32_t u[kPW];
                for (uint32_t w = 0; w < kPW; ++w) {
                    u[w] = 0;
                }
                const bool member = head_cfg.participates && res_nq[i0] == head_cfg.head;
                while (i1 < n_res && res_nq[i1] / kGqaShare == res_nq[i0] / kGqaShare) {
                    read_shard_slice(i1);
                    uint32_t words[kBlockWords];
                    row_block_bits(words);
                    if constexpr (plan_rec_base != 0) {
                        auto rec = plan_rec(i1);
                        for (uint32_t w = 0; w < kBlockWords; ++w) {
                            rec[w] = words[w];
                        }
                    }
                    if (!member) {
                        piece_bits_or(words, u);
                    }
                    ++i1;
                }
                if (member) {
                    // Chain / group members stream every piece holding a live block of this shard: a superset of the
                    // members' union that needs no mask reads and is the same on every member. Compute skips a piece
                    // it keeps no block of.
                    piece_bits_or(live_bits, u);
                }
                for (uint32_t i = i0; i < i1; ++i) {
                    volatile uint32_t* s = seg_union(i);
                    for (uint32_t w = 0; w < kPW; ++w) {
                        s[w] = u[w];
                    }
                }
                i0 = i1;
            }
            if constexpr (plan_rec_base != 0) {
                for (uint32_t i = 0; i < n_res; ++i) {
                    auto rec = plan_rec(i);
                    rec[kBlockWords + kPW] = do_pooled;
                }
                cb_plan.push_back(1);
            } else {
                for (uint32_t i = 0; i < n_res; ++i) {
                    if (i > 0) {
                        cb_plan.reserve_back(1);  // one page: waits for compute to pop the previous plan
                        scratch = cb_plan.get_write_ptr() + plan_header_bytes;
                    }
                    // The chunk's own block bits, from its slice again (the scratch holds the last chunk's).
                    read_shard_slice(i);
                    uint32_t words[kBlockWords];
                    row_block_bits(words);
                    CoreLocalMem<volatile uint32_t> plan_words(cb_plan.get_write_ptr());
                    for (uint32_t w = 0; w < kBlockWords; ++w) {
                        plan_words[w] = words[w];
                    }
                    for (uint32_t w = 0; w < kPW; ++w) {
                        plan_words[kBlockWords + w] = seg_union(i)[w];
                    }
                    plan_words[kBlockWords + kPW] = do_pooled;
                    cb_plan.push_back(1);
                }
            }
            // 3. The shard's pieces, once each; heads interleaved per k in head order.
            const bool source_is_local = ring_id == ring_index;
            const uint32_t source_start_tile = ring_id * kv_local_padded_Nt;
            const uint32_t source_valid_kv_tiles =
                logical_nt > source_start_tile ? std::min(logical_nt - source_start_tile, kv_local_padded_Nt) : 0;
            const uint32_t end_seq_tile =
                source_is_local ? source_valid_kv_tiles : source_start_tile + source_valid_kv_tiles;
            // K and V share one chain link. Signal the link's next handshake (V(p), then K(p+1)) before forwarding
            // the current chunk when its page is free, so the upstream write overlaps this forward; at most one
            // transfer is outstanding per link. An armed K page carries to the next piece, never past the last.
            bool k_armed = false;
            uint32_t k_armed_addr = 0;
            const auto stream_piece = [&](uint32_t nb, uint32_t nq, uint32_t k, bool has_next) {
                const uint32_t nk = nq / q_heads_per_k;
                const uint32_t nv = nq / q_heads_per_v;
                const uint32_t row0 = (source_is_local ? 0 : source_start_tile) + k * Sk_chunk_t;
                const Slice k_slice(nb, nk, row0, row0 + Sk_chunk_t, 0, DHt);
                const bool k_rx = k_chain_moves && k_chain.should_receive(nq);
                const bool v_rx = v_chain_moves && v_chain.should_receive(nv);
                CircularBuffer cb_k(cb_k_in);
                if constexpr (kKvOneBarrier && !kDiagNoKv) {
                    // a73: K and V of the piece in flight together, one barrier (no chains: own DRAM reads only)
                    if (!k_rx && !v_rx && !k_armed) {
                        CircularBuffer cb_v1(cb_v_in);
                        cb_k.reserve_back(k_chunk_tiles);
                        cb_v1.reserve_back(v_chunk_tiles);
                        const uint32_t ka = cb_k.get_write_ptr();
                        const uint32_t va = cb_v1.get_write_ptr();
                        const Slice vs(nb, nv, row0, row0 + Sk_chunk_t, v_col_offset_t, v_col_offset_t + vDHt);
                        if (source_is_local) {
                            issue_kv_block(local_k_generator, k_slice, end_seq_tile, cb_k_in, ka, k_tile_bytes, true);
                            issue_kv_block(local_v_generator, vs, end_seq_tile, cb_v_in, va, v_tile_bytes, false);
                        } else {
                            issue_kv_block(gathered_k_generator, k_slice, end_seq_tile, cb_k_in, ka, k_tile_bytes, true);
                            issue_kv_block(gathered_v_generator, vs, end_seq_tile, cb_v_in, va, v_tile_bytes, false);
                        }
                        noc.async_read_barrier();
                        noc.write_zeros_l1_barrier();
                        cb_k.push_back(k_chunk_tiles);
                        cb_v1.push_back(v_chunk_tiles);
                        return;
                    }
                }
                uint32_t k_addr;
                if (k_armed) {
                    // Only chain-received pieces arm a page, and a chain member receives every piece of its stream
                    // (cores whose chunks span two heads are kept off the chains): the ready signal is already sent.
                    ASSERT(k_rx);
                    k_addr = k_armed_addr;
                    k_armed = false;
                } else {
                    cb_k.reserve_back(k_chunk_tiles);
                    k_addr = cb_k.get_write_ptr();
                    if (k_rx) {
                        k_chain.signal_ready(noc);
                    }
                }
                if (k_rx) {
                    k_chain.wait_data();
                } else if (kDiagNoKv) {
                    // a73 diagnosis: no K/V DRAM read
                } else if (source_is_local) {
                    fetch_block(local_k_generator, k_slice, end_seq_tile, cb_k_in, k_addr, k_tile_bytes, true);
                } else {
                    fetch_block(gathered_k_generator, k_slice, end_seq_tile, cb_k_in, k_addr, k_tile_bytes, true);
                }
                // Safe to push before forwarding: the page is not reused before piece p+2's reserve.
                cb_k.push_back(k_chunk_tiles);
                // Arm V(p) (reserve its page, signal ready) before forwarding K(p) when the page is free.
                const Slice v_slice(nb, nv, row0, row0 + Sk_chunk_t, v_col_offset_t, v_col_offset_t + vDHt);
                CircularBuffer cb_v(cb_v_in);
                uint32_t v_addr = 0;
                bool v_reserved = false;
                if (v_rx && cb_v.pages_reservable_at_back(v_chunk_tiles)) {
                    cb_v.reserve_back(v_chunk_tiles);
                    v_addr = cb_v.get_write_ptr();
                    v_reserved = true;
                    v_chain.signal_ready(noc);
                }
                if (k_chain_moves && k_chain.should_forward(nq, 0)) {
                    k_chain.forward_at(noc, k_addr, k_chunk_tiles, k_tile_bytes);
                }
                if (!v_reserved) {
                    cb_v.reserve_back(v_chunk_tiles);
                    v_addr = cb_v.get_write_ptr();
                    if (v_rx) {
                        v_chain.signal_ready(noc);
                    }
                }
                if (v_rx) {
                    v_chain.wait_data();
                } else if (kDiagNoKv) {
                    // a73 diagnosis: no K/V DRAM read
                } else if (source_is_local) {
                    fetch_block(local_v_generator, v_slice, end_seq_tile, cb_v_in, v_addr, v_tile_bytes, false);
                } else {
                    fetch_block(gathered_v_generator, v_slice, end_seq_tile, cb_v_in, v_addr, v_tile_bytes, false);
                }
                cb_v.push_back(v_chunk_tiles);
                // Arm K(p+1) before forwarding V(p) when there is a next piece and its page is free.
                if (k_rx && has_next && cb_k.pages_reservable_at_back(k_chunk_tiles)) {
                    cb_k.reserve_back(k_chunk_tiles);
                    k_armed_addr = cb_k.get_write_ptr();
                    k_armed = true;
                    k_chain.signal_ready(noc);
                }
                if (v_chain_moves && v_chain.should_forward(nv, 0)) {
                    v_chain.forward_at(noc, v_addr, v_chunk_tiles, v_tile_bytes);
                }
            };
            // After each streamed piece's K/V: one key-bias tile per block of the piece whose real tokens end inside a
            // tile (count % 32 real columns in its last tile), in block order. Compute addresses a piece's tiles from
            // the CB front and holds them for the piece's step, so they must not cross the CB end: when they would,
            // dummy pages fill it first (compute pops them the same way).
            const auto push_key_bias = [&](uint32_t k) {
                if constexpr (key_bias_tiles > 0) {
                    uint32_t n = 0;
                    for (uint32_t j = 0; j < kBlocksPerPiece; ++j) {
                        n += block_count(ring_id, k * kBlocksPerPiece + j) % 32 != 0 ? 1u : 0u;
                    }
                    if (n == 0) {
                        return;
                    }
                    CircularBuffer cb_kb(cb_key_bias);
                    if (kb_pos + n > key_bias_tiles) {
                        cb_kb.reserve_back(key_bias_tiles - kb_pos);
                        cb_kb.push_back(key_bias_tiles - kb_pos);
                        kb_pos = 0;
                    }
                    for (uint32_t j = 0; j < kBlocksPerPiece; ++j) {
                        const uint32_t real_cols = block_count(ring_id, k * kBlocksPerPiece + j) % 32;
                        if (real_cols != 0) {
                            cb_kb.reserve_back(1);
                            pooled_bias_gen::generate_key_bias_tile<key_bias_tile_bytes>(
                                noc, cb_kb.get_write_ptr(), real_cols, pooled_bias_table_base);
                            cb_kb.push_back(1);
                        }
                    }
                    kb_pos = kb_pos + n == key_bias_tiles ? 0 : kb_pos + n;
                }
            };
            uint32_t n_pieces = 0;  // pieces streamed this iteration (the first pass counts them)
            // Group delivery args (after the chain members): role (0 = none, reads its own K/V; 1 = producer;
            // 2 = consumer), producer NoC x, y, receiver count, rectangle count, then per rectangle (x_start,
            // y_start, x_end, y_end, cores), producer only. Every member pushes the same page sequence, so the
            // producer's page for a piece is every consumer's.
            //   consumer: reserve K/V pages, credit the producer (+1), wait for the delivered count, push; never
            //     credit past the iteration's last piece (the pooled pages after it are this core's own).
            //   producer: read K/V from DRAM, push, wait for receivers x (pieces so far) credits, multicast K, V,
            //     then the new count.
            // The credit lookahead must stay one piece: then the shared credit sum reaches receivers x p only if
            // every consumer has credited p; a deeper lookahead lets a fast consumer's credits stand in for a slow
            // one's and the multicast overwrites a page the slow core has not popped.
            [[maybe_unused]] const uint32_t g_base = pooled_bias_table_base + pooled_bias_gen::kTableWords;
            [[maybe_unused]] const uint32_t g_role = group_mcast ? get_arg_val<uint32_t>(g_base) : 0;
            [[maybe_unused]] uint32_t g_granted = 0;  // pieces credited this iteration
            [[maybe_unused]] uint32_t g_ahead = 0;    // pieces credited, not yet pushed
            const auto g_try_grant = [&](bool blocking) -> bool {
                if (g_granted >= n_pieces) {
                    return false;
                }
                CircularBuffer cb_k(cb_k_in);
                CircularBuffer cb_v(cb_v_in);
                const uint32_t k_need = k_chunk_tiles * (g_ahead + 1);
                const uint32_t v_need = v_chunk_tiles * (g_ahead + 1);
                if (!blocking &&
                    (g_ahead > 0 || !cb_k.pages_reservable_at_back(k_need) || !cb_v.pages_reservable_at_back(v_need))) {
                    return false;
                }
                cb_k.reserve_back(k_need);
                cb_v.reserve_back(v_need);
                ++g_ahead;
                ++g_granted;
                Semaphore<>(head_sender_semaphore_id)
                    .up(noc, get_arg_val<uint32_t>(g_base + 1), get_arg_val<uint32_t>(g_base + 2), 1);
                return true;
            };
            const auto g_grant_ahead = [&]() {
                while (g_try_grant(false)) {
                }
            };
            const auto stream_piece_group = [&](uint32_t nb, uint32_t nq, uint32_t k) {
                CircularBuffer cb_k(cb_k_in);
                CircularBuffer cb_v(cb_v_in);
                if (g_role == 2) {
                    if (g_ahead == 0) {
                        g_try_grant(true);
                    }
                    {
                        Semaphore<>(head_receiver_semaphore_id).wait_min(res_group_pieces + 1);
                    }
                    cb_k.push_back(k_chunk_tiles);
                    cb_v.push_back(v_chunk_tiles);
                    --g_ahead;
                    ++res_group_pieces;
                    g_grant_ahead();
                    return;
                }
                // Producer.
                const uint32_t nk = nq / q_heads_per_k;
                const uint32_t nv = nq / q_heads_per_v;
                const uint32_t row0 = (source_is_local ? 0 : source_start_tile) + k * Sk_chunk_t;
                const Slice k_slice(nb, nk, row0, row0 + Sk_chunk_t, 0, DHt);
                const Slice v_slice(nb, nv, row0, row0 + Sk_chunk_t, v_col_offset_t, v_col_offset_t + vDHt);
                cb_k.reserve_back(k_chunk_tiles);
                cb_v.reserve_back(v_chunk_tiles);
                const uint32_t k_addr = cb_k.get_write_ptr();
                const uint32_t v_addr = cb_v.get_write_ptr();
                if (!kDiagNoKv) {
                    if (source_is_local) {
                        fetch_block(local_k_generator, k_slice, end_seq_tile, cb_k_in, k_addr, k_tile_bytes, true);
                        fetch_block(local_v_generator, v_slice, end_seq_tile, cb_v_in, v_addr, v_tile_bytes, false);
                    } else {
                        fetch_block(gathered_k_generator, k_slice, end_seq_tile, cb_k_in, k_addr, k_tile_bytes, true);
                        fetch_block(gathered_v_generator, v_slice, end_seq_tile, cb_v_in, v_addr, v_tile_bytes, false);
                    }
                }
                // Push first: the multicast only reads the pages, and they are not reserved again before this
                // core's compute has popped them and the writes below are flushed.
                cb_k.push_back(k_chunk_tiles);
                cb_v.push_back(v_chunk_tiles);
                ++res_group_pieces;
                const uint32_t n_recv = get_arg_val<uint32_t>(g_base + 3);
                const uint32_t n_rects = get_arg_val<uint32_t>(g_base + 4);
                {
                    Semaphore<>(head_sender_semaphore_id).wait_min(n_recv * res_group_pieces);
                    Semaphore<> count_src(head_valid_semaphore_id);
                    count_src.set(res_group_pieces);
                    for (uint32_t r = 0; r < n_rects; ++r) {
                        const uint32_t a = g_base + 5 + 5 * r;
                        // NoC 1 runs the other way: its rectangle starts at the high corner.
                        const bool rev = noc.get_noc_id() == 1;
                        const uint32_t x0 = get_arg_val<uint32_t>(a + (rev ? 2 : 0));
                        const uint32_t y0 = get_arg_val<uint32_t>(a + (rev ? 3 : 1));
                        const uint32_t x1 = get_arg_val<uint32_t>(a + (rev ? 0 : 2));
                        const uint32_t y1 = get_arg_val<uint32_t>(a + (rev ? 1 : 3));
                        const uint32_t n_dests = get_arg_val<uint32_t>(a + 4);
                        // K and V linked, then the count: back to back, no flush in between (ChainLink::forward).
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(k_addr),
                            MulticastEndpoint{},
                            k_chunk_tiles * k_tile_bytes,
                            n_dests,
                            {},
                            {.noc_x_start = x0, .noc_y_start = y0, .noc_x_end = x1, .noc_y_end = y1, .addr = k_addr},
                            /*linked=*/true);
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(v_addr),
                            MulticastEndpoint{},
                            v_chunk_tiles * v_tile_bytes,
                            n_dests,
                            {},
                            {.noc_x_start = x0, .noc_y_start = y0, .noc_x_end = x1, .noc_y_end = y1, .addr = v_addr},
                            /*linked=*/true);
                        count_src.relay_multicast(
                            noc, Semaphore<>(head_receiver_semaphore_id), x0, y0, x1, y1, n_dests, /*linked=*/false);
                    }
                    noc.async_writes_flushed();
                }
            };
            {
                // Two passes over the same (piece, head group) order: a count first, so each streamed piece knows
                // whether another follows in this iteration (the lookahead arms the next page), then the stream.
                uint32_t j = 0;
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    if constexpr (group_mcast) {
                        if (pass == 1 && g_role == 2) {
                            g_grant_ahead();  // the first pieces' credits, before the first wait
                        }
                    }
                    for (uint32_t k = 0; k < num_local_k_chunks; ++k) {
                        // Compute uses kv_chunk_starts_before_logical_end<false, false, ...>: keep the two equal.
                        static_assert(!chunked_enabled, "the sparse op is not chunked");
                        if (!chunked_kv_chunk_is_live<
                                false,  // no KV-pad rotation
                                chunked_enabled,
                                kv_local_padded_Nt,
                                chunk_size_t,
                                kv_region_Nt>(ring_id, k, Sk_chunk_t, logical_nt, logical_nt)) {
                            continue;
                        }
                        for (uint32_t i0 = 0; i0 < n_res;) {
                            uint32_t i1 = i0;
                            while (i1 < n_res && res_nq[i1] / kGqaShare == res_nq[i0] / kGqaShare) {
                                ++i1;
                            }
                            const bool union_kept = ((seg_union(i0)[k >> 5] >> (k & 31)) & 1u) != 0;
                            if (union_kept) {
                                if (pass == 0) {
                                    ++n_pieces;
                                } else {
                                    ++j;
                                    if constexpr (group_mcast) {
                                        // A group serves one head; a member's chunks never span two (factory).
                                        if (g_role != 0) {
                                            stream_piece_group(res_nb[i0], res_nq[i0], k);
                                        } else {
                                            stream_piece(res_nb[i0], res_nq[i0], k, j < n_pieces);
                                        }
                                    } else {
                                        stream_piece(res_nb[i0], res_nq[i0], k, j < n_pieces);
                                    }
                                    push_key_bias(k);
                                }
                            }
                            i0 = i1;
                        }
                    }
                }
            }
            // 4. Pooled chunks, once per head, then one bias row per resident chunk of the head (pooled route only).
            if constexpr (pooled_route) {
                if (do_pooled) {
                    const auto pooled_k_generator = PaddedAddrGenerator(
                        TensorAccessor(pooled_k_args, pooled_k_addr),
                        TensorTileShape(1, NH, mask_n_blocks_pad / 32, DHt));
                    const auto pooled_v_generator = PaddedAddrGenerator(
                        TensorAccessor(pooled_v_args, pooled_v_addr),
                        TensorTileShape(1, NH, mask_n_blocks_pad / 32, vDHt));
                    if constexpr (plan_rec_base != 0) {
                        // The row reads below fill the whole scratch, records included: work in the free plan page
                        // (compute holds this iteration's page, reading its records in place, until the iteration
                        // ends). The next iteration's reserve returns the same page.
                        cb_plan.reserve_back(1);
                        scratch = cb_plan.get_write_ptr() + plan_header_bytes;
                    }
                    constexpr uint32_t pooled_rows_t = mask_n_blocks_pad / 32;
                    for (uint32_t i0 = 0; i0 < n_res;) {
                        uint32_t i1 = i0;
                        while (i1 < n_res && res_nq[i1] == res_nq[i0]) {
                            ++i1;
                        }
                        const uint32_t nq = res_nq[i0];
                        for (uint32_t pc = 0; pc < pooled_chunks; ++pc) {
                            const uint32_t tiles = pc + 1 == pooled_chunks ? pooled_last_tiles : Sk_chunk_t;
                            const uint32_t row0 = pc * Sk_chunk_t;
                            CircularBuffer cb_k(cb_k_in);
                            cb_k.reserve_back(k_chunk_tiles);
                            pooled_k_generator.issue_reads(
                                Slice(0, nq, row0, row0 + tiles, 0, DHt),
                                pooled_rows_t,
                                cb_k_in,
                                cb_k.get_write_ptr(),
                                k_tile_bytes,
                                k_tile_bytes * Sk_chunk_t,
                                0);
                            noc.async_read_barrier();
                            noc.write_zeros_l1_barrier();
                            cb_k.push_back(k_chunk_tiles);
                            CircularBuffer cb_v(cb_v_in);
                            cb_v.reserve_back(v_chunk_tiles);
                            pooled_v_generator.issue_reads(
                                Slice(0, nq, row0, row0 + tiles, 0, vDHt),
                                pooled_rows_t,
                                cb_v_in,
                                cb_v.get_write_ptr(),
                                vDHt * v_tile_bytes,
                                v_tile_bytes,
                                0);
                            noc.async_read_barrier();
                            noc.write_zeros_l1_barrier();
                            cb_v.push_back(v_chunk_tiles);
                            const uint32_t slice_bytes = tiles * 32 * sizeof(uint32_t);
                            const bool from_lut = slice_bytes + slice_bytes / 2 <= mask_row_bytes;
                            const uint32_t lut = scratch + slice_bytes;
                            if (from_lut) {
                                pooled_bias_gen::build_chunk_lut<has_block_counts>(
                                    lut, row0, tiles, geo, pooled_bias_table_base, counts_table);
                            }
                            for (uint32_t i = i0; i < i1; ++i) {
                                // The chunk's own row back into the plan scratch: compute reads only the header
                                // words of a plan page, and every page has been popped by now.
                                if (from_lut) {
                                    noc.async_read(
                                        imported(i) ? import_mask_reader : mask_reader,
                                        CoreLocalMem<uint32_t>(scratch),
                                        slice_bytes,
                                        {.page_id = res_nq[i] * mask_nqb_pad + res_qc[i],
                                         .offset_bytes = row0 * 32 * sizeof(uint32_t)},
                                        {});
                                    noc.async_read_barrier();
                                } else {
                                    read_chunk_row(i);
                                }
                                CircularBuffer cb_bias(cb_pooled_bias);
                                cb_bias.reserve_back(Sk_chunk_t);
                                // Block-form row: exact iff the block's own bit is set on a block with a real token.
                                if (from_lut) {
                                    pooled_bias_gen::generate_rows<pooled_bias_tile_bytes>(
                                        cb_bias.get_write_ptr(), tiles, scratch, lut, pooled_bias_table_base);
                                } else {
                                    pooled_bias_gen::generate_tiles<pooled_bias_tile_bytes, has_block_counts>(
                                        noc,
                                        cb_bias.get_write_ptr(),
                                        row0,
                                        tiles,
                                        geo,
                                        CoreLocalMem<volatile uint32_t>(scratch),
                                        pooled_bias_table_base,
                                        counts_table);
                                }
                                cb_bias.push_back(Sk_chunk_t);
                            }
                        }
                        i0 = i1;
                    }
                }
            }

            pooled_pending = false;
        }
    }
}
