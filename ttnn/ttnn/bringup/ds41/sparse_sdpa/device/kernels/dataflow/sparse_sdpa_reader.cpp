// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa reader: per token, gather Q rows + per-chunk indexed K rows (sentinel suffix zero-filled),
// plus the per-token partial-boundary mask tile. (The persistent scaler/col-identity/-inf tiles are built
// by the lighter-loaded writer.) Uses the object-based NoC + circular-buffer APIs.
//
// Sentinels are a contiguous tail (producer contract): nv = first-sentinel index = valid-key count, so only
// ceil(nv/k_chunk) chunks are active; all-sentinel chunks are skipped (no read/fill/compute), compute learns
// nv + the active count via cb_ctrl. The per-chunk K gather is split across BOTH NoCs (the op is NoC-link
// bound): the reader gathers half the rows on its NoC and hands the other half to the writer (cb_kreq/kack),
// which gathers them on its NoC into the same shared cb_k_rm L1.

#include <stdint.h>
#include "api/tile_constants.h"  // tt::constants::TILE_HEIGHT
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "sparse_sdpa_gather.hpp"  // dual-NoC trid-ring gather helper (shared with the writer)
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

constexpr uint32_t sentinel = sparse_sdpa::INDEX_SENTINEL;
constexpr uint16_t neg_inf_bf16 = 0xFF80u;

// Binary-search the first sentinel of an index row (sentinels are a contiguous tail) -> valid-key count.
template <uint32_t topk>
FORCE_INLINE uint32_t count_valid_keys(volatile tt_l1_ptr uint32_t* idx_ptr) {
    uint32_t lo = 0, hi = topk;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (idx_ptr[mid] == sentinel) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo == 0 ? 1 : lo;  // contract guarantees >=1 valid; guard anyway
}

// Valid rows among the `span` rows from row_base.
FORCE_INLINE uint32_t valid_rows_in_span(uint32_t valid, uint32_t row_base, uint32_t span) {
    if (valid <= row_base) {
        return 0;
    }
    const uint32_t remaining = valid - row_base;
    return remaining < span ? remaining : span;
}

namespace gather = sparse_sdpa::gather_request;

FORCE_INLINE void send_gather_request(experimental::CB& cb, gather::Message message) {
    cb.reserve_back(1);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr gather::Message*>(cb.get_write_ptr());
    dst->kind = message.kind;
    dst->base = message.base;
    dst->dst_l1 = message.dst_l1;
    dst->split = message.split;
    dst->scale_dst_l1 = message.scale_dst_l1;
    dst->window = message.window;
    cb.push_back(1);
}

// Compile-time args (at file scope for the helpers below).
constexpr uint32_t H = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::H);
constexpr uint32_t S = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::S);
constexpr uint32_t topk = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::TOPK);
constexpr uint32_t k_chunk = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::K_CHUNK);
constexpr uint32_t k_dim =
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::K_DIM);  // q/kv head dim (from the tensor)

// CB ids from the factory (the SparseCB enum is the single source).
constexpr uint32_t cb_q_rm = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_Q_RM);
constexpr uint32_t cb_k_rm = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_K_RM);
constexpr uint32_t cb_mask_part = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_MASK_PART);
constexpr uint32_t cb_idx = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_IDX);
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_CTRL);

// Element sizes (from the tensors' dtypes).
constexpr uint32_t q_elem_bytes = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::Q_ELEM_BYTES);  // bf16
constexpr uint32_t kv_elem_bytes =
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::KV_ELEM_BYTES);  // bf16 or fp8_e4m3
constexpr uint32_t idx_elem_bytes = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::IDX_ELEM_BYTES);  // uint32
constexpr bool block_cyclic = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::BLOCK_CYCLIC) != 0;
constexpr uint32_t bc_chunk_local = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::BC_CHUNK_LOCAL);
constexpr uint32_t bc_sp = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::BC_SP);
constexpr uint32_t bc_shard_stride_gap = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::BC_SHARD_STRIDE_GAP);
constexpr uint32_t bc_slab_stride_gap = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::BC_SLAB_STRIDE_GAP);
constexpr bool scaled_kv = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::SCALED_KV) != 0;
constexpr bool fused_dequant = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::FUSED_DEQUANT) != 0;
constexpr uint32_t latent_width = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::LATENT_WIDTH);
constexpr uint32_t cb_k_scale_bcast = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_K_SCALE_BCAST);
constexpr uint32_t packed_row_bytes = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::PACKED_ROW_BYTES);
constexpr uint32_t cb_kreq = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_KREQ);
constexpr uint32_t cb_kack = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_KACK);
constexpr uint32_t stage_pages = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_PAGES);
constexpr bool staging = stage_pages > 0;
constexpr uint32_t stage_num_cores = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_NUM_CORES);
constexpr uint32_t cb_stage = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_STAGE);
constexpr uint32_t stage_num_banks = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_NUM_BANKS);
constexpr sparse_sdpa::kv_stage::Alignment stage_align{
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_L1_ALIGNMENT),
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_DRAM_ALIGNMENT)};
static_assert(
    stage_align.l1 % NOC_L1_WRITE_ALIGNMENT_BYTES == 0 && stage_align.dram % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
constexpr uint32_t stage_block_shift = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_BLOCK_SHIFT);
constexpr uint32_t gather_slabs = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::GATHER_SLABS);

// kv carries a RUNTIME tensor shape (its T dim is common runtime args, not compile-time), so its accessor
// spans both the compile-time AND common-runtime arg streams. Thread both offsets through all three.
// Fork options (SPARSE_SDPA_ROW_BFP4 / SPARSE_SDPA_KV_WINDOW): their compile-time args follow reader_ct_arg::END and
// the window's address follows reader_common_arg::END (sparse_sdpa_common.hpp ROW_BFP4_CT_COUNT /
// ROW_BFP4_COMMON_COUNT).
constexpr auto q_args = TensorAccessorArgs<
    sparse_sdpa::reader_ct_arg::END + sparse_sdpa::ROW_BFP4_CT_COUNT,
    sparse_sdpa::reader_common_arg::END + sparse_sdpa::ROW_BFP4_COMMON_COUNT>();
constexpr auto kv_args =
    TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
constexpr auto idx_args =
    TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
#ifdef SPARSE_SDPA_SPLIT_WINDOW
// ROW_BFP4 / ROW_BFP8 / KV_WINDOW (fork options): the window tensor (chunk 0 of the [window | top-k] list)
constexpr auto kvw_args =
    TensorAccessorArgs<idx_args.next_compile_time_args_offset(), idx_args.next_common_runtime_args_offset()>();
constexpr uint32_t last_accessor_common_end = kvw_args.next_common_runtime_args_offset();
#else
constexpr uint32_t last_accessor_common_end = idx_args.next_common_runtime_args_offset();
#endif
// The staging cores' NoC coordinates follow the accessor args (see sparse_sdpa::KvStage).
constexpr uint32_t stage_xy_arg = last_accessor_common_end;
#ifdef SPARSE_SDPA_ROW_BFP4
// ROW_BFP4 (fork option): kv = bfloat4_b row records (chunks >= 1), the window = chunk 0
constexpr uint32_t ct_rb = sparse_sdpa::reader_ct_arg::END;
constexpr uint32_t cb_k4_rm = get_compile_time_arg_val(ct_rb + sparse_sdpa::row_bfp4_ct_arg::CB_K4_RM);
constexpr uint32_t cb_k4_rec = get_compile_time_arg_val(ct_rb + sparse_sdpa::row_bfp4_ct_arg::CB_K4_REC);
constexpr uint32_t k4_eb = sparse_sdpa::row_bfp4_exp_bytes(k_dim);
#endif

constexpr uint32_t n_chunks = topk / k_chunk;
#ifdef SPARSE_SDPA_SPLIT_WINDOW
constexpr uint32_t window_keys = k_chunk;  // the index list's window part (read from kv_window, not kv)
#else
constexpr uint32_t window_keys = 0;
#endif
constexpr uint32_t q_row_bytes = k_dim * q_elem_bytes;   // Q row (bf16)
constexpr uint32_t k_row_bytes = k_dim * kv_elem_bytes;  // K row (native dtype: fp8 or bf16)
constexpr uint32_t latent_row_bytes = latent_width;
constexpr uint32_t scale_blocks = sparse_sdpa::scale_block_count(latent_width);
constexpr uint32_t idx_row_bytes = topk * idx_elem_bytes;  // one index row
constexpr uint32_t stage_run = sparse_sdpa::kv_stage::run_rows(block_cyclic, bc_chunk_local, stage_num_banks);
using Stage = sparse_sdpa::KvStage<stage_num_cores, packed_row_bytes, stage_num_banks, stage_run, stage_block_shift>;
constexpr uint32_t stage_cap_blocks = sparse_sdpa::kv_stage::cap_blocks(
    stage_pages, packed_row_bytes, stage_num_cores, stage_run, stage_align, stage_block_shift);
static_assert(!staging || stage_cap_blocks > 0, "the host stages only when the staging CB holds a whole block");

// The gathers' setup: the staging cores' coordinates and the fused-dequant scale table. With staging it overlaps
// the copy reads instead of delaying the samples.
FORCE_INLINE void setup_gathers(const sparse_sdpa::kv_stage::Xy* xy) {
    if constexpr (staging) {
        Stage::init_coords(xy);
    }
    if constexpr (fused_dequant) {
        sparse_sdpa::Pow2ScaleTable::init();
    }
}

// KV staging (kv_stage, sparse_sdpa_common.hpp): post samples, take core 0's plan, copy, wait for LIVE. Tokens
// [first_tok, end_tok) are this core's. Once per op, so built for size (cold): the kernel config buffer holds every
// kernel's text.
template <typename Kv, typename Idx>
__attribute__((cold, noinline)) void stage_kv(
    Stage& stage,
    Noc& noc,
    const Kv& kv,
    const Idx& idx,
    experimental::CB& idx_cb,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t kv_page_offset,
    uint32_t first_tok,
    uint32_t end_tok) {
    namespace ks = sparse_sdpa::kv_stage;
    constexpr uint32_t samplers = ks::sampling_cores(stage_num_cores);
    constexpr uint32_t sample_slot = ks::sample_slot_bytes(stage_align);
    using Plan = sparse_sdpa::BlockPlan<samplers, sample_slot, stage_cap_blocks, stage_block_shift>;
    const uint32_t core = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::STAGE_CORE_INDEX);
    const uint32_t nblocks = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_ROWS) >> stage_block_shift;
    const uint32_t meta = experimental::CB(cb_stage).get_write_ptr();
    const uint32_t list_l1 = meta + ks::list_offset(stage_num_cores, stage_align);
    volatile tt_l1_ptr ks::BlockId* list = reinterpret_cast<volatile tt_l1_ptr ks::BlockId*>(list_l1);
    stage.slots = meta + ks::meta_bytes(stage_num_cores, stage_align);
    const auto* xy = reinterpret_cast<const ks::Xy*>(get_common_arg_addr(stage_xy_arg));
    const uint64_t core0 = get_noc_addr(ks::xy_x(xy[0]), ks::xy_y(xy[0]), 0);
    if (core % sparse_sdpa::tuning::SAMPLER_STRIDE == 0) {
        const uint32_t scratch = meta + ks::scratch_offset(stage_num_cores, stage_align);
        volatile tt_l1_ptr uint32_t* slot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        slot[0] = 0;
        if (first_tok < end_tok) {  // this core has a token
            noc.async_read(idx, idx_cb, idx_row_bytes, {.page_id = first_tok}, {.offset_bytes = 0});
            noc.async_read_barrier();
            // [window k_chunk | top-k] lists (fork options): the samples come from the top-k part (kv's rows)
            sparse_sdpa::sample_picks<topk - window_keys, stage_block_shift>(idx_ptr + window_keys, slot);
        }
        dataflow_kernel_lib::l1_stores_landed(scratch);  // slot[0] is stored last
        noc_async_write(
            scratch, core0 | (meta + (core / sparse_sdpa::tuning::SAMPLER_STRIDE) * sample_slot), sample_slot);
        noc_async_write_barrier();
        sparse_sdpa::inc_remote_sem(core0, ks::COUNT_SEMAPHORE_ID);
    }
    // Core 0 multicasts the staged block list with its count + 1, then ks::LIVE once every copy landed.
    constexpr auto stage_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("stage_mcast_ct_offset"),
        get_named_compile_time_arg_val("stage_mcast_rt_offset")>();
    auto stage_sender = stage_mcast.optional_sender(noc);  // core 0
    if (core == 0) {
        sparse_sdpa::wait_sem_at_least(get_semaphore(ks::COUNT_SEMAPHORE_ID), samplers);
        const uint32_t planned = Plan::plan(meta, nblocks, list);
        // An empty list still sends one aligned word (unread), so the plan has one send path.
        dataflow_kernel_lib::l1_stores_landed(list_l1 + (planned > 0 ? planned - 1 : 0) * sizeof(ks::BlockId));
        stage_sender->send(list_l1, list_l1, ks::list_bytes(planned > 0 ? planned : 1, stage_align.l1), planned + 1);
    }
    const uint32_t staged = stage_mcast.observe_signal() - 1;
    if (staged > 0) {  // nothing staged skips the copy and its handshake
        sparse_sdpa::stage_copy_runs<block_cyclic, bc_chunk_local, bc_sp, bc_shard_stride_gap, bc_slab_stride_gap>(
            stage, kv, kv_page_offset, list, staged, core, 0);
    }
    setup_gathers(xy);
    if (staged > 0) {
        Stage::build_table(list, staged, nblocks);
        noc_async_read_barrier();
        // The writer read the count before it posted: LIVE (on the same flag) cannot reach it first.
        sparse_sdpa::wait_sem_at_least(get_semaphore(ks::WRITER_SEMAPHORE_ID), 1);
        sparse_sdpa::inc_remote_sem(core0, ks::COUNT_SEMAPHORE_ID);
        if (core == 0) {
            sparse_sdpa::wait_sem_at_least(get_semaphore(ks::COUNT_SEMAPHORE_ID), samplers + stage_num_cores);
            stage_sender->send_signal(ks::LIVE);
        }
        stage_mcast.observe_signal(ks::LIVE);
    }
    stage.rows = staged << stage_block_shift;
}

// Scaled KV: gathers one group (gather_slabs 32-row slabs) of a chunk into cb_k_rm, the writer gathering half on its
// NoC.
template <typename Kv>
struct KGather {
    Noc& noc;
    const Kv& kv;
    const Stage& stage;
    experimental::CB& k_cb;
    experimental::CB& scale_bcast_cb;
    experimental::CB& kreq_cb;
    experimental::CB& kack_cb;
    volatile tt_l1_ptr uint32_t* idx_ptr;
    uint32_t kv_page_offset;

    // Group `row_tile` of chunk `chunk`, of a token with `nv` valid keys, in a segment whose last active chunk is
    // seg_hi - 1. solo: this reader gathers every row itself and the writer is not asked (it may still be writing the
    // previous token's output).
    void group(uint32_t chunk, uint32_t row_tile, bool solo, uint32_t nv, uint32_t seg_hi) const {
        const uint32_t base = chunk * k_chunk;
        const uint32_t valid = (nv - base) < k_chunk ? (nv - base) : k_chunk;  // (0, k_chunk]
        constexpr uint32_t row_tiles = k_chunk / tt::constants::TILE_HEIGHT;
        static_assert(gather_slabs >= 1 && row_tiles % gather_slabs == 0, "gather groups must split the chunk");
        constexpr uint32_t group_rows = gather_slabs * tt::constants::TILE_HEIGHT;
        const uint32_t row_base = row_tile * tt::constants::TILE_HEIGHT;
        const uint32_t rows = valid_rows_in_span(valid, row_base, group_rows);
        const uint32_t split = solo ? 0u : rows / 2;

        k_cb.reserve_back(group_rows);
        scale_bcast_cb.reserve_back(gather_slabs * scale_blocks);
        const uint32_t k_write_ptr = k_cb.get_write_ptr();
        const uint32_t scale_write_ptr = scale_bcast_cb.get_write_ptr();
        const uint32_t slab_base = base + row_base;
        const bool is_last_slab = (chunk == seg_hi - 1) && (row_tile + gather_slabs == row_tiles);

        if (!solo) {
            send_gather_request(
                kreq_cb,
                {.kind = is_last_slab ? gather::LAST_K : gather::K,
                 .base = slab_base,
                 .dst_l1 = k_write_ptr,
                 .split = split,
                 .scale_dst_l1 = scale_write_ptr});
        }

        // Expands the scales of the rows that landed while the writer handles its own half. The two RISCs write
        // disjoint rows of the same scale broadcast tiles. With nothing staged every pick reads DRAM.
        sparse_sdpa::gather_scaled_rows<
            staging,
            block_cyclic,
            bc_chunk_local,
            bc_sp,
            bc_shard_stride_gap,
            bc_slab_stride_gap,
            fused_dequant,
            packed_row_bytes,
            latent_row_bytes>(
            noc, kv, stage, k_write_ptr, idx_ptr, slab_base, split, rows, kv_page_offset, scale_write_ptr);
        if (!solo) {
            kack_cb.wait_front(1);
            kack_cb.pop_front(1);
        }

        if (rows < group_rows) {
            noc.async_write_zeros(
                k_cb, (group_rows - rows) * packed_row_bytes, {.offset_bytes = rows * packed_row_bytes});
            noc.write_zeros_l1_barrier();
        }
        // Zero the scale rows for the padded suffix after both real-row halves have joined.
        sparse_sdpa::clear_scale_rows<scale_blocks, fused_dequant>(scale_write_ptr, rows, group_rows);
        k_cb.push_back(group_rows);
        scale_bcast_cb.push_back(gather_slabs * scale_blocks);
    }
};

void kernel_main() {
    const uint32_t q_addr = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::Q_ADDRESS);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_ADDRESS);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::INDICES_ADDRESS);
    const uint32_t tok_start = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_START);
    const uint32_t tok_count = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_COUNT);
    const uint32_t head_c0 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::HEAD_C0);
    const uint32_t tail_c1 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TAIL_C1);
    // Indexed KV cache: page offset (cache_batch_idx * T) selecting the cache's batch slot; 0 if not indexed.
    const uint32_t kv_batch_page_offset =
        get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_BATCH_PAGE_OFFSET);

    Noc noc;
    experimental::CB q_cb(cb_q_rm), k_cb(cb_k_rm), mask_part_cb(cb_mask_part), idx_cb(cb_idx), ctrl_cb(cb_ctrl);
    experimental::CB kreq_cb(cb_kreq), kack_cb(cb_kack);  // dual-NoC K-gather handoff to the writer
    experimental::CB scale_bcast_cb(cb_k_scale_bcast);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
#ifdef SPARSE_SDPA_SPLIT_WINDOW
    const auto kvw = TensorAccessor(kvw_args, get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::END));
#endif
#ifdef SPARSE_SDPA_ROW_BFP4
    const uint32_t k4_rec_l1 =
        (get_write_ptr(cb_k4_rec) + sparse_sdpa::ROW_BFP4_ALIGN - 1) & ~(sparse_sdpa::ROW_BFP4_ALIGN - 1);
    experimental::CB k4_rm_cb(cb_k4_rm);  // one page = one chunk's staging block, consumed by compute
#ifdef SPARSE_SDPA_WINDOW_BFP8
    // the window as bfloat8_b row records (kv_window uint8, or kv itself with ROW_BFP8): its own staging block
    experimental::CB k8_rm_cb(get_compile_time_arg_val(ct_rb + sparse_sdpa::row_bfp4_ct_arg::CB_K8_RM));
#endif
#endif
    // Reader-internal scratch for one token's index row (reserved once, reused).
    idx_cb.reserve_back(1);
    const uint32_t idx_l1 = idx_cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);

    Stage stage;
    if constexpr (staging) {
        stage_kv(
            stage,
            noc,
            kv,
            idx,
            idx_cb,
            idx_ptr,
            kv_batch_page_offset,
            tok_start - (head_c0 != 0 ? 1u : 0u),
            tok_start + tok_count + (tail_c1 != 0 ? 1u : 0u));
    } else {
        setup_gathers(nullptr);
    }
    const KGather<decltype(kv)> k_gather{
        noc, kv, stage, k_cb, scale_bcast_cb, kreq_cb, kack_cb, idx_ptr, kv_batch_page_offset};

    // Segments: [HEAD (split-K)] FULL tokens [TAIL (split-K)]; without split-K only FULL tokens.
    const uint32_t head_segs = head_c0 != 0 ? 1u : 0u;
    const uint32_t n_segs = head_segs + tok_count + (tail_c1 != 0 ? 1u : 0u);
    bool first_q = true;  // this core's first Q fetch (see the Q loop)
    for (uint32_t seg = 0; seg < n_segs; ++seg) {
        uint32_t tok, c_lo, c_hi, kind;
        if (seg < head_segs) {
            tok = tok_start - 1, c_lo = head_c0, c_hi = n_chunks, kind = sparse_sdpa::seg_kind::HEAD;
        } else {
            const uint32_t f = seg - head_segs;
            tok = tok_start + f, c_lo = 0;
            c_hi = f < tok_count ? n_chunks : tail_c1;
            kind = f < tok_count ? sparse_sdpa::seg_kind::FULL : sparse_sdpa::seg_kind::TAIL;
        }
        // indices row for this token (page = tok) -> idx_cb scratch
        noc.async_read(idx, idx_cb, idx_row_bytes, {.page_id = tok}, {.offset_bytes = 0});
        noc.async_read_barrier();

#ifdef SPARSE_SDPA_SPLIT_WINDOW
        // [window k_chunk | top-k]: each part has its own sentinel tail. nv0 = the window's valid keys (>= 1),
        // nvk = the top-k's (may be 0); VALID_KEYS keeps the meaning "keys up to the last chunk's boundary".
        const uint32_t nv0 = count_valid_keys<k_chunk>(idx_ptr);
        uint32_t nvk;
        {
            uint32_t lo = k_chunk, hi = topk;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (idx_ptr[mid] == sentinel) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            nvk = lo - k_chunk;
        }
        const uint32_t nv = nvk ? k_chunk + nvk : nv0;
        const uint32_t n_active = 1 + (nvk + k_chunk - 1) / k_chunk;
#else
        // nv = valid-key count; only ceil(nv/k_chunk) chunks are active.
        const uint32_t nv = count_valid_keys<topk>(idx_ptr);
        const uint32_t n_active = (nv + k_chunk - 1) / k_chunk;  // whole-token active chunk count
#endif
        const uint32_t seg_hi = c_hi < n_active ? c_hi : n_active;
        const uint32_t n_seg = seg_hi > c_lo ? seg_hi - c_lo : 0u;  // only a HEAD segment can be empty

        // hand the active chunk count + valid-key count to compute (it can't issue DRAM reads to derive
        // them). nv lets compute place the boundary mask (which key tiles of the last chunk to -inf).
        ctrl_cb.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_cb.get_write_ptr());
            cp[sparse_sdpa::control_message::ACTIVE_CHUNKS] = n_seg;
            cp[sparse_sdpa::control_message::VALID_KEYS] = nv;
            cp[sparse_sdpa::control_message::CHUNK_BASE] = c_lo;
            cp[sparse_sdpa::control_message::SEG_KIND] = kind;
#ifdef SPARSE_SDPA_SPLIT_WINDOW
            cp[sparse_sdpa::control_message::WINDOW_VALID] = nv0;
#endif
        }
        ctrl_cb.push_back(1);

        if (n_seg == 0) {
            // Empty HEAD: tell the writer (it signals core i-1 that there is nothing to merge).
            send_gather_request(kreq_cb, {.kind = gather::EMPTY_HEAD});
            continue;
        }
        // After the core's first token, compute still finishes the previous token and holds cb_q_rm (one Q block), so
        // between Q blocks gather this token's first group (solo) instead of waiting. It stays within the K FIFO (two
        // or more groups; compute frees the previous token's slabs without this Q) and is never the token's last group,
        // which the writer must see. Only with staged rows: a lone DRAM gather is slower than the split one.
        uint32_t prefetched = 0;
        // Q: H head-rows -> cb_q_rm, one 32-head block at a time (compute tilizes each block as it lands, and
        // cb_q_rm holds one block). Q is [1,H,S,576] row-major: row (h,tok) = page h*S+tok. For the core's first Q,
        // which every core fetches at once and compute waits on, the writer reads rows [16, 32) of each block on its
        // NoC (a Q request through cb_kreq) while this reads rows [0, 16). Later tokens' Q is read here alone, ahead
        // of compute: the writer serves a request only after writing the previous token's output.
        const bool split_q = first_q;
        first_q = false;
        const uint32_t q_rows_here = split_q ? tt::constants::TILE_HEIGHT / 2 : tt::constants::TILE_HEIGHT;
        for (uint32_t h0 = 0; h0 < H; h0 += tt::constants::TILE_HEIGHT) {
            q_cb.reserve_back(tt::constants::TILE_HEIGHT);
            if (split_q) {
                send_gather_request(kreq_cb, {.kind = gather::Q, .base = h0, .dst_l1 = q_cb.get_write_ptr()});
            }
            for (uint32_t r = 0; r < q_rows_here; ++r) {
                noc.async_read(
                    q, q_cb, q_row_bytes, {.page_id = (h0 + r) * S + tok}, {.offset_bytes = r * q_row_bytes});
            }
            noc.async_read_barrier();
            if (split_q) {
                kack_cb.wait_front(1);
                kack_cb.pop_front(1);
            }
            q_cb.push_back(tt::constants::TILE_HEIGHT);
            if constexpr (scaled_kv && staging) {
                if (!split_q && h0 + tt::constants::TILE_HEIGHT < H && stage.rows > 0 && prefetched == 0 &&
                    c_lo + 1 < seg_hi && !q_cb.pages_reservable_at_back(tt::constants::TILE_HEIGHT)) {
                    k_gather.group(c_lo, 0, true, nv, seg_hi);
                    prefetched = 1;
                }
            }
        }
        for (uint32_t chunk = c_lo; chunk < seg_hi; ++chunk) {
            const uint32_t base = chunk * k_chunk;
#ifdef SPARSE_SDPA_SPLIT_WINDOW
            const uint32_t valid = chunk == 0 ? nv0 : ((nv - base) < k_chunk ? (nv - base) : k_chunk);
            const gather::Kind k_kind = chunk == seg_hi - 1 ? gather::LAST_K : gather::K;
#else
            const uint32_t valid = (nv - base) < k_chunk ? (nv - base) : k_chunk;  // (0, k_chunk]
#endif

#if defined(SPARSE_SDPA_ROW_BFP4)
            if (chunk > 0) {
                // bfloat4_b row records -> the staging block (exponents | nibbles, 64 B aligned within the page): the
                // writer reads rows [0, half), this RISC [half, valid); the sentinel tail's exponents and nibbles are
                // zeroed (NoC zero writes). Compute turns the block into tiles with the unpacker.
                const uint32_t half = valid >> 1;
                k4_rm_cb.reserve_back(1);
                const uint32_t page_l1 = k4_rm_cb.get_write_ptr();
                const uint32_t block_off = (sparse_sdpa::ROW_BFP4_ALIGN - (page_l1 % sparse_sdpa::ROW_BFP4_ALIGN)) %
                                           sparse_sdpa::ROW_BFP4_ALIGN;
                const uint32_t block_l1 = page_l1 + block_off;
                send_gather_request(
                    kreq_cb, {.kind = k_kind, .base = base, .dst_l1 = block_l1, .split = half, .window = gather::TOPK});
                sparse_sdpa::gather_bfp4_records<staging, k_dim, k_chunk, sparse_sdpa::tuning::SCALED_K_TRID_RING>(
                    noc, kv, stage, block_l1, k4_rec_l1, idx_ptr, base, half, valid, kv_batch_page_offset);
                if (valid < k_chunk) {
                    noc.async_write_zeros(
                        k4_rm_cb, (k_chunk - valid) * k4_eb, {.offset_bytes = block_off + valid * k4_eb});
                    noc.async_write_zeros(
                        k4_rm_cb,
                        (k_chunk - valid) * (k_dim / 2),
                        {.offset_bytes = block_off + k_chunk * k4_eb + valid * (k_dim / 2)});
                    noc.write_zeros_l1_barrier();
                }
                kack_cb.wait_front(1);  // the writer's rows landed
                kack_cb.pop_front(1);
                k4_rm_cb.push_back(1);
            } else {
#ifdef SPARSE_SDPA_WINDOW_BFP8
                // chunk 0: the window's bfloat8_b row records -> its staging block, as the bfloat4_b chunks above
                const uint32_t half = valid >> 1;
                k8_rm_cb.reserve_back(1);
                const uint32_t page_l1 = k8_rm_cb.get_write_ptr();
                const uint32_t block_off = (sparse_sdpa::ROW_BFP4_ALIGN - (page_l1 % sparse_sdpa::ROW_BFP4_ALIGN)) %
                                           sparse_sdpa::ROW_BFP4_ALIGN;
                const uint32_t block_l1 = page_l1 + block_off;
                send_gather_request(
                    kreq_cb,
                    {.kind = k_kind, .base = base, .dst_l1 = block_l1, .split = half, .window = gather::WINDOW});
#ifdef SPARSE_SDPA_WINDOW_BLOCKS
                sparse_sdpa::gather_bfp8_window_blocks<k_dim, k_chunk>(noc, kvw, block_l1, idx_ptr[base], half, valid);
#else
                sparse_sdpa::gather_bfp4_rows<k_dim, k_chunk, sparse_sdpa::tuning::SCALED_K_TRID_RING, k_dim>(
                    noc, kvw, block_l1, idx_ptr, base, half, valid, 0);
#endif
                if (valid < k_chunk) {
                    noc.async_write_zeros(
                        k8_rm_cb, (k_chunk - valid) * k4_eb, {.offset_bytes = block_off + valid * k4_eb});
                    noc.async_write_zeros(
                        k8_rm_cb,
                        (k_chunk - valid) * k_dim,
                        {.offset_bytes = block_off + k_chunk * k4_eb + valid * k_dim});
                    noc.write_zeros_l1_barrier();
                }
                kack_cb.wait_front(1);
                kack_cb.pop_front(1);
                k8_rm_cb.push_back(1);
#else
                // chunk 0: the window's bf16 rows (kv_window), tilized by compute as a BF16 kv
                k_cb.reserve_back(k_chunk);
                const uint32_t k_write_ptr = k_cb.get_write_ptr();
                const uint32_t half = valid >> 1;
                send_gather_request(
                    kreq_cb,
                    {.kind = k_kind, .base = base, .dst_l1 = k_write_ptr, .split = half, .window = gather::WINDOW});
                sparse_sdpa::trid_ring_gather<false, 1, 1, 0, 0, sparse_sdpa::tuning::K_TRID_RING>(
                    noc, kvw, k_write_ptr, idx_ptr, base, half, valid, k_row_bytes, 0);
                kack_cb.wait_front(1);
                kack_cb.pop_front(1);
                if (valid < k_chunk) {
                    noc.async_write_zeros(k_cb, (k_chunk - valid) * k_row_bytes, {.offset_bytes = valid * k_row_bytes});
                    noc.write_zeros_l1_barrier();
                }
                k_cb.push_back(k_chunk);
#endif
            }
#elif defined(SPARSE_SDPA_KV_WINDOW)
            // chunk 0: the window's bf16 rows (kv_window, its own sentinel tail), chunks >= 1: the bf16 kv rows; both
            // gathered into cb_k_rm and tilized by compute, split over both NoCs as the plain path
            {
                k_cb.reserve_back(k_chunk);
                const uint32_t k_write_ptr = k_cb.get_write_ptr();
                const uint32_t half = valid >> 1;
                send_gather_request(
                    kreq_cb,
                    {.kind = k_kind,
                     .base = base,
                     .dst_l1 = k_write_ptr,
                     .split = half,
                     .window = chunk == 0 ? gather::WINDOW : gather::TOPK});
                if (chunk == 0) {
                    sparse_sdpa::trid_ring_gather<false, 1, 1, 0, 0, sparse_sdpa::tuning::K_TRID_RING>(
                        noc, kvw, k_write_ptr, idx_ptr, base, half, valid, k_row_bytes, 0);
                } else {
                    sparse_sdpa::trid_ring_gather<false, 1, 1, 0, 0, sparse_sdpa::tuning::K_TRID_RING>(
                        noc, kv, k_write_ptr, idx_ptr, base, half, valid, k_row_bytes, kv_batch_page_offset);
                }
                kack_cb.wait_front(1);
                kack_cb.pop_front(1);
                if (valid < k_chunk) {
                    noc.async_write_zeros(k_cb, (k_chunk - valid) * k_row_bytes, {.offset_bytes = valid * k_row_bytes});
                    noc.write_zeros_l1_barrier();
                }
                k_cb.push_back(k_chunk);
            }
#else
            if constexpr (scaled_kv) {
                // Stream gather_slabs 32-row compressed slabs per request: the group compute dequantizes at once
                // (DQ_SLAB_GROUP), so it waits for all of them anyway, and one request, one drain and one handshake
                // then serve the group. cb_k_rm owns the packed FIFO of two or more groups (the host's plan; a group
                // never wraps it); cb_k_rope_rm is a format-only BF16 view whose read pointer is derived by compute.
                constexpr uint32_t row_tiles = k_chunk / tt::constants::TILE_HEIGHT;
                for (uint32_t row_tile = chunk == c_lo ? prefetched * gather_slabs : 0; row_tile < row_tiles;
                     row_tile += gather_slabs) {
                    k_gather.group(chunk, row_tile, false, nv, seg_hi);
                }
            } else {
                // K chunk rows -> cb_k_rm: read the `valid` real keys, zero-fill the sentinel suffix.
                k_cb.reserve_back(k_chunk);
                const uint32_t k_write_ptr = k_cb.get_write_ptr();
                // Dual-NoC split gather: the K-row response data is the op's bottleneck (NoC-link bound, not
                // DRAM-controller bound), so we spread it across BOTH NoCs. The reader (this NoC) gathers
                // rows [half,valid); it hands the writer rows [0,half) via cb_kreq, and the writer gathers
                // them on ITS NoC into the same reserved cb_k_rm L1 (shared on-core), then acks via cb_kack -- each
                // link then carries half the gather traffic.
                const uint32_t half = valid >> 1;
                send_gather_request(
                    kreq_cb,
                    {.kind = chunk == seg_hi - 1 ? gather::LAST_K : gather::K,
                     .base = base,
                     .dst_l1 = k_write_ptr,
                     .split = half});
                // Reader gathers its half [half, valid) on its NoC (depth-4 trid ring, shared helper).
                sparse_sdpa::trid_ring_gather<
                    block_cyclic,
                    bc_chunk_local,
                    bc_sp,
                    bc_shard_stride_gap,
                    bc_slab_stride_gap,
                    sparse_sdpa::tuning::K_TRID_RING>(
                    noc, kv, k_write_ptr, idx_ptr, base, half, valid, k_row_bytes, kv_batch_page_offset);
                kack_cb.wait_front(1);  // writer's half landed in cb_k_rm L1
                kack_cb.pop_front(1);
                // Zero-fill the sentinel suffix: masked-key scores become a defined 0 (compute adds -inf).
                if (valid < k_chunk) {
                    noc.async_write_zeros(k_cb, (k_chunk - valid) * k_row_bytes, {.offset_bytes = valid * k_row_bytes});
                    noc.write_zeros_l1_barrier();
                }
                k_cb.push_back(k_chunk);
            }
#endif

            // Boundary mask: only the LAST active chunk can have sentinels. Its key tile that straddles
            // `valid` (tile valid/32) needs cols >= valid%32 set to -inf; the tiles after it are fully
            // masked (compute bcast-adds the persistent cb_neginf there). Build the single partial-boundary
            // tile here only when the boundary lands mid-tile; row 0 only (compute adds it row-broadcast).
#ifdef SPARSE_SDPA_SPLIT_WINDOW
            const bool masked_chunk = chunk == n_active - 1 || chunk == 0;  // the window has its own tail
#else
            const bool masked_chunk = chunk == n_active - 1;
#endif
            if (masked_chunk && (valid % tt::constants::TILE_WIDTH) != 0) {
                mask_part_cb.reserve_back(1);
                {
                    const uint32_t first_masked_col = valid % tt::constants::TILE_WIDTH;
                    volatile tt_l1_ptr uint16_t* mask_tile =
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask_part_cb.get_write_ptr());
                    // Write row 0 of the tile: cols [0,FACE_WIDTH) are face0 row 0 (offset = col); cols
                    // [FACE_WIDTH,TILE_WIDTH) are face1 row 0 (offset = FACE_HW + col - FACE_WIDTH). Cols at or
                    // past the boundary get -inf, the rest 0.
                    for (uint32_t col = 0; col < tt::constants::TILE_WIDTH; ++col) {
                        const uint32_t elem_off = (col < tt::constants::FACE_WIDTH)
                                                      ? col
                                                      : (tt::constants::FACE_HW + col - tt::constants::FACE_WIDTH);
                        mask_tile[elem_off] = (col >= first_masked_col) ? neg_inf_bf16 : (uint16_t)0;
                    }
                }
                mask_part_cb.push_back(1);
            }
        }
    }
    if constexpr (staging) {
        noc_async_atomic_barrier();  // the SAMPLES / STAGED counts on core 0
    }
}
