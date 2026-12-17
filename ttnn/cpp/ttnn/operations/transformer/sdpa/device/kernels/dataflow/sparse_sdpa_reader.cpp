// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa reader: per token and head pass, gather the pass's Q rows (one tile row of heads per push, zero rows past
// the token's heads) + per-chunk indexed K rows (sentinel suffix zero-filled). Compute masks the sentinel tail in the
// pack thread (recipe_tail.hpp); the persistent recipe tiles are built by the lighter-loaded writer. Uses the
// object-based NoC + circular-buffer APIs.
//
// Sentinels are a contiguous tail (producer contract): nv = first-sentinel index = valid-key count, so only
// ceil(nv/k_chunk) chunks are active; all-sentinel chunks are skipped (no read/fill/compute), compute learns
// nv + the active count via the control page. The per-chunk K gather is split across BOTH NoCs (the op is NoC-link
// bound): the reader gathers half the rows on its NoC and hands the other half to the writer (cb_kreq/kack),
// which gathers them on its NoC into the same shared cb_k_rm L1.

#include <stdint.h>
#include "api/tile_constants.h"  // tt::constants::TILE_HEIGHT
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "sparse_sdpa_gather.hpp"  // dual-NoC trid-ring gather helper (shared with the writer)
#include "ttnn/operations/transformer/sdpa/device/kernels/recipe_ring_cbs.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

constexpr uint32_t sentinel = sparse_sdpa::INDEX_SENTINEL;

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

// Compile-time args (at file scope for the staging helpers below).
constexpr uint32_t H = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::H);
constexpr uint32_t S = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::S);
constexpr uint32_t topk = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::TOPK);
constexpr uint32_t k_chunk = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::K_CHUNK);
constexpr uint32_t k_dim =
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::K_DIM);  // q/kv head dim (from the tensor)

constexpr uint32_t q_tiles = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::Q_TILES);
constexpr uint32_t passes = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::PASSES);
constexpr uint32_t k_stage = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::K_STAGE_ROWS);
constexpr bool q_via_k_rm = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::Q_VIA_K_RM) != 0;
constexpr uint32_t q_stage = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::Q_STAGE_TILES);
static_assert(k_stage % tt::constants::TILE_HEIGHT == 0 && (k_chunk % k_stage == 0 || k_stage % k_chunk == 0));
static_assert(q_stage >= 1);
// A step's chunks per gather (unscaled KV staged a step at a time): one request per step, not per chunk.
constexpr uint32_t stage_chunks = k_stage > k_chunk ? k_stage / k_chunk : 1;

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
constexpr uint32_t packed_row_bytes = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::PACKED_ROW_BYTES);
static_assert(!scaled_kv || stage_chunks == 1);
// Paged TILE cache (SparsePagedKV): the gather writes the chunk's tiles straight into the recipe K CB (no row CB,
// no tilize), one chunk per step.
constexpr uint32_t paged_pool = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::PAGED_POOL);
constexpr uint32_t paged_blocks = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::PAGED_BLOCKS);
static_assert(paged_pool == 0 || (!scaled_kv && stage_chunks == 1 && !block_cyclic));

// kv carries a RUNTIME tensor shape (its T dim is common runtime args, not compile-time), so its accessor
// spans both the compile-time AND common-runtime arg streams. Thread both offsets through all three.
constexpr auto q_args = TensorAccessorArgs<sparse_sdpa::reader_ct_arg::END, sparse_sdpa::reader_common_arg::END>();
constexpr auto kv_args =
    TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
constexpr auto idx_args =
    TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();

// KV staging (kv_stage, sparse_sdpa_common.hpp; scaled FP8 interleaved KV only).
constexpr uint32_t stage_pages = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_PAGES);
constexpr bool staging = stage_pages > 0;
constexpr uint32_t stage_num_cores = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_NUM_CORES);
constexpr uint32_t stage_num_banks = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_NUM_BANKS);
constexpr sparse_sdpa::kv_stage::Alignment stage_align{
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_L1_ALIGNMENT),
    get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_DRAM_ALIGNMENT)};
static_assert(
    stage_align.l1 % NOC_L1_WRITE_ALIGNMENT_BYTES == 0 && stage_align.dram % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
constexpr uint32_t stage_block_shift = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_BLOCK_SHIFT);
constexpr uint32_t gather_slabs = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::GATHER_SLABS);
static_assert(!staging || (scaled_kv && paged_pool == 0), "the host stages only scaled FP8 row-major KV");
// The staging cores' NoC coordinates follow the accessor args (see sparse_sdpa::KvStage).
constexpr uint32_t stage_xy_arg = idx_args.next_common_runtime_args_offset();
constexpr uint32_t stage_run = sparse_sdpa::kv_stage::run_rows(block_cyclic, bc_chunk_local, stage_num_banks);
using Stage = sparse_sdpa::KvStage<stage_num_cores, packed_row_bytes, stage_num_banks, stage_run, stage_block_shift>;
constexpr uint32_t stage_cap_blocks = sparse_sdpa::kv_stage::cap_blocks(
    stage_pages, packed_row_bytes, stage_num_cores, stage_run, stage_align, stage_block_shift);
static_assert(!staging || stage_cap_blocks > 0, "the host stages only when the staging CB holds a whole block");
constexpr uint32_t n_chunks = topk / k_chunk;
constexpr uint32_t q_row_bytes = k_dim * q_elem_bytes;   // Q row (bf16)
constexpr uint32_t k_row_bytes = k_dim * kv_elem_bytes;  // K row (native dtype: fp8 or bf16)
constexpr uint32_t latent_row_bytes = latent_width;
constexpr uint32_t scale_blocks = sparse_sdpa::scale_block_count(latent_width);
constexpr uint32_t idx_row_bytes = topk * idx_elem_bytes;  // one index row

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

// KV staging (main's #67925 / #68547): post samples, take core 0's plan, copy, wait for LIVE. Tokens [first_tok,
// end_tok) are this core's. Once per op, so built for size (cold): the kernel config buffer holds every kernel's text.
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
    const uint32_t meta = experimental::CB(sparse_sdpa::recipe_cb::stage).get_write_ptr();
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
            sparse_sdpa::sample_picks<topk, stage_block_shift>(idx_ptr, slot);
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

    namespace cb = sparse_sdpa::recipe_cb;
    Noc noc;
    experimental::CB q_cb(q_via_k_rm ? cb::k_rm : cb::q_rm), k_cb(cb::k_rm), idx_cb(cb::idx), ctrl_cb(cb::ctrl);
    experimental::CB kreq_cb(cb::kreq), kack_cb(cb::kack);  // dual-NoC K-gather handoff to the writer
    experimental::CB scale_bcast_cb(cb::k_scale);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    // Reader-internal scratch for one token's index row (reserved once, reused).
    idx_cb.reserve_back(1);
    const uint32_t idx_l1 = idx_cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);

    // KV staging: the core's tokens' hottest KV blocks copied into the op's free L1 before attention (picks inside
    // them are then gathered from L1; the output does not depend on it).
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

    // Scaled KV: one group (gather_slabs 32-row compressed slabs) of the chunk at key `base` (`valid` real keys from
    // it) into the K row ring, the group compute dequantizes at once (dq_slab_group), so one request, one drain and one
    // handshake serve it. The ring holds whole groups (a group never wraps it); cb_k_rope_rm is a format-only BF16 view
    // whose read pointer is derived by compute. `solo`: this reader gathers every row and the writer is not asked.
    constexpr uint32_t group_rows = gather_slabs * tt::constants::TILE_HEIGHT;
    static_assert(!scaled_kv || !q_via_k_rm, "a scaled K group never lands between Q rows");
    const auto gather_group = [&](uint32_t base, uint32_t valid, uint32_t row_tile, bool solo, bool is_last) {
        const uint32_t row_base = row_tile * tt::constants::TILE_HEIGHT;
        const uint32_t rows = valid <= row_base ? 0u : (valid - row_base < group_rows ? valid - row_base : group_rows);
        const uint32_t split = solo ? 0u : rows / 2;

        k_cb.reserve_back(group_rows);
        scale_bcast_cb.reserve_back(gather_slabs * scale_blocks);
        const uint32_t k_write_ptr = k_cb.get_write_ptr();
        const uint32_t scale_write_ptr = scale_bcast_cb.get_write_ptr();
        const uint32_t slab_base = base + row_base;

        if (!solo) {
            kreq_cb.reserve_back(1);
            {
                volatile tt_l1_ptr uint32_t* request =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
                request[sparse_sdpa::gather_request::BASE] = slab_base;
                request[sparse_sdpa::gather_request::SPLIT] = split;
                request[sparse_sdpa::gather_request::IS_LAST] = is_last;
                request[sparse_sdpa::gather_request::DST_L1] = k_write_ptr;
                request[sparse_sdpa::gather_request::SCALE_DST_L1] = scale_write_ptr;
                request[sparse_sdpa::gather_request::EMPTY] = 0;
                request[sparse_sdpa::gather_request::IS_Q] = 0;
            }
            kreq_cb.push_back(1);
        }

        // This half's rows, their scales expanded into the scale broadcast tiles as they land (the two RISCs write
        // disjoint rows); staged picks come from L1.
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
            noc, kv, stage, k_write_ptr, idx_ptr, slab_base, split, rows, kv_batch_page_offset, scale_write_ptr);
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
    };

    // Segments: [HEAD (split-K)] FULL tokens [TAIL (split-K)]; without split-K only FULL tokens.
    const uint32_t head_segs = head_c0 != 0 ? 1u : 0u;
    const uint32_t n_segs = head_segs + tok_count + (tail_c1 != 0 ? 1u : 0u);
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
        // Q rows [t0, t0 + n) of pass `pass` (rows past the token's H heads are zeros) into the reserved Q CB space.
        // Q is [1,H,S,K_DIM] row-major: row (h,tok) = page h*S+tok.
        // `split`: the core's first Q fetch, which every core issues at once and compute waits on: the writer reads
        // rows [16, 32) of each real tile row on its NoC (an IS_Q request) while this reads rows [0, 16); returns the
        // request count (acked after the read barrier). Later fetches run ahead of compute here alone.
        auto read_q_rows = [&](uint32_t pass, uint32_t t0, uint32_t n, bool split = false) {
            uint32_t requests = 0;
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t h0 = (pass * q_tiles + t0 + t) * tt::constants::TILE_HEIGHT;
                const uint32_t offset = t * tt::constants::TILE_HEIGHT * q_row_bytes;
                if (h0 < H) {
                    if (split) {
                        kreq_cb.reserve_back(1);
                        volatile tt_l1_ptr uint32_t* request =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
                        request[sparse_sdpa::gather_request::BASE] = h0;
                        request[sparse_sdpa::gather_request::IS_LAST] = 0;
                        request[sparse_sdpa::gather_request::DST_L1] = q_cb.get_write_ptr() + offset;
                        request[sparse_sdpa::gather_request::EMPTY] = 0;
                        request[sparse_sdpa::gather_request::IS_Q] = 1;
                        kreq_cb.push_back(1);
                        ++requests;
                    }
                    const uint32_t rows = split ? tt::constants::TILE_HEIGHT / 2 : tt::constants::TILE_HEIGHT;
                    for (uint32_t r = 0; r < rows; ++r) {
                        noc.async_read(
                            q,
                            q_cb,
                            q_row_bytes,
                            {.page_id = (h0 + r) * S + tok},
                            {.offset_bytes = offset + r * q_row_bytes});
                    }
                } else {
                    noc.async_write_zeros(q_cb, tt::constants::TILE_HEIGHT * q_row_bytes, {.offset_bytes = offset});
                }
            }
            return requests;
        };
        // indices row for this token (page = tok) -> idx_cb scratch, with the first pass's first Q rows (they do not
        // depend on it: one read barrier for both; an empty segment leaves the Q rows unpushed).
        noc.async_read(idx, idx_cb, idx_row_bytes, {.page_id = tok}, {.offset_bytes = 0});
        constexpr uint32_t q_first = q_tiles < q_stage ? q_tiles : q_stage;
        q_cb.reserve_back(q_first * tt::constants::TILE_HEIGHT);
        const uint32_t q_requests = read_q_rows(0, 0, q_first, seg == 0);
        noc.async_read_barrier();
        noc.write_zeros_l1_barrier();
        for (uint32_t i = 0; i < q_requests; ++i) {
            kack_cb.wait_front(1);  // the writer's Q rows landed
            kack_cb.pop_front(1);
        }

        // nv = valid-key count; only ceil(nv/k_chunk) chunks are active.
        const uint32_t nv = count_valid_keys<topk>(idx_ptr);
        const uint32_t n_active = (nv + k_chunk - 1) / k_chunk;  // whole-token active chunk count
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
        }
        ctrl_cb.push_back(1);

        if (n_seg == 0) {
            // Empty HEAD: tell the writer (it signals core i-1 that there is nothing to merge).
            kreq_cb.reserve_back(1);
            {
                volatile tt_l1_ptr uint32_t* request =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
                request[sparse_sdpa::gather_request::IS_LAST] = 1;
                request[sparse_sdpa::gather_request::EMPTY] = 1;
                request[sparse_sdpa::gather_request::IS_Q] = 0;
            }
            kreq_cb.push_back(1);
            continue;
        }
        for (uint32_t pass = 0; pass < passes; ++pass) {
            // Scaled KV after the core's first pass: the writer is writing the previous pass's output, so the pass's
            // first group is gathered here alone (with the Q rows, before compute takes them) instead of waiting for
            // the writer's half. Never the pass's last group, which the writer must see.
            constexpr uint32_t groups_per_chunk = k_chunk / group_rows;
            uint32_t prefetched = 0;
            const auto prefetch = [&]() {
                if constexpr (scaled_kv && paged_pool == 0) {
                    if (prefetched == 0 && (seg != 0 || pass != 0) && n_seg * groups_per_chunk > 1) {
                        const uint32_t base = c_lo * k_chunk;
                        gather_group(base, nv - base, 0, true, false);
                        prefetched = 1;
                    }
                }
            };
            // Q: the pass's head rows, q_stage tile rows (32 heads each) per push and read barrier (the first pass's
            // first ones were read with the index row). The prefetch waits on compute's Q space no longer than Q does.
            for (uint32_t t0 = 0; t0 < q_tiles; t0 += q_stage) {
                const uint32_t n = q_tiles - t0 < q_stage ? q_tiles - t0 : q_stage;
                if (pass != 0 || t0 != 0) {
                    if (!q_cb.pages_reservable_at_back(n * tt::constants::TILE_HEIGHT)) {
                        prefetch();
                    }
                    q_cb.reserve_back(n * tt::constants::TILE_HEIGHT);
                    read_q_rows(pass, t0, n);
                    noc.async_read_barrier();
                    noc.write_zeros_l1_barrier();
                }
                q_cb.push_back(n * tt::constants::TILE_HEIGHT);
            }
            prefetch();
            for (uint32_t chunk = c_lo; chunk < seg_hi; chunk += stage_chunks) {
                // This gather's chunks: one, or a step's (stage_chunks; a segment's last step may hold fewer).
                const uint32_t span = (seg_hi - chunk < stage_chunks ? seg_hi - chunk : stage_chunks) * k_chunk;
                const uint32_t base = chunk * k_chunk;
                const uint32_t valid = (nv - base) < span ? (nv - base) : span;  // (0, span]
                // The writer drains a pass's output after the pass's last gather request.
                const bool last_of_pass = chunk * k_chunk + span == seg_hi * k_chunk;

                if constexpr (paged_pool != 0) {
                    // The chunk's pools into the K CB's K^T layout: this NoC gathers the even head-dim tiles, the
                    // writer the odd ones on its NoC into the same reserved tiles; then zero the masked rows.
                    constexpr uint32_t d_tiles = k_dim / tt::constants::TILE_WIDTH;
                    constexpr uint32_t k_tiles = k_chunk / tt::constants::TILE_HEIGHT;
                    experimental::CB kt_cb(recipe_ring_cb::k);
                    kt_cb.reserve_back(k_tiles * d_tiles);
                    const uint32_t dst = kt_cb.get_write_ptr();
                    const uint32_t n_pools = (valid + paged_pool - 1) / paged_pool;
                    kreq_cb.reserve_back(1);
                    {
                        volatile tt_l1_ptr uint32_t* request =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
                        request[sparse_sdpa::gather_request::BASE] = base;
                        request[sparse_sdpa::gather_request::SPLIT] = n_pools;
                        request[sparse_sdpa::gather_request::IS_LAST] = last_of_pass;
                        request[sparse_sdpa::gather_request::DST_L1] = dst;
                        request[sparse_sdpa::gather_request::EMPTY] = 0;
                        request[sparse_sdpa::gather_request::IS_Q] = 0;
                    }
                    kreq_cb.push_back(1);
                    sparse_sdpa::paged_pool_gather<paged_pool, d_tiles, k_tiles, paged_blocks>(
                        noc, kv, dst, idx_ptr, base, n_pools, kv_batch_page_offset, 0, 2);
                    noc.async_read_barrier();
                    kack_cb.wait_front(1);  // the writer's tiles landed
                    kack_cb.pop_front(1);
                    sparse_sdpa::paged_zero_rows<paged_pool, d_tiles, k_tiles, paged_blocks>(dst, idx_ptr, base, valid);
                    kt_cb.push_back(k_tiles * d_tiles);
                } else if constexpr (scaled_kv) {
                    constexpr uint32_t row_tiles = k_chunk / tt::constants::TILE_HEIGHT;
                    static_assert(gather_slabs >= 1 && row_tiles % gather_slabs == 0, "gather groups split the chunk");
                    for (uint32_t row_tile = chunk == c_lo ? prefetched * gather_slabs : 0; row_tile < row_tiles;
                         row_tile += gather_slabs) {
                        gather_group(
                            base, valid, row_tile, false, last_of_pass && row_tile + gather_slabs == row_tiles);
                    }
                } else {
                    // K rows of the gather's chunks -> cb_k_rm, `stage` rows per push (compute tilizes 32 at a time):
                    // read the real keys, zero-fill the sentinel suffix. A step-staged segment's short last step is
                    // pushed whole (zero rows past its chunks, as compute tilizes them): every push then starts at the
                    // CB's base, so no reservation runs past its end.
                    constexpr uint32_t stage = k_stage < k_chunk ? k_stage : k_chunk * stage_chunks;
                    for (uint32_t row_base = 0; row_base < span; row_base += stage) {
                        const uint32_t push = stage_chunks > 1 || span - row_base >= stage ? stage : span - row_base;
                        const uint32_t rows =
                            valid > row_base ? (valid - row_base < push ? valid - row_base : push) : 0u;
                        k_cb.reserve_back(push);
                        const uint32_t k_write_ptr = k_cb.get_write_ptr();
                        // Dual-NoC split gather: the K-row response data is the op's bottleneck (NoC-link bound, not
                        // DRAM-controller bound), so we spread it across BOTH NoCs. The reader (this NoC) gathers rows
                        // [half,rows); it hands the writer rows [0,half) via cb_kreq, and the writer gathers them on
                        // ITS NoC into the same reserved cb_k_rm L1 (shared on-core), then acks via cb_kack -- each
                        // link then carries half the gather traffic.
                        const uint32_t half = rows >> 1;
                        kreq_cb.reserve_back(1);
                        {
                            volatile tt_l1_ptr uint32_t* request =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
                            request[sparse_sdpa::gather_request::BASE] = base + row_base;
                            request[sparse_sdpa::gather_request::SPLIT] = half;
                            request[sparse_sdpa::gather_request::IS_LAST] = last_of_pass && row_base + push >= span;
                            request[sparse_sdpa::gather_request::DST_L1] = k_write_ptr;
                            request[sparse_sdpa::gather_request::EMPTY] = 0;
                            request[sparse_sdpa::gather_request::IS_Q] = 0;
                        }
                        kreq_cb.push_back(1);
                        // Reader gathers its half [half, rows) on its NoC (depth-4 trid ring, shared helper).
                        sparse_sdpa::trid_ring_gather<
                            block_cyclic,
                            bc_chunk_local,
                            bc_sp,
                            bc_shard_stride_gap,
                            bc_slab_stride_gap,
                            sparse_sdpa::tuning::K_TRID_RING>(
                            noc,
                            kv,
                            k_write_ptr,
                            idx_ptr,
                            base + row_base,
                            half,
                            rows,
                            k_row_bytes,
                            kv_batch_page_offset);
                        kack_cb.wait_front(1);  // writer's half landed in cb_k_rm L1
                        kack_cb.pop_front(1);
                        // Zero-fill the sentinel suffix: masked-key scores are a defined 0 before compute masks them.
                        if (rows < push) {
                            noc.async_write_zeros(
                                k_cb, (push - rows) * k_row_bytes, {.offset_bytes = rows * k_row_bytes});
                            noc.write_zeros_l1_barrier();
                        }
                        k_cb.push_back(push);
                    }
                }
            }
        }
    }
    if constexpr (staging) {
        noc_async_atomic_barrier();  // the sample / copy counts on core 0
    }
}
