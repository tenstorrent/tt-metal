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
#include "sparse_sdpa_gather.hpp"
#include <type_traits>  // dual-NoC trid-ring gather helper (shared with the writer)

constexpr uint32_t sentinel = 0xFFFFFFFFu;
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
    cb.push_back(1);
}

// Os: the staging prologue and segment control are cold; the gather (gather_group) is O2.
__attribute__((optimize("Os"))) void kernel_main() {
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
    constexpr uint32_t stage_slot_bytes = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_SLOT_BYTES);
    constexpr uint32_t stage_num_cores = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_NUM_CORES);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::CB_STAGE);
    constexpr uint32_t stage_num_banks = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_NUM_BANKS);
    constexpr bool stage_exact = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::STAGE_EXACT) != 0;
    constexpr uint32_t gather_slabs = get_compile_time_arg_val(sparse_sdpa::reader_ct_arg::GATHER_SLABS);

    // kv carries a RUNTIME tensor shape (its T dim is common runtime args, not compile-time), so its accessor
    // spans both the compile-time AND common-runtime arg streams. Thread both offsets through all three.
    constexpr auto q_args = TensorAccessorArgs<sparse_sdpa::reader_ct_arg::END, sparse_sdpa::reader_common_arg::END>();
    constexpr auto kv_args =
        TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto idx_args =
        TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
    // The staging cores' NoC coordinates and rectangle follow the accessor args (see sparse_sdpa::KvStage, stage_rect).
    constexpr uint32_t stage_xy_arg = idx_args.next_common_runtime_args_offset();

    const uint32_t q_addr = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::Q_ADDRESS);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_ADDRESS);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::INDICES_ADDRESS);
    const uint32_t tok_start = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_START);
    const uint32_t tok_count = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_COUNT);
    const uint32_t head_c0 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::HEAD_C0);
    const uint32_t tail_c1 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TAIL_C1);
    constexpr uint32_t n_chunks = topk / k_chunk;
    // Indexed KV cache: page offset (cache_batch_idx * T) selecting the cache's batch slot; 0 if not indexed.
    const uint32_t kv_batch_page_offset =
        get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_BATCH_PAGE_OFFSET);

    constexpr uint32_t q_row_bytes = k_dim * q_elem_bytes;   // Q row (bf16)
    constexpr uint32_t k_row_bytes = k_dim * kv_elem_bytes;  // K row (native dtype: fp8 or bf16)
    constexpr uint32_t latent_row_bytes = latent_width;
    constexpr uint32_t scale_blocks = sparse_sdpa::scale_block_count(latent_width);
    constexpr uint32_t idx_row_bytes = topk * idx_elem_bytes;  // one index row

    Noc noc;
    experimental::CB q_cb(cb_q_rm), k_cb(cb_k_rm), mask_part_cb(cb_mask_part), idx_cb(cb_idx), ctrl_cb(cb_ctrl);
    experimental::CB kreq_cb(cb_kreq), kack_cb(cb_kack);  // dual-NoC K-gather handoff to the writer
    experimental::CB scale_bcast_cb(cb_k_scale_bcast);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    // Reader-internal scratch for one token's index row (reserved once, reused).
    idx_cb.reserve_back(1);
    const uint32_t idx_l1 = idx_cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);

    // Segments: [HEAD (split-K)] FULL tokens [TAIL (split-K)]; without split-K only FULL tokens.
    const uint32_t head_segs = head_c0 != 0 ? 1u : 0u;
    const uint32_t n_segs = head_segs + tok_count + (tail_c1 != 0 ? 1u : 0u);
    bool have_idx = false;   // the first segment's index row is in idx_cb
    bool preloaded = false;  // ... and its control message went out; its Q is read during the staging
    // Out-of-line helpers shared by the staging preload and the segment loop (the kernel text is near its limit).
    // Rows [0, rows) of token tok's 32-head Q block h0 -> cb_q_rm's write block (issued, not waited for).
    const auto issue_q_rows = [&](uint32_t tok, uint32_t h0, uint32_t rows) __attribute__((noinline)) {
        for (uint32_t r = 0; r < rows; ++r) {
            noc.async_read(q, q_cb, q_row_bytes, {.page_id = (h0 + r) * S + tok}, {.offset_bytes = r * q_row_bytes});
        }
    };
    const auto read_idx_row = [&](uint32_t tok) __attribute__((noinline)) {
        noc.async_read(idx, idx_cb, idx_row_bytes, {.page_id = tok}, {.offset_bytes = 0});
        noc.async_read_barrier();
    };
    // Hand the segment's active chunk count + valid-key count to compute (it can't issue DRAM reads to derive them);
    // nv lets compute place the boundary mask (which key tiles of the last chunk to -inf).
    const auto push_ctrl = [&](uint32_t n_seg, uint32_t nv, uint32_t c_lo, uint32_t kind) __attribute__((noinline)) {
        ctrl_cb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_cb.get_write_ptr());
        cp[sparse_sdpa::control_message::ACTIVE_CHUNKS] = n_seg;
        cp[sparse_sdpa::control_message::VALID_KEYS] = nv;
        cp[sparse_sdpa::control_message::CHUNK_BASE] = c_lo;
        cp[sparse_sdpa::control_message::SEG_KIND] = kind;
        ctrl_cb.push_back(1);
    };
    // The fused dequant's scale table is built off the staging prologue's critical path.
    const auto init_scale_table = [&]() __attribute__((always_inline)) {
        if constexpr (fused_dequant) {
            sparse_sdpa::Pow2ScaleTable::init();
        }
    };
    if constexpr (!staging) {
        init_scale_table();
    }
    // KV staging (kv_stage, sparse_sdpa_common.hpp): post samples, take core 0's plan, copy, wait for LIVE.
    constexpr uint32_t stage_run = sparse_sdpa::kv_stage::run_rows(block_cyclic, bc_chunk_local, stage_num_banks);
    using BlockStage = sparse_sdpa::KvStage<stage_num_cores, stage_slot_bytes, stage_num_banks, stage_run>;
    using PlanStage = sparse_sdpa::PlannedStage<stage_num_cores, stage_slot_bytes>;
    using Stage = std::conditional_t<stage_exact, PlanStage, BlockStage>;
    Stage stage;
    // Generic, so only the staging this program uses is instantiated (block staging, or a sparse_sdpa_plan's rows).
    auto stage_prologue = [&](auto& st) {
        using St = std::remove_reference_t<decltype(st)>;
        if constexpr (St::EXACT) {
            // A sparse_sdpa_plan staged these rows (kv_plan): copy this core's (reader: page 2 * core), count in on
            // core 0 (both RISCs of every core), wait for LIVE.
            namespace ks = sparse_sdpa::kv_stage;
            init_scale_table();
            const uint32_t core = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::STAGE_CORE_INDEX);
            st.init(
                experimental::CB(cb_stage).get_write_ptr(),
                reinterpret_cast<const uint32_t*>(get_common_arg_addr(stage_xy_arg)));
            const uint32_t* rect = st.xy + stage_num_cores;
            const uint64_t core0 = get_noc_addr(st.xy[0] & 0xffffu, st.xy[0] >> 16, 0);
            sparse_sdpa::plan_copy_rows<
                block_cyclic,
                bc_chunk_local,
                bc_sp,
                bc_shard_stride_gap,
                bc_slab_stride_gap,
                stage_slot_bytes>(
                st.slots,
                get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::STAGED_ROWS_ADDRESS),
                core,
                0,
                kv,
                kv_batch_page_offset,
                get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_ROWS));
            const uint32_t staged_sem = get_semaphore(ks::STAGED_SEMAPHORE_ID);
            noc_semaphore_inc(core0 | staged_sem, 1);
            noc_async_atomic_barrier();
            const uint32_t live_l1 = get_semaphore(ks::LIVE_SEMAPHORE_ID);
            if (core == 0) {
                sparse_sdpa::wait_sem_at_least(staged_sem, 2 * stage_num_cores);
                sparse_sdpa::broadcast_value<stage_num_cores>(live_l1, 1, st.xy, rect);
            }
            sparse_sdpa::wait_sem_at_least(live_l1, 1);
            if (core == 0) {
                noc_async_write_barrier();
            }
            st.rows = 1;
        } else {
            namespace ks = sparse_sdpa::kv_stage;
            using Layout = sparse_sdpa::
                PlanLayout<stage_num_cores, ks::cap_blocks(stage_pages, stage_slot_bytes, stage_num_cores, stage_run)>;
            constexpr uint32_t G = Layout::OWNERS;
            using Plan = sparse_sdpa::BlockPlan<
                Layout::CAP_G,
                G,
                (stage_num_cores > sparse_sdpa::tuning::WIDE_CORES ? sparse_sdpa::tuning::KNEE_PCT_WIDE
                                                                   : sparse_sdpa::tuning::KNEE_PCT)>;
            const uint32_t core = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::STAGE_CORE_INDEX);
            const uint32_t nblocks =
                ks::blocks_of(get_common_arg_val<uint32_t>(sparse_sdpa::reader_common_arg::KV_ROWS));
            const uint32_t meta = experimental::CB(cb_stage).get_write_ptr();
            const uint32_t list_l1 = meta;
            volatile tt_l1_ptr uint16_t* list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list_l1);
            st.slots = meta + ks::meta_bytes(stage_num_cores);
            st.xy = reinterpret_cast<const uint32_t*>(get_common_arg_addr(stage_xy_arg));
            const uint32_t* rect = st.xy + stage_num_cores;
            const uint64_t core0 = get_noc_addr(st.xy[0] & 0xffffu, st.xy[0] >> 16, 0);
            uint64_t owner_noc[G];
            for (uint32_t o = 0; o < G; ++o) {
                const uint32_t xy = st.xy[o * Layout::STRIDE];
                owner_noc[o] = get_noc_addr(xy & 0xffffu, xy >> 16, 0);
            }
            const uint32_t ctr_l1 = st.slots;  // a plan owner's sample counters (BlockPlan)
            const uint32_t plan_l1 = get_semaphore(ks::PLAN_SEMAPHORE_ID);
            const uint32_t staged_sem = get_semaphore(ks::STAGED_SEMAPHORE_ID);
            const bool owner = Layout::is_owner(core);
            const uint32_t g = core / Layout::STRIDE;
            const uint32_t nblk = nblocks > g ? (nblocks - g + G - 1) / G : 0;  // this owner's blocks
            if (owner) {
                volatile tt_l1_ptr uint32_t* ctr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctr_l1);
                const uint32_t words = 1 + (nblk + 7) / 8 * 4;  // 16-bit counters, whole groups of 8
                for (uint32_t i = 0; i < words; ++i) {
                    ctr[i] = 0;
                }
                (void)ctr[words - 1];  // the zeros reached L1 before the NoC counts into them
                noc_semaphore_inc(core0 | staged_sem, 1);
            }
            if (core == 0) {
                sparse_sdpa::wait_sem_at_least(staged_sem, G);
                sparse_sdpa::broadcast_value<stage_num_cores>(plan_l1, ks::PLAN_GO, st.xy, rect);
            }
            {  // sample: read this core's first two idx rows; the reader counts the first, the writer the second
                const uint32_t first = tok_start - (head_c0 != 0 ? 1u : 0u);
                const uint32_t end = tok_start + tok_count + (tail_c1 != 0 ? 1u : 0u);
                const uint32_t rows_l1 = st.slots + ks::SAMPLE_IDX_OFFSET;
                uint32_t ntok = 0;
                for (uint32_t t = first; t < end && ntok < 2; ++t, ++ntok) {
                    noc.async_read(
                        idx,
                        UnicastEndpoint{},
                        idx_row_bytes,
                        {.page_id = t},
                        {.addr = rows_l1 + ntok * idx_row_bytes});
                }
                noc.async_read_barrier();
                invalidate_l1_cache();
                // The writer samples the second token (see its staging).
                sparse_sdpa::set_local_sem(ks::IDX_SEMAPHORE_ID, 1 + ntok);
                sparse_sdpa::post_samples<
                    G,
                    (stage_num_cores > sparse_sdpa::tuning::WIDE_CORES ? sparse_sdpa::tuning::SAMPLES_WIDE
                                                                       : sparse_sdpa::tuning::SAMPLES)>(
                    rows_l1, idx_row_bytes, ntok < 1 ? ntok : 1, topk, owner_noc, ctr_l1, nblocks, plan_l1);
            }
            // Owners: plan their share of the blocks once every RISC's samples landed; segments go to core 0.
            if (owner) {
                sparse_sdpa::wait_sem_at_least(get_semaphore(ks::SAMPLES_SEMAPHORE_ID), 2 * stage_num_cores);
                const uint32_t seg_l1 = list_l1 + g * Layout::SEG * 2;
                Plan::plan(
                    reinterpret_cast<const uint32_t*>(ctr_l1),
                    nblk,
                    g,
                    St::table,
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(seg_l1));
                if constexpr (Layout::SEG > 0) {
                    if (core != 0) {  // the segment goes to core 0, which multicasts the whole list
                        invalidate_l1_cache();
                        noc_async_write(seg_l1, core0 | seg_l1, Layout::SEG * 2);
                        noc_async_write_barrier();
                    }
                }
                noc_semaphore_inc(core0 | staged_sem, 1);
            }
            if (core == 0) {
                sparse_sdpa::wait_sem_at_least(staged_sem, 2 * G);
                if constexpr (Layout::STAGED > 0) {
                    sparse_sdpa::broadcast_plan<stage_num_cores>(list_l1, G * Layout::SEG, st.xy, rect);
                }
                sparse_sdpa::broadcast_value<stage_num_cores>(plan_l1, Layout::STAGED + ks::PLAN_BASE, st.xy, rect);
            }
            // While the plan completes: the tables, then the first segment's index row, control message and first Q
            // block (compute tilizes it meanwhile); the rest of Q is read between the copy's reads.
            uint32_t q_h0 = 0;
            bool q_pending = false;  // a Q block is reserved and its reads issued (untagged)
            const auto q_step = [&]() __attribute__((noinline)) {
                if (q_pending) {
                    return;
                }
                if (preloaded && q_h0 < H && q_cb.pages_reservable_at_back(tt::constants::TILE_HEIGHT)) {
                    q_cb.reserve_back(tt::constants::TILE_HEIGHT);
                    noc_async_read_set_trid(0);
                    issue_q_rows(tok_start - head_segs, q_h0, tt::constants::TILE_HEIGHT);
                    q_h0 += tt::constants::TILE_HEIGHT;
                    q_pending = true;
                }
            };
            const auto land_q = [&]() __attribute__((noinline)) {
                if (q_pending) {
                    noc.async_read_barrier();
                    q_cb.push_back(tt::constants::TILE_HEIGHT);
                    q_pending = false;
                }
            };
            const auto preload = [&]() __attribute__((noinline)) {
                init_scale_table();
                st.init_coords();
                if (n_segs > 0) {
                    read_idx_row(tok_start - head_segs);
                    have_idx = true;
                    const uint32_t nv = count_valid_keys<topk>(idx_ptr);
                    const uint32_t n_active = (nv + k_chunk - 1) / k_chunk;
                    const uint32_t c_lo = head_segs != 0 ? head_c0 : 0u;
                    const uint32_t c_hi = head_segs != 0 || tok_count > 0 ? n_chunks : tail_c1;
                    const uint32_t seg_hi = c_hi < n_active ? c_hi : n_active;
                    if (seg_hi > c_lo) {  // an empty HEAD goes through the segment loop
                        push_ctrl(
                            seg_hi - c_lo,
                            nv,
                            c_lo,
                            head_segs != 0
                                ? sparse_sdpa::seg_kind::HEAD
                                : (tok_count > 0 ? sparse_sdpa::seg_kind::FULL : sparse_sdpa::seg_kind::TAIL));
                        preloaded = true;
                        q_step();
                        land_q();
                    }
                }
            };
            const auto finish_preload = [&]() __attribute__((noinline)) {
                land_q();
                while (preloaded && q_h0 < H) {
                    q_step();
                    land_q();
                }
            };
            if (core != 0) {
                preload();
            }
            sparse_sdpa::wait_sem_at_least(plan_l1, ks::PLAN_BASE);
            if (core == 0) {
                preload();  // after its broadcasts
            }
            const uint32_t staged = sparse_sdpa::sem_value(plan_l1) - ks::PLAN_BASE;
            if (staged > 0) {  // nothing staged skips the copy and its handshake
                invalidate_l1_cache();
                St::template build_table<Layout>(list, staged, nblocks);
                sparse_sdpa::stage_copy_runs<
                    block_cyclic,
                    bc_chunk_local,
                    bc_sp,
                    bc_shard_stride_gap,
                    bc_slab_stride_gap,
                    stage_num_cores,
                    Layout>(st, kv, kv_batch_page_offset, list, staged, core, 0, [&]() { q_step(); });
                land_q();  // the copy's barrier covered its reads
                sparse_sdpa::wait_sem_at_least(get_semaphore(ks::WRITER_SEMAPHORE_ID), 1);
                noc_semaphore_inc(core0 | staged_sem, 1);
                finish_preload();
                const uint32_t live_l1 = get_semaphore(ks::LIVE_SEMAPHORE_ID);
                if (core == 0) {
                    sparse_sdpa::wait_sem_at_least(staged_sem, 2 * G + stage_num_cores);
                    sparse_sdpa::broadcast_value<stage_num_cores>(live_l1, 1, st.xy, rect);
                }
                sparse_sdpa::wait_sem_at_least(live_l1, 1);
            } else {
                finish_preload();
            }
            if (core == 0) {
                noc_async_write_barrier();  // the plan and LIVE broadcasts
            }
            st.rows = staged * ks::BLOCK;
        }
    };
    if constexpr (staging) {
        stage_prologue(stage);
    }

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
        // indices row for this token (page = tok) -> idx_cb scratch (the staging read the first one)
        if (seg != 0 || !have_idx) {
            read_idx_row(tok);
        }
        const bool pre = seg == 0 && preloaded;  // control message and Q already sent

        // nv = valid-key count; only ceil(nv/k_chunk) chunks are active.
        const uint32_t nv = count_valid_keys<topk>(idx_ptr);
        const uint32_t n_active = (nv + k_chunk - 1) / k_chunk;  // whole-token active chunk count
        const uint32_t seg_hi = c_hi < n_active ? c_hi : n_active;
        const uint32_t n_seg = seg_hi > c_lo ? seg_hi - c_lo : 0u;  // only a HEAD segment can be empty

        // hand the active chunk count + valid-key count to compute (it can't issue DRAM reads to derive
        // them). nv lets compute place the boundary mask (which key tiles of the last chunk to -inf).
        if (!pre) {
            push_ctrl(n_seg, nv, c_lo, kind);
        }

        if (n_seg == 0) {
            // Empty HEAD: tell the writer (it signals core i-1 that there is nothing to merge).
            send_gather_request(kreq_cb, {.kind = gather::EMPTY_HEAD});
            continue;
        }
        // One gather group (gather_slabs 32-row slabs) of chunk `chunk`. solo: this reader gathers every row itself
        // and the writer is not asked (it may still be writing the previous token's output).
        auto gather_group =
            [&](uint32_t chunk, uint32_t row_tile, bool solo) __attribute__((noinline, optimize("O2"))) {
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

                if constexpr (staging) {  // with nothing staged every pick reads DRAM
                    sparse_sdpa::trid_ring_gather_staged<
                        block_cyclic,
                        bc_chunk_local,
                        bc_sp,
                        bc_shard_stride_gap,
                        bc_slab_stride_gap,
                        sparse_sdpa::SCALED_K_TRID_RING>(
                        kv,
                        stage,
                        k_write_ptr,
                        idx_ptr,
                        slab_base,
                        split,
                        rows,
                        packed_row_bytes,
                        kv_batch_page_offset,
                        // Expand the scales of the rows that landed while the writer handles its own half. The two
                        // RISCs write disjoint rows of the same scale broadcast tiles.
                        [&](uint32_t first, uint32_t end) __attribute__((always_inline)) {
                            sparse_sdpa::scatter_packed_scales<scale_blocks, fused_dequant>(
                                k_write_ptr, scale_write_ptr, first, end, packed_row_bytes, latent_row_bytes);
                        });
                } else {
                    sparse_sdpa::trid_ring_gather<
                        block_cyclic,
                        bc_chunk_local,
                        bc_sp,
                        bc_shard_stride_gap,
                        bc_slab_stride_gap,
                        sparse_sdpa::SCALED_K_TRID_RING>(
                        noc, kv, k_write_ptr, idx_ptr, slab_base, split, rows, packed_row_bytes, kv_batch_page_offset);
                    // Expand the scale rows from the reader's gathered half while the writer handles its
                    // own half. The two RISCs write disjoint rows of the same scale broadcast tiles.
                    sparse_sdpa::scatter_packed_scales<scale_blocks, fused_dequant>(
                        k_write_ptr, scale_write_ptr, split, rows, packed_row_bytes, latent_row_bytes);
                }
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
        // After the core's first token, compute still finishes the previous token and holds cb_q_rm (one Q block), so
        // between Q blocks gather this token's first group (solo) instead of waiting. It stays within the K FIFO (two
        // or more groups; compute frees the previous token's slabs without this Q) and is never the token's last group,
        // which the writer must see. Only with staged rows: a lone DRAM gather is slower than the split one.
        uint32_t prefetched = 0;
        auto prefetch_while_q_full = [&]() {
            if constexpr (scaled_kv && staging) {
                if (stage.rows > 0 && prefetched == 0 && c_lo + 1 < seg_hi &&
                    !q_cb.pages_reservable_at_back(tt::constants::TILE_HEIGHT)) {
                    gather_group(c_lo, 0, true);
                    prefetched = 1;
                }
            }
        };
        // Q: H head-rows -> cb_q_rm, one 32-head block at a time (compute tilizes each block as it lands, and
        // cb_q_rm holds one block). Q is [1,H,S,576] row-major: row (h,tok) = page h*S+tok. For the core's first Q,
        // which every core fetches at once and compute waits on, the writer reads rows [16, 32) of each block on its
        // NoC (a Q request through cb_kreq) while this reads rows [0, 16). Later tokens' Q is read here alone, ahead
        // of compute: the writer serves a request only after writing the previous token's output.
        const bool split_q = first_q;
        first_q = false;
        const uint32_t q_rows_here = split_q ? tt::constants::TILE_HEIGHT / 2 : tt::constants::TILE_HEIGHT;
        for (uint32_t h0 = pre ? H : 0; h0 < H; h0 += tt::constants::TILE_HEIGHT) {
            q_cb.reserve_back(tt::constants::TILE_HEIGHT);
            if (split_q) {
                send_gather_request(kreq_cb, {.kind = gather::Q, .base = h0, .dst_l1 = q_cb.get_write_ptr()});
            }
            issue_q_rows(tok, h0, q_rows_here);
            noc.async_read_barrier();
            if (split_q) {
                kack_cb.wait_front(1);
                kack_cb.pop_front(1);
            }
            q_cb.push_back(tt::constants::TILE_HEIGHT);
            if (!split_q && h0 + tt::constants::TILE_HEIGHT < H) {
                prefetch_while_q_full();
            }
        }
        for (uint32_t chunk = c_lo; chunk < seg_hi; ++chunk) {
            const uint32_t base = chunk * k_chunk;
            const uint32_t valid = (nv - base) < k_chunk ? (nv - base) : k_chunk;  // (0, k_chunk]

            if constexpr (scaled_kv) {
                // Stream gather_slabs 32-row compressed slabs per request: the group compute dequantizes at once
                // (DQ_SLAB_GROUP), so it waits for all of them anyway, and one request, one drain and one handshake
                // then serve the group. cb_k_rm owns the packed FIFO of two or more groups (the host's plan; a group
                // never wraps it); cb_k_rope_rm is a format-only BF16 view whose read pointer is derived by compute.
                constexpr uint32_t row_tiles = k_chunk / tt::constants::TILE_HEIGHT;
                for (uint32_t row_tile = chunk == c_lo ? prefetched * gather_slabs : 0; row_tile < row_tiles;
                     row_tile += gather_slabs) {
                    gather_group(chunk, row_tile, false);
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
                    sparse_sdpa::K_TRID_RING>(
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

            // Boundary mask: only the LAST active chunk can have sentinels. Its key tile that straddles
            // `valid` (tile valid/32) needs cols >= valid%32 set to -inf; the tiles after it are fully
            // masked (compute bcast-adds the persistent cb_neginf there). Build the single partial-boundary
            // tile here only when the boundary lands mid-tile; row 0 only (compute adds it row-broadcast).
            if (chunk == n_active - 1 && (valid % tt::constants::TILE_WIDTH) != 0) {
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
