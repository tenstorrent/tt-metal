// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa writer: per token, drain the untilized [H, V_DIM] row-major block from compute (Sqt*vDHt
// tile-sized pages, row-major bytes inside) and write each head-row to the ROW-MAJOR [1,H,S,V_DIM] output.
// Also builds the three persistent compute-input tiles once at startup (the reader is busier): the reduce
// identity scaler, the col-identity (row-sum finalize), and the all-(-inf) mask tile. Optional per-head
// attention sinks are gathered once here too, while the reader loads Q and indices. It also co-gathers each K slab
// and reads rows [16, 32) of each 32-head block of the core's first Q (requests from the reader through cb_kreq).
// Uses the object-based NoC + circular-buffer APIs.

#include <stdint.h>
#include "api/tile_constants.h"  // tt::constants::TILE_WIDTH
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp"  // generate_bcast_col_scalar
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "sparse_sdpa_gather.hpp"  // dual-NoC trid-ring gather helper (shared with the reader)
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

constexpr uint32_t one_bf16 = 0x3F80u;
constexpr uint16_t neg_inf_bf16 = 0xFF80u;

// Compile-time args (at file scope for the helpers below).
constexpr uint32_t H = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::H);
constexpr uint32_t S = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::S);
constexpr uint32_t vDHt = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::V_DHT);
// CB ids from the factory (the SparseCB enum is the single source).
constexpr uint32_t cb_out_rm = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_OUT_RM);
constexpr uint32_t cb_scale = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_SCALE);
constexpr uint32_t cb_col_identity = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_COL_IDENTITY);
constexpr uint32_t cb_neginf = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_NEGINF);
constexpr uint32_t out_elem_bytes =
    get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::OUT_ELEM_BYTES);  // output tensor dtype
constexpr bool block_cyclic = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BLOCK_CYCLIC) != 0;
constexpr uint32_t bc_chunk_local = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_CHUNK_LOCAL);
constexpr uint32_t bc_sp = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_SP);
constexpr uint32_t bc_shard_stride_gap = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_SHARD_STRIDE_GAP);
constexpr uint32_t bc_slab_stride_gap = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::BC_SLAB_STRIDE_GAP);
constexpr bool scaled_kv = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::SCALED_KV) != 0;
constexpr bool fused_dequant = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::FUSED_DEQUANT) != 0;
constexpr uint32_t k_dim = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::K_DIM);
constexpr uint32_t kv_elem_bytes = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::KV_ELEM_BYTES);
constexpr uint32_t cb_idx = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_IDX);
constexpr uint32_t cb_kreq = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_KREQ);
constexpr uint32_t cb_kack = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_KACK);
constexpr uint32_t packed_row_bytes = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::PACKED_ROW_BYTES);
constexpr bool use_attention_sink = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::USE_ATTENTION_SINK) != 0;
constexpr uint32_t cb_attention_sink = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_ATTENTION_SINK);
constexpr uint32_t cb_sink_scratch = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_SINK_SCRATCH);
constexpr bool split_k = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::SPLIT_K) != 0;
constexpr uint32_t cb_head_out = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_HEAD_OUT);
constexpr uint32_t cb_head_max = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_HEAD_MAX);
constexpr uint32_t cb_head_sum = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_HEAD_SUM);
constexpr uint32_t cb_head_ready = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_HEAD_READY);
constexpr uint32_t cb_head_ack = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_HEAD_ACK);
constexpr uint32_t cb_recv_out = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_RECV_OUT);
constexpr uint32_t cb_recv_max = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_RECV_MAX);
constexpr uint32_t cb_recv_sum = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_RECV_SUM);
constexpr uint32_t cb_merge_ctrl = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_MERGE_CTRL);
constexpr bool staging = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_PAGES) > 0;
constexpr uint32_t stage_num_cores = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_NUM_CORES);
constexpr uint32_t cb_stage = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_STAGE);
constexpr uint32_t stage_num_banks = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_NUM_BANKS);
constexpr sparse_sdpa::kv_stage::Alignment stage_align{
    get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_L1_ALIGNMENT),
    get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_DRAM_ALIGNMENT)};
constexpr uint32_t stage_block_shift = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::STAGE_BLOCK_SHIFT);
constexpr uint32_t cb_zero_row = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_ZERO_ROW);
// K tilize helpers (sparse_sdpa::k_helper).
namespace helper = sparse_sdpa::k_helper;
constexpr bool k_helpers = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::K_HELPERS) != 0;
constexpr uint32_t cb_k_in = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::CB_K_IN);
constexpr uint32_t k_in_chunk_tiles = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::K_IN_CHUNK_TILES);
constexpr uint32_t sem_k_free = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::SEM_K_FREE);
constexpr uint32_t sem_k_filled = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::SEM_K_FILLED);
constexpr uint32_t v_split = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::V_SPLIT);
constexpr uint32_t qk_skip_tiles = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::QK_SKIP_TILES);
static_assert(
    stage_align.l1 % NOC_L1_WRITE_ALIGNMENT_BYTES == 0 && stage_align.dram % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
constexpr auto out_args = TensorAccessorArgs<sparse_sdpa::writer_ct_arg::END, sparse_sdpa::writer_common_arg::END>();
// kv carries a RUNTIME tensor shape (T dim in common runtime args), so its accessor spans both arg streams.
constexpr auto kv_args =
    TensorAccessorArgs<out_args.next_compile_time_args_offset(), out_args.next_common_runtime_args_offset()>();
constexpr auto sink_args =
    TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
constexpr auto q_args =
    TensorAccessorArgs<sink_args.next_compile_time_args_offset(), sink_args.next_common_runtime_args_offset()>();
constexpr uint32_t stage_xy_arg = q_args.next_common_runtime_args_offset();  // staging cores' NoC coordinates

constexpr uint32_t stage_run = sparse_sdpa::kv_stage::run_rows(block_cyclic, bc_chunk_local, stage_num_banks);
using Stage = sparse_sdpa::KvStage<stage_num_cores, packed_row_bytes, stage_num_banks, stage_run, stage_block_shift>;

// KV staging (kv_stage): copy the odd runs of core 0's staged blocks (see the reader). The reader waits for LIVE before
// it hands this writer any gather. Once per op, so built for size (cold): the kernel config buffer holds every kernel's
// text.
template <typename Kv>
__attribute__((cold, noinline)) void stage_kv(Stage& stage, const Kv& kv, uint32_t kv_page_offset) {
    namespace ks = sparse_sdpa::kv_stage;
    const uint32_t core = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::STAGE_CORE_INDEX);
    const uint32_t meta = experimental::CB(cb_stage).get_write_ptr();
    const auto* list =
        reinterpret_cast<const volatile tt_l1_ptr ks::BlockId*>(meta + ks::list_offset(stage_num_cores, stage_align));
    stage.slots = meta + ks::meta_bytes(stage_num_cores, stage_align);
    constexpr auto stage_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("stage_mcast_ct_offset"),
        get_named_compile_time_arg_val("stage_mcast_rt_offset")>();
    const uint32_t staged = stage_mcast.observe_signal() - 1;
    if (staged > 0) {
        sparse_sdpa::stage_copy_runs<block_cyclic, bc_chunk_local, bc_sp, bc_shard_stride_gap, bc_slab_stride_gap>(
            stage, kv, kv_page_offset, list, staged, core, 1);
        // The staged gathers (after LIVE) read other cores' copies; this setup overlaps the copy reads.
        Stage::init_coords(reinterpret_cast<const ks::Xy*>(get_common_arg_addr(stage_xy_arg)));
        Stage::build_table(
            list, staged, get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::KV_ROWS) >> stage_block_shift);
        noc_async_read_barrier();
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ks::WRITER_SEMAPHORE_ID)), 1);
    }
    stage.rows = staged << stage_block_shift;
}

// A helper core's writer: gathers its half of each K chunk and forwards the tilized chunks into the attending cores'
// cb_k_in slots of the same address. One partner gets the whole chunk; with a V split (one key tile per chunk) each
// gets its V tiles and the QK tiles.
template <typename Kv>
void forward_k_chunks(
    Noc& noc, const Kv& kv, volatile tt_l1_ptr uint32_t* idx_ptr, uint32_t tok_count, uint32_t kv_page_offset) {
    namespace gather = sparse_sdpa::gather_request;
    experimental::CB kreq_cb(cb_kreq), kack_cb(cb_kack);
    const uint32_t partners = get_arg_val<uint32_t>(helper::writer_arg::PARTNERS);
    // the second helper of a pair signals its partner on the partner's second filled semaphore
    const uint32_t filled_id =
        get_arg_val<uint32_t>(helper::writer_arg::PAIR_INDEX) != 0 ? sem_k_free + helper::MAX_PARTNERS : sem_k_filled;
    uint64_t partner[helper::MAX_PARTNERS] = {};  // NoC address 0 of each
    for (uint32_t p = 0; p < partners; ++p) {
        const uint32_t xy = p == 0 ? helper::writer_arg::PARTNER_X : helper::writer_arg::MORE_PARTNERS_XY + 2 * (p - 1);
        partner[p] = get_noc_addr(get_arg_val<uint32_t>(xy), get_arg_val<uint32_t>(xy + 1), 0);
    }
    // one free semaphore per partner: a partner running ahead cannot release a slot another has not read
    const auto wait_free = [&](uint32_t count) {
        for (uint32_t p = 0; p < partners; ++p) {
            sparse_sdpa::wait_sem_at_least(get_semaphore(sem_k_free + p), count);
        }
    };
    const auto signal_filled = [&]() {
        for (uint32_t p = 0; p < partners; ++p) {
            sparse_sdpa::inc_remote_sem(partner[p], filled_id);
        }
    };
    // this RISC's half of a chunk's K gather, then its ack
    const auto gather_half = [&]() {
        kreq_cb.wait_front(1);
        const auto* request = reinterpret_cast<volatile tt_l1_ptr gather::Message*>(kreq_cb.get_read_ptr());
        const gather::Kind kind = request->kind;
        const uint32_t base = request->base;
        const uint32_t dst_l1 = request->dst_l1;
        const uint32_t split = request->split;
        kreq_cb.pop_front(1);
        if (kind != gather::EMPTY_HEAD) {
            sparse_sdpa::trid_ring_gather<
                block_cyclic,
                bc_chunk_local,
                bc_sp,
                bc_shard_stride_gap,
                bc_slab_stride_gap,
                sparse_sdpa::tuning::K_TRID_RING>(
                noc, kv, dst_l1, idx_ptr, base, 0, split, k_dim * kv_elem_bytes, kv_page_offset);
            kack_cb.reserve_back(1);
            kack_cb.push_back(1);
        }
        return kind;
    };
    uint32_t forwarded = 0;
#ifdef SPARSE_SDPA_HELPER_PULL
    uint32_t popped = 0;
    // The partners read the chunk from its slot: signal it, and release the previous chunk once all of them have read
    // it (the K buffer holds PULL_K_SLOTS chunks, so the next tilize and gather go on meanwhile).
    const auto release_chunk = [&]() {
        wait_free(++popped);
        cb_pop_front(cb_k_in, k_in_chunk_tiles);
    };
    const auto forward_chunk = [&]() {
        ++forwarded;
        cb_wait_front(cb_k_in, (forwarded - popped) * k_in_chunk_tiles);
        signal_filled();
        if (forwarded - popped > 1) {
            release_chunk();
        }
    };
#else
    const uint32_t tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_local_tiles = vDHt / v_split;
    const auto forward_chunk = [&]() {
        cb_wait_front(cb_k_in, k_in_chunk_tiles);
        wait_free(++forwarded);
        const uint32_t tiles_l1 = get_read_ptr(cb_k_in);
        if (partners == 1) {
            noc_async_write(tiles_l1, partner[0] | tiles_l1, k_in_chunk_tiles * tile_bytes);
        } else {
            const uint32_t qk_l1 = tiles_l1 + qk_skip_tiles * tile_bytes;
            for (uint32_t p = 0; p < partners; ++p) {
                const uint32_t v_l1 = tiles_l1 + p * v_local_tiles * tile_bytes;
                noc_async_write(v_l1, partner[p] | v_l1, v_local_tiles * tile_bytes);
                noc_async_write(qk_l1, partner[p] | qk_l1, (k_in_chunk_tiles - qk_skip_tiles) * tile_bytes);
            }
        }
        noc_async_write_barrier();
        signal_filled();
        cb_pop_front(cb_k_in, k_in_chunk_tiles);
    };
#endif
    for (uint32_t t = 0; t < tok_count; ++t) {
        // gather one chunk ahead of the forward so the next chunk's rows arrive while this one is tilized
        gather::Kind kind = gather_half();
        while (kind == gather::K) {
            kind = gather_half();
            forward_chunk();
        }
        if (kind == gather::LAST_K) {
            forward_chunk();
        }
    }
#ifdef SPARSE_SDPA_HELPER_PULL
    while (popped < forwarded) {
        release_chunk();
    }
#endif
    noc_async_atomic_barrier();
}

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::OUTPUT_ADDRESS);
    const uint32_t tok_start = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_START);
    const uint32_t tok_count = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TOK_COUNT);
    const uint32_t head_c0 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::HEAD_C0);
    const uint32_t tail_c1 = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::TAIL_C1);
    const uint32_t prev_noc_x = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::PREV_NOC_X);
    const uint32_t prev_noc_y = get_arg_val<uint32_t>(sparse_sdpa::split_rt_arg::PREV_NOC_Y);
    const uint32_t kv_addr =
        get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::KV_ADDRESS);  // dual-NoC K-half gather
    // Indexed KV cache: page offset (cache_batch_idx * T) selecting the cache's batch slot; 0 if not indexed.
    const uint32_t kv_batch_page_offset =
        get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::KV_BATCH_PAGE_OFFSET);

    constexpr uint32_t sqt = H / tt::constants::TILE_HEIGHT;
    constexpr uint32_t row_bytes = vDHt * tt::constants::TILE_WIDTH * out_elem_bytes;  // V_DIM bytes per head-row

    Noc noc;
    experimental::CB out_cb(cb_out_rm);
    const auto out = TensorAccessor(out_args, out_addr);
    // Dual-NoC K gather: the writer co-gathers half of each K chunk on ITS NoC into the shared cb_k_rm L1
    // (the reader owns the reserve/push; we fill rows [0,half) at the same write ptr). This spreads the
    // K response-data load over both NoC links. Indices live in the reader's shared cb_idx
    // scratch; the kv accessor + row size mirror the reader.
    constexpr uint32_t k_row_bytes = k_dim * kv_elem_bytes;
    constexpr uint32_t latent_row_bytes = vDHt * tt::constants::TILE_WIDTH;
    const auto kv = TensorAccessor(kv_args, kv_addr);
    // Q: rows [16, 32) of each 32-head block, on this NoC, into the block the reader reserved.
    constexpr uint32_t q_elem_bytes = get_compile_time_arg_val(sparse_sdpa::writer_ct_arg::Q_ELEM_BYTES);
    constexpr uint32_t q_row_bytes = k_dim * q_elem_bytes;
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::Q_ADDRESS));
    experimental::CB idx_cb(cb_idx), kreq_cb(cb_kreq), kack_cb(cb_kack);
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_cb.get_write_ptr());

    // --- persistent compute-input tiles (built once; the reader is busier with the K gather) ---
    // Reduce identity scaler (value 1.0; the softmax scale is applied in compute's exp).
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_scale,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        /*reduce_factor=*/1>();

    // Col-identity (column 0 = 1.0): compute matmul-reduces the partial row-sum against it to finalize the
    // within-tile reduction in normalize_row_streaming. With the fused dequant, V (the K latent) arrives scaled by
    // 2^FUSED_DEQUANT_EXP_OFFSET; the identity holds the same power of two so out/sum is unchanged.
    constexpr uint32_t identity_bf16 = fused_dequant ? (127u + sparse_sdpa::FUSED_DEQUANT_EXP_OFFSET) << 7 : one_bf16;
    generate_bcast_col_scalar(CircularBuffer(cb_col_identity), (identity_bf16 << 16) | identity_bf16);

    // All-(-inf) tile (row 0; compute bcast-adds it to fully-masked key tiles). Only row 0 matters for the
    // row-broadcast add: the left and right half-rows live in face 0 and face 1 respectively.
    {
        experimental::CB neginf_cb(cb_neginf);
        neginf_cb.reserve_back(1);
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(neginf_cb.get_write_ptr());
        for (uint32_t c = 0; c < tt::constants::FACE_WIDTH; ++c) {
            p[c] = neg_inf_bf16;
            p[tt::constants::FACE_HW + c] = neg_inf_bf16;
        }
        neginf_cb.push_back(1);
    }

    if constexpr (use_attention_sink) {
        if (tok_count > 0) {
            const auto sink = TensorAccessor(
                sink_args, get_common_arg_val<uint32_t>(sparse_sdpa::writer_common_arg::ATTENTION_SINK_ADDRESS));
            experimental::CB sink_cb(cb_attention_sink), scratch(cb_sink_scratch);
            constexpr uint32_t sink_bytes = H * sizeof(uint16_t);
            constexpr uint32_t tile_bytes = tt::constants::TILE_HW * sizeof(uint16_t);
            constexpr uint32_t faces_per_row = tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH;
            static_assert(H % tt::constants::TILE_HEIGHT == 0);
            static_assert(sink_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);
            constexpr uint32_t sink_tiles = H / tt::constants::TILE_HEIGHT;
            sink_cb.reserve_back(sink_tiles);
            scratch.reserve_back(1);
            noc.async_write_zeros(sink_cb, sink_tiles * tile_bytes);
            // [1,1,1,H] BF16 stores all heads in one row. Read once, then pack the scalars
            // into the first column of the compute tiles (one head per row).
            noc.async_read(sink, scratch, sink_bytes, {.page_id = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            noc.write_zeros_l1_barrier();
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sink_cb.get_write_ptr());
            auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch.get_write_ptr());
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t row = h % tt::constants::TILE_HEIGHT;
                const uint32_t offset = (h / tt::constants::TILE_HEIGHT) * tt::constants::TILE_HW +
                                        (row / tt::constants::FACE_HEIGHT) * faces_per_row * tt::constants::FACE_HW +
                                        (row % tt::constants::FACE_HEIGHT) * tt::constants::FACE_WIDTH;
                dst[offset] = src[h];
            }
            sink_cb.push_back(sink_tiles);  // reused by every token on this core
        }
    }

    // split-K: the neighbour (core i+1) NoC-writes its HEAD state straight into our cb_recv_* bases, which are the
    // same L1 addresses on every core (identical CB layout); capture them before any local FIFO movement. Our own
    // HEAD state is sent from the bases of compute's cb_head_* buffers, which hold exactly one block each.
    experimental::CB recv_out_cb(cb_recv_out), recv_max_cb(cb_recv_max), recv_sum_cb(cb_recv_sum);
    experimental::CB head_out_cb(cb_head_out), head_max_cb(cb_head_max), head_sum_cb(cb_head_sum);
    experimental::CB head_ready_cb(cb_head_ready), head_ack_cb(cb_head_ack);
    experimental::CB merge_ctrl_cb(cb_merge_ctrl);
    constexpr uint32_t state_tile_bytes = tt::constants::TILE_HW * sizeof(uint16_t);  // bf16 flash state
    uint32_t recv_out_l1 = 0, recv_max_l1 = 0, recv_sum_l1 = 0;
    uint32_t head_out_l1 = 0, head_max_l1 = 0, head_sum_l1 = 0;
    if constexpr (split_k) {
        recv_out_l1 = recv_out_cb.get_write_ptr();
        recv_max_l1 = recv_max_cb.get_write_ptr();
        recv_sum_l1 = recv_sum_cb.get_write_ptr();
        head_out_l1 = head_out_cb.get_read_ptr();
        head_max_l1 = head_max_cb.get_read_ptr();
        head_sum_l1 = head_sum_cb.get_read_ptr();
    }
    if constexpr (fused_dequant) {
        sparse_sdpa::Pow2ScaleTable::init();
    }
    Stage stage;
    if constexpr (staging) {
        stage_kv(stage, kv, kv_batch_page_offset);
    }

    bool fed = false;
    uint32_t out_col_bytes = 0;  // a V-split core writes its share of each output row at its column offset
    if constexpr (k_helpers) {
        const uint32_t role = get_arg_val<uint32_t>(helper::writer_arg::ROLE);
        if (role == helper::HELPER) {
            forward_k_chunks(noc, kv, idx_ptr, tok_count, kv_batch_page_offset);
            return;
        }
        fed = role == helper::FED;
        out_col_bytes =
            get_arg_val<uint32_t>(helper::writer_arg::V_OFFSET) * tt::constants::TILE_WIDTH * out_elem_bytes;
    }
    constexpr uint32_t out_row_bytes = row_bytes / v_split;
    constexpr uint32_t out_block_tiles = vDHt / v_split;

    const uint32_t head_segs = head_c0 != 0 ? 1u : 0u;
    const uint32_t n_segs = head_segs + tok_count + (tail_c1 != 0 ? 1u : 0u);
    for (uint32_t seg = 0; seg < n_segs; ++seg) {
        const bool is_head = seg < head_segs;
        const uint32_t f = seg - head_segs;
        const uint32_t tok = is_head ? tok_start - 1 : tok_start + f;
        const bool is_tail = !is_head && f >= tok_count;
        // Serve the first Q fetch, then each K group through the final group of this segment.
        // Gather rows [0,split) on the writer's NoC into the reader-reserved destination, then ack. A fed core's reader
        // sends no requests.
        namespace gather = sparse_sdpa::gather_request;
        gather::Kind kind = fed ? gather::LAST_K : gather::K;
        while (kind != gather::LAST_K) {
            kreq_cb.wait_front(1);
            const auto* request = reinterpret_cast<volatile tt_l1_ptr gather::Message*>(kreq_cb.get_read_ptr());
            kind = request->kind;
            if (kind == gather::EMPTY_HEAD) {
                kreq_cb.pop_front(1);
                break;  // Empty HEAD signals its neighbor without gathering or acknowledging.
            }
            const uint32_t base = request->base;
            const uint32_t dst_l1 = request->dst_l1;
            const uint32_t split = request->split;
            const uint32_t scale_dst_l1 = scaled_kv ? request->scale_dst_l1 : 0;
            kreq_cb.pop_front(1);
            if (kind == gather::Q) {
                const UnicastEndpoint local_l1;
                for (uint32_t r = tt::constants::TILE_HEIGHT / 2; r < tt::constants::TILE_HEIGHT; ++r) {
                    noc.async_read(
                        q,
                        local_l1,
                        q_row_bytes,
                        {.page_id = (base + r) * S + tok},
                        {.addr = dst_l1 + r * q_row_bytes});
                }
                noc.async_read_barrier();
            } else if constexpr (scaled_kv) {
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
                    noc, kv, stage, dst_l1, idx_ptr, base, 0, split, kv_batch_page_offset, scale_dst_l1);
            } else {
                sparse_sdpa::trid_ring_gather<
                    block_cyclic,
                    bc_chunk_local,
                    bc_sp,
                    bc_shard_stride_gap,
                    bc_slab_stride_gap,
                    sparse_sdpa::tuning::K_TRID_RING>(
                    noc, kv, dst_l1, idx_ptr, base, 0, split, k_row_bytes, kv_batch_page_offset);
            }
            kack_cb.reserve_back(1);
            kack_cb.push_back(1);
        }
        if constexpr (split_k) {
            if (is_head) {
                // Ship this HEAD's unnormalized state to core i-1 (which owns the token's first chunks).
                const uint32_t sem_l1 = get_semaphore(0);
                const uint64_t prev_sem = get_noc_addr(prev_noc_x, prev_noc_y, sem_l1);
                if (kind == gather::EMPTY_HEAD) {
                    noc_semaphore_inc(prev_sem, sparse_sdpa::SPLIT_PARTIAL_EMPTY);
                } else {
                    head_ready_cb.wait_front(1);
                    noc_async_write(
                        head_out_l1, get_noc_addr(prev_noc_x, prev_noc_y, recv_out_l1), sqt * vDHt * state_tile_bytes);
                    noc_async_write(
                        head_max_l1, get_noc_addr(prev_noc_x, prev_noc_y, recv_max_l1), sqt * state_tile_bytes);
                    noc_async_write(
                        head_sum_l1, get_noc_addr(prev_noc_x, prev_noc_y, recv_sum_l1), sqt * state_tile_bytes);
                    noc_async_write_barrier();
                    noc_semaphore_inc(prev_sem, sparse_sdpa::SPLIT_PARTIAL_VALID);
                    head_ready_cb.pop_front(1);
                    head_ack_cb.reserve_back(1);
                    head_ack_cb.push_back(1);
                }
                noc_async_atomic_barrier();
                continue;  // core i-1 writes this token's output
            }
            if (is_tail) {
                // Wait for core i+1's HEAD state (it ran first on that core, so this rarely blocks).
                volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait_min(sem, 1);
                const uint32_t v = *sem;
                noc_semaphore_set(sem, 0);
                merge_ctrl_cb.reserve_back(1);
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(merge_ctrl_cb.get_write_ptr())[0] = v;
                merge_ctrl_cb.push_back(1);
                if (v == sparse_sdpa::SPLIT_PARTIAL_VALID) {
                    recv_out_cb.reserve_back(sqt * vDHt);
                    recv_out_cb.push_back(sqt * vDHt);
                    recv_max_cb.reserve_back(sqt);
                    recv_max_cb.push_back(sqt);
                    recv_sum_cb.reserve_back(sqt);
                    recv_sum_cb.push_back(sqt);
                }
            }
        }
        // Compute untilizes [H, V_DIM] one 32-head block at a time, and cb_out_rm holds one block.
        for (uint32_t h0 = 0; h0 < H; h0 += tt::constants::TILE_HEIGHT) {
            out_cb.wait_front(out_block_tiles);
            for (uint32_t r = 0; r < tt::constants::TILE_HEIGHT; ++r) {
                // row r of the block (head h0 + r) at CB read-ptr byte offset r*out_row_bytes; DRAM page = h*S + tok.
                noc.async_write(
                    out_cb,
                    out,
                    out_row_bytes,
                    {.offset_bytes = r * out_row_bytes},
                    {.page_id = (h0 + r) * S + tok, .offset_bytes = out_col_bytes});
            }
            noc.async_write_barrier();
            out_cb.pop_front(out_block_tiles);
        }
    }

    const uint32_t pad_start = get_arg_val<uint32_t>(helper::writer_arg::PAD_START);
    const uint32_t pad_count = get_arg_val<uint32_t>(helper::writer_arg::PAD_COUNT);
    if (pad_count > 0) {
        // Tokens past valid_tokens: zero rows for every head, from one zeroed DRAM-aligned row.
        experimental::CB zero_cb(cb_zero_row);
        zero_cb.reserve_back(1);
        constexpr uint32_t alignment = sparse_sdpa::ZERO_ROW_ALIGNMENT;
        const uint32_t slack = (alignment - zero_cb.get_write_ptr() % alignment) % alignment;
        noc.async_write_zeros(zero_cb, row_bytes, {.offset_bytes = slack});
        noc.write_zeros_l1_barrier();
        for (uint32_t tok = pad_start; tok < pad_start + pad_count; ++tok) {
            for (uint32_t h = 0; h < H; ++h) {
                noc.async_write(zero_cb, out, row_bytes, {.offset_bytes = slack}, {.page_id = h * S + tok});
            }
        }
        noc.async_write_barrier();
    }
}
