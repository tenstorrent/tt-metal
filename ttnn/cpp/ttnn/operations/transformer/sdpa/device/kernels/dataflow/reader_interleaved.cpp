// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "dataflow_common.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/windowed_loop_geometry.hpp"

// Fetch a KV chunk into L1 for forwarding. No CB lifecycle — caller manages
// cb_reserve_back / cb_push_back. Single read barrier at end for lower latency.
template <uint32_t tile_bytes, bool transpose, typename ReaderType>
FORCE_INLINE void read_chunk_for_forwarding(
    const ReaderType& reader,
    const uint32_t cb_id,
    const uint32_t dst_addr,
    uint32_t start_tile_id,
    const uint32_t src_rows,
    const uint32_t src_cols,
    const uint32_t dst_rows,
    const uint32_t dst_cols,
    const uint32_t skip_src_cols = 0) {
    Noc noc;
    const uint32_t outer_ptr_stride = transpose ? tile_bytes : dst_cols * tile_bytes;
    const uint32_t inner_ptr_stride = transpose ? tile_bytes * dst_rows : tile_bytes;

    uint32_t tile_id = start_tile_id;
    for (uint32_t row = 0; row < src_rows; ++row) {
        uint32_t write_ptr = dst_addr + row * outer_ptr_stride;
        for (uint32_t col = 0; col < src_cols; ++col) {
            noc.async_read(reader, CoreLocalMem<uint32_t>(write_ptr), tile_bytes, {.page_id = tile_id++}, {});
            write_ptr += inner_ptr_stride;
        }
        tile_id += skip_src_cols;
    }
    for (uint32_t row = 0; row < dst_rows; ++row) {
        for (uint32_t col = 0; col < dst_cols; ++col) {
            if (row < src_rows && col < src_cols) {
                continue;
            }
            uint32_t tile_idx = transpose ? col * dst_rows + row : row * dst_cols + col;
            fill_zeros_async(noc, cb_id, tile_bytes, tile_idx * tile_bytes);
        }
    }
    // On WH/BH, async_write_zeros is implemented via noc_async_read from MEM_ZEROS_BASE,
    // so async_read_barrier() covers both real reads and zero-fills on the same path.
    // On Quasar, iDMA zero uses a separate completion path (iDMA ack) that needs its own barrier.
    noc.async_read_barrier();
#ifdef ARCH_QUASAR
    noc.write_zeros_l1_barrier();
#endif
}

// Causal chains: hand a landed K/V slot (or the per Q chunk {entry count, 0} header) to the writer, which forwards it.
FORCE_INLINE void post_kv_forward(CircularBuffer& cb_kv_fwd, uint32_t address, uint32_t bytes) {
    cb_kv_fwd.reserve_back(1);
    volatile tt_l1_ptr uint32_t* entry = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_kv_fwd.get_write_ptr());
    entry[0] = address;
    entry[1] = bytes;
    cb_kv_fwd.push_back(1);
}

void kernel_main() {
    Noc noc;

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t NKH = get_compile_time_arg_val(2);
    constexpr uint32_t NVH = get_compile_time_arg_val(3);
    constexpr uint32_t Skt = get_compile_time_arg_val(4);
    constexpr uint32_t valid_Sqt = get_compile_time_arg_val(5);
    constexpr uint32_t valid_Skt = get_compile_time_arg_val(6);
    constexpr uint32_t DHt = get_compile_time_arg_val(7);
    constexpr uint32_t vDHt = get_compile_time_arg_val(8);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(9);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(10);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(11);
    constexpr uint32_t k_num_chunks = get_compile_time_arg_val(12);
    constexpr uint32_t num_cores = get_compile_time_arg_val(13);
    constexpr uint32_t is_causal = get_compile_time_arg_val(14) == 1;
    constexpr uint32_t use_provided_mask = get_compile_time_arg_val(15) == 1;
#ifdef SDPA_KV_RESIDENT
    // One K chunk per Q chunk and no K/V chains (host): K and V are read once per head segment, compute keeps them.
    constexpr bool kv_resident = true;
#else
    constexpr bool kv_resident = false;
#endif
    constexpr uint32_t broadcast_provided_mask_batch = get_compile_time_arg_val(16) == 1;
    constexpr uint32_t broadcast_provided_mask_heads = get_compile_time_arg_val(17) == 1;
    constexpr uint32_t use_padded_mask = get_compile_time_arg_val(18) == 1;
    constexpr uint32_t is_chunked = get_compile_time_arg_val(19) == 1;
    constexpr uint32_t block_size_t = get_compile_time_arg_val(20);
    constexpr uint32_t page_table_stick_size = get_compile_time_arg_val(21);
    constexpr uint32_t use_attention_sink = get_compile_time_arg_val(22) == 1;
    constexpr uint32_t use_mla = get_compile_time_arg_val(23) == 1;
    constexpr uint32_t mla_kv_overlap = get_compile_time_arg_val(24) == 1;
    constexpr uint32_t qk_subblock_h = get_compile_time_arg_val(25);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(26);
    constexpr bool use_streaming_compute = get_compile_time_arg_val(27) == 1;

    // Semaphore IDs for KV chain forwarding (non-causal only, but always present in compile args)
    constexpr uint32_t sender_semaphore_id = get_compile_time_arg_val(28);
    constexpr uint32_t receiver_semaphore_id = get_compile_time_arg_val(29);
    constexpr uint32_t valid_semaphore_id = get_compile_time_arg_val(30);
    constexpr bool mcast_enabled = get_compile_time_arg_val(31) == 1;
    constexpr bool use_zigzag_balancing = get_compile_time_arg_val(32) == 1;
    // Windowed K-range narrowing: the reader computes each Q chunk's [k_lo, k_hi) from
    // cu_window_seqlens, streams only that range, and feeds it to compute over a ctrl CB.
    constexpr auto windowed_mode = static_cast<WindowedMode>(get_compile_time_arg_val(33));
    constexpr bool use_windowed_narrowing = is_windowed_mode(windowed_mode);
    // 2 and 3: causal prefix chains (K/V prefix from the previous core), forwarded by this reader (2) or writer (3).
    constexpr uint32_t kv_chain_mode = get_compile_time_arg_val(34);
    constexpr bool causal_chain = kv_chain_mode >= 2;
    constexpr bool writer_forwards = kv_chain_mode == 3;
    constexpr bool reader_forwards = !writer_forwards;
    // A unicast receiver posts its K / V write address with its ready signal and the sender writes there: the two
    // cores' CB write pointers need not agree (a receiver whose chain segment follows other Q chunks, or Q chunks
    // that skip masked blocks, has pushed a different number of chunks than its sender). Multicast writes one address
    // to every receiver; the program factory takes multicast only where every chain core starts its CBs with the chain.
    constexpr bool post_kv_address = causal_chain || !mcast_enabled;
    // Mask block map: one int32 row of block flags per Q chunk; blocks flagged 0 are not read at all.
    constexpr bool use_mask_block_map = get_compile_time_arg_val(35) == 1;
    // K/V CB depth in chunks, and the writer's count of finished forwards that guards slot reuse.
    constexpr uint32_t kv_slots = get_compile_time_arg_val(36);
    constexpr uint32_t fwd_done_semaphore_id = get_compile_time_arg_val(37);

    constexpr auto q_args = TensorAccessorArgs<38>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto page_table_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto attention_sink_args = TensorAccessorArgs<page_table_args.next_compile_time_args_offset()>();
    constexpr auto chunk_start_idx_args = TensorAccessorArgs<attention_sink_args.next_compile_time_args_offset()>();
    constexpr auto cu_window_args = TensorAccessorArgs<chunk_start_idx_args.next_compile_time_args_offset()>();
    constexpr auto q_offset_args = TensorAccessorArgs<cu_window_args.next_compile_time_args_offset()>();
    constexpr auto block_map_args = TensorAccessorArgs<q_offset_args.next_compile_time_args_offset()>();

    uint32_t argidx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t k_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t v_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t mask_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t page_table_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t attention_sink_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t chunk_start_idx_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t num_phases = get_arg_val<uint32_t>(argidx++);
    const uint32_t chunked_q_chunk_offset_phase_1 = get_arg_val<uint32_t>(argidx++);
    const uint32_t read_offset_phase_1 = get_arg_val<uint32_t>(argidx++);
    uint32_t chunked_q_chunk_offset_phase_2 = 0;
    uint32_t read_offset_phase_2 = 0;
    if (num_phases == 2) {
        chunked_q_chunk_offset_phase_2 = get_arg_val<uint32_t>(argidx++);
        read_offset_phase_2 = get_arg_val<uint32_t>(argidx++);
    }
    uint32_t chunked_q_chunk_offset_phase_1_local = chunked_q_chunk_offset_phase_1;
    uint32_t chunked_q_chunk_offset_phase_2_local = chunked_q_chunk_offset_phase_2;

    // Global Q scheduling runtime args (parsed after chain metadata so the host-side ordering
    // aligns for both causal and non-causal).
    uint32_t global_q_start = 0;
    uint32_t global_q_count = 0;

    // Parse chain metadata for KV forwarding (non-causal only)
    uint32_t is_chain_participant = 0;
    uint32_t is_injector = 0;
    uint32_t is_sink = 0;
    uint32_t chain_batch = 0;
    uint32_t chain_head = 0;
    uint32_t chain_heads_per_group = 1;
    uint32_t prev_physical_x = 0;
    uint32_t prev_physical_y = 0;
    uint32_t next_physical_x = 0;
    uint32_t next_physical_y = 0;
    uint32_t next_core_q_chunks = 0;
    uint32_t mcast_num_dests = 0;
    uint32_t mcast_sender_wait = 0;
    uint32_t prev_seg_global_start = 0;
    uint32_t prev_seg_count = 0;
    uint32_t next_seg_global_start = 0;

    // Initialize NOC/semaphore state for chain forwarding
    uint32_t sender_wait_count = 1;
    // The host's chain membership (a sparse block map can drop the chain below): K/V residency follows it, as the
    // compute kernel's kv_resident_from does.
    bool host_chain_participant = false;

    if constexpr (!is_causal || causal_chain) {
        is_chain_participant = get_arg_val<uint32_t>(argidx++);
        host_chain_participant = is_chain_participant != 0;
        is_injector = get_arg_val<uint32_t>(argidx++);
        is_sink = get_arg_val<uint32_t>(argidx++);
        chain_batch = get_arg_val<uint32_t>(argidx++);
        chain_head = get_arg_val<uint32_t>(argidx++);
        prev_physical_x = get_arg_val<uint32_t>(argidx++);
        prev_physical_y = get_arg_val<uint32_t>(argidx++);
        next_physical_x = get_arg_val<uint32_t>(argidx++);
        next_physical_y = get_arg_val<uint32_t>(argidx++);
        next_core_q_chunks = get_arg_val<uint32_t>(argidx++);
        mcast_num_dests = get_arg_val<uint32_t>(argidx++);
        mcast_sender_wait = get_arg_val<uint32_t>(argidx++);

        if (is_chain_participant) {
            Semaphore<>(valid_semaphore_id).set(VALID);

            if constexpr (mcast_enabled) {
                if (is_injector) {
                    sender_wait_count = mcast_sender_wait;
                }
            }
        }
    }

    // Global Q scheduling runtime args sit right after chain metadata.
    global_q_start = get_arg_val<uint32_t>(argidx++);
    global_q_count = get_arg_val<uint32_t>(argidx++);

    // Windowed K-range narrowing tail: the same four values the writer receives, so both kernels
    // resolve each Q chunk's global row range and windows identically (the writer self-computes the
    // range this reader feeds to compute — they must agree or the CB counts desync).
    uint32_t cu_window_seqlens_addr = 0;
    uint32_t cu_window_seqlens_eles = 0;
    uint32_t windowed_q_tok_offset = 0;
    uint32_t windowed_q_tok_offset_addr = 0;
    if constexpr (use_windowed_narrowing) {
        cu_window_seqlens_addr = get_arg_val<uint32_t>(argidx++);
        cu_window_seqlens_eles = get_arg_val<uint32_t>(argidx++);
        windowed_q_tok_offset = get_arg_val<uint32_t>(argidx++);
        windowed_q_tok_offset_addr = get_arg_val<uint32_t>(argidx++);
    } else if constexpr (use_mask_block_map || causal_chain) {
        argidx += 4;
    }
    // Feature tails, sent only when the feature is on (never both: chains need a plain K/V stream).
    uint32_t block_map_addr = 0;
    uint32_t block_map_stick_bytes = 0;
    if constexpr (use_mask_block_map) {
        block_map_addr = get_arg_val<uint32_t>(argidx++);
        block_map_stick_bytes = get_arg_val<uint32_t>(argidx++);
    }
    if constexpr (causal_chain) {
        prev_seg_global_start = get_arg_val<uint32_t>(argidx++);
        prev_seg_count = get_arg_val<uint32_t>(argidx++);
        next_seg_global_start = get_arg_val<uint32_t>(argidx++);
        chain_heads_per_group = get_arg_val<uint32_t>(argidx++);
    }

    // When chunked: only process K/V up to (chunk_start_idx + Q_chunk_length) tokens.
    // valid_Skt_bound = min(offset_tiles + valid_Sqt, valid_Skt); cap at valid_Skt for callers that pass
    // different valid_Sqt (e.g. ring_distributed uses full Q length in tiles).

    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;
    constexpr uint32_t v_chunk_tiles = Sk_chunk_t * vDHt;

    constexpr uint32_t cb_arg_offset = block_map_args.next_compile_time_args_offset();
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(cb_arg_offset + 0);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(cb_arg_offset + 1);
    constexpr uint32_t cb_v_in = get_compile_time_arg_val(cb_arg_offset + 2);
    constexpr uint32_t cb_mask_in = get_compile_time_arg_val(cb_arg_offset + 3);
    constexpr uint32_t cb_attention_sink = get_compile_time_arg_val(cb_arg_offset + 4);
    constexpr uint32_t cb_id_page_table = get_compile_time_arg_val(cb_arg_offset + 5);
    constexpr uint32_t cb_id_chunk_start_idx_compute = get_compile_time_arg_val(cb_arg_offset + 6);
    constexpr uint32_t cb_id_chunk_start_idx_writer = get_compile_time_arg_val(cb_arg_offset + 7);
    // Windowed narrowing CBs: the reader's own cu_window copy, and the {k_lo, k_hi} ctrl CB consumed
    // by compute. Valid fallback ids (q_in) when not windowed; only touched behind the constexpr flag.
    constexpr uint32_t cb_id_windowed_cu_reader = get_compile_time_arg_val(cb_arg_offset + 8);
    constexpr uint32_t cb_id_windowed_k_range = get_compile_time_arg_val(cb_arg_offset + 9);
    constexpr uint32_t cb_id_mask_block_map = get_compile_time_arg_val(cb_arg_offset + 10);
    // Causal chains: reader -> writer forward requests, {address, bytes} per entry.
    constexpr uint32_t cb_id_kv_fwd_ctrl = get_compile_time_arg_val(cb_arg_offset + 11);
    // Fused QKV input: Q, K and V are the heads side by side in one [B, 1, S, (NQH + 2 * NKH) * DH] tensor (what a
    // fused QKV projection writes), read in place: a head's tile row is DHt tiles, the next row fused_qkv_cols later.
    constexpr uint32_t fused_qkv_cols = get_compile_time_arg_val(cb_arg_offset + 12);
    constexpr bool fused_qkv = fused_qkv_cols != 0;

    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t mask_tile_bytes = use_provided_mask ? get_tile_size(cb_mask_in) : 0;
    constexpr uint32_t attention_sink_tile_bytes = use_attention_sink ? get_tile_size(cb_attention_sink) : 0;

    constexpr uint32_t q_heads_per_k = NQH / NKH;
    constexpr uint32_t q_heads_per_v = NQH / NVH;
    constexpr uint32_t q_num_subblocks = Sq_chunk_t / qk_subblock_h;
    constexpr bool use_q_subblock_push = (q_num_subblocks > 1);

    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<q_tile_bytes, num_cores>();

    const auto q_reader = TensorAccessor(q_args, q_addr);
    const auto k_reader = TensorAccessor(k_args, k_addr);
    const auto v_reader = TensorAccessor(v_args, v_addr);
    const auto mask_reader = TensorAccessor(mask_args, mask_addr);
    const auto attention_sink_reader = TensorAccessor(attention_sink_args, attention_sink_addr);
    const auto chunk_start_idx_reader = TensorAccessor(chunk_start_idx_args, chunk_start_idx_addr);

    constexpr uint32_t skip_src_cols = (use_mla && mla_kv_overlap) ? DHt - vDHt : 0;

    const auto q_tile_shape = TensorTileShape(B, NQH, valid_Sqt, DHt);
    const auto k_tile_shape = TensorTileShape(B, NKH, valid_Skt, DHt);
    const auto fused_tile_shape = TensorTileShape(B, 1, valid_Sqt, fused_qkv ? fused_qkv_cols : DHt);
    constexpr uint32_t qk_skip_src_cols = fused_qkv ? fused_qkv_cols - DHt : 0;
    constexpr uint32_t v_skip_src_cols = fused_qkv ? fused_qkv_cols - DHt : skip_src_cols;

    // If we have MLA:
    // - if k and v tensors are overlapped, we want to read from the k tensor, but just a portion of it, hence setting
    // the v tile shape dim to DHt (and skip accordingly based on skip_src_cols)
    // - if k and v tensors are not overlapped, we want to read from the v tensor, hence setting the v tile shape dim to
    // vDHt Otherwise head dim of k and v are same
    const auto v_tile_shape = TensorTileShape(B, NVH, valid_Skt, use_mla && !mla_kv_overlap ? vDHt : DHt);
    const auto attention_sink_tile_shape = TensorTileShape(B, NQH, 1, 1);

    volatile tt_l1_ptr uint32_t* page_table_ptr;

    CircularBuffer cb_k(cb_k_in);
    CircularBuffer cb_v(cb_v_in);
    CircularBuffer cb_mask(cb_mask_in);
    CircularBuffer cb_attn_sink(cb_attention_sink);
    CircularBuffer cb_page_table(cb_id_page_table);

    // A K/V chain over a masked head walks the union of the visible blocks of the head's Q chunks (a row with none
    // keeps its block 0, as below): every chain core walks the same K chunks in lock step, and each computes only
    // its own visible blocks. With unicast forwarding a core relays the chunks it does not need and drops them; with
    // multicast every chain core keeps every chunk of the union (one CB position across the chain), the masked
    // blocks going through the mask. Blocks no Q chunk of the head sees are neither read nor computed.
    constexpr uint32_t chain_union_words = (k_num_chunks + 31) / 32;
    [[maybe_unused]] uint32_t chain_union[chain_union_words] = {};
    [[maybe_unused]] bool chain_on_map = false;
    if constexpr (use_mask_block_map && !is_causal) {
        if (is_chain_participant) {
            chain_on_map = true;
            const uint32_t plane =
                (broadcast_provided_mask_batch ? 0 : chain_batch) * (broadcast_provided_mask_heads ? 1 : NQH) +
                (broadcast_provided_mask_heads ? 0 : chain_head);
            const uint32_t scratch = CircularBuffer(cb_id_mask_block_map).get_write_ptr();
            const auto map_reader = TensorAccessor(block_map_args, block_map_addr);
            volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
            for (uint32_t r = 0; r < q_num_chunks; ++r) {
                noc.async_read(
                    map_reader,
                    CoreLocalMem<uint32_t>(scratch),
                    block_map_stick_bytes,
                    {.page_id = plane * q_num_chunks + r},
                    {});
                noc.async_read_barrier();
                bool any = false;
                for (uint32_t k = 0; k < k_num_chunks; ++k) {
                    if (flags[k] != 0) {
                        chain_union[k >> 5] |= 1u << (k & 31);
                        any = true;
                    }
                }
                if (!any) {
                    chain_union[0] |= 1u;
                }
            }
        }
    }

    // A K/V slot is reused only after the writer counts its last queued forward on fwd_done (sequence 0 = none).
    CircularBuffer cb_kv_fwd(cb_id_kv_fwd_ctrl);
    uint32_t fwd_seq = 0;
    uint32_t k_slot = 0;
    uint32_t v_slot = 0;
    uint32_t k_slot_fwd_seq[kv_slots] = {};
    uint32_t v_slot_fwd_seq[kv_slots] = {};

    uint32_t chunked_q_chunk_offset = 0;
    if constexpr (is_chunked) {
        if (chunk_start_idx_addr != 0) {
            CircularBuffer cb_chunk_compute(cb_id_chunk_start_idx_compute);
            cb_chunk_compute.reserve_back(1);
            uint32_t chunk_start_write_ptr = cb_chunk_compute.get_write_ptr();
            noc.async_read(
                chunk_start_idx_reader, CoreLocalMem<uint32_t>(chunk_start_write_ptr), 4, {.page_id = 0}, {});
            noc.async_read_barrier();
            uint32_t chunk_start_idx = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_start_write_ptr);
            cb_chunk_compute.push_back(1);

            CircularBuffer cb_chunk_writer(cb_id_chunk_start_idx_writer);
            cb_chunk_writer.reserve_back(1);
            uint32_t chunk_start_write_ptr_2 = cb_chunk_writer.get_write_ptr();
            noc.async_read(
                chunk_start_idx_reader, CoreLocalMem<uint32_t>(chunk_start_write_ptr_2), 4, {.page_id = 0}, {});
            noc.async_read_barrier();
            cb_chunk_writer.push_back(1);

            const uint32_t q_chunk_size = Sq_chunk_t * tt::constants::TILE_HEIGHT;
            chunked_q_chunk_offset_phase_1_local = chunk_start_idx / q_chunk_size;
            if (num_phases == 2) {
                chunked_q_chunk_offset_phase_2_local = chunked_q_chunk_offset_phase_1_local;
            }
        }
    }

    // Windowed narrowing: load cu_window_seqlens once (the reader's own copy — the writer has its own
    // CB with its own producer contract), resolving the per-device Q-offset override first so the
    // 4-byte read can stage through the same landing spot before the full array overwrites it.
    volatile tt_l1_ptr uint32_t* windowed_cu_ptr = nullptr;
    if constexpr (use_windowed_narrowing) {
        CircularBuffer cb_cu_reader(cb_id_windowed_cu_reader);
        cb_cu_reader.reserve_back(1);
        const uint32_t cu_write_ptr = cb_cu_reader.get_write_ptr();
        if (windowed_q_tok_offset_addr != 0) {
            const auto q_offset_reader = TensorAccessor(q_offset_args, windowed_q_tok_offset_addr);
            noc.async_read(q_offset_reader, CoreLocalMem<uint32_t>(cu_write_ptr), 4, {.page_id = 0}, {});
            noc.async_read_barrier();
            windowed_q_tok_offset = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cu_write_ptr);
        }
        const auto cu_window_reader = TensorAccessor(cu_window_args, cu_window_seqlens_addr);
        constexpr uint32_t cu_tile_bytes = get_tile_size(cb_id_windowed_cu_reader);
        noc.async_read(cu_window_reader, CoreLocalMem<uint32_t>(cu_write_ptr), cu_tile_bytes, {.page_id = 0}, {});
        noc.async_read_barrier();
        windowed_cu_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cu_write_ptr);
    }

    uint32_t read_offset = 0;
    for (uint32_t phase = 0; phase < num_phases; ++phase) {
        if (phase == 0) {
            chunked_q_chunk_offset = chunked_q_chunk_offset_phase_1_local;
            read_offset = read_offset_phase_1;
        } else {
            chunked_q_chunk_offset = chunked_q_chunk_offset_phase_2_local;
            read_offset = read_offset_phase_2;
        }
        uint32_t valid_Skt_bound;
        if (chunk_start_idx_addr != 0) {
            // Flexible or ring: cap at valid_Skt so we never read past K/V extent.
            valid_Skt_bound = std::min(chunked_q_chunk_offset * Sq_chunk_t + valid_Sqt, valid_Skt);
        } else {
            // Scalar-offset factories already include the prefix in valid_Skt.
            // Adding it again can resolve page-table entries beyond the valid KV
            // extent instead of zero-filling the final partial K/V chunk.
            valid_Skt_bound = valid_Skt;
        }

        // Global Q scheduling: iterate over a linear range of B*NQH*q_num_chunks chunks.
        // - per_head_q_iter resets on (nb, nq) transition: chain forwarding's
        //   `q_iter < next_core_q_chunks` gate expects this (chains are non-causal only).
        // - is_chunked: page-table read on nb transition, single-entry CB rotated forward.
        // - use_attention_sink: pushed every iter, since compute pops Sq_chunk_t per
        //   sdpa_inner_loop call and under global_q each iter is exactly one call.
        uint32_t prev_nb = static_cast<uint32_t>(-1);
        uint32_t prev_nq = static_cast<uint32_t>(-1);
        uint32_t per_head_q_iter = 0;
        uint32_t segment_index = 0;
        uint32_t mask_batch_offset = 0;
        for (uint32_t global_q_iter = 0; global_q_iter < global_q_count; ++global_q_iter) {
            const auto decoded =
                decompose_global_q_index(global_q_start + global_q_iter, q_num_chunks, NQH, use_zigzag_balancing);
            if (decoded.nb != prev_nb) {
                if constexpr (!broadcast_provided_mask_batch) {
                    if constexpr (broadcast_provided_mask_heads) {
                        mask_batch_offset = decoded.nb * valid_Sqt * valid_Skt;
                    } else {
                        mask_batch_offset = decoded.nb * valid_Sqt * valid_Skt * NQH;
                    }
                }
                if constexpr (is_chunked) {
                    if (prev_nb != static_cast<uint32_t>(-1)) {
                        cb_page_table.pop_front(1);
                    }
                    cb_page_table.reserve_back(1);
                    page_table_ptr = read_page_table_for_batch(
                        noc, cb_id_page_table, decoded.nb, page_table_args, page_table_addr, page_table_stick_size);
                    cb_page_table.push_back(1);
                }
            }
            // K and V of this Q chunk are still in their CBs: compute kept the previous Q chunk's (same head). Not on
            // the core's chain segment (its first): the chain relays K/V for every Q chunk.
            const bool reuse_kv = kv_resident && global_q_iter > 0 && decoded.nb == prev_nb && decoded.nq == prev_nq &&
                                  !(host_chain_participant && decoded.nb == chain_batch && decoded.nq == chain_head);
            if (decoded.nb != prev_nb || decoded.nq != prev_nq) {
                per_head_q_iter = 0;
                if (prev_nq != static_cast<uint32_t>(-1)) {
                    ++segment_index;
                }
                prev_nb = decoded.nb;
                prev_nq = decoded.nq;
            }
            if constexpr (use_attention_sink) {
                constexpr uint32_t sink_tiles = use_streaming_compute ? 1 : Sq_chunk_t;
                cb_attn_sink.reserve_back(sink_tiles);
                uint32_t attention_sink_write_ptr = cb_attn_sink.get_write_ptr();
                const uint32_t sink_tile_id = attention_sink_tile_shape.id_of(0, decoded.nq, 0, 0);
                noc.async_read(
                    attention_sink_reader,
                    CoreLocalMem<uint32_t>(attention_sink_write_ptr),
                    attention_sink_tile_bytes,
                    {.page_id = sink_tile_id},
                    {});
                noc.async_read_barrier();
                if constexpr (!use_streaming_compute) {
                    fill_attention_sink_tiles<attention_sink_tile_bytes>(
                        cb_attention_sink, sink_tiles, attention_sink_write_ptr);
                }
                cb_attn_sink.push_back(sink_tiles);
            }

            const uint32_t nb = decoded.nb;
            const uint32_t nq = decoded.nq;
            uint32_t q_chunk = decoded.q_chunk;
            const uint32_t q_iter = per_head_q_iter;
            ++per_head_q_iter;

            // Compute needs at least one K chunk per Q chunk, so a fully masked row still runs chunk 0.
            uint32_t block_map_active = k_num_chunks;
            bool block_map_all_masked = false;
            volatile tt_l1_ptr uint32_t* block_map = nullptr;
            const bool use_row_map = use_mask_block_map;
            // On the chain head with a block map: the K chunks walked are the chain's union (above).
            [[maybe_unused]] const bool chain_walk =
                use_mask_block_map && chain_on_map && nb == chain_batch && nq == chain_head;
            [[maybe_unused]] const auto in_union = [&](uint32_t k) {
                return ((chain_union[k >> 5] >> (k & 31)) & 1u) != 0;
            };
            // Bit j: the provided mask is read and added on the j-th K chunk this Q chunk processes. Clear where the
            // block map marks the block fully visible (2): the streaming compute then skips the mask, the same
            // scores as adding its zeros. Chunks past the 32nd always take the mask. On a multicast K/V chain the
            // chunks of the chain's union this Q chunk does not see are processed through the mask too.
            uint32_t mask_bits = 0xFFFFFFFFu;
            if constexpr (use_mask_block_map) {
                constexpr bool skip_visible_masks = use_streaming_compute && use_provided_mask;
                if (use_row_map || skip_visible_masks) {
                    const uint32_t map_row =
                        ((broadcast_provided_mask_batch ? 0 : nb) * (broadcast_provided_mask_heads ? 1 : NQH) +
                         (broadcast_provided_mask_heads ? 0 : nq)) *
                            q_num_chunks +
                        q_chunk;
                    const uint32_t map_l1 = CircularBuffer(cb_id_mask_block_map).get_write_ptr();
                    noc.async_read(
                        TensorAccessor(block_map_args, block_map_addr),
                        CoreLocalMem<uint32_t>(map_l1),
                        block_map_stick_bytes,
                        {.page_id = map_row},
                        {});
                    noc.async_read_barrier();
                    block_map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_l1);
                }
                if (use_row_map) {
                    uint32_t own = 0;
                    for (uint32_t k = 0; k < k_num_chunks; ++k) {
                        own += block_map[k] != 0 ? 1 : 0;
                    }
                    block_map_all_masked = own == 0;
                    // The chunks compute processes: the visible ones (block 0 of a row with none); on a multicast
                    // chain every chunk of the chain's union.
                    block_map_active = 0;
                    for (uint32_t k = 0; k < k_num_chunks; ++k) {
                        const bool mine = block_map[k] != 0 || (block_map_all_masked && k == 0);
                        if (chain_walk ? (in_union(k) && (mine || mcast_enabled)) : mine) {
                            ++block_map_active;
                        }
                    }
                }
                if constexpr (skip_visible_masks) {
                    mask_bits = 0;
                    uint32_t j = 0;
                    for (uint32_t k = 0; k < k_num_chunks; ++k) {
                        const bool mine = block_map[k] != 0 || (block_map_all_masked && k == 0);
                        const bool processed = chain_walk ? (in_union(k) && (mine || mcast_enabled)) : mine;
                        if (!processed) {
                            continue;
                        }
                        if (j >= 32) {
                            break;
                        }
                        if (block_map[k] != 2) {
                            mask_bits |= 1u << j;
                        }
                        ++j;
                    }
                }
            }

            // Windowed narrowing: this Q chunk's K-chunk range. Pushed to compute over the ctrl CB
            // BEFORE any blocking CB reserve, so compute learns its bounds even while this reader is
            // parked on cb_k space. The writer self-computes the same range from the same tensor.
            uint32_t windowed_k_lo = 0;
            uint32_t windowed_k_hi = k_num_chunks;
            if constexpr (use_windowed_narrowing) {
                const auto range = windowed_k_chunk_range<windowed_mode>(
                    q_chunk,
                    Sq_chunk_t,
                    valid_Sqt,
                    windowed_q_tok_offset,
                    windowed_cu_ptr,
                    cu_window_seqlens_eles,
                    Sk_chunk_t,
                    k_num_chunks,
                    tt::constants::TILE_HEIGHT);
                windowed_k_lo = range.k_lo;
                windowed_k_hi = range.k_hi;
            }
            if constexpr (use_mask_block_map) {
                windowed_k_hi = block_map_active;
            }
            if constexpr (use_windowed_narrowing || use_mask_block_map) {
                CircularBuffer cb_k_range(cb_id_windowed_k_range);
                cb_k_range.reserve_back(1);
                volatile tt_l1_ptr uint32_t* k_range_ptr =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_k_range.get_write_ptr());
                k_range_ptr[0] = windowed_k_lo;
                k_range_ptr[1] = windowed_k_hi;
                k_range_ptr[2] = mask_bits;
                cb_k_range.push_back(1);
            }

            /*
            Determine how many rows of Q will be read. Both start and end rows are
            capped by valid_Sqt, since Sq padding is independent of Sk padding.
            */
            const uint32_t q_row_start_tile = std::min(q_chunk * Sq_chunk_t, valid_Sqt);
            const uint32_t q_row_end_tile = std::min(q_row_start_tile + Sq_chunk_t, valid_Sqt);
            const uint32_t q_row_tile_count = q_row_end_tile - q_row_start_tile;
            uint32_t q_read_tile_id = fused_qkv ? fused_tile_shape.id_of(nb, 0, q_row_start_tile, nq * DHt)
                                                : q_tile_shape.id_of(nb, nq, read_offset + q_row_start_tile, 0);

            // Q read is deferred into the K loop (k_chunk==0) for subblock interleaving.
            // When use_q_subblock_push is false, Q is read in full before the K loop (original behavior).
            if constexpr (!use_q_subblock_push) {
                read_chunk_with_padding<q_tile_bytes>(
                    q_reader,
                    cb_q_in,
                    q_read_tile_id,
                    q_row_tile_count,
                    DHt,
                    Sq_chunk_t,
                    DHt,
                    barrier_threshold,
                    false,
                    qk_skip_src_cols);
            }

            // (the Q chunk within this call's rows: the zigzag pairs' light / heavy half)
            const uint32_t q_chunk_local = q_chunk;
            q_chunk = chunked_q_chunk_offset + q_chunk;
            uint32_t q_low_idx = q_chunk * Sq_chunk_t;  // This is the sequence index of the first tile of this chunk
            uint32_t q_high_idx;
            if constexpr (is_causal) {
                // Clamp to total K-tile extent (Skt = k_num_chunks * Sk_chunk_t). Without
                // this, when Q-chunk extends past K (e.g., Sq_chunk_t > k_num_chunks*Sk_chunk_t),
                // the K-loop pushes more chunks than compute consumes → CB deadlock.
                const uint32_t q_high_unclamped = q_low_idx + Sq_chunk_t;
                q_high_idx = q_high_unclamped < Skt ? q_high_unclamped : Skt;
            } else {
                q_high_idx = Skt;
            }
            uint32_t k_loop_start = 0;
            if constexpr (use_streaming_compute && sliding_window_size > 0) {
                // Must match the compute kernel's K-loop bounds (see sliding_window_geometry.hpp).
                using window_geom =
                    SlidingWindowLoopGeometry<sliding_window_size, is_causal, tt::constants::TILE_HEIGHT>;
                constexpr uint32_t left_window_tiles = window_geom::left_window_tiles;
                constexpr uint32_t right_window_tiles = window_geom::right_window_tiles;
                if (q_low_idx > left_window_tiles) {
                    k_loop_start = (q_low_idx - left_window_tiles) / Sk_chunk_t;
                }
                if constexpr (!is_causal) {
                    const uint32_t window_high_unclamped = q_low_idx + Sq_chunk_t + right_window_tiles;
                    q_high_idx = window_high_unclamped < Skt ? window_high_unclamped : Skt;
                }
            }
            if constexpr (use_windowed_narrowing) {
                // Must match what this reader pushed to compute and what the writer self-computes.
                k_loop_start = windowed_k_lo;
                q_high_idx = windowed_k_hi * Sk_chunk_t;
            }

            const uint32_t k_head = nq / q_heads_per_k;
            const uint32_t v_head = nq / q_heads_per_v;

            // Chain forwarding conditions are loop-invariant — compute once
            bool chain_forward = false;
            bool chain_receive = false;
            // Causal chains: how many leading K/V chunks go to the next core and come from the previous one.
            uint32_t fwd_chunks = 0;
            uint32_t recv_chunks = 0;
            if constexpr (!is_causal) {
                chain_forward = is_chain_participant && !is_sink && (nb == chain_batch && nq == chain_head) &&
                                (q_iter < next_core_q_chunks);
                chain_receive = is_chain_participant && !is_injector && (nb == chain_batch && nq == chain_head);
            } else if constexpr (causal_chain) {
                // Chains are built from each core's first segment only; a later segment has no partner.
                const bool in_chain_head = is_chain_participant && (nb == chain_batch) &&
                                           (nq / chain_heads_per_group == chain_head) && segment_index == 0;
                // Heavy zigzag chunks need K/V prefixes that shrink along the chain; a hop carries what both need.
                // Chunked prefill: the prefixes start at the chunk's start (the run-time Q chunk offset); the heavy
                // half is this call's (its local Q chunks).
                const auto needed = [&](uint32_t qc) {
                    return (std::min((qc + 1) * Sq_chunk_t, Skt) + Sk_chunk_t - 1) / Sk_chunk_t;
                };
                // In a chunked prefill (Q chunks split one by one, the start a run-time value) every Q chunk takes
                // part: past the first chunk the light half's prefixes are about as long as the heavy half's.
                constexpr bool every_chunk = is_chunked;
                if (in_chain_head && !is_sink && q_iter < next_core_q_chunks) {
                    const uint32_t q_next = decompose_global_q_index(
                                                next_seg_global_start + q_iter, q_num_chunks, NQH, use_zigzag_balancing)
                                                .q_chunk;
                    if (every_chunk || q_next >= q_num_chunks / 2) {
                        fwd_chunks = std::min(needed(q_chunk), needed(chunked_q_chunk_offset + q_next));
                    }
                }
                if (in_chain_head && !is_injector && (every_chunk || q_chunk_local >= q_num_chunks / 2) &&
                    q_iter < prev_seg_count) {
                    const uint32_t q_prev = decompose_global_q_index(
                                                prev_seg_global_start + q_iter, q_num_chunks, NQH, use_zigzag_balancing)
                                                .q_chunk;
                    recv_chunks = std::min(needed(q_chunk), needed(chunked_q_chunk_offset + q_prev));
                }
            }

            if constexpr (writer_forwards) {
                if (is_chain_participant) {
                    // one K and one V entry follow per forwarded chunk
                    post_kv_forward(cb_kv_fwd, 2 * fwd_chunks, 0);
                }
            }

            // loop while k_low < q_high
            uint32_t processed_k = 0;  // index of this K chunk among the processed ones (the compute's iteration)
            bool q_pushed = false;     // Q goes in with the first K chunk this Q chunk walks
            for (uint32_t k_chunk = k_loop_start; (k_chunk * Sk_chunk_t) < q_high_idx; ++k_chunk) {
                // keep: compute processes this chunk (it is pushed); a chain core relays the others of the union.
                bool keep = true;
                if constexpr (use_mask_block_map) {
                    const bool mine = block_map[k_chunk] != 0 || (block_map_all_masked && k_chunk == 0);
                    if (chain_walk) {
                        if (!in_union(k_chunk)) {
                            continue;
                        }
                        keep = mine || mcast_enabled;
                    } else if (!mine) {
                        continue;
                    }
                }
                const bool read_mask_this_chunk = keep && (processed_k >= 32 || ((mask_bits >> processed_k) & 1u) != 0);
                if (keep) {
                    ++processed_k;
                }
                const bool should_forward = is_causal ? k_chunk < fwd_chunks : chain_forward;
                const bool should_receive = is_causal ? k_chunk < recv_chunks : chain_receive;
                if (!keep && !should_forward && !should_receive) {
                    continue;  // a chunk of the chain's union this core neither needs nor relays (past its partners)
                }
                const uint32_t kv_row_start_tile = std::min(k_chunk * Sk_chunk_t, valid_Skt_bound);
                const uint32_t kv_row_end_tile = std::min(kv_row_start_tile + Sk_chunk_t, valid_Skt_bound);
                const uint32_t kv_row_tile_count = kv_row_end_tile - kv_row_start_tile;
                const uint32_t k_start_tile_id =
                    fused_qkv ? fused_tile_shape.id_of(nb, 0, kv_row_start_tile, (NQH + k_head) * DHt)
                              : k_tile_shape.id_of(nb, k_head, kv_row_start_tile, 0);
                const uint32_t v_start_tile_id =
                    fused_qkv ? fused_tile_shape.id_of(nb, 0, kv_row_start_tile, (NQH + NKH + v_head) * DHt)
                              : v_tile_shape.id_of(nb, v_head, kv_row_start_tile, 0);

                if constexpr (writer_forwards) {
                    if (k_slot_fwd_seq[k_slot] != 0) {
                        Semaphore<>(fwd_done_semaphore_id).wait_min(k_slot_fwd_seq[k_slot]);
                    }
                }

                // K: either read locally (injector or not participant) or receive from previous core
                uint32_t cb_k_start_address = 0;

                if (should_receive) {
                    // Receive forwarded K chunk from previous core
                    cb_k.reserve_back(k_chunk_tiles);
                    cb_k_start_address = cb_k.get_write_ptr();
                    Semaphore<> receiver_sem(receiver_semaphore_id);
                    receiver_sem.set(INVALID);
                    Semaphore<>(sender_semaphore_id)
                        .up(noc, prev_physical_x, prev_physical_y, post_kv_address ? cb_k_start_address : 1u);
                    receiver_sem.wait(VALID);
                    if (keep) {
                        cb_k.push_back(k_chunk_tiles);
                    }
                } else if (reuse_kv) {
                    // K resident from the previous Q chunk
                } else {
                    // Read K chunk from DRAM
                    if constexpr (is_chunked) {
                        // Use page table to read K chunk (into the slot it is forwarded from, on a causal chain)
                        const uint32_t k_chunk_start_row_num = k_chunk * Sk_chunk_t;
                        if (should_forward) {
                            cb_k.reserve_back(k_chunk_tiles);
                            cb_k_start_address = cb_k.get_write_ptr();
                            read_paged_chunk_into<NKH, block_size_t, DHt>(
                                k_reader,
                                cb_k_in,
                                cb_k_start_address,
                                k_head,
                                k_chunk_start_row_num,
                                kv_row_tile_count,
                                DHt,
                                Sk_chunk_t,
                                DHt,
                                k_tile_bytes,
                                page_table_ptr,
                                true);
                        } else {
                            read_paged_chunk_with_padding<NKH, block_size_t, DHt>(
                                k_reader,
                                cb_k_in,
                                k_head,
                                k_chunk_start_row_num,
                                kv_row_tile_count,
                                DHt,
                                Sk_chunk_t,
                                DHt,
                                k_tile_bytes,
                                barrier_threshold,
                                page_table_ptr,
                                true  // transpose=true for K reads
                            );
                        }
                    } else {
                        if (should_forward) {
                            cb_k.reserve_back(k_chunk_tiles);
                            cb_k_start_address = cb_k.get_write_ptr();
                            read_chunk_for_forwarding<k_tile_bytes, true>(
                                k_reader,
                                cb_k_in,
                                cb_k_start_address,
                                k_start_tile_id,
                                kv_row_tile_count,
                                DHt,
                                Sk_chunk_t,
                                DHt,
                                qk_skip_src_cols);
                        } else {
                            read_chunk_with_padding<k_tile_bytes>(
                                k_reader,
                                cb_k_in,
                                k_start_tile_id,
                                kv_row_tile_count,
                                DHt,
                                Sk_chunk_t,
                                DHt,
                                barrier_threshold,
                                true,  // transpose=true for K reads
                                qk_skip_src_cols);
                        }
                    }
                }

                // Forward K chunk to next core(s): initiate async write (NOC write channel)
                // For mcast: send linked data + companion semaphore back-to-back.
                // The companion must be issued immediately after the linked write —
                // any NOC read barrier between them deadlocks (the read barrier
                // blocks while a linked write awaits its companion).
                if constexpr (writer_forwards) {
                    if (should_forward) {
                        post_kv_forward(cb_kv_fwd, cb_k_start_address, k_chunk_tiles * k_tile_bytes);
                        k_slot_fwd_seq[k_slot] = ++fwd_seq;
                        if (!should_receive && keep) {
                            cb_k.push_back(k_chunk_tiles);
                        }
                    } else {
                        k_slot_fwd_seq[k_slot] = 0;
                    }
                    k_slot = (k_slot + 1 == kv_slots) ? 0 : k_slot + 1;
                }
                uint32_t fwd_dst_k = cb_k_start_address;
                if (reader_forwards && should_forward) {
                    Semaphore<> sender_sem(sender_semaphore_id);
                    if constexpr (post_kv_address) {
                        // the receiver posts its slot address as the ready signal
                        sender_sem.wait_min(1);
                        fwd_dst_k = sender_sem.value();
                    } else {
                        sender_sem.wait(sender_wait_count);
                    }
                    sender_sem.set(0);
                    if constexpr (mcast_enabled) {
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(cb_k_start_address),
                            MulticastEndpoint{},
                            k_chunk_tiles * k_tile_bytes,
                            mcast_num_dests,
                            {},
                            {.noc_x_start = prev_physical_x,
                             .noc_y_start = prev_physical_y,
                             .noc_x_end = next_physical_x,
                             .noc_y_end = next_physical_y,
                             .addr = cb_k_start_address},
                            true /* linked: semaphore mcast follows */);
                        // Companion semaphore mcast: write the local valid_semaphore value into the
                        // remote receiver_semaphore slot (different L1 offset). Must be issued
                        // back-to-back after the linked data write — any noc.async_*_barrier()
                        // between them deadlocks the linked transaction.
                        Semaphore<>(valid_semaphore_id)
                            .relay_multicast(
                                noc,
                                Semaphore<>(receiver_semaphore_id),
                                prev_physical_x,
                                prev_physical_y,
                                next_physical_x,
                                next_physical_y,
                                mcast_num_dests,
                                /*linked=*/false);
                        noc.async_writes_flushed();
                        if (!should_receive && keep) {
                            cb_k.push_back(k_chunk_tiles);
                        }
                    } else {
                        noc.async_write(
                            CoreLocalMem<uint32_t>(cb_k_start_address),
                            UnicastEndpoint{},
                            k_chunk_tiles * k_tile_bytes,
                            {},
                            {.noc_x = next_physical_x, .noc_y = next_physical_y, .addr = fwd_dst_k});
                    }
                }

                // Mask read — safe after linked write pair is complete.
                // Stream the chunk one Q-tile-row (Sk_chunk_t tiles) at a time and push each row as
                // soon as it lands, so the compute kernel can start applying a q_subblock's rows
                // without waiting for the whole Sq_chunk_t x Sk_chunk_t block (matches the per-subblock
                // wait/pop in compute_streaming.hpp).
                if constexpr (use_provided_mask) {
                    if (read_mask_this_chunk) {
                        uint32_t mask_row_start = mask_batch_offset + q_chunk * Sq_chunk_t * valid_Skt;
                        if constexpr (!broadcast_provided_mask_heads) {
                            mask_row_start += nq * valid_Sqt * valid_Skt;
                        }

                        for (uint32_t row = 0; row < Sq_chunk_t; ++row) {
                            const uint32_t global_q_tile = q_chunk * Sq_chunk_t + row;
                            const bool q_valid = !use_padded_mask || (global_q_tile < valid_Sqt);
                            cb_mask.reserve_back(Sk_chunk_t);
                            uint32_t mask_write_ptr = cb_mask.get_write_ptr();
                            uint32_t barrier_count = 0;
                            for (uint32_t col = 0; col < Sk_chunk_t; ++col) {
                                const uint32_t global_k_tile = k_chunk * Sk_chunk_t + col;
                                const bool k_valid = !use_padded_mask || (global_k_tile < valid_Skt);
                                if (q_valid && k_valid) {
                                    noc.async_read(
                                        mask_reader,
                                        CoreLocalMem<uint32_t>(mask_write_ptr),
                                        mask_tile_bytes,
                                        {.page_id = mask_row_start + global_k_tile},
                                        {});
                                } else {
                                    // reserve_back reset the write ptr to this row, so index by col.
                                    fill_neginf_tile<mask_tile_bytes>(cb_mask_in, col);
                                }
                                mask_write_ptr += mask_tile_bytes;
                                if (++barrier_count == barrier_threshold) {
                                    noc.async_read_barrier();
                                    barrier_count = 0;
                                }
                            }
                            noc.async_read_barrier();
                            cb_mask.push_back(Sk_chunk_t);
                            if (q_valid) {
                                mask_row_start += valid_Skt;
                            }
                        }
                    }
                }

                // Complete K forward: flush write and signal receiver(s)
                // (mcast path already completed above — companion sent with linked write)
                if (reader_forwards && should_forward) {
                    if constexpr (!mcast_enabled) {
                        noc.async_writes_flushed();
                        if (!should_receive && keep) {
                            cb_k.push_back(k_chunk_tiles);
                        }
                        Semaphore<>(valid_semaphore_id)
                            .relay_unicast(noc, Semaphore<>(receiver_semaphore_id), next_physical_x, next_physical_y);
                    }
                }

                // Q subblock push: K is fully forwarded, now push Q one subblock at
                // a time. Compute waits for K first (waiting for K*N tiles in cb_k_in),
                // then waits for Q subblocks incrementally (accumulating waits on cb_q_in).
                // Each push unblocks the next QK subblock computation.
                // Placed after K forward complete so no outstanding NOC writes remain
                // (noc_async_read_barrier inside read_q_subblock deadlocks on BH
                // when NOC writes are in-flight).
                if constexpr (use_q_subblock_push) {
                    if (!q_pushed) {
                        q_pushed = true;
                        for (uint32_t q_sub = 0; q_sub < q_num_subblocks; ++q_sub) {
                            read_q_subblock<q_tile_bytes>(
                                q_reader,
                                cb_q_in,
                                q_read_tile_id,
                                q_sub * qk_subblock_h,
                                qk_subblock_h,
                                q_row_tile_count,
                                DHt,
                                DHt,
                                barrier_threshold,
                                qk_skip_src_cols);
                        }
                    }
                }

                if constexpr (writer_forwards) {
                    if (v_slot_fwd_seq[v_slot] != 0) {
                        Semaphore<>(fwd_done_semaphore_id).wait_min(v_slot_fwd_seq[v_slot]);
                    }
                }

                // V: either read locally (injector or not participant) or receive from previous core
                uint32_t cb_v_start_address = 0;

                if (should_receive) {
                    // Receive forwarded V chunk from previous core
                    cb_v.reserve_back(v_chunk_tiles);
                    cb_v_start_address = cb_v.get_write_ptr();
                    Semaphore<> receiver_sem(receiver_semaphore_id);
                    receiver_sem.set(INVALID);
                    Semaphore<>(sender_semaphore_id)
                        .up(noc, prev_physical_x, prev_physical_y, post_kv_address ? cb_v_start_address : 1u);
                    receiver_sem.wait(VALID);
                    if (keep) {
                        cb_v.push_back(v_chunk_tiles);
                    }
                } else if (reuse_kv) {
                    // V resident from the previous Q chunk
                } else {
                    // Read V chunk from DRAM
                    if constexpr (is_chunked) {
                        // Use page table to read V chunk (into the slot it is forwarded from, on a causal chain)
                        const uint32_t kv_chunk_start_row_num = k_chunk * Sk_chunk_t;
                        constexpr uint32_t head_dim = (use_mla && !mla_kv_overlap) ? vDHt : DHt;
                        if (should_forward) {
                            cb_v.reserve_back(v_chunk_tiles);
                            cb_v_start_address = cb_v.get_write_ptr();
                            read_paged_chunk_into<NVH, block_size_t, head_dim>(
                                v_reader,
                                cb_v_in,
                                cb_v_start_address,
                                v_head,
                                kv_chunk_start_row_num,
                                kv_row_tile_count,
                                vDHt,
                                Sk_chunk_t,
                                vDHt,
                                v_tile_bytes,
                                page_table_ptr,
                                false,
                                v_skip_src_cols);
                        } else {
                            read_paged_chunk_with_padding<NVH, block_size_t, head_dim>(
                                v_reader,
                                cb_v_in,
                                v_head,
                                kv_chunk_start_row_num,
                                kv_row_tile_count,
                                vDHt,
                                Sk_chunk_t,
                                vDHt,
                                v_tile_bytes,
                                barrier_threshold,
                                page_table_ptr,
                                false,
                                v_skip_src_cols);
                        }
                    } else {
                        if (should_forward) {
                            cb_v.reserve_back(v_chunk_tiles);
                            cb_v_start_address = cb_v.get_write_ptr();
                            read_chunk_for_forwarding<v_tile_bytes, false>(
                                v_reader,
                                cb_v_in,
                                cb_v_start_address,
                                v_start_tile_id,
                                kv_row_tile_count,
                                vDHt,
                                Sk_chunk_t,
                                vDHt,
                                v_skip_src_cols);
                        } else {
                            read_chunk_with_padding<v_tile_bytes>(
                                v_reader,
                                cb_v_in,
                                v_start_tile_id,
                                kv_row_tile_count,
                                vDHt,
                                Sk_chunk_t,
                                vDHt,
                                barrier_threshold,
                                false,
                                v_skip_src_cols);
                        }
                    }
                }

                // Forward V chunk to next core(s) before push_back — prevents compute from
                // popping the buffer while the mcast is still reading from it.
                if constexpr (writer_forwards) {
                    if (should_forward) {
                        post_kv_forward(cb_kv_fwd, cb_v_start_address, v_chunk_tiles * v_tile_bytes);
                        v_slot_fwd_seq[v_slot] = ++fwd_seq;
                        if (!should_receive && keep) {
                            cb_v.push_back(v_chunk_tiles);
                        }
                    } else {
                        v_slot_fwd_seq[v_slot] = 0;
                    }
                    v_slot = (v_slot + 1 == kv_slots) ? 0 : v_slot + 1;
                }
                uint32_t fwd_dst_v = cb_v_start_address;
                if (reader_forwards && should_forward) {
                    Semaphore<> sender_sem(sender_semaphore_id);
                    if constexpr (post_kv_address) {
                        // the receiver posts its slot address as the ready signal
                        sender_sem.wait_min(1);
                        fwd_dst_v = sender_sem.value();
                    } else {
                        sender_sem.wait(sender_wait_count);
                    }
                    sender_sem.set(0);
                    if constexpr (mcast_enabled) {
                        noc.async_write_multicast(
                            CoreLocalMem<uint32_t>(cb_v_start_address),
                            MulticastEndpoint{},
                            v_chunk_tiles * v_tile_bytes,
                            mcast_num_dests,
                            {},
                            {.noc_x_start = prev_physical_x,
                             .noc_y_start = prev_physical_y,
                             .noc_x_end = next_physical_x,
                             .noc_y_end = next_physical_y,
                             .addr = cb_v_start_address},
                            true /* linked: semaphore mcast follows */);
                        // Companion semaphore mcast — see K path above for rationale.
                        Semaphore<>(valid_semaphore_id)
                            .relay_multicast(
                                noc,
                                Semaphore<>(receiver_semaphore_id),
                                prev_physical_x,
                                prev_physical_y,
                                next_physical_x,
                                next_physical_y,
                                mcast_num_dests,
                                /*linked=*/false);
                    } else {
                        noc.async_write(
                            CoreLocalMem<uint32_t>(cb_v_start_address),
                            UnicastEndpoint{},
                            v_chunk_tiles * v_tile_bytes,
                            {},
                            {.noc_x = next_physical_x, .noc_y = next_physical_y, .addr = fwd_dst_v});
                    }
                    noc.async_writes_flushed();
                    if constexpr (!mcast_enabled) {
                        Semaphore<>(valid_semaphore_id)
                            .relay_unicast(noc, Semaphore<>(receiver_semaphore_id), next_physical_x, next_physical_y);
                    }
                    if (!should_receive && keep) {
                        cb_v.push_back(v_chunk_tiles);
                    }
                }
            }  // close k_chunk
        }  // close global_q_iter
        if constexpr (is_chunked) {
            if (prev_nb != static_cast<uint32_t>(-1)) {
                cb_page_table.pop_front(1);
            }
        }
    }  // close phase
    // Drain the NoC before returning: the K/V chain forwards end with non-posted writes and semaphore increments
    // (async_writes_flushed waits only for their requests to leave), whose responses would otherwise land after this
    // kernel returns and count against the next kernel on this NoC, whose barriers then never return (Qwen2.5-VL eager:
    // aten_mm's reader after SDPA, one core stuck at its end write barrier).
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
