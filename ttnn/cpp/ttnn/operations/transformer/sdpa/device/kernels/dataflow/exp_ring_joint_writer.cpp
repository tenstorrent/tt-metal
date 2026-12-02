// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "dataflow_common.hpp"
#include "metadata_scalar_read_metal2.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_derived_slots.hpp"
#include "exp_fused_op_indexer.hpp"

namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;

#ifdef USE_MUX
#include "api/dataflow/global_semaphore.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
using namespace tt::tt_fabric::linear::experimental;

// The number of packet slots of the fabric mux channel that `token` points to, or 1 when the kernel binds no mux.
template <typename Token>
constexpr uint8_t fabric_mux_num_buffers_per_channel_or_one(const Token* token) {
    return token != nullptr ? token->num_buffers_per_channel() : 1;
}
#endif

struct QChunkInfo {
    bool is_joint_q;
    Slice out_slice;
    uint32_t end_seq_tile;
};

// Compute the output slice and sequence tile limit for one Q chunk.
// is_joint_q distinguishes local-sequence Q chunks from joint-context Q chunks,
// which write to different output tensors and have different causal extents.
//
// @param q_chunk             Q chunk index within [0, num_q_chunks) (local then joint)
// @param nb                  Batch index
// @param nq                  Head index
// @param ring_id             Device ID that owns the current ring iteration's KV shard
// @param num_local_q_chunks  Number of Q chunks from the local sequence (joint starts after)
// @param Sq_chunk_t          Q chunk size in tiles
// @param DHt                 Head dimension in tiles
// @param Lt                  Joint (cross-attention context) sequence length in tiles
// @param local_padded_Nt     Per-device padded local sequence length in tiles
inline QChunkInfo get_q_chunk_info(
    const uint32_t q_chunk,
    const uint32_t nb,
    const uint32_t nq,
    const uint32_t ring_id,
    const uint32_t num_local_q_chunks,
    const uint32_t Sq_chunk_t,
    const uint32_t DHt,
    const uint32_t Lt,
    const uint32_t local_padded_Nt) {
    QChunkInfo info;
    info.is_joint_q = q_chunk >= num_local_q_chunks;
    if (info.is_joint_q) {
        const uint32_t joint_out_row_start_tile = (q_chunk - num_local_q_chunks) * Sq_chunk_t;
        info.out_slice = Slice(nb, nq, joint_out_row_start_tile, joint_out_row_start_tile + Sq_chunk_t, 0, DHt);
        info.end_seq_tile = Lt;
    } else {
        const uint32_t out_row_start_tile = q_chunk * Sq_chunk_t;
        info.out_slice = Slice(nb, nq, out_row_start_tile, out_row_start_tile + Sq_chunk_t, 0, DHt);
        info.end_seq_tile = local_padded_Nt * (ring_id + 1);
    }
    return info;
}

void kernel_main() {
    Noc noc;

    constexpr uint32_t B = get_arg(args::B);
    constexpr uint32_t NH = get_arg(args::NH);
    constexpr uint32_t DHt = get_arg(args::DHt);
    constexpr uint32_t Sq_chunk_t = get_arg(args::Sq_chunk_t);
    constexpr uint32_t Sk_chunk_t = get_arg(args::Sk_chunk_t);
    constexpr uint32_t local_padded_Nt = get_arg(args::local_padded_Nt);
    constexpr uint32_t logical_n_ct = get_arg(args::logical_n_ct);
    constexpr uint32_t logical_nt_ct = get_arg(args::logical_nt_ct);
    constexpr uint32_t Lt = get_arg(args::Lt);
    constexpr uint32_t L = get_arg(args::L);
    constexpr uint32_t num_local_q_chunks = get_arg(args::num_local_q_chunks);
    constexpr uint32_t num_local_k_chunks = get_arg(args::num_local_k_chunks);
    constexpr uint32_t num_joint_k_chunks = get_arg(args::num_joint_k_chunks);
    constexpr uint32_t num_q_chunks = get_arg(args::num_q_chunks);
    constexpr uint32_t identity_scalar_packed = get_arg(args::identity_scalar_packed);
    constexpr uint32_t scale_val = get_arg(args::scale_val);
    constexpr uint32_t ring_size = get_arg(args::ring_size_ct);
    constexpr uint32_t global_n_partial_col = get_arg(args::global_n_partial_col);
    constexpr uint32_t joint_l_partial_col = get_arg(args::joint_l_partial_col);
    constexpr uint32_t out_subblock_h = get_arg(args::out_subblock_h);
    // Trace-safe logical_n: when set, logical_n_ct above is only the worst-case placeholder.
    // The host also defines HAS_LOGICAL_N_TENSOR then, and binds the logical_n tensor.
    constexpr bool has_logical_n_tensor = get_arg(args::has_logical_n_tensor) == 1;

#ifdef USE_MUX
    // The number of packet slots of this writer's fabric MUX channel.
    constexpr uint8_t fabric_mux_num_buffers_per_channel =
        fabric_mux_num_buffers_per_channel_or_one(fabric_mux::v1::get_token_if_present<"mux">());

    // All-gather CT args
    constexpr uint32_t ag_packet_size_in_pages = get_arg(args::ag_packet_size_in_pages);
    constexpr uint32_t ag_page_size = get_arg(args::ag_page_size);
#endif

    // Head-serial passes: this core owns flat Q chunks q_base + p * q_stride for p in [0, q_count).
    const uint32_t q_base = get_arg(args::q_base);
    const uint32_t q_stride = get_arg(args::q_stride);
    const uint32_t q_count = get_arg(args::q_count);
    // One Q chunk per pass, and at most kMaxPasses passes (see the program factory).
    ASSERT(q_count <= 3);

    // Fused-op synchronization: ring size, this device's ring index, and its direction.
    const uint32_t ring_size_rt = get_arg(args::ring_size);
    const uint32_t ring_index = get_arg(args::ring_index);
    const uint32_t direction = get_arg(args::direction);
    RingSDPAOpIndexer fused_op_indexer = RingSDPAOpIndexer(ring_size_rt, ring_index, direction);

#ifdef USE_MUX
    // The fabric MUX channel of this core. The split-head dedup follower rows connect to no MUX.
    const auto* mux_token = fabric_mux::v1::get_token_if_present<"mux">();
    const bool mux_connection_valid = mux_token != nullptr;

    // Connection object at outer scope (lifetime spans the ring loop and teardown).
    tt::tt_fabric::WorkerToFabricMuxSender<fabric_mux_num_buffers_per_channel> mux_conn;
    if (mux_connection_valid) {
        // Waits for the mux to be ready to accept connections.
        mux_conn =
            tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux_num_buffers_per_channel>(*mux_token);
        tt::tt_fabric::fabric_client_connect(mux_conn);
    }

    // ---- MUX writer setup: parsed by all MUX writers with valid connections ----
    // Rotated packet headers: reusing one header forces a NoC flush per packet (the header's L1
    // must not be rewritten while its send is in flight). Rotating a small pool amortizes that to
    // one flush per kNumFwdHdrs packets — the flush was the dominant serial cost per forwarded
    // chunk. Pool budget: NUM_PACKET_HEADERS/2 = 12 headers per RISC; 8 + 2 + 1 = 11 used.
    constexpr uint32_t kNumScatterHdrs = 8;
    constexpr uint32_t kNumUnicastHdrs = 2;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* pkt_scatter_hdrs[kNumScatterHdrs] = {nullptr};
    volatile tt_l1_ptr PACKET_HEADER_TYPE* pkt_unicast_hdrs[kNumUnicastHdrs] = {nullptr};
    volatile tt_l1_ptr PACKET_HEADER_TYPE* pkt_hdr_sem_inc = nullptr;
    // Per-type sends since the last flush: a header may be rewritten only once every send of it
    // has been flushed, so each type flushes when its whole pool has been used since the last
    // flush. A flush clears everything, so both counters reset together.
    uint32_t scatter_since_flush = 0;
    uint32_t unicast_since_flush = 0;
    uint32_t scatter_hdr_idx = 0;
    uint32_t unicast_hdr_idx = 0;
    uint32_t ag_output_Wt = 0, ag_output_Ht = 0;
    uint32_t injector_noc_x = 0, injector_noc_y = 0;
    uint32_t num_muxes_in_direction = 1, my_mux_index = 0;
    // Split-head forwarding dedup: when set, this row is the follower of a pair sharing one head —
    // the leader row's clients send byte-identical packets, so this client skips all fabric data
    // and semincs (it still drains c_14/c_15 to keep the reader's CB pacing unchanged).
    bool dedup_skip_forward = false;

    if (mux_connection_valid) {
        const uint32_t out_ready_sem_addr = GlobalSemaphore(global_sem::out_ready).address();
        injector_noc_x = get_arg(args::injector_noc_x);
        injector_noc_y = get_arg(args::injector_noc_y);
        num_muxes_in_direction = get_arg(args::num_muxes_in_direction);
        my_mux_index = get_arg(args::my_mux_index);
        ag_output_Wt = get_arg(args::ag_output_Wt);
        ag_output_Ht = get_arg(args::ag_output_Ht);
        dedup_skip_forward = get_arg(args::dedup_skip_forward) == 1;

        for (uint32_t h = 0; h < kNumScatterHdrs; ++h) {
            pkt_scatter_hdrs[h] = PacketHeaderPool::allocate_header();
        }
        for (uint32_t h = 0; h < kNumUnicastHdrs; ++h) {
            pkt_unicast_hdrs[h] = PacketHeaderPool::allocate_header();
        }
        pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();

        // Pre-configure scatter write headers with max packet size; per-call with_state
        // overrides DstAddrs, ChunkSizes, and PayloadSize for the actual tile count.
        constexpr uint32_t scatter_init_count = ag_packet_size_in_pages >= 2 ? ag_packet_size_in_pages : 2;
        uint64_t dummy_addrs[4] = {0, 0, 0, 0};
        uint16_t scatter_chunk_sizes[3] = {
            static_cast<uint16_t>(ag_page_size),
            static_cast<uint16_t>(ag_page_size),
            static_cast<uint16_t>(ag_page_size)};
        for (uint32_t h = 0; h < kNumScatterHdrs; ++h) {
            fabric_unicast_noc_scatter_write_set_state<
                UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
                pkt_scatter_hdrs[h],
                1,
                NocUnicastScatterCommandHeader(dummy_addrs, scatter_chunk_sizes, scatter_init_count),
                ag_page_size * ag_packet_size_in_pages);
        }

        // Pre-configure unicast write headers: payload size is constant
        for (uint32_t h = 0; h < kNumUnicastHdrs; ++h) {
            fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
                pkt_unicast_hdrs[h], 1, nullptr, ag_page_size);
        }

        // Pre-configure atomic inc header for signaling the injector core on the next device
        // safe_get_noc_addr() cannot be migrated to Device 2.0 because it creates a cross-chip semaphore address,
        // while the current Device 2.0 Semaphore class only supports same-chip operations.
        const uint64_t injector_out_ready_sem_noc_addr =
            safe_get_noc_addr(injector_noc_x, injector_noc_y, out_ready_sem_addr, 0);
        fabric_unicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            pkt_hdr_sem_inc, 1, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{injector_out_ready_sem_noc_addr, 1});

        for (uint32_t h = 0; h < kNumScatterHdrs; ++h) {
            fabric_set_unicast_route<false>(pkt_scatter_hdrs[h], 1);
        }
        for (uint32_t h = 0; h < kNumUnicastHdrs; ++h) {
            fabric_set_unicast_route<false>(pkt_unicast_hdrs[h], 1);
        }
        fabric_set_unicast_route<false>(pkt_hdr_sem_inc, 1);
    }

    const auto gathered_k_writer = TensorAccessor(tensor::gathered_k);
    const auto gathered_v_writer = TensorAccessor(tensor::gathered_v);
#endif

    constexpr uint32_t cb_out = dfb::out;
#ifdef NEEDS_LIGHTWEIGHT_MASK
    constexpr uint32_t cb_mask_in = dfb::mask_in;
#endif
    constexpr uint32_t tile_bytes = get_tile_size(dfb::out);

    // The reader's K and V chunks (same L1 as compute's K and V buffers); only the fabric writer drains them.
    DataflowBuffer cb_k_w(dfb::k_writer_in);
    DataflowBuffer cb_v_w(dfb::v_writer_in);
    const auto out_writer = TensorAccessor(tensor::output);
    const auto joint_out_writer = TensorAccessor(tensor::joint_output);

    const auto output_tile_logical = TensorTileShape(B, NH, local_padded_Nt, DHt);
    const auto joint_tile_logical = TensorTileShape(B, NH, Lt, DHt);

    const auto out_generator = PaddedAddrGenerator(out_writer, output_tile_logical);
    const auto joint_out_generator = PaddedAddrGenerator(joint_out_writer, joint_tile_logical);

    constexpr uint32_t cb_identity_scale_in = dfb::identity_scale_in;

    DataflowBuffer cb_scale(dfb::scale_in);
    DataflowBuffer cb_col_identity_obj(dfb::col_identity);
    generate_bcast_unary_scalar(cb_scale, scale_val);
    generate_bcast_col_scalar(cb_col_identity_obj, identity_scalar_packed);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();

    // Read the live length ONCE, before the ring loop. This kernel is a protocol participant, not just a
    // mask producer: the MUX forwarding loop below skips chunks on the same predicate as the reader and
    // sends one per-link atomic_inc per forwarded chunk, which is exactly what the reader's injector gate
    // counts. Reader and writer must therefore derive identical values from the same tensor.
    uint32_t logical_n = logical_n_ct;
    uint32_t logical_nt = logical_nt_ct;
    [[maybe_unused]] uint32_t global_n_partial_col_live = global_n_partial_col;
#ifdef HAS_LOGICAL_N_TENSOR
    {
        // Borrow cb_mask_in's L1 as read scratch: this runs before the mask tiles are generated into it.
        // (A logical_n tensor always makes the host allocate the mask.)
        const auto logical_n_reader = TensorAccessor(tensor::logical_n);
        logical_n = trace_metadata::read_metadata_scalar_u32(
            noc, logical_n_reader, DataflowBuffer(dfb::mask_in).get_write_ptr());
        ASSERT(logical_n >= 1);
        logical_nt = ring_joint::tiles_for(logical_n);
        global_n_partial_col_live = ring_joint::tile_partial_col(logical_n);
    }
#endif

    // Lightweight mask: generate all mask tiles once into single CB before the ring loop.
    // Only needed when any K/joint dimension has padding that doesn't fill a chunk.
    constexpr bool local_n_has_padding = local_padded_Nt % Sk_chunk_t != 0;
    constexpr bool global_n_has_padding =
        has_logical_n_tensor || (logical_n_ct % (Sk_chunk_t * tt::constants::TILE_HEIGHT) != 0);
    constexpr bool joint_has_padding = L > 0 && L % (Sk_chunk_t * tt::constants::TILE_HEIGHT) != 0;
    constexpr bool needs_lightweight_mask = local_n_has_padding || global_n_has_padding || joint_has_padding;
    // partial_tile_present keeps tile presence in lock-step with the factory's CB sizing and compute's tile
    // indices. A present tile needs a non-zero template column (fall back to 1) so
    // generate_lightweight_mask_tiles allocates the slot; the stamped live column may still be 0, which
    // compute ignores.
    constexpr uint32_t global_n_partial_col_layout =
        ring_joint::partial_tile_present(global_n_partial_col, has_logical_n_tensor)
            ? (global_n_partial_col > 0 ? global_n_partial_col : 1u)
            : 0u;
#ifdef NEEDS_LIGHTWEIGHT_MASK
    static_assert(needs_lightweight_mask, "the host and the kernel disagree on the lightweight mask");
    generate_lightweight_mask_tiles<global_n_partial_col_layout, joint_l_partial_col, cb_mask_in>(
        noc, global_n_partial_col_live, joint_l_partial_col);
#else
    static_assert(!needs_lightweight_mask, "the host and the kernel disagree on the lightweight mask");
#endif

    const uint32_t last_active_ring_iter =
        find_last_active_ring_iter(fused_op_indexer.seq, local_padded_Nt, logical_nt, L);

    for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
        uint32_t ring_id = fused_op_indexer.get_next_ring_id_and_sync();

        const bool do_joint_kv = ring_id == ring_size - 1;
        const uint32_t num_kv_chunks = do_joint_kv ? num_local_k_chunks + num_joint_k_chunks : num_local_k_chunks;

        const uint32_t ring_iter_kv_start_tile = ring_id * local_padded_Nt;
        const bool ring_iter_processes_KV_chunks = ring_iter_kv_start_tile < logical_nt;
        const bool ring_iter_does_work = ring_iter_processes_KV_chunks || (do_joint_kv && L != 0);
        if (!ring_iter_does_work) {
            continue;
        }

        {
            // Accumulators persist in L1 (single Q-chunk per core).
            // Write final normalized output on last ring iteration.
            const bool is_last_ring_iter = (ring_iter == last_active_ring_iter);

            // Serial passes, same order as the reader and compute: pass p handles head
            // (p * rows + my_row). Both the AG forwarding below and the output drain are already
            // parameterized per chunk, so they are correct per pass with no addressing change.
            for (uint32_t pass = 0; pass < q_count; ++pass) {
                const uint32_t global_q_chunk = q_base + pass * q_stride;
                const uint32_t nb = global_q_chunk / (NH * num_q_chunks);
                const uint32_t nq = (global_q_chunk % (NH * num_q_chunks)) / num_q_chunks;
                const uint32_t q_chunk = global_q_chunk % num_q_chunks;

                const auto qi = get_q_chunk_info(
                    q_chunk, nb, nq, ring_id, num_local_q_chunks, Sq_chunk_t, DHt, Lt, local_padded_Nt);

#ifdef USE_MUX
                uint32_t KV_chunks_processed_in_iter = 0;
                constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;
                constexpr uint32_t v_chunk_tiles = Sk_chunk_t * DHt;
                if (mux_connection_valid) {
                    const uint32_t rows_per_mux = (Sk_chunk_t + num_muxes_in_direction - 1) / num_muxes_in_direction;
                    const uint32_t my_row_start = my_mux_index * rows_per_mux;
                    const uint32_t my_row_end = std::min(my_row_start + rows_per_mux, (uint32_t)Sk_chunk_t);

                    for (uint32_t k_chunk = 0; k_chunk < num_kv_chunks; ++k_chunk) {
                        const bool kv_chunk_is_joint = k_chunk >= num_local_k_chunks;
                        const uint32_t kv_global_start_tile = local_padded_Nt * ring_id + k_chunk * Sk_chunk_t;
                        const bool kv_chunk_is_beyond_logical_n =
                            !kv_chunk_is_joint && (kv_global_start_tile >= logical_nt);

                        if (kv_chunk_is_beyond_logical_n) {
                            continue;
                        }
                        KV_chunks_processed_in_iter++;

                        const uint32_t gathered_kv_start_tile = ring_iter_kv_start_tile + k_chunk * Sk_chunk_t;
                        const Slice kv_slice(
                            nb, nq, gathered_kv_start_tile, gathered_kv_start_tile + Sk_chunk_t, 0, DHt);
                        const uint32_t end_seq_tile = std::min(logical_nt, local_padded_Nt * (ring_id + 1));

                        const uint32_t bh_offset = (nb * NH + nq) * ag_output_Wt * ag_output_Ht;

                        // Wait for reader to fill K, forward this writer's row slice over fabric.
                        // Positional gate, not last-active: a shard must complete all ring_size-1 hops even
                        // when this device's last ACTIVE iteration is earlier (trailing pad shards);
                        // gating on last-active starves downstream.
                        cb_k_w.wait_front(k_chunk_tiles);
                        if (!dedup_skip_forward && ring_iter != ring_size - 1) {
                            if (!kv_chunk_is_joint) {
                                const uint32_t base_k_read_ptr = cb_k_w.get_read_ptr();
                                for (uint32_t col = 0; col < DHt; ++col) {
                                    for (uint32_t row = my_row_start; row < my_row_end;
                                         row += ag_packet_size_in_pages) {
                                        uint32_t tiles_in_batch = 0;
                                        uint64_t k_noc_addrs[4] = {0, 0, 0, 0};
                                        for (uint32_t i = 0; i < ag_packet_size_in_pages && row + i < my_row_end; i++) {
                                            if (kv_slice.d2_start + row + i >= end_seq_tile) {
                                                break;
                                            }
                                            const uint32_t dest_id =
                                                bh_offset + (kv_global_start_tile + row + i) * ag_output_Wt + col;
                                            k_noc_addrs[tiles_in_batch] =
                                                tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                                                    gathered_k_writer, dest_id, 0);
                                            tiles_in_batch++;
                                        }
                                        if (tiles_in_batch == 0) {
                                            break;
                                        }
                                        const uint32_t src_l1_addr =
                                            base_k_read_ptr + (row + col * Sk_chunk_t) * ag_page_size;
                                        if (tiles_in_batch == ag_packet_size_in_pages) {
                                            uint16_t k_cs[3] = {
                                                static_cast<uint16_t>(ag_page_size),
                                                static_cast<uint16_t>(ag_page_size),
                                                static_cast<uint16_t>(ag_page_size)};
                                            if (scatter_since_flush >= kNumScatterHdrs) {
                                                noc.async_writes_flushed();
                                                scatter_since_flush = 0;
                                                unicast_since_flush = 0;
                                            }
                                            fabric_unicast_noc_scatter_write_with_state<
                                                UnicastScatterWriteUpdateMask::DstAddrs |
                                                UnicastScatterWriteUpdateMask::ChunkSizes |
                                                UnicastScatterWriteUpdateMask::PayloadSize>(
                                                &mux_conn,
                                                pkt_scatter_hdrs[scatter_hdr_idx],
                                                src_l1_addr,
                                                NocUnicastScatterCommandHeader(k_noc_addrs, k_cs, tiles_in_batch),
                                                ag_page_size * tiles_in_batch);
                                            scatter_hdr_idx = (scatter_hdr_idx + 1) % kNumScatterHdrs;
                                            scatter_since_flush++;
                                        } else {
                                            // Partial batch: fall back to per-tile unicast writes to avoid
                                            // variable chunk_count scatter writes which cause non-determinism.
                                            for (uint32_t i = 0; i < tiles_in_batch; i++) {
                                                if (unicast_since_flush >= kNumUnicastHdrs) {
                                                    noc.async_writes_flushed();
                                                    scatter_since_flush = 0;
                                                    unicast_since_flush = 0;
                                                }
                                                fabric_unicast_noc_unicast_write_with_state<
                                                    UnicastWriteUpdateMask::DstAddr>(
                                                    &mux_conn,
                                                    pkt_unicast_hdrs[unicast_hdr_idx],
                                                    src_l1_addr + i * ag_page_size,
                                                    NocUnicastCommandHeader{k_noc_addrs[i]});
                                                unicast_hdr_idx = (unicast_hdr_idx + 1) % kNumUnicastHdrs;
                                                unicast_since_flush++;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Flush before pop: the payload sends read straight out of the CB pages.
                        noc.async_writes_flushed();
                        scatter_since_flush = 0;
                        unicast_since_flush = 0;
                        cb_k_w.pop_front(k_chunk_tiles);

                        // Wait for reader to fill V, forward this writer's row slice over fabric
                        cb_v_w.wait_front(v_chunk_tiles);
                        if (!dedup_skip_forward && ring_iter != ring_size - 1) {
                            if (!kv_chunk_is_joint) {
                                const uint32_t base_v_read_ptr = cb_v_w.get_read_ptr();
                                for (uint32_t row = my_row_start; row < my_row_end; ++row) {
                                    if (kv_slice.d2_start + row >= end_seq_tile) {
                                        break;
                                    }
                                    for (uint32_t col = 0; col < DHt; col += ag_packet_size_in_pages) {
                                        uint32_t tiles_in_batch = 0;
                                        uint64_t v_noc_addrs[4] = {0, 0, 0, 0};
                                        for (uint32_t i = 0; i < ag_packet_size_in_pages && col + i < DHt; i++) {
                                            const uint32_t dest_id =
                                                bh_offset + (kv_global_start_tile + row) * ag_output_Wt + col + i;
                                            v_noc_addrs[tiles_in_batch] =
                                                tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                                                    gathered_v_writer, dest_id, 0);
                                            tiles_in_batch++;
                                        }
                                        if (tiles_in_batch == 0) {
                                            break;
                                        }
                                        const uint32_t src_l1_addr = base_v_read_ptr + (row * DHt + col) * ag_page_size;
                                        if (tiles_in_batch == ag_packet_size_in_pages) {
                                            uint16_t v_cs[3] = {
                                                static_cast<uint16_t>(ag_page_size),
                                                static_cast<uint16_t>(ag_page_size),
                                                static_cast<uint16_t>(ag_page_size)};
                                            if (scatter_since_flush >= kNumScatterHdrs) {
                                                noc.async_writes_flushed();
                                                scatter_since_flush = 0;
                                                unicast_since_flush = 0;
                                            }
                                            fabric_unicast_noc_scatter_write_with_state<
                                                UnicastScatterWriteUpdateMask::DstAddrs |
                                                UnicastScatterWriteUpdateMask::ChunkSizes |
                                                UnicastScatterWriteUpdateMask::PayloadSize>(
                                                &mux_conn,
                                                pkt_scatter_hdrs[scatter_hdr_idx],
                                                src_l1_addr,
                                                NocUnicastScatterCommandHeader(v_noc_addrs, v_cs, tiles_in_batch),
                                                ag_page_size * tiles_in_batch);
                                            scatter_hdr_idx = (scatter_hdr_idx + 1) % kNumScatterHdrs;
                                            scatter_since_flush++;
                                        } else {
                                            // Partial batch: fall back to per-tile unicast writes to avoid
                                            // variable chunk_count scatter writes which cause non-determinism.
                                            for (uint32_t i = 0; i < tiles_in_batch; i++) {
                                                if (unicast_since_flush >= kNumUnicastHdrs) {
                                                    noc.async_writes_flushed();
                                                    scatter_since_flush = 0;
                                                    unicast_since_flush = 0;
                                                }
                                                fabric_unicast_noc_unicast_write_with_state<
                                                    UnicastWriteUpdateMask::DstAddr>(
                                                    &mux_conn,
                                                    pkt_unicast_hdrs[unicast_hdr_idx],
                                                    src_l1_addr + i * ag_page_size,
                                                    NocUnicastCommandHeader{v_noc_addrs[i]});
                                                unicast_hdr_idx = (unicast_hdr_idx + 1) % kNumUnicastHdrs;
                                                unicast_since_flush++;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Flush before pop: the payload sends read straight out of the CB pages.
                        noc.async_writes_flushed();
                        scatter_since_flush = 0;
                        unicast_since_flush = 0;
                        cb_v_w.pop_front(v_chunk_tiles);

                        // Joint KV is replicated and read locally, never forwarded over fabric, so it
                        // must not bump the per-link forward semaphore the receiver counts only for
                        // non-joint chunks.
                        if (!dedup_skip_forward && ring_iter != ring_size - 1 && !kv_chunk_is_joint) {
                            fabric_unicast_noc_unicast_atomic_inc_with_state(&mux_conn, pkt_hdr_sem_inc);
                            noc.async_writes_flushed();
                        }
                    }

                    if (KV_chunks_processed_in_iter % 2 == 0) {
                        cb_k_w.wait_front(k_chunk_tiles);
                        cb_v_w.wait_front(v_chunk_tiles);
                        cb_k_w.pop_front(k_chunk_tiles);
                        cb_v_w.pop_front(v_chunk_tiles);
                    }
                }
#endif

                // On last ring iteration, drain normalized output to DRAM.
                if (is_last_ring_iter) {
                    // Default trid here → pass 0 so per-group flush waits exactly for these writes.
                    // Each tensor binding has an accessor type of its own, so a branch picks the destination.
                    const auto write_out_to = [&](const auto& generator) {
                        write_block_row_grouped_trid(
                            noc,
                            generator,
                            qi.out_slice,
                            qi.end_seq_tile,
                            cb_out,
                            tile_bytes,
                            out_subblock_h,
                            /*flush_trid=*/0);
                    };
                    if (qi.is_joint_q) {
                        write_out_to(joint_out_generator);
                    } else {
                        write_out_to(out_generator);
                    }
                    noc.async_write_barrier();
                }
            }
        }
    }

#ifdef USE_MUX
    if (mux_connection_valid) {
        noc.async_atomic_barrier();
        tt::tt_fabric::fabric_client_disconnect(mux_conn);
        // The termination master waits for every other client of the MUX, then terminates the MUX.
        tt::tt_fabric::fabric_endpoint_terminate(*mux_token);
    }
#endif
    noc.async_write_barrier();
}
