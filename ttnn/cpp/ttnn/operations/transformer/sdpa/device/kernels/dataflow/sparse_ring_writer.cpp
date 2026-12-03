// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

#include "dataflow_common.hpp"
#include "chunked_prefill_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_mla_packing_plan.hpp"
#include "ring_joint_kv_pad_derivation.hpp"
#include "fused_op_receiver.hpp"
#include "ring_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_balance_plan.hpp"
#if defined(SPARSE_LOGICAL_N_TENSOR)
#include "sparse_ring_length.hpp"
#endif

// Output slice of one local Q chunk (the op has no joint tokens).
inline Slice q_chunk_out_slice(uint32_t q_chunk, uint32_t nb, uint32_t nq, uint32_t Sq_chunk_t, uint32_t DHt) {
    const uint32_t out_row_start_tile = q_chunk * Sq_chunk_t;
    return Slice(nb, nq, out_row_start_tile, out_row_start_tile + Sq_chunk_t, 0, DHt);
}

// Sparse ring attention writer. Compute keeps every resident Q chunk's accumulators in L1 for the whole op, so there
// is no save / restore between ring iterations: this kernel generates the constant tiles (column identity and
// reduce scaler), follows the ring sequence to stay aligned with the reader and the all-gather, and on the
// last active ring iteration of each pass writes that pass's normalized outputs, in Q-chunk order.
void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t vDHt = get_compile_time_arg_val(3);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(4);
    constexpr uint32_t q_local_padded_Nt = get_compile_time_arg_val(6);
    constexpr uint32_t L = get_compile_time_arg_val(10);
    constexpr uint32_t num_q_chunks = get_compile_time_arg_val(15);
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(16);
    constexpr uint32_t ring_size = get_compile_time_arg_val(18);
    constexpr bool use_streaming_compute = get_compile_time_arg_val(21) == 1;
    constexpr bool use_zigzag_balancing = get_compile_time_arg_val(24) == 1;
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(25);
    constexpr uint32_t chunk_size_t = get_compile_time_arg_val(27);
    constexpr uint32_t kv_stripe_split = get_named_compile_time_arg_val("kv_stripe_split");
    static_assert(kv_stripe_split == 1, "the sparse op does not split KV");
    static_assert(L == 0, "the sparse op has no joint tokens");
    static_assert(use_streaming_compute, "the sparse op runs the streaming compute");
    constexpr uint32_t kv_region_Nt = q_local_padded_Nt / kv_stripe_split;
    static_assert(kv_region_Nt * ring_size == chunk_size_t, "chunk_size_t must span one KV region per ring rank");

    // Slots 28-37 hold scalars (32-35, the rank mapping, are read only with logical_n_tensor); the output accessor
    // starts at slot 38 and the CB block follows it.
    constexpr uint32_t kFirstAccessorArgOffset = 38;
    constexpr auto out_args = TensorAccessorArgs<kFirstAccessorArgOffset>();
#if defined(SPARSE_LOGICAL_N_TENSOR)
    constexpr auto logical_n_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_arg_offset = logical_n_args.next_compile_time_args_offset();
#else
    constexpr uint32_t cb_arg_offset = out_args.next_compile_time_args_offset();
#endif

    // No Q rotation and no grouped K/V sources.
    static_assert(get_ct_arg<kernel_compile_time_args.size() - 1>() == 0, "no rotated Q split");
    static_assert(GROUPED_KV_SOURCE_COUNT == 1, "no grouped K/V sources");

    uint32_t argidx = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(argidx++);
    // With load balancing, replaced by positions in the core's unit table.
    uint32_t global_q_start = get_arg_val<uint32_t>(argidx++);
    uint32_t global_q_end = get_arg_val<uint32_t>(argidx++);
    argidx++;  // logical_nt (unused: the writer only follows the ring order)
    uint32_t active_ring_iter_mask = get_arg_val<uint32_t>(argidx++);
    argidx++;  // single-valid-K-chunk mask (only the save / restore path needs it)
    RingSDPAOpReceiver fused_op_receiver = RingSDPAOpReceiver(
        false, /* wait_for_op_signal */
        argidx);
    // Load balancing (cross-device): [export buffer address, balance core NoC x, y].
    constexpr bool balance = get_named_compile_time_arg_val("balance") == 1;
    constexpr bool balance_remote = get_named_compile_time_arg_val("balance_remote") == 1;
    const uint32_t balance_base = argidx;

    constexpr uint32_t cb_identity_scale_in = get_compile_time_arg_val(cb_arg_offset + 5);
    constexpr uint32_t cb_col_identity = get_compile_time_arg_val(cb_arg_offset + 8);
    constexpr uint32_t cb_out = get_compile_time_arg_val(cb_arg_offset + 13);

    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    Noc noc;

#if defined(SPARSE_LOGICAL_N_TENSOR)
    {
        // cb_col_identity is free until generated below.
        constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(5);
        constexpr uint32_t kv_local_padded_Nt = get_compile_time_arg_val(7);
        constexpr uint32_t num_local_k_chunks = get_compile_time_arg_val(13);
        constexpr bool full_mesh_rank_mapping = get_compile_time_arg_val(32) == 1;
        constexpr auto snake_orientation =
            static_cast<ttnn::ccl::snake_ring::Orientation>(get_compile_time_arg_val(33));
        constexpr uint32_t mesh_rows = get_compile_time_arg_val(34);
        constexpr uint32_t mesh_cols = get_compile_time_arg_val(35);
        active_ring_iter_mask = sparse_ring_length::read<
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
                                    CircularBuffer(cb_col_identity).get_write_ptr(),
                                    fused_op_receiver.seq,
                                    mesh_rows,
                                    mesh_cols,
                                    snake_orientation)
                                    .active_ring_iter_mask;
    }
#endif

    const auto out_writer = TensorAccessor(out_args, out_addr);
    constexpr bool output_has_no_padding = q_local_padded_Nt % Sq_chunk_t == 0;
    using StaticOutputTileShape = StaticTensorTileShape<B, NH, q_local_padded_Nt, vDHt>;
    using OutputTileShape = std::conditional_t<output_has_no_padding, StaticOutputTileShape, TensorTileShape>;
    const auto output_tile_logical = OutputTileShape(B, NH, q_local_padded_Nt, vDHt);
    const auto out_generator = PaddedAddrGenerator(out_writer, output_tile_logical);
    // Swapped-in units' outputs go to the export buffer, laid out as the output, from where they go home.
    const auto export_generator = PaddedAddrGenerator(
        TensorAccessor(out_args, balance_remote ? get_arg_val<uint32_t>(balance_base) : 0u), output_tile_logical);

    {
        // Zero the identity tile first: generate_bcast_col_scalar writes column 0 only, and the compute step
        // multiplies its probabilities by this tile to get row sums, which reads every column of it.
        Noc noc_zero;
        fill_tile_zeros<get_tile_size(cb_col_identity)>(noc_zero, cb_col_identity, 0);
    }
    generate_bcast_col_scalar(CircularBuffer(cb_col_identity), identity_scalar_packed);
    {
        // The compute step's row-sum operand: an identity tile (the scalar on the diagonal of faces 0 and 3, which
        // hold rows / columns 0-15 and 16-31), so P x I = P and each sum slot keeps one partial sum per column.
        constexpr uint32_t cb_sum_identity = get_named_compile_time_arg_val("cb_sum_identity");
        Noc noc_zero;
        fill_tile_zeros<get_tile_size(cb_sum_identity)>(noc_zero, cb_sum_identity, 0);
        CircularBuffer cb(cb_sum_identity);
        cb.reserve_back(1);
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb.get_write_ptr());
        const uint16_t one = identity_scalar_packed >> 16;
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 16 + r] = one;            // face 0
            p[3 * 256 + r * 16 + r] = one;  // face 3
        }
        cb.push_back(1);
    }
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();

    // Group delivery's multicast (writer_mcast, see the reader): on a group's producer this kernel sends each piece the
    // reader has posted to the group's other members, on this kernel's NoC. Args after the balance words: role,
    // producer x, y, receivers, rectangles, then per rectangle (x_start, y_start, x_end, y_end, cores).
    constexpr bool writer_mcast = get_named_compile_time_arg_val("writer_mcast") == 1;
    const uint32_t g_base = balance_base + (balance_remote ? 3u : 0u);
    const bool mcast_producer = writer_mcast && get_arg_val<uint32_t>(g_base) == 1;
    uint32_t g_done = 0;  // pieces sent
    // Send the next posted piece, if any; true if one was sent.
    const auto serve_piece = [&]() -> bool {
        if constexpr (writer_mcast) {
            constexpr uint32_t DHt = get_compile_time_arg_val(2);
            constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(5);
            constexpr uint32_t kv_cb_pages = get_named_compile_time_arg_val("kv_cb_pages");
            constexpr uint32_t cb_k_in = get_named_compile_time_arg_val("cb_k_in");
            constexpr uint32_t cb_v_in = get_named_compile_time_arg_val("cb_v_in");
            constexpr uint32_t k_piece_bytes = Sk_chunk_t * DHt * get_tile_size(cb_k_in);
            constexpr uint32_t v_piece_bytes = Sk_chunk_t * vDHt * get_tile_size(cb_v_in);
            const uint32_t posted = Semaphore<>(get_named_compile_time_arg_val("group_posted_sem")).value();
            if (g_done >= (posted & 0x7fffffffu)) {
                return false;
            }
            // This kernel never touches the K/V CBs: their write pointers are still the buffers' bases.
            const uint32_t slot = g_done % kv_cb_pages;
            const uint32_t k_addr = CircularBuffer(cb_k_in).get_write_ptr() + slot * k_piece_bytes;
            const uint32_t v_addr = CircularBuffer(cb_v_in).get_write_ptr() + slot * v_piece_bytes;
            ++g_done;
            const uint32_t n_recv = get_arg_val<uint32_t>(g_base + 3);
            const uint32_t n_rects = get_arg_val<uint32_t>(g_base + 4);
            Semaphore<>(get_named_compile_time_arg_val("head_sender_sem")).wait_min(n_recv * g_done);
            Semaphore<> count_src(get_named_compile_time_arg_val("head_valid_sem"));
            count_src.set(g_done);
            const bool rev = noc.get_noc_id() == 1;
            for (uint32_t r = 0; r < n_rects; ++r) {
                const uint32_t a = g_base + 5 + 5 * r;
                const uint32_t x0 = get_arg_val<uint32_t>(a + (rev ? 2 : 0));
                const uint32_t y0 = get_arg_val<uint32_t>(a + (rev ? 3 : 1));
                const uint32_t x1 = get_arg_val<uint32_t>(a + (rev ? 0 : 2));
                const uint32_t y1 = get_arg_val<uint32_t>(a + (rev ? 1 : 3));
                const uint32_t n_dests = get_arg_val<uint32_t>(a + 4);
                // K and V linked, then the count: back to back, no flush in between.
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(k_addr),
                    MulticastEndpoint{},
                    k_piece_bytes,
                    n_dests,
                    {},
                    {.noc_x_start = x0, .noc_y_start = y0, .noc_x_end = x1, .noc_y_end = y1, .addr = k_addr},
                    /*linked=*/true);
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(v_addr),
                    MulticastEndpoint{},
                    v_piece_bytes,
                    n_dests,
                    {},
                    {.noc_x_start = x0, .noc_y_start = y0, .noc_x_end = x1, .noc_y_end = y1, .addr = v_addr},
                    /*linked=*/true);
                count_src.relay_multicast(
                    noc,
                    Semaphore<>(get_named_compile_time_arg_val("head_receiver_sem")),
                    x0,
                    y0,
                    x1,
                    y1,
                    n_dests,
                    /*linked=*/false);
            }
            noc.async_writes_flushed();
            Semaphore<>(get_named_compile_time_arg_val("group_done_sem")).set(g_done);
            return true;
        }
        return false;
    };
    // Before blocking on n output tiles, send pieces until they are there.
    const auto serve_until_out = [&](uint32_t n) {
        if (mcast_producer) {
            CircularBuffer cb(cb_out);
            while (!cb.pages_available_at_front(n)) {
                serve_piece();
            }
        }
    };

    // The core's unit table in cb_balance; the reader, not this kernel, pushes it to compute.
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* unit_table = nullptr;
    if constexpr (balance) {
        Semaphore<>(get_named_compile_time_arg_val("balance_sem_table")).wait_min(1);
        unit_table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            CircularBuffer(get_named_compile_time_arg_val("cb_balance")).get_write_ptr());
        invalidate_l1_cache();
        global_q_start = 0;
        global_q_end = unit_table[0];
    }

    // Passes split the core's Q blocks evenly (see the reader); each replays the ring order from the start (the
    // writer never waits on the all-gather, so a fresh copy of the receiver is enough).
    constexpr uint32_t num_q_passes = get_named_compile_time_arg_val("num_q_passes");
    const uint32_t q_per_core = global_q_end - global_q_start;
    const RingSDPAOpReceiver receiver_start = fused_op_receiver;
    for (uint32_t q_pass = 0; q_pass < num_q_passes; ++q_pass) {
        const uint32_t pass_q_start = global_q_start + (q_pass * q_per_core) / num_q_passes;
        const uint32_t pass_q_end = global_q_start + ((q_pass + 1) * q_per_core) / num_q_passes;
        RingSDPAOpReceiver pass_receiver = receiver_start;
        for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
            // The ring-id sequence advances on every iteration so the writer stays aligned with the reader, compute
            // and the all-gather; only the pass's last active iteration writes.
            pass_receiver.get_next_ring_id_and_sync();
            if (((active_ring_iter_mask >> ring_iter) & 1u) == 0 ||
                !is_last_active_ring_iter(active_ring_iter_mask, ring_iter)) {
                continue;
            }
            [[maybe_unused]] uint32_t n_exported = 0;
            for (uint32_t pos = pass_q_start; pos < pass_q_end; ++pos) {
                // The reader's unit_at: the balance table, else the static permutation within each head.
                constexpr uint32_t q_perm_stride = get_named_compile_time_arg_val("q_perm_stride");
                const uint32_t q_flat = balance              ? sparse_balance::unit_of(unit_table[1 + pos])
                                        : q_perm_stride == 1 ? pos
                                                             : pos - pos % num_q_chunks +
                                                                   (pos % num_q_chunks * q_perm_stride) % num_q_chunks;
                const bool exported = balance_remote && sparse_balance::is_imported(unit_table[1 + pos]);
                n_exported += exported ? 1u : 0u;
                const auto decoded_q = decompose_global_q_index(q_flat, num_q_chunks, NH, use_zigzag_balancing);
                serve_until_out(Sq_chunk_t * vDHt);
                write_block_row_grouped_trid<output_has_no_padding>(
                    noc,
                    exported ? export_generator : out_generator,
                    q_chunk_out_slice(decoded_q.q_chunk, decoded_q.nb, decoded_q.nq, Sq_chunk_t, vDHt),
                    /*end_seq_tile=*/q_local_padded_Nt,
                    cb_out,
                    tile_bytes,
                    out_subblock_h,
                    /*flush_trid=*/0);
            }
            noc.async_write_barrier();
            if constexpr (balance_remote) {
                if (n_exported > 0) {
                    Semaphore<>(get_named_compile_time_arg_val("balance_sem_outputs"))
                        .up(noc,
                            get_arg_val<uint32_t>(balance_base + 1),
                            get_arg_val<uint32_t>(balance_base + 2),
                            n_exported);
                    noc.async_atomic_barrier();
                }
            }
        }
    }
    if (mcast_producer) {
        // Every piece the reader posts after the last output: send until its final count (flag bit 31) is reached.
        while (true) {
            const uint32_t posted = Semaphore<>(get_named_compile_time_arg_val("group_posted_sem")).value();
            if (!serve_piece() && (posted & 0x80000000u) != 0 && g_done >= (posted & 0x7fffffffu)) {
                break;
            }
        }
    }
}
