// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"

#include "fetch_gate_up.h"
#include "../persistent.h"

// Input-broadcaster kernel (runs on the second core, {1,0}).
//
// Uses the *other* NoC (NoC 1) so it runs concurrently with the expert-id sender
// on {0,0} (NoC 0).
//
// INPUT_REPLICATED: the activation is a ROW_MAJOR HEIGHT_SHARDED replica that every core already
// holds in L1, and cb_input is aliased over this core's shard. Steps 1-3 below (read, multicast,
// signal) do not happen at all -- this core is an ordinary compute core -- so the kernel only
// publishes the tiles that are already in place and falls through to step 5.
//
// INPUT_RM_ROWS: several ROW_MAJOR token rows. Every core's writer restripes them into its own
// cb_input (see write_gate_up.cpp), so steps 1-4 are skipped and this core goes straight to step 5.
//
//   1. Reads all Kt tiles of input_tensor into cb_input.
//   2. Multicasts the tiles to every other core's L1 (same cb_input address).
//   3. Sets + multicasts the input-ready semaphore to signal the other cores.
//   4. Publishes cb_input to this core's compute kernel.
//   5. Runs the per-expert reader loop as a (non-leader) receiver: fetches this core's
//      gate_up + down slices and receives the broadcast activation for the down matmul.
//
// NoC 1 multicasts traverse from high to low coordinates, so the host passes the
// multicast rectangle with start = bottom-right corner, end = top-left corner.
//
// Compile-time args:
//   0: cb_input         (activation tiles; broadcast to all cores)
//   1: input_page_size  (bytes per compute tile of input_tensor)
//   2: input_num_pages  (Kt == H / 32)
//   3: sem_input_id     (input-ready semaphore)
//   4: sem_id           (expert-ids-ready / sequencing semaphore)
//   5: num_active       (routing-selected experts to run)
//   6: cb_weights       (this core's per-expert gate_up slice)
//   7: k_tiles          (H / 32)
//   8: i_tiles          (I / 32)
//   9: gate_up_tile_bytes
//   10: cb_bcast        (broadcast hit-expert ids, read by the weight fetch)
//   11: cb_down_w       (this core's per-expert down slice)
//   12: cb_act          (gathered activation)
//   13: down_slice_tiles
//   14: down_tile_bytes
//   15: act_tile_bytes
//   16: num_producers
//   17: sem_gather
//   18: sem_bcast
//   19: num_weights
//   20: cb_rscalar
//   21: down_prefetch (down slices to fetch before the gather/broadcast sync)
//   22: batch        (token rows, B <= 32, sharing one activation tile row)
//   23: experts_block (experts per block; the activation block held in L1 at once)
//   24: gate_up_reserve_tiles (pages a gate_up slice reserves in cb_weights)
//   25: down_reserve_tiles    (pages a down slice reserves in cb_weights)
//   26-29: routing-scalar tile geometry
//   30-35: cores_per_expert / shards / expert groups / reduce
//   36: src_tiles_per_page (compute tiles packed into one TensorAccessor page;
//       TILE == 1, ROW_MAJOR stick/shard may hold several 1x32 faces)
//   37: split_col    (first act tile of each expert that hub1 owns; == i_tiles when there is one hub)
//   38: num_hubs     (1, or 2 for the two-hub gather/broadcast)
//   39+: TensorAccessorArgs(input_tensor), TensorAccessorArgs(gate_up), TensorAccessorArgs(down)
//   then: gate_up base addresses (one per expert), then down base addresses (one per expert)
//   then: the shared-expert block (SharedExpert in fetch_gate_up.h) and its two accessors
//
// Runtime args:
//   0: input_tensor base address
//   1: mcast_start_x   2: mcast_start_y
//   3: mcast_end_x     4: mcast_end_y
//   5: num_dests       (number of receiver cores = total cores - 1)
//   6: core_index      (this core's flat grid index, x*8 + y)
//   7: hub0_noc_x    8: hub0_noc_y   (the two gather/broadcast hubs of this core's group, as the
//   9: hub1_noc_x   10: hub1_noc_y    ascending corners of its multicast rectangle)
//   11: down_local  (this core's down slot in its expert group; see run_reader_loop)
//   12: shared gate_up base address   13: shared down base address
//
// FE_PERSISTENT (always with INPUT_REPLICATED): one publish + reader loop per iteration (see
// persistent.h), as for the other receivers.
void kernel_main() {
    constexpr uint32_t cb_input_id = get_compile_time_arg_val(0);
    constexpr uint32_t input_page_size = get_compile_time_arg_val(1);
    constexpr uint32_t input_num_pages = get_compile_time_arg_val(2);
    constexpr uint32_t sem_input_id = get_compile_time_arg_val(3);
    constexpr uint32_t sem_id = get_compile_time_arg_val(4);
    constexpr uint32_t num_active = get_compile_time_arg_val(5);
    constexpr uint32_t cb_weights_id = get_compile_time_arg_val(6);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t i_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t gate_up_tile_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t cb_bcast_id = get_compile_time_arg_val(10);
    constexpr uint32_t cb_down_w_id = get_compile_time_arg_val(11);
    constexpr uint32_t cb_act_id = get_compile_time_arg_val(12);
    constexpr uint32_t down_slice_tiles = get_compile_time_arg_val(13);
    constexpr uint32_t down_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t act_tile_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t num_producers = get_compile_time_arg_val(16);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(17);
    constexpr uint32_t sem_bcast_id = get_compile_time_arg_val(18);
    constexpr uint32_t num_weights = get_compile_time_arg_val(19);
    constexpr uint32_t cb_rscalar_id = get_compile_time_arg_val(20);
    constexpr uint32_t down_prefetch = get_compile_time_arg_val(21);
    constexpr uint32_t batch = get_compile_time_arg_val(22);
    constexpr uint32_t experts_block = get_compile_time_arg_val(23);
    constexpr uint32_t gate_up_reserve_tiles = get_compile_time_arg_val(24);
    constexpr uint32_t down_reserve_tiles = get_compile_time_arg_val(25);
    // Routing-scalar tile geometry (bf16 tile matching the input's height; width fixed at 32).
    constexpr uint32_t rscalar_tile_h = get_compile_time_arg_val(26);
    constexpr uint32_t rscalar_face_r_dim = get_compile_time_arg_val(27);
    constexpr uint32_t rscalar_num_face_rows = get_compile_time_arg_val(28);
    constexpr uint32_t rscalar_tile_bytes = get_compile_time_arg_val(29);
    constexpr uint32_t cores_per_expert = get_compile_time_arg_val(30);
    constexpr uint32_t shards_per_core = get_compile_time_arg_val(31);
    constexpr uint32_t i_shards_per_core = get_compile_time_arg_val(32);
    constexpr uint32_t num_expert_groups = get_compile_time_arg_val(33);
    constexpr uint32_t sem_reduce_id = get_compile_time_arg_val(34);
    constexpr uint32_t cb_reduce_id = get_compile_time_arg_val(35);
    constexpr uint32_t src_tiles_per_page = get_compile_time_arg_val(36);
    constexpr uint32_t split_col = get_compile_time_arg_val(37);
    constexpr uint32_t num_hubs = get_compile_time_arg_val(38);

    constexpr auto input_args = TensorAccessorArgs<39>();
    constexpr auto gate_up_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto down_args = TensorAccessorArgs<gate_up_args.next_compile_time_args_offset()>();
    // The gate_up then down weight base addresses (one per expert) follow the accessor args
    // in the compile-time args, indexed by the runtime-selected expert id.
    constexpr uint32_t kGateUpAddrBase = down_args.next_compile_time_args_offset();
#if defined(FE_SHARED_SLOT)
    // The shared expert's gate_up / down addresses follow the routed experts' in each table (id num_weights).
    constexpr uint32_t kAddrSlots = num_weights + 1u;
#else
    constexpr uint32_t kAddrSlots = num_weights;
#endif
    constexpr uint32_t kDownAddrBase = kGateUpAddrBase + kAddrSlots;
    constexpr uint32_t kSharedCtBase = kDownAddrBase + kAddrSlots;
    constexpr auto shared_gate_up_args = TensorAccessorArgs<kSharedCtBase + kSharedExpertCtArgs>();
    constexpr auto shared_down_args = TensorAccessorArgs<shared_gate_up_args.next_compile_time_args_offset()>();
    constexpr uint32_t gate_up_k_shards = get_compile_time_arg_val(shared_down_args.next_compile_time_args_offset());
    constexpr uint32_t gate_up_col_shards =
        get_compile_time_arg_val(shared_down_args.next_compile_time_args_offset() + 1);
    SharedExpert shared = shared_expert_args<kSharedCtBase>(get_arg_val<uint32_t>(12), get_arg_val<uint32_t>(13));
#if defined(FE_PERSISTENT)
    constexpr uint32_t kHitGateUpAddrs = num_weights + num_active * batch;
    constexpr uint32_t kHitDownAddrs = kHitGateUpAddrs + num_active;
#else
    constexpr uint32_t kHitGateUpAddrs = kGateUpAddrBase;
    constexpr uint32_t kHitDownAddrs = kDownAddrBase;
#endif

    const uint32_t input_addr = get_arg_val<uint32_t>(0);
    const uint32_t mcast_start_x = get_arg_val<uint32_t>(1);
    const uint32_t mcast_start_y = get_arg_val<uint32_t>(2);
    const uint32_t mcast_end_x = get_arg_val<uint32_t>(3);
    const uint32_t mcast_end_y = get_arg_val<uint32_t>(4);
    const uint32_t num_dests = get_arg_val<uint32_t>(5);
    const uint32_t core_index = get_arg_val<uint32_t>(6);
    const uint32_t hub0_noc_x = get_arg_val<uint32_t>(7);
    const uint32_t hub0_noc_y = get_arg_val<uint32_t>(8);
    const uint32_t hub1_noc_x = get_arg_val<uint32_t>(9);
    const uint32_t hub1_noc_y = get_arg_val<uint32_t>(10);

    // This core broadcasts the activation row and is a plain receiver of the block gather: it owns
    // an I slice (so it scatters and never acks), but it never multicasts the activations.
    const ActGatherConfig gather{/*role=*/0u, hub0_noc_x, hub0_noc_y, hub1_noc_x, hub1_noc_y, split_col, num_hubs};

    // Use NoC 1 ("the other NoC") so this runs in parallel with the {0,0} sender on NoC 0.
    Noc noc(1);

    CircularBuffer cb_input(cb_input_id);

    auto iteration = [&](uint32_t iter) {
#if defined(FE_PERSISTENT)
        shared.gate_up_addr = fe_header(kFeHdrSharedGateUp);
        shared.down_addr = fe_header(kFeHdrSharedDown);
#endif
        // FE_NATIVE_ONE_ROW: a one-row request runs on the tile-shaped CBs' 1x32 aliases (persistent.h).
        const bool one_row = fe_one_row();
        const uint32_t cb_input_iter = fe_cb(cb_input_id, one_row);
        (void)cb_input_iter;
#if defined(INPUT_RM_ROWS)
        // Several ROW_MAJOR rows: every core's writer (this one's included) restripes them into its own
        // cb_input, so there is nothing to read, broadcast or publish here.
        (void)input_addr;
        (void)input_args;
        (void)src_tiles_per_page;
        (void)sem_input_id;
        (void)input_page_size;
        (void)input_num_pages;
        (void)cb_input;
#elif defined(INPUT_REPLICATED)
        // The activation is a ROW_MAJOR HEIGHT_SHARDED replica this core already holds in L1, with
        // cb_input aliased over its shard. There is nothing to read from DRAM, nothing to multicast and
        // nothing to wait for: this core is an ordinary compute core, and publishing the tiles that are
        // already in place is the whole job. The input accessor and the input-ready semaphore below are
        // correspondingly unused.
        (void)input_addr;
        (void)input_args;
        (void)src_tiles_per_page;
        (void)sem_input_id;
        publish_input(cb_input_iter, input_num_pages);
#else
        const auto input = TensorAccessor(input_args, input_addr);

        // ---- 1. Read all activation tiles into cb_input. ----
        {
            DeviceZoneScopedN("FE_INPUT_BCAST");
            cb_input.reserve_back(input_num_pages);
            const uint32_t input_l1 = cb_input.get_write_ptr();
            constexpr uint32_t src_page_bytes = src_tiles_per_page * input_page_size;
            for (uint32_t p = 0; p < input_num_pages; p += src_tiles_per_page) {
                noc.async_read(
                    input,
                    cb_input,
                    src_page_bytes,
                    {.page_id = p / src_tiles_per_page, .offset_bytes = 0},
                    {.offset_bytes = p * input_page_size});
            }
            noc.async_read_barrier();

            // ---- 2. Broadcast the activation to all other cores' L1 (same cb_input address). ----
            const uint32_t total_bytes = input_page_size * input_num_pages;
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(input_l1),
                MulticastEndpoint{},
                total_bytes,
                num_dests,
                {.offset_bytes = 0},
                {.noc_x_start = mcast_start_x,
                 .noc_y_start = mcast_start_y,
                 .noc_x_end = mcast_end_x,
                 .noc_y_end = mcast_end_y,
                 .addr = input_l1},
                /*linked=*/false);
            noc.async_write_barrier();

            // ---- 3. Signal the other cores via the input-ready semaphore. ----
            Semaphore<> sem(sem_input_id);
            sem.set(1);
            sem.set_multicast(noc, mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, num_dests, /*linked=*/false);

            // ---- 4. Publish the activation to this core's compute kernel. ----
            cb_input.push_back(input_num_pages);
        }
#endif

        // ---- 5. Run the per-expert reader loop (it waits for the expert-id broadcast). ----
        run_reader_loop(
            noc,
            num_active,
            core_index,
            i_tiles,
            k_tiles,
            gate_up_tile_bytes,
            down_slice_tiles,
            down_tile_bytes,
            one_row ? FE_ONE_ROW_ACT_TILE_BYTES : act_tile_bytes,
            num_producers,
            cb_bcast_id,
            cb_weights_id,
            cb_down_w_id,
            fe_cb(cb_act_id, one_row),
            sem_gather_id,
            sem_bcast_id,
            mcast_start_x,
            mcast_start_y,
            mcast_end_x,
            mcast_end_y,
            num_dests,
            gate_up_args,
            kHitGateUpAddrs,
            down_args,
            kHitDownAddrs,
            fe_cb(cb_rscalar_id, one_row),
            num_weights,
            down_prefetch,
            batch,
            experts_block,
            gate_up_reserve_tiles,
            down_reserve_tiles,
            one_row ? 1u : rscalar_tile_h,
            one_row ? 1u : rscalar_face_r_dim,
            one_row ? 1u : rscalar_num_face_rows,
            one_row ? FE_ONE_ROW_SCALAR_TILE_BYTES : rscalar_tile_bytes,
            cores_per_expert,
            shards_per_core,
            i_shards_per_core,
            num_expert_groups,
            gather,
            sem_reduce_id,
            fe_cb(cb_reduce_id, one_row),
            get_arg_val<uint32_t>(11),
            shared,
            shared_gate_up_args,
            shared_down_args,
            gate_up_k_shards,
            gate_up_col_shards,
            sem_id,
            iter);
    };

#if defined(FE_PERSISTENT)
    for (uint32_t iter = 0; fe_begin_iteration(iter, cb_input_id, k_tiles, /*has_writer=*/true); ++iter) {
        iteration(iter);
    }
#else
    iteration(0);
#endif
}
