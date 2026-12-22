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

// The persistent op's header address (persistent.h), for the merge's header reads; 0 without it (unused).
#if defined(FE_HDR_ADDR)
#define FE_HDR_ADDR_OR_ZERO FE_HDR_ADDR
#else
#define FE_HDR_ADDR_OR_ZERO 0u
#endif

// Expert-id sender + activation-gather leader kernel (runs on core {0,0}).
//
// 1. Reads the routing input -- either the router's k selected expert ids per token plus the score
//    row they index, or an E-wide ranking score row this kernel top-k's itself -- and computes the
//    selected ("hit") expert ids on device, compacted ascending at the front of cb_bcast and padded
//    with the sentinel. The id list is the DEDUPLICATED UNION of the tokens' selections: an expert
//    that several tokens picked appears exactly once and is therefore fetched exactly once by every
//    core, with one matmul serving all of those tokens. Alongside the ids it publishes each hit's
//    per-token routing weights -- the selected scores renormalized and scaled here rather than by
//    the caller -- which is what keeps the tokens distinguishable after the dedup.
//
//    In the ids form the dedup and the ascending sort come out of one E-bit bitmap pass, so the
//    whole thing is O(B x k): the caller hands over its selection untouched instead of scattering it
//    out to E columns that this kernel would only scan straight back down to k. The ids arrive
//    either as raw uint16 (a topk output) or as bf16 values (an embedding gather, which is how a
//    table-driven router produces them); `index_is_bf16` picks the decode.
//
//    In the ranking form (`rank_from_scores`) the caller hands over the score row the router would
//    have ranked -- typically a bias-corrected copy -- and the k winners per token are found here,
//    by a single ascending scan that keeps a k-entry sorted running top-k. The row is already fully
//    resident in cb_routing (the weighting gathers read it anyway), so the scan adds no DRAM
//    traffic, no extra program and no extra synchronization: it happens on the core that has to
//    broadcast the ids regardless. Selecting on device this way saves the router a separate
//    `ttnn.topk` launch and the DRAM round-trip of its id output. The winners are written into the
//    same `sel_ids`/bitmap the ids form fills, so the compaction, dedup and weight passes below are
//    shared verbatim; a top-k over a row cannot repeat an id, and cross-token duplicates are
//    collapsed by the bitmap as usual.
//
//    In the router form (`rank_from_router`) the op runs the router itself: each router core
//    (router_topk.cpp) leaves its top_k candidates -- an order key of the fp32 ranking value, the
//    expert id and the fp32 score -- in its slot of this core's cb_routing and bumps sem_router. Each
//    slot is sorted best first (equal keys lower id first), so a k-way merge of the slots' heads,
//    ties going to the lower expert id, is the global top-k with the same lower-id tie-break as
//    the ranking scan. The winners' scores become the weights directly.
// 2. Multicasts the ids buffer to all other compute cores' L1 (cb_bcast).
// 3. Sets + multicasts a semaphore (sem_id) to signal the other cores.
// 4. Publishes the activation to this core's compute: either after the {1,0} broadcast, or
//    immediately when the activation is already replicated in this core's L1 (INPUT_REPLICATED).
// 5. Runs the per-expert reader loop as the LEADER: fetches this core's gate_up + down
//    slices, gathers every SwiGLU core's activation chunk into the local cb_act, and
//    broadcasts the full activation back to every core for the down matmul.
//
// Compile-time args:
//   0: num_weights (total experts whose weights are provided; routing-row width)
//   1: num_active  (routing-selected experts to run)
//   2: sentinel value for unused id slots (= num_weights)
//   3: cb_routing  (L1 scratch for the ids, the score row and the selection tables)
//   4: cb_bcast    (L1 buffer holding the expert ids; broadcast to all cores)
//   5: routing_page_bytes
//   6: bcast_page_bytes
//   7: sem_id      (expert-ids-ready / sequencing semaphore)
//   8: cb_weights  (this core's per-expert gate_up slice)
//   9: k_tiles     (H / 32)
//   10: i_tiles    (I / 32)
//   11: gate_up_tile_bytes
//   12: sem_input_id (input-ready semaphore)
//   13: cb_input     (activation tiles, published to compute)
//   14: cb_down_w    (this core's per-expert down slice)
//   15: cb_act       (gathered activation)
//   16: down_slice_tiles
//   17: down_tile_bytes
//   18: act_tile_bytes
//   19: num_producers (number of SwiGLU cores == I/64)
//   20: sem_gather
//   21: sem_bcast
//   22: cb_rscalar
//   23: down_prefetch (down slices to fetch before the gather/broadcast sync)
//   24: batch        (token rows, B <= 32; one id row each)
//   25: experts_block (experts per block; the activation block held in L1 at once)
//   26: gate_up_reserve_tiles (pages a gate_up slice reserves in cb_weights)
//   27: down_reserve_tiles    (pages a down slice reserves in cb_weights)
//   28: top_k          (ids per token row)
//   29: index_is_bf16  (1 = ids arrive as bf16 values, 0 = raw uint16)
//   30: scaling_bits   (routed_scaling_factor, as fp32 bits)
//   31: eps_bits       (routing_eps, as fp32 bits)
//   32: score_pages    (TILE: E/32 tile pages; ROW_MAJOR: one stick page)
//   33: score_page_bytes   34: score_page_stride
//   35: score_l1_offset    (where the score tiles/stick land in cb_routing)
//   36: scratch_l1_offset  (where the bitmap + rank + id cache live in cb_routing)
//   37: bitmap_bytes       (bitmap size, i.e. the rank table's offset past it)
//   38: rank_bytes         (rank table size, i.e. the id cache's offset past it)
//   39-48: routing-scalar tile geometry / cores / reduce
//   49: scores_is_rm (1 = ROW_MAJOR decode stick, linear e*2; 0 = TILE 32x32 faces)
//   50: split_col  (first act tile of each expert that hub1 owns; == i_tiles when there is one hub)
//   51: num_hubs   (1, or 2 for the two-hub gather/broadcast)
//   52: rank_from_scores (1 = derive the ids by top-k over the ranking score row)
//   53: ranking_is_scores (1 = the ranking row IS the score row, already resident; no second read)
//   54: rank_pages   55: rank_page_bytes   56: rank_page_stride   57: rank_l1_offset
//   58: ranking_is_rm (1 = ROW_MAJOR decode ranking stick, linear e*2; 0 = TILE 32x32 faces)
//   59+: TensorAccessorArgs(routing), TensorAccessorArgs(scores), TensorAccessorArgs(ranking),
//        TensorAccessorArgs(gate_up), TensorAccessorArgs(down)
//   then: gate_up base addresses (one per expert), then down base addresses (one per expert)
//   then: the shared-expert block (SharedExpert in fetch_gate_up.h) and its two accessors
//   then: gate_up_k_shards, gate_up_col_shards
//   then: rank_from_router (1 = merge the router cores' candidates), num_router_cores,
//         router_cand_offset (their slots in cb_routing), router_cand_slot_bytes, sem_router
//   then (FE_PERSISTENT): addr_table_offset (where the layer's expert addresses land in cb_routing),
//         TensorAccessorArgs(layer_table)
//
// Runtime args:
//   0: routing base address (the selected-id tensor)
//   1: mcast_start_x   2: mcast_start_y
//   3: mcast_end_x     4: mcast_end_y
//   5: num_dests       (number of receiver cores = total cores - 1)
//   6: core_index      (this core's flat grid index, x*8 + y)
//   7: score base address
//   8: group_mcast_start_x   9: group_mcast_start_y
//   10: group_mcast_end_x    11: group_mcast_end_y
//   12: group_num_dests
//   13: hub0_noc_x   14: hub0_noc_y   (this core's group's two gather/broadcast hubs, ascending
//   15: hub1_noc_x   16: hub1_noc_y    rectangle corners; hub0 is this core on the sender path)
//   17: ranking base address (the row top-k'd when the ranking form drives the selection)
//   18: down_local     (this core's down slot in its expert group; see run_reader_loop)
//   19: shared gate_up base address   20: shared down base address
//   21: layer_table base address (FE_PERSISTENT)
//
// FE_PERSISTENT: one pass of 1.-5. per iteration (see persistent.h). The layer comes from the
// header; its row of the layer table -- [16 header words][E gate_up addresses][E down addresses] --
// supplies the experts' weight addresses, and the hits' addresses are broadcast after their weights
// in cb_bcast (gate_up at num_weights + num_active * batch, down num_active past it).
//
// FE_ROUTER_SHARDED (persistent): the candidates come from the chips' sharded routers, one slot per chip at
// FE_CAND_ADDR (see router_reduce.cpp), one set of slots per requester (FE_NUM_REQUESTERS).
//
// FE_ROUTE_STAGE (persistent, in-op router): the route merge, on a router core's free DM processor -- 1.-3.
// only, ahead of the worker grid, which runs every reader loop (core {0,0} as a plain hub0). It takes the rows the
// control core routes, in order, from the merge ring at FE_MERGE_RING_ADDR (each row's header, kFeHdrRequester naming
// its candidate set), one FE_SEM_MERGE_GO bump per row; it reports no stage ready, so the router row runs on while
// this merge waits for other chips' candidates. The grid still reads the previous row's cb_bcast, so the broadcast
// waits for the control core's FE_SEM_EXPERT_GO bump, one per row that it has started the grid on.

namespace {

constexpr uint32_t kFaceBytes = 512;    // 16x16 face of 2-byte elements
constexpr uint32_t kFaceRowBytes = 32;  // one face row (16 elements)

// Byte offset of element (row, col) inside a 32x32 tile of 2-byte elements. A tile is 4 faces --
// faces 0,1 cover rows 0-15 and faces 2,3 rows 16-31, each face 16 columns wide -- which is how a
// token's row is reached in the topk ids and the score row without untilizing either of them.
FORCE_INLINE uint32_t tile_elem_offset(uint32_t row, uint32_t col) {
    const uint32_t face = ((row >> 4) << 1) + (col >> 4);
    return (face * kFaceBytes) + ((row & 15u) * kFaceRowBytes) + ((col & 15u) * 2u);
}

// Widen bf16 to fp32 (exact: bf16 is a subset). Soft-float on the data-movement RISC-V core, which
// is affordable here because only top_k values per token are ever touched.
FORCE_INLINE float bf16_to_f32(uint16_t v) {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

// Map bf16 bits to an unsigned key with the same order as the values: flipping the sign bit of a
// positive value and every bit of a negative one turns sign-magnitude into a plain unsigned order.
// It agrees with the float compare except that -0 ranks just below +0, and a NaN ranks above +inf
// (positive NaN) or below -inf (negative NaN) instead of comparing false with everything.
FORCE_INLINE uint32_t bf16_order_key(uint16_t v) {
    return (v & 0x8000u) ? (~static_cast<uint32_t>(v) & 0xFFFFu) : (static_cast<uint32_t>(v) | 0x8000u);
}

// Round fp32 to nearest-even bf16, returned widened back to fp32 bits. cb_bcast weight slots are
// consumed by build_routing_scalars as a `>> 16` truncation, so rounding here is what makes the
// delivered weight the correctly-rounded bf16 that a dense caller would have supplied.
FORCE_INLINE uint32_t f32_to_bf16_bits(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
}

}  // namespace

void kernel_main() {
#if defined(FE_IDS_LINKED) && defined(FE_PERSISTENT)
    constexpr bool kIdsLinked = true;
#else
    constexpr bool kIdsLinked = false;
#endif
    constexpr uint32_t num_weights = get_compile_time_arg_val(0);
    constexpr uint32_t num_active = get_compile_time_arg_val(1);
    // FE_SHARED_SLOT (serial path with a shared expert): the always-active shared expert runs as one more expert, id
    // num_weights (its addresses follow the routed experts' in the address tables), in the last of the num_active
    // slots at weight 1 for every row; the routed union gets the slots before it.
#if defined(FE_SHARED_SLOT)
    constexpr uint32_t kSharedSlot = 1u;
#else
    constexpr uint32_t kSharedSlot = 0u;
#endif
    constexpr uint32_t num_routed_slots = num_active - kSharedSlot;
    constexpr uint32_t sentinel = get_compile_time_arg_val(2);
    constexpr uint32_t cb_routing_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_bcast_id = get_compile_time_arg_val(4);
    constexpr uint32_t routing_page_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t bcast_page_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t sem_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_weights_id = get_compile_time_arg_val(8);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(9);
    constexpr uint32_t i_tiles = get_compile_time_arg_val(10);
    constexpr uint32_t gate_up_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t sem_input_id = get_compile_time_arg_val(12);
    constexpr uint32_t cb_input_id = get_compile_time_arg_val(13);
    constexpr uint32_t cb_down_w_id = get_compile_time_arg_val(14);
    constexpr uint32_t cb_act_id = get_compile_time_arg_val(15);
    constexpr uint32_t down_slice_tiles = get_compile_time_arg_val(16);
    constexpr uint32_t down_tile_bytes = get_compile_time_arg_val(17);
    constexpr uint32_t act_tile_bytes = get_compile_time_arg_val(18);
    constexpr uint32_t num_producers = get_compile_time_arg_val(19);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(20);
    constexpr uint32_t sem_bcast_id = get_compile_time_arg_val(21);
    constexpr uint32_t cb_rscalar_id = get_compile_time_arg_val(22);
    constexpr uint32_t down_prefetch = get_compile_time_arg_val(23);
    constexpr uint32_t batch = get_compile_time_arg_val(24);
    constexpr uint32_t experts_block = get_compile_time_arg_val(25);
    constexpr uint32_t gate_up_reserve_tiles = get_compile_time_arg_val(26);
    constexpr uint32_t down_reserve_tiles = get_compile_time_arg_val(27);
    constexpr uint32_t top_k = get_compile_time_arg_val(28);
    constexpr bool index_is_bf16 = get_compile_time_arg_val(29) == 1;
    constexpr uint32_t scaling_bits = get_compile_time_arg_val(30);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(31);
    constexpr uint32_t score_pages = get_compile_time_arg_val(32);
    constexpr uint32_t score_page_bytes = get_compile_time_arg_val(33);
    constexpr uint32_t score_page_stride = get_compile_time_arg_val(34);
    constexpr uint32_t score_l1_offset = get_compile_time_arg_val(35);
    constexpr uint32_t scratch_l1_offset = get_compile_time_arg_val(36);
    constexpr uint32_t bitmap_bytes = get_compile_time_arg_val(37);
    constexpr uint32_t rank_bytes = get_compile_time_arg_val(38);
    // Routing-scalar tile geometry (bf16 tile matching the input's height; width fixed at 32).
    constexpr uint32_t rscalar_tile_h = get_compile_time_arg_val(39);
    constexpr uint32_t rscalar_face_r_dim = get_compile_time_arg_val(40);
    constexpr uint32_t rscalar_num_face_rows = get_compile_time_arg_val(41);
    constexpr uint32_t rscalar_tile_bytes = get_compile_time_arg_val(42);
    constexpr uint32_t cores_per_expert = get_compile_time_arg_val(43);
    constexpr uint32_t shards_per_core = get_compile_time_arg_val(44);
    constexpr uint32_t i_shards_per_core = get_compile_time_arg_val(45);
    constexpr uint32_t num_expert_groups = get_compile_time_arg_val(46);
    constexpr uint32_t sem_reduce_id = get_compile_time_arg_val(47);
    constexpr uint32_t cb_reduce_id = get_compile_time_arg_val(48);
    constexpr bool scores_is_rm = get_compile_time_arg_val(49) == 1;
    // Two-hub gather/broadcast geometry (see `hub_gather_broadcast_block`): the sender core {0,0}
    // is always hub0 of its group.
    constexpr uint32_t split_col = get_compile_time_arg_val(50);
    constexpr uint32_t num_hubs = get_compile_time_arg_val(51);
    // On-device ranking: when `rank_from_scores` is set there is no id tile -- the ids are the top-k
    // of the ranking score row, which lives at `rank_l1_offset` in cb_routing (the score region
    // itself when `ranking_is_scores`, i.e. when the same tensor is ranked on and weighted with).
    constexpr bool rank_from_scores = get_compile_time_arg_val(52) == 1;
    constexpr bool ranking_is_scores = get_compile_time_arg_val(53) == 1;
    constexpr uint32_t rank_pages = get_compile_time_arg_val(54);
    constexpr uint32_t rank_page_bytes = get_compile_time_arg_val(55);
    constexpr uint32_t rank_page_stride = get_compile_time_arg_val(56);
    constexpr uint32_t rank_l1_offset = get_compile_time_arg_val(57);
    constexpr bool ranking_is_rm = get_compile_time_arg_val(58) == 1;

    constexpr auto routing_args = TensorAccessorArgs<59>();
    constexpr auto score_args = TensorAccessorArgs<routing_args.next_compile_time_args_offset()>();
    constexpr auto rank_args = TensorAccessorArgs<score_args.next_compile_time_args_offset()>();
    constexpr auto gate_up_args = TensorAccessorArgs<rank_args.next_compile_time_args_offset()>();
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
    constexpr uint32_t kRouterCtBase = shared_down_args.next_compile_time_args_offset() + 2;
    constexpr bool rank_from_router = get_compile_time_arg_val(kRouterCtBase) == 1;
    constexpr uint32_t num_router_cores = get_compile_time_arg_val(kRouterCtBase + 1);
    constexpr uint32_t router_cand_offset = get_compile_time_arg_val(kRouterCtBase + 2);
    constexpr uint32_t router_cand_slot_bytes = get_compile_time_arg_val(kRouterCtBase + 3);
    constexpr uint32_t sem_router_id = get_compile_time_arg_val(kRouterCtBase + 4);
    SharedExpert shared = shared_expert_args<kSharedCtBase>(get_arg_val<uint32_t>(19), get_arg_val<uint32_t>(20));
#if defined(FE_PERSISTENT)
    constexpr uint32_t addr_table_offset = get_compile_time_arg_val(kRouterCtBase + 5);
    constexpr auto layer_table_args = TensorAccessorArgs<kRouterCtBase + 6>();
    constexpr uint32_t kLayerAddrsOffsetBytes = 16u * 4u;
    constexpr uint32_t kHitGateUpAddrs = num_weights + num_active * batch;
    constexpr uint32_t kHitDownAddrs = kHitGateUpAddrs + num_active;
    const auto layer_table = TensorAccessor(layer_table_args, get_arg_val<uint32_t>(21));
#else
    constexpr uint32_t kHitGateUpAddrs = kGateUpAddrBase;
    constexpr uint32_t kHitDownAddrs = kDownAddrBase;
#endif

    const uint32_t routing_addr = get_arg_val<uint32_t>(0);
    const uint32_t mcast_start_x = get_arg_val<uint32_t>(1);
    const uint32_t mcast_start_y = get_arg_val<uint32_t>(2);
    const uint32_t mcast_end_x = get_arg_val<uint32_t>(3);
    const uint32_t mcast_end_y = get_arg_val<uint32_t>(4);
    const uint32_t num_dests = get_arg_val<uint32_t>(5);
    const uint32_t core_index = get_arg_val<uint32_t>(6);
    const uint32_t score_addr = get_arg_val<uint32_t>(7);
    const uint32_t group_mcast_start_x = get_arg_val<uint32_t>(8);
    const uint32_t group_mcast_start_y = get_arg_val<uint32_t>(9);
    const uint32_t group_mcast_end_x = get_arg_val<uint32_t>(10);
    const uint32_t group_mcast_end_y = get_arg_val<uint32_t>(11);
    const uint32_t group_num_dests = get_arg_val<uint32_t>(12);
    const uint32_t hub0_noc_x = get_arg_val<uint32_t>(13);
    const uint32_t hub0_noc_y = get_arg_val<uint32_t>(14);
    const uint32_t hub1_noc_x = get_arg_val<uint32_t>(15);
    const uint32_t hub1_noc_y = get_arg_val<uint32_t>(16);
    const uint32_t rank_addr = get_arg_val<uint32_t>(17);

    // {0,0} is hub0 of its group (and the only core that also carries the routing computation).
    const ActGatherConfig gather{/*role=*/1u, hub0_noc_x, hub0_noc_y, hub1_noc_x, hub1_noc_y, split_col, num_hubs};

#if defined(FE_ROUTE_STAGE)
    // The router core's other DM processor, router_topk, has the other NoC.
    Noc noc;
#else
    // Pin the expert-id sender to NoC 0; the input broadcaster on {1,0} uses NoC 1. Hub1 of every
    // group runs its reader on NoC 1 so the two hubs' activation multicasts never share a NoC.
    Noc noc(0);
#endif
    const auto routing = TensorAccessor(routing_args, routing_addr);
    (void)routing;    // compiled out of the ranking path
    (void)rank_addr;  // unused in the ids path

    CircularBuffer cb_routing(cb_routing_id);
    CircularBuffer cb_bcast(cb_bcast_id);

    // The row's header: the merge ring entry's in the route merge (FE_ROUTE_STAGE), the core's own otherwise.
    uint32_t hdr_l1 = FE_HDR_ADDR_OR_ZERO;
    auto hdr = [&](uint32_t word) {
        invalidate_l1_cache();
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1)[word];
    };
    (void)hdr;
    auto iteration = [&](uint32_t iter) {
        // ---- 1. Read the routing input + compute expert ids into cb_bcast. ----
        // Pages are placed at the buffer's aligned page stride so each read's L1 destination shares the
        // alignment of the DRAM page it comes from.
        cb_routing.reserve_back(1);
#if defined(FE_PERSISTENT)
        shared.gate_up_addr = hdr(kFeHdrSharedGateUp);
        shared.down_addr = hdr(kFeHdrSharedDown);
        // The layer's expert addresses; the route read's barrier below covers this read too.
        noc.async_read(
            layer_table,
            cb_routing,
            2u * num_weights * 4u,
            {.page_id = hdr(kFeHdrLayer), .offset_bytes = kLayerAddrsOffsetBytes},
            {.offset_bytes = addr_table_offset});
#endif
        {
            DeviceZoneScopedN("FE_ROUTE_READ");
            // One TILE page of ids (B <= 32 rows and top_k <= 16 columns both fit a single 32x32 tile) when
            // the router's ids are the selection source, then the score row (TILE pages or a ROW_MAJOR
            // stick) after it, then, when ranking is a separate tensor, the ranking row. The in-op router
            // reads nothing here: it has no score row (score_pages == 0) and its candidates arrive below.
            if constexpr (!rank_from_scores && !rank_from_router) {
                noc.async_read(routing, cb_routing, routing_page_bytes, {.page_id = 0}, {.offset_bytes = 0});
            }
            const auto scores = TensorAccessor(score_args, score_addr);
            for (uint32_t p = 0; p < score_pages; ++p) {
                noc.async_read(
                    scores,
                    cb_routing,
                    score_page_bytes,
                    {.page_id = p},
                    {.offset_bytes = score_l1_offset + p * score_page_stride});
            }
            // The ranking row is only fetched when it is not the score row itself: ranking and weighting on
            // one buffer (the no-correction-bias case) reads that buffer once, through `scores`, and
            // `rank_l1_offset == score_l1_offset`.
            if constexpr (rank_from_scores && !ranking_is_scores) {
                const auto rankings = TensorAccessor(rank_args, rank_addr);
                for (uint32_t p = 0; p < rank_pages; ++p) {
                    noc.async_read(
                        rankings,
                        cb_routing,
                        rank_page_bytes,
                        {.page_id = p},
                        {.offset_bytes = rank_l1_offset + p * rank_page_stride});
                }
            }
            noc.async_read_barrier();
        }

        cb_bcast.reserve_back(1);
        const uint32_t bcast_l1 = cb_bcast.get_write_ptr();

        const uint32_t routing_l1 = cb_routing.get_write_ptr();
        CoreLocalMem<volatile uint16_t> rw(routing_l1);
        CoreLocalMem<volatile uint32_t> ids(bcast_l1);

        // ids[0..num_weights)                : compacted ascending hit ids, padded (see below).
        // ids[num_weights..+num_active*batch): each hit's per-token routing weights as fp32 bit
        //   patterns (a bf16 value widened), hit-major then token row, for the down-output multiply.
        //
        // A hit is recorded ONCE for the whole batch, so the id list is the deduplicated union of the
        // tokens' selections: experts shared by several tokens are fetched and multiplied once, and the
        // tokens stay distinguishable purely through their weight column (which is zero for the tokens
        // that did not select the expert).
        uint32_t n = 0;
        bool compacted = false;  // FE_MERGE_FAST1: the one-row merge already compacted the hits
        (void)compacted;
        // A `num_weights`-bit bitmap does the dedup and the ascending sort in one pass: setting a
        // bit per selected id collapses duplicates, and walking the words in order then yields the
        // union already sorted, without ever comparing ids against each other.
        constexpr uint32_t bitmap_words = (num_weights + 31u) / 32u;
        CoreLocalMem<volatile uint32_t> bitmap(routing_l1 + scratch_l1_offset);
        // rank[e] is expert e's position in the compacted hit list, so a token can find where to
        // deposit its weight for e without searching the list.
        CoreLocalMem<volatile uint16_t> rank(routing_l1 + scratch_l1_offset + bitmap_bytes);
        // The ids are needed again by the weight pass below, so decode them once here into
        // `sel_ids` (row-major [batch, top_k]) rather than re-reading -- and, for a bf16 producer,
        // re-converting -- them out of the tile.
        CoreLocalMem<volatile uint16_t> sel_ids(routing_l1 + scratch_l1_offset + bitmap_bytes + rank_bytes);
        constexpr uint16_t kDropped = 0xFFFFu;
        // The in-op router's winners carry their scores as fp32 bits, used as the weights: row b's j-th at
        // b * top_k + j (several rows only with the persistent op's sharded router).
        uint32_t router_score_bits[top_k > 0u ? batch * top_k : 1u];

        {
            DeviceZoneScopedN("FE_ROUTE_SELECT");
            for (uint32_t w = 0; w < bitmap_words; ++w) {
                bitmap[w] = 0;
            }
            if constexpr (rank_from_router) {
                constexpr uint32_t slot_words = router_cand_slot_bytes / 4u;
#if defined(FE_ROUTER_SHARDED)
                // The sharded router: merge each chip's slot as it lands, into a running top_k per row, so only the
                // last slot's merge is left once every chip's candidates are in. A slot of a half that is not yet
                // written holds a 0 key in its first triplet (cleared here after each merge and at launch: a real
                // order key is never 0), so the slots with a nonzero key are the ones written or being written;
                // when as many are tagged (in both halves: a chip can be a row ahead) as sem_router has counted
                // past the previous iterations, every tagged one has landed whole. The merge is a strict total
                // order (key, then the lower id), so merging the slots in arrival order picks exactly what the
                // k-way merge in chip order picks, in the same order.
                {
                    DeviceZoneScopedN("FE_ROUTE_CAND_WAIT");
                    constexpr uint32_t kRun = batch * top_k;
                    uint32_t run_key[kRun];
                    uint32_t run_id[kRun];
                    uint32_t run_score[kRun];
                    auto* sem_cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_router_id));
                    // This row's requester's set of slots; the others' may be filling too (chips route rows in
                    // their own orders), and count like this one's.
                    auto* all_sets = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FE_CAND_ADDR);
                    auto* half_cur = all_sets + hdr(kFeHdrRequester) * num_router_cores * slot_words;
                    const uint32_t counted_before = num_router_cores * iter;
                    // A request of fewer rows than the block (persistent.h kFeHdrRows): only its rows are merged (a
                    // native one-row request's slots hold just row 0; the other rows' are stale).
                    invalidate_l1_cache();
                    const uint32_t request_rows = hdr(kFeHdrRows);
                    const uint32_t live_rows = request_rows != 0u && request_rows < batch ? request_rows : batch;
                    uint32_t merged = 0;  // slots of the current half merged so far
                    uint32_t merged_mask = 0;
#if defined(FE_CAND_ACTIVE)
                    // Only the first FE_CAND_ACTIVE slots can hold a pick; the rest are padding's.
                    constexpr uint32_t merge_slots = FE_CAND_ACTIVE;
#else
                    constexpr uint32_t merge_slots = num_router_cores;
#endif
                    while (merged < merge_slots) {
                        invalidate_l1_cache();
#if defined(FE_CAND_FLAG)
                        // FE_CAND_FLAG: a slot is whole once its own flag word is bumped (after its write landed).
                        uint32_t fresh = 0;
                        for (uint32_t c = 0; c < merge_slots; ++c) {
                            if (((merged_mask >> c) & 1u) == 0u && half_cur[c * slot_words + FE_CAND_FLAG] != 0u) {
                                fresh |= 1u << c;
                            }
                        }
                        (void)sem_cand;
                        (void)counted_before;
                        (void)all_sets;
#else
                        const uint32_t counted = *sem_cand - counted_before;
                        uint32_t tagged_mask = 0;
                        uint32_t tagged = 0;
                        for (uint32_t c = 0; c < num_router_cores; ++c) {
                            if (half_cur[c * slot_words] != 0u) {
                                tagged_mask |= 1u << c;
                            }
                        }
                        for (uint32_t c = 0; c < FE_NUM_REQUESTERS * num_router_cores; ++c) {
                            if (all_sets[c * slot_words] != 0u) {
                                ++tagged;
                            }
                        }
                        if (tagged != counted) {
                            continue;
                        }
                        uint32_t fresh = tagged_mask & ~merged_mask;
#endif
                        while (fresh != 0u) {
                            const uint32_t c = static_cast<uint32_t>(__builtin_ctz(fresh));
                            fresh &= fresh - 1u;
#if defined(FE_CAND_LOG)
                            DeviceTimestampedData("CAND_SLOT", c);
#endif
                            const uint32_t base = c * slot_words;
                            // Each row's slot list is best first, so its candidates enter the running top_k (an
                            // insertion) only while they beat the running worst: a slot costs a compare or two per
                            // row once the running lists are full.
                            for (uint32_t b = 0; b < live_rows; ++b) {
                                uint32_t* rk = run_key + b * top_k;
                                uint32_t* ri = run_id + b * top_k;
                                uint32_t* rs = run_score + b * top_k;
                                const uint32_t sb = base + b * top_k * 3u;
                                for (uint32_t j = 0; j < top_k; ++j) {
                                    const uint32_t k = half_cur[sb + 3u * j];
                                    const uint32_t id = half_cur[sb + 3u * j + 1u];
                                    uint32_t p = merged == 0u ? j : top_k;
                                    if (p == top_k) {
                                        if (!(k > rk[top_k - 1u] || (k == rk[top_k - 1u] && id < ri[top_k - 1u]))) {
                                            break;
                                        }
                                        p = top_k - 1u;
                                        while (p > 0u && (k > rk[p - 1u] || (k == rk[p - 1u] && id < ri[p - 1u]))) {
                                            rk[p] = rk[p - 1u];
                                            ri[p] = ri[p - 1u];
                                            rs[p] = rs[p - 1u];
                                            --p;
                                        }
                                    }
                                    rk[p] = k;
                                    ri[p] = id;
                                    rs[p] = half_cur[sb + 3u * j + 2u];
                                }
                            }
                            merged_mask |= 1u << c;
                            ++merged;
                        }
                    }
                    // A layer may pick fewer per row than the op's top_k (persistent.h kFeHdrTopK: the DSpark
                    // drafter's top-3): the rest of each row's list is parked on the sentinel, which the weight
                    // pass skips, so it neither runs nor enters the row's weight normalization.
                    invalidate_l1_cache();
                    const uint32_t layer_k = hdr(kFeHdrTopK);
                    const uint32_t row_k = layer_k != 0u && layer_k < top_k ? layer_k : top_k;
                    // The other rows of a request of fewer rows than the block hold no token, so they select
                    // nothing -- the union is the request's rows' alone.
#if defined(FE_MERGE_FAST1)
                    if constexpr (batch == 1u && top_k <= num_routed_slots) {
                        // One row: its picks are distinct, so the union is the row's ids -- sorted ascending here (an
                        // insertion sort of top_k) with their ranks, in place of the bitmap pass and its compaction.
                        uint32_t hit[top_k > 0u ? top_k : 1u];
                        for (uint32_t j = 0; j < top_k; ++j) {
                            const uint32_t e = run_id[j];
                            router_score_bits[j] = run_score[j];
                            if (j < row_k && e < num_weights) {
                                sel_ids[j] = static_cast<uint16_t>(e);
                                uint32_t p = n;
                                while (p > 0u && hit[p - 1u] > e) {
                                    hit[p] = hit[p - 1u];
                                    --p;
                                }
                                hit[p] = e;
                                ++n;
                            } else {
                                sel_ids[j] = static_cast<uint16_t>(num_weights);
                            }
                        }
#if defined(FE_PERSISTENT)
                        CoreLocalMem<volatile uint32_t> fast_addrs(routing_l1 + addr_table_offset);
#endif
                        for (uint32_t i = 0; i < n; ++i) {
                            const uint32_t e = hit[i];
                            ids[i] = e;
                            rank[e] = static_cast<uint16_t>(i);
#if defined(FE_PERSISTENT)
                            ids[kHitGateUpAddrs + i] = fast_addrs[e];
                            ids[kHitDownAddrs + i] = fast_addrs[num_weights + e];
#endif
                        }
                        compacted = true;
                    } else
#endif
                        for (uint32_t b = 0; b < batch; ++b) {
                            for (uint32_t j = 0; j < top_k; ++j) {
                                if (b >= live_rows) {
                                    router_score_bits[b * top_k + j] = 0u;
                                    sel_ids[b * top_k + j] = static_cast<uint16_t>(num_weights);
                                    continue;
                                }
                                const uint16_t e = static_cast<uint16_t>(run_id[b * top_k + j]);
                                router_score_bits[b * top_k + j] = run_score[b * top_k + j];
                                if (j < row_k && e < num_weights) {
                                    sel_ids[b * top_k + j] = e;
                                    bitmap[e >> 5] |= 1u << (e & 31u);
                                } else {
                                    sel_ids[b * top_k + j] = static_cast<uint16_t>(num_weights);
                                }
                            }
                        }
                    // This requester's set is written next for its next row, which every chip's partials of this
                    // one have to be back for.
                    for (uint32_t c = 0; c < num_router_cores; ++c) {
                        half_cur[c * slot_words] = 0u;
#if defined(FE_CAND_FLAG)
                        half_cur[c * slot_words + FE_CAND_FLAG] = 0u;
#endif
                    }
                }
#else
                {
                    DeviceZoneScopedN("FE_ROUTE_CAND_WAIT");
                    Semaphore<>(sem_router_id).wait_min(num_router_cores * (iter + 1u));
                }
#endif
#if !defined(FE_ROUTER_SHARDED)
                CoreLocalMem<volatile uint32_t> cand(routing_l1 + router_cand_offset);
                // A slot holds each row's top_k in turn (router_reduce.cpp): row b's from triplet b * top_k. Each
                // slot's current head (key, id) is held in registers, so a pick scans those and reloads one head.
                constexpr uint32_t kSlots = num_router_cores > 0u ? num_router_cores : 1u;
                for (uint32_t b = 0; b < batch; ++b) {
                    uint32_t head_key[kSlots];
                    uint32_t head_id[kSlots];
                    uint32_t head[kSlots];
                    for (uint32_t c = 0; c < num_router_cores; ++c) {
                        head[c] = c * slot_words + b * top_k * 3u;
                        head_key[c] = cand[head[c]];
                        head_id[c] = cand[head[c] + 1u];
                    }
                    // Every slot holds a full top_k per row (each router core owns at least 32 >= top_k experts), so
                    // a head never runs off its row within the top_k picks.
                    for (uint32_t j = 0; j < top_k; ++j) {
                        uint32_t best_c = 0;
                        for (uint32_t c = 1; c < num_router_cores; ++c) {
                            if (head_key[c] > head_key[best_c] ||
                                (head_key[c] == head_key[best_c] && head_id[c] < head_id[best_c])) {
                                best_c = c;
                            }
                        }
                        const uint16_t e = static_cast<uint16_t>(head_id[best_c]);
                        router_score_bits[b * top_k + j] = cand[head[best_c] + 2u];
                        sel_ids[b * top_k + j] = e;
                        bitmap[e >> 5] |= 1u << (e & 31u);
                        head[best_c] += 3u;
                        head_key[best_c] = cand[head[best_c]];
                        head_id[best_c] = cand[head[best_c] + 1u];
                    }
                }
#endif
            } else if constexpr (rank_from_scores) {
                // On-device top-k over the ranking row: one ascending scan per token keeping a sorted
                // k-entry running list of (score, id). The row is already resident in cb_routing -- the
                // weighting gathers read it anyway -- so this adds no DRAM traffic, no extra program and no
                // extra synchronization; it runs on the core that has to broadcast the ids regardless, and
                // in place of the id tile's decode. Selecting here is what saves the router a separate
                // `ttnn.topk` launch and the DRAM round-trip of its id output.
                //
                // A score enters only if it beats the current k-th best (strict >), and an equal score goes
                // after the ones already held, so the winner set is deterministic: of equal scores the lower
                // expert id is kept. (topk's own tie-break is unspecified, so a caller that depends on which
                // of several equal winners is kept should use the ids form.)
                //
                // Scores are ranked by bf16_order_key rather than as floats: the scan touches every expert
                // of every token, and float compares are soft-float calls on this core.
                constexpr uint32_t sel_slots = top_k > 0u ? top_k : 1u;
                uint32_t best_score[sel_slots];
                uint16_t best_id[sel_slots];
                for (uint32_t b = 0; b < batch; ++b) {
                    for (uint32_t j = 0; j < top_k; ++j) {
                        best_score[j] = 0;
                        best_id[j] = 0;
                    }
                    for (uint32_t e = 0; e < num_weights; ++e) {
                        // TILE: expert e sits in tile e/32 of the ranking row, column e%32 of token row b
                        // (16x16 faces). ROW_MAJOR decode is a linear [1, E] stick, so score[e] is at e*2.
                        uint32_t off;
                        if constexpr (ranking_is_rm) {
                            off = rank_l1_offset + (b * rank_page_stride) + (e * 2u);
                        } else {
                            off = rank_l1_offset + ((e >> 5) * rank_page_stride) + tile_elem_offset(b, e & 31u);
                        }
                        const uint32_t s = bf16_order_key(rw[off >> 1]);
                        // The first top_k experts always fill their slots (so an all-equal or all -inf row
                        // still yields k distinct ids instead of none); after that the k-th best is the bar.
                        if (e < top_k || s > best_score[top_k - 1u]) {
                            uint32_t p = 0;
                            while (p + 1u < top_k && best_score[p] >= s) {
                                ++p;
                            }
                            for (uint32_t j = top_k - 1u; j > p; --j) {
                                best_score[j] = best_score[j - 1u];
                                best_id[j] = best_id[j - 1u];
                            }
                            best_score[p] = s;
                            best_id[p] = static_cast<uint16_t>(e);
                        }
                    }
                    // The winners land in the same sel_ids/bitmap the ids form fills, so the compaction,
                    // dedup and weight passes below are shared: a top-k over one row cannot repeat an id,
                    // and duplicates ACROSS rows collapse in the bitmap sweep exactly as they do for
                    // router-supplied ids.
                    for (uint32_t j = 0; j < top_k; ++j) {
                        const uint16_t e = best_id[j];
                        sel_ids[b * top_k + j] = e;
                        bitmap[e >> 5] |= 1u << (e & 31u);
                    }
                }
            } else {
                for (uint32_t b = 0; b < batch; ++b) {
                    for (uint32_t j = 0; j < top_k; ++j) {
                        const uint16_t raw = rw[tile_elem_offset(b, j) >> 1];
                        // topk hands over the id as a plain integer; an embedding gather hands over the
                        // same id as the bf16 value it had to be stored as (exact for E <= 256).
                        uint32_t e;
                        if constexpr (index_is_bf16) {
                            e = static_cast<uint32_t>(bf16_to_f32(raw));
                        } else {
                            e = raw;
                        }
                        // An id past the expert count would index off the end of the bitmap and corrupt
                        // L1, so bound it here rather than trusting the producer. A repeat of an id this
                        // same token already picked is dropped too: a table-driven router can hand over
                        // one, and the reference collapses it (it scatters the selection into a one-hot
                        // mask), so counting it twice in the token's sum would not match. Both cases are
                        // parked on the sentinel, which the weight pass then skips.
                        bool drop = e >= num_weights;
                        for (uint32_t p = 0; p < j && !drop; ++p) {
                            drop = sel_ids[b * top_k + p] == e;
                        }
                        if (!drop) {
                            bitmap[e >> 5] |= 1u << (e & 31u);
                        } else {
                            e = num_weights;
                        }
                        sel_ids[b * top_k + j] = static_cast<uint16_t>(e);
                    }
                }
            }
            if (!compacted) {
                DeviceZoneScopedN("FE_ROUTE_COMPACT");
                for (uint32_t w = 0; w < bitmap_words; ++w) {
                    uint32_t word = bitmap[w];
                    while (word != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(word));
                        word &= word - 1u;
                        const uint32_t e = (w << 5) + bit;
                        // A union larger than the caller's bound overflows the fetch loop, which only runs
                        // [0, num_active). Drop the surplus rather than writing past it; an under-sized
                        // num_experts is the caller's error, and it costs those experts' contributions.
                        if (n < num_routed_slots) {
                            ids[n] = e;
                            rank[e] = static_cast<uint16_t>(n);
                        } else {
                            rank[e] = kDropped;
                        }
                        ++n;
                    }
                }
            }
        }

        // Weights: each token's selected scores renormalized to sum to 1 and scaled. Equivalent to
        // the caller-side `scale * (s * mask) / (sum(s * mask) + eps)`, but over the k selected
        // scores instead of an E-wide masked row.
        constexpr float scaling = __builtin_bit_cast(float, scaling_bits);
        constexpr float eps = __builtin_bit_cast(float, eps_bits);
        constexpr uint32_t sel_slots = top_k > 0u ? top_k : 1u;
        // Each row's weights into the weight region (hit-major, then row), zero where the row did not pick the hit.
        auto compute_weights = [&]() {
            for (uint32_t i = 0; i < num_active * batch; ++i) {
                ids[num_weights + i] = 0;
            }
            for (uint32_t b = 0; b < batch; ++b) {
                float sel[sel_slots];
                float sum = 0.0f;
                for (uint32_t j = 0; j < top_k; ++j) {
                    const uint32_t e = sel_ids[b * top_k + j];
                    if (e >= num_weights) {
                        sel[j] = 0.0f;
                        continue;
                    }
                    if constexpr (rank_from_router) {
                        sel[j] = __builtin_bit_cast(float, router_score_bits[b * top_k + j]);
                    } else {
                        // TILE: expert e sits in tile e/32 of the score row, column e%32 of token row b
                        // (16x16 faces). ROW_MAJOR decode is a linear [1, E] stick, so score[e] is at e*2.
                        uint32_t off;
                        if constexpr (scores_is_rm) {
                            off = score_l1_offset + (b * score_page_stride) + (e * 2u);
                        } else {
                            off = score_l1_offset + ((e >> 5) * score_page_stride) + tile_elem_offset(b, e & 31u);
                        }
                        sel[j] = bf16_to_f32(rw[off >> 1]);
                    }
                    sum += sel[j];
                }
                const float inv = scaling / (sum + eps);
                for (uint32_t j = 0; j < top_k; ++j) {
                    const uint32_t e = sel_ids[b * top_k + j];
                    if (e >= num_weights) {
                        continue;
                    }
                    const uint32_t pos = rank[e];
                    if (pos < num_active) {
                        ids[num_weights + pos * batch + b] = f32_to_bf16_bits(sel[j] * inv);
                    }
                }
            }
        };
        {
            DeviceZoneScopedN("FE_ROUTE_WEIGHTS_MCAST");
#if !(defined(FE_ROUTE_STAGE) && FE_GROUP_EXPERTS > 1)
            compute_weights();
#endif

            // `num_active` may over-provision the union (its exact size is data dependent once B > 1, while
            // the program -- and any trace containing it -- is compiled for a fixed expert count). Unused
            // slots inside the loop bound therefore have to be *harmless* rather than merely unread: they
            // name expert 0 (a valid weight address, so the fetch cannot run off the compile-time address
            // table) with an all-zero weight column, contributing nothing to any token. They do cost one
            // redundant weight fetch each, so passing the exact union size is still the fast path.
            // Non-persistent, they also carry kFePadSlot, which tells the readers to skip their weight reads.
            for (uint32_t i = n; i < num_routed_slots; ++i) {
#if defined(FE_PERSISTENT)
                ids[i] = 0;  // the weight region for these slots was zeroed above
#else
                ids[i] = kFePadSlot;  // expert 0, unread; the weight region for these slots was zeroed above
#endif
            }
            if constexpr (kSharedSlot != 0u) {
                // The shared expert: the last slot, weight exactly 1 for every row (not renormalized or scaled).
                ids[num_routed_slots] = num_weights;
                const uint32_t one = f32_to_bf16_bits(1.0f);
                for (uint32_t b = 0; b < batch; ++b) {
                    ids[num_weights + num_routed_slots * batch + b] = one;
                }
            }
#if !defined(FE_PERSISTENT)
            // The persistent op's readers take only the num_active hits, their weights and their addresses, so it skips
            // this (~1 us of stores on the route's critical path).
            for (uint32_t i = (n > num_active ? n : num_active); i < num_weights; ++i) {
                ids[i] = sentinel;  // never read by the fetch loop; keeps the broadcast buffer well defined
            }
#endif
#if defined(FE_PERSISTENT)
            CoreLocalMem<volatile uint32_t> layer_addrs(routing_l1 + addr_table_offset);
            // FE_MERGE_FAST1 wrote the hits' addresses with them; the padding slots (expert 0) still need theirs.
            for (uint32_t i = compacted ? n : 0u; i < num_active; ++i) {
                ids[kHitGateUpAddrs + i] = layer_addrs[ids[i]];
                ids[kHitDownAddrs + i] = layer_addrs[num_weights + ids[i]];
            }
#endif
#if defined(FE_ROUTE_STAGE)
        }
        {
            DeviceZoneScopedN("FE_ROUTE_HOLD");
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_EXPERT_GO)), iter + 1u);
        }
        {
            DeviceZoneScopedN("FE_ROUTE_IDS_MCAST");
#if FE_GROUP_EXPERTS > 1
            // The hit count, for every grid RISC's loops (persistent.h kFeHdrHits): staged in this row's merge ring
            // entry (its own, until the ring comes round), multicast to the grid's header word.
            {
                const uint32_t hits_l1 = hdr_l1 + kFeHdrHits * 4u;
                // At least one per group: a union smaller than the group count (a top-3 drafter block of alike rows)
                // runs its padding slots -- expert 0 at a zero weight, exact zeros in the fold -- rather than
                // leaving a group without an expert, which the grid's loops do not expect.
                const uint32_t union_hits = n < num_active ? n : num_active;
                constexpr uint32_t kMinHits = num_active < num_expert_groups ? num_active : num_expert_groups;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hits_l1) =
                    ((iter + 1u) << 8) | (union_hits > kMinHits ? union_hits : kMinHits);
                fe_store_fence();
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(hits_l1),
                    MulticastEndpoint{},
                    4u,
                    num_dests,
                    {.offset_bytes = 0},
                    {.noc_x_start = mcast_start_x,
                     .noc_y_start = mcast_start_y,
                     .noc_x_end = mcast_end_x,
                     .noc_y_end = mcast_end_y,
                     .addr = FE_HDR_ADDR + kFeHdrHits * 4u},
                    /*linked=*/kIdsLinked);
            }
#endif
#endif

            // ---- 2. Broadcast the ids to all other cores' L1 (same cb_bcast address). ----
            fe_store_fence();
#if defined(FE_PERSISTENT)
            // The persistent op's grid reads only the hits, their weights and their addresses: the page's first
            // num_active words and its tail past the num_weights ids, not the ids in between.
            {
                constexpr uint32_t head_bytes = num_active * 4u;
                constexpr uint32_t tail_offset = num_weights * 4u;
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(bcast_l1),
                    MulticastEndpoint{},
                    head_bytes,
                    num_dests,
                    {.offset_bytes = 0},
                    {.noc_x_start = mcast_start_x,
                     .noc_y_start = mcast_start_y,
                     .noc_x_end = mcast_end_x,
                     .noc_y_end = mcast_end_y,
                     .addr = bcast_l1},
                    /*linked=*/kIdsLinked);
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(bcast_l1 + tail_offset),
                    MulticastEndpoint{},
                    bcast_page_bytes - tail_offset,
                    num_dests,
                    {.offset_bytes = 0},
                    {.noc_x_start = mcast_start_x,
                     .noc_y_start = mcast_start_y,
                     .noc_x_end = mcast_end_x,
                     .noc_y_end = mcast_end_y,
                     .addr = bcast_l1 + tail_offset},
                    /*linked=*/kIdsLinked);
            }
#else
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(bcast_l1),
                MulticastEndpoint{},
                bcast_page_bytes,
                num_dests,
                {.offset_bytes = 0},
                {.noc_x_start = mcast_start_x,
                 .noc_y_start = mcast_start_y,
                 .noc_x_end = mcast_end_x,
                 .noc_y_end = mcast_end_y,
                 .addr = bcast_l1},
                /*linked=*/false);
#endif
            // FE_IDS_LINKED: the multicasts above are linked, so the semaphore's (the same rectangle, next on the NoC)
            // lands after them without waiting here for their acks.
            if constexpr (!kIdsLinked) {
                noc.async_write_barrier();
            }

            // ---- 3. Signal the other cores via the expert-ids-ready semaphore. ----
            Semaphore<> sem(sem_id);
            sem.set(iter + 1u);
            sem.set_multicast(noc, mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, num_dests, /*linked=*/false);
            if constexpr (kIdsLinked) {
                noc.async_write_barrier();
            }
        }
#if defined(FE_ROUTE_STAGE) && FE_GROUP_EXPERTS > 1
        // Several rows: the weights (soft-float, several us for all the rows) come after the ids, which start the
        // grid's weight reads; the grid's writers wait for them on FE_SEM_WEIGHTS to build the weight tiles.
        {
            DeviceZoneScopedN("FE_ROUTE_WEIGHTS_LATE");
            compute_weights();
            fe_store_fence();
            const uint32_t weights_l1 = bcast_l1 + num_weights * 4u;
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(weights_l1),
                MulticastEndpoint{},
                num_active * batch * 4u,
                num_dests,
                {.offset_bytes = 0},
                {.noc_x_start = mcast_start_x,
                 .noc_y_start = mcast_start_y,
                 .noc_x_end = mcast_end_x,
                 .noc_y_end = mcast_end_y,
                 .addr = weights_l1},
                /*linked=*/false);
            noc.async_write_barrier();
            Semaphore<> sem_w(FE_SEM_WEIGHTS);
            sem_w.set(iter + 1u);
            sem_w.set_multicast(
                noc, mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, num_dests, /*linked=*/false);
        }
#endif

#if !defined(FE_ROUTE_STAGE)
        // ---- 4. Publish the activation to this core's compute kernel. ----
#if defined(INPUT_RM_ROWS)
        // Several ROW_MAJOR rows: this core's writer restripes them into cb_input and publishes it.
        (void)sem_input_id;
        (void)cb_input_id;
#elif defined(INPUT_REPLICATED)
        // The activation is a ROW_MAJOR HEIGHT_SHARDED replica this core already holds in L1, with
        // cb_input aliased over its shard: there is no broadcast to wait for and no read to do -- the
        // tiles are already in place, so publishing them is the whole job.
        publish_input(cb_input_id, k_tiles);
        (void)sem_input_id;
#else
        // Wait for the {1,0} input sender's multicast of the DRAM-resident activation row.
        {
            DeviceZoneScopedN("FE_WAIT_INPUT");
            Semaphore<>(sem_input_id).wait(1);
        }
        publish_input(cb_input_id, k_tiles);
#endif

        // ---- 5. Blocked reader loop (leader role): per block, gate_up, gather+broadcast, down. ----
        run_reader_loop(
            noc,
            num_active,
            core_index,
            i_tiles,
            k_tiles,
            gate_up_tile_bytes,
            down_slice_tiles,
            down_tile_bytes,
            act_tile_bytes,
            num_producers,
            cb_bcast_id,
            cb_weights_id,
            cb_down_w_id,
            cb_act_id,
            sem_gather_id,
            sem_bcast_id,
            group_mcast_start_x,
            group_mcast_start_y,
            group_mcast_end_x,
            group_mcast_end_y,
            group_num_dests,
            gate_up_args,
            kHitGateUpAddrs,
            down_args,
            kHitDownAddrs,
            cb_rscalar_id,
            num_weights,
            down_prefetch,
            batch,
            experts_block,
            gate_up_reserve_tiles,
            down_reserve_tiles,
            rscalar_tile_h,
            rscalar_face_r_dim,
            rscalar_num_face_rows,
            rscalar_tile_bytes,
            cores_per_expert,
            shards_per_core,
            i_shards_per_core,
            num_expert_groups,
            gather,
            sem_reduce_id,
            cb_reduce_id,
            get_arg_val<uint32_t>(18),
            shared,
            shared_gate_up_args,
            shared_down_args,
            gate_up_k_shards,
            gate_up_col_shards,
            sem_id,
            iter);
#endif
    };

#if defined(FE_ROUTE_STAGE)
#if defined(FE_ROUTER_SHARDED)
    // Every requester's slots untagged (see the merge): the scratch comes uninitialized.
    auto clear_cand_tags = [&]() {
        auto* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FE_CAND_ADDR);
        for (uint32_t c = 0; c < FE_NUM_REQUESTERS * num_router_cores; ++c) {
            slots[c * (router_cand_slot_bytes / 4u)] = 0u;
#if defined(FE_CAND_FLAG)
            slots[c * (router_cand_slot_bytes / 4u) + FE_CAND_FLAG] = 0u;
#endif
        }
    };
    clear_cand_tags();
#endif
    // The rows the control core routes, one merge ring entry and one FE_SEM_MERGE_GO bump each; the stop is an entry
    // whose layer word is kFeStopLayerWord. No input to consume, no writer and no stage ready to report.
    auto* merge_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_MERGE_GO));
    uint32_t iter = 0;
    for (;; ++iter) {
        {
            DeviceZoneScopedN("FE_ROUTE_GO_WAIT");
            noc_semaphore_wait_min(merge_go, iter + 1u);
        }
        hdr_l1 = FE_MERGE_RING_ADDR + (iter % kFeSourceRing) * kFeHdrWords * 4u;
        if (hdr(kFeHdrLayer) == kFeStopLayerWord) {
            break;
        }
        fe_rewind_cbs();
        iteration(iter);
    }
    // The count starts at zero next launch.
    *merge_go = 0;
#if defined(FE_ROUTER_SHARDED)
    clear_cand_tags();
#endif
#elif defined(FE_PERSISTENT)
    for (uint32_t iter = 0; fe_begin_iteration(iter, cb_input_id, k_tiles, /*has_writer=*/true); ++iter) {
        iteration(iter);
    }
#else
    iteration(0);
#endif
}
