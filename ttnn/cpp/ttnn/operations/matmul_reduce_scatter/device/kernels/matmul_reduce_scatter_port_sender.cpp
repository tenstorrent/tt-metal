// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1): fence_ready + send_block from the PUSHED staging ring
// (perf_experiments/port_push_s1: port_push rebased onto int_s1's cut-through arrivals; adapted from the production
// matmul_reduce_scatter_prefill port sender and fabric_reduce_scatter).
//
// fence_ready: tell the neighbour's opposite port (which writes into this chip) that this chip has started the call,
//   then, if this port sends anything, wait for the same word from the downstream chip and consume it. Landing slots
//   are reused by the next call, so no packet may land before the downstream chip has finished the previous call.
// send_block: the matmul cores push their finished spans into this core's staging ring (R entries of P tiles, at
//   [fin_end - R * P tiles, fin_end): the matmul CBs' address range, unused on a port core) and bump their mailbox
//   slot once the bytes landed. Walking the units in send order (sequence number s = unit * n_c + core index, entry
//   s mod R), the sender takes a unit's cores in the order `any_order` sets (0: list order, waiting for each core's
//   mailbox; 1: the order the pushes land; 2, the default: the lowest-indexed core whose push has landed: list order
//   whenever the pushes are there, never stuck behind one late core while the unit's other pushes, which arrive
//   together, have landed), then sends each span straight from its entry: every packet goes to the same logical core on
//   the downstream chip, into its land-all slot (L1 landing: cb_land base + slot x P tiles) or the scratch page of
//   (core, slot) (DRAM landing). Cut-through arrivals (int_s1, perf_experiments/subunit_arrival): the last packet of
//   EVERY core's span carries a fused increment of that destination core's own arrival counter for stream d (a global
//   semaphore on the matmul cores; this port is its one ordered sender, and a core's spans go out in unit order
//   whatever `any_order` picks inside a unit). With L1 landing the increment is issued without the router's flush:
//   write and increment go to the SAME core and the router's local delivery keeps them on one NoC VC, in order. A DRAM
//   landing keeps the flush. Headers rotate over `group` pre-routed headers; every `group` packets, and before any
//   blocking mailbox wait, the sender flushes (sources and headers left L1) and credits the freed entries: entry of s
//   is next used by sequence s + R, i.e. core (s + R) mod n_c, whose sem_fin_ack[d] it increments (only when that
//   sequence exists, so every credit is consumed within the call). At the end every mailbox slot is restored to 0.
//
// Paired packets (perf_experiments/port_unit_rate, `pair`: L1 landing and two whole spans + 2 counter words fit the
//   fabric's max payload, i.e. P <= 3): a port's unit rate is per PACKET (the router takes ~320 ns per 5-6 KB packet,
//   about the same per 12 KB one: isolated, 4 ports, deepseek_v3_q_a_proj units 7.5-9.8 us at 25 packets), so two
//   landed cores' spans travel in ONE scatter packet: chunks [A's span -> A's land slot, B's span -> B's land slot,
//   B's counter word -> B's stream-d arrival counter, A's counter word -> A's counter] (all writes). A counter word
//   is 16 B whose first uint32 is the core's ABSOLUTE arrival count after this arrival (its stream ordinal + 1: every
//   listed core of a unit's half gets one arrival per unit, so the value is the number of units so far whose mask
//   holds that half): the router writes the chunks in order on one NoC / VC, so each counter word lands after that
//   core's own span (the ordering the fused increment relies on) and the reader's threshold test / re-arm by
//   decrement see the same values as with increments (a global semaphore's 4 B page sits alone in its 16 B aligned
//   L1 unit, so the word's 12 zero bytes overwrite only padding). The payload is assembled in the router slot by the
//   pieces' NoC writes (one when adjacent in the ring) + one 32 B write of the words (prepared once per unit, two
//   buffers by unit parity) + the header, whose fields are written directly (the generic scatter setter costs ~370 ns
//   per packet on BRISC, measured) AFTER the data writes are issued, so the header work overlaps the data's NoC
//   injection. With any_order 2 the pair is the two lowest-indexed landed cores (no fixed partner); when only one has
//   landed it goes alone (the single packet above), so pairing never waits. Isolated (4 ports, same lease):
//   deepseek_v3_q_a_proj units 7.6-9.9 -> 5.6-6.7 us, call 31.4 -> 21.9 us; kimi_k31_q_a_proj_rows 7.4-8.4 -> 5.6-5.9.
//   In the op (same lease, fastest / slowest chip): deepseek_v3_q_a_proj 44.8/47.0 -> 38.4/39.4 us,
//   kimi_k31_q_a_proj_rows 41.7/43.4 -> 34.9/36.0, bit-identical; every P > 3 case unchanged (no pairs). Measured and
//   rejected: general packing of P = 4..6 spans into max-payload packets (two pieces + words): its on-the-fly planner
//   costs ~250 ns per packet on BRISC (glm53_qkv_a_rows units 9.2 -> 10.5 us isolated); prebuilt headers would gain
//   only ~12 % there.
//
// Packed packets (perf_experiments/packet_packing, `pack`: L1 landing, any_order 2; the host sets the bits from
//   the plan's spans): the pair test is per span, not per P. bit 2 (every two spans fit, P <= 3): the pair above,
//   unchanged. bit 0 (some two spans fit, P = 4 with 3 / 4-tile spans): i pairs with the first landed core above it
//   whose span fits (span_a + span_b <= PK tiles, PK = 7 at the max payload with 2 words; look-ahead pk_look landed
//   cores). bit 1 (no two spans fit and three split, glm53_qkv_a_rows: 4 / 5-tile spans): three landed cores A, B, C
//   travel in TWO packets: [A span, B head (h tiles), A += 1 (SEMINC chunk: the router increments A's counter after the
//   two writes, same NoC / VC)] and [B tail, C span, C word, B word] (B's word lands after its tail: the router writes
//   the chunks in order), h = min(span_b - 1, PK - span_a), feasible when span_b - h + span_c <= PK. A counter set by
//   an increment or by an absolute word reads the same (each core's arrivals are ordered). Groups are formed from
//   LANDED cores only (never waits); no landed partner: the fused single packet. Every scatter packet issues its
//   payload writes first and only then computes destinations and writes the header fields (overlapping the injection):
//   the sender is CPU-bound on packed packets (~40 ns per packet of extra work before the payload write measured +3..5
//   % on the P <= 3 cases). Measured in the op (same lease vs the round start, LoudBox, fastest / slowest chip):
//   glm53_q_a_proj_rows 44.39 / 45.91 -> 39.55 / 41.43 us, glm53_qkv_a_rows 49.97 / 50.73 -> 47.07 / 49.30,
//   kimi_k31_qkv_a_rows 47.77 / 49.68 -> 46.83 / 47.28; bit-identical. Fabric header setter bypass (no kernel-lib
//   helper covers fabric sends): `to_noc_unicast_scatter_write` / `to_noc_fused_unicast_scatter_write_atomic_inc`
//   rewrite every command field before the send and cannot patch only the chunk addresses / sizes / encoding of a
//   pre-routed header after the payload write is issued, which is where the time is won.
//
// Runtime args: send_ready, ready_x, ready_y, dst_mesh_id, dst_chip_id, n_cores, n_units, half word x2, core_ctr
// (stream d's per-core counter address), per core [x | y << 8 | half << 16 | i_r << 17 | i_c << 22, k_global], per
// unit [piece | mask << 16, nr | rot << 8 | nc << 16 (half 0), (half 1)] (rot: balanced_blocks, the core column
// taking the piece's first +1 column), per unit slot word (slot half 0 | slot half 1 << 16),
// d | R << 8, then the fabric connection args. Common: scratch addr, ready addr, mailbox addr.
//
// Spans (balanced_blocks, compile arg compact): a core's span is its valid vm x vn tiles, compact (vm * vn, the
// DEST-resident valid-width layout) or at row stride CN ((vm - 1) * CN + vn); vn from the unit's rotated split.
//
// Raw-API note (op_design.md "Helpers considered and rejected"): no kernel-lib helper covers fabric sends.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_args.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_zones.hpp"

namespace mrs_args = matmul_reduce_scatter;

using namespace tt::tt_fabric;

// per-packet step accumulators (data / header / credit): measurement only (host env MRS_PP_FINE=1 with MRS_ZONES=1),
// their timestamps cost ~100 ns per packet, so the plain zoned build leaves them out
#if defined(MRS_PP_FINE)
#define PP_ACC_START(var) MRS_ACC_START(var)
#define PP_ACC_STOP(var) MRS_ACC_STOP(var)
#else
#define PP_ACC_START(var) static_cast<void>(0)
#define PP_ACC_STOP(var) static_cast<void>(0)
#endif

// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t cb_finished = get_named_compile_time_arg_val("cb_finished");
    constexpr uint32_t d_fin = get_named_compile_time_arg_val("d_fin");
    constexpr uint32_t mailbox_stride = get_named_compile_time_arg_val("mailbox_stride");
    constexpr uint32_t sem_ack0 = get_named_compile_time_arg_val("sem_ack0");
    constexpr uint32_t cb_land = get_named_compile_time_arg_val("cb_land");
    constexpr uint32_t P = get_named_compile_time_arg_val("P");
    constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
    constexpr uint32_t pkt_tiles = get_named_compile_time_arg_val("pkt_tiles");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr bool land_dram = get_named_compile_time_arg_val("land_dram") != 0;
    constexpr uint32_t n_land_slots = get_named_compile_time_arg_val("n_land_slots");
    constexpr bool inc_flush = land_dram;  // see the file header: L1 landing needs no router flush before the increment
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t num_headers = group;
    constexpr uint32_t max_cores = get_named_compile_time_arg_val("max_cores");
    // 0: core-list order; 1: the order the pushes land (rotating scan); 2: the lowest-indexed landed core first
    constexpr uint32_t any_order = get_named_compile_time_arg_val("any_order");
#ifdef MRS_ABLATE_FABRIC
    constexpr uint32_t pack = 0;  // the ablation keeps the op's per-core packet count (one tile each)
#else
    // packed packets (file header): bit 0 span-fit pairs, bit 1 triples, bit 2 all pairs fit; host-set, any_order 2
    constexpr uint32_t pack = (any_order == 2 && !land_dram) ? get_named_compile_time_arg_val("pack") : 0;
#endif
    constexpr bool pair = pack != 0;           // the counter-word buffers + router-side NoC address words
    constexpr bool pk_pair = (pack & 1) != 0;  // some two spans fit one packet
    constexpr bool pk_triple = (pack & 2) != 0;
    constexpr bool pk_all = (pack & 4) != 0;  // every two spans fit: the original pair selection, no span checks
    // s1fix stream (bit 3, Linear): the landed spans as one stream cut into PK-tile packets [D0, D1?, W0, W1?]: D0 the
    // rest of a core (it completes), D1 the next core's head or whole span; each completed core's word follows
    constexpr bool pk_stream = (pack & 8) != 0;
    constexpr uint32_t PK = get_named_compile_time_arg_val("pk_tiles");      // data tiles per packet with 2 words
    constexpr uint32_t pk_look = get_named_compile_time_arg_val("pk_look");  // landed cores examined for a partner
    // triple packet 1 signals A by a SEMINC chunk (+1, no counter-word write) instead of A's absolute word
    constexpr bool pk_seminc = get_named_compile_time_arg_val("pk_seminc") != 0;
    constexpr uint32_t WORD = 16;  // counter word: 16 B chunk, the absolute count in its first uint32
    // balanced_blocks: a span is the core's valid vm x vn tiles, compact (vw) or at row stride CN; the unit's column
    // remainder starts at core column rot (unit word bits 8..15)
    constexpr bool compact = get_named_compile_time_arg_val("compact") != 0;
    [[maybe_unused]] constexpr auto scratch_args = TensorAccessorArgs<0>();

    // L1 landing: cb_land is defined on this port core too, at the matmul cores' address (same on every chip)
    const uint32_t land_addr = land_dram ? 0 : get_write_ptr(cb_land);
    using namespace mrs_args::port_rt;
    const uint32_t scratch_addr = get_common_arg_val<uint32_t>(mrs_args::port_common::SCRATCH_ADDR);
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(mrs_args::port_common::READY_ADDR);
    const uint32_t mailbox_base = get_common_arg_val<uint32_t>(mrs_args::port_common::MAILBOX_ADDR);
    const uint32_t send_ready = get_arg_val<uint32_t>(SEND_READY);
    const uint32_t ready_x = get_arg_val<uint32_t>(READY_X);
    const uint32_t ready_y = get_arg_val<uint32_t>(READY_Y);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(DST_MESH_ID));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(DST_CHIP_ID));
    const uint32_t num_cores = get_arg_val<uint32_t>(N_CORES);
    const uint32_t num_units = get_arg_val<uint32_t>(N_UNITS);
    const uint32_t half_word[2] = {get_arg_val<uint32_t>(HALF_WORD0), get_arg_val<uint32_t>(HALF_WORD1)};
    const uint32_t core_ctr =
        get_arg_val<uint32_t>(CORE_CTR);  // downstream cores' stream-d arrival counter (L1 address)
    constexpr uint32_t cores_idx = CORES;
    const uint32_t units_idx = cores_idx + WORDS_PER_CORE * num_cores;
    const uint32_t slots_idx = units_idx + WORDS_PER_UNIT * num_units;
    const uint32_t ring_word = get_arg_val<uint32_t>(slots_idx + num_units);
    const uint32_t d = ring_word & 0xFF;
    const uint32_t R = ring_word >> 8;
    size_t arg = slots_idx + num_units + 1;  // fabric connection args follow

    if (num_units == 0 && !send_ready) {
        return;
    }
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    // pair: the unit's counter words (two pool entries by unit parity: NoC-readable L1) and each listed core's
    // router-side NoC address high word (the header's chunk addresses = hi << 32 | L1 address)
    volatile tt_l1_ptr uint32_t* words[2] = {nullptr, nullptr};
    uint32_t hi[pair ? max_cores : 1];
    if constexpr (pair) {
        for (uint32_t b = 0; b < 2; ++b) {
            words[b] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(PacketHeaderPool::allocate_header());
            for (uint32_t j = 0; j < 20; ++j) {
                words[b][j] = 0;
            }
        }
        for (uint32_t i = 0; i < num_cores; ++i) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * i);
            hi[i] =
                static_cast<uint32_t>(safe_get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, 0, edm_to_local_chip_noc) >> 32);
        }
    }
    conn.open();

    // fence_ready
    {
        MaybeDeviceZoneScope("ps_fence");
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        if (num_units > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
    }

    // send_block from the pushed staging ring
    // cb_finished is defined on this port core too, at the matmul cores' address (same on every chip)
    const uint32_t fin_end = get_write_ptr(cb_finished) + d_fin * slot_bytes;
    const uint32_t stage_lo = fin_end - R * slot_bytes;
    const uint32_t total = num_units * num_cores;  // sequence numbers (every unit covers every listed core)
    const uint32_t credit_off = get_semaphore(sem_ack0 + d);
    uint32_t pend[max_cores];  // fully sent sequences not credited yet (in send order)
    uint32_t n_pend = 0;
    uint32_t pk = 0;  // packets since the last flush
    uint32_t h = 0;
    MRS_ACC(acc_mbox);   // no listed core of the unit has pushed (its piece is not finished yet)
    MRS_ACC(acc_slot);   // waiting for a free fabric write slot (link / router back-pressure)
    MRS_ACC(acc_flush);  // flush before crediting entries / reusing headers
    MRS_ACC(acc_dat);    // packet data write issue (single: data + header + credit)
    MRS_ACC(acc_hdr);    // header build (+ words and header write issue on scatter packets)
    MRS_ACC(acc_cred);   // router credit (scatter packets)
    MRS_ACC(acc_npk);    // packets (a count, zones only)
    // flush (sources + headers of the in-flight packets left L1), then credit every fully sent sequence's entry to the
    // core that uses it next. Per core the credits go out in unit order (units are sent one after the other).
    auto release = [&]() {
        MRS_ACC_START(acc_flush);
        noc_async_writes_flushed();
        MRS_ACC_STOP(acc_flush);
        pk = 0;
        for (uint32_t j = 0; j < n_pend; ++j) {
            const uint32_t t = pend[j] + R;
            if (t < total) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * (t % num_cores));
                noc_semaphore_inc(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, credit_off), 1);
            }
        }
        n_pend = 0;
    };
    auto mbox_of = [&](uint32_t i) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + i * mailbox_stride);
    };
    // per unit: each half's span split (split(n, k, i).n = n / k + (i < n % k)), so a core's span costs no division
    uint32_t sp_base[2][2] = {{0, 0}, {0, 0}}, sp_rem[2][2] = {{0, 0}, {0, 0}};  // [half][rows / cols]
    uint32_t sp_rot[2] = {0, 0}, sp_ncol[2] = {1, 1};
    uint32_t e_base = 0;  // staging entry of the unit's sequence un * n_c (mod R)
    // s1fix remainder fold: a core's span ends at its last main or remainder tile (mrs::fold_span)
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    auto span_of = [&](uint32_t cw) {
        const uint32_t hf = (cw >> 16) & 0x1;
        const uint32_t vm = sp_base[hf][0] + (((cw >> 17) & 0x1F) < sp_rem[hf][0] ? 1u : 0u);
        if constexpr (fold) {
            const uint32_t ncol = sp_ncol[hf], q = sp_base[hf][1], e = sp_rem[hf][1];
            uint32_t s = (vm - 1) * CN + q;
            if (e != 0) {
                const uint32_t ic = (cw >> 22) & 0x1F;
                uint32_t j = 0;
                mrs::Range g = mrs::split(ncol, e, 0);
                while (ic >= g.off + g.n) {
                    ++j;
                    g = mrs::split(ncol, e, j);
                }
                const mrs::Range rr = mrs::split(vm, g.n, ic - g.off);
                if (rr.n != 0) {
                    const uint32_t r = (rr.off + rr.n - 1) * CN + q + 1;
                    s = r > s ? r : s;
                }
            }
            return s;
        }
        uint32_t v = ((cw >> 22) & 0x1F) + sp_ncol[hf] - sp_rot[hf];
        v = v >= sp_ncol[hf] ? v - sp_ncol[hf] : v;
        const uint32_t vn = sp_base[hf][1] + (v < sp_rem[hf][1] ? 1u : 0u);
        return compact ? vm * vn : (vm - 1) * CN + vn;
    };
    auto entry_of = [&](uint32_t i) {
        uint32_t e = e_base + i;
        while (e >= R) {
            e -= R;
        }
        return stage_lo + e * slot_bytes;
    };
    // send core i's span of unit un (its push has landed); its last packet carries the destination core's own
    // arrival increment (cut-through arrivals)
    auto send_core = [&](uint32_t un, uint32_t i, uint32_t slot_word) {
        const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * i);
        const uint32_t hf = (cw >> 16) & 0x1;
        const uint32_t span = span_of(cw);
        const uint32_t n_pkts = (span + pkt_tiles - 1) / pkt_tiles;
        const uint32_t slot = hf ? (slot_word >> 16) : (slot_word & 0xFFFF);
        const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
        uint64_t dst_base;
        if constexpr (land_dram) {
            const auto scratch = TensorAccessor(scratch_args, scratch_addr, slot_bytes);
            const uint32_t k_global = get_arg_val<uint32_t>(cores_idx + 2 * i + 1);
            dst_base = scratch.get_noc_addr(k_global * n_land_slots + slot, 0, 0);
        } else {
            dst_base = get_noc_addr(x, y, land_addr + slot * slot_bytes);
        }
        const uint32_t seq = un * num_cores + i;
        const uint32_t src0 = entry_of(i);
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t n = (span - k * pkt_tiles) < pkt_tiles ? (span - k * pkt_tiles) : pkt_tiles;
#ifdef MRS_ABLATE_FABRIC  // perf ablation: one tile per packet, same packet count and increments
            const uint32_t bytes = tile_bytes;
#else
            const uint32_t bytes = n * tile_bytes;
#endif
            const uint64_t dst = dst_base + k * pkt_bytes;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            h = (h + 1 == num_headers) ? 0 : h + 1;
            PP_ACC_START(acc_hdr);
            if (k + 1 == n_pkts) {  // this core's last packet: bump its own arrival counter
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, get_noc_addr(x, y, core_ctr), 1, inc_flush}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            PP_ACC_STOP(acc_hdr);
            MRS_ACC_START(acc_slot);
            conn.wait_for_empty_write_slot();
            MRS_ACC_STOP(acc_slot);
            PP_ACC_START(acc_dat);
            conn.send_current_slot_non_blocking(src0 + k * pkt_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
            PP_ACC_STOP(acc_dat);
#if defined(MRS_ZONES)
            acc_npk.sum += 1;
#endif
            if (k + 1 == n_pkts) {
                pend[n_pend++] = seq;
            }
            if (++pk == group || n_pend + 2 > max_cores) {
                release();  // headers about to be reused
            }
        }
    };
    // packed scatter packets, in two steps so the header work overlaps the payload's NoC injection (as the original
    // pair path): scatter_data waits for a router slot and issues the payload pieces [src0, b0][src1, b1] (one write
    // when adjacent in the staging ring); the caller then computes the destinations and scatter_head writes the header
    // fields, the counter words (wb bytes of the unit's word buffer at woff), the header and the router credit.
    uint32_t wsrc = 0;  // the unit's counter words: [v0][v0][v1][v1][v0] (v_hf = half hf's absolute count)
    auto scatter_data = [&](uint32_t src0, uint32_t b0, uint32_t src1, uint32_t b1) {
        MRS_ACC_START(acc_slot);
        conn.wait_for_empty_write_slot();
        MRS_ACC_STOP(acc_slot);
        const uint64_t slot_noc = get_noc_addr(conn.edm_noc_x, conn.edm_noc_y, conn.edm_buffer_addr, noc_index);
        const uint64_t wr = slot_noc + sizeof(PACKET_HEADER_TYPE);
        PP_ACC_START(acc_dat);
        if (src0 + b0 == src1) {  // adjacent in the staging ring: one write
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(src0, wr, b0 + b1, noc_index);
        } else {
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(src0, wr, b0, noc_index);
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(src1, wr + b0, b1, noc_index);
        }
        PP_ACC_STOP(acc_dat);
        return slot_noc;
    };
    // cc chunks [d0 <- b0, d1 <- b1, d2 (, d3) <- counter words]; seminc (cc 3): d2 += 1 instead, no word payload
    auto scatter_head = [&](uint64_t slot_noc,
                            uint32_t b0,
                            uint32_t b1,
                            uint32_t woff,
                            uint32_t wb,
                            uint64_t d0,
                            uint64_t d1,
                            uint64_t d2,
                            uint64_t d3,
                            uint32_t cc,
                            bool seminc) {
        PP_ACC_START(acc_hdr);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
        h = (h + 1 == num_headers) ? 0 : h + 1;
        constexpr uint8_t enc_w =
            expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
        constexpr uint8_t enc_i = static_cast<uint8_t>(
            (enc_w & ~(NOC_SCATTER_CHUNK_ENCODING_MASK << (2 * NOC_SCATTER_CHUNK_ENCODING_BITS))) |
            (NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_NO_FLUSH << (2 * NOC_SCATTER_CHUNK_ENCODING_BITS)));
        volatile auto& sc = hdr->command_fields.unicast_scatter_write;
        sc.noc_address[0] = d0;
        sc.noc_address[1] = d1;
        sc.noc_address[2] = d2;
        sc.noc_address[3] = d3;
        sc.chunk_size[0] = static_cast<uint16_t>(b0);
        sc.chunk_size[1] = static_cast<uint16_t>(b1);
        sc.chunk_size[2] = static_cast<uint16_t>(seminc ? 1 : WORD);
        sc.chunk_count = static_cast<uint8_t>(cc);
        sc.chunk_encoding = seminc ? enc_i : enc_w;
        hdr->payload_size_bytes = static_cast<uint16_t>(b0 + b1 + wb);
        hdr->noc_send_type = NOC_UNICAST_SCATTER_WRITE;
        const uint64_t wr = slot_noc + sizeof(PACKET_HEADER_TYPE);
        if (wb != 0) {
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(wsrc + woff, wr + b0 + b1, wb, noc_index);
        }
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
            reinterpret_cast<uint32_t>(hdr), slot_noc, sizeof(PACKET_HEADER_TYPE), noc_index);
        PP_ACC_STOP(acc_hdr);
        PP_ACC_START(acc_cred);
        fabric_detail::update_credits_and_slots<false>(&conn);
        PP_ACC_STOP(acc_cred);
#if defined(MRS_ZONES)
        acc_npk.sum += 1;
#endif
    };
    auto land_of = [&](uint32_t hf, uint32_t slot_word) {
        return land_addr + (hf ? (slot_word >> 16) : (slot_word & 0xFFFF)) * slot_bytes;
    };
    // [B's word][A's word] in the unit's word buffer: offset 0 (h0 h0), 16 (h0 h1), 32 (h1 h1), 48 (h1 h0)
    auto woff2 = [](uint32_t hf_first, uint32_t hf_second) {
        return hf_first ? (hf_second ? 32u : 48u) : (hf_second ? 16u : 0u);
    };
    auto after_packet = [&]() {
        if (++pk == group || n_pend + 3 > max_cores) {
            release();  // headers / word buffers about to be reused
        }
    };
    // pair: cores a and b of unit un (both pushes landed, spans ba + bb bytes fit) in one scatter packet
    // [A span, B span, B word, A word] (file header)
    auto send_pair = [&](uint32_t un,
                         uint32_t a,
                         uint32_t b,
                         uint32_t cwa,
                         uint32_t cwb,
                         uint32_t ba,
                         uint32_t bb,
                         uint32_t slot_word) {
        const uint64_t sn = scatter_data(entry_of(a), ba, entry_of(b), bb);
        // destinations while the data injects
        const uint32_t hfa = (cwa >> 16) & 0x1, hfb = (cwb >> 16) & 0x1;
        const uint64_t ha = static_cast<uint64_t>(hi[a]) << 32;
        const uint64_t hb = static_cast<uint64_t>(hi[b]) << 32;
        scatter_head(
            sn,
            ba,
            bb,
            woff2(hfb, hfa),
            2 * WORD,
            ha | land_of(hfa, slot_word),
            hb | land_of(hfb, slot_word),
            hb | core_ctr,
            ha | core_ctr,
            4,
            false);
        pend[n_pend++] = un * num_cores + a;
        pend[n_pend++] = un * num_cores + b;
        after_packet();
    };
    // triple (measured, off by default): cores a, b, c of unit un (all landed) in two packets
    // [A, B head (hh tiles), A word | A += 1] and [B tail, C, C word, B word]
    auto send_triple = [&](uint32_t un,
                           uint32_t a,
                           uint32_t b,
                           uint32_t c,
                           uint32_t cwa,
                           uint32_t cwb,
                           uint32_t cwc,
                           uint32_t ba,
                           uint32_t bb,
                           uint32_t bc,
                           uint32_t hh,
                           uint32_t slot_word) {
        const uint32_t bh = hh * tile_bytes;
        const uint32_t srcb = entry_of(b);
        const uint64_t sn1 = scatter_data(entry_of(a), ba, srcb, bh);
        const uint32_t hfa = (cwa >> 16) & 0x1, hfb = (cwb >> 16) & 0x1, hfc = (cwc >> 16) & 0x1;
        const uint64_t ha = static_cast<uint64_t>(hi[a]) << 32;
        const uint64_t hb = static_cast<uint64_t>(hi[b]) << 32;
        const uint32_t lb = land_of(hfb, slot_word);
        scatter_head(
            sn1,
            ba,
            bh,
            hfa ? 32u : 0u,
            pk_seminc ? 0u : WORD,
            ha | land_of(hfa, slot_word),
            hb | lb,
            ha | core_ctr,
            0,
            3,
            pk_seminc);
        pend[n_pend++] = un * num_cores + a;
        after_packet();
        const uint64_t sn2 = scatter_data(srcb + bh, bb - bh, entry_of(c), bc);
        const uint64_t hc = static_cast<uint64_t>(hi[c]) << 32;
        scatter_head(
            sn2,
            bb - bh,
            bc,
            woff2(hfc, hfb),
            2 * WORD,
            hb | (lb + bh),
            hc | land_of(hfc, slot_word),
            hc | core_ctr,
            hb | core_ctr,
            4,
            false);
        pend[n_pend++] = un * num_cores + b;
        pend[n_pend++] = un * num_cores + c;
        after_packet();
    };
    uint32_t units_of_half[2] = {0, 0};  // pair: units so far (incl. this one) whose mask holds the half
    for (uint32_t un = 0; un < num_units; ++un) {
        MaybeDeviceZoneScope("ps_unit");
        const uint32_t uw = get_arg_val<uint32_t>(units_idx + 3 * un);
        const uint32_t mask = uw >> 16;
        const uint32_t slot_word = get_arg_val<uint32_t>(slots_idx + un);
        for (uint32_t hf = 0; hf < 2; ++hf) {
            const uint32_t nrnc = get_arg_val<uint32_t>(units_idx + 3 * un + 1 + hf);
            const uint32_t nrow = half_word[hf] & 0xFF, ncol = (half_word[hf] >> 8) & 0xFF;
            if (nrow > 0 && ncol > 0) {
                sp_base[hf][0] = (nrnc & 0xFF) / nrow;
                sp_rem[hf][0] = (nrnc & 0xFF) - sp_base[hf][0] * nrow;
                sp_rot[hf] = (nrnc >> 8) & 0xFF;
                sp_ncol[hf] = ncol;
                sp_base[hf][1] = (nrnc >> 16) / ncol;
                sp_rem[hf][1] = (nrnc >> 16) - sp_base[hf][1] * ncol;
            }
        }
        e_base = (un * num_cores) % R;
        if constexpr (pair) {
            units_of_half[0] += mask & 1;
            units_of_half[1] += (mask >> 1) & 1;
            volatile tt_l1_ptr uint32_t* w = words[un & 1];
            noc_async_writes_flushed();  // the buffer's last readers (unit un - 2's packets) left L1
            const uint32_t v0 = units_of_half[0], v1 = units_of_half[1];
            w[0] = v0;
            w[4] = v0;
            w[8] = v1;
            w[12] = v1;
            w[16] = v0;
            wsrc = reinterpret_cast<uint32_t>(w);
        }
        // this unit's cores (every listed core whose half is in the unit), as a bit set
        uint64_t todo = 0;
        uint32_t left = 0;
        for (uint32_t i = 0; i < num_cores; ++i) {
            if ((mask >> ((get_arg_val<uint32_t>(cores_idx + 2 * i) >> 16) & 0x1)) & 1) {
                todo |= uint64_t(1) << i;
                ++left;
            }
        }
        if constexpr (pk_stream) {
            uint32_t nd = 0, ns = 0, room = PK * tile_bytes;
            uint32_t s_src[2] = {0, 0}, s_b[2] = {0, 0}, s_core[2] = {0, 0}, s_hf[2] = {0, 0};
            uint64_t s_dst[2] = {0, 0};
            auto close = [&]() {
                const uint32_t src1 = nd == 2 ? s_src[1] : s_src[0] + s_b[0];
                const uint32_t b1 = nd == 2 ? s_b[1] : 0;
                const uint64_t sn = scatter_data(s_src[0], s_b[0], src1, b1);
                const uint64_t c0 = (static_cast<uint64_t>(hi[s_core[0]]) << 32) | core_ctr;
                if (ns == 2) {
                    const uint64_t c1 = (static_cast<uint64_t>(hi[s_core[1]]) << 32) | core_ctr;
                    scatter_head(
                        sn, s_b[0], b1, woff2(s_hf[0], s_hf[1]), 2 * WORD, s_dst[0], s_dst[1], c0, c1, 4, false);
                } else if (nd == 2) {
                    scatter_head(sn, s_b[0], b1, s_hf[0] ? 32u : 0u, WORD, s_dst[0], s_dst[1], c0, 0, 3, false);
                } else {
                    scatter_head(sn, s_b[0], 0, s_hf[0] ? 32u : 0u, WORD, s_dst[0], c0, 0, 0, 2, false);
                }
                for (uint32_t q = 0; q < ns; ++q) {
                    pend[n_pend++] = un * num_cores + s_core[q];
                }
                nd = 0;
                ns = 0;
                room = PK * tile_bytes;
                after_packet();
            };
            while (left > 0) {
                bool waiting = false;
                uint32_t i = 0;
                for (;;) {
                    invalidate_l1_cache();
                    uint64_t t = todo;
                    bool found = false;
                    while (t != 0) {
                        const uint32_t j = __builtin_ctzll(t);
                        t &= t - 1;
                        if (*mbox_of(j) >= un + 1) {
                            i = j;
                            found = true;
                            break;
                        }
                    }
                    if (found) {
                        break;
                    }
                    if (!waiting) {  // nothing landed: send the open packet, never hold credits while waiting
                        if (nd > 0) {
                            close();
                        }
                        if (n_pend > 0) {
                            release();
                        }
                        MRS_ACC_START(acc_mbox);
                        waiting = true;
                    }
                }
                if (waiting) {
                    MRS_ACC_STOP(acc_mbox);
                }
                todo &= ~(uint64_t(1) << i);
                --left;
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * i);
                const uint32_t hf = (cw >> 16) & 0x1;
                const uint32_t sb = span_of(cw) * tile_bytes;
                const uint32_t src = entry_of(i);
                const uint64_t dst = (static_cast<uint64_t>(hi[i]) << 32) | land_of(hf, slot_word);
                uint32_t off = 0;
                while (off < sb) {
                    const uint32_t n = (sb - off) < room ? (sb - off) : room;
                    s_src[nd] = src + off;
                    s_dst[nd] = dst + off;
                    s_b[nd] = n;
                    ++nd;
                    off += n;
                    room -= n;
                    if (off == sb) {
                        s_core[ns] = i;
                        s_hf[ns] = hf;
                        ++ns;
                    }
                    if (room == 0 || nd == 2) {
                        close();
                    }
                }
            }
            if (nd > 0) {
                close();
            }
        } else if constexpr (any_order == 2) {
            // the lowest-indexed core whose push has landed first: core order whenever the pushes are there (credits
            // go back in that order), never blocked behind one late core while others have landed (the pushes of a
            // unit arrive together, in no particular order)
            while (left > 0) {
                bool waiting = false;
                uint32_t i = 0;
                uint64_t t = 0;
                for (;;) {
                    invalidate_l1_cache();
                    t = todo;
                    bool found = false;
                    while (t != 0) {
                        const uint32_t j = __builtin_ctzll(t);
                        t &= t - 1;
                        if (*mbox_of(j) >= un + 1) {
                            i = j;
                            found = true;
                            break;
                        }
                    }
                    if (found) {
                        break;
                    }
                    if (!waiting) {  // nothing landed yet: never hold credits while waiting
                        if (n_pend > 0) {
                            release();
                        }
                        MRS_ACC_START(acc_mbox);
                        waiting = true;
                    }
                }
                if (waiting) {
                    MRS_ACC_STOP(acc_mbox);
                }
                todo &= ~(uint64_t(1) << i);
                --left;
                if constexpr (pk_all) {
                    // every two spans fit (P <= 3 at the max payload): the partner is the next landed core above i
                    // (t holds the unscanned cores above i); none: i alone
                    bool paired = false;
                    while (t != 0) {
                        const uint32_t j = __builtin_ctzll(t);
                        t &= t - 1;
                        if (*mbox_of(j) >= un + 1) {
                            todo &= ~(uint64_t(1) << j);
                            --left;
                            const uint32_t cwa = get_arg_val<uint32_t>(cores_idx + 2 * i);
                            const uint32_t cwb = get_arg_val<uint32_t>(cores_idx + 2 * j);
                            send_pair(
                                un, i, j, cwa, cwb, span_of(cwa) * tile_bytes, span_of(cwb) * tile_bytes, slot_word);
                            paired = true;
                            break;
                        }
                    }
                    if (paired) {
                        continue;
                    }
                } else if constexpr (pair) {
                    // a partner: the first landed core above i whose span fits with i's (look-ahead pk_look landed
                    // cores); else, triples on, the first two landed cores above i if they split feasibly; else i
                    // alone. Only landed cores: never waits.
                    const uint32_t cwi = get_arg_val<uint32_t>(cores_idx + 2 * i);
                    const uint32_t si = span_of(cwi);
                    uint32_t j1 = 0xFF, j2 = 0xFF, s1 = 0, s2 = 0, seen = 0;
                    bool sent = false;
                    while (t != 0) {
                        const uint32_t j = __builtin_ctzll(t);
                        t &= t - 1;
                        if (*mbox_of(j) < un + 1) {
                            continue;
                        }
                        const uint32_t cwj = get_arg_val<uint32_t>(cores_idx + 2 * j);
                        const uint32_t sj = span_of(cwj);
                        if constexpr (pk_pair) {
                            if (si + sj <= PK) {
                                todo &= ~(uint64_t(1) << j);
                                --left;
                                send_pair(un, i, j, cwi, cwj, si * tile_bytes, sj * tile_bytes, slot_word);
                                sent = true;
                                break;
                            }
                        }
                        if (j1 == 0xFF) {
                            j1 = j;
                            s1 = sj;
                        } else if (j2 == 0xFF) {
                            j2 = j;
                            s2 = sj;
                        }
                        if (++seen >= pk_look) {
                            break;
                        }
                    }
                    if (sent) {
                        continue;
                    }
                    if constexpr (pk_triple) {
                        if (j2 != 0xFF) {
                            const uint32_t hh = (s1 - 1) < (PK - si) ? (s1 - 1) : (PK - si);
                            if (hh >= 1 && s1 - hh + s2 <= PK) {
                                todo &= ~((uint64_t(1) << j1) | (uint64_t(1) << j2));
                                left -= 2;
                                send_triple(
                                    un,
                                    i,
                                    j1,
                                    j2,
                                    cwi,
                                    get_arg_val<uint32_t>(cores_idx + 2 * j1),
                                    get_arg_val<uint32_t>(cores_idx + 2 * j2),
                                    si * tile_bytes,
                                    s1 * tile_bytes,
                                    s2 * tile_bytes,
                                    hh,
                                    slot_word);
                                continue;
                            }
                        }
                    }
                }
                send_core(un, i, slot_word);
            }
        } else if constexpr (any_order == 1) {
            // send the unit's spans in the order their pushes land (the cores finish together and push at once)
            uint32_t i = 0;
            while (left > 0) {
                uint32_t scanned = 0;
                bool waiting = false;
                invalidate_l1_cache();
                while (!(((todo >> i) & 1) && *mbox_of(i) >= un + 1)) {
                    i = (i + 1 == num_cores) ? 0 : i + 1;
                    if (++scanned == num_cores) {  // nothing landed yet: never hold credits while waiting
                        if (!waiting) {
                            if (n_pend > 0) {
                                release();
                            }
                            MRS_ACC_START(acc_mbox);
                            waiting = true;
                        }
                        scanned = 0;
                        invalidate_l1_cache();
                    }
                }
                if (waiting) {
                    MRS_ACC_STOP(acc_mbox);
                }
                todo &= ~(uint64_t(1) << i);
                --left;
                send_core(un, i, slot_word);
            }
        } else {
            for (uint32_t i = 0; i < num_cores; ++i) {
                if (!((todo >> i) & 1)) {
                    continue;
                }
                --left;
                volatile tt_l1_ptr uint32_t* mbox = mbox_of(i);
                invalidate_l1_cache();
                if (*mbox < un + 1) {
                    release();  // never hold credits while blocking on a producer
                    MRS_ACC_START(acc_mbox);
                    noc_semaphore_wait_min(mbox, un + 1);
                    MRS_ACC_STOP(acc_mbox);
                }
                send_core(un, i, slot_word);
            }
        }
        MRS_ACC_EMIT("ps_wait_mbox_cyc", acc_mbox);
        MRS_ACC_EMIT("ps_wait_slot_cyc", acc_slot);
        MRS_ACC_EMIT("ps_flush_cyc", acc_flush);
        MRS_ACC_EMIT("ps_dat_cyc", acc_dat);
        MRS_ACC_EMIT("ps_hdr_cyc", acc_hdr);
        MRS_ACC_EMIT("ps_cred_cyc", acc_cred);
        MRS_ACC_EMIT("ps_npk_cyc", acc_npk);
    }
    release();
    noc_async_atomic_barrier();
    // Re-arm: every increment of this call has landed (each slot was waited to its final count).
    for (uint32_t i = 0; i < num_cores; ++i) {
        *mbox_of(i) = 0;
    }
    conn.close();
}
