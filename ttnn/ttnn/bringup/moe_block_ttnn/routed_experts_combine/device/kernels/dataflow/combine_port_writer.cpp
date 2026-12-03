// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// combine_port_writer: a combine port's fabric sender - rows out to home accumulators, credits / layouts back
// Runs on: combine port cores (alone with accumulators_on_ports; else as the port role of
//          combine_port_or_accumulator_writer.cpp),
//          RISCV_0 (BRISC), NoC 1 (combine dm_kernel: RISCV_0 is pinned to NoC 1)
// Responsibilities:
//  - reads the device plan, the header cache and (per_chip_accumulator_table) the accumulator table from DRAM; the rows
//  from cb_inj (L1)
//  - sends each row over the fabric (multi-hop 2D unicast) into its home accumulator's landing ring / granted slot
//  - returns credit snapshots and forwards ring layouts to source chips' ports; barrier incs to peer port cores
//  - consumes cb_inj from combine_port_reader; credits / grants from accumulator_reader; zero gate (wait_released)
// Note: with accumulators_on_ports this RISC also runs the port's L1 hand-off and the accumulator's output writes

// Combine port writer: injects this port's rows (one fabric connection, multi-hop 2D unicasts
// straight into the home accumulator's landing ring), returns credits of the rows its chip's accumulators consumed
// from the sources whose first hop back is this port, and forwards those sources their rings' layouts for the call.
//
// What it sends over the fabric (formats with examples in combine_formats.hpp):
//
//   packet           | to                                                | payload
//   -----------------+---------------------------------------------------+--------------------------------------
//   row              | home accumulator's landing slot                   | row_bytes of bf16 row + 32 B trailer
//                    |                                                   | (header word, gate weight, arrival flags)
//   credit snapshot  | source port's CRED[my_chip] (rings)               | accumulators_padded words: per
//                    |                                                   | accumulator, rows consumed so far
//                    | source port's grant_snapshots_offset[my_chip]     | accumulators_padded grant counts, then
//                    | (shared)                                          | accumulators_padded x grants_per_source
//                    |                                                   | grant words
//   ring layouts     | source port's LAYR[my_chip] (rings)               | accumulators_padded ring layout words
//                    |                                                   | (tag | first slot | depth)
//   barrier          | every other chip's port core                      | atomic increment of bar[0]
//
// A row's destination comes from its header word (home chip, token -> accumulator token % A) and, in rings mode, from
// the ring layout word that home's accumulator published for this chip; in shared mode from a grant word.
// Options (combine_options.hpp): accumulators_on_ports (this RISC also runs the port's L1 hand-off and the
// accumulator's output writes), per_chip_accumulator_table (a home chip's accumulator cores from a DRAM table),
// shared_landing (slot grants instead of rings), landing_on_flat_expert_cores (the slots on the flat expert cores).

#include "../../../../common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "combine_zero_gate.hpp"
#include "combine_pool.hpp"
#include "combine_formats.hpp"
#include "combine_options.hpp"
#include "../combine_names.hpp"
#include "../../../../common/kernels/combine_plan_words.hpp"
using namespace tt::tt_fabric;

// A header's route (P1D_PLAN 2.2): 2D fabrics route by destination node (multi-hop), 1D by hop count along the
// connection's line; on 1D every packet carries one leg (relay1d)
#include "../../../../common/kernels/route_1d.hpp"

// Compile-time args: all named (combine_names.hpp), the same whether this role runs alone or in a two-role kernel;
// the output's, the device plan's, the header cache's and the accumulator table's accessor args are the only positional
// ones
constexpr uint32_t cb_inj = get_named_compile_time_arg_val(combine_names::kInjectionCb);
constexpr uint32_t row_bytes = get_named_compile_time_arg_val(combine_names::kRowBytes);
constexpr uint32_t SLOT = get_named_compile_time_arg_val(combine_names::kLandingSlotBytes);
// landing pool slots at each accumulator (carved per call)
constexpr uint32_t landing_slots_per_accumulator =
    get_named_compile_time_arg_val(combine_names::kLandingSlotsPerAccumulator);
constexpr uint32_t A = get_named_compile_time_arg_val(combine_names::kAccumulatorCount);
constexpr uint32_t accumulators_padded =
    (A + 3) / 4 * 4;  // credit words per home (16-byte aligned arrays: they travel as NoC writes)
constexpr uint32_t N = get_named_compile_time_arg_val(combine_names::kChipCount);
constexpr uint32_t L = get_named_compile_time_arg_val(combine_names::kFabricLinks);
constexpr uint32_t ISLOT = get_named_compile_time_arg_val(combine_names::kInjectionSlotBytes);
constexpr uint32_t CRED = get_named_compile_time_arg_val(combine_names::kCreditsReceivedOffset),
                   USED = get_named_compile_time_arg_val(combine_names::kRowsSentOffset),
                   credits_to_return_offset = get_named_compile_time_arg_val(combine_names::kCreditsToReturnOffset),
                   MISC = get_named_compile_time_arg_val(combine_names::kMiscWordsOffset),
                   HDRS = get_named_compile_time_arg_val(combine_names::kRowHeadersOffset),
                   RINGS = get_named_compile_time_arg_val(combine_names::kRingsOffset),
                   LAYR = get_named_compile_time_arg_val(combine_names::kRingLayoutsReceivedOffset),
                   LAYO = get_named_compile_time_arg_val(combine_names::kRingLayoutsToForwardOffset),
                   rows_sent_at_call_start_offset =
                       get_named_compile_time_arg_val(combine_names::kRowsSentAtCallStartOffset);
// rows consumed from a source before its credits go back
constexpr uint32_t CRED_THR = get_named_compile_time_arg_val(combine_names::kReturnCreditsAfterRows);
// (idle: CRED_IDLE rows, or CRED_AGE cycles old)
constexpr uint32_t CRED_IDLE = get_named_compile_time_arg_val(combine_names::kIdleSnapshotRows),
                   CRED_AGE = get_named_compile_time_arg_val(combine_names::kIdleSnapshotAgeCycles);
constexpr uint32_t LASTPB = row_bytes;  // the row's 32 B trailer (one fabric packet a row)
// rotating row headers: flush (and pop the sent pages) every row_header_count
constexpr uint32_t row_header_count = get_named_compile_time_arg_val(combine_names::kRowHeaderCount);
// fabric packets a row: 2 when the payload holds only half a row + the trailer (the second carries the trailer)
constexpr uint32_t row_pieces = get_named_compile_time_arg_val(combine_names::kRowPieces);
static_assert(row_pieces <= row_header_count, "a row's headers");
constexpr uint32_t row_header_stride = get_named_compile_time_arg_val(combine_names::kRowHeaderStride);
static_assert(sizeof(PACKET_HEADER_TYPE) <= row_header_stride, "header stride");
constexpr uint32_t header_words = sizeof(PACKET_HEADER_TYPE) / 4;
// barrier: every port core counts one atomic increment from every other chip in a persistent word (bar[0], cumulative;
// bar[1] its calls) and sends nothing remote before all N - 1 of this call are in; each chip's port facing a chip
// increments that chip's ports. A chip's ports increment only after its zeroing (combine_zero_gate.hpp).
constexpr uint32_t MRTOT = combine_formats::kMiscRowsConsumed, MRDONE = combine_formats::kMiscRowsReturned;
constexpr uint32_t BAR_SLOT = get_named_compile_time_arg_val(combine_names::kBarrierCallSlot);
// (the device plan)
constexpr auto plan_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(combine_names::kPortWriterPlanAccessorFirstArg)>();
// (the routed-header cache)
constexpr auto hc_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(combine_names::kPortWriterHeaderCacheAccessorFirstArg)>();
// the per-chip accumulator table (with per_chip_accumulator_table; else a stand-in the kernel never reads)
constexpr auto accumulator_table_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(combine_names::kPortWriterAccumulatorTableAccessorFirstArg)>();
// the kernel zeroes the core's state [0, RINGS) unless the accumulators sit on the ports (their reader does)
constexpr bool ZERO = !combine_options::accumulators_on_ports;
constexpr uint32_t WORDS_OFF = get_named_compile_time_arg_val(combine_names::kYWriterWordsOffset);
constexpr uint32_t LUT_OFF = get_named_compile_time_arg_val(combine_names::kAccumulatorTableOffset);
constexpr uint32_t LUT_BYTES = get_named_compile_time_arg_val(combine_names::kAccumulatorTableBytes);
// The shared landing (combine_options.hpp): a home's accumulators grant slot ids (at grant_ids_offset in this port's
// state, per (source, accumulator) grants_per_source words, id | tag << 24; credits_to_return_offset counts them) and
// this port forwards each source a snapshot of its validated grant counts and ids (at grant_snapshots_offset in the
// source's port, per home: accumulators_padded counts then accumulators_padded x grants_per_source ids); a row goes
// into its grant's slot. Grants replace the rings' credits and layouts: no layout packets, no credits on consumption (a
// slot is granted again only after its accumulator took its row).
constexpr bool shared_landing = combine_options::shared_landing;
constexpr uint32_t grants_per_source = combine_options::shared_landing_grants_per_source;
constexpr uint32_t grant_ids_offset = combine_options::shared_landing_grant_ids_offset;
constexpr uint32_t grant_snapshots_offset = combine_options::shared_landing_grant_snapshots_offset;
constexpr uint32_t snapshot_words =
    shared_landing ? accumulators_padded * (1 + grants_per_source) : accumulators_padded;
// a credit-snapshot / layout staging slot (relay1d: then its relay descriptor; StateLayout reserves it)
constexpr uint32_t CSTRIDE = 4 * snapshot_words + (combine_options::relay1d ? combine_formats::kRelayDescBytes : 0);
// Landing on the flat expert cores (CombineLanding::FlatCores): a home's accumulator o's ring slot i is pool slot
// g = o x landing_slots_per_accumulator + i of the flat expert cores' free arena (combine_pool.hpp; its args after the
// accumulators' - the same cores on every chip)
constexpr bool landing_on_flat_expert_cores = combine_options::landing_on_flat_expert_cores;
// The accumulators on the port cores (combine_options.hpp): this RISC also writes the finished output rows - the
// output CB, its tiles a row and the output's accessor (always passed: unused otherwise)
constexpr bool accumulators_on_ports = combine_options::accumulators_on_ports;
constexpr uint32_t cb_out = get_named_compile_time_arg_val(combine_names::kOutputCb);
constexpr uint32_t row_tiles = get_named_compile_time_arg_val(combine_names::kRowTiles);
constexpr auto o_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(combine_names::kPortWriterOutputAccessorFirstArg)>();
// The 1D relay (combine_options.hpp relay1d; combine_formats.hpp: the relay slot and descriptor). A relay port holds
// one sub-ring of relay_depth slots (SLOT bytes each) per source on its input line at relay_rings_offset; a credit /
// layout staging slot is followed by a descriptor (cstage stride + 32 B).
constexpr bool relay1d = combine_options::relay1d;
constexpr uint32_t relay_depth = get_named_compile_time_arg_val(combine_names::kRelayDepth);
constexpr uint32_t relay_rings_offset = get_named_compile_time_arg_val(combine_names::kRelayRingsOffset);
constexpr uint32_t RDESC = combine_formats::relay_desc_offset(row_bytes);
static_assert(!relay1d || (RDESC + combine_formats::kRelayDescBytes <= SLOT && RDESC % 16 == 0), "relay slot");
static_assert(!relay1d || relay_depth >= 1, "relay depth");
// pone hang track (combine_program.hpp). zero_first (the host's default; DS41_COMBINE_RELAY_ZERO_FIRST=0 turns it off):
// this core clears its relay slots' flags before it counts in on the chip's zero gate. A source writes into a relay
// sub-ring here only after its own barrier, which counts an increment from this chip; that increment comes from this
// chip's port facing the source (another core: the relay port's own increments go to the second-leg line) and leaves
// only after the gate released, so after the count-in. Clearing the flags later (after wait_released + conn.open, as
// without it) races with those writes: a slot that lands first is wiped, its sub-ring's head never fills, its source
// finds the ring full - the 1-in-~50 request hang. Without the accumulators on the ports only (there the accumulator
// reader counts this core in).
constexpr uint32_t relay_inputs_max = get_named_compile_time_arg_val(combine_names::kRelayInputsMax);
constexpr bool relay_zero_first = relay1d && !combine_options::accumulators_on_ports &&
                                  get_named_compile_time_arg_val(combine_names::kRelayZeroFirst) != 0;
constexpr bool relay_diag = relay1d && get_named_compile_time_arg_val(combine_names::kRelayDiag) != 0;
constexpr uint32_t relay_provoke_cycles =
    relay1d ? get_named_compile_time_arg_val(combine_names::kRelayProvokeCycles) : 0;

#ifdef COMBINE_ROLE_FUNCTION_NAME  // (one role of a two-role kernel: combine_port_or_accumulator_reader / _writer.cpp)
void COMBINE_ROLE_FUNCTION_NAME() {
#else
void kernel_main() {
    moe_block_args::load();  // (a two-role kernel loads the core's args once, then picks this chip's role)
#endif
    if (moe_block_args::arg(3) == 0xFFFFFFFFu) {  // (an idle port core: another chip's port core - kIdlePort)
        return;
    }
    size_t a = 0;
    const uint32_t area = moe_block_args::arg(a++);  // the arena (same address on every core and chip)
    const uint16_t mesh = static_cast<uint16_t>(moe_block_args::arg(a++));
    const uint32_t my_chip = moe_block_args::arg(a++), link_index = moe_block_args::arg(a++);
    const uint32_t bar_addr = moe_block_args::arg(a++);
    const uint32_t gate_x = moe_block_args::arg(a++), gate_y = moe_block_args::arg(a++);
    const uint32_t call = rec::next_call(bar_addr, BAR_SLOT);
    if constexpr (ZERO) {
        rec::zero_l1(area, RINGS);
        if constexpr (relay_zero_first) {  // (every relay slot the arena holds at relay_rings_offset: before count_in)
            for (uint32_t i = 0; i < relay_inputs_max * relay_depth; ++i) {
                volatile tt_l1_ptr uint32_t* d =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + relay_rings_offset + i * SLOT + RDESC);
                d[3] = 0;
                d[7] = 0;
            }
        }
        rec::count_in(gate_x, gate_y, bar_addr);
    } else {
        rec::wait_released(bar_addr, call);  // (the accumulator's reader on this core zeroes it)
    }
    uint32_t n_inj = 0, n_ret = 0;
    {  // (the device plan: this port's counts at its id)
        const uint32_t plan = moe_block_args::arg(a++), port_id = moe_block_args::arg(a++);
        const uint32_t scratch = (area + MISC + 4 * combine_formats::kMiscPlanScratch + 63) & ~63u;
        noc_async_read(
            TensorAccessor(plan_args, plan, moe_block_plan_words::kPlanBytes).get_noc_addr(0),
            scratch,
            64);  // n_inj[8], n_ret[8]
        noc_async_read_barrier();
        n_inj = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[port_id];
        n_ret = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[8 + port_id];
    }
    uint16_t chip_id[N];
    for (uint32_t i = 0; i < N; ++i) {
        chip_id[i] = static_cast<uint16_t>(moe_block_args::arg(a++));
    }
    // a home chip's accumulator o's core: with per_chip_accumulator_table its table entry home * A + o (x | y << 8,
    // copied here from DRAM), else the same cores on every chip (runtime args)
    volatile tt_l1_ptr uint16_t* accumulator_table = nullptr;
    uint32_t accumulator_core_x[A], accumulator_core_y[A];
    if constexpr (combine_options::per_chip_accumulator_table) {
        const uint32_t table_dram = moe_block_args::arg(a++), table_l1 = area + LUT_OFF;
        noc_async_read(
            TensorAccessor(accumulator_table_args, table_dram, LUT_BYTES).get_noc_addr(0), table_l1, LUT_BYTES);
        noc_async_read_barrier();
        accumulator_table = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(table_l1);
    } else {
        for (uint32_t i = 0; i < A; ++i) {
            accumulator_core_x[i] = moe_block_args::arg(a++);
            accumulator_core_y[i] = moe_block_args::arg(a++);
        }
    }
    auto accumulator_x = [&](uint32_t home, uint32_t o) -> uint32_t {
        if constexpr (combine_options::per_chip_accumulator_table) {
            return accumulator_table[home * A + o] & 0xFFu;
        } else {
            return accumulator_core_x[o];
        }
    };
    auto accumulator_y = [&](uint32_t home, uint32_t o) -> uint32_t {
        if constexpr (combine_options::per_chip_accumulator_table) {
            return accumulator_table[home * A + o] >> 8;
        } else {
            return accumulator_core_y[o];
        }
    };
    const uint32_t pool_a = a;
    if constexpr (landing_on_flat_expert_cores) {
        a += moe_block_args::arg(a);
    }
    // per source chip s: the port on s that feeds my chip on my link (where s's credits go); 0 if not mine to return
    uint32_t source_port_x[N], source_port_y[N];
    for (uint32_t i = 0; i < N; ++i) {
        source_port_x[i] = moe_block_args::arg(a++);
        source_port_y[i] = moe_block_args::arg(a++);
    }
    const uint32_t hc_addr = moe_block_args::arg(a++), hc_page = moe_block_args::arg(a++);
    auto conn = [&] {
        if constexpr (moe_block_args::kEnabled) {
            // (the fabric connection's args: runtime args - kept from the block, from index 0; their eth channel
            // differs by chip, a per-device runtime arg)
            size_t fabric_arg = 0;
            a += 3;
            return WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
        } else {
            return WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        }
    }();

    // With the accumulators on the ports: the port reader's L1 hand-off and the accumulator writer's output rows run
    // here (their args read here; the hand-off starts after the barrier)
    uint32_t handoff_writer_count = 0, hdid = 0, handoff_ring_slots = 0, o_addr = 0, n_tok = 0, acc_me = 0;
    uint32_t handoff_writer_x[32], handoff_writer_y[32];
    if constexpr (accumulators_on_ports) {
        handoff_writer_count = moe_block_args::arg(a++);
        hdid = moe_block_args::arg(a++);
        handoff_ring_slots = moe_block_args::arg(a++);
        o_addr = moe_block_args::arg(a++);
        n_tok = moe_block_args::arg(a++);
        acc_me = moe_block_args::arg(a++);
        for (uint32_t w = 0; w < handoff_writer_count; ++w) {
            handoff_writer_x[w] = moe_block_args::arg(a++);
            handoff_writer_y[w] = moe_block_args::arg(a++);
        }
    }
    // the barrier's targets (n, then chip, x, y each), sent after this core's zeroing
    const uint32_t n_bt = moe_block_args::arg(a++), bt_at = a;
    a += 3 * n_bt;
    // The 1D relay's block (relay1d): the increments the barrier waits for (the chips on my row and column); per
    // destination chip a route word (leg target | hops << 8 | relay ring << 16 (0xFF: direct), 0xFFFFFFFF: not mine);
    // the relay rings I feed (per ring: its relay port core x | y << 16, my sub-ring there, the turn chip); my relay
    // inputs (per sub-ring: the port core returning that source's hop credits x | y << 16, its entry there); the hop
    // credits I return (per entry: the source port core x | y << 16, the source chip, its ring index there)
    uint32_t bar_need = N - 1, route_at = 0, n_rings = 0, rings_at = 0, n_inputs = 0, inputs_at = 0, n_returns = 0,
             returns_at = 0;
    if constexpr (relay1d) {
        bar_need = moe_block_args::arg(a++);
        route_at = a;
        a += N;
        n_rings = moe_block_args::arg(a++);
        rings_at = a;
        a += 3 * n_rings;
        n_inputs = moe_block_args::arg(a++);
        inputs_at = a;
        a += 2 * n_inputs;
        n_returns = moe_block_args::arg(a++);
        returns_at = a;
        a += 3 * n_returns;
    }
    auto route_word = [&](uint32_t chip) -> uint32_t { return moe_block_args::arg(route_at + chip); };
    // (a destination's relay ring: 0xFF when the packet goes straight there)
    auto relay_ring_of = [&](uint32_t chip) -> uint32_t {
        if constexpr (relay1d) {
            return (route_word(chip) >> 16) & 0xFFu;
        } else {
            return 0xFFu;
        }
    };

    // headers per (destination chip, rotation), routed once; a send only sets the NoC command (relay1d: routed to the
    // destination's first-leg target - the chip itself, or the turn chip of its relay)
    auto hdr_at = [&](uint32_t chip, uint32_t rotation) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
            area + HDRS + (chip * row_header_count + rotation) * row_header_stride);
    };
    // headers, cached in DRAM: a 2D route costs ~1.7 us (decode_route_to_buffer) - N x row_header_count of them were
    // ~90 us of every call's start. The first call routes one header per destination, copies it to the other rotations
    // (same route: a send rewrites only the NoC command) and stores the block with a key in this port's DRAM page;
    // later calls read the block back
    {
        constexpr uint32_t HBLK = N * row_header_count * row_header_stride;
        const auto header_cache = TensorAccessor(hc_args, hc_addr, HBLK + 64);
        volatile tt_l1_ptr uint32_t* key_word =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC) + combine_formats::kMiscHeaderCacheKey;
        const uint32_t key = 0x48C00000u ^ (my_chip << 8) ^ (link_index << 16) ^ N ^ (relay1d ? 0x01000000u : 0u);
        noc_async_read(header_cache.get_noc_addr(hc_page, HBLK), reinterpret_cast<uint32_t>(key_word), 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (key_word[0] == key) {
            noc_async_read(header_cache.get_noc_addr(hc_page), area + HDRS, HBLK);
            noc_async_read_barrier();
        } else {
            for (uint32_t i = 0; i < N; ++i) {
                if (i == my_chip) {
                    continue;
                }
                auto* route_header = hdr_at(i, 0);
                if constexpr (relay1d) {
                    const uint32_t w = route_word(i);
                    if (w == 0xFFFFFFFFu) {
                        continue;  // (no packet of mine goes there first)
                    }
                    p1d::route(route_header, chip_id[w & 0xFFu], mesh, static_cast<uint8_t>((w >> 8) & 0xFFu));
                } else {
                    p1d::route(route_header, chip_id[i], mesh, 0);
                }
                const volatile tt_l1_ptr uint32_t* route_words =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(route_header);
                for (uint32_t r = 1; r < row_header_count; ++r) {
                    volatile tt_l1_ptr uint32_t* copy_words =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_at(i, r));
                    for (uint32_t w = 0; w < header_words; ++w) {
                        copy_words[w] = route_words[w];
                    }
                }
            }
            noc_async_write(area + HDRS, header_cache.get_noc_addr(hc_page), HBLK);
            key_word[0] = key;
            noc_async_write(reinterpret_cast<uint32_t>(key_word), header_cache.get_noc_addr(hc_page, HBLK), 64);
            noc_async_write_barrier();
        }
    }
    const uint32_t cstage =
        area + HDRS + N * row_header_count * row_header_stride;  // credit snapshots, one per rotation
    if constexpr (ZERO) {
        rec::wait_released(bar_addr, call);
    }
    conn.open();
    const uint32_t hwords = area + WORDS_OFF;
    const auto output_accessor = TensorAccessor(o_args, o_addr, row_bytes);
    volatile tt_l1_ptr uint32_t* hland =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC) + combine_formats::kMiscPortLanded;
    const uint32_t hbase =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC)[combine_formats::kMiscPortHandoffBase];
    uint32_t hgranted = 0, hpushed = 0, wr_i = 0;
    // the hand-off receiver's step (as combine_port_reader): grant ring slots, push rows every writer has landed
    auto hand_off = [&]() {
        if (!accumulators_on_ports || hpushed >= n_inj) {
            return;
        }
        const uint32_t want = hpushed + handoff_ring_slots < n_inj ? hpushed + handoff_ring_slots : n_inj;
        uint32_t g = hgranted;
        while (g < want && cb_pages_reservable_at_back(cb_inj, g - hpushed + 1)) {
            ++g;
        }
        if (g > hgranted && (g - hgranted >= 8 || g == want)) {
            for (uint32_t w = 0; w < handoff_writer_count; ++w) {
                noc_semaphore_inc(
                    get_noc_addr(handoff_writer_x[w], handoff_writer_y[w], hwords + 4 * hdid), g - hgranted);
            }
            hgranted = g;
        }
        uint32_t m = 0xFFFFFFFF;
        for (uint32_t w = 0; w < handoff_writer_count; ++w) {
            const uint32_t v = hland[w] - hbase;
            m = v < m ? v : m;
        }
        while (hpushed < m && hpushed < hgranted) {
            cb_push_back(cb_inj, 1);
            ++hpushed;
        }
    };
    // the accumulator writer's step (as accumulator_writer): one finished token row to the output
    auto write_out = [&]() {
        if (accumulators_on_ports && wr_i < n_tok && cb_pages_available_at_front(cb_out, row_tiles)) {
            noc_async_write(get_read_ptr(cb_out), output_accessor.get_noc_addr(wr_i * A + acc_me), row_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, row_tiles);
            ++wr_i;
        }
    };
    auto acc_on_ports_more = [&]() { return accumulators_on_ports && (hpushed < n_inj || wr_i < n_tok); };
    // (relay_diag: progress words in MISC, zeroed with the state block this call)
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* misc_diag =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC);
    // The late relay flag clear (without zero_first; see relay_zero_first above): my relay slots read empty before I
    // relay. With relay_diag it counts the slots it finds landed (a plausible descriptor with both flags set: a write
    // of this call wiped, or another op's leftovers that look like one)
    [[maybe_unused]] auto relay_late_clear = [&]() {
        uint32_t wiped = 0;
        for (uint32_t i = 0; i < n_inputs * relay_depth; ++i) {
            volatile tt_l1_ptr uint32_t* d =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + relay_rings_offset + i * SLOT + RDESC);
            if constexpr (relay_diag) {
                if (d[3] == 1 && d[7] == 1) {
                    const uint32_t w0 = d[0], kind = combine_formats::relay_desc_kind(w0),
                                   bytes = combine_formats::relay_desc_bytes(w0);
                    if ((kind == combine_formats::kRelayWrite && bytes > 0 && bytes <= row_bytes + 32) ||
                        (kind == combine_formats::kRelayFin && bytes == 0)) {
                        if (wiped++ == 0) {
                            misc_diag[combine_formats::kMiscRelayDiagFirstWiped] =
                                (i / relay_depth) << 16 | (i % relay_depth);
                            misc_diag[combine_formats::kMiscRelayDiagFirstWiped + 1] = w0;
                        }
                    }
                }
            }
            d[3] = 0;
            d[7] = 0;
        }
        if constexpr (relay_diag) {
            misc_diag[combine_formats::kMiscRelayDiagWiped] = wiped;
        }
    };
    if constexpr (relay1d && !relay_zero_first && relay_provoke_cycles == 0) {
        relay_late_clear();  // (before my own barrier increments - which do not admit my relay inputs' sources)
    }
    {
        for (uint32_t i = 0; i < n_bt; ++i) {
            const uint32_t target_chip = moe_block_args::arg(bt_at + 3 * i),
                           barrier_x = moe_block_args::arg(bt_at + 3 * i + 1),
                           barrier_y = moe_block_args::arg(bt_at + 3 * i + 2);
            auto* h = hdr_at(target_chip, 0);
            h->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(barrier_x, barrier_y, bar_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
        }
        // (relay1d: one increment from every chip on my row and column - every packet of this op lands on a line-mate
        // of its sender at that hop, and each hop's sender counted that chip's increment, sent after its zeroing)
        volatile tt_l1_ptr uint32_t* barrier_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bar_addr);
        const uint32_t target = (barrier_words[1] + 1) * bar_need;
        do {
            invalidate_l1_cache();
        } while (static_cast<int32_t>(barrier_words[0] - target) < 0);
        barrier_words[1] = barrier_words[1] + 1;
    }
    if constexpr (relay_provoke_cycles > 0) {  // (test only: a relay port starts late; without zero_first it clears its
                                               // flags only then - the hang's late clear, made certain)
        if (n_inputs) {
            const uint32_t t0 = get_timestamp_32b();
            while (get_timestamp_32b() - t0 < relay_provoke_cycles) {
            }
            if constexpr (!relay_zero_first) {
                relay_late_clear();
            }
        }
    }

    volatile tt_l1_ptr uint32_t* cred = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + CRED);
    volatile tt_l1_ptr uint32_t* used = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + USED);
    volatile tt_l1_ptr uint32_t* credits_to_return =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + credits_to_return_offset);
    volatile tt_l1_ptr uint32_t* misc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC);
    volatile tt_l1_ptr uint32_t* rtot = misc + MRTOT;    // rows consumed per source chip (accumulators increment)
    volatile tt_l1_ptr uint32_t* rdone = misc + MRDONE;  // rows covered by the last snapshot sent per source chip
    const uint32_t ret0 = misc[combine_formats::kMiscReturned];
    uint32_t returned = ret0;
    // the landing pools' rings this call (layout words: tag << 24 | base << 12 | depth, tag = this call's 1..255): a
    // home's accumulators carve their pools by this call's demand and publish each source's ring to the home port that
    // returns that source's credits (LAYO), which forwards them to the source's port (LAYR). A row waits for its ring's
    // layout; its slot is base + (rows sent on the ring this call) % depth. Rings are empty at a call's start (every
    // call drains), so the cumulative credit counts still hold: room = depth + cred - used.
    volatile tt_l1_ptr uint32_t* lay_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + LAYR);
    volatile tt_l1_ptr uint32_t* lay_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + LAYO);
    volatile tt_l1_ptr uint32_t* rows_sent_at_call_start =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + rows_sent_at_call_start_offset);
    const uint32_t calls_ = misc[combine_formats::kMiscPortCalls] + 1;
    misc[combine_formats::kMiscPortCalls] = calls_;
    const uint32_t tag = (calls_ - 1) % 255 + 1;
    uint32_t lay_pend = 0;            // (sources whose layouts this port still forwards: bit s)
    if constexpr (!shared_landing) {  // (shared: rows_sent_at_call_start_offset holds the grant counts validated and
                                      // forwarded, from 0 a call)
        for (uint32_t cell = 0; cell < N * accumulators_padded; ++cell) {
            rows_sent_at_call_start[cell] = used[cell];
        }
        for (uint32_t s = 0; s < N; ++s) {
            if (source_port_x[s]) {
                lay_pend |= 1u << s;
            }
        }
    }
    volatile tt_l1_ptr uint32_t* gidh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + grant_ids_offset);
    volatile tt_l1_ptr uint32_t* grec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + grant_snapshots_offset);
    uint32_t inj_done = 0, sent = 0, unflushed = 0;
    // skip-ahead: rows of the injection ring go out in any order (a row waits only for its own ring's room or grant,
    // not for the rows ahead of it); bit j: the row j pages past the ring's front is sent. The ring frees its front
    // pages once they are sent and flushed (their slots are written again by the hand-off)
    constexpr uint32_t skip_window = 32;
    uint32_t sentm = 0;

    // ---- the 1D relay (relay1d; combine_formats.hpp, relpf/P1D_COMBINE_DESIGN.md)
    // source side: slots sent per relay ring, hop credits back from the turn chip (rcred[4 k], a remote write)
    volatile tt_l1_ptr uint32_t* rcred = misc + combine_formats::kMiscRelayCredit;
    // returning side: slots this chip's relay ports consumed per entry (their NoC increments), FINs among them
    volatile tt_l1_ptr uint32_t* rcons = misc + combine_formats::kMiscRelayConsumed;
    volatile tt_l1_ptr uint32_t* rfins = misc + combine_formats::kMiscRelayFins;
    uint32_t rsent[combine_formats::kMaxRelayRings];
    uint32_t rhead[combine_formats::kMaxRelayInputs], rpend[combine_formats::kMaxRelayInputs];
    uint32_t rret[combine_formats::kMaxRelayReturns];
    for (uint32_t i = 0; i < combine_formats::kMaxRelayRings; ++i) {
        rsent[i] = 0;
    }
    for (uint32_t i = 0; i < combine_formats::kMaxRelayInputs; ++i) {
        rhead[i] = 0;
        rpend[i] = 0;
    }
    for (uint32_t i = 0; i < combine_formats::kMaxRelayReturns; ++i) {
        rret[i] = 0;
    }
    uint32_t rpend_total = 0, rfin_taken = 0, rfin_pend = 0;  // (inputs whose FIN was taken / not yet counted)
    // ring k's next slot on its relay port core (its sub-ring for me)
    auto relay_slot_noc = [&](uint32_t k) -> uint64_t {
        const uint32_t xy = moe_block_args::arg(rings_at + 3 * k), j = moe_block_args::arg(rings_at + 3 * k + 1);
        return get_noc_addr(
            xy & 0xFFFFu, xy >> 16, area + relay_rings_offset + (j * relay_depth + rsent[k] % relay_depth) * SLOT);
    };
    // room in ring k (the caller invalidated the L1 cache)
    auto relay_room = [&](uint32_t k) -> bool {
        return k == 0xFFu || rsent[k] - rcred[4 * k] < relay_depth;
    };
    auto relay_desc = [&](uint32_t at, uint32_t bytes, uint32_t kind, uint64_t final_noc, uint32_t final_chip) {
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
        d[0] = combine_formats::relay_desc_word0(bytes, kind);
        d[1] = static_cast<uint32_t>(final_noc);
        d[2] = static_cast<uint32_t>(final_noc >> 32);
        d[3] = 1;
        d[4] = final_chip;
        d[5] = 0;
        d[6] = 0;
        d[7] = 1;
    };
    // the relayed slots whose payloads have left my L1 (after a flush): counted consumed on their sources' returning
    // ports; FINs counted after them (an atomic barrier between: the returner must see a FIN's slot before the FIN)
    auto relay_release = [&]() {
        if (rpend_total == 0 && rfin_pend == 0) {
            return;
        }
        for (uint32_t j = 0; j < n_inputs; ++j) {
            if (rpend[j]) {
                const uint32_t xy = moe_block_args::arg(inputs_at + 2 * j), m = moe_block_args::arg(inputs_at + 2 * j + 1);
                noc_semaphore_inc(
                    get_noc_addr(xy & 0xFFFFu, xy >> 16, area + MISC + 4 * (combine_formats::kMiscRelayConsumed + m)),
                    rpend[j]);
                rpend[j] = 0;
            }
        }
        rpend_total = 0;
        if (rfin_pend) {
            noc_async_atomic_barrier();
            for (uint32_t j = 0; j < n_inputs; ++j) {
                if (rfin_pend >> j & 1u) {
                    const uint32_t xy = moe_block_args::arg(inputs_at + 2 * j);
                    noc_semaphore_inc(
                        get_noc_addr(xy & 0xFFFFu, xy >> 16, area + MISC + 4 * combine_formats::kMiscRelayFins), 1);
                }
            }
            rfin_pend = 0;
        }
    };
    auto flush = [&]() {
        noc_async_writes_flushed();
        while (sentm & 1u) {
            cb_pop_front(cb_inj, 1);
            sentm >>= 1;
        }
        unflushed = 0;
        if constexpr (relay1d) {
            relay_release();
        }
    };
    // A control packet (credit snapshot, ring layouts: `bytes` staged at cstage + rotation x CSTRIDE) to final_noc on
    // chip dst: straight there, or (relay1d) with a descriptor into its relay ring's next slot, ending at the
    // descriptor. The caller checked relay_room and left room for one header
    auto send_control = [&](uint32_t dst, uint32_t rotation, uint64_t final_noc, uint32_t bytes) {
        const uint32_t staged = cstage + rotation * CSTRIDE;
        auto* h = hdr_at(dst, rotation);
        const uint32_t k = relay_ring_of(dst);
        if (k != 0xFFu) {
            relay_desc(staged + bytes, bytes, combine_formats::kRelayWrite, final_noc, dst);
            h->to_noc_unicast_write(
                NocUnicastCommandHeader{relay_slot_noc(k) + (RDESC - bytes)}, bytes + combine_formats::kRelayDescBytes);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(
                staged, bytes + combine_formats::kRelayDescBytes, reinterpret_cast<uint32_t>(h));
            ++rsent[k];
            if constexpr (relay_diag) {
                misc_diag[combine_formats::kMiscRelayDiagSent + k] = rsent[k];
            }
        } else {
            h->to_noc_unicast_write(NocUnicastCommandHeader{final_noc}, bytes);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(staged, bytes, reinterpret_cast<uint32_t>(h));
        }
        ++sent;
        ++unflushed;
    };
    // The relay port's step: forward each sub-ring's head slot that has landed (both descriptor flags) on my connection
    // to its final chip - the payload in the same pieces it came in (a row's trailer last) - clear its flags, and count
    // it to release after the next flush. A FIN is taken the same way (nothing to forward). Never flushes: it stops when
    // its headers would not fit before one
    auto relay_step = [&]() -> bool {
        bool did = false;
        for (uint32_t j = 0; j < n_inputs; ++j) {
            const uint32_t slot = area + relay_rings_offset + (j * relay_depth + rhead[j] % relay_depth) * SLOT;
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + RDESC);
            if (d[3] == 0 || d[7] == 0) {
                continue;
            }
            const uint32_t w0 = d[0];
            if (combine_formats::relay_desc_kind(w0) == combine_formats::kRelayFin) {
                rfin_taken |= 1u << j;
                rfin_pend |= 1u << j;
            } else {
                const uint32_t bytes = combine_formats::relay_desc_bytes(w0);
                const uint32_t pieces = (row_pieces > 1 && bytes == row_bytes + 32) ? row_pieces : 1;
                if (unflushed + pieces > row_header_count) {
                    return did;
                }
                const uint64_t final_noc = static_cast<uint64_t>(d[1]) | (static_cast<uint64_t>(d[2]) << 32);
                const uint32_t dst = d[4], base = slot + RDESC - bytes;
                const uint32_t piece = pieces > 1 ? row_bytes / pieces : bytes;
                for (uint32_t p = 0; p < pieces; ++p) {
                    const uint32_t packet_bytes = p + 1 == pieces ? bytes - p * piece : piece;
                    auto* h = hdr_at(dst, sent % row_header_count);
                    h->to_noc_unicast_write(NocUnicastCommandHeader{final_noc + p * piece}, packet_bytes);
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(base + p * piece, packet_bytes, reinterpret_cast<uint32_t>(h));
                    ++sent;
                    ++unflushed;
                }
            }
            d[3] = 0;
            d[7] = 0;
            ++rhead[j];
            if constexpr (relay_diag) {
                misc_diag[combine_formats::kMiscRelayDiagHead + j] = rhead[j];
            }
            ++rpend[j];
            ++rpend_total;
            did = true;
        }
        return did;
    };
    // The returning port's step: a cumulative snapshot of the slots consumed per entry (source, second-leg dir) to the
    // source's port (my line-mate: one leg), at least half a sub-ring at a time unless `all`
    auto give_back_relay = [&](bool all) -> bool {
        bool did = false;
        for (uint32_t m = 0; m < n_returns; ++m) {
            const uint32_t v = rcons[m];
            if (v == rret[m] || (!all && v - rret[m] < (relay_depth + 1) / 2)) {
                continue;
            }
            if (unflushed >= row_header_count) {
                flush();
            }
            const uint32_t rotation = sent % row_header_count;
            volatile tt_l1_ptr uint32_t* staging =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cstage + rotation * CSTRIDE);
            staging[0] = v;
            staging[1] = 0;
            staging[2] = 0;
            staging[3] = 0;
            const uint32_t xy = moe_block_args::arg(returns_at + 3 * m), src = moe_block_args::arg(returns_at + 3 * m + 1),
                           k = moe_block_args::arg(returns_at + 3 * m + 2);
            auto* h = hdr_at(src, rotation);
            h->to_noc_unicast_write(
                NocUnicastCommandHeader{
                    get_noc_addr(xy & 0xFFFFu, xy >> 16, area + MISC + 4 * (combine_formats::kMiscRelayCredit + 4 * k))},
                16);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(
                cstage + rotation * CSTRIDE, 16, reinterpret_cast<uint32_t>(h));
            ++sent;
            ++unflushed;
            rret[m] = v;
            if constexpr (relay_diag) {
                misc_diag[combine_formats::kMiscRelayDiagRet + m] = v;
            }
            did = true;
        }
        return did;
    };
    // Every wait of this kernel past the barrier serves the relay (rule 1 of the design): forward, return hop credits,
    // flush when idle. Never called inside the skip-ahead loop (a flush there shifts sentm)
    auto service = [&]() -> bool {
        if constexpr (!relay1d) {
            return false;
        } else {
            invalidate_l1_cache();
            bool did = false;
            if (n_inputs) {
                did |= relay_step();
            }
            if (n_returns) {
                did |= give_back_relay(!did);
            }
            if (!did && (unflushed || rpend_total || rfin_pend)) {
                flush();
                did = true;
            }
            return did;
        }
    };
    // credits: a snapshot of the cumulative consumed counts of source s's rings (one per accumulator) written over
    // s's credit array for my chip: one small packet returns any number of rows (idle sends: at least CRED_IDLE rows,
    // or rows waiting CRED_AGE cycles - fewer, fuller snapshots)
    uint32_t tfirst[N];
    for (uint32_t s = 0; s < N; ++s) {
        tfirst[s] = 0;
    }
    auto give_back = [&](bool all) {
        const uint32_t now = get_timestamp_32b();
        for (uint32_t s = 0; s < N; ++s) {
            if (source_port_x[s] == 0) {
                continue;
            }
            const uint32_t pend = rtot[s] - rdone[s];
            if (pend == 0) {
                continue;
            }
            if (!relay_room(relay_ring_of(s))) {
                continue;  // (relay1d: its relay ring is full - later)
            }
            if (!all && pend < CRED_THR) {
                continue;
            }
            if constexpr (CRED_IDLE > 1) {
                if (all && pend < CRED_IDLE) {
                    if (tfirst[s] == 0) {
                        tfirst[s] = now | 1;
                    }
                    if (now - tfirst[s] < CRED_AGE) {
                        continue;
                    }
                }
                tfirst[s] = 0;
            }
            if (unflushed >= row_header_count) {
                flush();
            }
            const uint32_t rotation = sent % row_header_count;
            volatile tt_l1_ptr uint32_t* staging =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cstage + rotation * CSTRIDE);
            uint32_t covered = 0;
            for (uint32_t o = 0; o < A; ++o) {
                uint32_t v = credits_to_return[s * accumulators_padded + o];
                if constexpr (shared_landing) {  // (a grant counts only once its id has landed here: its tag)
                    const uint32_t grant_base = (s * accumulators_padded + o) * grants_per_source;
                    uint32_t w = rows_sent_at_call_start[s * accumulators_padded + o];
                    while (w != v && combine_formats::grant_word_tag(gidh[grant_base + w % grants_per_source]) ==
                                         combine_formats::grant_tag(w)) {
                        ++w;
                    }
                    rows_sent_at_call_start[s * accumulators_padded + o] = w;
                    v = w;
                    for (uint32_t j = 0; j < grants_per_source; ++j) {
                        staging[accumulators_padded + o * grants_per_source + j] = gidh[grant_base + j];
                    }
                }
                staging[o] = v;
                covered += v;
            }
            if constexpr (shared_landing) {
                if (covered == rdone[s]) {
                    continue;  // (no grant validated yet: later)
                }
            }
            send_control(
                s,
                rotation,
                get_noc_addr(
                    source_port_x[s],
                    source_port_y[s],
                    shared_landing ? area + grant_snapshots_offset + 4 * my_chip * snapshot_words
                                   : area + CRED + 4 * my_chip * accumulators_padded),
                4 * snapshot_words);
            returned += covered - rdone[s];
            rdone[s] = covered;
        }
    };
    // forward each source's ring layouts once every accumulator that returns its credits here has published them
    auto send_layouts = [&]() {
        for (uint32_t s = 0; s < N && lay_pend; ++s) {
            if (!(lay_pend >> s & 1)) {
                continue;
            }
            bool ok = true;
            for (uint32_t o = 0; o < A && ok; ++o) {
                if ((o + s + my_chip) % L == link_index) {
                    ok = combine_formats::ring_layout_tag(lay_o[s * accumulators_padded + o]) == tag;
                }
            }
            if (!ok || !relay_room(relay_ring_of(s))) {
                continue;
            }
            if (unflushed >= row_header_count) {
                flush();
            }
            const uint32_t rotation = sent % row_header_count;
            volatile tt_l1_ptr uint32_t* staging =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cstage + rotation * CSTRIDE);
            for (uint32_t o = 0; o < A; ++o) {
                staging[o] = lay_o[s * accumulators_padded + o];
            }
            send_control(
                s,
                rotation,
                get_noc_addr(source_port_x[s], source_port_y[s], area + LAYR + 4 * my_chip * accumulators_padded),
                4 * accumulators_padded);
            lay_pend &= ~(1u << s);
        }
    };
    auto any_ret = [&]() {
        uint32_t t = 0;
        for (uint32_t s = 0; s < N; ++s) {
            t += rtot[s];
        }
        return t;
    };
    // one row (one packet with its trailer, the header word at LASTPB) from L1 src to its home's ring (shared: its
    // grant's slot); false: not yet (the ring's layout has not arrived, or the ring is full; shared: no grant yet)
    auto send_row = [&](uint32_t src) -> bool {
        const uint32_t header_word =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + LASTPB)[combine_formats::kTrailerHeader];
        const uint32_t home = combine_formats::header_home_chip(header_word);
        const uint32_t o = combine_formats::header_token(header_word) % A;  // (the home's accumulator of this token)
        const uint32_t cell = home * accumulators_padded + o;
        const uint32_t u = used[cell];
        uint32_t dst;
        if constexpr (shared_landing) {  // (my u-th row to this accumulator: grant u's slot, once its id carries u's
                                         // tag)
            if (static_cast<int32_t>(grec[home * snapshot_words + o] - u) < 1) {
                return false;
            }
            const uint32_t grant_word =
                grec[home * snapshot_words + accumulators_padded + o * grants_per_source + u % grants_per_source];
            if (combine_formats::grant_word_tag(grant_word) != combine_formats::grant_tag(u)) {
                return false;
            }
            dst = combine_formats::grant_word_slot(grant_word);
        } else {
            const uint32_t layout_word = lay_r[cell], depth = combine_formats::ring_layout_depth(layout_word);
            if (combine_formats::ring_layout_tag(layout_word) != tag) {
                return false;
            }
            if (depth + cred[cell] - u < 1) {
                return false;
            }
            dst = combine_formats::ring_layout_first_slot(layout_word) +
                  (u - rows_sent_at_call_start[cell]) % depth;  // (my ring's slot)
        }
        uint64_t dest_noc;
        if constexpr (landing_on_flat_expert_cores) {
            dest_noc = rec_pool_noc(pool_a, area, SLOT, o * landing_slots_per_accumulator + dst);
        } else {
            dest_noc = get_noc_addr(accumulator_x(home, o), accumulator_y(home, o), area + RINGS + dst * SLOT);
        }
        constexpr uint32_t piece_bytes = row_bytes / row_pieces;
        // relay1d: a row for a chip off my line goes into its relay ring (room first), its descriptor into the
        // injection slot's pad right after the trailer, the last piece carrying both
        const uint32_t k = relay_ring_of(home);
        uint64_t to = dest_noc;
        uint32_t extra = 0;
        if (k != 0xFFu) {
            if (!relay_room(k)) {
                return false;
            }
            relay_desc(src + RDESC, row_bytes + 32, combine_formats::kRelayWrite, dest_noc, home);
            to = relay_slot_noc(k);
            extra = combine_formats::kRelayDescBytes;
            ++rsent[k];
            if constexpr (relay_diag) {
                misc_diag[combine_formats::kMiscRelayDiagSent + k] = rsent[k];
            }
        }
        for (uint32_t p = 0; p < row_pieces; ++p) {  // (the caller left room for all its headers: never a flush in
                                                     // here - it would shift the skip-ahead mask under the caller)
            const uint32_t packet_bytes = piece_bytes + (p + 1 == row_pieces ? 32 + extra : 0);
            auto* h = hdr_at(home, sent % row_header_count);
            h->to_noc_unicast_write(NocUnicastCommandHeader{to + p * piece_bytes}, packet_bytes);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + p * piece_bytes, packet_bytes, reinterpret_cast<uint32_t>(h));
            ++sent;
            ++unflushed;
        }
        used[cell] = u + 1;
        return true;
    };

    while (inj_done < n_inj || returned - ret0 < n_ret || acc_on_ports_more() || lay_pend) {
        bool did = false;
        invalidate_l1_cache();
        hand_off();
        write_out();
        if constexpr (relay1d) {  // (the relay's duties first: forwarded rows are what other chips wait on)
            if (n_inputs && unflushed < row_header_count && relay_step()) {
                did = true;
            }
            if (n_returns && unflushed < row_header_count && give_back_relay(false)) {
                did = true;
            }
        }
        const uint32_t consumed_total = any_ret();
        const bool pending = consumed_total != returned;
        if (pending && unflushed < row_header_count) {
            give_back(false);
        }
        if (lay_pend) {
            send_layouts();
        }
        for (uint32_t j = 0; j < skip_window && unflushed + row_pieces <= row_header_count && inj_done < n_inj; ++j) {
            if (sentm >> j & 1u) {
                continue;
            }
            if (!cb_pages_available_at_front(cb_inj, j + 1)) {
                break;
            }
            uint32_t src = get_read_ptr(cb_inj) + j * ISLOT;
            const uint32_t ilim = get_local_cb_interface(cb_inj).fifo_limit;
            if (src >= ilim) {
                src -= get_local_cb_interface(cb_inj).fifo_size;
            }
            if (send_row(src)) {  // (else its ring's layout not here yet, or the ring full: the next rows may go)
                sentm |= 1u << j;
                ++inj_done;
                did = true;
            }
        }
        if (unflushed + row_pieces > row_header_count || (!did && (unflushed || rpend_total || rfin_pend))) {
            flush();
            did = true;
        }
        if (!did && pending) {
            give_back(true);
        }
        if constexpr (relay1d) {
            if (!did && n_returns) {
                give_back_relay(true);
            }
        }
    }
    flush();
    if constexpr (relay1d) {
        // a FIN into every relay ring I feed (whether used this call or not): its relay port stops after the FIN of
        // every input; then every hop credit of mine back (the FINs' too), so none lands after this program
        for (uint32_t k = 0; k < n_rings; ++k) {
            while (true) {
                invalidate_l1_cache();
                if (relay_room(k)) {
                    break;
                }
                service();
            }
            if (unflushed >= row_header_count) {
                flush();
            }
            const uint32_t rotation = sent % row_header_count;
            const uint32_t staged = cstage + rotation * CSTRIDE;
            relay_desc(staged, 0, combine_formats::kRelayFin, 0, 0);
            auto* h = hdr_at(moe_block_args::arg(rings_at + 3 * k + 2), rotation);  // (the turn chip: one leg)
            h->to_noc_unicast_write(NocUnicastCommandHeader{relay_slot_noc(k) + RDESC}, combine_formats::kRelayDescBytes);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(staged, combine_formats::kRelayDescBytes, reinterpret_cast<uint32_t>(h));
            ++sent;
            ++unflushed;
            ++rsent[k];
            if constexpr (relay_diag) {
                misc_diag[combine_formats::kMiscRelayDiagSent + k] = rsent[k];
            }
        }
        flush();
        for (bool open_ = true; open_;) {
            invalidate_l1_cache();
            open_ = false;
            for (uint32_t k = 0; k < n_rings; ++k) {
                open_ |= rcred[4 * k] != rsent[k];
            }
            if (open_) {
                service();
            }
        }
    }
    misc[combine_formats::kMiscReturned] = returned;
    if constexpr (accumulators_on_ports) {
        misc[combine_formats::kMiscPortHandoffBase] = hbase + n_inj;
        noc_async_write_barrier();
    }
    // drain: every row this port injected is consumed (its credit snapshot landed), so nothing of this call reaches
    // this core after the program ends (the arena is per call: its L1 is another op's after this)
    // (shared: every grant snapshot addressed to this port landed - each row used a grant, so the counts reach used)
    for (bool open_ = true; open_;) {
        invalidate_l1_cache();
        open_ = false;
        for (uint32_t cell = 0; cell < N * accumulators_padded; ++cell) {
            open_ |= (shared_landing ? grec[(cell / accumulators_padded) * snapshot_words + cell % accumulators_padded]
                                     : cred[cell]) != used[cell];
        }
        if (open_) {
            service();
        }
    }
    // fence: every ring-layout packet addressed to this port has landed before it ends. A home chip h forwards one
    // packet to this port every call (its port facing my chip on my link: send_layouts), whatever rows this port sends
    // it - exactly the homes this port returns credits to (source_port_x[h] != 0, the same first-hop rule from my
    // side). A home this port sends no rows to may forward after this port's work is done, and its packet must not
    // reach the arena once the program has ended (the arena's L1 is another op's then). The packet carries this call's
    // words (tag) for every accumulator o on my link, (o + my_chip + h) % L == link_index (the host keeps A >= L: there
    // is one)
    for (uint32_t h = 0; h < N && !shared_landing; ++h) {  // (shared: no layout packets)
        if (source_port_x[h]) {
            const uint32_t o = (link_index + L - (my_chip + h) % L) % L;
            while (combine_formats::ring_layout_tag(lay_r[h * accumulators_padded + o]) != tag) {
                invalidate_l1_cache();
                service();
            }
        }
    }
    if constexpr (relay1d) {
        // relay port: the FIN of every input taken, every slot released; returning port: the FIN of every entry
        // counted and every consumed slot returned (the FIN's slot counts before its FIN: relay_release)
        while (rfin_taken != (n_inputs >= 32 ? 0xFFFFFFFFu : (1u << n_inputs) - 1) || rpend_total || rfin_pend) {
            service();
        }
        for (bool open_ = true; open_;) {
            invalidate_l1_cache();
            open_ = rfins[0] != n_returns;
            for (uint32_t m = 0; m < n_returns; ++m) {
                open_ |= rcons[m] != rret[m];
            }
            if (open_) {
                service();
            }
        }
        flush();
    }
    conn.close();
    noc_async_atomic_barrier();
}
