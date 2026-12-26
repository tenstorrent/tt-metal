// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// combine_port_writer: a combine port's fabric sender - rows out to home accumulators, credits / layouts back
// Runs on: combine port cores, as the port role of combine_port_or_accumulator_writer.cpp,
//          RISCV_0 (BRISC), NoC 1 (combine dm_kernel: RISCV_0 is pinned to NoC 1)
// Responsibilities:
//  - reads the device plan, the header cache and (per_chip_accumulator_table) the accumulator table from DRAM; the rows
//  from cb_inj (L1)
//  - sends each row over the fabric (multi-hop 2D unicast) into its home accumulator's landing ring / granted slot
//  - returns credit snapshots and forwards ring layouts to source chips' ports; barrier incs to peer port cores
//  - consumes cb_inj from combine_port_reader; credits / grants from accumulator_reader; zero gate (wait_released)
// Note: with accumulators_on_ports this RISC also runs the port's L1 hand-off and the accumulator's output writes

// One fabric connection injects the port's rows directly into home accumulators' slots. The port forwards layouts
// and credit snapshots to sources whose return path starts here. Credits include initial grants and released slots.
//
// What it sends over the fabric (formats with examples in combine_formats.hpp):
//
//   packet           | to                                  | payload
//   -----------------+-------------------------------------+------------------------------------------------------
//   row              | home accumulator's landing slot     | row_bytes of bf16 row + 32 B trailer (header word,
//                    |                                     | gate weight, arrival flags)
//   credit snapshot  | source port's CRED[me] (rings)      | AP words, cumulative credits per accumulator
//                    | source port's grant_snapshots_offset[me] (shared)     | AP grant counts, then AP x
//                    grants_per_source grant words
//   ring layouts     | source port's LAYR[me] (rings)      | AP ring layout words (tag | first slot | depth)
//   barrier          | every other chip's port core        | atomic increment of bar[0]
//
// A row's destination comes from its header word (home chip, token -> accumulator token % A) and, in rings mode, from
// the ring layout word that home's accumulator published for this chip; in shared mode from a grant word.
// Options (combine_options.hpp): accumulators_on_ports (this RISC also runs the port's L1 hand-off and the
// accumulator's output writes), per_chip_accumulator_table (a home chip's accumulator cores from a DRAM table),
// shared_landing (slot grants instead of rings), landing_on_flat_expert_cores (the slots on the flat expert cores).

#define WIRE_LIGHT 0
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "combine_zero_gate.hpp"
#include "combine_pool.hpp"
#include "combine_formats.hpp"
#include "combine_options.hpp"
#include "../combine_names.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/combine_plan_words.hpp"
using namespace tt::tt_fabric;

// Compile-time args: all named (combine_names.hpp), the same whether this role runs alone or in a two-role kernel;
// the output's, the device plan's, the header cache's and the accumulator table's accessor args are the only positional
// ones
constexpr uint32_t cb_inj = get_named_compile_time_arg_val(combine_names::kInjectionCb);
constexpr uint32_t row_bytes = get_named_compile_time_arg_val(combine_names::kRowBytes);
constexpr uint32_t SLOT = get_named_compile_time_arg_val(combine_names::kLandingSlotBytes);
// landing pool slots at each accumulator (carved per call)
constexpr uint32_t PSL = get_named_compile_time_arg_val(combine_names::kLandingSlotsPerAccumulator);
constexpr uint32_t A = get_named_compile_time_arg_val(combine_names::kAccumulatorCount);
constexpr uint32_t AP = (A + 3) / 4 * 4;  // credit words per home (16-byte aligned arrays: they travel as NoC writes)
constexpr uint32_t N = get_named_compile_time_arg_val(combine_names::kChipCount);
constexpr uint32_t L = get_named_compile_time_arg_val(combine_names::kFabricLinks);
constexpr uint32_t ISLOT = get_named_compile_time_arg_val(combine_names::kInjectionSlotBytes);
constexpr uint32_t CRED = get_named_compile_time_arg_val(combine_names::kCreditsReceivedOffset),
                   USED = get_named_compile_time_arg_val(combine_names::kRowsSentOffset),
                   RET = get_named_compile_time_arg_val(combine_names::kCreditsToReturnOffset),
                   MISC = get_named_compile_time_arg_val(combine_names::kMiscWordsOffset),
                   HDRS = get_named_compile_time_arg_val(combine_names::kRowHeadersOffset),
                   RINGS = get_named_compile_time_arg_val(combine_names::kRingsOffset),
                   LAYR = get_named_compile_time_arg_val(combine_names::kRingLayoutsReceivedOffset),
                   LAYO = get_named_compile_time_arg_val(combine_names::kRingLayoutsToForwardOffset),
                   U0 = get_named_compile_time_arg_val(combine_names::kRowsSentAtCallStartOffset);
// Number of pending credits that triggers a snapshot to a source.
constexpr uint32_t CRED_THR = get_named_compile_time_arg_val(combine_names::kReturnCreditsAfterRows);
// (idle: CRED_IDLE rows, or CRED_AGE cycles old)
constexpr uint32_t CRED_IDLE = get_named_compile_time_arg_val(combine_names::kIdleSnapshotRows),
                   CRED_AGE = get_named_compile_time_arg_val(combine_names::kIdleSnapshotAgeCycles);
constexpr uint32_t LASTPB = row_bytes;  // the row's 32 B trailer (sent with its last fabric packet)
// rotating row headers: flush (and pop the sent pages) every NH
constexpr uint32_t NH = get_named_compile_time_arg_val(combine_names::kRowHeaderCount);
// split rows: fabric packets a row (2 when the payload holds only half a row + the trailer; the last carries it)
constexpr uint32_t row_pieces = get_named_compile_time_arg_val(combine_names::kRowPieces);
static_assert(row_pieces >= 1 && row_pieces <= NH, "a row's headers");
constexpr uint32_t HSZ = get_named_compile_time_arg_val(combine_names::kRowHeaderStride);
static_assert(sizeof(PACKET_HEADER_TYPE) <= HSZ, "header stride");
constexpr uint32_t HW = sizeof(PACKET_HEADER_TYPE) / 4;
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
// state, per (source, accumulator) grants_per_source words, id | tag << 24; RET counts them) and this port forwards
// each source a snapshot of its validated grant counts and ids (at grant_snapshots_offset in the source's port, per
// home: AP counts then AP x grants_per_source ids); a row goes into its grant's slot. Grants replace the rings' credits
// and layouts: no layout packets, no credits on consumption (a slot is granted again only after its accumulator took
// its row).
constexpr bool shared_landing = combine_options::shared_landing;
constexpr uint32_t grants_per_source = combine_options::shared_landing_grants_per_source;
constexpr uint32_t grant_ids_offset = combine_options::shared_landing_grant_ids_offset;
constexpr uint32_t grant_snapshots_offset = combine_options::shared_landing_grant_snapshots_offset;
constexpr uint32_t snapshot_words = shared_landing ? AP * (1 + grants_per_source) : AP;
// Landing on the flat expert cores (CombineLanding::FlatCores): a home's accumulator o's ring slot i is pool slot
// g = o x PSL + i of the flat expert cores' free arena (combine_pool.hpp; its args after the accumulators' - the same
// cores on every chip)
constexpr bool landing_on_flat_expert_cores = combine_options::landing_on_flat_expert_cores;
// The accumulators on the port cores (combine_options.hpp): this RISC also writes the finished output rows - the
// output CB, its tiles a row and the output's accessor (always passed: unused otherwise)
constexpr bool accumulators_on_ports = combine_options::accumulators_on_ports;
constexpr uint32_t cb_out = get_named_compile_time_arg_val(combine_names::kOutputCb);
constexpr uint32_t NT_ = get_named_compile_time_arg_val(combine_names::kRowTiles);
constexpr uint32_t rows_per_tile_ = get_named_compile_time_arg_val(combine_names::kRowsPerTile);
// each finished row's accumulator-local token index, in the order the rows come out of cb_out
constexpr uint32_t cb_finished = get_named_compile_time_arg_val(combine_names::kFinishedCb);
constexpr auto o_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(combine_names::kPortWriterOutputAccessorFirstArg)>();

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
    const uint32_t me = moe_block_args::arg(a++), lnk = moe_block_args::arg(a++);
    const uint32_t bar_addr = moe_block_args::arg(a++);
    const uint32_t gate_x = moe_block_args::arg(a++), gate_y = moe_block_args::arg(a++);
    const uint32_t call = rec::next_call(bar_addr, BAR_SLOT);
    if constexpr (ZERO) {
        rec::zero_l1(area, RINGS);
        rec::count_in(gate_x, gate_y, bar_addr);
    } else {
        rec::wait_released(bar_addr, call);  // (the accumulator's reader on this core zeroes it)
    }
    uint32_t n_inj = 0, n_ret = 0;
    {  // (the device plan: this port's counts at its id)
        const uint32_t plan = moe_block_args::arg(a++), pid = moe_block_args::arg(a++);
        const uint32_t sc = (area + MISC + 4 * combine_formats::kMiscPlanScratch + 63) & ~63u;
        noc_async_read(
            TensorAccessor(plan_args, plan, moe_block_plan_words::kPlanBytes).get_noc_addr(0),
            sc,
            64);  // n_inj[8], n_ret[8]
        noc_async_read_barrier();
        n_inj = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc)[pid];
        n_ret = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc)[8 + pid];
    }
    uint16_t chip_id[N];
    for (uint32_t i = 0; i < N; ++i) {
        chip_id[i] = static_cast<uint16_t>(moe_block_args::arg(a++));
    }
    // a home chip's accumulator o's core: with per_chip_accumulator_table its table entry home * A + o (x | y << 8,
    // copied here from DRAM), else the same cores on every chip (runtime args)
    volatile tt_l1_ptr uint16_t* accumulator_table = nullptr;
    uint32_t ax[A], ay[A];
    if constexpr (combine_options::per_chip_accumulator_table) {
        const uint32_t table_dram = moe_block_args::arg(a++), table_l1 = area + LUT_OFF;
        noc_async_read(
            TensorAccessor(accumulator_table_args, table_dram, LUT_BYTES).get_noc_addr(0), table_l1, LUT_BYTES);
        noc_async_read_barrier();
        accumulator_table = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(table_l1);
    } else {
        for (uint32_t i = 0; i < A; ++i) {
            ax[i] = moe_block_args::arg(a++);
            ay[i] = moe_block_args::arg(a++);
        }
    }
    auto accumulator_x = [&](uint32_t home, uint32_t o) -> uint32_t {
        if constexpr (combine_options::per_chip_accumulator_table) {
            return accumulator_table[home * A + o] & 0xFFu;
        } else {
            return ax[o];
        }
    };
    auto accumulator_y = [&](uint32_t home, uint32_t o) -> uint32_t {
        if constexpr (combine_options::per_chip_accumulator_table) {
            return accumulator_table[home * A + o] >> 8;
        } else {
            return ay[o];
        }
    };
    const uint32_t pool_a = a;
    if constexpr (landing_on_flat_expert_cores) {
        a += moe_block_args::arg(a);
    }
    // per source chip s: the port on s that feeds my chip on my link (where s's credits go); 0 if not mine to return
    uint32_t sx[N], sy[N];
    for (uint32_t i = 0; i < N; ++i) {
        sx[i] = moe_block_args::arg(a++);
        sy[i] = moe_block_args::arg(a++);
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

    // headers per (destination chip, rotation), routed once; a send only sets the NoC command
    auto hdr_at = [&](uint32_t chip, uint32_t rot) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(area + HDRS + (chip * NH + rot) * HSZ);
    };
    // headers, cached in DRAM: a 2D route costs ~1.7 us (decode_route_to_buffer) - N x NH of them were ~90 us of every
    // call's start. The first call routes one header per destination, copies it to the other rotations (same route: a
    // send rewrites only the NoC command) and stores the block with a key in this port's DRAM page; later calls read
    // the block back
    {
        constexpr uint32_t HBLK = N * NH * HSZ;
        const auto hcg = TensorAccessor(hc_args, hc_addr, HBLK + 64);
        volatile tt_l1_ptr uint32_t* kw =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC) + combine_formats::kMiscHeaderCacheKey;
        const uint32_t key = 0x48C00000u ^ (me << 8) ^ (lnk << 16) ^ N ^ (NH << 25);  // (NH: row_header_count)
        noc_async_read(hcg.get_noc_addr(hc_page, HBLK), reinterpret_cast<uint32_t>(kw), 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (kw[0] == key) {
            noc_async_read(hcg.get_noc_addr(hc_page), area + HDRS, HBLK);
            noc_async_read_barrier();
        } else {
            for (uint32_t i = 0; i < N; ++i) {
                if (i == me) {
                    continue;
                }
                auto* h0 = hdr_at(i, 0);
                (void)fabric_set_unicast_route(h0, chip_id[i], mesh);
                const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(h0);
                for (uint32_t r = 1; r < NH; ++r) {
                    volatile tt_l1_ptr uint32_t* hr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_at(i, r));
                    for (uint32_t w = 0; w < HW; ++w) {
                        hr[w] = s0[w];
                    }
                }
            }
            noc_async_write(area + HDRS, hcg.get_noc_addr(hc_page), HBLK);
            kw[0] = key;
            noc_async_write(reinterpret_cast<uint32_t>(kw), hcg.get_noc_addr(hc_page, HBLK), 64);
            noc_async_write_barrier();
        }
    }
    const uint32_t cstage = area + HDRS + N * NH * HSZ;  // credit snapshots, one per rotation
    if constexpr (ZERO) {
        rec::wait_released(bar_addr, call);
    }
    conn.open();
    // With the accumulators on the ports: the port reader's L1 hand-off and the accumulator writer's output rows run
    // here
    uint32_t hW = 0, hdid = 0, hQ = 0, o_addr = 0, n_tok = 0, acc_me = 0;
    uint32_t hwx[32], hwy[32];
    if constexpr (accumulators_on_ports) {
        hW = moe_block_args::arg(a++);
        hdid = moe_block_args::arg(a++);
        hQ = moe_block_args::arg(a++);
        o_addr = moe_block_args::arg(a++);
        n_tok = moe_block_args::arg(a++);
        acc_me = moe_block_args::arg(a++);
        for (uint32_t w = 0; w < hW; ++w) {
            hwx[w] = moe_block_args::arg(a++);
            hwy[w] = moe_block_args::arg(a++);
        }
    }
    const uint32_t hwords = area + WORDS_OFF;
    const auto ob = TensorAccessor(o_args, o_addr, row_bytes);
    volatile tt_l1_ptr uint32_t* hland =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC) + combine_formats::kMiscPortLanded;
    const uint32_t hbase =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC)[combine_formats::kMiscPortHandoffBase];
    uint32_t hgranted = 0, hpushed = 0, wr_i = 0;
    // the injection ring's pages popped this call (flush); with the accumulators on the ports this RISC also pushes
    // them (the hand-off), so the ring's occupancy is known here: the grants and the window scan count instead of
    // reading the CB's registers once a page every loop turn (most of a heavy port's hand-off time; it binds with split
    // rows)
    // When this RISC owns both ends, hpushed already publishes complete
    // rows and popped tracks the space reclaimed after the write flush.
    // Keep the CB allocation and skip-ahead order, with no cross-RISC
    // notification. A separate producer still uses the hardware CB.
    constexpr bool local_ring = accumulators_on_ports;
    uint32_t front = 0;
    if constexpr (local_ring) {
        front = get_read_ptr(cb_inj);
    }
    uint32_t popped = 0;
    const uint32_t ring_pages = get_local_cb_interface(cb_inj).fifo_num_pages;
    // the hand-off receiver's step (as combine_port_reader): grant ring slots, push rows every writer has landed
    auto hand_off = [&]() {
        if (!accumulators_on_ports || hpushed >= n_inj) {
            return;
        }
        const uint32_t want = hpushed + hQ < n_inj ? hpushed + hQ : n_inj;
        // (room for rows up to g: g - hpushed + 1 pages reservable <=> g < popped + ring_pages)
        uint32_t g = popped + ring_pages < want ? popped + ring_pages : want;
        g = g > hgranted ? g : hgranted;
        if (g > hgranted && (g - hgranted >= 8 || g == want)) {
            for (uint32_t w = 0; w < hW; ++w) {
                noc_semaphore_inc(get_noc_addr(hwx[w], hwy[w], hwords + 4 * hdid), g - hgranted);
            }
            hgranted = g;
        }
        // push the granted rows every writer has landed; the scan stops at the first writer that has not landed the
        // next one (nothing to push this turn), and there is none while nothing granted is waiting
        uint32_t m = hgranted;
        for (uint32_t w = 0; w < hW && m > hpushed; ++w) {
            const uint32_t v = hland[w] - hbase;
            m = v < m ? v : m;
        }
        if constexpr (local_ring) {
            hpushed = m;
        } else {
            while (hpushed < m) {
                cb_push_back(cb_inj, 1);
                ++hpushed;
            }
        }
    };
    // the accumulator writer's step (as accumulator_writer): one finished token row to the output
    auto write_out = [&]() {
        if (accumulators_on_ports && wr_i < n_tok && cb_pages_available_at_front(cb_finished, 1) &&
            cb_pages_available_at_front(cb_out, NT_)) {
            const uint32_t token = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_finished));
            noc_async_write(
                get_read_ptr(cb_out) + (token % rows_per_tile_) * row_bytes,
                ob.get_noc_addr(token * A + acc_me),
                WIRE_LIGHT ? 64 : row_bytes);  // LABFREE2
            noc_async_writes_flushed();
            cb_pop_front(cb_out, NT_);
            cb_pop_front(cb_finished, 1);
            ++wr_i;
        }
    };
    auto acc_on_ports_more = [&]() { return accumulators_on_ports && (hpushed < n_inj || wr_i < n_tok); };
    {
        const uint32_t n_bt = moe_block_args::arg(a++);
        for (uint32_t i = 0; i < n_bt; ++i) {
            const uint32_t ch = moe_block_args::arg(a++), bx = moe_block_args::arg(a++),
                           by = moe_block_args::arg(a++);
            auto* h = hdr_at(ch, 0);
            h->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{get_noc_addr(bx, by, bar_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
        }
        volatile tt_l1_ptr uint32_t* bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bar_addr);
        const uint32_t tgt = (bw[1] + 1) * (N - 1);
        do {
            invalidate_l1_cache();
        } while (static_cast<int32_t>(bw[0] - tgt) < 0);
        bw[1] = bw[1] + 1;
    }

    volatile tt_l1_ptr uint32_t* cred = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + CRED);
    volatile tt_l1_ptr uint32_t* used = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + USED);
    volatile tt_l1_ptr uint32_t* ret = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + RET);
    volatile tt_l1_ptr uint32_t* misc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + MISC);
    volatile tt_l1_ptr uint32_t* rtot = misc + MRTOT;    // credits issued per source chip
    volatile tt_l1_ptr uint32_t* rdone = misc + MRDONE;  // credits in the last snapshot per source chip
    const uint32_t ret0 = misc[combine_formats::kMiscReturned];
    uint32_t returned = ret0;
    // the landing pools' rings this call (layout words: tag << 24 | base << 12 | depth, tag = this call's 1..255): a
    // home's accumulators carve their pools by this call's demand and publish each source's ring to the home port that
    // returns that source's credits (LAYO), which forwards them to the source's port (LAYR). A row waits for its ring's
    // layout. Its slot is base + (rows sent on the ring this call) % depth. The first snapshot can include grants
    // for initially free slots. Exclude those slots from the implicit allowance so room = implicit + cred - used.
    volatile tt_l1_ptr uint32_t* lay_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + LAYR);
    volatile tt_l1_ptr uint32_t* lay_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + LAYO);
    volatile tt_l1_ptr uint32_t* u0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area + U0);
    const uint32_t calls_ = misc[combine_formats::kMiscPortCalls] + 1;
    misc[combine_formats::kMiscPortCalls] = calls_;
    const uint32_t tag = (calls_ - 1) % 255 + 1;
    uint32_t lay_pend = 0;  // (sources whose layouts this port still forwards: bit s)
    if constexpr (!shared_landing) {  // (shared: U0 holds the grant counts validated and forwarded, from 0 a call)
        for (uint32_t ci = 0; ci < N * AP; ++ci) {
            u0[ci] = used[ci];
        }
        for (uint32_t s = 0; s < N; ++s) {
            if (sx[s]) {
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
    constexpr uint32_t WIN = 32;
    uint32_t sentm = 0;

    auto flush = [&]() {
        noc_async_writes_flushed();
        if constexpr (local_ring) {
            if (sentm & 1u) {
                // Reclaim just the contiguous prefix. At most one wrap is
                // possible since those rows were all granted on this ring.
                const uint32_t n = sentm == 0xffffffffu ? WIN : static_cast<uint32_t>(__builtin_ctz(~sentm));
                sentm = n == WIN ? 0u : sentm >> n;
                popped += n;
                front += n * ISLOT;
                if (front >= get_local_cb_interface(cb_inj).fifo_limit) {
                    front -= get_local_cb_interface(cb_inj).fifo_size;
                }
            }
        } else {
            while (sentm & 1u) {
                cb_pop_front(cb_inj, 1);
                sentm >>= 1;
                ++popped;
            }
        }
        unflushed = 0;
    };
    // Send one snapshot of cumulative credits across the source's rings. On idle turns wait for CRED_IDLE
    // pending credits or send after CRED_AGE cycles.
    uint32_t tfirst[N];
    for (uint32_t s = 0; s < N; ++s) {
        tfirst[s] = 0;
    }
    auto give_back = [&](bool all) {
        const uint32_t now = get_timestamp_32b();
        for (uint32_t s = 0; s < N; ++s) {
            if (sx[s] == 0) {
                continue;
            }
            const uint32_t pend = rtot[s] - rdone[s];
            if (pend == 0) {
                continue;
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
            if (unflushed >= NH) {
                flush();
            }
            const uint32_t rot = sent % NH;
            volatile tt_l1_ptr uint32_t* st =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cstage + rot * 4 * snapshot_words);
            uint32_t cov = 0;
            for (uint32_t o = 0; o < A; ++o) {
                uint32_t v = ret[s * AP + o];
                if constexpr (shared_landing) {  // (a grant counts only once its id has landed here: its tag)
                    const uint32_t gb = (s * AP + o) * grants_per_source;
                    uint32_t w = u0[s * AP + o];
                    while (w != v && combine_formats::grant_word_tag(gidh[gb + w % grants_per_source]) ==
                                         combine_formats::grant_tag(w)) {
                        ++w;
                    }
                    u0[s * AP + o] = w;
                    v = w;
                    for (uint32_t j = 0; j < grants_per_source; ++j) {
                        st[AP + o * grants_per_source + j] = gidh[gb + j];
                    }
                }
                st[o] = v;
                cov += v;
            }
            // Per-ring credits and their source total arrive via separate atomics.
            // A snapshot can include the last credit before rtot catches up. Never
            // resend that snapshot after the peer can already have finished draining.
            // For shared landing, wait until at least one more grant id is valid.
            if (cov == rdone[s]) {
                continue;
            }
            auto* h = hdr_at(s, rot);
            h->to_noc_unicast_write(
                NocUnicastCommandHeader{get_noc_addr(
                    sx[s],
                    sy[s],
                    shared_landing ? area + grant_snapshots_offset + 4 * me * snapshot_words
                                   : area + CRED + 4 * me * AP)},
                4 * snapshot_words);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(
                cstage + rot * 4 * snapshot_words, 4 * snapshot_words, reinterpret_cast<uint32_t>(h));
            ++sent;
            ++unflushed;
            returned += cov - rdone[s];
            rdone[s] = cov;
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
                if ((o + s + me) % L == lnk) {
                    ok = combine_formats::ring_layout_tag(lay_o[s * AP + o]) == tag;
                }
            }
            if (!ok) {
                continue;
            }
            if (unflushed >= NH) {
                flush();
            }
            const uint32_t rot = sent % NH;
            volatile tt_l1_ptr uint32_t* st =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cstage + rot * 4 * snapshot_words);
            for (uint32_t o = 0; o < A; ++o) {
                st[o] = lay_o[s * AP + o];
            }
            auto* h = hdr_at(s, rot);
            h->to_noc_unicast_write(
                NocUnicastCommandHeader{get_noc_addr(sx[s], sy[s], area + LAYR + 4 * me * AP)}, 4 * AP);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(
                cstage + rot * 4 * snapshot_words, 4 * AP, reinterpret_cast<uint32_t>(h));
            ++sent;
            ++unflushed;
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
        const uint32_t hdr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + LASTPB)[combine_formats::kTrailerHeader];
        const uint32_t home = combine_formats::header_home_chip(hdr);
        const uint32_t o = combine_formats::header_token(hdr) % A;  // (the home's accumulator of this token)
        const uint32_t ci = home * AP + o;
        const uint32_t u = used[ci];
        uint32_t dst;
        if constexpr (shared_landing) {  // (my u-th row to this accumulator: grant u's slot, once its id carries u's
                                         // tag)
            if (static_cast<int32_t>(grec[home * snapshot_words + o] - u) < 1) {
                return false;
            }
            const uint32_t gw = grec[home * snapshot_words + AP + o * grants_per_source + u % grants_per_source];
            if (combine_formats::grant_word_tag(gw) != combine_formats::grant_tag(u)) {
                return false;
            }
            dst = combine_formats::grant_word_slot(gw);
        } else {
            const uint32_t lw = lay_r[ci], dep = combine_formats::ring_layout_depth(lw);
            if (combine_formats::ring_layout_tag(lw) != tag) {
                return false;
            }
            constexpr uint32_t early = combine_options::early_ring_credits;
            const uint32_t implicit = dep > early ? dep - early : 0;
            if (implicit + cred[ci] - u < 1) {
                return false;
            }
            dst = combine_formats::ring_layout_first_slot(lw) + (u - u0[ci]) % dep;  // (my ring's slot)
        }
        uint64_t dn;
        if constexpr (landing_on_flat_expert_cores) {
            dn = rec_pool_noc(pool_a, area, SLOT, o * PSL + dst);
        } else {
            dn = get_noc_addr(accumulator_x(home, o), accumulator_y(home, o), area + RINGS + dst * SLOT);
        }
        constexpr uint32_t piece_bytes = row_bytes / row_pieces;
        for (uint32_t p = 0; p < row_pieces; ++p) {  // (the caller left room for all its headers: never a flush in
                                                     // here - it would shift the skip-ahead mask under the caller)
            const uint32_t packet_bytes = piece_bytes + (p + 1 == row_pieces ? 32 : 0);
            auto* h = hdr_at(home, sent % NH);
            h->to_noc_unicast_write(NocUnicastCommandHeader{dn + p * piece_bytes}, packet_bytes);
#if WIRE_LIGHT
            const uint32_t light = p + 1 == row_pieces ? row_bytes - 32 : p * piece_bytes;
            h->to_noc_unicast_write(NocUnicastCommandHeader{dn + light}, 64);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + light, 64, reinterpret_cast<uint32_t>(h));
#else
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + p * piece_bytes, packet_bytes, reinterpret_cast<uint32_t>(h));
#endif
            ++sent;
            ++unflushed;
        }
        used[ci] = u + 1;
        return true;
    };

    // Poll pending credits every kCreditPollTurns iterations and on idle turns. Polling every turn cost ~130 us
    // on a busy GLM-5.3 port (4x4 [RING,RING], 10240 tokens) for the same packets.
    constexpr uint32_t kCreditPollTurns = 8;
    uint32_t turn = 0;
    while (inj_done < n_inj || returned - ret0 < n_ret || acc_on_ports_more() || lay_pend) {
        bool did = false;
        invalidate_l1_cache();
        hand_off();
        write_out();
        const bool credit_turn = ++turn % kCreditPollTurns == 0;
        bool pending = credit_turn && any_ret() != returned;
        if (pending && unflushed < NH) {
            give_back(false);
        }
        if (lay_pend) {
            send_layouts();
        }
        // (from the window's first unsent row; the ring's complete rows: hpushed - popped when this RISC pushes them)
        const uint32_t j0 = sentm == 0xFFFFFFFFu ? WIN : static_cast<uint32_t>(__builtin_ctz(~sentm));
        for (uint32_t j = j0; j < WIN && unflushed + row_pieces <= NH && inj_done < n_inj; ++j) {
            if (sentm >> j & 1u) {
                continue;
            }
            if (accumulators_on_ports ? j >= hpushed - popped : !cb_pages_available_at_front(cb_inj, j + 1)) {
                break;
            }
            uint32_t src = (local_ring ? front : get_read_ptr(cb_inj)) + j * ISLOT;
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
        if (unflushed + row_pieces > NH || (!did && unflushed)) {
            flush();
            did = true;
        }
        if (!did && !credit_turn) {
            pending = any_ret() != returned;
        }
        if (!did && pending) {
            give_back(true);
        }
    }
    flush();
    misc[combine_formats::kMiscReturned] = returned;
    if constexpr (accumulators_on_ports) {
        misc[combine_formats::kMiscPortHandoffBase] = hbase + n_inj;
        noc_async_write_barrier();
    }
    // Wait for the final credit or grant snapshot before this port's L1 is reused. Each injected row accounts
    // for one credit over the full call. With early credits the receiver can still be consuming its last rows.
    for (bool open_ = true; open_;) {
        invalidate_l1_cache();
        open_ = false;
        for (uint32_t ci = 0; ci < N * AP; ++ci) {
            open_ |= (shared_landing ? grec[(ci / AP) * snapshot_words + ci % AP] : cred[ci]) != used[ci];
        }
    }
    // fence: every ring-layout packet addressed to this port has landed before it ends. A home chip h forwards one
    // packet to this port every call (its port facing my chip on my link: send_layouts), whatever rows this port sends
    // it - exactly the homes this port returns credits to (sx[h] != 0, the same first-hop rule from my side). A home
    // this port sends no rows to may forward after this port's work is done, and its packet must not reach the arena
    // once the program has ended (the arena's L1 is another op's then). The packet carries this call's words (tag)
    // for every accumulator o on my link, (o + me + h) % L == lnk (the host keeps A >= L: there is one)
    for (uint32_t h = 0; h < N && !shared_landing; ++h) {  // (shared: no layout packets)
        if (sx[h]) {
            const uint32_t o = (lnk + L - (me + h) % L) % L;
            while (combine_formats::ring_layout_tag(lay_r[h * AP + o]) != tag) {
                invalidate_l1_cache();
            }
        }
    }
    conn.close();
    noc_async_atomic_barrier();
}
