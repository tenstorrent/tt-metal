// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// gate_up_core_reader: a gate/up core's receiver loop: weight-slot grants, x / weight publishing, h out to down
// Runs on: gate/up cores (p.gu), RISCV_0 (BRISC), NoC 1
// Responsibilities:
//  - reads no DRAM: grants weight landing slots (GRANT sem) and hands the loads list to the NCRISC's weight reads
//    (gate_up_weight_read.hpp in gate_up_x_forwarder, its mailbox semaphore); publishes landed blocks (DATA) to in1_cb
//  - publishes x blocks to compute as XARR pieces arrive; posts the consumed / end counts (flat_options::x_consumed_sem
//    / x_end_sem) for the x forwarder
//  - writes its h slice ([MT x NP] tiles) to every down chain head's h_all (VC 0) once GO allows, then bumps GATH
// Note: NoC 1 because h writes, DRAM weight reads and x deliveries all on NoC 0 wedged the NoC (HW hang, ~1 in
//       1e4..2e5 launches; tests/ttnn/unit_tests/operations/noc_hang_probe).

// Gate/up core reader (BRISC, NOC1): a gate/up core's receiver loop. A non-blocking event loop that
//   * runs the in1 (weight) ring: grants each free landing slot (this core's grant counter) to the weight reads
//     (gate_up_weight_read.hpp: this core's NCRISC on NOC0) and publishes blocks as their DATA count moves; the ring
//     holds the weight slices of the schedule's loads, compute frees blocks after their last use,
//   * publishes x blocks to compute as their pieces arrive (XARR, incremented by the predecessor or the relay after
//     each piece's write is acknowledged) and posts the consumed count (x_consumed_sem) for the NCRISC forwarder
//     (gate_up_x_forwarder.cpp), which forwards x and reports freed slots upstream,
//   * sends its h slice of each virtual expert v ([MT x NP] tiles, h K-tiles CG * NP + p) into the h_all of every down
//     chain head with a GATH increment there, once go >= v (counted by the down
//     cores' coordinator).
//
// Named CT args: x_cb (X_CB), weight_cb (IN1_CB), h_local_cb (H_LOCAL_CB); flat_options: X_BLK_TILES = MT x
//     x_block_k_tiles, SLOT_TILES = gate_up_block_tiles, NK_GU = gate_up_blocks_per_expert (weight blocks of a load,
//     x blocks of a virtual expert), W_SLOTS = gate_up_weight_ring_blocks, MT = row_tiles_per_sub_block, H_TILE_BYTES
//     = h_tile_bytes, NCC = gate_up_core_count, DATA_SEM = gate_up_data_sem, GO_SEM = go_sem, HBUF = h_buffers,
//     XARR_SEM = x_arrived_sem, X_SLOTS = x_ring_blocks, NP = gate_up_tile_pairs, h_gather_sem_1 / _2 (the GATH ids
//     of h buffers 1, 2), X_PIECES = x_chain_pieces (the x arrival semaphore counts pieces), NUM_E = local_experts
// RT: 0 the grant counter's sem id here, 1 column group CG, 2 NH (chain heads of the group), 3 the GATH sem id, 4
//     h_all address, 5.. the expert_schedule.hpp args. Common args: the NH head xy
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "expert_schedule.hpp"
#include "flat_options.hpp"
#include "gate_up_weight_read.hpp"

// The h exchange's unicast VC (gate/up -> down heads, the down chains): its own, off the default write VC (1)
constexpr uint8_t h_vc = get_named_compile_time_arg_val("zz_h_vc");  // (MEASUREMENT FLAT_H_VC, default 0)

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    [[maybe_unused]] const uint32_t zz_t0r = ZZ_NOW();
    constexpr uint32_t x_cb = get_named_compile_time_arg_val("x_cb");
    constexpr uint32_t mt = flat_options::row_tiles_per_sub_block;
    // (x blocks: flat_options::x_row_tiles row tiles - a row pass's with row passes, to_x_schedule)
    constexpr uint32_t xmt = flat_options::x_row_tiles;
    constexpr uint32_t x_blk = xmt * flat_options::x_block_k_tiles;
    constexpr uint32_t in1_cb = get_named_compile_time_arg_val("weight_cb");
    constexpr uint32_t slot = flat_options::gate_up_block_tiles;
    constexpr uint32_t nk_gu = flat_options::gate_up_blocks_per_expert;
    constexpr uint32_t w_slots = flat_options::gate_up_weight_ring_blocks;
    constexpr uint32_t h_local_cb = get_named_compile_time_arg_val("h_local_cb");
    constexpr uint32_t h_tile_bytes = flat_options::h_tile_bytes;
    constexpr uint32_t ncc = flat_options::gate_up_core_count;
    constexpr uint32_t data_sem_id = flat_options::gate_up_data_sem;
    constexpr uint32_t go_sem_id = flat_options::go_sem;
    constexpr uint32_t hbuf = flat_options::h_buffers;
    constexpr uint32_t xarr_sem_id = flat_options::x_arrived_sem;
    constexpr uint32_t x_slots = flat_options::x_ring_blocks;
    constexpr uint32_t np = flat_options::gate_up_tile_pairs;
    constexpr uint32_t xp = flat_options::x_chain_pieces;
    constexpr uint32_t num_e = flat_options::local_experts;
    // with 16-column units (NCC cores x units = the K tiles x 2), else NP whole tile pairs a core
    constexpr bool units = flat_options::gate_up_units != 0;
    constexpr uint32_t units_per_core = flat_options::gate_up_units;
    // K split: a core keeps NP / KS of its group's pairs (its K part's), so as many h tiles a row
    constexpr uint32_t ks = flat_options::gate_up_k_split;
    constexpr uint32_t hpc = units ? flat_options::gate_up_units_h_tiles : np / ks;  // h tiles a row
    // h: NCC cores x HPC K-tiles (or x units / 2), MT rows
    constexpr uint32_t h_all_tiles = units ? ncc * units_per_core * mt / 2 : ncc * hpc * mt;
    static_assert(!units || (ncc * units_per_core) % 2 == 0);
    static_assert(!units || h_tile_bytes == 2048 || h_tile_bytes == 1088, "16-column units: bf16 or bfp8 h tiles");
    auto write_h = [](uint32_t src, uint64_t dst, uint32_t bytes) {
        if constexpr (get_named_compile_time_arg_val("x_fwd_brisc") != 0) {
            // (FLAT_X_NOC1: the h writes carry transaction id 8 - its 8-bit outstanding count must not wrap)
            while (NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(8)) > 128) {
            }
        }
        if constexpr ((zz::iso & 64) == 0) {
            noc_async_write(src, dst, bytes, noc_index, h_vc);
        }
    };
    constexpr uint32_t half_bytes = h_all_tiles * h_tile_bytes;
    static_assert(hbuf >= 1 && hbuf <= 3);

    const uint32_t credit_sem_id = moe_block_args::arg(0);
    const uint32_t cg = moe_block_args::arg(1) & 0xFFFF, kpart = moe_block_args::arg(1) >> 16;  // (K split: part)
    const uint32_t nh = moe_block_args::arg(2);
    const uint32_t gath_sem_id = moe_block_args::arg(3);
    const uint32_t h_all_addr = moe_block_args::arg(4);
    // (MEASUREMENT ONLY, FLAT_X_NOC1: this RISC forwards x along the mirrored snake on NOC1 - RT 5 the x ring, 6 the
    // successor xy (0: snake tail); its NCRISC (gate_up_x_forwarder.cpp) reports XCONS = min(consumed, forwarded) upstream)
    constexpr bool x_fwd = get_named_compile_time_arg_val("x_fwd_brisc") != 0;
    constexpr uint32_t depth = get_named_compile_time_arg_val("x_forward_depth");
    constexpr uint32_t heads0 = x_fwd ? 7 : 5;
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    // the landing slots granted so far (RT 0: the semaphore counting them, zero at launch): the weight reads
    // (gate_up_weight_read.hpp) read into granted slots only
    volatile tt_l1_ptr uint32_t* granted_word = sem(credit_sem_id);
    auto grant = [&](uint32_t n) { *granted_word = *granted_word + n; };
    // The schedule: the active experts' weights and sub-blocks only; RT 5 + NH.. are the expert_schedule.hpp args, CB
    // 7 this RISC's scratch; the compute gets them in CB 6.
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, heads0, schedule_scratch(ScratchOwner::Brisc));
    publish_schedule(schedule, tt::CBIndex::c_6);
    const uint32_t total_w = schedule.loads * nk_gu;  // gate/up loads
    const uint32_t num_v = schedule.total_sub_blocks;
    uint32_t x_num_v = 0;  // (the x path's sub-blocks, below)
    volatile tt_l1_ptr uint32_t* data_sem = sem(data_sem_id);
    volatile tt_l1_ptr uint32_t* go_sem = sem(go_sem_id);
    volatile tt_l1_ptr uint32_t* xarr_sem = sem(xarr_sem_id);

    // the gate/up weights read by this core's NCRISC (gate_up_weight_read.hpp): the loads list handed to it in its half
    // of CB 7, then its mailbox word set
    {
        volatile tt_l1_ptr uint32_t* mb =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(schedule_scratch(ScratchOwner::Ncrisc));
        mb[0] = schedule.loads;
        for (uint32_t l = 0; l < schedule.loads; ++l) {
            mb[1 + l] = schedule.load_expert[l] | (uint32_t(schedule.load_region[l]) << 8);
        }
        // then the x forwarder's: the entries' x sub-blocks (to_x_schedule) and their last one's row tiles holding
        // tokens
        volatile tt_l1_ptr uint32_t* xe = mb + 1 + schedule.loads;
        xe[0] = schedule.entries;
        for (uint32_t a = 0; a < schedule.entries; ++a) {
            constexpr uint32_t xr = flat_options::x_rows_per_sub_block;
            const uint32_t xs = (schedule.tokens[a] + xr - 1) / xr;
            x_num_v += xs;
            xe[1 + a] = xs | (((schedule.tokens[a] - (xs - 1) * xr + kTileRows - 1) / kTileRows) << 16);
        }
        *sem(flat_options::gate_up_mailbox_sem) = 1;
    }
    // (MEASUREMENT FLAT_GU_W_NOC1: this RISC reads the gate/up weights, on NOC1, with the NCRISC's args)
    const bool w_brisc =
        (get_named_compile_time_arg_val("gate_up_w_brisc") != 0 ||
         (zz::w1_any && my_y[0] * 16 + my_x[0] < 192 &&
          ((zz::w1m[(my_y[0] * 16 + my_x[0]) / 32] >> ((my_y[0] * 16 + my_x[0]) % 32)) & 1) != 0));
    GateUpWeightReads gr;
    bool g_done = true;
    if (w_brisc) {
        while (*sem(flat_options::gate_up_mailbox_sem) != 2) {
            invalidate_l1_cache();
        }
        const volatile tt_l1_ptr uint32_t* mb =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(schedule_scratch(ScratchOwner::Ncrisc));
        const volatile tt_l1_ptr uint32_t* wa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            schedule_scratch(ScratchOwner::Ncrisc) + flat_options::schedule_scratch_bytes);
        gr.init_from(
            wa[0],
            wa[1],
            wa[2],
            wa[3],
            wa[4],
            flat_options::gate_up_block_bytes,
            flat_options::gate_up_blocks_per_expert,
            flat_options::gate_up_reads_in_flight,
            mb[0],
            mb + 1,
            sem(flat_options::gate_up_grant_sem),
            sem(data_sem_id));
        g_done = gr.total == 0;
    }
    // (FLAT_X_NOC1) the x forwarding: stateful trid writes on the write-register command buffer (the h writes keep
    // write_cmd_buf, with their own transaction id: their flush test must not wait on x writes in flight)
    constexpr uint32_t x_cmd_buf = write_reg_cmd_buf;
    constexpr uint32_t h_trid = 8;
    static_assert(!x_fwd || (depth >= 1 && depth < h_trid));
    constexpr uint32_t x_bytes = xmt * flat_options::x_block_k_tiles * flat_options::x_tile_bytes;
    constexpr uint32_t piece = x_bytes / xp;
    constexpr uint32_t nb = flat_options::super_blocks_per_sub_block * flat_options::super_block_tiles /
                            flat_options::x_block_k_tiles / flat_options::gate_up_k_split;
    const uint32_t x_ring = x_fwd ? moe_block_args::arg(5) : 0;
    const uint32_t sxy = x_fwd ? moe_block_args::arg(6) : 0;
    const uint64_t s_xarr = get_noc_addr(sxy >> 16, sxy & 0xFFFF, get_semaphore(xarr_sem_id));
    volatile tt_l1_ptr uint32_t* sfree = sem(flat_options::x_slot_free_sem);
    const volatile tt_l1_ptr uint32_t* xe =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(schedule_scratch(ScratchOwner::Ncrisc)) + 1 + schedule.loads;
    const uint32_t n_ent = xe[0];
    uint32_t iss = 0, fwd = 0;                       // pieces issued / acknowledged (+ XARR'd)
    uint32_t ca = 0, cs = 0, cv_end = nb, cnp = xp;  // the block cursor (gate_up_x_forwarder.cpp)
    auto set_np = [&]() {
        const uint32_t subs = ca < n_ent ? (xe[1 + ca] & 0xFFFF) : 1u;
        const uint32_t lr = ca < n_ent && cs + 1 == subs ? (xe[1 + ca] >> 16) : xmt;
        cnp = (lr * xp + xmt - 1) / xmt;
    };
    if constexpr (x_fwd) {
        set_np();
        noc_async_write_set_trid(h_trid);
        if (sxy) {
            noc_async_write_one_packet_with_trid_set_state(get_noc_addr(sxy >> 16, sxy & 0xFFFF, 0), x_cmd_buf);
        }
    }
    auto x_step = [&]() {
        if (!x_fwd || !sxy) {
            return;
        }
        const uint32_t arrived = *xarr_sem;
        while (iss < arrived && iss - fwd < depth && (iss / xp < x_slots || *sfree >= iss / xp + 1 - x_slots)) {
            while (iss / xp >= cv_end) {
                cv_end += nb;
                if (ca < n_ent && ++cs == (xe[1 + ca] & 0xFFFF)) {
                    cs = 0;
                    ++ca;
                }
                set_np();
            }
            if (iss % xp >= cnp) {  // (an empty piece: counted, not written)
                ++iss;
                continue;
            }
            const uint32_t off = x_ring + ((iss / xp) % x_slots) * x_bytes + (iss % xp) * piece;
            for (uint32_t o = 0; o < piece; o += NOC_MAX_BURST_SIZE) {
                const uint32_t n = piece - o < NOC_MAX_BURST_SIZE ? piece - o : NOC_MAX_BURST_SIZE;
                noc_async_write_one_packet_with_trid_with_state(off + o, off + o, n, 1 + iss % depth, x_cmd_buf);
            }
            ++iss;
        }
        while (fwd < iss && !noc_cmd_buf_ready(noc_index, x_cmd_buf)) {
        }
        while (fwd < iss && ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1 + fwd % depth)) {
            noc_semaphore_inc(s_xarr, 1);
            ++fwd;
        }
    };
    // XCONS: the blocks consumed by compute and (FLAT_X_NOC1) forwarded
    auto x_freed = [&](uint32_t cons) { return x_fwd && sxy && fwd / xp < cons ? fwd / xp : cons; };
    // (MEASUREMENT gate_up_w_start n: until the first sub-block's x has arrived, at most n landing slots granted - the
    // weight reads off the NoC while x ramps up; then the whole ring)
    constexpr uint32_t w_start = get_named_compile_time_arg_val("gate_up_w_start");
    constexpr uint32_t w_first = w_start && w_start < w_slots ? w_start : w_slots;
    uint32_t x_pub = 0, x_cons = 0;
    constexpr uint32_t w_cap_all = get_named_compile_time_arg_val("gate_up_w_cap");
    constexpr uint32_t w_steady = w_cap_all && w_cap_all < w_slots ? w_cap_all : w_slots;
    auto w_cap = [&]() { return w_start == 0 || x_pub >= nk_gu ? w_steady : w_first; };
    // (preload emulation: the first pre_w loads' blocks are in the ring - granted and pushed at once)
    constexpr uint32_t pre_blocks = (zz::pre_w < 2 ? zz::pre_w : 2) * nk_gu;
    static_assert(pre_blocks <= w_slots);
    uint32_t pre_now = pre_blocks < total_w ? pre_blocks : total_w;
    const uint32_t first_grant = w_first < w_slots - pre_now ? w_first : w_slots - pre_now;  // (the free slots)
    grant(pre_now + first_grant);  // every landing slot starts free (but the preloaded ones')
    uint32_t granted = pre_now + first_grant, pushed = pre_now;
    if (pre_now) {
        cb_push_back(in1_cb, pre_now * slot);
        *data_sem = pre_now;
    }
    ZZ_EMIT("ZZ-T-PRE", (zz::pre_w << 24) | (zz::pre_x << 16) | pre_now);
    uint32_t h_sent = 0, h_pending = 0;

    const uint32_t x_total = x_num_v * nk_gu;

    // K split: the partials. Every row pass (one row tile) the compute packs the partner's pair (2 bf16 tiles) into
    // partial_out_cb; this RISC writes them into the partner's partial_in_cb ring (same address there: slot n % SLOTS
    // of the n-th) once the partner has freed the slot (partial_free_sem here, bumped by the partner), then bumps the
    // partner's partial_arrived_sem; the partner's arrivals here go to the compute (partial_in_cb pushes), each slot
    // the compute frees back to the partner. P_TOTAL: the call's row passes (a sub-block's token row tiles, at least
    // 1).
    uint32_t p_total = 0, p_sent = 0, p_arr = 0, p_freed = 0;
    bool p_pending = false;
    uint64_t partner_in = 0, partner_arr = 0, partner_free = 0;
    uint32_t pin_base = 0;
    if constexpr (ks > 1) {
        for (uint32_t a = 0; a < schedule.entries; ++a) {
            const uint32_t last = last_sub_block_row_tiles(schedule, a);
            p_total += (schedule.sub_blocks[a] - 1) * mt + (last ? last : 1);
        }
        const uint32_t pxy = moe_block_args::arg(heads0 + kScheduleArgs);
        pin_base = get_local_cb_interface(flat_options::partial_in_cb).fifo_limit -
                   get_local_cb_interface(flat_options::partial_in_cb).fifo_size;
        partner_in = get_noc_addr(pxy >> 16, pxy & 0xFFFF, pin_base);
        partner_arr = get_noc_addr(pxy >> 16, pxy & 0xFFFF, get_semaphore(flat_options::partial_arrived_sem));
        partner_free = get_noc_addr(pxy >> 16, pxy & 0xFFFF, get_semaphore(flat_options::partial_free_sem));
    }
    constexpr uint32_t p_slots = flat_options::partial_slots, p_bytes = 2 * 2048;
    auto partial_step = [&]() {
        if constexpr (ks > 1) {
            if (!p_pending && p_sent < p_total && p_sent < *sem(flat_options::partial_free_sem) + p_slots &&
                cb_pages_available_at_front(flat_options::partial_out_cb, 2)) {
                noc_async_write(
                    get_read_ptr(flat_options::partial_out_cb), partner_in + (p_sent % p_slots) * p_bytes, p_bytes);
                p_pending = true;
            }
            if (p_pending && ncrisc_noc_nonposted_writes_flushed(noc_index)) {  // (data before its arrival count)
                noc_semaphore_inc(partner_arr, 1);
                cb_pop_front(flat_options::partial_out_cb, 2);
                ++p_sent;
                p_pending = false;
            }
            while (*sem(flat_options::partial_arrived_sem) > p_arr) {
                cb_push_back(flat_options::partial_in_cb, 2);
                ++p_arr;
            }
            if (p_freed < p_arr &&
                cb_pages_reservable_at_back(flat_options::partial_in_cb, (p_slots - (p_arr - p_freed) + 1) * 2)) {
                ++p_freed;  // (the compute folded one more)
                noc_semaphore_inc(partner_free, 1);
            }
        }
    };
    auto partials_done = [&]() { return p_sent == p_total && p_freed == p_total; };
    (void)pin_base;
    while (h_sent < num_v || pushed < total_w || !partials_done()) {
        invalidate_l1_cache();
        x_step();
        partial_step();
        if (w_brisc && !g_done) {
            g_done = gr.step();
        }
        // (granted and not yet freed <= the cap: the ring's free space from the write pointer leaves w_slots - cap)
        while (granted < total_w &&
               cb_pages_reservable_at_back(in1_cb, (granted - pushed + 1 + w_slots - w_cap()) * slot)) {
            grant(1);
            ++granted;
        }
        while (*data_sem > pushed) {
            cb_push_back(in1_cb, slot);
            if constexpr (zz::on) {  // (startup timeline)
                if (pushed == 0) {
                    ZZ_EMIT("ZZ-T-RPUSH0", ZZ_NOW() - zz_t0r);
                }
                if (pushed + 1 == nk_gu) {
                    ZZ_EMIT("ZZ-T-RPUSHL", ZZ_NOW() - zz_t0r);
                }
            }
            ++pushed;
        }
        uint32_t arrived_p = *xarr_sem;     // pieces
        if constexpr (zz::x_hmcast != 0) {  // (helper 0's super-blocks 0, 2, .. here, helper 1's 1, 3, .. on sem 13)
            constexpr uint32_t sbp = flat_options::super_block_tiles / flat_options::x_block_k_tiles * xp;
            const uint32_t sa = arrived_p / sbp, sb1 = *sem(13) / sbp;
            arrived_p = (2 * sa < 2 * sb1 + 1 ? 2 * sa : 2 * sb1 + 1) * sbp;
        }
        // whole blocks (+ the preloaded ones, emulation)
        const uint32_t arrived =
            arrived_p / xp + zz::pre_x * (flat_options::super_blocks_per_sub_block * flat_options::super_block_tiles /
                                          flat_options::x_block_k_tiles / flat_options::gate_up_k_split);
        while (arrived > x_pub) {
            cb_push_back(x_cb, x_blk);
            ++x_pub;
        }
        if (x_cons < x_pub && cb_pages_reservable_at_back(x_cb, (x_slots - (x_pub - x_cons) + 1) * x_blk)) {
            ++x_cons;  // compute has consumed one more block
        }
        *sem(flat_options::x_consumed_sem) = x_freed(x_cons);
        if (!h_pending && h_sent < num_v && *go_sem + hbuf >= h_sent + 1 &&
            cb_pages_available_at_front(h_local_cb, mt * hpc)) {
            const uint32_t src = get_read_ptr(h_local_cb);
            const uint32_t dst = (h_sent % hbuf) * half_bytes;  // down h_all: [HBUF]
            for (uint32_t hd = 0; hd < nh; ++hd) {
                const uint32_t hxy = get_common_arg_val<uint32_t>(hd);
                const uint64_t bc_h = get_noc_addr(hxy >> 16, hxy & 0xFFFF, h_all_addr);
                if constexpr (units) {
                    // 16-column units cg NU..: h tiles from K-tile cg NU / 2, the first one's right half only when cg
                    // NU is odd (lead), the last one's left half only when (cg + 1) NU is odd (tail); the full ones are
                    // one run, the halves go face by face (bf16: faces 512 B; bfp8: 16 B exponents of each face, then
                    // 256 B data)
                    const uint32_t u0 = cg * units_per_core, k0 = u0 / 2, lead = u0 & 1,
                                   tail = (u0 + units_per_core) & 1;
                    const uint32_t j0 = lead, j1 = hpc - tail;
                    const uint64_t base = bc_h + dst + k0 * mt * h_tile_bytes;
                    if (j1 > j0) {
                        write_h(
                            src + j0 * mt * h_tile_bytes, base + j0 * mt * h_tile_bytes, (j1 - j0) * mt * h_tile_bytes);
                    }
                    auto half = [&](uint32_t j, uint32_t right) {  // tile j's left (faces 0 / 2) or right (1 / 3) half
                        for (uint32_t m = 0; m < mt; ++m) {
                            const uint32_t s = src + (j * mt + m) * h_tile_bytes;
                            const uint64_t d = base + (j * mt + m) * h_tile_bytes;
                            for (uint32_t f = right; f < 4; f += 2) {
                                if constexpr (h_tile_bytes == 2048) {
                                    write_h(s + f * 512, d + f * 512, 512);
                                } else {
                                    write_h(s + f * 16, d + f * 16, 16);
                                    write_h(s + 64 + f * 256, d + 64 + f * 256, 256);
                                }
                            }
                        }
                    };
                    if (lead) {
                        half(0, 1);
                    }
                    if (tail) {
                        half(hpc - 1, 0);
                    }
                } else {
                    // Down cores keep h K-tile-major ([K][rows]): this core's NP K-tiles are one run.
                    // (K split: K-tiles group x NP + part x HPC, HPC of them)
                    write_h(src, bc_h + dst + (cg * np + kpart * hpc) * mt * h_tile_bytes, hpc * mt * h_tile_bytes);
                }
            }
            h_pending = 1;
        }
        if (h_pending && (x_fwd ? noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
                                      ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, h_trid)
                                : ncrisc_noc_nonposted_writes_flushed(noc_index))) {
            // Slices of h(v) are counted per down-core buffer v % HBUF (h_gather_sem_1 / _2 give buffers 1, 2).
            const uint32_t gid = h_sent % hbuf == 0   ? gath_sem_id
                                 : h_sent % hbuf == 1 ? flat_options::h_gather_sem_1
                                                      : flat_options::h_gather_sem_2;
            for (uint32_t hd = 0; hd < nh; ++hd) {
                const uint32_t hxy = get_common_arg_val<uint32_t>(hd);
                noc_semaphore_inc(get_noc_addr(hxy >> 16, hxy & 0xFFFF, get_semaphore(gid)), 1);
            }
            cb_pop_front(h_local_cb, mt * hpc);
            ++h_sent;
            h_pending = 0;
        }
    }
    // x_cons follows compute at most a block a loop pass, so the loop can end (all h sent) with it short of the call's
    // blocks; the end count must be the total (the forwarder ends at fwd == (end - 1) x pieces: a short count left it
    // spinning past it - a 1-in-13k whole-model hang - or would end it before the successor has every block)
    while (x_cons < x_total || (x_fwd && sxy && fwd < x_total * xp)) {
        invalidate_l1_cache();
        x_step();
        if (x_cons < x_total && cb_pages_reservable_at_back(x_cb, (x_slots - (x_pub - x_cons) + 1) * x_blk)) {
            ++x_cons;
        }
        if constexpr (x_fwd) {
            *sem(flat_options::x_consumed_sem) = x_freed(x_cons);
        }
    }
    *sem(flat_options::x_consumed_sem) = x_cons;
    *sem(flat_options::x_end_sem) = x_cons + 1;
    if (w_brisc) {
        gr.finish();
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if constexpr (x_fwd) {
        noc_async_write_set_trid(0);
        ncrisc_noc_set_transaction_id(noc_index, x_cmd_buf, 0);
    }
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
