// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — the worker kernels' shared compile-time / common-runtime argument layout.
// Must match _worker_ct() / _worker_common_rt() in all_gather_rms_norm_program_descriptor.py.
#pragma once

#include <cstdint>

#include "agrn_common.hpp"

namespace agrn {

// ---- compile-time args (identical scalar prefix for reader / compute / writer) ----
constexpr uint32_t R = get_compile_time_arg_val(0);              // tile-rows of the slice (leading dims folded)
constexpr uint32_t Wlt = get_compile_time_arg_val(1);            // tile-columns of the local slice
constexpr uint32_t K = get_compile_time_arg_val(2);              // W members per row-group
constexpr uint32_t n_groups = get_compile_time_arg_val(3);       // row-groups
constexpr uint32_t rows_hi = get_compile_time_arg_val(4);        // tile-rows of the first `big` groups
constexpr uint32_t big = get_compile_time_arg_val(5);            // groups with rows_hi tile-rows (rest rows_hi - 1)
constexpr uint32_t cw_nom = get_compile_time_arg_val(6);         // tile-columns per member (last: remainder)
constexpr uint32_t grid_x = get_compile_time_arg_val(7);         // logical grid width (linear worker index)
constexpr uint32_t G = get_compile_time_arg_val(8);              // group size (chips)
constexpr uint32_t nstats = get_compile_time_arg_val(9);         // stats per row (RMS 1: sumsq; LN 3: m, T, K)
constexpr uint32_t gather_tiles = get_compile_time_arg_val(10);  // ceil(G * K / 32)
constexpr bool is_ln = get_compile_time_arg_val(11) != 0;
constexpr bool has_gamma = get_compile_time_arg_val(12) != 0;
constexpr bool has_beta = get_compile_time_arg_val(13) != 0;
constexpr bool gamma_is_tile = get_compile_time_arg_val(14) != 0;
constexpr uint32_t x_page_bytes = get_compile_time_arg_val(15);
constexpr uint32_t out_page_bytes = get_compile_time_arg_val(16);
constexpr uint32_t gamma_elem_bytes = get_compile_time_arg_val(17);
constexpr uint32_t w_valid_last = get_compile_time_arg_val(18);  // valid columns of the last local tile (1..32)
constexpr uint32_t W_local = get_compile_time_arg_val(19);
constexpr uint32_t Wt = get_compile_time_arg_val(20);      // output tile-columns
constexpr bool is_ru = get_compile_time_arg_val(21) != 0;  // W_local % 32 != 0: staged gather + assembly
constexpr bool x_is_f32 = get_compile_time_arg_val(22) != 0;
constexpr uint32_t out_elem_bytes = get_compile_time_arg_val(23);
constexpr uint32_t n_ports = get_compile_time_arg_val(24);
constexpr uint32_t assemble_src_max = get_compile_time_arg_val(25);      // R_U: source tiles per output tile (max)
constexpr uint32_t gamma_page_bytes = get_compile_time_arg_val(26);      // cb_gamma page (2 faces of a gamma tile)
constexpr uint32_t gamma_src_page_bytes = get_compile_time_arg_val(27);  // gamma DRAM page (stick or tile)
// HEIGHT / WIDTH_SHARDED input: cb_x is backed on the resident shard (zero-copy), worker identity comes from the shard
// map (common args), and the W tail of the caller's shard is masked in compute (never zeroed in place)
constexpr bool x_sharded = get_compile_time_arg_val(28) != 0;
constexpr uint32_t last_crt = get_compile_time_arg_val(29);  // tile-rows of the last row-group
// cb_out_block is backed on the own slice of this core's output shard (HEIGHT, one tile-row per shard): normalize
// packs the pages into their final place, there is no own write
constexpr bool out_in_place = get_compile_time_arg_val(30) != 0;
// WIDTH_SHARDED row-owner pre-combine: member m owns tile-rows [m * rows_per_owner, ...); the k members' partials of
// a row are combined on its owner into ONE record per (row, stat) before the fabric round, the owner combines the G
// chips' records after it and returns the final per-row stats to every member
constexpr bool pre_combine = get_compile_time_arg_val(31) != 0;
constexpr uint32_t row_chunk = get_compile_time_arg_val(32);       // tile-rows per pass of the per-row CBs
constexpr uint32_t rows_per_owner = get_compile_time_arg_val(33);  // pre_combine only
// own-ready bands (OVERLAP): > 1 — the writer announces its own block on band g * own_bands / n_groups (a global
// semaphore per band on every port core) instead of the single program semaphore sem_own_ready
constexpr uint32_t own_bands = get_compile_time_arg_val(34);
// RMS with gamma (OVERLAP): x * gamma is computed into cb_xg while the stats round runs (x * r * g = (x * g) * r),
// leaving one multiply per tile on the critical path after the stats arrive
constexpr bool xg_pre = get_compile_time_arg_val(35) != 0;
// Own-entry staging (Perf 1, OVERLAP): each port's own-entry walk is cut into chunks of st_rp (= run_pages) pages;
// chunk g = lane * st_nch + c lives in cb_stage of one active worker (stage_chunk_home). Every worker writes each of
// its normalized pages to its chunk home at the page's walk position, then increments one counter on every port, so the
// port reads each own packet with at most 2 L1 reads instead of DRAM bank-run reads after the own write.
// Raw NoC on purpose (no kernel_lib helper scatters block pages to per-chunk L1 homes in another core's walk order):
// measured Perf 1 — focus 29.18 -> 28.37 us, 640x1792 105.2 -> 79.2 us, 2048x1280 255.2 -> 181.9 us (changelog).
constexpr bool stage_on = get_compile_time_arg_val(36) != 0;
constexpr uint32_t st_L = get_compile_time_arg_val(37);  // links (lanes)
constexpr uint32_t st_nb = get_compile_time_arg_val(38);
constexpr uint32_t st_cols = get_compile_time_arg_val(39);  // walk cols_eff
constexpr uint32_t st_row_stride = get_compile_time_arg_val(40);
constexpr uint32_t st_slot_stride = get_compile_time_arg_val(41);
constexpr bool st_by_row = get_compile_time_arg_val(42) != 0;  // sharded output: lane units are tile-rows
constexpr uint32_t ST_MAX_LANES = 4;
constexpr uint32_t ST_MAX_NB = 16;
constexpr uint32_t ST_LANES_IDX = 43;                              // staged units per lane
constexpr uint32_t ST_UNIT_OFF_IDX = ST_LANES_IDX + ST_MAX_LANES;  // per bank: its first page in the lane walk
constexpr uint32_t ST_TAIL_IDX = ST_UNIT_OFF_IDX + ST_MAX_NB;
constexpr uint32_t st_rp = get_compile_time_arg_val(ST_TAIL_IDX);        // pages per chunk (= run_pages)
constexpr uint32_t st_nch = get_compile_time_arg_val(ST_TAIL_IDX + 1);   // chunks per lane (max over lanes)
constexpr uint32_t st_nact = get_compile_time_arg_val(ST_TAIL_IDX + 2);  // staging cores (active workers)
constexpr uint32_t st_tbl = get_compile_time_arg_val(ST_TAIL_IDX + 3);   // common-arg index of their NoC coords
constexpr uint32_t st_ctr = get_compile_time_arg_val(ST_TAIL_IDX + 4);   // port readiness counter (L1 address)
// Own-entry pull (Refinement 3 of the reiterate run, OVERLAP; host knob OWN_PULL, gated to small per-worker blocks):
// the writer announces own_ready as soon as its normalized block sits in cb_out_block — BEFORE the DRAM own write —
// and the ports pull the own entry page by page straight from the workers' cb_out_block (port own_from_dst = 0).
// No staging hop and no write barrier between the normalize and the readiness signal. Excludes stage_on.
constexpr bool own_pull = get_compile_time_arg_val(ST_TAIL_IDX + 5) != 0;
// Direct own-entry staging (reiterate Refinement 3, OVERLAP; host knobs STAGE_DIRECT / STAGE_DIRECT_PACKETS): an own
// page of the first direct packets of its lane goes straight into its packet slot of cb_port_chunks on both ports of
// the lane (common-arg table st_dtbl: per own-slot page rr * Wlt + jj, lane << 16 | page in the port CB; direct iff
// that page < st_dlim), so the port pushes those packets without reading them; the other pages keep their chunk homes.
constexpr bool st_direct = get_compile_time_arg_val(ST_TAIL_IDX + 6) != 0;
constexpr uint32_t st_dtbl = get_compile_time_arg_val(ST_TAIL_IDX + 7);
constexpr uint32_t st_dlim = get_compile_time_arg_val(ST_TAIL_IDX + 8);
// every own page of every lane is direct: the ports wait only sem_direct, so no st_ctr increments (nor re-arm)
constexpr bool st_all_direct = get_compile_time_arg_val(ST_TAIL_IDX + 9) != 0;
// direct copies split over both NoCs (host knob STAGE_DIRECT_SPLIT_NOC): the writer (NoC1) writes the fwd ports'
// copies, the worker's reader (NoC0, idle by then) the bwd ports' — the two copies of a lane converge on two
// neighbouring port cores, and one NoC carrying both was the bound of the hand-off (measured: barrier max ~1.1 us both,
// ~0.55 us one)
constexpr bool st_dsplit = get_compile_time_arg_val(ST_TAIL_IDX + 10) != 0;
constexpr uint32_t WORKER_CT_ARGS = ST_TAIL_IDX + 11;  // TensorAccessorArgs follow (reader / writer)
static_assert(!st_dsplit || st_direct, "the NoC split is a mode of the direct staging");
static_assert(!(own_pull && stage_on), "own_pull replaces the own-entry staging");
static_assert(!st_direct || (stage_on && !is_ru), "direct staging is a stage_on mode of the aligned walk");

constexpr uint32_t KT = pre_combine ? 1 : K;  // members per (slot, row) in the stats table
// 16-bit DEST (host define AGRN_DEST16): every LN local value is a DEST bf16, so the shift K = Col-bcast(m) equals m
// bit for bit — the writer publishes the K record from m's record and compute pushes only [m][T] to cb_partial.
// (pre_combine owners publish (mean, M2, mean) records through their own path: unchanged.)
#ifdef AGRN_DEST16
constexpr bool dest16 = true;
#else
constexpr bool dest16 = false;
#endif
constexpr bool ln_k_is_m = is_ln && dest16 && !pre_combine;
constexpr uint32_t nstats_pushed = ln_k_is_m ? nstats - 1 : nstats;  // local stats compute pushes per row
constexpr uint32_t P = G * KT;             // stats partitions per row of the cross-chip combine
constexpr uint32_t gt_pc = (K + 31) / 32;  // gather tiles of the on-chip pre-combine (P = K)
constexpr uint32_t n_owners = pre_combine ? (R + rows_per_owner - 1) / rows_per_owner : 0;
constexpr uint32_t nfinal = is_ln ? 2 : 1;  // final stats per row returned by the owners (inv | mean, rstd)
constexpr uint32_t TILE = 32;
constexpr uint32_t FACE = 16;

// ---- common runtime args ----
constexpr uint32_t CRT_X_ADDR = 0;
constexpr uint32_t CRT_DST_ADDR = 1;  // own-slice write target: output (aligned) / staging (R_U)
constexpr uint32_t CRT_OUT_ADDR = 2;  // output (R_U assembly)
constexpr uint32_t CRT_GAMMA_ADDR = 3;
constexpr uint32_t CRT_BETA_ADDR = 4;
constexpr uint32_t CRT_EPS_BITS = 5;
constexpr uint32_t CRT_INV_W_BITS = 6;
constexpr uint32_t CRT_P = 7;
constexpr uint32_t CRT_HUB_MASK =
    8;  // bit q set: slot q lands in the bwd hub (host check; the table is multicast to every core)
constexpr uint32_t CRT_FWD_HUB = 9;  // NoC x | y << 16
constexpr uint32_t CRT_BWD_HUB = 10;
// STATS_DIRECT_FAR: the port that sends this chip's own stats slot to the ring-opposite chip when it is not a hub
// (link 1 of the far route's first-hop direction): it gets the records too. 0: none.
constexpr uint32_t CRT_FAR_PORT = 11;
constexpr uint32_t CRT_PORTS = 12;                          // n_ports linear logical indices
constexpr uint32_t CRT_PORT_NOC = CRT_PORTS + n_ports;      // n_ports NoC coords (x | y << 16)
constexpr uint32_t CRT_INV_N = CRT_PORT_NOC + n_ports;      // K x fp32 bits of 1 / (valid columns of member m)
constexpr uint32_t CRT_INV_WL = CRT_INV_N + K;              // fp32 bits of 1 / W_local (pre-combined slice mean)
constexpr uint32_t CRT_BANDS = CRT_INV_WL + 1;              // own_bands band-counter L1 addresses (port cores)
constexpr uint32_t CRT_MEMBER_NOC = CRT_BANDS + own_bands;  // pre_combine: K member NoC coords (x | y << 16)
constexpr uint32_t CRT_WORKER_MAP = CRT_MEMBER_NOC + (pre_combine ? K : 0);  // sharded: byte [lin] = worker index
                                                                             // (0xFF: none), 4 per word

inline WorkerId my_worker_id() {
    uint32_t ports[n_ports];
    for (uint32_t i = 0; i < n_ports; ++i) {
        ports[i] = get_common_arg_val<uint32_t>(CRT_PORTS + i);
    }
    const uint32_t lin =
        static_cast<uint32_t>(get_absolute_logical_y()) * grid_x + static_cast<uint32_t>(get_absolute_logical_x());
    uint32_t idx;
    if constexpr (x_sharded) {
        // the shard core order is the worker order (host select_sharded_split)
        idx = (get_common_arg_val<uint32_t>(CRT_WORKER_MAP + lin / 4) >> (8 * (lin % 4))) & 0xFFu;
    } else {
        // row-major logical order with the port cores removed
        uint32_t before = 0;
        for (uint32_t i = 0; i < n_ports; ++i) {
            before += ports[i] < lin ? 1u : 0u;
        }
        idx = lin - before;
    }
    return worker_from_idx(idx, K, n_groups, rows_hi, big, cw_nom, Wlt, last_crt);
}

// pre_combine: the tile-rows [first, first + count) member m owns (count 0: not an owner).
inline uint32_t owner_rows(uint32_t m) {
    const uint32_t first = m * rows_per_owner;
    return first >= R ? 0u : ((R - first) < rows_per_owner ? R - first : rows_per_owner);
}

inline uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Valid columns of the member's last tile (the slice's W tail sits in the last member's last tile).
inline uint32_t member_owns_tail(const WorkerId& w) { return (w_valid_last < TILE) && (w.w_start + w.cw == Wlt); }

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
// Own-entry staging. The lane walk of the own slot (agrn_port_common.hpp for_each_packet: bank-major, then slot row,
// then column; sharded output: lane row-major).
// Position of the block page (tr, local column jc) in its lane's own-entry walk: returns false if not staged.
struct StagePos {
    uint32_t l, i, idx;
};
inline bool stage_pos(uint32_t p, uint32_t tr, uint32_t jc, StagePos& o) {
    const uint32_t base = p * st_slot_stride;
    const uint32_t base_mod = base % st_nb;
    const uint32_t rs_mod = st_row_stride % st_nb;
    const uint32_t rr = is_ru ? 0u : tr;
    const uint32_t jj = is_ru ? tr * Wlt + jc : jc;
    if constexpr (st_by_row) {
        o.l = rr % st_L;
        o.i = rr / st_L;
        if (o.i >= kernel_compile_time_args[ST_LANES_IDX + o.l]) {
            return false;
        }
        o.idx = o.i * st_cols + jj;
        return true;
    }
    uint32_t T = 1;  // rows per residue period of (base + rr * row_stride) % nb
    {
        uint32_t m = rs_mod;
        while (m != 0) {
            m += rs_mod;
            if (m >= st_nb) {
                m -= st_nb;
            }
            ++T;
        }
    }
    auto cnt_row = [&](uint32_t rbm, uint32_t b) -> uint32_t {
        const uint32_t j0 = b >= rbm ? b - rbm : b + st_nb - rbm;
        return j0 < st_cols ? (st_cols - 1 - j0) / st_nb + 1 : 0u;
    };
    const uint32_t P = base + rr * st_row_stride + jj;
    const uint32_t b = P % st_nb;
    o.l = b % st_L;
    o.i = b / st_L;
    if (o.i >= kernel_compile_time_args[ST_LANES_IDX + o.l]) {
        return false;
    }
    const uint32_t q = rr / T, rem = rr - q * T;
    uint32_t sum_t = 0, part = 0, m = base_mod;
    for (uint32_t u = 0; u < T; ++u) {
        const uint32_t c = cnt_row(m, b);
        sum_t += c;
        part += u < rem ? c : 0u;
        m += rs_mod;
        if (m >= st_nb) {
            m -= st_nb;
        }
    }
    const uint32_t rbm = (base_mod + rem * rs_mod) % st_nb;
    const uint32_t j0 = b >= rbm ? b - rbm : b + st_nb - rbm;
    o.idx = kernel_compile_time_args[ST_UNIT_OFF_IDX + b] + q * sum_t + part + (jj - j0) / st_nb;
    return true;
}

// Home of chunk g (of st_L * st_nch): spread evenly over the staging cores (one each while they suffice),
// else round-robin with slot g / n_act. Must match the port reader.
inline void stage_chunk_home(uint32_t g, uint32_t& core, uint32_t& slot) {
    constexpr uint32_t n_ch = st_L * st_nch;
    if constexpr (n_ch <= st_nact) {
        core = g * st_nact / n_ch;
        slot = 0;
    } else {
        core = g % st_nact;
        slot = g / st_nact;
    }
}

// Each page of the normalized block (cb_out_block, waited page by page, never popped here) to the staging core of its
// walk chunk, then one increment of the readiness counter on every port (after the write barrier); the atomic barrier
// keeps the increments ahead of the DRAM own-write burst on this NoC (measured: without it the call is slower).
// Direct-staging increments: sem_direct on the ports of directions [d0, d1) of every lane in `lanes`.
inline void inc_direct(uint32_t lanes, uint32_t d0, uint32_t d1) {
    const uint32_t sem = get_semaphore(sem_direct);
    for (uint32_t i = d0 * st_L; i < d1 * st_L; ++i) {
        if ((lanes >> (i % st_L)) & 1u) {
            const uint32_t x = get_common_arg_val<uint32_t>(CRT_PORT_NOC + i);
            noc_semaphore_inc(get_noc_addr(x & 0xFFFF, x >> 16, sem), 1);
        }
    }
}

// own_handoff: per-lane increment values (OH_PKT: one bit per packet-group field, else 1 per lane touched)
struct OhLaneVals {
    uint32_t v[ST_MAX_LANES] = {0, 0, 0, 0};
    void add(uint32_t e) {
#if OH_PKT
        v[e >> 16] |= 1u << (8 * oh_field((e & 0xFFFF) / st_rp));
#else
        v[e >> 16] = 1;
#endif
    }
};
// sem_direct increments on the direction-d port of every lane with a non-zero value
inline void inc_direct_vals(const OhLaneVals& lv, uint32_t d) {
    const uint32_t sem = get_semaphore(sem_direct);
    for (uint32_t l = 0; l < st_L; ++l) {
        if (lv.v[l] != 0) {
            const uint32_t x = get_common_arg_val<uint32_t>(CRT_PORT_NOC + d * st_L + l);
            noc_semaphore_inc(get_noc_addr(x & 0xFFFF, x >> 16, sem), lv.v[l]);
        }
    }
}
// The direction whose copies the writer (NoC1) writes under the NoC split; the reader (NoC0) writes the other.
// OH_BAL: by worker parity, so every port core receives about half its direct pages over each NoC (two ingress
// paths into the port L1 instead of one); baseline: the writer always the fwd copies.
inline uint32_t oh_writer_dir(const WorkerId& w) {
#if OH_BAL
    return w.idx & 1u;
#else
    return 0u;
#endif
}

// st_dsplit, reader side (NoC0): once the writer saw the whole block packed (sem_out_local), the other direction's
// copies of my direct pages (cb_out_block is resident: nothing pops or overwrites it), then their increments.
// OH_FLUSH: the increment goes to the same port core, on the same NoC and VC as the page writes (one route, delivered
// in order), so the writes only need to have left this core (flushed) — the ack round trip is off the path
// (precedent: matmul ring all-gather reader, write -> async_writes_flushed -> semaphore up on the next core).
inline void stage_direct_bwd(const WorkerId& w, [[maybe_unused]] uint32_t out_acked0) {
#if OH_RDCB
    {
        // the whole block pushed by compute (pages-received counter vs the kernel-start acked snapshot)
        const uint32_t n = w.crt * w.cw;
        const uintptr_t rcv = (uintptr_t)get_cb_tiles_received_ptr(cb_out_block);
        while (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(rcv)) - out_acked0) < n) {
        }
    }
#else
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_out_local)), 1);
#endif
    const uint32_t blk = get_write_ptr(cb_out_block);  // the block's base (this RISC never pushes it)
    const uint32_t chunks = get_write_ptr(cb_port_chunks);
    const uint32_t d = 1u - oh_writer_dir(w);
    OhLaneVals lv;
    for (uint32_t r = 0; r < w.crt; ++r) {
        for (uint32_t j = 0; j < w.cw; ++j) {
            const uint32_t e = get_common_arg_val<uint32_t>(st_dtbl + (w.row_start + r) * Wlt + w.w_start + j);
            if ((e & 0xFFFF) < st_dlim) {
                const uint32_t xy = get_common_arg_val<uint32_t>(CRT_PORT_NOC + d * st_L + (e >> 16));
                noc_async_write(
                    blk + (r * w.cw + j) * out_page_bytes,
                    get_noc_addr(xy & 0xFFFF, xy >> 16, chunks + (e & 0xFFFF) * out_page_bytes),
                    out_page_bytes);
                lv.add(e);
            }
        }
    }
#if OH_FLUSH
    noc_async_writes_flushed();
#else
    noc_async_write_barrier();
#endif
    inc_direct_vals(lv, d);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

inline void stage_dist_block(const WorkerId& w, uint32_t p) {
    const uint32_t blk = get_read_ptr(cb_out_block);
    const uint32_t stage = get_write_ptr(cb_stage);  // same address on every core (unused if every page is direct)
    [[maybe_unused]] const uint32_t chunks = get_write_ptr(cb_port_chunks);  // same address on every core
    OhLaneVals lv;                                                           // lanes I wrote direct pages to
    const uint32_t d_beg = st_dsplit ? oh_writer_dir(w) : 0u;  // the directions whose copies this writer writes
    const uint32_t d_end = st_dsplit ? d_beg + 1u : 2u;
    if constexpr (st_dsplit) {
        // hand the bwd copies to the reader (NoC0) as soon as the block is packed
#if !OH_RDCB
        cb_wait_front(cb_out_block, w.crt * w.cw);
        noc_semaphore_inc(get_noc_addr(get_semaphore(sem_out_local)), 1);
#endif
    }
    for (uint32_t r = 0; r < w.crt; ++r) {
        for (uint32_t j = 0; j < w.cw; ++j) {
            if constexpr (st_direct) {
                // a page of a direct packet: into its slot of the lane ports' cb_port_chunks
                const uint32_t e = get_common_arg_val<uint32_t>(st_dtbl + (w.row_start + r) * Wlt + w.w_start + j);
                if ((e & 0xFFFF) < st_dlim) {
                    const uint32_t t = r * w.cw + j;
                    const uint32_t dst_l1 = chunks + (e & 0xFFFF) * out_page_bytes;
                    cb_wait_front(cb_out_block, t + 1);
                    for (uint32_t d = d_beg; d < d_end; ++d) {
                        const uint32_t xy = get_common_arg_val<uint32_t>(CRT_PORT_NOC + d * st_L + (e >> 16));
                        noc_async_write(
                            blk + t * out_page_bytes, get_noc_addr(xy & 0xFFFF, xy >> 16, dst_l1), out_page_bytes);
                    }
                    lv.add(e);
                    continue;
                }
            }
            StagePos o;
            if (!stage_pos(p, w.row_start + r, w.w_start + j, o)) {
                continue;
            }
            const uint32_t t = r * w.cw + j;
            const uint32_t c = o.idx / st_rp;
            uint32_t core, slot;
            stage_chunk_home(o.l * st_nch + c, core, slot);
            const uint32_t xy = get_common_arg_val<uint32_t>(st_tbl + core);
            const uint32_t dst_l1 = stage + (slot * st_rp + (o.idx - c * st_rp)) * out_page_bytes;
            cb_wait_front(cb_out_block, t + 1);
            noc_async_write(blk + t * out_page_bytes, get_noc_addr(xy & 0xFFFF, xy >> 16, dst_l1), out_page_bytes);
        }
    }
    {
        AGRN_ZONE("wr_stage_bar");
#if OH_FLUSH
        if constexpr (st_all_direct) {
            // every page went to the port cores the increments go to (same NoC / VC / route): flushed suffices
            noc_async_writes_flushed();
        } else {
            noc_async_write_barrier();
        }
#else
        noc_async_write_barrier();
#endif
    }
    AGRN_ZONE("wr_stage_inc");
    if constexpr (st_direct) {
        // the direct packets first: one increment per lane I wrote to, on its ports (program semaphore)
        for (uint32_t d = d_beg; d < d_end; ++d) {
            inc_direct_vals(lv, d);
        }
    }
    for (uint32_t i = 0; i < (st_all_direct ? 0u : 2 * st_L); ++i) {
        const uint32_t x = get_common_arg_val<uint32_t>(CRT_PORT_NOC + i);
        noc_semaphore_inc(get_noc_addr(x & 0xFFFF, x >> 16, st_ctr), 1);
    }
    noc_async_atomic_barrier();
}
#endif

}  // namespace agrn
