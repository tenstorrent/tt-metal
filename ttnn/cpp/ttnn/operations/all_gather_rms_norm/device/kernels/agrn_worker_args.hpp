// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — the worker kernels' shared compile-time / common-runtime argument layout.
// Must match _worker_ct() / _worker_common_rt() in all_gather_rms_norm_program_descriptor.py.
#pragma once

#include <cstdint>

#include "agrn_common.hpp"

namespace agrn {

namespace wct = agrn_args::worker_ct;
namespace wcrt = agrn_args::worker_common;

// ---- compile-time args (identical scalar prefix for reader / compute / writer) ----
// tile-rows of the slice (leading dims folded)
constexpr uint32_t R = get_compile_time_arg_val(wct::R);
// tile-columns of the local slice
constexpr uint32_t Wlt = get_compile_time_arg_val(wct::WLT);
// W members per row-group
constexpr uint32_t K = get_compile_time_arg_val(wct::K);
// row-groups
constexpr uint32_t n_groups = get_compile_time_arg_val(wct::N_GROUPS);
// tile-rows of the first `big` groups
constexpr uint32_t rows_hi = get_compile_time_arg_val(wct::ROWS_HI);
// groups with rows_hi tile-rows (rest rows_hi - 1)
constexpr uint32_t big = get_compile_time_arg_val(wct::BIG);
// tile-columns per member (last: remainder)
constexpr uint32_t cw_nom = get_compile_time_arg_val(wct::CW_NOM);
// logical grid width (linear worker index)
constexpr uint32_t grid_x = get_compile_time_arg_val(wct::GRID_X);
// group size (chips)
constexpr uint32_t G = get_compile_time_arg_val(wct::G);
// stats per row (RMS 1: sumsq; LN 3: m, T, K)
constexpr uint32_t nstats = get_compile_time_arg_val(wct::NSTATS);
// ceil(G * K / 32)
constexpr uint32_t gather_tiles = get_compile_time_arg_val(wct::GATHER_TILES);
constexpr bool is_ln = get_compile_time_arg_val(wct::IS_LN) != 0;
constexpr bool has_gamma = get_compile_time_arg_val(wct::HAS_GAMMA) != 0;
constexpr bool has_beta = get_compile_time_arg_val(wct::HAS_BETA) != 0;
constexpr bool gamma_is_tile = get_compile_time_arg_val(wct::GAMMA_IS_TILE) != 0;
constexpr uint32_t x_page_bytes = get_compile_time_arg_val(wct::X_PAGE_BYTES);
constexpr uint32_t out_page_bytes = get_compile_time_arg_val(wct::OUT_PAGE_BYTES);
constexpr uint32_t gamma_elem_bytes = get_compile_time_arg_val(wct::GAMMA_ELEM_BYTES);
// valid columns of the last local tile (1..32)
constexpr uint32_t w_valid_last = get_compile_time_arg_val(wct::W_VALID_LAST);
constexpr uint32_t W_local = get_compile_time_arg_val(wct::W_LOCAL);
// output tile-columns
constexpr uint32_t Wt = get_compile_time_arg_val(wct::WT);
// W_local % 32 != 0: staged gather + assembly
constexpr bool is_ru = get_compile_time_arg_val(wct::IS_RU) != 0;
constexpr bool x_is_f32 = get_compile_time_arg_val(wct::X_IS_F32) != 0;
constexpr uint32_t out_elem_bytes = get_compile_time_arg_val(wct::OUT_ELEM_BYTES);
constexpr uint32_t n_ports = get_compile_time_arg_val(wct::N_PORTS);
// R_U: source tiles per output tile (max)
constexpr uint32_t assemble_src_max = get_compile_time_arg_val(wct::ASSEMBLE_SRC_MAX);
// cb_gamma page (2 faces of a gamma tile)
constexpr uint32_t gamma_page_bytes = get_compile_time_arg_val(wct::GAMMA_PAGE_BYTES);
// gamma DRAM page (stick or tile)
constexpr uint32_t gamma_src_page_bytes = get_compile_time_arg_val(wct::GAMMA_SRC_PAGE_BYTES);
// HEIGHT / WIDTH_SHARDED input: cb_x is backed on the resident shard (zero-copy), worker identity comes from the shard
// map (common args), and the W tail of the caller's shard is masked in compute (never zeroed in place)
constexpr bool x_sharded = get_compile_time_arg_val(wct::X_SHARDED) != 0;
// tile-rows of the last row-group
constexpr uint32_t last_crt = get_compile_time_arg_val(wct::LAST_CRT);
// cb_out_block is backed on the own slice of this core's output shard (HEIGHT, one tile-row per shard): normalize
// packs the pages into their final place, there is no own write
constexpr bool out_in_place = get_compile_time_arg_val(wct::OUT_IN_PLACE) != 0;
// WIDTH_SHARDED row-owner pre-combine: member m owns tile-rows [m * rows_per_owner, ...); the k members' partials of
// a row are combined on its owner into ONE record per (row, stat) before the fabric round, the owner combines the G
// chips' records after it and returns the final per-row stats to every member
constexpr bool pre_combine = get_compile_time_arg_val(wct::PRE_COMBINE) != 0;
// tile-rows per pass of the per-row CBs
constexpr uint32_t row_chunk = get_compile_time_arg_val(wct::ROW_CHUNK);
// pre_combine only
constexpr uint32_t rows_per_owner = get_compile_time_arg_val(wct::ROWS_PER_OWNER);
// own-ready bands (OVERLAP): > 1 — the writer announces its own block on band g * own_bands / n_groups (a global
// semaphore per band on every port core) instead of the single program semaphore sem_own_ready
constexpr uint32_t own_bands = get_compile_time_arg_val(wct::OWN_BANDS);
// RMS with gamma (OVERLAP): x * gamma is computed into cb_xg while the stats round runs (x * r * g = (x * g) * r),
// leaving one multiply per tile on the critical path after the stats arrive
constexpr bool xg_pre = get_compile_time_arg_val(wct::XG_PRE) != 0;
// Own-entry staging (Perf 1, OVERLAP): each port's own-entry walk is cut into chunks of st_rp (= run_pages) pages;
// chunk g = lane * st_nch + c lives in cb_stage of one active worker (stage_chunk_home). Every worker writes each of
// its normalized pages to its chunk home at the page's walk position, then increments one counter on every port, so the
// port reads each own packet with at most 2 L1 reads instead of DRAM bank-run reads after the own write.
// Raw NoC on purpose (no kernel_lib helper scatters block pages to per-chunk L1 homes in another core's walk order):
// measured Perf 1 — focus 29.18 -> 28.37 us, 640x1792 105.2 -> 79.2 us, 2048x1280 255.2 -> 181.9 us (changelog).
constexpr bool stage_on = get_compile_time_arg_val(wct::STAGE_ON) != 0;
// links (lanes)
constexpr uint32_t st_L = get_compile_time_arg_val(wct::ST_L);
constexpr uint32_t st_nb = get_compile_time_arg_val(wct::ST_NB);
// walk cols_eff
constexpr uint32_t st_cols = get_compile_time_arg_val(wct::ST_COLS);
constexpr uint32_t st_row_stride = get_compile_time_arg_val(wct::ST_ROW_STRIDE);
constexpr uint32_t st_slot_stride = get_compile_time_arg_val(wct::ST_SLOT_STRIDE);
// sharded output: lane units are tile-rows
constexpr bool st_by_row = get_compile_time_arg_val(wct::ST_BY_ROW) != 0;
constexpr uint32_t ST_MAX_LANES = agrn_args::STAGE_MAX_LANES;
constexpr uint32_t ST_MAX_NB = agrn_args::STAGE_MAX_NB;
// staged units per lane
constexpr uint32_t ST_LANES_IDX = wct::ST_LANES;
// per bank: its first page in the lane walk
constexpr uint32_t ST_UNIT_OFF_IDX = wct::ST_UNIT_OFF;
// pages per chunk (= run_pages)
constexpr uint32_t st_rp = get_compile_time_arg_val(wct::ST_RP);
// chunks per lane (max over lanes)
constexpr uint32_t st_nch = get_compile_time_arg_val(wct::ST_NCH);
// staging cores (active workers)
constexpr uint32_t st_nact = get_compile_time_arg_val(wct::ST_NACT);
// common-arg index of their NoC coords
constexpr uint32_t st_tbl = get_compile_time_arg_val(wct::ST_TBL);
// port readiness counter (L1 address)
constexpr uint32_t st_ctr = get_compile_time_arg_val(wct::ST_CTR);
// Own-entry pull (Refinement 3 of the reiterate run, OVERLAP; host knob OWN_PULL, gated to small per-worker blocks):
// the writer announces own_ready as soon as its normalized block sits in cb_out_block — BEFORE the DRAM own write —
// and the ports pull the own entry page by page straight from the workers' cb_out_block (port own_from_dst = 0).
// No staging hop and no write barrier between the normalize and the readiness signal. Excludes stage_on.
constexpr bool own_pull = get_compile_time_arg_val(wct::OWN_PULL) != 0;
// Direct own-entry staging (reiterate Refinement 3, OVERLAP; host knobs STAGE_DIRECT / STAGE_DIRECT_PACKETS): an own
// page of the first direct packets of its lane goes straight into its packet slot of cb_port_chunks on both ports of
// the lane (common-arg table st_dtbl: per own-slot page rr * Wlt + jj, lane << 16 | page in the port CB; direct iff
// that page < st_dlim), so the port pushes those packets without reading them; the other pages keep their chunk homes.
constexpr bool st_direct = get_compile_time_arg_val(wct::ST_DIRECT) != 0;
constexpr uint32_t st_dtbl = get_compile_time_arg_val(wct::ST_DTBL);
constexpr uint32_t st_dlim = get_compile_time_arg_val(wct::ST_DLIM);
// every own page of every lane is direct: the ports wait only sem_direct, so no st_ctr increments (nor re-arm)
constexpr bool st_all_direct = get_compile_time_arg_val(wct::ST_ALL_DIRECT) != 0;
// direct copies split over both NoCs (host knob STAGE_DIRECT_SPLIT_NOC): the writer (NoC1) writes the fwd ports'
// copies, the worker's reader (NoC0, idle by then) the bwd ports' — the two copies of a lane converge on two
// neighbouring port cores, and one NoC carrying both was the bound of the hand-off (measured: barrier max ~1.1 us both,
// ~0.55 us one)
constexpr bool st_dsplit = get_compile_time_arg_val(wct::ST_DSPLIT) != 0;
// TensorAccessorArgs follow (reader / writer)
constexpr uint32_t WORKER_CT_ARGS = wct::COUNT;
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
// Stats per row in the stats table, the gather and the combine: under ln_k_is_m the table carries [m, T] only — the K
// record would be m's bit for bit, so the combine's M2 reads T where it computed T - n (m - K)^2 (exactly T, since
// m_j - K_j == 0). Must match the host's slot_bytes (nstats_t). fp32 DEST / pre_combine / RMS: nstats_t == nstats.
constexpr bool drop_k = ln_k_is_m;
constexpr uint32_t nstats_t = drop_k ? nstats - 1 : nstats;
constexpr uint32_t P = G * KT;             // stats partitions per row of the cross-chip combine
constexpr uint32_t gt_pc = (K + 31) / 32;  // gather tiles of the on-chip pre-combine (P = K)
constexpr uint32_t n_owners = pre_combine ? (R + rows_per_owner - 1) / rows_per_owner : 0;
constexpr uint32_t nfinal = is_ln ? 2 : 1;  // final stats per row returned by the owners (inv | mean, rstd)
constexpr uint32_t TILE = 32;
constexpr uint32_t FACE = 16;

// ---- common runtime args ----
constexpr uint32_t CRT_X_ADDR = wcrt::X_ADDR;
// own-slice write target: output (aligned) / staging (R_U)
constexpr uint32_t CRT_DST_ADDR = wcrt::DST_ADDR;
// output (R_U assembly)
constexpr uint32_t CRT_OUT_ADDR = wcrt::OUT_ADDR;
constexpr uint32_t CRT_GAMMA_ADDR = wcrt::GAMMA_ADDR;
constexpr uint32_t CRT_BETA_ADDR = wcrt::BETA_ADDR;
constexpr uint32_t CRT_EPS_BITS = wcrt::EPS_BITS;
constexpr uint32_t CRT_INV_W_BITS = wcrt::INV_W_BITS;
constexpr uint32_t CRT_P = wcrt::P;
// bit q set: slot q lands in the bwd hub (host check; the table is multicast to every core)
constexpr uint32_t CRT_HUB_MASK = wcrt::HUB_MASK;
// NoC x | y << 16
constexpr uint32_t CRT_FWD_HUB = wcrt::FWD_HUB;
constexpr uint32_t CRT_BWD_HUB = wcrt::BWD_HUB;
// STATS_DIRECT_FAR: the port that sends this chip's own stats slot to the ring-opposite chip when it is not a hub
// (link 1 of the far route's first-hop direction): it gets the records too. 0: none.
constexpr uint32_t CRT_FAR_PORT = wcrt::FAR_PORT;
// n_ports linear logical indices
constexpr uint32_t CRT_PORTS = wcrt::PORTS;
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
#if defined(AGRN_GF)
    // gather_first: the cores of slice s's rectangle (common args: x0, y0, w, h per s = 1..G-1, row-major index i <
    // n_act) normalize slice (p + s) % G of worker i's row-group, from the raw x tiles the peers' ports land in their
    // cb_x (the chip's notifier multicasts sem_raw over the rectangle once the slice landed)
    constexpr uint32_t n_act = n_groups * K;
    if (idx >= n_act) {
        const uint32_t lx = get_absolute_logical_x(), ly = get_absolute_logical_y();
        for (uint32_t s = 1; s < G; ++s) {
            const uint32_t b = AGRN_GF_RECT_IDX + 4 * (s - 1);
            const uint32_t x0 = get_common_arg_val<uint32_t>(b), y0 = get_common_arg_val<uint32_t>(b + 1);
            const uint32_t rw = get_common_arg_val<uint32_t>(b + 2), rh = get_common_arg_val<uint32_t>(b + 3);
            if (lx >= x0 && lx < x0 + rw && ly >= y0 && ly < y0 + rh) {
                const uint32_t i = (ly - y0) * rw + (lx - x0);
                if (i < n_act) {
                    WorkerId w = worker_from_idx(i, K, n_groups, rows_hi, big, cw_nom, Wlt, last_crt);
                    w.s = s;
                    return w;
                }
            }
        }
    }
#endif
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

// st_dsplit, reader side (NoC0): once the writer saw the whole block packed (sem_out_local), the bwd ports' copies of
// my direct pages (cb_out_block is resident: nothing pops or overwrites it), one barrier, then their increments.
inline void stage_direct_bwd(const WorkerId& w) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_out_local)), 1);
    const uint32_t blk = get_write_ptr(cb_out_block);  // the block's base (this RISC never pushes it)
    const uint32_t chunks = get_write_ptr(cb_port_chunks);
    uint32_t lanes = 0;
    for (uint32_t r = 0; r < w.crt; ++r) {
        for (uint32_t j = 0; j < w.cw; ++j) {
            const uint32_t e = get_common_arg_val<uint32_t>(st_dtbl + (w.row_start + r) * Wlt + w.w_start + j);
            if ((e & 0xFFFF) < st_dlim) {
                const uint32_t xy = get_common_arg_val<uint32_t>(CRT_PORT_NOC + st_L + (e >> 16));
                noc_async_write(
                    blk + (r * w.cw + j) * out_page_bytes,
                    get_noc_addr(xy & 0xFFFF, xy >> 16, chunks + (e & 0xFFFF) * out_page_bytes),
                    out_page_bytes);
                lanes |= 1u << (e >> 16);
            }
        }
    }
    // the copies only need to have left this core before the increments: same NoC / VC / route to the same port
    // cores, so they land in order; the write acks are collected after the increments (Perf 2 tail_v2)
    noc_async_writes_flushed();
    inc_direct(lanes, 1, 2);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

inline void stage_dist_block(const WorkerId& w, uint32_t p) {
    const uint32_t blk = get_read_ptr(cb_out_block);
    const uint32_t stage = get_write_ptr(cb_stage);  // same address on every core (unused if every page is direct)
    [[maybe_unused]] const uint32_t chunks = get_write_ptr(cb_port_chunks);  // same address on every core
    uint32_t direct_lanes = 0;                                               // lanes I wrote direct pages to
    constexpr uint32_t d_end = st_dsplit ? 1u : 2u;  // the directions whose copies this writer writes
    if constexpr (st_dsplit) {
        // hand the bwd copies to the reader (NoC0) as soon as the block is packed
        cb_wait_front(cb_out_block, w.crt * w.cw);
        noc_semaphore_inc(get_noc_addr(get_semaphore(sem_out_local)), 1);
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
                    for (uint32_t d = 0; d < d_end; ++d) {
                        const uint32_t xy = get_common_arg_val<uint32_t>(CRT_PORT_NOC + d * st_L + (e >> 16));
                        noc_async_write(
                            blk + t * out_page_bytes, get_noc_addr(xy & 0xFFFF, xy >> 16, dst_l1), out_page_bytes);
                    }
                    direct_lanes |= 1u << (e >> 16);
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
        if constexpr (st_all_direct) {
            // every write went to the port cores the increments below go to (same NoC / VC / route: in order); the
            // acks are collected by the own write's barrier (Perf 2 tail_v2)
            noc_async_writes_flushed();
        } else {
            noc_async_write_barrier();
        }
    }
    AGRN_ZONE("wr_stage_inc");
    if constexpr (st_direct) {
        // the direct packets first: one increment per lane I wrote to, on its ports (program semaphore)
        inc_direct(direct_lanes, 0, d_end);
    }
    for (uint32_t i = 0; i < (st_all_direct ? 0u : 2 * st_L); ++i) {
        const uint32_t x = get_common_arg_val<uint32_t>(CRT_PORT_NOC + i);
        noc_semaphore_inc(get_noc_addr(x & 0xFFFF, x >> 16, st_ctr), 1);
    }
    noc_async_atomic_barrier();
}
#endif

}  // namespace agrn
