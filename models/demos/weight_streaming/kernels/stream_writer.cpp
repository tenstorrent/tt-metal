// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream's BRISC kernel (NOC0), one a group core. Core J of a group is (column C, row Y) = (J / HALF,
// J % HALF) of the group's two columns of HALF = GC / 2 cores; its partner is (1 - C, Y). The core computes the experts
// in its group's order table (expert id | slot << 16 a word) as a K-split group: it holds the gate/up K tiles
// [KSL Y, KSL (Y + 1)) of its column's pairs, x rows go partner to partner, the partials are reduce-scattered down the
// column, and the h rows are chained to every core of the group (see stream.py).
//
// Setup: the counts (one DRAM page, into counts L1 + 64: counts[16 + e] = expert e's token count) and this group's
// table (one DRAM page per group, see stream_reader.cpp / schedule.make_tables) into L1, then counts word 0 = 1 tells
// the other RISCs they are in place. A row is 32 tokens of an expert; the stream's rows q count over the experts in
// order (total_rows).
//
// Then one non-blocking loop, each step a call of every queue (a queue returns whether it did something), until all
// are done:
//   forward_h_down    h chain one row down (NOC0): forwards the h row parts whose leader row is at or above this row
//   read_own_weights  the chip's own experts from DRAM into their weight slots (chunk reads, D in flight)
//   send_x_row        column 0 only: the tilized x row (compute wrote it into the x ring) to the partner
//   gather_x          this core's x rows (q % 2 == C) from DRAM into CB 7: its KSL K tiles of each of 32 tokens
//   send_h_tile       the folded h tile of each row to the row's leader (column C, row q % HALF)
//   lead_h_row        column 0 only: a leader's column part of its h row (rows q % HALF == Y) to the partner
//   send_partials / forward_landing_credits  the K split's partials to their owners, landing credits down the column
// Column 1's x sends and h leads go from its NCRISC on NOC1 (stream_reader.cpp), as do the h chain one row up and the
// down outputs.
//
// Compile-time args: 0 KT (gate/up K tiles), 1 BK (= KSL), 2 KTD (h tiles a row), 3 DCOLS (down columns a core),
// 4 GC (group cores), 5 G (unused), 6 NS (h ring rows), 7 h ring L1, 8 h flags L1, 9-12 group rectangle NOC0
// (unused), 13 h tile bytes, 14 HT (unused), 15 RMAX (rows an expert can have), 16 x row bytes (DRAM page),
// 17 counts L1, 18 token id scratch L1, 19 NEXP, 20 NX (x ring rows), 21 x ring L1, 22 x flags L1, 23 unused,
// 24 x tile bytes, 25 table L1, 26 table page bytes, 27 gate/up weight slots L1, 28 down weight slots L1, 29 slot
// arrival words L1, 30 slot freed words L1, 31 CHT (tiles a DRAM chunk), 32 weight tile bytes, 33 D (chunk reads in
// flight), then TensorAccessorArgs of out (unused), x, token ids, counts, tables, own slices.
// Runtime args: 0 J, 1 g, 2 experts in the order table, 3 / 4 NoC x of columns 0 / 1, 5 NoC y of row 0, 6 out addr
// (unused), 7 x addr, 8 token ids addr, 9 counts addr, 10 stamps L1, 11 tables addr, 12 own slices addr.
// Defines (L1 addresses of 16 B-word arrays unless noted): WL_K (weight slots), WL_HP (h pieces, 1), WL_XP (unused),
// WL_HCRED (h ring credits), WL_KS (KSL), WL_KS_XCRED (x ring credits: word 0 this core's, word 1 the partner's),
// WL_KS_D (partial landing slots), WL_KS_LAND (landing tiles), WL_KS_LFLAGS (landing flags), WL_KS_LCRED (landing
// credits, word o: row o's), WL_KS_PTILE (partial tile bytes), WL_KS_SCR (scratch words: 0 x flag source, 1 partial
// flag source, 4 PAVAIL, 5 PDONE), WL_KS_BAL (partial owners this BRISC serves), WL_KS_XRM (CB 7 depth in rows).
#include "api/dataflow/dataflow_api.h"

// WL_HCRED: h ring slot credits. Every core's NCRISC writes the count of h rows its compute has consumed (and so its
// forwarders passed) into word Y of each core of its column and word HALF of its partner; a write of row q into core
// X's ring slot (an h tile to its leader, a chain start to the partner, a hop) waits for X's count >= q - NS + 1.
// Without it the ring depth NS alone had to cover the cores' skew (PCC dips in the K split).
#define HCRED_OK(word, q) \
    ((q) < NS || *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(WL_HCRED + (word) * 16) >= (q) - NS + 1)
constexpr uint32_t x_gather_cb = tt::CBIndex::c_7;
constexpr uint32_t h_cb = tt::CBIndex::c_16;
constexpr uint32_t x_tilized_cb = tt::CBIndex::c_8;
// semaphores: h tiles arrived at this leader, the h chain's flag source, SEM_SCRX unused (see x_flag_src)
constexpr uint32_t SEM_HARR = 1, SEM_SCR = 2, SEM_SCRX = 4;
#ifndef WL_K
#define WL_K 3
#endif
constexpr uint32_t K = WL_K;  // weight slots a core
// columns whose h leader rows this BRISC sends (bit c; column 1's go from its NCRISC on NOC1)
constexpr uint32_t H_COLS = 1;

// An h row part (T tiles of tb bytes) moves in P pieces, split on tile boundaries, piece p followed by its own flag
// at word p of the slot's 16 B (same command buffer, NoC and VC: after its piece), sent from word p of the 16 B flag
// source (a NoC write keeps the address's offset within 16 B: an origin's scratch holds its value in all four words).
// A forwarder passes piece p on as soon as its flag has landed (cut-through), from its own flag word p (value q + 1,
// stable until the slot's credit); a slot is complete once word P - 1 has landed (every piece of a slot comes from
// one sender, in order). WL_HP is 1: one piece.
#ifndef WL_HP
#define WL_HP 1
#endif
constexpr uint32_t HP = WL_HP;
template <uint32_t T, uint32_t P>
FORCE_INLINE void piece_data(uint32_t p, uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t tb) {
    const uint32_t o = (p * T / P) * tb, n = ((p + 1) * T / P) * tb - o;
    noc_async_write(src + o, get_noc_addr(x, y, dst + o), n);
}
FORCE_INLINE void piece_flag(uint32_t p, uint32_t x, uint32_t y, uint32_t flag_src, uint32_t flag_dst) {
    noc_async_write(flag_src + 4 * p, get_noc_addr(x, y, flag_dst + 4 * p), 4);
}
template <uint32_t T, uint32_t P>
FORCE_INLINE void piece_hop(
    uint32_t p, uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t tb, uint32_t flag_src, uint32_t flag_dst) {
    piece_data<T, P>(p, src, x, y, dst, tb);
    piece_flag(p, x, y, flag_src, flag_dst);
}

// h chain routing in a column of HALF rows for an h row part whose leader is row r: does row y pass it one row down
// (this BRISC, NOC0)? From r down to the last row. (The NCRISC passes it one row up, on NOC1, from r up to row 0.)
template <uint32_t HALF>
FORCE_INLINE bool chain_down(uint32_t y, uint32_t r) {
    return r <= y && y + 1 < HALF;
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BK = get_compile_time_arg_val(1);
    constexpr uint32_t KTD = get_compile_time_arg_val(2);
    constexpr uint32_t DCOLS = get_compile_time_arg_val(3);
    constexpr uint32_t GC = get_compile_time_arg_val(4);
    constexpr uint32_t NS = get_compile_time_arg_val(6);
    constexpr uint32_t hring = get_compile_time_arg_val(7);
    constexpr uint32_t hflags = get_compile_time_arg_val(8);
    constexpr uint32_t htile = get_compile_time_arg_val(13);
    constexpr uint32_t RMAX = get_compile_time_arg_val(15);
    constexpr uint32_t xrow = get_compile_time_arg_val(16);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(17);
    constexpr uint32_t idx_l1 = get_compile_time_arg_val(18);
    constexpr uint32_t NEXP = get_compile_time_arg_val(19);
    constexpr uint32_t NX = get_compile_time_arg_val(20);
    constexpr uint32_t xring = get_compile_time_arg_val(21), xflags = get_compile_time_arg_val(22);
    constexpr uint32_t xtile = get_compile_time_arg_val(24);
    constexpr uint32_t table_l1 = get_compile_time_arg_val(25), TB = get_compile_time_arg_val(26);
    constexpr uint32_t wgu_ring = get_compile_time_arg_val(27), wd_ring = get_compile_time_arg_val(28);
    constexpr uint32_t warr_addr = get_compile_time_arg_val(29), freew_addr = get_compile_time_arg_val(30);
    constexpr uint32_t CHT = get_compile_time_arg_val(31), wtile = get_compile_time_arg_val(32);
    constexpr uint32_t D = get_compile_time_arg_val(33);
    constexpr auto out_args = TensorAccessorArgs<34>();
    constexpr auto x_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr uint32_t BPR = KT / BK;
    constexpr uint32_t WGU = KT * 2, WDN = KTD * DCOLS;            // gate/up and down tiles a slot
    constexpr uint32_t GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;  // chunks: gate/up, all
    static_assert(D >= 1 && D <= 8);
    constexpr uint32_t HALF = GC / 2;  // cores a column

    const uint32_t J = get_arg_val<uint32_t>(0), g = get_arg_val<uint32_t>(1), n_order = get_arg_val<uint32_t>(2);
    const uint32_t col_x[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)};
    const uint32_t ny0 = get_arg_val<uint32_t>(5);
    const uint32_t x_addr = get_arg_val<uint32_t>(7);
    const uint32_t idx_addr = get_arg_val<uint32_t>(8), counts_addr = get_arg_val<uint32_t>(9);
    const uint32_t C = J / HALF, Y = J % HALF;
    const auto x_rows = TensorAccessor(x_args, x_addr, xrow);
    const auto idx_pages = TensorAccessor(idx_args, idx_addr, RMAX * 32 * 4);
    const auto counts_pages = TensorAccessor(counts_args, counts_addr, NEXP * 4);
    const auto tables = TensorAccessor(table_args, get_arg_val<uint32_t>(11), TB);
    const auto own_slices = TensorAccessor(w_args, get_arg_val<uint32_t>(12), wtile);

    // The table: word 0 E, word 1 + s slot s's occupant count, word 1 + K + s the offset of slot s's entries (4 words
    // an occupant: word 0 expert | kind << 16 (bits 16-17, kind 1 = own) | ..., word 3 the own expert's index in the
    // chip's slices); word 16 + n the order (expert | slot << 16).
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_l1);
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);
    volatile tt_l1_ptr uint32_t* order = tab + 16;
    noc_async_read_page(0, counts_pages, counts_l1 + 64);
    noc_async_read_page(g, tables, table_l1);
    noc_async_read_barrier();
    counts[0] = 1;
    auto rows_of = [&](uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; };  // n-th expert's rows
    uint32_t total_rows = 0;
    for (uint32_t n = 0; n < n_order; ++n) {
        total_rows += rows_of(n);
    }

    // ---- gather_x: this core's x rows q of the stream, those with q % 2 == C (its partner gathers the others):
    // 32 token rows x KSL K tiles from K tile KSL Y (KSL x 64 B reads) into CB 7. Pipelined: the token ids of KS_IB
    // rows of an expert come in one read (token id scratch, KS_IB x 128 B), and the data reads of as many of this
    // core's rows as CB 7 has room for are issued before one wait (state 0 idle, 1 ids requested, 2 rows requested).
    constexpr uint32_t KSL = WL_KS, KS_IB = 8;
    auto l1_word = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };
    const uint32_t x_k_offset = KSL * Y * 64;
    // (gather position: order index, row in the expert, stream row; the buffered token ids: expert, first row, rows)
    uint32_t gx_n = 0, gx_r = 0, gx_q = 0, gx_state = 0, gx_pending = 0, ids_n = 0xFFFFFFFF, ids_r0 = 0, ids_cnt = 0;
    // (CB 7 is a ring of WL_KS_XRM rows: a batch's rows after the first wrap round it)
    const uint32_t gather_base = get_write_ptr(x_gather_cb);
    constexpr uint32_t GATHER_ROW = KSL * 2048, GATHER_SIZE = WL_KS_XRM * GATHER_ROW;
    auto next_gather_row = [&]() {  // advance (gx_n, gx_r, gx_q) to this core's next row (or past the last expert)
        while (true) {
            while (gx_n < n_order && gx_r >= rows_of(gx_n)) {
                ++gx_n;
                gx_r = 0;
            }
            if (gx_n >= n_order || gx_q % 2 == C) {
                return;
            }
            ++gx_r;
            ++gx_q;
        }
    };
    auto gather_x = [&]() -> bool {
        if (gx_state != 0) {
            if (!ncrisc_noc_reads_flushed(noc_index)) {
                return false;
            }
            if (gx_state == 2) {
                cb_push_back(x_gather_cb, KSL * gx_pending);
                gx_pending = 0;
            }
            gx_state = 0;
            return true;
        }
        next_gather_row();
        if (gx_n >= n_order) {
            return false;
        }
        if (ids_n != gx_n || gx_r < ids_r0 ||
            gx_r >= ids_r0 + ids_cnt) {  // ids of this row not in the buffer: read KS_IB rows'
            ids_n = gx_n;
            ids_r0 = gx_r;
            ids_cnt = rows_of(gx_n) - gx_r < KS_IB ? rows_of(gx_n) - gx_r : KS_IB;
            noc_async_read(idx_pages.get_noc_addr(order[gx_n] & 0xFFFF) + gx_r * 32 * 4, idx_l1, ids_cnt * 32 * 4);
            gx_state = 1;
            return true;
        }
        // data reads of this core's rows while their ids are buffered and CB 7 has room
        while (gx_n < n_order && ids_n == gx_n && gx_r >= ids_r0 && gx_r < ids_r0 + ids_cnt &&
               cb_pages_reservable_at_back(x_gather_cb, KSL * (gx_pending + 1))) {
            cb_reserve_back(x_gather_cb, KSL * (gx_pending + 1));
            volatile tt_l1_ptr uint32_t* idx = l1_word(idx_l1 + (gx_r - ids_r0) * 32 * 4);
            uint32_t l1 =
                gather_base + (get_write_ptr(x_gather_cb) - gather_base + gx_pending * GATHER_ROW) % GATHER_SIZE;
            for (uint32_t i = 0; i < 32; ++i, l1 += KSL * 64) {
                noc_async_read(x_rows.get_noc_addr(idx[i]) + x_k_offset, l1, KSL * 64);
            }
            ++gx_pending;
            ++gx_r;
            ++gx_q;
            next_gather_row();
        }
        if (gx_pending) {
            gx_state = 2;
            return true;
        }
        return false;
    };
    // ---- read_own_weights: the slots' occupants of kind own, in each slot's order, slots in turn. Once the NCRISC has
    // freed the slot's previous occupant (freed word s >= k), this core's slice of the expert is read from DRAM into
    // the slot in PK chunks of CHT tiles (chunk q = (own index GC + J) PK + u is CHT tiles in DRAM bank q % 8,
    // weights.slice_layout), with transaction ids 1..D, at most D in flight, retired in order; the slot's arrival word
    // is PK k + chunks landed. No fabric arrival can be in flight for the slot meanwhile: the slot's next occupant's
    // sender waits for its credit, sent only after this one is computed and forwarded.
    volatile tt_l1_ptr uint32_t* warr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(warr_addr);
    volatile tt_l1_ptr uint32_t* freew = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freew_addr);
    auto slot_entry = [&](uint32_t s, uint32_t k) { return tab + tab[1 + K + s] + 4 * k; };
    // (own_k[s]: slot s's next occupant to look at; own_slot / own_busy: the occupant being read)
    uint32_t own_slot = 0, own_k[K] = {}, own_issued = 0, own_landed = 0, n_own = 0;
    bool own_busy = false;
    auto find_own_slot = [&]() {  // a slot whose next own occupant may be read now (its previous one freed)
        invalidate_l1_cache();
        for (uint32_t t = 0; t < K; ++t) {
            const uint32_t s = (own_slot + t) % K;
            while (own_k[s] < tab[1 + s] && ((slot_entry(s, own_k[s])[0] >> 16) & 3) != 1) {
                ++own_k[s];
            }
            if (own_k[s] < tab[1 + s] && freew[s * 4] >= own_k[s]) {
                own_slot = s;
                return true;
            }
        }
        return false;
    };
    auto read_own_weights = [&]() -> bool {
        bool did = false;
        if (!own_busy) {
            if (!find_own_slot()) {
                return false;
            }
            own_busy = true;
            own_issued = own_landed = 0;
        }
        const uint32_t s = own_slot, k = own_k[s];
        if (own_landed < own_issued) {  // (retired only once done: a barrier would stall this RISC's x / h queues)
            const uint32_t trid = 1 + own_landed % D;
            if (ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                ++own_landed;
                warr[s * 4] = PK * k + own_landed;
                did = true;
            }
        }
        if (own_issued < PK && own_issued - own_landed < D) {
            const uint32_t u = own_issued;
            const uint32_t q = (slot_entry(s, k)[3] * GC + J) * PK + u;  // chunk q of the chip's own slices
            const uint32_t dst =
                u < GU_PK ? wgu_ring + (s * WGU + u * CHT) * wtile : wd_ring + (s * WDN + (u - GU_PK) * CHT) * wtile;
            noc_async_read_set_trid(1 + u % D);
            noc_async_read(own_slices.get_noc_addr((q / 8) * CHT * 8 + q % 8), dst, CHT * wtile);
            noc_async_read_set_trid(0);
            ++own_issued;
            did = true;
        }
        if (own_landed >= PK) {
            own_busy = false;
            ++own_k[s];
            ++n_own;
            own_slot = (s + 1) % K;
        }
        return did;
    };
    auto own_weights_done = [&]() {
        for (uint32_t s = 0; s < K; ++s) {
            if (own_k[s] < tab[1 + s]) {
                return false;
            }
        }
        return !own_busy;
    };
    // ---- send_h_tile: the h tile of stream row h_sent (CB 16) -> the row's leader (column C, row h_sent % HALF), at
    // position C HALF + Y of its ring slot h_sent % NS, then the leader's SEM_HARR incremented
    uint32_t h_sent = 0;
    const uint32_t harr = get_semaphore(SEM_HARR);
    auto send_h_tile = [&]() -> bool {
        if (h_sent >= total_rows || !cb_pages_available_at_front(h_cb, 1)) {
            return false;
        }
        invalidate_l1_cache();
        if (!HCRED_OK(h_sent % HALF, h_sent)) {  // (the row's leader has consumed row h_sent - NS)
            return false;
        }
        const uint32_t lx = col_x[C], ly = ny0 + h_sent % HALF, arr = harr;
        noc_async_write(
            get_read_ptr(h_cb), get_noc_addr(lx, ly, hring + ((h_sent % NS) * KTD + C * HALF + Y) * htile), htile);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lx, ly, arr), 1);
        cb_pop_front(h_cb, 1);
        ++h_sent;
        return true;
    };
    // ---- lead_h_row: as the leader of rows q with q % HALF == Y, once all HALF tiles of the column's part of the
    // row have arrived here (SEM_HARR >= HALF (h_led + 1)), start its chain: the part is in place here; flag it
    // locally, send it with its flag to the partner, and the forwarders of both columns take it on from there
    uint32_t h_led = 0, lead_row = Y;
    const uint32_t h_flag_src_addr = get_semaphore(SEM_SCR);
    volatile tt_l1_ptr uint32_t* h_flag_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_flag_src_addr);
    auto lead_h_row = [&]() -> bool {
        if (!((H_COLS >> C) & 1) || lead_row >= total_rows) {  // (column 1's leaders send on NOC1 from the NCRISC)
            return false;
        }
        invalidate_l1_cache();
        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(harr) < HALF * (h_led + 1)) {
            return false;
        }
        const uint32_t part = hring + ((lead_row % NS) * KTD + C * HALF) * htile;
        for (uint32_t p = 0; p < 4; ++p) {  // (all four words: see piece_hop)
            h_flag_src[p] = lead_row + 1;
        }
        if (!HCRED_OK(HALF, lead_row)) {  // (the partner has consumed row lead_row - NS)
            return false;
        }
        const uint32_t hf = hflags + ((lead_row % NS) * 2 + C) * 16;
        for (uint32_t p = 0; p < HP; ++p) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hf)[p] = lead_row + 1;
        }
        for (uint32_t p = 0; p < HP; ++p) {
            piece_hop<HALF, HP>(p, part, col_x[1 - C], ny0 + Y, part, htile, h_flag_src_addr, hf);
        }
        noc_async_writes_flushed();
        ++h_led;
        lead_row += HALF;
        return true;
    };
    // (always total_rows: the down outputs go to DRAM from the NCRISC; its check in the loop's exit is kept because
    // removing it changes the compiled image)
    uint32_t drained = total_rows;
    auto wall = []() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    // (unused: removing it changes the compiled image)
    const uint32_t x_flag_src_addr = get_semaphore(SEM_SCRX);
    volatile tt_l1_ptr uint32_t* x_flag_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x_flag_src_addr);
    // ---- send_x_row (column 0; column 1's on the NCRISC, NOC1 west): compute tilized this core's x row x_row straight
    // into x ring slot x_row % NX and signalled it with one CB 8 page. Once the partner has consumed row x_row - NX
    // (XCRED word 1), send the row to the partner's same slot with flag word C of the slot's 2 (from one command
    // buffer: the flag lands after the payload), then flag it here - after the send has left, so compute cannot reuse
    // the slot under it.
    uint32_t x_row = C;
    auto x_rows_done = [&]() { return C != 0 || x_row >= total_rows; };
    auto send_x_row = [&]() -> bool {
        if (C != 0 || x_row >= total_rows || !cb_pages_available_at_front(x_tilized_cb, 1)) {
            return false;
        }
        if (x_row >= NX) {
            invalidate_l1_cache();
            if (*l1_word(WL_KS_XCRED + 16) < x_row - NX + 1) {
                return false;
            }
        }
        {
            const uint32_t a = xring + (x_row % NX) * KSL * xtile, fl = xflags + ((x_row % NX) * 2 + C) * 16;
            *l1_word(WL_KS_SCR) = x_row + 1;
            noc_async_write(a, get_noc_addr(col_x[1 - C], ny0 + Y, a), KSL * xtile);
            noc_async_write(WL_KS_SCR, get_noc_addr(col_x[1 - C], ny0 + Y, fl), 4);
            noc_async_writes_flushed();
            *l1_word(fl) = x_row + 1;
            cb_pop_front(x_tilized_cb, 1);
            x_row += 2;
            return true;
        }
        // (unreachable: an earlier version's fan-out of a CB 8 row to both columns; removing it changes the compiled
        // image)
        if (C != 0 || x_row >= total_rows || !cb_pages_available_at_front(x_tilized_cb, KSL)) {
            return false;
        }
        if (x_row >= NX) {
            invalidate_l1_cache();
            if (*l1_word(WL_KS_XCRED) < x_row - NX + 1 || *l1_word(WL_KS_XCRED + 16) < x_row - NX + 1) {
                return false;
            }
        }
        const uint32_t dst = xring + (x_row % NX) * KSL * xtile, fl = xflags + ((x_row % NX) * 2 + C) * 16;
        *l1_word(WL_KS_SCR) = x_row + 1;
        const uint32_t src = get_read_ptr(x_tilized_cb);
        noc_async_write(src, get_noc_addr(col_x[C], ny0 + Y, dst), KSL * xtile);
        noc_async_write(WL_KS_SCR, get_noc_addr(col_x[C], ny0 + Y, fl), 4);
        noc_async_write(src, get_noc_addr(col_x[1 - C], ny0 + Y, dst), KSL * xtile);
        noc_async_write(WL_KS_SCR, get_noc_addr(col_x[1 - C], ny0 + Y, fl), 4);
        noc_async_writes_flushed();
        cb_pop_front(x_tilized_cb, KSL);
        x_row += 2;
        return true;
    };
    // ---- send_partials (K split): row q's 2 HALF partial tiles (CB 18; pair o's = partial tiles 2 o, 2 o + 1) to
    // their owners, the cores (C, o) of this column: into landing slot q % WL_KS_D at contributor Y, then flag word
    // q % WL_KS_D HALF + Y = q + 1, once o has consumed row q - WL_KS_D (LCRED word o). By distance, not direction:
    // this BRISC serves itself and the next WL_KS_BAL - 1 rows down (wrapping round the column's NoC ring on NOC0), the
    // NCRISC the rest, up on NOC1: every core the same share. PAVAIL (scratch word 4) = q + 1 tells the NCRISC the row
    // is there; the row is popped once its PDONE (scratch word 5) reaches q + 1.
    // forward_landing_credits: this core's landing credits (LCRED word Y, kept by the NCRISC) to the rows below.
    constexpr uint32_t partials_cb = tt::CBIndex::c_18, KS_NW = 2 * HALF, KS_LT = 2 * HALF;
    constexpr uint32_t P_OWNERS = WL_KS_BAL;
    uint32_t p_row = 0, p_owners_sent = 0, lcred_sent = 0;
    bool p_ready = false;
    auto send_partials = [&]() -> bool {
        if (p_row >= total_rows) {
            return false;
        }
        if (!p_ready) {
            if (!cb_pages_available_at_front(partials_cb, KS_NW)) {
                return false;
            }
            p_ready = true;
            *l1_word(WL_KS_SCR + 16) = p_row + 1;      // this RISC's partial flag source
            *l1_word(WL_KS_SCR + 4 * 16) = p_row + 1;  // PAVAIL
        }
        bool did = false;
        const uint32_t src = get_read_ptr(partials_cb), sl = p_row % WL_KS_D;
        while (p_owners_sent < P_OWNERS) {
            const uint32_t owner = (Y + p_owners_sent) % HALF;
            if (p_row >= WL_KS_D) {
                invalidate_l1_cache();
                if (*l1_word(WL_KS_LCRED + owner * 16) < p_row - WL_KS_D + 1) {
                    return did;
                }
            }
            const uint32_t oy = ny0 + owner;
            noc_async_write(
                src + 2 * owner * WL_KS_PTILE,
                get_noc_addr(col_x[C], oy, WL_KS_LAND + (sl * KS_LT + 2 * Y) * WL_KS_PTILE),
                2 * WL_KS_PTILE);
            noc_async_write(WL_KS_SCR + 16, get_noc_addr(col_x[C], oy, WL_KS_LFLAGS + (sl * HALF + Y) * 16), 4);
            ++p_owners_sent;
            did = true;
        }
        invalidate_l1_cache();
        if (*l1_word(WL_KS_SCR + 5 * 16) < p_row + 1) {  // PDONE
            return did;
        }
        noc_async_writes_flushed();
        cb_pop_front(partials_cb, KS_NW);
        ++p_row;
        p_owners_sent = 0;
        p_ready = false;
        return true;
    };
    auto forward_landing_credits = [&]() -> bool {
        invalidate_l1_cache();
        const uint32_t c = *l1_word(WL_KS_LCRED + Y * 16);
        if (c <= lcred_sent) {
            return false;
        }
        for (uint32_t o = Y + 1; o < HALF; ++o) {
            noc_inline_dw_write(get_noc_addr(col_x[C], ny0 + o, WL_KS_LCRED + Y * 16), c);
        }
        lcred_sent = c;
        return true;
    };
    auto partials_done = [&]() { return p_row >= total_rows && lcred_sent >= total_rows; };
    // The h chain forwarders' progress for the NCRISC (which gives row q to compute only once both of this core's
    // forwarders have passed it): semaphore 0's high 16 bits, the h row parts walked one row down. A forwarder call
    // passes on every piece that has landed, up to the end of its part; no blocking flush after a hop: the count is
    // published once this RISC's writes have all left, checked without blocking.
    volatile tt_l1_ptr uint32_t* progress_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    ASSERT(total_rows * BPR < 65536);
    const uint32_t total_xd = 0, fd_s = 0;  // (x blocks walked: none, the low 16 bits stay 0)
    const uint32_t total_hd = 2 * total_rows;
    // (hd_part: the next h row part, 2 q + column; hd_piece / hd_data_sent: within it; the last row forwards nothing)
    uint32_t hd_part = Y + 1 < HALF ? 0 : total_hd, hd_piece = 0;
    bool hd_data_sent = false;
    uint32_t fd_published = fd_s, hd_published = hd_part;
    auto publish_progress = [&]() { *progress_word = (hd_published << 16) | fd_published; };
    publish_progress();
    auto publish_if_sent = [&]() -> bool {
        if ((fd_published != fd_s || hd_published != hd_part) && ncrisc_noc_nonposted_writes_sent(noc_index)) {
            fd_published = fd_s;
            hd_published = hd_part;
            publish_progress();
            return true;
        }
        return false;
    };
    // ---- forward_h_down: the h chain one row down (NOC0): the row parts 2 q + c in order, those whose leader row
    // q % HALF is at or above this row (into the same ring slot and flag word one row down, once that core's h credit
    // allows row q)
    auto forward_h_down = [&]() -> bool {
        bool did = publish_if_sent();
        if (hd_part >= total_hd) {
            return did;
        }
        const uint32_t q = hd_part / 2, c = hd_part % 2;
        if (chain_down<HALF>(Y, q % HALF)) {
            const uint32_t f = hflags + ((q % NS) * 2 + c) * 16;
            const uint32_t part = hring + ((q % NS) * KTD + c * HALF) * htile;
            do {
                if (!hd_data_sent) {
                    invalidate_l1_cache();
                    if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f + 4 * hd_piece) < q + 1 ||
                        !HCRED_OK(Y + 1, q)) {
                        return did;
                    }
                    piece_data<HALF, HP>(hd_piece, part, col_x[C], ny0 + Y + 1, part, htile);
                    hd_data_sent = did = true;
                }
                piece_flag(hd_piece, col_x[C], ny0 + Y + 1, f, f);
                hd_data_sent = false;
            } while (++hd_piece < HP);
            hd_piece = 0;
        }
        ++hd_part;
        return true;
    };
    // Timings (wall clock cycles) for the stamps: per queue slot 0-4 (send_x_row, gather_x, send_h_tile, lead_h_row,
    // and slot 4, now empty) the total, the longest call and the busy time (calls that did something); the forwarders',
    // own weights' and K split's busy times.
    uint32_t t_queue[5] = {0, 0, 0, 0, 0}, t_max[5] = {0, 0, 0, 0, 0}, t_fwd = 0, t_own = 0;
    uint32_t t_busy[5] = {0, 0, 0, 0, 0};
    uint32_t t_ks = 0;
    const uint32_t t_start = wall();
    while (true) {
        const uint32_t tf0 = wall();
        bool fwd_did = forward_h_down();
        const uint32_t tf1 = wall();
        const bool own_did = read_own_weights();
        if (fwd_did) {  // (busy time only: a call that did something)
            t_fwd += tf1 - tf0;
        }
        if (own_did) {
            t_own += wall() - tf1;
        }
        uint32_t t0 = wall();
        const bool x_did = send_x_row();
        uint32_t t1 = wall();
        const bool gather_did = gather_x();
        uint32_t t2 = wall();
        const bool h_did = send_h_tile();
        uint32_t t3 = wall();
        const bool lead_did = lead_h_row();
        uint32_t t4 = wall();
        uint32_t t5 = wall();
        const bool ks_did = send_partials() | forward_landing_credits();
        if (ks_did) {
            t_ks += wall() - t5;
        }
        t_queue[0] += t1 - t0;
        t_queue[1] += t2 - t1;
        t_queue[2] += t3 - t2;
        t_queue[3] += t4 - t3;
        t_queue[4] += t5 - t4;
        const uint32_t dt[5] = {t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4};
        const bool busy[5] = {x_did, gather_did, h_did, lead_did, false};
        for (uint32_t i = 0; i < 5; ++i) {
            t_max[i] = dt[i] > t_max[i] ? dt[i] : t_max[i];
            t_busy[i] += busy[i] ? dt[i] : 0;
        }
        const bool leads_h = (H_COLS >> C) & 1;
        if (!fwd_did && hd_part >= total_hd && hd_published >= total_hd && !own_did && !x_did && !gather_did &&
            !h_did && !lead_did && !ks_did && partials_done() && gx_n >= n_order && h_sent >= total_rows &&
            (!leads_h || lead_row >= total_rows) && drained >= total_rows && x_rows_done() && gx_state == 0 &&
            own_weights_done()) {
            break;
        }
    }
    noc_async_atomic_barrier();
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(10));
    for (uint32_t i = 0; i < 5; ++i) {
        stamps[50 + i] = t_queue[i];
        stamps[104 + i] = t_max[i];
    }
    stamps[56] = n_own;
    stamps[60] = t_fwd;
    stamps[61] = t_own;
    for (uint32_t i = 0; i < 5; ++i) {
        stamps[490 + i] = t_busy[i];  // (not 62..: the compute's end stamp is 63)
    }
    stamps[495] = wall() - t_start;
    stamps[496] = t_start;
    stamps[497] = t_ks;
}
