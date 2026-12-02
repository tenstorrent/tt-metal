// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hub of the Hy4 decode MoE program with the router on the chip (BRISC, NOC1) (fused/moe/program.py).
//
// 1. x (the 8 token rows as [ROWS, 32] BF16 row tiles, in this core's L1) goes to every worker core by multicast;
//    a multicast increment of SEM_X starts the router cores.
// 2. The router cores write sigmoid scores (FP32 [ROWS, 32] tiles, tile c = experts 32 c ..) into this core's score
//    buffer and count themselves in SEM_SCORES (bounded wait).
// 3. Per row: top-K of (score + bias) over the E experts in Q30 fixed point (the bias as Q30 integers from the host;
//    an FP32 score converts exactly), ties to the lower expert id, always exactly K picks; weights
//    score / sum(scores of the picks) * scale, rounded to BF16. With ROUTER_CANDIDATES every router core has already
//    cut its 32 experts to the K best of each row (router_writer.cpp), and the hub merges 8 lists of K per row.
// 4. The union of the rows' picks (ascending expert id), restricted to the chip's own experts
//    [expert_base, expert_base + expert_count) and numbered from expert_base; per-row weights of every union slot
//    (0 where the row did not pick it); then n_plain always-on plain slots (the shared expert) with weight 1.
// 5. The meta page goes to every core by multicast, then SEM_GO releases the expert cores.
// The per-row picks (ids, BF16 weights) are left in the picks buffer for the host: [ROWS][K ids | K weights] uint16.
// With HY4_ROW_MASK (the L1 address of a host-written word on this core) only the rows whose bit is set take part.
//
// runtime args: [x_addr, status_addr, scores_addr, bias_addr, picks_addr, candidates_addr (ROUTER_CANDIDATES)]
// compile-time args: [cb_x, cb_meta, x_bytes, mc_x0, mc_y0, mc_x1, mc_y1, mc_dests, router_cores, E, K, scale_q16,
//                     expert_base, expert_count, n_plain, plain_id0]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_dm.hpp"
#ifdef FIN_RELAY_HUB
#include "fin_relay.hpp"
#endif

// The serving form (ROUTER_ROWS, the plain slots last): the union / meta software after the scores in its own
// form, the same bytes in the meta page and the picks buffer with fewer L1 accesses (below)
#if defined(ROUTER_ROWS) && !defined(HY4_PLAIN_EARLY)
#define HY4_HUB_FAST_UNION 1
#endif

namespace {
// value v * 2^-frac -> BF16 bits, round to nearest
inline uint16_t to_bf16(uint64_t v, int32_t frac) {
    if (v == 0) {
        return 0;
    }
    int32_t msb = 63 - __builtin_clzll(v);
    const int32_t shift = msb - 7;
    uint32_t m =
        shift > 0 ? static_cast<uint32_t>((v + (1ull << (shift - 1))) >> shift) : static_cast<uint32_t>(v << -shift);
    if (m >= 0x100) {
        m >>= 1;
        msb += 1;
    }
    return static_cast<uint16_t>(((127 + msb - frac) << 7) | (m & 0x7F));
}
}  // namespace

#ifdef HY4_HUB_EARLY
// (fused/layer_mlp/kernels/mlp_hub.cpp, MlpLayer(hub_early=True)) What of this hub's start needs no x, as a function
// the layer's hub calls BEFORE it waits for x: the layer's bias out of the runtime arguments (E words), the status
// words to zero (16 + 2 x 160 words), the output count. Where they stand in kernel_main they run between x's arrival
// and its multicast to the chip's cores: about 600 word stores on the pass's critical path on every chip.
static inline void hy4_moe_hub_early() {
#ifdef HY4_BIAS_ARG
    {
        constexpr uint32_t E = get_compile_time_arg_val(9);
        volatile tt_l1_ptr uint32_t* bias_words =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
        for (uint32_t e = 0; e < E; ++e) {
            bias_words[e] = get_arg_val<uint32_t>(HY4_BIAS_ARG + e);
        }
    }
#endif
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* status = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    const uint32_t runs = status[hy4moe::ST_RUNS];
    for (uint32_t i = 0; i < hy4moe::ST_WORDS; ++i) {
        status[i] = 0;
    }
    status[hy4moe::ST_RUNS] = runs + 1;
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_OUT))[0] = 0;
}
#endif

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t status_addr = get_arg_val<uint32_t>(1);
    const uint32_t scores_addr = get_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_arg_val<uint32_t>(3);
    const uint32_t picks_addr = get_arg_val<uint32_t>(4);
#ifdef ROUTER_CANDIDATES
    const uint32_t cand_addr = get_arg_val<uint32_t>(5);
#endif

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(1);
    constexpr uint32_t x_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t mc_x0 = get_compile_time_arg_val(3);
    constexpr uint32_t mc_y0 = get_compile_time_arg_val(4);
    constexpr uint32_t mc_x1 = get_compile_time_arg_val(5);
    constexpr uint32_t mc_y1 = get_compile_time_arg_val(6);
    constexpr uint32_t mc_dests = get_compile_time_arg_val(7);
    constexpr uint32_t router_cores = get_compile_time_arg_val(8);
    constexpr uint32_t E = get_compile_time_arg_val(9);
    constexpr uint32_t K = get_compile_time_arg_val(10);
    constexpr uint32_t scale_q16 = get_compile_time_arg_val(11);
    constexpr uint32_t expert_base = get_compile_time_arg_val(12);
#if defined(HY4_BIAS_ARG) && !defined(HY4_HUB_EARLY)
    // The layer's selection bias as E runtime arguments (Q30 words) from this index on: copied into the bias buffer
    // before x goes out, so before the router cores or this core read it (one program for many layers).
    // (HY4_HUB_EARLY: hy4_moe_hub_early did it, and the status words below, before x arrived)
    {
        volatile tt_l1_ptr uint32_t* bias_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bias_addr);
        for (uint32_t e = 0; e < E; ++e) {
            bias_words[e] = get_arg_val<uint32_t>(HY4_BIAS_ARG + e);
        }
    }
#endif
    constexpr uint32_t expert_count = get_compile_time_arg_val(13);
    constexpr uint32_t n_plain = get_compile_time_arg_val(14);
    constexpr uint32_t plain_id0 = get_compile_time_arg_val(15);
    static_assert(E % 32 == 0 && E <= 256 && K <= 8, "router size");

    const uint32_t x_l1 = get_write_ptr(cb_x);
    const uint32_t meta_l1 = get_write_ptr(cb_meta);

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* status = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(status_addr);
#ifndef HY4_HUB_EARLY
    const uint32_t runs = status[hy4moe::ST_RUNS];
    for (uint32_t i = 0; i < hy4moe::ST_WORDS; ++i) {
        status[i] = 0;
    }
    status[hy4moe::ST_RUNS] = runs + 1;
    // the down cores count themselves here at the end; whoever consumes the output takes the count from zero
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_OUT))[0] = 0;
#endif
#ifdef HY4_TIMING
    const uint32_t t0 = hy4moe::now();
#endif

#ifdef HY4_PROBE_LATE_X
    // (test only, probe "late_x": this core's wall clock, a data-movement kernel) x goes out HY4_PROBE_LATE_X cycles
    // after this kernel started, as in the layer program, where x arrives tens of microseconds after the launch:
    // the router cores' readers have then filled their ring and are parked on it.
    {
        const uint32_t late_t0 = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        while (*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L) - late_t0 <
               HY4_PROBE_LATE_X) {
        }
    }
#endif
    HY4_MARK(3, x_l1);    // (program.py role_buffers: every role's large buffer starts at one address)
    HY4_MARK(0, 0xA001);  // sending x
    // 1. x to every core; the router cores start
    // Every NOC wait is bounded: a hub that cannot send says so in the status words and ends; the other cores then
    // give up on their own bounded waits.
    uint32_t failed = 0;
#ifdef HY4_X_FORWARDED
    // (fused/layer_mlp/kernels/mlp_hub.cpp HY4L_X_STREAM) x went to the cores range by range while it landed on
    // this core: only the start word is left (it follows the last range through the same command buffer, or waits
    // for the ranges' acknowledgements, as below)
    (void)x_bytes;
    (void)x_addr;
    (void)x_l1;
    if (!(HY4_X_FORWARDED)) {
#else
    if (!hy4moe::grid_mcast_write(x_addr, mc_x0, mc_y0, mc_x1, mc_y1, x_l1, x_bytes, mc_dests)) {
#endif
        failed = 1;
#ifdef HUB_GO_WRITE
        // (program.py hub_go="write") the start word follows x through the same command buffer: no wait for the
        // acknowledgements of 98 KB on 119 cores in front of it. Staging: bytes 48.. of the meta scratch (the relay's
        // are 32..47), at each word's offset in the 16-byte word.
#ifndef HY4_PROBE_NO_START
    } else if (!hy4moe::grid_mcast_word(
                   mc_x0,
                   mc_y0,
                   mc_x1,
                   mc_y1,
                   hy4moe::sem(hy4moe::SEM_X),
                   1,
                   ((meta_l1 + hy4moe::META_SCRATCH) & ~15u) + 48u + (hy4moe::sem(hy4moe::SEM_X) & 15u),
                   mc_dests)) {
        failed = 3;
#endif
    }
#else
    } else if (!hy4moe::writes_flushed()) {
        failed = 4;
#ifdef HY4_PROBE_NO_START  // (test only: the router cores never get their start word and run into their bound)
    }
#else
    } else if (!hy4moe::grid_mcast_inc(mc_x0, mc_y0, mc_x1, mc_y1, hy4moe::sem(hy4moe::SEM_X), 1, mc_dests)) {
        failed = 3;
    }
#endif
#endif
    if (failed) {
        status[hy4moe::ST_HUB] = failed;
        return;
    }

#ifdef HY4_TIMING
    status[hy4moe::ST_HUB_TIMING] = hy4moe::now() - t0;
#endif
#ifdef ROUTER_ROWS
    // (program.py router_rows) the meta page is cleared while the router cores work: the union is all that is left
    // to this core once their rows are in
    {
        volatile tt_l1_ptr uint32_t* early = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
        for (uint32_t i = 0; i < hy4moe::META_BYTES / 4; ++i) {
            early[i] = 0;
        }
    }
#endif
#ifdef HY4_HUB_FAST_UNION
    // what needs no score, done while the router cores work: the host-written row mask (constant during the launch)
    // and the plain-slot count of the meta page (cleared just above)
#ifdef HY4_ROW_MASK
    const uint32_t fast_row_mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_ROW_MASK)[0];
#else
    constexpr uint32_t fast_row_mask = 0xFFFFFFFFu;
#endif
    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1)[hy4moe::META_N_PLAIN / 2] = static_cast<uint16_t>(n_plain);
#endif
    HY4_MARK(0, 0xA002);  // waiting for the router cores
    // 2. the scores
    volatile tt_l1_ptr uint32_t* delivered =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_SCORES));
    if (!hy4moe::wait_ge(delivered, router_cores)) {
        status[hy4moe::ST_ROUTER] = 1;
    }
    delivered[0] = 0;  // seen: cleared for the next launch
#ifdef HY4_TIMING
    status[hy4moe::ST_HUB_TIMING + 1] = hy4moe::now() - t0;
#endif
    invalidate_l1_cache();
    [[maybe_unused]] const uint32_t* scores = reinterpret_cast<const uint32_t*>(scores_addr);
    [[maybe_unused]] const int32_t* bias = reinterpret_cast<const int32_t*>(bias_addr);
    volatile tt_l1_ptr uint16_t* picks = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(picks_addr);

    HY4_MARK(0, 0xA003);  // the router cores are in: union
    // 3. per row: top-K by score + bias (Q30), weights
#ifndef HY4_HUB_FAST_UNION
#ifdef HY4_ROW_MASK
    // The rows that decode in this pass: the set bits of a host-written word of this core's L1 (program.py row_mask).
    // A row whose bit is clear picks nothing: it is left out of the union, its weight is 0 on every slot (the plain
    // slots too) and its picks read 0xFFFF, so the cores do no work for it and its output row is zero.
    const uint32_t row_mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_ROW_MASK)[0];
#else
    constexpr uint32_t row_mask = 0xFFFFFFFFu;
#endif
    uint32_t mask[E / 32];
    for (uint32_t i = 0; i < E / 32; ++i) {
        mask[i] = 0;
    }
    uint16_t row_id[ROWS][K];
    uint16_t row_w[ROWS][K];
    for (uint32_t r = 0; r < ROWS; ++r) {
        if (!((row_mask >> r) & 1)) {
            for (uint32_t j = 0; j < K; ++j) {
                row_id[r][j] = 0xFFFF;  // (outside every chip's expert range: it never enters the union)
                row_w[r][j] = 0;
                picks[r * 2 * K + j] = 0xFFFF;
                picks[r * 2 * K + K + j] = 0;
            }
            continue;
        }
#ifdef ROUTER_ROWS
        // router core r finished row r: [K ids | K weights] is in the picks buffer (router_writer.cpp)
        (void)scale_q16;
#ifdef ROUTER_CANDIDATES
        (void)cand_addr;
#endif
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t e = picks[r * 2 * K + j];
            row_id[r][j] = static_cast<uint16_t>(e);
            row_w[r][j] = picks[r * 2 * K + K + j];
            if (e < E) {
                mask[e >> 5] |= 1u << (e & 31);
            }
        }
#else
        hy4moe::Candidate best[K];
        for (uint32_t j = 0; j < K; ++j) {
            best[j].key = INT32_MIN;
            best[j].score = 0;
            best[j].id = 0;
        }
#ifdef ROUTER_CANDIDATES
        // every router core left its column's K best of this row (best first, ties to the lower id): merge them
        for (uint32_t c = 0; c < E / 32; ++c) {
            const hy4moe::Candidate* cand = reinterpret_cast<const hy4moe::Candidate*>(cand_addr) + (c * ROWS + r) * K;
            for (uint32_t j = 0; j < K; ++j) {
                hy4moe::insert_candidate<K>(best, cand[j].key, cand[j].score, cand[j].id);
            }
        }
#else
        for (uint32_t c = 0; c < E / 32; ++c) {
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t* w = scores + c * (hy4moe::ROW_TILE_BYTES_F32 / 4) + (face * ROWS + r) * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t e = c * 32 + face * 16 + j;
                    const int32_t s = hy4moe::q30(w[j]);
                    hy4moe::insert_candidate<K>(best, s + bias[e], s, e);
                }
            }
        }
#endif
        uint32_t id[K];
        int32_t sq[K];
        for (uint32_t j = 0; j < K; ++j) {
            id[j] = best[j].id;
            sq[j] = best[j].score;
        }
        // weights: s / sum(s) * scale. Q24 scores, the quotient by long division in 32 bits (Q23), BF16 out
        uint32_t sum = 0;
        uint32_t v[K];
        for (uint32_t j = 0; j < K; ++j) {
            v[j] = static_cast<uint32_t>(sq[j]) >> 6;
            if (v[j] > 0xFFFFFF) {
                v[j] = 0xFFFFFF;
            }
            sum += v[j];
        }
        for (uint32_t j = 0; j < K; ++j) {
            uint32_t q = 0;
            if (sum > 0) {
                uint32_t n = v[j] << 8;
                q = n / sum;
                uint32_t rem = n - q * sum;
                for (uint32_t step = 0; step < 3; ++step) {
                    rem <<= 5;
                    const uint32_t d = rem / sum;
                    q = (q << 5) | d;
                    rem -= d * sum;
                }
            }
            row_id[r][j] = static_cast<uint16_t>(id[j]);
            row_w[r][j] = to_bf16(static_cast<uint64_t>(q) * scale_q16, 39);
            mask[id[j] >> 5] |= 1u << (id[j] & 31);
            picks[r * 2 * K + j] = row_id[r][j];
            picks[r * 2 * K + K + j] = row_w[r][j];
        }
#endif  // ROUTER_ROWS
    }

    // 4. the union (this chip's experts), per-row weights by slot, the plain slots
#ifndef ROUTER_ROWS
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    for (uint32_t i = 0; i < hy4moe::META_BYTES / 4; ++i) {
        meta[i] = 0;
    }
#endif
    volatile tt_l1_ptr uint16_t* meta16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1);
    volatile tt_l1_ptr uint16_t* w16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1 + hy4moe::META_W);
    uint8_t slot_of[E];
    uint32_t U = 0;
#ifdef HY4_PLAIN_EARLY
    // (program.py plain_early) the plain slots are slots 0 .. n_plain - 1: the cores that take them are already at
    // work on them (stream_reader.cpp, gate_up_writer.cpp)
    static_assert(HY4_PLAIN_EARLY == n_plain && HY4_PLAIN_ID0 == plain_id0, "plain_early: the hub's plain slots");
    for (uint32_t i = 0; i < n_plain; ++i) {
        meta16[1 + U] = static_cast<uint16_t>(plain_id0 + i);
        for (uint32_t r = 0; r < ROWS; ++r) {
            w16[r * hy4moe::MAX_SLOTS + U] = ((row_mask >> r) & 1) ? 0x3F80 : 0;  // BF16 1.0
        }
        ++U;
    }
#if HY4_PRE_SLOTS > HY4_PLAIN_EARLY
    // (program.py pre_slots) the guessed experts are the next slots, picked or not: a picked one gets its rows'
    // weights below (slot_of) and leaves the mask, so the union's loop does not add it again; one that no row
    // picked keeps weight 0 everywhere and is marked dead for the down cores
    uint32_t dead = 0;
    for (uint32_t s = n_plain; s < HY4_PRE_SLOTS; ++s) {
        const uint32_t local = get_common_arg_val<uint32_t>(HY4_PRE_ARG + s - n_plain);
        const uint32_t e = expert_base + local;
        meta16[1 + U] = static_cast<uint16_t>(local);
        if (local < expert_count && e < E && ((mask[e >> 5] >> (e & 31)) & 1)) {
            slot_of[e] = static_cast<uint8_t>(U);
            mask[e >> 5] &= ~(1u << (e & 31));
        } else {
            dead |= 1u << U;
        }
        ++U;
    }
    meta16[hy4moe::META_DEAD / 2] = static_cast<uint16_t>(dead);
#endif
#endif
    for (uint32_t e = expert_base; e < expert_base + expert_count && e < E; ++e) {
#ifdef HY4_PLAIN_EARLY
        if (U >= hy4moe::MAX_SLOTS) {
            break;  // (never: 64 picks and the plain slots fit)
        }
#endif
        if ((mask[e >> 5] >> (e & 31)) & 1) {
            slot_of[e] = static_cast<uint8_t>(U);
            meta16[1 + U] = static_cast<uint16_t>(e - expert_base);
            ++U;
        }
    }
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t e = row_id[r][j];
            if (e >= expert_base && e < expert_base + expert_count) {
                w16[r * hy4moe::MAX_SLOTS + slot_of[e]] = row_w[r][j];
            }
        }
    }
#ifndef HY4_PLAIN_EARLY
    for (uint32_t i = 0; i < n_plain && U < hy4moe::MAX_SLOTS; ++i) {
        meta16[1 + U] = static_cast<uint16_t>(plain_id0 + i);
        for (uint32_t r = 0; r < ROWS; ++r) {
            w16[r * hy4moe::MAX_SLOTS + U] = ((row_mask >> r) & 1) ? 0x3F80 : 0;  // BF16 1.0
        }
        ++U;
    }
#endif
    meta16[0] = static_cast<uint16_t>(U);
    meta16[hy4moe::META_N_PLAIN / 2] = static_cast<uint16_t>(n_plain);
#else   // HY4_HUB_FAST_UNION
    // The rows' results from the picks buffer (router_writer.cpp wrote them before counting itself; the cache was
    // invalidated after the wait) as words: two ids, two weights a word. A pick of the chip's experts sets its bit in
    // a mask over the local ids and is recorded (row, local id, weight) in (row, pick) order; the union is the mask's
    // bits in ascending id, then the recorded weights land in their slots in the order the hub always stored them.
    (void)picks;
    (void)scale_q16;
#ifdef ROUTER_CANDIDATES
    (void)cand_addr;
#endif
    static_assert(K % 2 == 0, "two picks a word");
    const uint32_t row_mask = fast_row_mask;
    constexpr uint32_t LW = expert_count > 0 ? (expert_count + 31) / 32 : 1;
    uint32_t lmask[LW];
    for (uint32_t i = 0; i < LW; ++i) {
        lmask[i] = 0;
    }
    uint8_t rec_r[ROWS * K];
    uint16_t rec_l[ROWS * K];
    uint16_t rec_w[ROWS * K];
    uint32_t n_rec = 0;
    const uint32_t* pk = reinterpret_cast<const uint32_t*>(picks_addr);
    volatile tt_l1_ptr uint32_t* pk_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(picks_addr);
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t row = r * K;  // [K ids | K weights] uint16 = K words
        if (!((row_mask >> r) & 1)) {
            for (uint32_t j = 0; j < K / 2; ++j) {
                pk_out[row + j] = 0xFFFFFFFFu;  // ids 0xFFFF
                pk_out[row + K / 2 + j] = 0;    // weights 0
            }
            continue;
        }
        for (uint32_t j = 0; j < K / 2; ++j) {
            const uint32_t ids = pk[row + j];
            const uint32_t ws = pk[row + K / 2 + j];
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t e = h ? (ids >> 16) : (ids & 0xFFFF);
                const uint32_t l = e - expert_base;
                if (l < expert_count && e < E) {
                    lmask[l >> 5] |= 1u << (l & 31);
                    rec_r[n_rec] = static_cast<uint8_t>(r);
                    rec_l[n_rec] = static_cast<uint16_t>(l);
                    rec_w[n_rec] = static_cast<uint16_t>(h ? (ws >> 16) : (ws & 0xFFFF));
                    ++n_rec;
                }
            }
        }
    }
    // 4. the union (ascending expert id), per-row weights by slot, the plain slots
    volatile tt_l1_ptr uint16_t* meta16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1);
    volatile tt_l1_ptr uint16_t* w16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1 + hy4moe::META_W);
    uint8_t slot_of[expert_count > 0 ? expert_count : 1];
    uint32_t U = 0;
    for (uint32_t i = 0; i < LW; ++i) {
        uint32_t bits = lmask[i];
        for (uint32_t l = i * 32; bits != 0; ++l, bits >>= 1) {
            if (bits & 1) {
                slot_of[l] = static_cast<uint8_t>(U);
                meta16[1 + U] = static_cast<uint16_t>(l);
                ++U;
            }
        }
    }
    for (uint32_t i = 0; i < n_rec; ++i) {
        w16[rec_r[i] * hy4moe::MAX_SLOTS + slot_of[rec_l[i]]] = rec_w[i];
    }
    for (uint32_t i = 0; i < n_plain && U < hy4moe::MAX_SLOTS; ++i) {
        meta16[1 + U] = static_cast<uint16_t>(plain_id0 + i);
        for (uint32_t r = 0; r < ROWS; ++r) {
            w16[r * hy4moe::MAX_SLOTS + U] = ((row_mask >> r) & 1) ? 0x3F80 : 0;  // BF16 1.0
        }
        ++U;
    }
    meta16[0] = static_cast<uint16_t>(U);
    // (META_N_PLAIN was stored before the wait)
#endif  // HY4_HUB_FAST_UNION

    HY4_MARK(0, 0xA004 | (U << 16));  // sending the meta page and the release
    // 5. the meta page to every core, then the release
    if (!hy4moe::grid_mcast_write(meta_l1, mc_x0, mc_y0, mc_x1, mc_y1, meta_l1, hy4moe::META_BYTES, mc_dests)) {
        failed = 2;
#ifdef HUB_GO_WRITE
        // the release follows the meta page through the same command buffer (grid_mcast_word); the acknowledgements
        // are waited for after the release stamp (below, or at the end of the relay), off the cores' path
    } else if (!hy4moe::grid_mcast_word(
                   mc_x0,
                   mc_y0,
                   mc_x1,
                   mc_y1,
                   hy4moe::sem(hy4moe::SEM_GO),
                   1,
                   ((meta_l1 + hy4moe::META_SCRATCH) & ~15u) + 48u + (hy4moe::sem(hy4moe::SEM_GO) & 15u),
                   mc_dests)) {
        failed = 3;
    }
#else
    } else if (!hy4moe::writes_flushed()) {
        failed = 4;
    } else if (!hy4moe::grid_mcast_inc(mc_x0, mc_y0, mc_x1, mc_y1, hy4moe::sem(hy4moe::SEM_GO), 1, mc_dests)) {
        failed = 3;
    } else if (!hy4moe::atomics_flushed()) {
        failed = 4;
    }
#endif
    status[hy4moe::ST_HUB] = failed;
    HY4_MARK(0, 0xA005 | (failed << 16));  // released
#ifdef FIN_RELAY_HUB
    // (program.py fin_count="relay") this core forwards the finishers' activation tiles: kernels/fin_relay.hpp
#ifdef HY4_HUB_RELEASED_HOOK
    HY4_HUB_RELEASED_HOOK
#endif
#ifdef HY4_TIMING
    status[hy4moe::ST_HUB_TIMING + 2] = hy4moe::now() - t0;
#endif
    if (!failed && !hy4moe::relay_activations(
                       meta_l1,
                       get_write_ptr(FIN_RELAY_CB_ACT),
                       FIN_RELAY_NF,
                       FIN_RELAY_SL,
                       FIN_RELAY_P,
                       U,
                       mc_x0,
                       mc_y0,
                       mc_x1,
                       mc_y1,
                       mc_dests,
#ifdef HY4_TIMING
                       &status[hy4moe::ST_HUB_TIMING + 3])) {
#else
                       nullptr)) {
#endif
        status[hy4moe::ST_HUB] = 6;
    }
#else
#ifdef HY4_TIMING
    status[hy4moe::ST_HUB_TIMING + 2] = hy4moe::now() - t0;
#endif
#ifdef HUB_GO_WRITE
    if (!failed && !hy4moe::writes_flushed()) {
        status[hy4moe::ST_HUB] = 4;
    }
#endif
#endif
    HY4_MARK(0, 0xA0FF);  // the MoE hub's part ended
}
