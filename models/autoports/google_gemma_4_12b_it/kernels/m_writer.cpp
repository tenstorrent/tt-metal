// SPDX-License-Identifier: Apache-2.0
// M-core writer (BRISC): all NoC sends of the M cores (q/k/v tiles to the attention cores, all-gathers between the
// 16 owners) and the semaphore waits that release compute on remotely filled CBs.
#include "api/dataflow/dataflow_api.h"
#include "m_common.hpp"

using namespace g4;

constexpr uint32_t ATB = get_named_compile_time_arg_val("act_tile_bytes");
constexpr uint32_t PTB = get_named_compile_time_arg_val("part_tile_bytes");
constexpr uint32_t X_FROM_DRAM = get_named_compile_time_arg_val("x_from_dram");
constexpr uint32_t ATTN_FROM_DRAM = get_named_compile_time_arg_val("attn_from_dram");
constexpr uint32_t LMHEAD = get_named_compile_time_arg_val("lmhead");
constexpr uint32_t QKV_OUT = get_named_compile_time_arg_val("qkv_out");  // 0 none, 1 to attention cores, 2 to DRAM
constexpr uint32_t X_DBG = get_named_compile_time_arg_val("x_dbg");
constexpr uint32_t TS = get_named_compile_time_arg_val("ts");
#define TSMARK(i)                                                                       \
    do {                                                                                \
        if constexpr (TS) {                                                             \
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_TS))[(i)] = \
                *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);    \
        }                                                                               \
    } while (0)
static uint32_t ts_i = 32;
#define TSNEXT() TSMARK(ts_i++)
constexpr uint32_t TH = get_named_compile_time_arg_val("th");
constexpr uint32_t LOG_PAGE = get_named_compile_time_arg_val("log_page");  // logits page bytes (2048: 32x32 tiles)

static uint32_t own;
static uint32_t owner_xy[N_OWNERS];
// the two M columns: virtual x, y range (NOC1 order: start = larger y), core count, and whether this core is in it
static uint32_t mc_x[2], mc_ys[2], mc_ye[2], mc_n[2], own_col;

inline uint64_t owner_addr(uint32_t o, uint32_t addr) {
    return get_noc_addr(owner_xy[o] >> 16, owner_xy[o] & 0xFFFF, addr);
}

// Send `bytes` at local l1 to the same-offset slot of every owner, then increment `sem` on every owner.
static void all_gather(uint32_t l1, uint32_t dst_base, uint32_t bytes, uint32_t sem_id) {
    const uint32_t dst = dst_base + own * bytes;
    for (uint32_t o = 0; o < N_OWNERS; ++o) {
        noc_async_write(l1, owner_addr(o, dst), bytes);
    }
    noc_async_write_barrier();
    const uint32_t sem = get_semaphore(sem_id);
    for (uint32_t o = 0; o < N_OWNERS; ++o) {
        noc_semaphore_inc(owner_addr(o, sem), 1);
    }
}

static void wait_sem(uint32_t sem_id, uint32_t count) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    noc_semaphore_wait_min(s, count);
}

// Send `bytes` at local l1 to the same-offset slot of every core of both M columns by two multicasts (the 4 A cores
// in those columns get a copy in a range reserved for this on them), then increment `sem` on every owner.
static void all_gather_mc(uint32_t l1, uint32_t dst, uint32_t bytes, uint32_t sem_id) {
    for (uint32_t c = 0; c < 2; ++c) {
        const uint64_t mc = get_noc_multicast_addr(mc_x[c], mc_ys[c], mc_x[c], mc_ye[c], dst);
        if (c == own_col) {
            noc_async_write_multicast_loopback_src(l1, mc, bytes, mc_n[c]);
        } else {
            noc_async_write_multicast(l1, mc, bytes, mc_n[c]);
        }
    }
    noc_async_write_barrier();
    const uint32_t sem = get_semaphore(sem_id);
    for (uint32_t o = 0; o < N_OWNERS; ++o) {
        noc_semaphore_inc(owner_addr(o, sem), 1);
    }
}

// own partial (CB_PART) -> parts CB of every owner; then make the gathered parts visible to compute
static uint32_t dbg_parts_addr = 0, dbg_parts_page = 0,
                dbg_sq_page = 64;  // debug: dump gathered partials (owner 0 only)

static void gather_partial(uint32_t parts_cb, uint32_t sem_id) {
    const uint32_t base = get_write_ptr(parts_cb);  // same layout on every M core
    cb_wait_front(CB_PART, 1);
    TSNEXT();
    if (dbg_parts_addr && own == 1 && dbg_sq_page < 96 + 20) {
        // debug: owner 1's own partial tile and its CB_SQ contents (8 bf16 tiles = 4 fp32-sized pages) at this gather
        const InterleavedAddrGen<true> gen = {.bank_base_address = dbg_parts_addr, .page_size = PTB};
        noc_async_write(get_read_ptr(CB_PART), get_noc_addr(dbg_sq_page, gen), PTB);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_write(get_read_ptr(CB_SQ) + i * PTB, get_noc_addr(dbg_sq_page + 1 + i, gen), PTB);
        }
        noc_async_write_barrier();
        dbg_sq_page += 5;
    }
    all_gather(get_read_ptr(CB_PART), base, PTB, sem_id);
    cb_pop_front(CB_PART, 1);
    wait_sem(sem_id, N_OWNERS);
    TSNEXT();
    if (dbg_parts_addr && own == 0 && dbg_parts_page < 64) {
        const InterleavedAddrGen<true> gen = {.bank_base_address = dbg_parts_addr, .page_size = PTB};
        for (uint32_t i = 0; i < N_OWNERS; ++i) {
            noc_async_write(base + i * PTB, get_noc_addr(dbg_parts_page + i, gen), PTB);
        }
        noc_async_write_barrier();
        dbg_parts_page += N_OWNERS;
    }
    cb_reserve_back(parts_cb, N_OWNERS);
    cb_push_back(parts_cb, N_OWNERS);
}

// own slice (src_cb, n tiles) -> owner-major buffer dst_base on every owner
static void gather_slice(uint32_t src_cb, uint32_t n, uint32_t dst_base, uint32_t sem_id) {
    cb_wait_front(src_cb, n);
    TSNEXT();
    // dst_base: this owner's exact slot. Probe (gather_probe.py): multicast pays only from ~16 KB per sender.
    if (n * ATB >= 16384) {
        all_gather_mc(get_read_ptr(src_cb), dst_base, n * ATB, sem_id);
    } else {
        const uint32_t l1 = get_read_ptr(src_cb);
        for (uint32_t o = 0; o < N_OWNERS; ++o) {
            noc_async_write(l1, owner_addr(o, dst_base), n * ATB);
        }
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(sem_id);
        for (uint32_t o = 0; o < N_OWNERS; ++o) {
            noc_semaphore_inc(owner_addr(o, sem), 1);
        }
    }
    cb_pop_front(src_cb, n);
    wait_sem(sem_id, N_OWNERS);
    TSNEXT();
}

void kernel_main() {
    uint32_t a = 0;
    own = get_arg_val<uint32_t>(a++);
    for (uint32_t o = 0; o < N_OWNERS; ++o) {
        owner_xy[o] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t c = 0; c < 2; ++c) {
        mc_x[c] = get_arg_val<uint32_t>(a++);
        mc_ys[c] = get_arg_val<uint32_t>(a++);
        mc_ye[c] = get_arg_val<uint32_t>(a++);
        mc_n[c] = get_arg_val<uint32_t>(a++);
    }
    own_col = get_arg_val<uint32_t>(a++);
    const uint32_t in_base = get_arg_val<uint32_t>(a++);   // CB_IN backing tensor address (owner-major xn/hn)
    const uint32_t act_base = get_arg_val<uint32_t>(a++);  // CB_ACT / CB_ATTN backing tensor address
    const uint32_t x_base = get_arg_val<uint32_t>(a++);    // CB_X backing tensor address
    const uint32_t n_attn = get_arg_val<uint32_t>(a++);
    const uint32_t attn_units = get_arg_val<uint32_t>(a++);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(a++);  // DRAM tensor for debug outputs (qkv / x / logits)
    const uint32_t ts_addr = get_arg_val<uint32_t>(a++);   // DRAM uint32 [16, 512] timestamps (ts mode)
    TSMARK(31);
    const uint32_t n_out = get_arg_val<uint32_t>(a++);     // number of qkv (or logit) tiles
    const uint32_t tbl = a;                                // n_out entries: (noc_xy, l1 addr) or DRAM page
    if constexpr (X_DBG) {
        dbg_parts_addr = get_arg_val<uint32_t>(tbl + 2 * n_out + 3);
    }

    if constexpr (LMHEAD) {
        cb_reserve_back(CB_IN, N_OWNERS * NSL);
        cb_push_back(CB_IN, N_OWNERS * NSL);
        // a [16,32] tile is the first 1 KB (faces 0, 1) of a 32x32 tile: rows 0..15 of the [32, vocab] logits
        const InterleavedAddrGen<true> gen = {.bank_base_address = dbg_addr, .page_size = LOG_PAGE};
        for (uint32_t i = 0; i < n_out; ++i) {
            cb_wait_front(CB_LOG, 1);
            const uint64_t dst = get_noc_addr(get_arg_val<uint32_t>(tbl + i), gen);
            if constexpr (LOG_PAGE == 2048 && TH < 16) {
                // [TH,32] tile = face0 (TH x 16) then face1; a 32x32 tile's face1 starts at 512 B
                noc_async_write(get_read_ptr(CB_LOG), dst, TH * 32);
                noc_async_write(get_read_ptr(CB_LOG) + TH * 32, dst + 512, TH * 32);
            } else {
                noc_async_write(get_read_ptr(CB_LOG), dst, ATB);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_LOG, 1);
        }
        noc_async_write_barrier();
        if constexpr (TS) {
            TSMARK(47);
            const InterleavedAddrGen<true> tg = {.bank_base_address = ts_addr, .page_size = 2048};
            noc_async_write(get_write_ptr(CB_TS), get_noc_addr(own, tg), 2048);
            noc_async_write_barrier();
        }
        return;
    }

    if constexpr (X_FROM_DRAM) {
        gather_partial(CB_PA, SEM_P0);
        gather_slice(CB_XS, NSL, in_base + own * NSL * ATB, SEM_XN0);
    }
    cb_reserve_back(CB_IN, N_OWNERS * NSL);
    cb_push_back(CB_IN, N_OWNERS * NSL);

    if constexpr (QKV_OUT == 1) {
        const uint32_t sem = get_semaphore(8);
        for (uint32_t i = 0; i < n_out; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(tbl + 2 * i);
            const uint32_t addr = get_arg_val<uint32_t>(tbl + 2 * i + 1);
            cb_wait_front(CB_QKV, 1);
            noc_async_write(get_read_ptr(CB_QKV), get_noc_addr(xy >> 16, xy & 0xFFFF, addr), ATB);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, sem), 1);
            cb_pop_front(CB_QKV, 1);
        }
    } else if constexpr (QKV_OUT == 2) {
        const InterleavedAddrGen<true> gen = {.bank_base_address = dbg_addr, .page_size = ATB};
        for (uint32_t i = 0; i < n_out; ++i) {
            cb_wait_front(CB_QKV, 1);
            noc_async_write(get_read_ptr(CB_QKV), get_noc_addr(get_arg_val<uint32_t>(tbl + 2 * i), gen), ATB);
            noc_async_write_barrier();
            cb_pop_front(CB_QKV, 1);
        }
    }

    TSNEXT();  // QKV sent
    if constexpr (!ATTN_FROM_DRAM) {
        wait_sem(SEM_ATTN, attn_units);
        TSMARK(29);  // attention output arrived
        cb_reserve_back(CB_ATTN, n_attn);
        cb_push_back(CB_ATTN, n_attn);
    }

    gather_partial(CB_PB, SEM_PO);
    gather_partial(CB_PA, SEM_PH);
    gather_slice(CB_XS, NSL, in_base + own * NSL * ATB, SEM_XN);
    cb_reserve_back(CB_IN, N_OWNERS * NSL);
    cb_push_back(CB_IN, N_OWNERS * NSL);

    gather_slice(CB_ACTS, act_cols(own & 1), act_base + ((own >> 1) * ACT_PB + (own & 1) * ACT_H0) * ATB, SEM_ACT);
    cb_reserve_back(CB_ACT, INTER_T);
    cb_push_back(CB_ACT, INTER_T);

    gather_partial(CB_PB, SEM_PY);
    gather_partial(CB_PA, SEM_PX);
    gather_slice(CB_XS, NSL, in_base + own * NSL * ATB, SEM_XN2);

    if constexpr (X_DBG) {
        // debug dumps to the DRAM debug tensor (logical tile pages, region base from the table):
        // x_next (CB_X memory), h (CB_H base), y (CB_SL base; last slice written there), own act slice (big buffer)
        const InterleavedAddrGen<true> gen = {.bank_base_address = dbg_addr, .page_size = ATB};
        const uint32_t xb = get_arg_val<uint32_t>(tbl + 2 * n_out);  // region base page (x), h +128, y +256, act +384
        const uint32_t bank = get_arg_val<uint32_t>(tbl + 2 * n_out + 1);
        const uint32_t half = get_arg_val<uint32_t>(tbl + 2 * n_out + 2);
        const uint32_t h_l1 = get_read_ptr(CB_H), y_l1 = get_read_ptr(CB_SL);
        for (uint32_t i = 0; i < NSL; ++i) {
            const uint32_t pg = bank + 8 * (half * NSL + i);
            noc_async_write(x_base + i * ATB, get_noc_addr(xb + pg, gen), ATB);
            noc_async_write(h_l1 + i * ATB, get_noc_addr(xb + 128 + pg, gen), ATB);
            noc_async_write(y_l1 + i * ATB, get_noc_addr(xb + 256 + pg, gen), ATB);
        }
        for (uint32_t i = 0; i < act_cols(half); ++i) {
            const uint32_t pg = bank + 8 * (half * ACT_H0 + i);
            noc_async_write(
                act_base + (bank * ACT_PB + half * ACT_H0 + i) * ATB, get_noc_addr(xb + 384 + pg, gen), ATB);
        }
        noc_async_write_barrier();
    }
    if constexpr (TS) {
        TSNEXT();
        const InterleavedAddrGen<true> gen = {.bank_base_address = ts_addr, .page_size = 2048};
        noc_async_write(get_write_ptr(CB_TS), get_noc_addr(own, gen), 2048);
        noc_async_write_barrier();
    }
}
