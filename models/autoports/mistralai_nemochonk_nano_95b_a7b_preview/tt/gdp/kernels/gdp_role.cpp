// SPDX-License-Identifier: Apache-2.0
// GDP decode stage as a role of a fused block program (tt/gdp/role.py; conventions tt/fused/README.md).
// One core per (local head h, group of users): per user one item (gdp_compute.h). Before the projection lands, the
// reader prefetches every item's fp32 state and conv history (activation independent); then it waits for the
// landing semaphore, builds the item tiles from the landing rows of its users and writes the new conv history.
// The writer sends p (rounded for the LoFi wo matvec by the compute) to the wo streamers' activation landing and
// writes the new state back.
//
// Named CT args: gdp_R (rows per activation tile), gdp_items (users on the core, same on every core).
// NCRISC per-core: conv, state, hcb, hcf, slots (DRAM addresses), land_addr, land_sem, land_count, land_sem2,
//                  land_count2, h, users[gdp_items]. Two landing waves (role.py WAVE1_TILES): wave 1 (q, k, gates)
//                  signals land_sem, wave 2 (v, z) land_sem2 (= land_sem with the total count for a one-wave producer)
// BRISC per-core:  state, slots, h, row_tile_bytes, users[gdp_items], wo Dest (DEST_WORDS; addr = landing base)
//                  GDP_STATE_BR: the BRISC also reads the items' states into cb_s / cb_sc first (mark 0x608)
//                  GDP_PRE_BR (two waves): + conv, hcb, hcf, pre_sem after the Dest; the BRISC reads the conv history
//                  and head constants (mark 0x60A) and sets pre_sem; the NCRISC (+ pre_sem after users) reads the
//                  states tagged trid 1 and pushes them after wave 1's x (mark 0x609)
// TRISC: none.
// Binary size: two back-to-back programs' kernels must fit the 69 KB kernel-config ring of a core. GDP_OS (bit 0
// unpack, 1 math, 2 pack) builds those TRISCs at Os (role.py OS_MASK).
#if defined(GDP_OS) && ((defined(TRISC_UNPACK) && (GDP_OS & 1)) || (defined(TRISC_MATH) && (GDP_OS & 2)) || \
                        (defined(TRISC_PACK) && (GDP_OS & 4)))
#pragma GCC optimize("Os")
#endif
#include "../../fused/kernels/fused_common.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "gdp_compute.h"
#else
#include "gdp_landing.h"
#endif

#ifndef GDP_WAVES
#define GDP_WAVES 1  // 2: two landing waves (role.py two_wave, opt-in NEMO_GDP_WAVES=2 in the block builder)
#endif
constexpr uint32_t R = get_named_compile_time_arg_val("gdp_R");
constexpr uint32_t NI = get_named_compile_time_arg_val("gdp_items");

#if defined(GDP_PRE_BR) && GDP_WAVES != 2
#error "GDP_PRE_BR needs two landing waves"
#endif
#if defined(COMPILE_FOR_NCRISC)
using namespace gdp;
void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
    ncf::ArgCursor a{0, false};
    const InterleavedAddrGen<true> conv{a.next(), 4224 * 2};
    const InterleavedAddrGen<true> state{a.next(), FP32_TILE};
    const InterleavedAddrGen<true> hcb{a.next(), BF16_TILE};
    const InterleavedAddrGen<true> hcf{a.next(), FP32_TILE};
    const InterleavedAddrGen<true> slots{a.next(), 128};
    const uint32_t land = a.next();
    const uint32_t land_sem = ncf::resolve_sem(a.next());
    const uint32_t land_count = a.next();
    const uint32_t land_sem2 = ncf::resolve_sem(a.next());
    const uint32_t land_count2 = a.next();
    const uint32_t h = a.next();
    uint32_t users[NI];
    for (uint32_t k = 0; k < NI; ++k) {
        users[k] = a.next();
    }
#if defined(GDP_PRE_BR)
    const uint32_t pre_sem = ncf::resolve_sem(a.next());
#endif
    // scratch: slot table (128 B, reader) | writer's copy (128 B) | staging, 4 rows of STAGE_ROW per item
    const uint32_t slot_l1 = get_write_ptr(cb_prj);
    const uint32_t stage0 = slot_l1 + 256;
    noc_async_read_page(0, slots, slot_l1);
    // cb_cb / cb_cf sit at the resident L1 constant tensors (role.py GdpResident): already loaded
    cb_reserve_back(cb_cb, n_const_bf16);
    cb_reserve_back(cb_cf, n_const_fp32);
    zero_cb(cb_gt, NI * 3 * BF16_TILE);
    zero_cb(cb_x, NI * BF16_TILE);
    zero_cb(cb_z, NI * 2 * BF16_TILE);
#if !defined(GDP_PRE_BR)
    zero_cb(cb_h, NI * 3 * BF16_TILE);
#endif
    noc_async_read_barrier();
    cb_push_back(cb_cb, n_const_bf16);
    cb_push_back(cb_cf, n_const_fp32);
    volatile tt_l1_ptr uint32_t* slot_tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
    tr.mark(0x601);

    // activation-independent inputs of every item
#if defined(GDP_PRE_BR)
    // the BRISC reads the conv history and head constants (cb_h / cb_hc / cb_hf) on its NoC; this RISC's NoC queues
    // behind the weight stream at the DRAM (gdp_statebr: these small reads alone end at 48 us here, the BRISC's 128 KB
    // of states at 12). The states stay here, tagged trid 1 (they end near the weight stream's end, out of its way);
    // the landing reads are trid 2 and their barriers wait for trid 2 only (GDP_LAND_BARRIER)
    (void)conv;
    (void)hcb;
    (void)hcf;
#if !defined(GDP_STATE_BR)
    cb_reserve_back(cb_s, NI * state_tiles);
    cb_reserve_back(cb_sc, NI * state_tiles);
    {
        const uint32_t s_l1 = get_write_ptr(cb_s);
        noc_async_read_set_trid(1);
        for (uint32_t k = 0; k < NI; ++k) {
            const uint32_t sh = slot_tab[users[k]] * 6 + h;
            for (uint32_t t = 0; t < state_tiles; ++t) {
                noc_async_read_page(sh * state_tiles + t, state, s_l1 + (k * state_tiles + t) * FP32_TILE);
            }
        }
        noc_async_read_set_trid(2);
    }
#define GDP_LAND_BARRIER() noc_async_read_barrier_with_trid(2)
#else
    (void)state;
#endif
#else
    // GDP_STATE_BR: the BRISC reads the states (cb_s / cb_sc), this RISC only the conv history and head constants
#if !defined(GDP_STATE_BR)
    cb_reserve_back(cb_s, NI * state_tiles);
    cb_reserve_back(cb_sc, NI * state_tiles);
    const uint32_t s_l1 = get_write_ptr(cb_s);
#else
    (void)state;
#endif
    cb_reserve_back(cb_h, NI * 3);
    cb_reserve_back(cb_hc, 6);
    cb_reserve_back(cb_hf, 2);
    const uint32_t h_l1 = get_write_ptr(cb_h);
    for (uint32_t k = 0; k < NI; ++k) {
        const uint32_t slot = slot_tab[users[k]];
#if !defined(GDP_STATE_BR)
        const uint32_t sh = slot * 6 + h;
        for (uint32_t t = 0; t < state_tiles; ++t) {
            noc_async_read_page(sh * state_tiles + t, state, s_l1 + (k * state_tiles + t) * FP32_TILE);
        }
#endif
        read_conv_history(conv, slot, h, stage0 + k * 4 * STAGE_ROW);
    }
    for (uint32_t t = 0; t < 6; ++t) {
        noc_async_read_page(h * 6 + t, hcb, get_write_ptr(cb_hc) + t * BF16_TILE);
    }
    for (uint32_t t = 0; t < 2; ++t) {
        noc_async_read_page(h * 2 + t, hcf, get_write_ptr(cb_hf) + t * FP32_TILE);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < NI; ++k) {
        for (uint32_t t = 0; t < 3; ++t) {
            stage_to_tile_noc(h_l1 + (k * 3 + t) * BF16_TILE, stage0 + (k * 4 + t) * STAGE_ROW);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_h, NI * 3);
    cb_push_back(cb_hc, 6);
    cb_push_back(cb_hf, 2);
#if !defined(GDP_STATE_BR)
    cb_push_back(cb_s, NI * state_tiles);
    cb_push_back(cb_sc, NI * state_tiles);
#endif
#endif  // GDP_PRE_BR
#ifndef GDP_LAND_BARRIER
#define GDP_LAND_BARRIER() noc_async_read_barrier()
#endif
    tr.mark(0x602);

#if GDP_WAVES == 2
    // the projection, wave 1 (q, k, gates): the gates first (the compute's gate stage runs while x is built), then
    // the q / k rows of x (the v rows of this tile are don't-care: the compute selects q / k from its conv)
    noc_semaphore_wait_min(ncf::sem_ptr(land_sem), land_count);
    tr.mark(0x603);
    cb_reserve_back(cb_gt, NI * 3);
    const uint32_t gt_l1 = get_write_ptr(cb_gt);
    for (uint32_t k = 0; k < NI; ++k) {
        build_item_g(land, R, users[k] % R, h, gt_l1 + k * 3 * BF16_TILE);
    }
    GDP_LAND_BARRIER();
    cb_push_back(cb_gt, NI * 3);
    cb_reserve_back(cb_x, NI);
    uint32_t x_l1 = get_write_ptr(cb_x);
    for (uint32_t k = 0; k < NI; ++k) {
        build_item_x(land, R, users[k] % R, x_l1 + k * BF16_TILE, 0, ROWS_W1);
    }
    GDP_LAND_BARRIER();
    cb_push_back(cb_x, NI);
    for (uint32_t k = 0; k < NI; ++k) {  // conv history row of x_t, q / k part
        tile_to_stage_noc(stage0 + (k * 4 + 3) * STAGE_ROW, x_l1 + k * BF16_TILE, 0, ROWS_W1);
    }
    tr.mark(0x604);
#if defined(GDP_PRE_BR) && !defined(GDP_STATE_BR)
    // the states (the compute needs them first at r1, after every item's gate, conv and sel)
    noc_async_read_barrier_with_trid(1);
    noc_async_read_set_trid(0);
    cb_push_back(cb_s, NI * state_tiles);
    cb_push_back(cb_sc, NI * state_tiles);
    tr.mark(0x609);
#endif
#if defined(GDP_PRE_BR)
    // the BRISC's first cb_hf / cb_hc pages and the conv history rows 0..2 of the stage are in (the pushes below
    // and write_conv_history come after them)
    noc_semaphore_wait_min(ncf::sem_ptr(pre_sem), 1);
#endif
    // the gate stage's head constants again for the later items before waiting for wave 2: every item's gate stage
    // (cb_hf) runs on wave 1 (one-wave flow: after x, below)
    for (uint32_t k = 1; k < NI; ++k) {
        cb_reserve_back(cb_hf, 2);
        cb_push_back(cb_hf, 2);
    }
    // wave 2 (v, z): z, then a second x tile per item with the v rows (the compute's v stage)
    noc_semaphore_wait_min(ncf::sem_ptr(land_sem2), land_count2);
    tr.mark(0x606);
    cb_reserve_back(cb_z, NI * 2);
    const uint32_t z_l1 = get_write_ptr(cb_z);
    for (uint32_t k = 0; k < NI; ++k) {
        build_item_z(land, R, users[k] % R, z_l1 + k * 2 * BF16_TILE);
    }
    cb_reserve_back(cb_x, NI);  // the wave-1 tiles are popped (their conv is done)
    x_l1 = get_write_ptr(cb_x);
    for (uint32_t k = 0; k < NI; ++k) {
        build_item_x(land, R, users[k] % R, x_l1 + k * BF16_TILE, ROWS_W1, ITEM_ROWS);
    }
    noc_async_read_barrier();  // (GDP_PRE_BR: the states are in and the trid is back to 0 by now)
    cb_push_back(cb_x, NI);
    cb_push_back(cb_z, NI * 2);
    tr.mark(0x607);

    // conv history <- [x_{t-2}, x_{t-1}, x_t]
    for (uint32_t k = 0; k < NI; ++k) {
        tile_to_stage_noc(stage0 + (k * 4 + 3) * STAGE_ROW, x_l1 + k * BF16_TILE, ROWS_W1, ITEM_ROWS);
    }
#else  // one wave (the verified path; land_sem2 / land_count2 unused)
    (void)land_sem2;
    (void)land_count2;
    // the projection
    noc_semaphore_wait_min(ncf::sem_ptr(land_sem), land_count);
    tr.mark(0x603);
    // gates and z first: the compute runs its gate stage and silu(z) while the item tiles are built
    cb_reserve_back(cb_z, NI * 2);
    cb_reserve_back(cb_gt, NI * 3);
    const uint32_t z_l1 = get_write_ptr(cb_z), gt_l1 = get_write_ptr(cb_gt);
    for (uint32_t k = 0; k < NI; ++k) {
        build_item_zg(land, R, users[k] % R, h, z_l1 + k * 2 * BF16_TILE, gt_l1 + k * 3 * BF16_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gt, NI * 3);
    cb_push_back(cb_z, NI * 2);
    cb_reserve_back(cb_x, NI);
    const uint32_t x_l1 = get_write_ptr(cb_x);
    for (uint32_t k = 0; k < NI; ++k) {
        build_item_x(land, R, users[k] % R, x_l1 + k * BF16_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, NI);
    tr.mark(0x604);

    // conv history <- [x_{t-2}, x_{t-1}, x_t]
    for (uint32_t k = 0; k < NI; ++k) {
        tile_to_stage_noc(stage0 + (k * 4 + 3) * STAGE_ROW, x_l1 + k * BF16_TILE);
    }
#endif
    noc_async_read_barrier();
    for (uint32_t k = 0; k < NI; ++k) {
        write_conv_history(conv, slot_tab[users[k]], h, stage0 + k * 4 * STAGE_ROW);
    }
    // the head constants again for the later items (same L1, contents unchanged: one item per CB cycle). cb_hf
    // first: the compute pops cb_hc only in the state updates, which come after every item's p (their head
    // constants are the same pages)
#if GDP_WAVES != 2
    for (uint32_t k = 1; k < NI; ++k) {
        cb_reserve_back(cb_hf, 2);
        cb_push_back(cb_hf, 2);
    }
#endif
    for (uint32_t k = 1; k < NI; ++k) {
        cb_reserve_back(cb_hc, 6);
        cb_push_back(cb_hc, 6);
    }
    noc_async_write_barrier();
    tr.mark(0x605);
}

#elif defined(COMPILE_FOR_BRISC)
using namespace gdp;
void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
    ncf::ArgCursor a{0, false};
    const InterleavedAddrGen<true> state{a.next(), FP32_TILE};
    const InterleavedAddrGen<true> slots{a.next(), 128};
    const uint32_t h = a.next();
    const uint32_t row_tile_bytes = a.next();
    uint32_t users[NI];
    for (uint32_t k = 0; k < NI; ++k) {
        users[k] = a.next();
    }
    ncf::Dest wo;
    wo.load(a);
    const uint32_t slot_l1 = get_write_ptr(cb_prj) + 128;
    noc_async_read_page(0, slots, slot_l1);
#if defined(GDP_PRE_BR)
    const InterleavedAddrGen<true> conv{a.next(), 4224 * 2};
    const InterleavedAddrGen<true> hcb{a.next(), BF16_TILE};
    const InterleavedAddrGen<true> hcf{a.next(), FP32_TILE};
    const uint32_t pre_sem = ncf::resolve_sem(a.next());
    zero_cb(cb_h, NI * 3 * BF16_TILE);
#endif
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* slot_tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
#if defined(GDP_PRE_BR)
    // every item's conv history (staging rows 0..2) and the head constants (the reader's part without GDP_PRE_BR)
    {
        const uint32_t stage0 = get_write_ptr(cb_prj) + 256;
        cb_reserve_back(cb_h, NI * 3);
        cb_reserve_back(cb_hc, 6);
        cb_reserve_back(cb_hf, 2);
        const uint32_t h_l1 = get_write_ptr(cb_h);
        for (uint32_t k = 0; k < NI; ++k) {
            read_conv_history(conv, slot_tab[users[k]], h, stage0 + k * 4 * STAGE_ROW);
        }
        for (uint32_t t = 0; t < 6; ++t) {
            noc_async_read_page(h * 6 + t, hcb, get_write_ptr(cb_hc) + t * BF16_TILE);
        }
        for (uint32_t t = 0; t < 2; ++t) {
            noc_async_read_page(h * 2 + t, hcf, get_write_ptr(cb_hf) + t * FP32_TILE);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < NI; ++k) {
            for (uint32_t t = 0; t < 3; ++t) {
                stage_to_tile_noc(h_l1 + (k * 3 + t) * BF16_TILE, stage0 + (k * 4 + t) * STAGE_ROW);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_h, NI * 3);
        cb_push_back(cb_hc, 6);
        cb_push_back(cb_hf, 2);
        noc_semaphore_set(ncf::sem_ptr(pre_sem), 1);
        tr.mark(0x60A);
    }
#endif
#if defined(GDP_STATE_BR)
    // every item's fp32 state (activation independent; the compute needs it first at the recurrence)
    cb_reserve_back(cb_s, NI * state_tiles);
    cb_reserve_back(cb_sc, NI * state_tiles);
    const uint32_t s_in = get_write_ptr(cb_s);
    for (uint32_t k = 0; k < NI; ++k) {
        const uint32_t sh = slot_tab[users[k]] * 6 + h;
        for (uint32_t t = 0; t < state_tiles; ++t) {
            noc_async_read_page(sh * state_tiles + t, state, s_in + (k * state_tiles + t) * FP32_TILE);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_s, NI * state_tiles);
    cb_push_back(cb_sc, NI * state_tiles);
    tr.mark(0x608);
#endif

    // every item's p first (the compute defers the state updates until all p are out), then the states
    for (uint32_t k = 0; k < NI; ++k) {
        const uint32_t u = users[k];
        cb_wait_front(cb_out, 2);
        tr.mark(0x610 + k);
        const uint32_t o_l1 = get_read_ptr(cb_out);
        const uint32_t base = (u / R) * row_tile_bytes;
        for (uint32_t t = 0; t < 2; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                wo.write(
                    o_l1 + t * BF16_TILE + row_off(3, f), base + (2 * h + t) * R * 64 + rrow_off(R, u % R, f),
                    HALF_ROW);
            }
        }
        wo.signal();
        cb_pop_front(cb_out, 2);
    }
    for (uint32_t k = 0; k < NI; ++k) {
        const uint32_t sh = slot_tab[users[k]] * 6 + h;
        cb_wait_front(cb_sn, state_tiles);
        const uint32_t s_l1 = get_read_ptr(cb_sn);
        for (uint32_t t = 0; t < state_tiles; ++t) {
            noc_async_write_page(sh * state_tiles + t, state, s_l1 + t * FP32_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_sn, state_tiles);
    }
    tr.mark(0x61F);
}

#else
void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
    compute_kernel_hw_startup(gdp::cb_h, gdp::cb_hc, gdp::cb_c);
    gdp::wait_constants();
    tr.mark(0x620);
    // every item's p first; the state updates (off the p path) after them. Two waves: every item's wave-1 part (q, k,
    // gates) before any wave-2 part (v, z)
#if GDP_WAVES == 2 && defined(GDP_ILV)
    gdp::items_ilv(tr, NI);  // the items' sections interleaved (gdp_compute.h items_ilv)
#elif GDP_WAVES == 2
    for (uint32_t it = 0; it < NI; ++it) {
        gdp::item_wave1(tr, it);
    }
    for (uint32_t it = 0; it < NI; ++it) {
        gdp::item_wave2(tr, it);
    }
#else
    for (uint32_t it = 0; it < NI; ++it) {
        gdp::item_front(tr, it, it);
    }
#endif
    for (uint32_t it = 0; it < NI; ++it) {
        gdp::state_update();
        tr.mark(0x644 + 8 * it);
    }
}
#endif
