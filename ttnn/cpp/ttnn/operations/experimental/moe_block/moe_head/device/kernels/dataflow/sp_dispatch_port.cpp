// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sp_dispatch_port: LAB (12-08, not for main) - the SP dispatch inside the MoE head, stage 2a: TIMING ONLY.
// Runs on: one free cell a SP direction (the freed engine column, MOE_HEAD_SP_DISPATCH=1), two kernels a core: role 0
// the reader (RISCV_1, NoC 0: rows from the local xbuf into a ring of slots), role 1 the sender (RISCV_0, NoC 1: each
// slot's row multicast 1 or 2 hops along this core's SP direction over its fabric connection). sp_dispatch_ring.hpp.
// Per row block: every token of this chip's SP shard (its SP row's TP owners p = 0 .. TP - 1, the block's S_b tokens
// each) whose route reaches a chip of this chip's SP ring in this direction. Stage 2a sends with THIS chip's own route
// words for every owner p and starts at once (no wait for the router or the prep): the traffic and its overlap with
// the head are real, the rows' contents and destinations are not - the timing of an SP dispatch inside the head.
// Block chip index (SP row r, TP position c) = r x TP + c; the SP ring: r' != r, same c.
// Named compile-time args: spd_role, spd_plus (1: toward r + 1), spd_s_all (rows a chip, every block), spd_s_block,
// spd_tp, spd_sp, spd_row_bytes, spd_packet_bytes, spd_nslot, spd_g, spd_route_page_bytes, spd_route_acc_offset; the
// accessors: xbuf at 0, then the route words.
// Args (moe_block_args): 0 xbuf, 1 route words, 2 scratch (the arena), 3 fabric chip id, 4 mesh id, 5 my SP row r,
// 6 my TP position c, 7 / 8 the watcher's NoC x / y, 9 the hand-over's ack word there; the sender: then the fabric
// connection (3 words; runtime args from 0 with the args table).
// Semaphores: 0 produced, 1 consumed, 2 hand-over requests, 3 hand-over releases (the row-block barrier zeroes them).
// The hand-over (spd_handover_expected 1 a block: a link-0 port whose direction a watcher kernel's routing exchange
// sends in): the watcher, its packets ready, +1 on my request word; I flush, close my connection, +1 on its ack word;
// it opens the same link's connection, sends, closes, +1 on my release word; I reopen. Done before the watcher asks:
// I close and wait for its request.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/sp_dispatch_ring.hpp"

constexpr uint32_t ROLE = get_named_compile_time_arg_val("spd_role");
constexpr bool PLUS = get_named_compile_time_arg_val("spd_plus") != 0;
constexpr uint32_t S_ALL = get_named_compile_time_arg_val("spd_s_all");
constexpr uint32_t S_B = get_named_compile_time_arg_val("spd_s_block");
constexpr uint32_t TP = get_named_compile_time_arg_val("spd_tp");
constexpr uint32_t SP = get_named_compile_time_arg_val("spd_sp");
constexpr uint32_t ROWB = get_named_compile_time_arg_val("spd_row_bytes");
constexpr uint32_t PB = get_named_compile_time_arg_val("spd_packet_bytes");
constexpr uint32_t NPK = (ROWB + PB - 1) / PB;
constexpr uint32_t NSLOT = get_named_compile_time_arg_val("spd_nslot");
constexpr uint32_t G = get_named_compile_time_arg_val("spd_g");
constexpr uint32_t ROUTE_PAGE = get_named_compile_time_arg_val("spd_route_page_bytes");
constexpr uint32_t HANDOVERS = get_named_compile_time_arg_val("spd_handover_expected");  // (a block)
// (two links a direction: the link (t ^ p) & 1 carries owner p's token t, as the standalone op's split)
constexpr uint32_t NLINKS = get_named_compile_time_arg_val("spd_links");
// (spd_real 1: this call's rows and routes - the hub port (spd_is_hub; its NoC xy spd_hub_x / _y on every chip) counts
// on its semaphores 4: rows ready (the matmul cores' prep, a chunk each), 5: own route-word tiles written (the router
// cores), 6: TP peers' route words landed (their TP ports), 7: my own route words in the table; the table of the
// block's TP x S_b route words sits at arena + spd_table_offset on the hub, my position's word at table - 16)
constexpr bool REAL = get_named_compile_time_arg_val("spd_real") != 0;
constexpr bool IS_HUB = get_named_compile_time_arg_val("spd_is_hub") != 0;
constexpr uint32_t HUB_X = get_named_compile_time_arg_val("spd_hub_x"), HUB_Y = get_named_compile_time_arg_val("spd_hub_y");
constexpr uint32_t TABLE_OFFSET = get_named_compile_time_arg_val("spd_table_offset");
constexpr uint32_t STAGE_OFFSET = get_named_compile_time_arg_val("spd_stage_offset");  // (the router cores' tiles)
// (the landing barrier: every sender, its block sent, a flushed fin 2 hops on - +1 on the hub's semaphore 8 of each chip
// it may have written; the hub waits for spd_landings of them before its block ends, as sparse_dispatch_2d's end)
constexpr uint32_t LANDINGS = get_named_compile_time_arg_val("spd_landings");
constexpr uint32_t ROWS_PER_CHUNK = get_named_compile_time_arg_val("spd_rows_per_chunk");  // (prep cores)
constexpr uint32_t CHUNKS = get_named_compile_time_arg_val("spd_chunks");  // (a block's row chunks)
constexpr uint32_t S_C = S_B / CHUNKS, TILES_C = S_C / 32;  // (a chunk's tokens a chip, route-word tiles)
constexpr uint32_t LINK = get_named_compile_time_arg_val("spd_link");
// (an item's link: (tt ^ p) & 1; LAB SPD_L1_SHARE: link 1 takes SPD_L1_SHARE / 16 of them - the link-0 port hands
// its link over to the routing exchange once a block)
inline bool spd_on_link1(uint32_t tt, uint32_t p) {
#ifdef SPD_L1_SHARE
    return ((((tt * SPD_TP_ITEMS + p) * 2654435761u) >> 28) & 15) < SPD_L1_SHARE;
#else
    return ((tt ^ p) & 1) != 0;
#endif
}
// (a far chip's (2 hops) item: the (+) ports take it at range 2; LAB SPD_D2_PLUS: SPD_D2_PLUS / 16 of them)
inline bool spd_far_plus(uint32_t tt, uint32_t p) {
#ifdef SPD_D2_PLUS
    return ((((tt * 2654435761u) >> 12) ^ (p * 0x9E37u)) & 15) < SPD_D2_PLUS;
#else
    return (((tt * 2654435761u) >> 16) ^ p) & 1;
#endif
}
static_assert(SP == 4, "the SP ring's choice is written for 4 chips");

struct Cursor {
    uint32_t b1, b2, b3, my_r, words_l1, home0, block;
    uint32_t p = 0, t = 0;
    spd::Status next(spd::Item& it) {
        while (true) {
            if (t == S_B) {
                t = 0;
                if (++p == TP) {
                    return spd::kDone;
                }
            }
            const uint32_t tt = t++;
            const uint32_t m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words_l1)[REAL ? p * S_B + tt : tt] & 0xFFFF;
            const bool d1 = (m >> b1) & 1, d2 = (m >> b2) & 1, d3 = (m >> b3) & 1;
            if (!(d1 || d2 || d3) || (NLINKS == 2 && uint32_t(spd_on_link1(tt, p)) != LINK)) {
                continue;
            }
            const bool alt = spd_far_plus(tt, p);
            uint32_t rp = 0, rm = 0;
            if (d2) {
                if (d1 && !d3) {
                    rp = 2;
                } else if (d3 && !d1) {
                    rm = 2;
                } else if (d1 && d3) {
                    rp = alt ? 2 : 1;
                    rm = alt ? 1 : 2;
                } else if (alt) {
                    rp = 2;
                } else {
                    rm = 2;
                }
            }
            if (d1 && rp == 0) {
                rp = 1;
            }
            if (d3 && rm == 0) {
                rm = 1;
            }
            const uint32_t range = PLUS ? rp : rm;
            if (range == 0) {
                continue;
            }
            // (owner (my_r, p): its xbuf slots from (my_r TP + p) S_ALL, this block's from block S_B)
            it = {(home0 + p) * S_ALL + block * S_B + tt, range - 1, 0};
            return spd::kGot;
        }
    }
    void wait() {}
};

// (REAL) unit by unit - a unit: a chunk of a block, every owner p's tokens of it. Block b sends block b - 1's last chunk
// first (deferred: its rows and every route word of it were in before block b - 1 ended - the hub waits for them), then
// its own chunks but the last (all of them in the last block). A chunk of this block waits for its rows (4 >= (c + 1)
// ROWS_PER_CHUNK), my own route words (7 >= c + 1) and the peers' (6 >= (c + 1) (TP - 1)). The route-word table is
// double-buffered by block parity (TABLE_BYTES apart) so the next block's words do not overwrite a deferred chunk's.
constexpr uint32_t TABLE_BYTES = TP * S_B * 4;
struct ChunkCursor {
    uint32_t b1, b2, b3, home0, block, words_l1, table, probe;
    uint32_t unit = 0, units = 0, ub = 0, uc = 0, p = 0, t = 0;  // (the unit's block and chunk)
    bool carried = false, ready = false, p_ok = true;
    void init(uint32_t b) {
        block = b;
        const uint32_t own = (b + 1 == row_block::BLOCKS) ? CHUNKS : CHUNKS - 1;
        units = (b > 0 ? 1 : 0) + own;
        unit = 0;
        set_unit();
    }
    void set_unit() {
        if (block > 0 && unit == 0) {
            ub = block - 1, uc = CHUNKS - 1, carried = true;
        } else {
            ub = block, uc = unit - (block > 0 ? 1 : 0), carried = false;
        }
        ready = false;
    }
    uint32_t hub_word(uint32_t id) const {
        noc_async_read(get_noc_addr(HUB_X, HUB_Y, get_semaphore(id)), probe, 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(probe);
    }
#ifdef SPD_PREP_SUB
    // (LAB: the prep's rows signalled per chunk and TP position: TP incs a prep core a chunk)
    bool rows_ready() const { return hub_word(4) >= (uc * TP + p + 1) * ROWS_PER_CHUNK; }
    bool unit_ready() const {
        return carried || (hub_word(4) >= (uc * TP + 1) * ROWS_PER_CHUNK && hub_word(7) >= uc + 1 &&
                           hub_word(6) >= (uc + 1) * (TP - 1));
    }
#else
    bool unit_ready() const {
        return carried || (hub_word(4) >= (uc + 1) * ROWS_PER_CHUNK && hub_word(7) >= uc + 1 &&
                           hub_word(6) >= (uc + 1) * (TP - 1));
    }
#endif
    void load_unit() {  // (the unit's words of every owner from the hub's table of the unit's block)
        const uint32_t parity = (ub & 1) * TABLE_BYTES;
        for (uint32_t q = 0; q < TP; ++q) {
            const uint32_t at = (q * S_B + uc * S_C) * 4;
            noc_async_read(get_noc_addr(HUB_X, HUB_Y, table + parity + at), words_l1 + parity + at, S_C * 4);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    spd::Status next(spd::Item& it) {
        while (true) {
            if (unit == units) {
                return spd::kDone;
            }
            if (!ready) {
                if (!unit_ready()) {
                    return spd::kBlocked;
                }
                load_unit();
                ready = true;
                p = 0;
                t = 0;
                p_ok = true;
            }
            if (t == S_C) {
                t = 0;
                if (++p == TP) {
                    ++unit;
                    if (unit < units) {
                        set_unit();
                    }
                    continue;
                }
                p_ok = carried;
            }
#ifdef SPD_PREP_SUB
            if (!p_ok) {
                if (!rows_ready()) {
                    return spd::kBlocked;
                }
                p_ok = true;
            }
#endif
            const uint32_t tt = uc * S_C + t++;
            const uint32_t m =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words_l1 + (ub & 1) * TABLE_BYTES)[p * S_B + tt] & 0xFFFF;
            const bool d1 = (m >> b1) & 1, d2 = (m >> b2) & 1, d3 = (m >> b3) & 1;
            if (!(d1 || d2 || d3) || (NLINKS == 2 && uint32_t(spd_on_link1(tt, p)) != LINK)) {
                continue;
            }
            const bool alt = spd_far_plus(tt, p);
            uint32_t rp = 0, rm = 0;
            if (d2) {
                if (d1 && !d3) {
                    rp = 2;
                } else if (d3 && !d1) {
                    rm = 2;
                } else if (d1 && d3) {
                    rp = alt ? 2 : 1;
                    rm = alt ? 1 : 2;
                } else if (alt) {
                    rp = 2;
                } else {
                    rm = 2;
                }
            }
            if (d1 && rp == 0) {
                rp = 1;
            }
            if (d3 && rm == 0) {
                rm = 1;
            }
            const uint32_t range = PLUS ? rp : rm;
            if (range == 0) {
                continue;
            }
            it = {(home0 + p) * S_ALL + ub * S_B + tt, range - 1, 0};
            return spd::kGot;
        }
    }
    void wait() {
        const uint64_t t0 = get_timestamp();
#ifdef SPD_PREP_SUB
        while (ready ? !(p_ok || rows_ready()) : !unit_ready()) {
#else
        while (!unit_ready()) {
#endif
            if (get_timestamp() - t0 > 27000000ull) {  // (LAB debug: give up on this unit)
                DeviceTimestampedData("SPD-TIMEOUT", (uc << 16) | hub_word(4));
                unit = units;
                return;
            }
        }
    }
};

void kernel_main() {
    moe_block_args::load();
    constexpr auto xbuf_args = TensorAccessorArgs<0>();
    constexpr auto route_args = TensorAccessorArgs<get_named_compile_time_arg_val("spd_route_acc_offset")>();
    const auto xbuf = TensorAccessor(xbuf_args, moe_block_args::arg(0), ROWB);
    const uint32_t route_base = moe_block_args::arg(1);
    const spd::Ring<NSLOT, ROWB, NPK, 1> ring(moe_block_args::arg(2));
    const uint16_t me = moe_block_args::arg(3), mesh = moe_block_args::arg(4);
    const uint32_t my_r = moe_block_args::arg(5), my_c = moe_block_args::arg(6);
    const uint32_t sem_prod = get_semaphore(0), sem_cons = get_semaphore(1);
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        if constexpr (ROLE == 2) {  // the hub: my own route words into the table chunk by chunk, then the landing wait
            const uint32_t table = moe_block_args::arg(2) + TABLE_OFFSET + (block & 1) * TP * S_B * 4,
                           stage = moe_block_args::arg(2) + STAGE_OFFSET;
            volatile tt_l1_ptr uint32_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
            volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8));
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(moe_block_args::arg(2) + TABLE_OFFSET - 16) = my_c;
            uint32_t staged = 0;
            const uint64_t t0 = get_timestamp();
            while (staged < CHUNKS) {
                invalidate_l1_cache();
                if (*tiles >= (staged + 1) * TILES_C) {
                    volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage) + staged * S_C;
                    volatile tt_l1_ptr uint32_t* to =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table) + my_c * S_B + staged * S_C;
                    for (uint32_t i = 0; i < S_C; ++i) {
                        to[i] = from[i];
                    }
                    ++staged;
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)) = staged;
                } else if (get_timestamp() - t0 > 27000000ull) {  // (LAB debug: give up)
                    DeviceTimestampedData("SPD-STAGE-TIMEOUT", *tiles);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)) = CHUNKS;
                    break;
                }
            }
            {  // (every peer's route words of this block in before it ends: a deferred chunk is sent without counts)
                volatile tt_l1_ptr uint32_t* peers = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
                const uint64_t t2 = get_timestamp();
                do {
                    invalidate_l1_cache();
                    if (get_timestamp() - t2 > 27000000ull) {  // (LAB debug: give up)
                        DeviceTimestampedData("SPD-PEERS-TIMEOUT", *peers);
                        break;
                    }
                } while (*peers < CHUNKS * (TP - 1));
            }
            // (the landing wait in the last block only: the senders' fins go out then, behind every block's rows on
            // their connections - fabric order - so the earlier blocks need no cross-chip wait)
            const uint64_t t1 = get_timestamp();
            while (block + 1 == row_block::BLOCKS) {
                invalidate_l1_cache();
                if (*landed >= LANDINGS) {
                    break;
                }
                if (get_timestamp() - t1 > 27000000ull) {  // (LAB debug: give up)
                    DeviceTimestampedData("SPD-LAND-TIMEOUT", *landed);
                    break;
                }
            }
        } else if constexpr (ROLE == 0) {
            const auto route = TensorAccessor(route_args, route_base + block * row_block::kRouteWordsStride, ROUTE_PAGE);
            uint32_t words_l1 = ring.own;
            if constexpr (REAL) {
                ChunkCursor cursor;
                cursor.b1 = ((my_r + 1) % SP) * TP + my_c;
                cursor.b2 = ((my_r + 2) % SP) * TP + my_c;
                cursor.b3 = ((my_r + 3) % SP) * TP + my_c;
                cursor.home0 = my_r * TP;
                cursor.table = moe_block_args::arg(2) + TABLE_OFFSET;
                cursor.words_l1 = ring.own;  // (2 tables' worth: the block parities)
                cursor.probe = ring.own + 2 * TABLE_BYTES;
                cursor.init(block);
                spd::produce<NSLOT, ROWB, NPK, 1, G>(ring, xbuf, cursor, sem_prod, sem_cons);
                if constexpr (IS_HUB) {  // (every row sent to this chip this block has landed)
                    const uint64_t t0 = get_timestamp();
                    do {
                        invalidate_l1_cache();
                        if (get_timestamp() - t0 > 27000000ull) {  // (LAB debug: give up)
                            DeviceTimestampedData("SPD-LAND-TIMEOUT", *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8)));
                            break;
                        }
                    } while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8)) < LANDINGS);
                }
                row_block::end(block);
                continue;
            }
            noc_async_read(route.get_noc_addr(0), ring.own, S_B * 4);
            noc_async_read_barrier();
            invalidate_l1_cache();
            Cursor cursor;
            cursor.my_r = my_r;
            cursor.b1 = ((my_r + 1) % SP) * TP + my_c;
            cursor.b2 = ((my_r + 2) % SP) * TP + my_c;
            cursor.b3 = ((my_r + 3) % SP) * TP + my_c;
            cursor.words_l1 = words_l1;
            cursor.home0 = my_r * TP;
            cursor.block = block;
            spd::produce<NSLOT, ROWB, NPK, 1, G>(ring, xbuf, cursor, sem_prod, sem_cons);
        } else {
            size_t fabric_arg = moe_block_args::kEnabled ? 0 : 10;
            const uint32_t ch = get_arg_val<uint32_t>(fabric_arg);
            auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
            conn.open();
            const uint32_t dir = tt::tt_fabric::get_router_direction(ch);
            ring.route_all(me, mesh, dir, 1, 2, 2);
            volatile tt_l1_ptr uint32_t* req = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
            const uint64_t ack = get_noc_addr(moe_block_args::arg(7), moe_block_args::arg(8), moe_block_args::arg(9));
            uint32_t served = 0;
            uint64_t hand_cycles = 0;
            if (block == 0) {
                DeviceTimestampedData("SPD-ID", (uint32_t(PLUS) << 1) | LINK);
            }
            auto hand_over = [&](bool connected) {  // (the watcher asked: give it the link, take it back if connected)
                noc_async_writes_flushed();
                if (connected) {
                    conn.close();
                }
                noc_semaphore_inc(ack, 1);
                noc_async_atomic_barrier();
                const uint64_t t0 = get_timestamp();
                do {
                    invalidate_l1_cache();
                    if (get_timestamp() - t0 > 27000000ull) {  // (LAB debug: give up)
                        DeviceTimestampedData("SPD-REL-TIMEOUT", *rel);
                        break;
                    }
                } while (*rel <= served);
                hand_cycles += get_timestamp() - t0;
                ++served;
                if (connected) {
                    conn.open();
                }
            };
            spd::consume<PB, NSLOT, ROWB, NPK, 1, G>(
                conn, ring, xbuf, sem_prod, sem_cons, [](uint32_t, uint32_t) {}, [&]() {
                    if constexpr (HANDOVERS > 0) {
                        invalidate_l1_cache();
                        if (*req > served) {
                            hand_over(true);
                        }
                    }
                });
            if (REAL && block + 1 == row_block::BLOCKS) {  // (the landing fin: behind every row of every block)
                const uint32_t arena = moe_block_args::arg(2);
                spd::send_fin(
                    conn,
                    ring.fin_header(0, 0),
                    ring.fin_src,
                    get_noc_addr(HUB_X, HUB_Y, arena + TABLE_OFFSET - 48),
                    get_noc_addr(HUB_X, HUB_Y, get_semaphore(8)));
                noc_async_writes_flushed();
            }
            noc_async_full_barrier();
            conn.close();
            DeviceTimestampedData("SPD-SHAND", hand_cycles);
            while (served < HANDOVERS) {  // (done first: the watcher's request still to come)
                const uint64_t t0 = get_timestamp();
                bool asked = true;
                do {
                    invalidate_l1_cache();
                    if (get_timestamp() - t0 > 27000000ull) {  // (LAB debug: give up)
                        DeviceTimestampedData("SPD-REQ-TIMEOUT", *req);
                        asked = false;
                        break;
                    }
                } while (*req <= served);
                if (!asked) {
                    break;
                }
                hand_over(false);
            }
        }
        row_block::end(block);
    }
}
