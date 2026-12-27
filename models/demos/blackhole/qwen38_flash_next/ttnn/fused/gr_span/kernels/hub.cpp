// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span hub: the program's four exchanges over the device line on one connection per direction (NCRISC backward,
// BRISC forward), in row_ccl's persistent landing slots with its call counters (row_ccl/kernels/row_ccl.h):
//   0 the block partial's slices, each to its owner;  1 the workers' x^2 row sums;  2 the reduced down partials;
//   3 the hidden rows of the next half's input.
// Rounds 1-3 are filled by the workers, which count their posts in SEM_COUNT; NCRISC owns the arrivals and what
// follows each of them (kernels/gr_span.h SEM_FLAG).  In round 3 it hands the rows on: a tile tensor's rows, or slice
// by slice as they arrive to the `stage` region of every core of the grid (packed tile-major), with a mark each
// (gr_span.h STAGE_MARKS) and at the end, unless GR_SPAN_FOLLOWED says that the consumer follows the marks, a flag on
// each of its cores. Compile-time args: 0 consumer cores to flag, 1 the output (Output), 2 the partial is a [1, 1, 32,
// 2560] bf16 tile row (its
//   valid rows are packed here) instead of packed pages, accessors (partial, constants, output).
// Runtime args: 0 rank, 1 partial, 2 constants, 3 output, 4 slots, 5 slot stride, 6-7 arrival counters (per
//   parity), 8 call counter, 9 started count, 10 started calls, 11 raisers, 12-16 the workers' NoC rectangle and count,
//   17 stage, 18-22 the grid's NoC rectangle and count, 23.. the Preload, then the consumer cores' NoC (x, y), then the
//   fabric connection.

#include "../../row_ccl/kernels/row_ccl.h"
#include "../../kernels/started.h"
#include "../../kernels/settle.h"
#include "gr_span.h"

using namespace gr_span;

constexpr uint32_t consumers = get_compile_time_arg_val(0);
constexpr uint32_t output = get_compile_time_arg_val(1);
constexpr uint32_t rounds = output == OUTPUT_LOCAL ? 3 : 4;
constexpr bool tile_partial = get_compile_time_arg_val(2) != 0;
constexpr auto partial_args = TensorAccessorArgs<3>();
constexpr auto const_args = TensorAccessorArgs<partial_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();
constexpr uint32_t fixed_args = 23 + Preload::ARGS;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE uint64_t mcast(uint32_t first, uint32_t addr) {
    const uint32_t x0 = get_arg_val<uint32_t>(first), y0 = get_arg_val<uint32_t>(first + 1);
    const uint32_t x1 = get_arg_val<uint32_t>(first + 2), y1 = get_arg_val<uint32_t>(first + 3);
    return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr) : get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

// This RISC's direction of the line, on LINKS fabric links.
struct Lines {
    LineSender link[LINKS];
    bool has_peers;

    FORCE_INLINE void open(uint32_t rank, size_t connection_arg) {
        link[0].open<DEVICES>(rank, connection_arg);
        has_peers = link[0].has_peers;
        for (uint32_t i = 1; i < LINKS && has_peers; ++i) {  // LineSender::open would start the header pool again
            link[i] = link[0];
            link[i].connection =
                tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
            link[i].connection.open();
            link[i].header = PacketHeaderPool::allocate_header();
        }
    }
    FORCE_INLINE void close() {
        for (uint32_t i = 0; i < LINKS && has_peers; ++i) {
            link[i].close();
        }
    }
};

// One device's data of a round in the fewest packets, the links in turn, whose increments add up to ROUND_SLOTS: a
// peer's counter reaches a round's total with its last arrival only. With `tags` a tag of each link behind its packets.
template <uint32_t bytes, bool unicast, bool tags = false>
FORCE_INLINE void send(Lines& lines, uint32_t src, uint32_t dst, uint32_t counter, uint32_t hops) {
    constexpr uint32_t full = (bytes + PACKET_MAX - 1) / PACKET_MAX, packets = full + (tags ? LINKS : 0);
    static_assert(packets <= ROUND_SLOTS && bytes % 16 == 0);
    for (uint32_t p = 0; p < packets; ++p) {
        const bool last = p + 1 == packets, tag = p >= full;
        const uint32_t at = tag ? bytes + (p - full) * TAG_BYTES : p * PACKET_MAX;
        const uint32_t size = tag ? TAG_BYTES : p + 1 == full ? bytes - at : PACKET_MAX;
        LineSender& line = lines.link[tag ? p - full : p % LINKS];
        noc_async_writes_flushed();
        const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader command{
            safe_get_noc_addr(my_x[0], my_y[0], dst + at, 0),
            safe_get_noc_addr(my_x[0], my_y[0], counter, 0),
            static_cast<uint16_t>(last ? ROUND_SLOTS - p : 1),
            true};
        if constexpr (unicast) {
            fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &line.connection, line.header, src + at, size, command, static_cast<uint8_t>(hops));
        } else {
            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &line.connection, line.header, src + at, size, command, 1, static_cast<uint8_t>(line.range));
        }
    }
}

FORCE_INLINE void wait_round(uint32_t counter, uint32_t call) {
    noc_semaphore_wait_min(words(counter), (DEVICES - 1) * ROUND_SLOTS * (call / 2 + 1));
}

void kernel_main() {
    GR_SPAN_MARKS;
    GR_SPAN_MARK(0);
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t slots = get_arg_val<uint32_t>(4), stride = get_arg_val<uint32_t>(5);
    const uint32_t counters[2] = {get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7)};
    const uint32_t call = read_call_counter(get_arg_val<uint32_t>(8));
    const auto landing = [&](uint32_t round) { return slots + ((call + round) & 1) * DEVICES * stride; };
    const auto counter = [&](uint32_t round) { return counters[(call + round) & 1]; };
    volatile tt_l1_ptr uint32_t* count = words(get_semaphore(SEM_COUNT));
    volatile tt_l1_ptr uint32_t* sent = words(get_semaphore(SEM_SENT));
    const auto partial = TensorAccessor(partial_args, get_arg_val<uint32_t>(1));
    const uint32_t stage_slices = get_write_ptr(CB_STAGE);
    const uint32_t own0 = landing(0) + rank * stride;
    const auto read_slice = [&](uint32_t d, uint32_t dst) {
        if constexpr (tile_partial) {
            read_rows<ROWS>(partial, d * WORKERS, WORKERS, FACE16, dst);
        } else {
            noc_async_read(partial.get_noc_addr(d), dst, SLICE_BYTES);
        }
    };

    // the slices this RISC ships (NCRISC also its own device's, straight into its slot)
#if defined(COMPILE_FOR_BRISC)
    const uint32_t first = rank + 1, last = DEVICES;
#else
    const uint32_t first = 0, last = rank;
    read_slice(rank, own0);
    const auto constants = TensorAccessor(const_args, get_arg_val<uint32_t>(2));
    cb_reserve_back(CB_ONES, 2);
    for (uint32_t i = 0; i < 2; ++i) {  // the live rows of the first stats tile and of the others (below)
        noc_async_read(
            constants.get_noc_addr(STAT_RUNS == 1 ? PAGE_ONES + i : PAGE_ONES + 2),
            get_write_ptr(CB_ONES) + i * T16,
            T16);
    }
#endif
    for (uint32_t d = first; d < last; ++d) {
        read_slice(d, stage_slices + d * SLICE_BYTES);
    }
    size_t connection_arg = fixed_args + 2 * consumers;
    Lines line;
    line.open(rank, connection_arg);
    GR_SPAN_MARK(1);
    noc_async_read_barrier();
    GR_SPAN_MARK(8);
    for (uint32_t i = first; i < last; ++i) {
#if defined(COMPILE_FOR_BRISC)
        const uint32_t d = first + last - 1 - i;  // the farthest device's first: the round ends with its arrival
#else
        const uint32_t d = i;
#endif
        GR_SPAN_MARK(9 + d);
        send<SLICE_BYTES, true>(line, stage_slices + d * SLICE_BYTES, own0, counter(0), d > rank ? d - rank : rank - d);
    }

    GR_SPAN_MARK(2);
    const auto gather = [&]<uint32_t round, uint32_t bytes, bool tags = false>(uint32_t posts) {
        noc_semaphore_wait_min(count, posts);
        GR_SPAN_MARK(2 + round);
        if (line.has_peers) {
            const uint32_t own = landing(round) + rank * stride;
            send<bytes, false, tags>(line, own, own, counter(round), 0);
        }
    };

    // the third round's rows, for a stage with their tags
    const auto gather_rows = [&]() {
        if constexpr (output == OUTPUT_STAGE) {
            noc_semaphore_wait_min(count, 2 * WORKERS + REDUCERS + RANK_TILES);
            volatile tt_l1_ptr uint32_t* tag = words(landing(3) + rank * stride + SLICE_BYTES);
            for (uint32_t i = 0; i < LINKS; ++i) {  // both RISCs write the same
                tag[i * TAG_BYTES / 4] = call + 3;
                tag[i * TAG_BYTES / 4 + 1] = ~(call + 3);
            }
            settle(landing(3) + rank * stride + SLICE_BYTES + (LINKS - 1) * TAG_BYTES + 4);
        }
        constexpr bool tagged = output == OUTPUT_STAGE, joined = tagged && LINKS == 1;  // one link: in the last packet
        gather.template operator()<3, SLICE_BYTES + (joined ? TAG_BYTES : 0), tagged && !joined>(
            2 * WORKERS + REDUCERS + RANK_TILES);
    };

#if defined(COMPILE_FOR_BRISC)
    gather.template operator()<1, STATS_BYTES>(WORKERS);
    for (uint32_t c = 0; c < consumers; ++c) {
        noc_semaphore_inc(
            get_noc_addr(
                get_arg_val<uint32_t>(fixed_args + 2 * c),
                get_arg_val<uint32_t>(fixed_args + 1 + 2 * c),
                get_semaphore(SEM_COUNT)),
            1);
    }
    gather.template operator()<2, PARTIAL_BYTES>(WORKERS + REDUCERS);
    if constexpr (output != OUTPUT_LOCAL) {
        gather_rows();
    }
    GR_SPAN_MARK(6);
    line.close();
    noc_async_full_barrier();
    GR_SPAN_FLUSH(40, stage_slices + 256);
    noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(SEM_SENT)), 1);
    noc_async_atomic_barrier();
#else
    cb_push_back(CB_ONES, 2);
    const uint32_t flag = get_semaphore(SEM_FLAG), workers = get_arg_val<uint32_t>(16);
    const auto set_flag = [&](uint32_t value) {
        words(flag)[0] = value;
        settle(flag);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(flag, mcast(12, flag), workers);
        noc_async_writes_flushed();
    };
    fused_started::Started{get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(10)}.begin_and_wait(
        get_arg_val<uint32_t>(11));
    GR_SPAN_MARK(6);
    GR_SPAN_MARK(7);
    wait_round(counter(0), call);
    GR_SPAN_MARK(7);
    set_flag(1);

    gather.template operator()<1, STATS_BYTES>(WORKERS);
    wait_round(counter(1), call + 1);
    GR_SPAN_MARK(8);
    // Row j of a tile is worker j's.  One run each: rank q's first 16 are face 0 of tile q, the last four of every rank
    // share face 2 of tile 0.  More: runs 2 t and 2 t + 1 of rank q fill the left and the right faces of its tile t,
    // whose rows from WORKERS on are not live
    cb_reserve_back(CB_STATS, DEVICES * STAT_TILES);
    const uint32_t tiles = get_write_ptr(CB_STATS), stats = landing(1);
    for (uint32_t q = 0; q < DEVICES; ++q) {
        constexpr uint32_t run = WORKERS * STAT_RUN, rest = run - FACE32;
        for (uint32_t h = 0; h < STAT_RUNS; ++h) {
            const uint32_t from = stats + q * stride + h * run;
            const uint32_t tile = tiles + (q * STAT_TILES + h / 2) * T32 + h % 2 * FACE32;
            noc_async_read(get_noc_addr(from), tile, FACE32);
            noc_async_read(
                get_noc_addr(from + FACE32), STAT_RUNS == 1 ? tiles + 2 * FACE32 + q * rest : tile + 2 * FACE32, rest);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_STATS, DEVICES * STAT_TILES);
    cb_wait_front(CB_RECIP_OUT, STAT_TILES);
    const uint32_t land_recip = get_write_ptr(CB_LAND_RECIP);
    for (uint32_t h = 0; h < STAT_RUNS; ++h) {
        noc_async_write_barrier();
        noc_async_write_multicast(
            get_read_ptr(CB_RECIP_OUT) + h / 2 * T32 + h % 2 * FACE32,
            mcast(12, land_recip + h * STAT_RUN),
            STAT_RUN,
            workers);
    }
    set_flag(2);
    GR_SPAN_MARK(9);
    cb_pop_front(CB_RECIP_OUT, STAT_TILES);
    Preload(23).start();

    gather.template operator()<2, PARTIAL_BYTES>(WORKERS + REDUCERS);
    wait_round(counter(2), call + 2);
    GR_SPAN_MARK(10);
    set_flag(3);

    // the reducers' low-rank tiles collect here first: one multicast instead of ten that contend for the rectangle
    noc_semaphore_wait_min(count, WORKERS + REDUCERS + RANK_TILES);
    const uint32_t land_lr = get_write_ptr(CB_LAND_LR);
    noc_async_write_barrier();
    noc_async_write_multicast(land_lr, mcast(12, land_lr), RANK_TILES * PIECE16, workers);
    set_flag(4);
    GR_SPAN_MARK(14);

    if constexpr (output != OUTPUT_LOCAL) {
        gather_rows();
    }
    if constexpr (output == OUTPUT_STAGE) {
        const uint32_t stage = get_arg_val<uint32_t>(17), cores = get_arg_val<uint32_t>(22), rows = landing(3);
        uint32_t handed = 0;
        const auto hand_over = [&](uint32_t q) {
            const uint32_t from = rows + q * stride, to = stage + q * SLICE_BYTES,
                           mark = stage + STAGE_MARKS + handed++ * MARK_BYTES;
            volatile tt_l1_ptr uint32_t* tag = words(from + SLICE_BYTES);
            for (uint32_t i = 0; i < LINKS; ++i, tag += TAG_BYTES / 4) {
                while (tag[0] != call + 3 || tag[1] != ~(call + 3)) {
                    invalidate_l1_cache();
                }
            }
            words(mark)[0] = q + 1;
            settle(mark);
            // the slice and its mark on one path (linked); the pair before is acknowledged first (settle.h)
            noc_async_write_barrier();
            noc_async_write_multicast(from, mcast(18, to), SLICE_BYTES, cores, /*linked=*/true);
            noc_async_write_multicast(mark, mcast(18, mark), MARK_BYTES, cores);
            // the multicast leaves its source out, and the next program may run on this core as well
            noc_async_write(from, get_noc_addr(my_x[noc_index], my_y[noc_index], to), SLICE_BYTES);
        };
        hand_over(rank);  // then the others, nearest first: an order that does not depend on the arrivals' times
        for (uint32_t hops = 1; hops < DEVICES; ++hops) {
            if (rank >= hops) {
                hand_over(rank - hops);
            }
            if (rank + hops < DEVICES) {
                hand_over(rank + hops);
            }
        }
    }
    if constexpr (output != OUTPUT_LOCAL) {
        wait_round(counter(3), call + 3);
    }
    GR_SPAN_MARK(11);
    const uint32_t hidden = landing(3);
    if constexpr (output == OUTPUT_GATHERED) {
        const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3));
        for (uint32_t q = 0; q < DEVICES; ++q) {
            unpack_row<ROWS>(hidden + q * stride, out, q * WORKERS, WORKERS, FACE16);
        }
    } else if constexpr (output == OUTPUT_STAGE) {
        noc_async_write_barrier();
#if !defined(GR_SPAN_FOLLOWED)
        for (uint32_t c = 0; c < consumers; ++c) {
            noc_semaphore_inc(
                get_noc_addr(
                    get_arg_val<uint32_t>(fixed_args + 2 * c), get_arg_val<uint32_t>(fixed_args + 1 + 2 * c), flag),
                1);
        }
#endif
    }
    GR_SPAN_MARK(12);
    line.close();
    noc_async_full_barrier();
    noc_semaphore_wait_min(sent, 1);
    write_call_counter(get_arg_val<uint32_t>(8), call + rounds);
    GR_SPAN_MARK(13);
    GR_SPAN_FLUSH(41, stage_slices);
#endif
}
