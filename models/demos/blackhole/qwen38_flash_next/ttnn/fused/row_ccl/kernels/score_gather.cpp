// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Bounded score gather: chunks c < n = ceil(bound / 1024) of rows 0 .. rows - 1 of every device's local block scores
// (bf16 ROW_MAJOR, 1024 columns = 2 KB per chunk) land at page (rank * rows + r) * pages + c of the gathered tensor on
// every device (qsa_block.score_merge's page form); later pages are not written. n comes from the bound tensor, so one
// captured program serves every position.
// gr_fold's line transport protocol (transport_phase.h): both RISCs arrive on their direction's peers at kernel start;
// BRISC waits for the line_devices - 1 arrivals, resets the barrier and only then releases NCRISC through `go`, so no
// chunk is sent before every peer runs this program. Each chunk is one fused write + atomic-increment packet; BRISC
// waits for (line_devices - 1) x rows x n increments and resets the counter. NCRISC (backward) also writes this
// device's own pages; each RISC streams its chunks through its own ring of `slots` pages, refilled after its writes
// flush. paired: the ring's two halves alternate (the next half's DRAM reads in flight while this half sends) and two
// chunks go per packet as one fused scatter write + atomic increment (the counter then counts ceil(rows x n / 2)
// packets per peer); the same pages land at the same places. Compile-time args: 0 line_devices, 1 rows, 2 pages (chunks
// per row in the gathered tensor), 3 go semaphore id,
//   4 NCRISC ring CB, 5 BRISC ring CB, 6 ring slots, 7 paired, 8.. TensorAccessorArgs(local), (gathered), (bound).
// Runtime args: 0 rank, 1 local, 2 gathered, 3 bound addresses, 4 barrier, 5 data GlobalSemaphore addresses, then the
//   fabric connection of this RISC's direction.

#include "../../gr_fold/kernels/transport_phase.h"

constexpr uint32_t line_devices = get_compile_time_arg_val(0);
constexpr uint32_t rows = get_compile_time_arg_val(1);
constexpr uint32_t pages = get_compile_time_arg_val(2);
constexpr uint32_t go_semaphore_id = get_compile_time_arg_val(3);
#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t ring_cb = get_compile_time_arg_val(5);
#else
constexpr uint32_t ring_cb = get_compile_time_arg_val(4);
#endif
constexpr uint32_t slots = get_compile_time_arg_val(6);
constexpr bool paired = get_compile_time_arg_val(7) != 0;
constexpr uint32_t fixed_args = 6;
constexpr uint32_t chunk_bytes = 2048;
constexpr uint32_t chunk_columns = 1024;
constexpr uint32_t dram_read_grain = 64;

void kernel_main() {
    constexpr auto local_args = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<local_args.next_compile_time_args_offset()>();
    constexpr auto bound_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const auto local = TensorAccessor(local_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const auto bound_in = TensorAccessor(bound_args, get_arg_val<uint32_t>(3));
    const uint32_t barrier_addr = get_arg_val<uint32_t>(4);
    const uint32_t data_addr = get_arg_val<uint32_t>(5);
    const Noc noc;
    Semaphore<> go(go_semaphore_id);
    DataflowBuffer ring(ring_cb);
    ring.reserve_back(slots);
    const uint32_t base = ring.get_write_ptr();

    size_t connection_arg = fixed_args;
    LineSender line;
    line.open<line_devices>(rank, connection_arg);
    line.arrive(barrier_addr);

    // the bound through the ring's first slot (its 64-byte read grain)
    noc.async_read(bound_in, ring, dram_read_grain, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    const uint32_t bound = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    const uint32_t wanted = (bound + chunk_columns - 1) / chunk_columns;
    const uint32_t n = wanted < 1 ? 1 : (wanted > pages ? pages : wanted);
    const uint32_t total = rows * n;

#if defined(COMPILE_FOR_BRISC)
    // `barrier` and `data` are GlobalSemaphore words: noc_semaphore_wait_min / set take their L1 pointers
    volatile tt_l1_ptr uint32_t* barrier = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    noc_semaphore_wait_min(barrier, line_devices - 1);
    noc_semaphore_set(barrier, 0);  // reset before the release below; every send follows the release
    go.set(1);
    constexpr bool copies_own = false;
#else
    go.wait(1);
    go.set(0);
    constexpr bool copies_own = true;
#endif

    const uint64_t data_noc_addr = safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0);
    if constexpr (paired) {
        static_assert(slots % 4 == 0, "paired halves hold an even number of chunks");
        constexpr uint32_t half = slots / 2;
        auto read_batch = [&](uint32_t first, uint32_t slot) {
            const uint32_t count = total - first < half ? total - first : half;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t chunk = first + i;
                noc.async_read(
                    local,
                    ring,
                    chunk_bytes,
                    {.page_id = chunk / n, .offset_bytes = (chunk % n) * chunk_bytes},
                    {.offset_bytes = (slot + i) * chunk_bytes});
            }
        };
        auto page_of = [&](uint32_t chunk) { return (rank * rows + chunk / n) * pages + chunk % n; };
        if (line.has_peers || copies_own) {
            uint32_t slot = 0;
            read_batch(0, slot);
            for (uint32_t first = 0; first < total; first += half) {
                const uint32_t count = total - first < half ? total - first : half;
                noc.async_read_barrier();  // this batch landed
                if (first + half < total) {
                    noc.async_writes_flushed();  // the other half's packets and copies have left it
                    read_batch(first + half, half - slot);
                }
                for (uint32_t i = 0; i < count; i += 2) {
                    const uint32_t chunk = first + i;
                    const bool two = i + 1 < count;
                    const uint32_t src = base + (slot + i) * chunk_bytes;
                    if constexpr (copies_own) {
                        noc.async_write(CoreLocalMem<uint32_t>(src), out, chunk_bytes, {}, {.page_id = page_of(chunk)});
                        if (two) {
                            noc.async_write(
                                CoreLocalMem<uint32_t>(src + chunk_bytes),
                                out,
                                chunk_bytes,
                                {},
                                {.page_id = page_of(chunk + 1)});
                        }
                    }
                    if (line.has_peers) {
                        noc.async_writes_flushed();  // the packet header is rewritten only after the NoC's writes flush
                        if (two) {
                            fabric_multicast_noc_fused_scatter_write_atomic_inc(
                                &line.connection,
                                line.header,
                                src,
                                2 * chunk_bytes,
                                tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                                    {out.get_noc_addr(page_of(chunk), 0, 0),
                                     out.get_noc_addr(page_of(chunk + 1), 0, 0)},
                                    data_noc_addr,
                                    {static_cast<uint16_t>(chunk_bytes)},
                                    1,
                                    true),
                                1,
                                line.range);
                        } else {
                            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                                &line.connection,
                                line.header,
                                src,
                                chunk_bytes,
                                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                    out.get_noc_addr(page_of(chunk), 0, 0), data_noc_addr, 1, true},
                                1,
                                line.range);
                        }
                    }
                }
                slot = half - slot;
            }
        }
    } else if (line.has_peers || copies_own) {
        for (uint32_t first = 0; first < total; first += slots) {
            const uint32_t count = total - first < slots ? total - first : slots;
            noc.async_writes_flushed();  // the previous batch's packets and copies have left the ring
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t chunk = first + i;
                noc.async_read(
                    local,
                    ring,
                    chunk_bytes,
                    {.page_id = chunk / n, .offset_bytes = (chunk % n) * chunk_bytes},
                    {.offset_bytes = i * chunk_bytes});
            }
            noc.async_read_barrier();
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t chunk = first + i;
                const uint32_t page = (rank * rows + chunk / n) * pages + chunk % n;
                const uint32_t src = base + i * chunk_bytes;
                if constexpr (copies_own) {
                    noc.async_write(CoreLocalMem<uint32_t>(src), out, chunk_bytes, {}, {.page_id = page});
                }
                if (line.has_peers) {
                    noc.async_writes_flushed();  // the packet header is rewritten only after the NoC's writes flush
                    fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        &line.connection,
                        line.header,
                        src,
                        chunk_bytes,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            out.get_noc_addr(page, 0, 0), data_noc_addr, 1, true},
                        1,
                        line.range);
                }
            }
        }
    }
    noc.async_write_barrier();
    line.close();

#if defined(COMPILE_FOR_BRISC)
    volatile tt_l1_ptr uint32_t* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);
    const uint32_t packets = paired ? (total + 1) / 2 : total;
    noc_semaphore_wait_min(data, (line_devices - 1) * packets);  // every peer's every packet
    noc_semaphore_set(data, 0);
#endif
}
