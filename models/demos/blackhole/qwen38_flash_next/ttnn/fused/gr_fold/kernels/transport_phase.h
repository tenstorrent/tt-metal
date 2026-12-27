// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The line transport of the fused GR read: one transport core per fabric link all-gathers `tiles` local tiles over the
// TP4 line's 1D fabric from inside the program, into page t * page_tile_stride + rank * page_rank_stride of the
// gathered tensor (the chain's all-gather pages); this core carries tiles t = first_tile + i * tile_step.  `source` 0:
// a local tensor this kernel reads (NCRISC also copies it into the device's own pages); `source` 1: producer cores of
// the program write the tiles into this core's scratch CB and the device's own pages and raise the scratch semaphore
// once per tile.  A fabric link has one worker sender channel per direction and the open handshake does not queue, so
// a program keeps at most one open sender per link per direction (transport2.cpp runs two phases on one connection).
//
// NCRISC (NOC_0) sends backward (the ranks below); BRISC (NOC_1) sends forward and owns the waits.  Per phase per call:
//   1. barrier: every device raises the phase's barrier semaphore on every peer once (FACT 1: exactly
//      line_devices - 1 arrivals per counter per call); BRISC waits for line_devices - 1, resets it with a plain L1
//      store and only then releases NCRISC through `go` (FACT 2: the reset precedes every data send of either RISC).
//   2. data: each tile is one fused write + atomic-increment packet; BRISC waits for (line_devices - 1) x this core's
//      tiles (FACT 3: no device leaves a phase with partial data) and resets.
// No launch resets a semaphore, so each is reset by its owner before the program ends (BRISC: barrier, data and, with
// `source` 1, `done` and the producers' scratch semaphore; NCRISC: `go`).  A packet header is rewritten only after
// the NoC's writes are flushed.  Two phases reuse `go` and `done`: BRISC's second-phase `go.set(1)` is ordered after
// NCRISC's first-phase `go.set(0)` through `done`, so a release is never mistaken for the previous phase's; both
// arrives go out at kernel start, and the barrier argument holds per counter.  After the data wait BRISC raises each
// listed consumer's semaphore once.  The two delay arguments (spin cycles) are for skew testing; both 0 in the model.
//
// Row-trimmed sends (`row_mode`, with `rows` < 32 valid rows per tile; 0 or rows >= 32 sends whole tiles): 1 = one
// packet spanning the valid rows, 2 = one packet per chunk, 3 = packed (the valid chunks of all this core's tiles go
// as ONE packet per direction into the peers' transport-core L1, landing slot rank * slot_bytes of the `pack_cb`
// buffer: line_devices landing slots, then one staging slot per RISC; the peer's BRISC waits for one packet per source
// device and unpacks every slot into the destination pages at the byte offsets of the full-tile send), 4 = packed
// without the barrier (below). Tile = 4 faces of 16x16 stored face after face, each face row-major; rows >= `rows` of a
// destination page are not rewritten. Every row is 32 B (bf16) or 64 B (fp32), so every offset and size is a multiple
// of the 16 B NoC write alignment of Blackhole.
//
// row_mode 4 (no barrier): the landing slots are two sets (set = call parity) of a persistent L1 buffer at `land_addr`
// (a call counter word, then set 0, then set 1, line_devices slots each) and each parity has its own data semaphore
// (the runtime block's `data` = parity 0, `data1_addr` = parity 1). BRISC steps the counter at the very end (after
// `done`, i.e. after NCRISC's read); it is never reset, so a trace replay continues the parity. A device sends call
// n + 2 into a peer only after it received that peer's call n + 1 data, which the peer sends after its call n
// program ended, so a slot set and a data semaphore are reused only after the owner is done with them.
//
// `QWEN38_RING_ROUTE` (the ring fabric, host `ring_route()`): ranks form a ring of line_devices, both connections
// exist on every rank, odd ranks forward line_devices / 2 hops and even ranks line_devices / 2 - 1 (stock
// static_alternate).
//
// Runtime block of a phase at `first_arg`: 0 gathered tensor address, 1 local tensor address, 2 barrier semaphore
// address, 3 data semaphore address, 4 consumer count N, 5 consumer semaphore id, 6..6+2N the consumers' NoC (x, y).

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "../../gr_read/kernels/gr_stamps.h"

using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t phase_runtime_args = 6;              // before the consumers' coordinates
constexpr uint32_t PHASE_RT_ARGS = phase_runtime_args;  // the name the kernels ported from the PR use
#ifndef GR_ROWS
#define GR_ROWS 1
#endif
constexpr uint32_t packed_rows = GR_ROWS;  // valid rows per tile in the row-packed form

// This RISC's connection along the line: BRISC forward (the ranks above), NCRISC backward (the ranks below).
// The 1D fabric sender (WorkerToFabricEdmSender, PacketHeaderPool, fabric_multicast_noc_*) has no Device 2.0
// interface; its packets take raw 64-bit NoC addresses.
struct LineSender {
    tt::tt_fabric::WorkerToFabricEdmSender connection;
    volatile PACKET_HEADER_TYPE* header;
    uint32_t rank;
    uint32_t range;
    bool has_peers;

    template <uint32_t line_devices>
    FORCE_INLINE void open(uint32_t my_rank, size_t& connection_arg) {
        rank = my_rank;
#if defined(QWEN38_RING_ROUTE)
        constexpr uint32_t half = line_devices / 2;
#if defined(COMPILE_FOR_BRISC)
        range = (rank & 1) ? half : line_devices - 1 - half;
#else
        range = (rank & 1) ? line_devices - 1 - half : half;
#endif
#elif defined(COMPILE_FOR_BRISC)
        range = line_devices - 1 - rank;  // forward: the ranks above
#else
        range = rank;  // backward: the ranks below
#endif
        has_peers = range != 0;
        if (has_peers) {
            connection =
                tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
            connection.open();
        }
        PacketHeaderPool::reset();
        header = PacketHeaderPool::allocate_header();
    }

    FORCE_INLINE void close() {
        if (has_peers) {
            connection.close();
        }
    }

    // FACT 1: one packet per direction per counter per call, one increment on every peer's copy of the counter
    // (the peers' copies of this core hold the semaphore at the same address and the same virtual coordinates).
    FORCE_INLINE void arrive(uint32_t barrier_addr) {
        if (has_peers) {
            const Noc noc;
            noc.async_writes_flushed();
            fabric_multicast_noc_unicast_atomic_inc(
                &connection,
                header,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                    safe_get_noc_addr(my_x[0], my_y[0], barrier_addr, 0), 1, true},
                1,
                range);
        }
    }
};

// One gather phase after its arrive: the barrier wait and reset, the release, this core's tiles out, the data wait.
// close_connection: close this RISC's connection after its sends (the last phase of the kernel).
template <
    uint32_t scratch_cb,
    uint32_t tiles,
    uint32_t first_tile,
    uint32_t tile_step,
    uint32_t page_tile_stride,
    uint32_t page_rank_stride,
    uint32_t source,
    uint32_t line_devices,
    uint32_t go_semaphore_id,
    uint32_t scratch_semaphore_id,
    uint32_t done_semaphore_id,
    bool close_connection,
    uint32_t rows = 32,
    uint32_t row_mode = 0,
    uint32_t pack_cb = 0,
    uint32_t slot_bytes = 0,
    uint32_t land_addr = 0,
    uint32_t data1_addr = 0,
    bool row_packed = false,
    typename OutArgs,
    typename LocalArgs>
FORCE_INLINE void transport_phase(
    LineSender& line,
    const OutArgs& out_args,
    const LocalArgs& local_args,
    uint32_t first_arg,
    uint32_t delay_after_reset) {
    constexpr uint32_t carried_tiles = first_tile < tiles ? (tiles - first_tile + tile_step - 1) / tile_step : 0;
    static_assert(carried_tiles > 0, "a transport core carries at least one tile");
    const uint32_t out_addr = get_arg_val<uint32_t>(first_arg + 0);
    const uint32_t local_addr = get_arg_val<uint32_t>(first_arg + 1);
    const uint32_t barrier_addr = get_arg_val<uint32_t>(first_arg + 2);
    constexpr bool no_barrier = row_mode == 4;
    // no_barrier: the call parity of this phase (the counter is stepped after both RISCs read it, see the end)
    volatile tt_l1_ptr uint32_t* call_counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land_addr);
    const uint32_t parity = no_barrier ? (*call_counter & 1) : 0;
    const uint32_t data_addr = (no_barrier && parity) ? data1_addr : get_arg_val<uint32_t>(first_arg + 3);
    const uint32_t consumers = get_arg_val<uint32_t>(first_arg + 4);
    const uint32_t consumer_semaphore_id = get_arg_val<uint32_t>(first_arg + 5);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(scratch_cb);
    const Noc noc;
    DataflowBuffer scratch(scratch_cb);
    Semaphore<> go(go_semaphore_id);
    Semaphore<> scratch_ready(scratch_semaphore_id);
    Semaphore<> done(done_semaphore_id);
    // barrier_addr and data_addr are GlobalSemaphore addresses and Semaphore<> binds a program semaphore id, so their
    // waits and resets are noc_semaphore_wait_min / set, which take these volatile L1 pointers.
    volatile tt_l1_ptr uint32_t* barrier = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    volatile tt_l1_ptr uint32_t* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);
    const uint64_t data_noc_addr = safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0);
    const uint32_t rank = line.rank;

    constexpr bool trim = row_mode != 0 && rows < 32;
    constexpr uint32_t face_rows = 16;
    constexpr bool packed = trim && (row_mode == 3 || row_mode == 4);
    static_assert(!(row_packed && trim), "a phase is row-packed by its producers or row-trimmed here, not both");
    constexpr uint32_t chunks = !trim ? 1 : (row_mode == 1 ? 1 : (rows <= face_rows ? 2 : 3));
    constexpr uint32_t packets = packed ? 1 : chunks;
    const uint32_t face_bytes = tile_bytes / 4;
    const uint32_t row_bytes = face_bytes / face_rows;  // one row of one face
    uint32_t chunk_off[3] = {0, 0, 0};
    uint32_t chunk_len[3] = {tile_bytes, 0, 0};
    if constexpr (trim) {
        if constexpr (row_mode == 1) {
            chunk_len[0] =
                rows <= face_rows ? face_bytes + rows * row_bytes : 3 * face_bytes + (rows - face_rows) * row_bytes;
        } else if constexpr (rows <= face_rows) {  // modes 2, 3 and 4
            chunk_len[0] = rows * row_bytes;       // face 0 rows [0, rows)
            chunk_off[1] = face_bytes;
            chunk_len[1] = rows * row_bytes;  // face 1 rows [0, rows)
        } else {
            chunk_len[0] = 2 * face_bytes;  // faces 0 and 1, contiguous
            chunk_off[1] = 2 * face_bytes;
            chunk_len[1] = (rows - face_rows) * row_bytes;  // face 2 rows [0, rows - 16)
            chunk_off[2] = 3 * face_bytes;
            chunk_len[2] = (rows - face_rows) * row_bytes;  // face 3 rows [0, rows - 16)
        }
    }
    uint32_t pack_off[3] = {0, 0, 0};  // chunk k's offset inside one packed tile
    uint32_t pack_tile_bytes = tile_bytes;
    uint32_t pack_base = 0;
    if constexpr (packed) {
        pack_tile_bytes = 0;
        for (uint32_t k = 0; k < chunks; ++k) {
            pack_off[k] = pack_tile_bytes;
            pack_tile_bytes += chunk_len[k];
        }
        DataflowBuffer pack(pack_cb);
        pack_base = pack.get_write_ptr();
    }
    // where the landing slots of this call are: row_mode 3 the CB buffer's first line_devices slots, row_mode 4 the
    // persistent buffer's slot set of this call's parity
    const uint32_t land_base = no_barrier ? land_addr + 16 + parity * line_devices * slot_bytes : pack_base;

#if defined(COMPILE_FOR_BRISC)
    // `barrier` is a GlobalSemaphore word (see above).
    if constexpr (!no_barrier) {
        noc_semaphore_wait_min(barrier, line_devices - 1);
        noc_semaphore_set(barrier, 0);  // FACT 2: reset before the release below; the sends follow the release
    }
    if (delay_after_reset != 0) {
        riscv_wait(delay_after_reset);
    }
    GRS_MARK();
    go.set(1);
    uint32_t scratch_addr;
    if constexpr (source == 0) {
        scratch.wait_front(carried_tiles);
        scratch_addr = scratch.get_read_ptr();
    } else {
        scratch_ready.wait_min(carried_tiles);
        scratch_addr = scratch.get_write_ptr();
    }
    GRS_MARK();
#else
    uint32_t scratch_addr;
    if constexpr (source == 0) {
        const auto local = TensorAccessor(local_args, local_addr);
        scratch.reserve_back(carried_tiles);
        for (uint32_t i = 0; i < carried_tiles; ++i) {
            noc.async_read(
                local, scratch, tile_bytes, {.page_id = first_tile + i * tile_step}, {.offset_bytes = i * tile_bytes});
        }
        noc.async_read_barrier();
        scratch_addr = scratch.get_write_ptr();
        scratch.push_back(carried_tiles);
        for (uint32_t i = 0; i < carried_tiles; ++i) {
            noc.async_write(
                CoreLocalMem<uint32_t>(scratch_addr + i * tile_bytes),
                out,
                tile_bytes,
                {},
                {.page_id = (first_tile + i * tile_step) * page_tile_stride + rank * page_rank_stride});
        }
        noc.async_write_barrier();
    } else {
        scratch_addr = scratch.get_write_ptr();
    }
    go.wait(1);
    go.set(0);
    GRS_MARK();
    if constexpr (source != 0) {
        scratch_ready.wait_min(carried_tiles);
    }
    GRS_MARK();
#endif

    // row_packed: the producers wrote only the valid rows of their tiles, 2 x packed_rows x (tile_bytes / 64) bytes
    // each, packed in carry order; they go out as one packet (more past GR_PACKET_BYTES) into row (rank * tile_step +
    // first_tile) of the row-major gathered tensor
#ifdef GR_PACKET_BYTES
    constexpr uint32_t packet_bytes = GR_PACKET_BYTES;
#else
    constexpr uint32_t packet_bytes = 4096;
#endif
    // the partials are fp32: 128 bytes per tile row
    constexpr uint32_t row_packed_bytes = carried_tiles * packed_rows * 128;
    constexpr uint32_t row_packets = (row_packed_bytes + packet_bytes - 1) / packet_bytes;
#ifdef GR_PACKED_L1
    // packed into L1: the scratch holds one row per rank (the producers wrote this rank's), and this rank's row goes
    // to the same slot of the peers' copies of this core
    constexpr bool row_packed_l1 = row_packed;
    [[maybe_unused]] const uint32_t packed_row = rank * carried_tiles * packed_rows * (tile_bytes / 32);
#else
    constexpr bool row_packed_l1 = false;
    [[maybe_unused]] const uint32_t packed_row = 0;
#endif
    if constexpr (packed) {
        if (line.has_peers) {
#if defined(COMPILE_FOR_BRISC)
            const uint32_t stage = pack_base + (no_barrier ? 0 : line_devices) * slot_bytes;
#else
            const uint32_t stage = pack_base + (no_barrier ? 1 : line_devices + 1) * slot_bytes;
#endif
            // the valid chunks of every carried tile, packed into this RISC's staging slot of this core's own L1
            UnicastEndpoint self;
            for (uint32_t i = 0; i < carried_tiles; ++i) {
                for (uint32_t k = 0; k < chunks; ++k) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(scratch_addr + i * tile_bytes + chunk_off[k]),
                        self,
                        chunk_len[k],
                        {},
                        {.noc_x = my_x[noc.get_noc_id()],
                         .noc_y = my_y[noc.get_noc_id()],
                         .addr = stage + i * pack_tile_bytes + pack_off[k]});
                }
            }
            noc.async_write_barrier();
            noc.async_writes_flushed();
            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &line.connection,
                line.header,
                stage,
                carried_tiles * pack_tile_bytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(my_x[0], my_y[0], land_base + rank * slot_bytes, 0), data_noc_addr, 1, true},
                1,
                line.range);
        }
    } else if constexpr (row_packed) {
        if (line.has_peers) {
            const uint64_t packed_dst = row_packed_l1
                                            ? safe_get_noc_addr(my_x[0], my_y[0], scratch_addr + packed_row, 0)
                                            : out.get_noc_addr(rank * tile_step + first_tile, 0, 0);
            for (uint32_t sent = 0; sent < row_packed_bytes; sent += packet_bytes) {
                noc.async_writes_flushed();
                const uint32_t left = row_packed_bytes - sent;
                fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &line.connection,
                    line.header,
                    scratch_addr + packed_row + sent,
                    left < packet_bytes ? left : packet_bytes,
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{packed_dst + sent, data_noc_addr, 1, true},
                    1,
                    line.range);
            }
        }
    } else if (line.has_peers) {
        for (uint32_t i = 0; i < carried_tiles; ++i) {
            const uint32_t page = (first_tile + i * tile_step) * page_tile_stride + rank * page_rank_stride;
            for (uint32_t k = 0; k < packets; ++k) {
                noc.async_writes_flushed();
                // The fabric write takes the page's raw NoC address.
                fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &line.connection,
                    line.header,
                    scratch_addr + i * tile_bytes + chunk_off[k],
                    chunk_len[k],
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        out.get_noc_addr(page, chunk_off[k], 0), data_noc_addr, 1, true},
                    1,
                    line.range);
            }
        }
    }
    GRS_MARK();
    if constexpr (close_connection) {
        line.close();
    }
#if defined(COMPILE_FOR_BRISC)
    // `data` is a GlobalSemaphore word (see above).
    // FACT 3: every packet of every peer
    noc_semaphore_wait_min(
        data,
        (line_devices - 1) * (row_packed ? row_packets
                              : packed   ? 1
                                         : carried_tiles * packets));
    noc_semaphore_set(data, 0);
    if constexpr (packed) {  // unpack every source slot into the destination pages, then release the consumers
        for (uint32_t r = 0; r < line_devices; ++r) {
            if (r == rank) {
                continue;
            }
            for (uint32_t i = 0; i < carried_tiles; ++i) {
                const uint32_t page = (first_tile + i * tile_step) * page_tile_stride + r * page_rank_stride;
                for (uint32_t k = 0; k < chunks; ++k) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(land_base + r * slot_bytes + i * pack_tile_bytes + pack_off[k]),
                        out,
                        chunk_len[k],
                        {},
                        {.page_id = page, .offset_bytes = chunk_off[k]});
                }
            }
        }
        noc.async_write_barrier();
    }
    GRS_MARK();
    auto release_consumers = [&]() {  // the gathered pages are complete: release this program's consumers
        for (uint32_t c = 0; c < consumers; ++c) {
            Semaphore<> ready(consumer_semaphore_id);
            ready.up(
                noc,
                get_arg_val<uint32_t>(first_arg + phase_runtime_args + 2 * c),
                get_arg_val<uint32_t>(first_arg + phase_runtime_args + 1 + 2 * c),
                1);
        }
        noc.async_atomic_barrier();
    };
    if constexpr (!row_packed) {
        release_consumers();
    }
    if constexpr (source == 0) {
        scratch.pop_front(carried_tiles);
    } else {
        done.wait(1);
        done.set(0);
        scratch_ready.set(0);
    }
    if constexpr (no_barrier) {
        *call_counter = *call_counter + 1;  // after NCRISC's read (its done.set(1) follows it): the next call's parity
    }
    if constexpr (row_packed) {
        release_consumers();  // after `done`: NCRISC's own-row write has landed
    }
#else
    if constexpr (row_packed && !row_packed_l1) {
        // the device's own row, after this RISC's packets: one write from the packed scratch, complete before
        // `done` lets BRISC release the consumers
        noc.async_write(
            CoreLocalMem<uint32_t>(scratch_addr),
            out,
            carried_tiles * packed_rows * (tile_bytes / 32),
            {},
            {.page_id = rank * tile_step + first_tile});
        noc.async_write_barrier();
    }
    if constexpr (source != 0) {
        done.set(1);
    }
#endif
}
