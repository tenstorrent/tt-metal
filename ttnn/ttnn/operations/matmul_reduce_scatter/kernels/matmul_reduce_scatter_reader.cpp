// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (NCRISC, NoC0). Two roles, selected by the MRS_PORT define:
//
// Matmul core (default): load_act. Per round, the A rows of the round reach every core of the grid row through one
//   row multicast (kernel_lib Mcast channel "a"). The row's sender (staggered: row g sends from column g) reads them
//   from DRAM. Round 0 (the compute's K-block-major head) in blocks of mb x kb (a round with fewer valid rows sends only
//   those); every later round ROW-MAJOR in blocks of 1 x ka (row s, K part h), the order the DEST-resident compute
//   consumes them; a padding row's blocks move nothing on either side (CB counts stay nominal). Both block kinds are
//   the same size (ka = mb kb here), so block j of the call lives in cb_act slot j mod A_DEPTH.
//   Read-ahead (Perf 2): the sender issues the DRAM reads of the call's next block before it multicasts the current
//   one, so a block's read overlaps the previous block's multicast (cb_act holds A_DEPTH >= 3 blocks: the one computed,
//   the one multicast, the one read). Read then multicast serialized (~2.3 + ~2 us per 96 KB block against ~4.4 us of
//   matmul) left ~0.4 us of slack per block, so any DRAM hiccup stalled the grid row for good (rows finished up to
//   12 us apart). Measured: A alone 319.0 -> 286.1 us; on the DEST-resident compute (which removed the combine's slack)
//   whole op 351.4 -> 341.3 us fastest chip, all grid rows within 2.5 us (perf_experiments/a_overlap,
//   perf_experiments/dest_resident_combine).
//
// Port core (MRS_PORT): gather. Port (direction d, link l) forwards, round by round, the finished pieces of its matmul
//   cores: wait the core's mailbox slot (one increment per piece), NoC-read the piece's valid tiles from the core's
//   cb_finished slot (round mod D_FIN) for a piece of step 0, from the core's land slot q - C for a piece of a later
//   step (finished in place there; cb_finished and cb_land are the first two CBs on every matmul and port core, so
//   their addresses are the same everywhere) into cb_port_chunks in chunks of <= one packet, then ack the core (its
//   `consumed` semaphore) once the read barrier covering its last chunk returned. A batch ends at a multiple of `group` chunks in the CB (2 group
//   pages, so a reservation never wraps), at the end of a round, and before any blocking mailbox wait (no ack is held
//   while waiting). At the end every mailbox word this port owns is restored to 0.
//   Raw-API note: a pull with per-producer mailboxes and acks; no kernel_lib helper expresses it (the CCL dataflow
//   helpers move DRAM pages per bank).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

// Stage zones: permanent, compiled in only for a stage breakdown (host env MRS_STAGE_ZONES=1 adds the define), so a
// whole-op timing run keeps the profiler's per-program marker budget.
// MRS_ZONE_IF samples a hot zone (runtime condition, e.g. one step) so the per-RISC marker budget (250) holds.
// Ablation (host env MRS_ABLATE, perf breakdown only): MRS_ABL_ADRAM stubs A's DRAM reads, MRS_ABL_AMC shrinks A's
// multicast payload to one NoC word, MRS_ABL_XPAY stubs the port's pull of the pieces; every handshake stays.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#define MRS_ZONE_IF(name, cond, ...)   \
    do {                               \
        if (cond) {                    \
            DeviceZoneScopedN(name);   \
            __VA_ARGS__;               \
        } else {                       \
            __VA_ARGS__;               \
        }                              \
    } while (0)
#else
#define MaybeDeviceZoneScope(name)
#define MRS_ZONE_IF(name, cond, ...) \
    do {                             \
        __VA_ARGS__;                 \
    } while (0)
#endif
#endif

#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t mb = get_compile_time_arg_val(1);
    constexpr uint32_t kb = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(4);
    constexpr uint32_t rounds_per_step = get_compile_time_arg_val(5);
    constexpr uint32_t num_steps = get_compile_time_arg_val(6);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t ka = get_compile_time_arg_val(8);       // A K-tiles per row block (row-major rounds)
    constexpr uint32_t a_depth = get_compile_time_arg_val(9);  // cb_act blocks
    constexpr auto a_args = TensorAccessorArgs<10>();
    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t block_tiles = mb * kb;
    constexpr uint32_t a_row_blocks = Kt / ka;
    constexpr uint32_t num_rounds = num_steps * rounds_per_step;
    constexpr uint32_t r0 = 1;  // rounds sent K-block-major (mb x kb blocks): the compute's head
    static_assert(ka == block_tiles, "one block size for the head and the row blocks (cb_act slot j mod depth)");
    static_assert(a_depth >= 3, "read-ahead needs a third cb_act block");
    constexpr uint32_t block_bytes = block_tiles * a_tile_bytes;
    constexpr uint32_t head_blocks = r0 * num_k_blocks;
    constexpr uint32_t rm_blocks = mb * a_row_blocks;  // per row-major round
    constexpr uint32_t num_blocks = head_blocks + (num_rounds - r0) * rm_blocks;

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t band_start = get_arg_val<uint32_t>(1);  // first M tile-row of this grid row's band
    const uint32_t band_rows = get_arg_val<uint32_t>(2);   // valid rows in the band (<= rounds_per_step * mb)

    auto valid_of = [&](uint32_t c) -> uint32_t {  // valid rows of round c of a step
        const uint32_t done = c * mb;
        return band_rows > done ? (band_rows - done < mb ? band_rows - done : mb) : 0;
    };
    // block j of the call -> (round c of its step, row s or 0 for the head, K offset, head?)
    auto blk = [&](uint32_t j, uint32_t& c, uint32_t& s, uint32_t& k0, bool& head) {
        if (j < head_blocks) {
            head = true;
            c = (j / num_k_blocks) % rounds_per_step;
            s = 0;
            k0 = (j % num_k_blocks) * kb;
        } else {
            head = false;
            const uint32_t jj = j - head_blocks;
            const uint32_t rem = jj % rm_blocks;
            c = (r0 + jj / rm_blocks) % rounds_per_step;
            s = rem / a_row_blocks;
            k0 = (rem % a_row_blocks) * ka;
        }
    };
    auto send_bytes = [&](uint32_t j) -> uint32_t {  // 0: a padding row's block (nothing moves on either side)
        uint32_t c, s, k0;
        bool head;
        blk(j, c, s, k0, head);
        const uint32_t valid = valid_of(c);
        if (head) {
            return (valid > 0 ? valid : 1) * kb * a_tile_bytes;  // a degenerate head round still moves one row
        }
        return s < valid ? ka * a_tile_bytes : 0;
    };
    auto blocks_of_round = [&](uint32_t r) -> uint32_t { return r < r0 ? num_k_blocks : rm_blocks; };

    Noc noc;
    if (mc_a.can_send()) {
        auto pipe = mc_a.sender(noc);
        const auto a = TensorAccessor(a_args, a_addr, a_tile_bytes);
        const uint32_t base = get_write_ptr(cb_act);  // the write pointer is at the CB base at kernel start
        auto slot = [&](uint32_t j) { return base + (j % a_depth) * block_bytes; };
        auto issue_read = [&](uint32_t j) {  // no barrier: block j of the call into its slot
#ifndef MRS_ABL_ADRAM
            uint32_t c, s, k0;
            bool head;
            blk(j, c, s, k0, head);
            const uint32_t valid = valid_of(c);
            const uint32_t row0 = band_start + c * mb;
            const uint32_t dst = slot(j);
            if (head) {
                for (uint32_t i = 0; i < valid; ++i) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc_async_read(a.get_noc_addr((row0 + i) * Kt + k0 + k), dst + (i * kb + k) * a_tile_bytes,
                                       a_tile_bytes);
                    }
                }
            } else if (s < valid) {
                for (uint32_t k = 0; k < ka; ++k) {
                    noc_async_read(a.get_noc_addr((row0 + s) * Kt + k0 + k), dst + k * a_tile_bytes, a_tile_bytes);
                }
            }
#else
            (void)j;
#endif
        };
        auto mcast = [&](uint32_t j, uint32_t bytes) {
            pipe.send<SourceL1Guard::CallerManaged>(slot(j), slot(j), bytes);
            noc_async_writes_flushed();  // the multicast has read slot j
        };
        // Per block: wait for its reads (issued one block ago), reserve the next block's slot as well and issue its
        // reads, then multicast this block. Reads go first: issuing the multicast keeps the RISC busy for most of its
        // duration, so reads issued after it would barely overlap it. The send leaves the source guard to this loop
        // (CallerManaged; src == dst, no loopback): the writes-flushed before the push means the multicast has read the
        // slot before the compute can free it for a later read.
        cb_reserve_back(cb_act, block_tiles);
        issue_read(0);
        uint32_t j = 0;
        for (uint32_t r = 0; r < num_rounds; ++r) {
            MaybeDeviceZoneScope("a_round_send");
            const bool sample = r / rounds_per_step == 1;  // hot zones on step 1 only (marker budget)
            for (uint32_t b = blocks_of_round(r); b > 0; --b, ++j) {
                MRS_ZONE_IF("a_dram", sample, noc_async_read_barrier());  // block j landed
                if (j + 1 < num_blocks) {
                    MRS_ZONE_IF("a_reserve", sample, cb_reserve_back(cb_act, 2 * block_tiles));  // slots j and j + 1
                    issue_read(j + 1);
                }
                const uint32_t bytes = send_bytes(j);
                if (bytes > 0) {
#ifdef MRS_ABL_AMC
                    const uint32_t payload = 64;
#else
                    const uint32_t payload = bytes;
#endif
                    MRS_ZONE_IF("a_mcast", sample, mcast(j, payload));  // one line: the zone's name is keyed by it
                }
                cb_push_back(cb_act, block_tiles);
            }
        }
    } else {
        auto pipe = mc_a.receiver(noc);
        uint32_t j = 0;
        for (uint32_t r = 0; r < num_rounds; ++r) {
            MaybeDeviceZoneScope("a_round_recv");
            const bool sample = r / rounds_per_step == 1;
            for (uint32_t b = blocks_of_round(r); b > 0; --b, ++j) {
                MRS_ZONE_IF("a_recv_reserve", sample, cb_reserve_back(cb_act, block_tiles));
                if (send_bytes(j) > 0) {
                    MRS_ZONE_IF("a_recv_wait", sample, pipe.receive());
                }
                cb_push_back(cb_act, block_tiles);
            }
        }
    }
}

#else  // MRS_PORT

void kernel_main() {
    constexpr uint32_t cb_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);  // nominal tiles per piece (mb x nb)
    constexpr uint32_t depth_finished = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t chunk_max = get_compile_time_arg_val(5);  // tiles per packet
    constexpr uint32_t group = get_compile_time_arg_val(6);      // chunks per batch; the CB holds 2 x group
    constexpr uint32_t mailbox_stride = get_compile_time_arg_val(7);
    constexpr uint32_t max_cores = get_compile_time_arg_val(8);
    constexpr uint32_t rounds_per_step = get_compile_time_arg_val(9);
    constexpr uint32_t num_steps = get_compile_time_arg_val(10);
    constexpr uint32_t mb = get_compile_time_arg_val(11);
    constexpr uint32_t nb = get_compile_time_arg_val(12);
    constexpr uint32_t cb_land = get_compile_time_arg_val(13);
    constexpr uint32_t chunk_bytes = chunk_max * tile_bytes;
    constexpr uint32_t send_rounds = (num_steps - 1) * rounds_per_step;

    size_t a = 0;
    const uint32_t consumed_id = get_arg_val<uint32_t>(a++);
    const uint32_t mailbox_base = get_arg_val<uint32_t>(a++);
    const uint32_t num_cores = get_arg_val<uint32_t>(a++);
    const uint32_t cores_idx = a;  // per core: (x | y << 8 | k << 16), band_rows
    ASSERT(num_cores <= max_cores);

    const uint32_t finished_base = get_write_ptr(cb_finished);  // slot 0 of every core's cb_finished
    const uint32_t land_base = get_write_ptr(cb_land);          // slot 0 of every core's cb_land
    const uint32_t consumed_addr = get_semaphore(consumed_id);

    uint32_t pos = 0;   // chunks pushed so far (batch alignment)
    uint32_t c = 0;     // chunks in the current batch
    uint32_t need = 0;  // chunks the current reservation covers
    uint32_t wptr = 0;
    uint32_t acks[group + 1];
    uint32_t num_acks = 0;
    auto flush = [&]() {
        if (c > 0) {
            noc_async_read_barrier();
            cb_push_back(cb_chunks, c);
            pos += c;
            c = 0;
        }
        for (uint32_t i = 0; i < num_acks; ++i) {
            const uint32_t cw = acks[i];
            noc_semaphore_inc(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, consumed_addr), 1);
        }
        num_acks = 0;
    };

    for (uint32_t q = 0; q < send_rounds; ++q) {
        MaybeDeviceZoneScope("port_gather_round");
        const uint32_t rc = q % rounds_per_step;
        const uint32_t slot_off = (q % depth_finished) * piece_tiles * tile_bytes;
        for (uint32_t i = 0; i < num_cores; ++i) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * i);
            const uint32_t band_rows = get_arg_val<uint32_t>(cores_idx + 2 * i + 1);
            const uint32_t done = rc * mb;
            const uint32_t valid_rows = band_rows > done ? (band_rows - done < mb ? band_rows - done : mb) : 0;
            const uint32_t tiles = valid_rows * nb;
            const uint32_t nch = (tiles + chunk_max - 1) / chunk_max;
            volatile tt_l1_ptr uint32_t* mbox =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + (cw >> 16) * mailbox_stride);
            invalidate_l1_cache();
            if (*mbox < q + 1) {
                flush();  // never hold reads or acks while blocking on a producer
                // the round's first piece only (marker budget)
                MRS_ZONE_IF("port_mailbox_wait", i == 0, noc_semaphore_wait_min(mbox, q + 1));
            }
            const uint32_t piece_l1 = (q >= rounds_per_step)
                                          ? land_base + (q - rounds_per_step) * piece_tiles * tile_bytes
                                          : finished_base + slot_off;
            const uint64_t src = get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, piece_l1);
            uint32_t off = 0;
            for (uint32_t j = 0; j < nch; ++j) {
                const uint32_t n = (tiles - off + (nch - j) - 1) / (nch - j);  // near-equal chunks
                if (c == 0) {
                    need = group - pos % group;
                    cb_reserve_back(cb_chunks, need);
                    wptr = get_write_ptr(cb_chunks);
                }
#ifndef MRS_ABL_XPAY
                noc_async_read(src + off * tile_bytes, wptr + c * chunk_bytes, n * tile_bytes);
#else
                (void)src;
#endif
                off += n;
                if (++c == need) {
                    if (j + 1 == nch) {
                        acks[num_acks++] = cw;
                    }
                    flush();
                } else if (j + 1 == nch) {
                    acks[num_acks++] = cw;
                }
            }
            if (nch == 0) {
                acks[num_acks++] = cw;  // nothing valid: release the core's slot right away
            }
            if (num_acks == group + 1) {
                flush();
            }
        }
        flush();  // end of round
    }
    noc_async_atomic_barrier();
    // Re-arm: every increment of this call has landed (each mailbox word was waited to its final count).
    for (uint32_t i = 0; i < num_cores; ++i) {
        const uint32_t k = get_arg_val<uint32_t>(cores_idx + 2 * i) >> 16;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + k * mailbox_stride) = 0;
    }
}

#endif  // MRS_PORT
