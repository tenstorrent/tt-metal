// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter reader (NCRISC, NoC0). Two roles, picked by the MRS_PORT define:
//
// Matmul core (col_chunk): the W feed, then the own block's landed sum. The W feed: the weight column slice this
//   core needs (Kt x nw tiles) is read once and kept resident in cb_wgt for all steps: column 0 first (Kt tiles, K
//   rows adjacent), then columns 1..nw-1 by K row. The column sender (first core of its 5-core column group) reads
//   column 0 as one block, then the rest kb K rows at a time, into a 2-slot staging buffer one block ahead, and
//   multicasts each block down the column through the kernel_lib Mcast pipe. Own block: once the port writes the
//   landed slot's address (landed semaphore), read this core's nw tiles (column 0 at position feeder, columns 1..
//   at nf + (nw - 1) feeder) into cb_landed for the final add.
//   Between the two, this RISC pushes every chunk after step 0's column 0 (step 0's columns 1.., then column 0 /
//   columns 1.. of every later pushed step) into the port on NoC0, which carries nothing else once W is resident:
//   the A feed, the fabric landings and the port sends are NoC1's, and a push that shares the port row's NoC1 links
//   with them landed up to 4 us late (stack_push). Step 0's column 0 is BRISC's (NoC1): it is packed while this RISC
//   still feeds W. Each push is a plain noc_async_write + barrier + noc_semaphore_inc of this feeder's flag: no
//   kernel_lib helper writes a CB block into another core's L1 at a host-given offset with a completion signal
//   (Perf 2 measured this path: whole op 46.12 -> 42.57 us fastest chip with the pushes moved here from NoC1).
//
// Port core (one per ring direction and link): CB bookkeeping for data that other cores write straight into this
//   core's L1. Tells its feeders (matmul cores) where its partial slots live (mailbox semaphores), then hands on the
//   positions of each piece in order (column 0 of every feeder first, then the rest feeder-major) as each feeder's
//   flags show them landed (one flag per feeder for its BRISC push, one for its NCRISC pushes), and the landed
//   upstream sum group by group as the fabric arrival counter covers it. Own block (last step): no local slot
//   and no add here; as each group of the landed 3-chip sum arrives, every feeder whose tiles it completes gets
//   their L1 address written into its landed semaphore, and reads them itself. Re-arms the global arrival counter.
//   No NoC reads: everything this core consumes is already in its L1.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_common.hpp"
#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#endif

#ifdef MRS_PORT
void kernel_main() {
    constexpr uint32_t cb_start = get_compile_time_arg_val(0);
    constexpr uint32_t cb_local = get_compile_time_arg_val(1);
    constexpr uint32_t cb_land = get_compile_time_arg_val(2);
    constexpr uint32_t steps = get_compile_time_arg_val(3);
    constexpr uint32_t pkt = get_compile_time_arg_val(4);
    constexpr uint32_t inc_every = get_compile_time_arg_val(5);
    constexpr uint32_t mbx_start_id = get_compile_time_arg_val(6);
    constexpr uint32_t mbx_local_id = get_compile_time_arg_val(7);
    constexpr uint32_t landed_sem_id = get_compile_time_arg_val(8);  // on the feeders: address of their landed tiles
    constexpr uint32_t nw = get_compile_time_arg_val(9);              // tiles per feeder
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t nc_flag_slot = get_compile_time_arg_val(11);  // first flag slot of the feeders' NCRISC pushes
    constexpr uint32_t group_tiles = pkt * inc_every;

    uint32_t a = 0;
    const uint32_t T = get_arg_val<uint32_t>(a++);   // tiles of each piece this port handles
    const uint32_t Tp = get_arg_val<uint32_t>(a++);  // T rounded up to whole packets (the sender pops whole packets)
    const uint32_t nf = get_arg_val<uint32_t>(a++);  // feeders (matmul cores) writing into this port
    const uint32_t arrived_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_off = get_arg_val<uint32_t>(a++);  // per-feeder landing flags, after cb_start's packets
    const uint32_t feeders_idx = a;  // nf (x, y) NoC coordinates
    const uint32_t land_base = get_write_ptr(cb_land);  // before any push: the CB base (same on every port core)

    // Feeder f increments its own landing flag (16 B apart) once per pushed step, after its tiles landed. The flags
    // live in CB memory, not program semaphores, so they are zeroed here every call before the mailbox tells the
    // feeders where to write (a feeder increments only after it has read the mailbox).
    volatile tt_l1_ptr uint32_t* flags =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_start) + flag_off);
    // Slot f counts feeder f's BRISC push (step 0's column 0), slot nc_flag_slot + f its NCRISC pushes (in order).
    for (uint32_t f = 0; f < nf; ++f) {
        flags[4 * f] = 0;
        flags[4 * (nc_flag_slot + f)] = 0;
    }
    for (uint32_t f = 0; f < nf; ++f) {
        while (flags[4 * f] != 0 || flags[4 * (nc_flag_slot + f)] != 0) {
        }
    }

    {
        MaybeDeviceZoneScope("port-mailbox");
        // Where this port's partial slots live: the feeders write their tiles there.
        const uint32_t start_base = get_write_ptr(cb_start);
        const uint32_t local_base = get_write_ptr(cb_local);
        const uint32_t mbx_start = get_semaphore(mbx_start_id);
        const uint32_t mbx_local = get_semaphore(mbx_local_id);
        for (uint32_t i = 0; i < nf; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(a++);
            const uint32_t y = get_arg_val<uint32_t>(a++);
            noc_inline_dw_write(get_noc_addr(x, y, mbx_start), start_base);
            noc_inline_dw_write(get_noc_addr(x, y, mbx_local), local_base);
        }
    }

    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived_addr);

    // col_chunk layout (the same on every chip, so the relay add stays positional; handed on in position order): [column 0 of every feeder (positions f) | columns 1..nw-1 feeder-major (positions nf + (nw - 1) f + j - 1)];
    // a feeder pushes two chunks per step (column 0, then the rest): chunk k = 2 t + c of feeder f has landed once its
    // BRISC flag reads 1 (k = 0) or its NCRISC flag reads k (k >= 1: one increment per landed chunk, in order).
    constexpr uint32_t rest_w = nw - 1;
    auto take_pos = [&](uint32_t cb, uint32_t i, uint32_t t) {
        const uint32_t c = i < nf ? 0 : 1;
        const uint32_t f = i < nf ? i : (i - nf) / rest_w;
        const uint32_t k = 2 * t + c;
        volatile tt_l1_ptr uint32_t* flag = flags + 4 * (k == 0 ? f : nc_flag_slot + f);
        const uint32_t want = k == 0 ? 1 : k;
        if (i + 1 == T) {
            MaybeDeviceZoneScope("port-wait-local");
            noc_semaphore_wait_min(flag, want);
        } else {
            noc_semaphore_wait_min(flag, want);
        }
        cb_push_back(cb, 1);
    };

    // Step 0: this chip starts the chain; its partial goes straight to the sender as positions land (whole packets:
    // the padding tail of the last one is never sent). The sender starts on the first landed packet: column 0 of
    // every feeder first.
    cb_reserve_back(cb_start, Tp);
    for (uint32_t i = 0; i < T; ++i) {
        take_pos(cb_start, i, 0);
    }
    if (Tp > T) {
        cb_push_back(cb_start, Tp - T);
    }

    uint32_t incs = 0;
    for (uint32_t t = 1; t + 1 < steps; ++t) {
        cb_reserve_back(cb_local, T);
        uint32_t i = 0;
        for (uint32_t done = 0; done < T; done += group_tiles) {
            const uint32_t n = (T - done) < group_tiles ? (T - done) : group_tiles;
            // the local tiles of this arrival group first (the add pairs them tile by tile)
            for (; i < done + n; ++i) {
                take_pos(cb_local, i, t);
            }
            cb_reserve_back(cb_land, n);
            {
                MaybeDeviceZoneScope("port-wait-arrival");
                noc_semaphore_wait_min(arrived, ++incs);
            }
            cb_push_back(cb_land, n);
        }
    }
    // Own block: it lands in cb_land slot steps-2 (feeder f's tiles at positions f and nf + (nw - 1) f ..). Each feeder
    // is told once its last tile (nf + (nw - 1) (f + 1) - 1) has landed (the arrival counter covers whole groups, in
    // order): feeders are notified progressively through the last hop. The value is the slot's L1 address (never 0):
    // the feeder reads its nw tiles at their positions itself.
    {
        MaybeDeviceZoneScope("port-notify");
        const uint32_t slot = land_base + (steps - 2) * T * tile_bytes;
        const uint32_t landed_sem = get_semaphore(landed_sem_id);
        uint32_t f = 0;
        for (uint32_t done = 0; done < T; done += group_tiles) {
            const uint32_t upto = (T - done) < group_tiles ? T : done + group_tiles;
            noc_semaphore_wait_min(arrived, ++incs);
            for (; f < nf && nf + rest_w * (f + 1) <= upto; ++f) {
                const uint32_t x = get_arg_val<uint32_t>(feeders_idx + 2 * f);
                const uint32_t y = get_arg_val<uint32_t>(feeders_idx + 2 * f + 1);
                noc_inline_dw_write(get_noc_addr(x, y, landed_sem), slot);
            }
        }
    }
    // Every increment the upstream sender issued this call has been consumed: return the counter to 0.
    noc_semaphore_inc(get_noc_addr(arrived_addr), 0u - incs);
    noc_async_atomic_barrier();
    noc_async_write_barrier();
}
#else
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_wgt = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);
    constexpr uint32_t nkb = get_compile_time_arg_val(2);
    constexpr uint32_t nw = get_compile_time_arg_val(3);
    constexpr uint32_t w_sends = get_compile_time_arg_val(4);
    constexpr uint32_t w_page = get_compile_time_arg_val(5);
    constexpr uint32_t Nt = get_compile_time_arg_val(6);
    constexpr uint32_t cb_w_stage = get_compile_time_arg_val(7);  // sender only: 2 W blocks of DRAM read-ahead
    constexpr uint32_t cb_landed = get_compile_time_arg_val(8);   // own block: this core's tiles of the landed sum
    constexpr uint32_t landed_sem_id = get_compile_time_arg_val(9);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t mbx_start_id = get_compile_time_arg_val(11);  // the port's cb_start / cb_local base addresses
    constexpr uint32_t mbx_local_id = get_compile_time_arg_val(12);
    constexpr uint32_t steps = get_compile_time_arg_val(13);
    constexpr uint32_t cb_part = get_compile_time_arg_val(14);       // the chunks this RISC pushes (from compute)
    constexpr uint32_t nc_flag_slot = get_compile_time_arg_val(15);  // this RISC's flag slot on the port: + feeder
    constexpr auto w_args = TensorAccessorArgs<16>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t Kt = kb * nkb;
    // col_chunk W order: block 0 = column 0 of the slice (Kt tiles, K rows adjacent); blocks 1..nkb = K rows
    // (b - 1) kb .. b kb - 1 of columns 1..nw-1 (kb x (nw - 1) tiles, row-major). cb_wgt: [column 0 | columns 1.. by
    // K row], so column 0 can be computed and pushed after its block, and the rest K block by K block.
    constexpr uint32_t rest_w = nw - 1;
    constexpr uint32_t rest_block_tiles = kb * rest_w;
    constexpr uint32_t n_blocks = 1 + nkb;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t n0 = get_arg_val<uint32_t>(1);  // first weight column (tile) of this core
    const uint32_t port_x = get_arg_val<uint32_t>(2);  // this core's port (NoC coordinates)
    const uint32_t port_y = get_arg_val<uint32_t>(3);
    const uint32_t feeder = get_arg_val<uint32_t>(4);  // this core's position in its port's column
    const uint32_t T = get_arg_val<uint32_t>(5);       // the port's tiles per piece
    const uint32_t nf = T / nw;                        // feeders of the port: positions per column

    Noc noc;
    // W feed (col_chunk): block 0 (column 0) first, then the other columns K block by K block. The DRAM read of
    // block b+1 (into the other staging slot, sized for the largest block) overlaps the multicast of block b.
    if constexpr (w_sends) {
        MaybeDeviceZoneScope("mm-w-feed");
        const auto wacc = TensorAccessor(w_args, w_addr, w_page);
        auto pipe = mc_w.sender(noc);
        const uint32_t stage = get_write_ptr(cb_w_stage);
        constexpr uint32_t slot_bytes = Kt * w_page;
        auto read_block = [&](uint32_t b) {
            const uint32_t dst = stage + (b & 1) * slot_bytes;
#ifndef MRS_ABL_NO_FEED
            if (b == 0) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc_async_read(wacc.get_noc_addr(k * Nt + n0), dst + k * w_page, w_page);
                }
            } else {
                for (uint32_t i = 0; i < kb; ++i) {
                    const uint32_t row = ((b - 1) * kb + i) * Nt + n0 + 1;
                    for (uint32_t j = 0; j < rest_w; ++j) {
                        noc_async_read(wacc.get_noc_addr(row + j), dst + (i * rest_w + j) * w_page, w_page);
                    }
                }
            }
#else
            (void)dst;
#endif
        };
        read_block(0);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            noc_async_read_barrier();  // block b is staged (the only reads in flight)
            if (b + 1 < n_blocks) {
                read_block(b + 1);
            }
            const uint32_t tiles = b == 0 ? Kt : rest_block_tiles;
#ifdef MRS_ABL_NO_MCAST
            const uint32_t mcast_bytes = 32;  // ablation: the handshake and one 32 B write, no block payload
#else
            const uint32_t mcast_bytes = tiles * w_page;
#endif
            cb_reserve_back(cb_wgt, tiles);
            pipe.send(stage + (b & 1) * slot_bytes, get_write_ptr(cb_wgt), mcast_bytes);
            cb_push_back(cb_wgt, tiles);
        }
    } else {
        MaybeDeviceZoneScope("mm-w-feed");
        auto pipe = mc_w.receiver(noc);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t tiles = b == 0 ? Kt : rest_block_tiles;
            cb_reserve_back(cb_wgt, tiles);
            pipe.receive();
            cb_push_back(cb_wgt, tiles);
        }
    }

    // Chunks 1 .. 2 (steps - 1) - 1 (step 0's columns 1.., then column 0 / columns 1.. of steps 1..steps-2), pushed on
    // NoC0 as compute packs them: write into the port's slot for its step at the chunk's position, wait for the ack
    // (this RISC has nothing else to do until the own block lands), bump this feeder's NCRISC flag, pop. Plain NoC
    // calls: no kernel_lib helper writes a CB block into another core's L1 at a host-given offset with a completion
    // signal.
    {
        const uint32_t flag_off = get_arg_val<uint32_t>(6);  // the port's flags page, from its cb_start base
        volatile tt_l1_ptr uint32_t* mbx_start =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mbx_start_id));
        volatile tt_l1_ptr uint32_t* mbx_local =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mbx_local_id));
        noc_semaphore_wait_min(mbx_start, 1);
        noc_semaphore_wait_min(mbx_local, 1);
        const uint32_t start_addr = *mbx_start;
        const uint32_t local_addr = *mbx_local;
        const uint64_t flag_noc = get_noc_addr(port_x, port_y, start_addr + flag_off + (nc_flag_slot + feeder) * 16);
        for (uint32_t k = 1; k < 2 * (steps - 1); ++k) {
            const uint32_t t = k / 2, c = k % 2;
            const uint32_t n = c == 0 ? 1 : rest_w;
            cb_wait_front(cb_part, n);
            MaybeDeviceZoneScope("mm-push-issue");
            const uint32_t slot = t == 0 ? start_addr : local_addr + (t - 1) * T * tile_bytes;
            const uint32_t pos = c == 0 ? feeder : nf + rest_w * feeder;
#ifndef MRS_ABL_NO_PUSH
            noc_async_write(
                get_read_ptr(cb_part), get_noc_addr(port_x, port_y, slot + pos * tile_bytes), n * tile_bytes);
            noc_async_write_barrier();
#else
            (void)slot;
            (void)pos;
#endif
            noc_semaphore_inc(flag_noc, 1);
            for (uint32_t j = 0; j < n; ++j) {
                cb_pop_front(cb_part, 1);  // one at a time: the read pointer wraps only on an exact hit
            }
        }
        noc_async_atomic_barrier();
    }

    // Own block: wait for the port to report the landed 3-chip sum's slot (its L1 address), read this core's nw tiles
    // (position feeder, then nf + (nw - 1) feeder ..) into cb_landed. The semaphore goes back to 0 for the next call.
    {
        MaybeDeviceZoneScope("mm-land-fetch");
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(landed_sem_id));
        cb_reserve_back(cb_landed, nw);
        noc_semaphore_wait_min(landed, 1);
        const uint32_t slot = *landed;
        *landed = 0;
        const uint32_t dst = get_write_ptr(cb_landed);
        // column 0 at position feeder, columns 1..nw-1 contiguous at nf + (nw - 1) feeder
        noc_async_read(get_noc_addr(port_x, port_y, slot + feeder * tile_bytes), dst, tile_bytes);
        noc_async_read(get_noc_addr(port_x, port_y, slot + (nf + (nw - 1) * feeder) * tile_bytes), dst + tile_bytes,
                       (nw - 1) * tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_landed, nw);
    }
}
#endif
