// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm rows data movement, the rows self-rings form: the reader, the weight reader and the writer of the rows
// program on an L1 call, with NO ring. The compute keeps one scratch ring as a self-loop and publishes its L1 address
// in a semaphore word of each of these kernels (`ring_base`); they land and fetch the ring's tiles by address and hand
// over through semaphore words (rms_norm_compute.cpp, RMS_NORM_ROWS_SELF_RINGS, has the ring's layout and the words).
// One thread a cluster each; one source, the job by a define:
//   RS_JOB_X    reader, load_row: row r of the cluster's rows (page (row_start + r) * Wt + w of the input) is read
//               from the input's L1 banks into slot r mod DX of the ring's x tiles, the row's reads in flight together
//               under transaction id 1, one barrier, then `x_ready` = rows landed. Row r + DX is issued once `x_free`
//               covers row r (its result was handed over, its slot is free).
//   RS_JOB_W    weight reader, prepare_constants: gamma lands in the ring's first Wt tiles (rms_norm_land.hpp, the
//               forms of rms_norm_weight_reader.cpp; transaction id 0), one barrier, then `weights_ready` = 1.
//   RS_JOB_OUT  writer, store_block: the result's tile w of row r is written from slot r mod DO of the ring's result
//               tiles to its page as soon as `out_ready` (the compute's pack thread: tiles packed and in L1) covers
//               it, under transaction id 1 + r mod DO; where the cluster holds more rows than DO the slot is given
//               back (`out_done` = r + 1) once its writes have left the core.
// A kernel a job, each on its own hart: in one kernel the landings of x and of gamma queue on one hart, and they gate
// the call; any two jobs in one kernel were slower than three kernels too, and a second reader kernel landing every
// other tile gained nothing.
//
// Words left at 0 for the next run: `out_ready` (after the last tile was read) and the writer's own `ring_base` (once
// read) here; `x_ready`, `x_free`, `weights_ready`, `out_done` and the two landing kernels' `ring_base` by the
// compute, after its last read or write of each.
//
// Protocol: every NoC transfer carries a user transaction id; the read and write tags are set to the user id first and
// handed back last.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#ifdef RS_JOB_W
#include "rms_norm_land.hpp"
#endif

void kernel_main() {
    const uint32_t num_rows = get_arg(args::num_rows);
    const uint32_t row_start = get_arg(args::row_start);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t DX = get_arg(args::x_slots);
    constexpr uint32_t DO = get_arg(args::out_slots);
    constexpr uint32_t X_AT = get_arg(args::x_at);      // the ring's first x tile
    constexpr uint32_t OUT_AT = get_arg(args::out_at);  // the ring's first result tile
    static_assert(sem::ring_base.id == get_arg(args::rs_sem_base), "semaphore ids: the order of the host's list");
    static_assert(sem::ring_base.scope != SemScope::DM_LOCAL_CACHED, "the compute writes the word in L1");
    static_assert(DO >= 1 && DO <= 7, "user transaction ids 1..DO for the writes");
    (void)num_rows; (void)row_start; (void)DX; (void)DO; (void)X_AT; (void)OUT_AT; (void)tile_bytes; (void)Wt;

    Noc noc;
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());

    Semaphore<> ring_base(sem::ring_base);
    ring_base.wait_min(1);                    // the compute's first statement
    const uint32_t base = ring_base.value();  // the scratch ring's L1 address
#ifdef RS_JOB_OUT
    ring_base.set(0);  // the writer's own: nothing in the compute waits for this kernel's start (the landing kernels'
                       // words are set back by the compute, which has waited for what they land)
#endif

#ifdef RS_JOB_X
    static_assert(sem::x_ready.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1");
    static_assert(sem::x_free.scope != SemScope::DM_LOCAL_CACHED, "the compute writes the word in L1");
    constexpr NocOptVals x_txn = {.trid = 1};
    const auto acc_x = TensorAccessor(tensor::x);
    Semaphore<> x_ready(sem::x_ready);
    Semaphore<> x_free(sem::x_free);
    CoreLocalMem<uint8_t> ring(base);
    auto land_x = [&](uint32_t row) __attribute__((always_inline)) {
        for (uint32_t w = 0; w < Wt; ++w) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_x, ring, tile_bytes, {.page_id = (row_start + row) * Wt + w},
                {.offset_bytes = (X_AT + (row % DX) * Wt + w) * tile_bytes}, x_txn);
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(x_txn);
        x_ready.set(row + 1);
    };
    land_x(0);
#endif

#ifdef RS_JOB_W
    {
        static_assert(sem::weights_ready.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1");
        constexpr bool gamma_tiled = get_arg(args::gamma_tiled) != 0;
        constexpr uint32_t page_bytes = get_arg(args::page_bytes);
        constexpr uint32_t row_read_bytes = get_arg(args::row_read_bytes);
        constexpr uint32_t stick_landings = get_arg(args::stick_landings);
        constexpr bool stick_copies = get_arg(args::stick_copies) != 0;
        constexpr NocOptVals user_txn = {.trid = 0};
        const auto acc_weight = TensorAccessor(tensor::weight);
        CoreLocalMem<uint8_t> gamma_region(base);  // gamma is the ring's first Wt tiles
        land_affine<gamma_tiled, page_bytes, row_read_bytes, stick_landings, stick_copies, Wt>(
            noc, acc_weight, gamma_region, 0, tile_bytes, base);
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        Semaphore<>(sem::weights_ready).set(1);
    }
#endif

#ifdef RS_JOB_X
    for (uint32_t row = 1; row < num_rows; ++row) {
        if (row >= DX) {
            x_free.wait_min(row + 1 - DX);  // the slot's row was handed over whole
        }
        land_x(row);
    }
#endif

#ifdef RS_JOB_OUT
    {
        static_assert(sem::out_ready.scope != SemScope::DM_LOCAL_CACHED, "the compute writes the word in L1");
        static_assert(sem::out_done.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1");
        const auto acc_out = TensorAccessor(tensor::out);
        Semaphore<> out_ready(sem::out_ready);
        Semaphore<> out_done(sem::out_done);
        uint32_t ready = 0;  // result tiles known to be in L1
        for (uint32_t row = 0; row < num_rows; ++row) {
            const NocOptVals out_txn = {.trid = 1 + row % DO};
            for (uint32_t w = 0; w < Wt; ++w) {
                const uint32_t need = row * Wt + w + 1;
                if (ready < need) {
                    out_ready.wait_min(need);
                    ready = out_ready.value();
                }
                noc.async_write<NocOptions::TXN_ID>(
                    CoreLocalMem<uint8_t>(base + (OUT_AT + (row % DO) * Wt + w) * tile_bytes), acc_out, tile_bytes, {},
                    {.page_id = (row_start + row) * Wt + w}, out_txn);
            }
            if (row + DO < num_rows) {  // the compute packs row + DO into this slot: its writes out of L1 first
                noc.async_writes_flushed<NocOptions::TXN_ID>(out_txn);
                out_done.set(row + 1);
            }
        }
        out_ready.set(0);  // the compute wrote its last count before the last tile's wait read it
        for (uint32_t t = 1; t <= DO; ++t) {
            noc.async_write_barrier<NocOptions::TXN_ID>({.trid = t});
        }
    }
#endif
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
