// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime SPANS in place: a core's data-movement hart (conv2d_spans.hpp has the store).
//
// Every core: it reads the core's staged rows (in place its seam rows, the few input rows its windows read that are
// not its own in its shard; staged, every row they read) out of the shards that hold them into the store (at most
// `pieces` reads: a piece is a run of sticks of one shard; its own shard's part of a row comes through the NoC as
// the others do, so a row is staged whole). The shards are only read. When every read is acknowledged it stores the
// seam rows' word, which the core's engines wait for.
//
// The injector, one core of the program: ahead of that it reads the weight tiles and the bias tiles out of the DRAM
// into its own store, a bank's run of tiles in one read (the first commands of the call). Once those reads are
// acknowledged it stores the weights' mark and sends tiles and mark to every other core as one multicast
// transaction, whose last packet is the mark's alone. In place every engine waits for the weights, so the
// injector's own seam rows follow the multicast; staged, the rows are what the engines wait for longest, so the
// injector asks for its own ahead of the weights.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_spans.hpp"

namespace {

// A word of L1 that this core's engines poll, through the uncached alias.
inline volatile uint32_t* polled_word(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(MEM_L1_UNCACHED_BASE + l1_addr));
}
inline void store_word(uint32_t l1_addr, uint32_t value) { *polled_word(l1_addr) = value; }
// The same for a word that a NoC write of this hart then sends: the write takes the word out of L1, and nothing orders
// a hart's store before its own NoC command but the fence that noc_semaphore_set puts behind the store.
inline void store_word_to_send(uint32_t l1_addr, uint32_t value) { noc_semaphore_set(polled_word(l1_addr), value); }

}  // namespace

void kernel_main() {
    namespace sp = spans_in_place;
    constexpr uint32_t max_pieces = get_arg(args::max_pieces);
    static_assert(max_pieces == 8, "the kernel reads the pieces' arguments by name: eight of them");
    // The hart's reads, by what they bring: a barrier waits for one kind alone.
    constexpr uint32_t weights_trid = 1, seam_trid = 2;

    // In place the injector's reads of the weights come first, with nothing ahead of them but what they need: every
    // engine of the call waits for the weights. Staged, every core asks for its rows first, the injector too: every
    // engine of a core waits for its rows as well.
    const uint32_t inject = get_arg(args::inject);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = sp::l1_address(store_tensor);
    // The staged rows, on a transaction id of their own. A piece: `sticks` sticks from stick `first` of the input, `to`
    // sticks into the store's room. (An argument a hart reads costs it time: only those of the core's own pieces.)
    uint32_t pieces = 0;
    const auto read_pieces = [&]() __attribute__((always_inline)) {
        pieces = get_arg(args::pieces);
        if (pieces == 0) {
            return;
        }
        noc_async_read_set_trid(seam_trid);
        const auto acc_input = TensorAccessor(tensor::input);
        const auto first_of = [](uint32_t i) __attribute__((always_inline)) -> uint32_t {
            switch (i) {
                case 0: return get_arg(args::piece0);
                case 1: return get_arg(args::piece1);
                case 2: return get_arg(args::piece2);
                case 3: return get_arg(args::piece3);
                case 4: return get_arg(args::piece4);
                case 5: return get_arg(args::piece5);
                case 6: return get_arg(args::piece6);
                default: return get_arg(args::piece7);
            }
        };
        const auto place_of = [](uint32_t i) __attribute__((always_inline)) -> uint32_t {
            switch (i) {
                case 0: return get_arg(args::place0);
                case 1: return get_arg(args::place1);
                case 2: return get_arg(args::place2);
                case 3: return get_arg(args::place3);
                case 4: return get_arg(args::place4);
                case 5: return get_arg(args::place5);
                case 6: return get_arg(args::place6);
                default: return get_arg(args::place7);
            }
        };
        for (uint32_t i = 0; i < pieces; ++i) {
            const uint32_t place = place_of(i);
            noc_async_read(
                acc_input.get_noc_addr(first_of(i)),
                store + sp::seam_at + (place & 0xffff) * sp::stick_bytes,
                (place >> 16) * sp::stick_bytes);
        }
    };
    if constexpr (sp::staged) {
        read_pieces();
    }
    if (inject) {
        // Page b of a tensor is bank b's first; the bank's next pages of it follow a tile apart (the host launches the
        // kernel only on a weight that lies so: the factory's lanes_check_bank_runs).
        noc_async_read_set_trid(weights_trid);
        const auto acc_weight = TensorAccessor(tensor::weight);
        for (uint32_t b = 0; b < sp::num_banks; ++b) {
            noc_async_read(
                acc_weight.get_noc_addr(b), store + sp::weight_tile(b) * sp::tile_bytes, sp::k_tiles * sp::tile_bytes);
        }
        const auto acc_bias = TensorAccessor(tensor::bias);
        for (uint32_t b = 0; b < sp::num_banks; ++b) {
            noc_async_read(acc_bias.get_noc_addr(b), store + sp::bias_tile(b) * sp::tile_bytes, sp::tile_bytes);
        }
    }
    // The rectangle of the weights' multicast (NoC corners x0 0-5, y0 6-11, x1 12-17, y1 18-23; destinations 24-29).
    // Not inlined: every packet of the hart runs this one copy.
    const auto send = [&](uint32_t rect, uint32_t from, uint32_t to, uint32_t bytes) __attribute__((noinline)) {
        noc_async_write_multicast(
            store + from,
            get_noc_multicast_addr(
                rect & 0x3f, (rect >> 6) & 0x3f, (rect >> 12) & 0x3f, (rect >> 18) & 0x3f, store + to),
            bytes,
            (rect >> 24) & 0x3f);
    };
    if (inject) {
        const uint32_t rect = get_arg(args::rect);
        const bool others = ((rect >> 24) & 0x3f) != 0;
        // The tiles are whole in this store once every read of them is acknowledged: then the mark, and tiles and
        // mark to the other cores: the multicast's last packet takes the mark out of L1, so its store is ordered
        // before the multicast. (Noc::is_read_trid_flushed, not a barrier: a barrier also drops the hart's view of
        // L1, which it does not read here.)
        const Noc noc;
        while (!noc.is_read_trid_flushed(weights_trid)) {
        }
        store_word_to_send(store + sp::mark_at, sp::mark_word(get_arg(args::nonce)));
        if (others) {
            send(rect, sp::payload_at, sp::payload_at, sp::payload_bytes);
        }
    }

    if constexpr (!sp::staged) {
        read_pieces();
    }
    if (pieces != 0) {
        // The engines read the staged rows once the word is there: every read of them acknowledged first.
        noc_async_read_barrier_with_trid(seam_trid);
    }
    store_word(store + sp::seam_ready_at, sp::seam_word(get_arg(args::nonce)));
    noc_async_read_set_trid(0);  // the hart goes back with id 0 in its read buffer
    noc_async_read_barrier();
    if (inject) {
        noc_async_write_barrier();
    }
}
