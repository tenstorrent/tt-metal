// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

#include <cstdint>
#include <utility>

#include "unicast_common.hpp"

using address_t = uint32_t;

// Store-and-forward reader: DFB producer, no fabric. It owns every data_valid wait (see the protocol note in
// unicast_common.hpp). Iteration 0 fills the DFB from this device's local data; later iterations relay the
// stripe upstream delivered into our output, gated on data_valid.
void kernel_main() {
    ///////////////////////////////////////////////////
    // COMPILE TIME ARGS
    ///////////////////////////////////////////////////
    constexpr uint32_t input_page_size = get_arg(args::input_page_size);
    constexpr uint32_t output_chunk_size = get_arg(args::output_chunk_size);
    constexpr uint32_t output_chunks_per_page = get_arg(args::output_chunks_per_page);
    constexpr uint32_t output_chunks_per_stripe = get_arg(args::output_chunks_per_stripe);
    constexpr uint32_t num_devices = get_arg(args::num_devices);
    constexpr uint32_t cb_page_size = get_arg(args::cb_page_size);
    constexpr bool do_init_barrier = get_arg(args::do_init_barrier) != 0;

    constexpr uint32_t inputs_per_cb_page = cb_page_size / input_page_size;
    constexpr uint32_t outputs_per_cb_page = cb_page_size / output_chunk_size;

    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////
    const uint32_t initial_stripe = get_arg(args::initial_stripe);
    const uint32_t stripe_step = get_arg(args::stripe_step);
    const uint32_t num_iters = get_arg(args::num_iters);
    const uint32_t total_chunks = get_arg(args::total_chunks);
    const uint32_t slice_start = get_arg(args::slice_start);
    const uint32_t slice_count = get_arg(args::slice_count);
    const uint32_t final_start = get_arg(args::final_start);
    const uint32_t final_count = get_arg(args::final_count);
    const uint32_t input_page_id_start = get_arg(args::input_page_id_start);
    const uint32_t input_page_id_end = get_arg(args::input_page_id_end);
    [[maybe_unused]] const address_t barrier_sem =
        GlobalSemaphore(global_sem::barrier_sem).address();  // used only if do_init_barrier
    const address_t data_valid_sem = GlobalSemaphore(global_sem::data_valid_sem).address();

    auto input_tensor_accessor = TensorAccessor(tensor::input);
    auto output_tensor_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer dfb(dfb::relay);
    auto* data_valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_valid_sem);

    OutputStripeIterator<output_chunks_per_stripe, output_chunks_per_page, output_chunk_size, num_devices> it;

    ///////////////////////////////////////////////////
    // MAIN
    ///////////////////////////////////////////////////

    // Startup barrier: wait for downstream remote device to be ready.
    // A sink direction (num_iters == 0) has no upstream here and is never signalled, so it must not wait.
    // Consume the credit instead of resetting, so an early handshake for the next launch is kept.
    if constexpr (do_init_barrier) {
        if (num_iters > 0) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), 1);
            noc_semaphore_inc(get_noc_addr(barrier_sem), uint32_t{0} - 1);
        }
    }

    uint32_t stripe = initial_stripe;
    for (uint32_t iter = 0; iter < num_iters; ++iter) {
        if (iter == 0) {
            // Local data (our own input tensor)
            uint32_t page = input_page_id_start;
            while (page < input_page_id_end) {
                dfb.reserve_back(1);
                uint32_t l1_write_addr = dfb.get_write_ptr();
                for (uint32_t i = 0; i < inputs_per_cb_page && page < input_page_id_end; ++i) {
                    noc.async_read(
                        input_tensor_accessor,
                        CoreLocalMem<uint32_t>(l1_write_addr),
                        input_page_size,
                        {.page_id = page},
                        {},
                        {});
                    l1_write_addr += input_page_size;
                    ++page;
                }
                noc.async_read_barrier();
                dfb.push_back(1);
            }
        } else {
            // Relay: read the stripe upstream delivered into our output, waiting per DFB-entry batch for its
            // chunks to arrive. base_chunk is where this read begins in the delivered-chunk stream: 0 for a full
            // stripe or an even-ring prefix half, `half` for a suffix half.
            const bool last = (iter == num_iters - 1);
            const uint32_t start = last ? final_start : slice_start;
            const uint32_t count = last ? final_count : slice_count;
            const uint32_t base_chunk = (iter - 1) * slice_count + (start - slice_start);
            it.init(stripe, start, count);
            for (uint32_t chunks_read = 0; chunks_read < count;) {
                const uint32_t batch = std::min(outputs_per_cb_page, count - chunks_read);
                noc_semaphore_wait_min(data_valid_ptr, base_chunk + chunks_read + batch);

                dfb.reserve_back(1);
                uint32_t l1_write_addr = dfb.get_write_ptr();
                for (uint32_t i = 0; i < batch; ++i) {
                    auto [page_id, byte_off] = it.next();
                    noc.async_read(
                        output_tensor_accessor,
                        CoreLocalMem<uint32_t>(l1_write_addr),
                        output_chunk_size,
                        {.page_id = page_id, .offset_bytes = byte_off},
                        {},
                        {});
                    l1_write_addr += output_chunk_size;
                }
                noc.async_read_barrier();
                dfb.push_back(1);
                chunks_read += batch;
            }
        }
        stripe = (stripe + stripe_step) % num_devices;
    }

    ///////////////////////////////////////////////////
    // CLEANUP
    ///////////////////////////////////////////////////

    // Completion: wait for all chunks, then subtract only this launch's credits; a reset could drop the next's.
    noc_semaphore_wait_min(data_valid_ptr, total_chunks);
    noc_semaphore_inc(get_noc_addr(data_valid_sem), uint32_t{0} - total_chunks);
    noc.async_atomic_barrier();
}
