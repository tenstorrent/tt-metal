// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul zero fill (an operand with a dimension of 0): a product with K = 0 is a result of zeros. Its own program
// (matmul_program_artifacts.create_zero_fill_artifacts), the call's one dispatch: no operand is read and nothing is
// computed. This cluster zeroes one tile of its scratchpad with the iDMA (no hart stores) and stores it to each of its
// `num_pages` result pages from `first_page`, through the result's accessor (any placement), with one barrier.
//
// Every transfer carries the user transaction id, and the hart's tag is handed back as 0 at the end: a thread's tag is
// sticky across programs.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t first_page = get_arg(args::first_page);
    constexpr NocOptVals user_txn = {.trid = 0};

    Noc noc;
    Scratchpad<uint32_t> zero_tile(scratch::zero_tile);
    const auto acc_out = TensorAccessor(tensor::out);
    const uint32_t page_bytes = zero_tile.size_in_bytes();

    noc.async_write_zeros(zero_tile, page_bytes);
    noc.write_zeros_l1_barrier();
    for (uint32_t p = 0; p < num_pages; ++p) {
        noc.async_write<NocOptions::TXN_ID>(zero_tile, acc_out, page_bytes, {}, {.page_id = first_page + p}, user_txn);
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);

    noc_async_write_set_trid(0, noc.get_noc_id());
}
