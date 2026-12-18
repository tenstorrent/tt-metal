// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of reader_bcast_h_8bank.cpp: named runtime args, DataflowBuffer bindings "in0" / "in1"
// (producer) and tensor bindings "src0_tensor" / "src1_tensor". Referenced only by test_bcast.cpp.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t NC = get_arg(args::NC);
    uint32_t Ht = get_arg(args::Ht);
    uint32_t Wt = get_arg(args::Wt);
    uint32_t nc1 = get_arg(args::nc1);  // if 1 we expect the bcast tensor to have NC=1

    constexpr uint32_t onetile = 1;

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    Noc noc;

    // single-tile ublocks
    const uint32_t in0_tile_bytes = dfb_in0.get_entry_size();
    const uint32_t in1_tile_bytes = dfb_in1.get_entry_size();

    const auto s0 = TensorAccessor(tensor::src0_tensor);
    const auto s1 = TensorAccessor(tensor::src1_tensor);

    uint32_t i = 0;
    uint32_t i1 = 0;

    for (uint32_t nc = 0; nc < NC; nc++) {
        for (uint32_t ht = 0; ht < Ht; ht++) {
            for (uint32_t wt = 0; wt < Wt; wt++) {
                dfb_in0.reserve_back(onetile);
                noc.async_read(s0, dfb_in0, in0_tile_bytes, {.page_id = i}, {});
                noc.async_read_barrier();
                dfb_in0.push_back(onetile);

                // for each W-tile of the first tensor we push one tile from the second arg tile list
                // but we loop the second list around
                dfb_in1.reserve_back(onetile);
                noc.async_read(s1, dfb_in1, in1_tile_bytes, {.page_id = i1}, {});
                noc.async_read_barrier();
                dfb_in1.push_back(onetile);

                i1++;
                i++;  // input tile iterates over NC Ht Wt
            }

            // bcast tensor should be NC1W (actually NC32W padded with 0s in H)
            // wrap W around for each h (broadcast)
            i1 -= Wt;
        }
        // we reused Wt tiles out of NCWt bcast tensor Ht times, now advance for next NC
        if (nc1 == 0) {  // if bcast NC==1 we don't advance but reuse the tensor
            i1 += Wt;
        }
    }
}
