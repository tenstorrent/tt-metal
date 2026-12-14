// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Any SFPU op on SrcS with every input from L1, all on trisc3. out = op(in), or op(in, in1) with two inputs.
// Bindings: dfb::in CONSUMER, dfb::in1 CONSUMER with two inputs, dfb::out PRODUCER, all handed to the SFPU pipeline.
// Defines:
//   SFPU_TEST_OP           the op tag, e.g. op::Log<false>
//   SFPU_TEST_TWO_INPUTS   the op takes two inputs: in and in1
//   SFPU_TEST_INIT_VALUES  the values init() takes, if the op has any
//   SFPU_TEST_TILE_VALUES  the run-time values tile() takes, if the op has any

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/sfpu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#ifndef SFPU_TEST_INIT_VALUES
#define SFPU_TEST_INIT_VALUES
#endif
#ifndef SFPU_TEST_TILE_VALUES
#define SFPU_TEST_TILE_VALUES
#endif

void kernel_main() {
    constexpr uint32_t num_entries = get_arg(args::num_entries);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in_id = dfb::in;  // the DFB id is a compile-time constant: it names the tiles' format
    constexpr uint32_t out_id = dfb::out;
#ifdef SFPU_TEST_TWO_INPUTS
    DataflowBuffer dfb_in1(dfb::in1);
    constexpr uint32_t in1_id = dfb::in1;
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::SrcS, Unpack<in_id, in1_id>, Pack<out_id>>;
#else
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::SrcS, Unpack<in_id>, Pack<out_id>>;
#endif
    TestOp::init(SFPU_TEST_INIT_VALUES);

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
#ifdef SFPU_TEST_TWO_INPUTS
        dfb_in1.wait_front(1);
#endif
        dfb_out.reserve_back(1);
#ifdef SFPU_TEST_TWO_INPUTS
        TestOp::unpack(dfb_in, dfb_in1);
#else
        TestOp::unpack(dfb_in);
#endif
        TestOp::pack(dfb_out);
        TestOp::tile(SFPU_TEST_TILE_VALUES);
        dfb_in.pop_front(1);  // must not free the entries before unpacker 2 has read them
#ifdef SFPU_TEST_TWO_INPUTS
        dfb_in1.pop_front(1);
#endif
        dfb_out.push_back(1);  // must not post the entry before packer 1 has written it
    }
}
