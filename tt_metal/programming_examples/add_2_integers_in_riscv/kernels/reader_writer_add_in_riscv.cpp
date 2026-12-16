// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ckernel.h"
#include "api/debug/dprint.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    // Accessors for the tensors in DRAM. Consider these the pointers to the interleaved tensors: they know the
    // tensors' addresses and page layout (both supplied by the host through the kernel's tensor bindings).
    TensorAccessor src0(tensor::src0);
    TensorAccessor src1(tensor::src1);
    TensorAccessor dst(tensor::dst);

    // Scratchpads: this kernel's private storage in the node's SRAM (L1).
    Scratchpad<uint32_t> src0_l1(scratch::src0);
    Scratchpad<uint32_t> src1_l1(scratch::src1);
    Scratchpad<uint32_t> dst_l1(scratch::dst);

    // Read data from DRAM -> local L1.
    // Note that async_read() is a non-blocking operation. It returns immediately and the data might not be
    // available yet. Thus we need async_read_barrier() to wait until the data is available before we use it.
    // The page_id selects which page of the tensor to read. "Page" simply means a unit of data; our tensors have one.
    Noc noc;
    noc.async_read(src0, src0_l1, sizeof(uint32_t), {.page_id = 0}, {});
    noc.async_read(src1, src1_l1, sizeof(uint32_t), {.page_id = 0}, {});
    noc.async_read_barrier();

    // Do simple add in the RISC-V core
    DPRINT("Adding integers: {} + {}\n", src0_l1[0], src1_l1[0]);
    dst_l1[0] = src0_l1[0] + src1_l1[0];

    // Force the store above to land in L1 before the async_write below reads dst_l1 as its source.
    // A baby-RISCV store can retire before it lands, and the RISCV and NoC are independent L1 clients with
    // no ordering between them (MemoryOrdering.md), so the NoC could otherwise read a stale value.
    // load_blocking stalls the pipeline until the store is processed.
    (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&dst_l1[0]));

    // Write data from L1 -> DRAM. Again this is a non-blocking operation, so we need async_write_barrier() to wait
    // until the data is written to DRAM before the kernel finishes.
    noc.async_write(dst_l1, dst, sizeof(uint32_t), {}, {.page_id = 0});
    noc.async_write_barrier();
}
