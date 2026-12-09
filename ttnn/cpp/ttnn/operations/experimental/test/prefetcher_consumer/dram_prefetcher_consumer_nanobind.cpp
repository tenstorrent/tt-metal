// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dram_prefetcher_consumer_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "dram_prefetcher_consumer.hpp"
#include "dram_prefetcher_validator.hpp"
#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher.hpp"

namespace ttnn::operations::experimental::test {

void bind_test_dram_prefetcher_consumer(nb::module_& mod) {
    ttnn::bind_function<"test_dram_prefetcher_consumer", "ttnn.experimental.">(
        mod,
        R"doc(
            Bench-only consumer companion to ttnn.dram_prefetcher. Builds and enqueues a
            program that loads a discard receiver kernel on each receiver core of the supplied
            GCB, looping num_iters times of wait_front(1)+pop_front(1). Used to measure
            prefetcher push bandwidth without matmul receiver-side effects.
            Used for debugging purposes, please avoid to use in any production code.

            Args:
                mesh_device: the MeshDevice to enqueue on.
                num_iters (int): total pages each receiver should consume (= num_layers * num_blocks).
                page_size_bytes (int): receiver-side page size; must match what the sender pushes
                    (in0_block_w_tiles * n_tiles_per_receiver * tile_bytes).
                global_cb (GlobalCircularBuffer): the GCB the worker-core prefetcher fills.
        )doc",
        &test_dram_prefetcher_consumer,
        nb::arg("mesh_device"),
        nb::arg("num_iters"),
        nb::arg("page_size_bytes"),
        nb::kw_only(),
        nb::arg("global_cb"));

    ttnn::bind_function<"test_tensor_prefetcher_pipe_consumer", "ttnn.experimental.">(
        mod,
        R"doc(
            Bench-only consumer companion for PrefetcherPipe delivery: the PrefetcherPipe
            counterpart of test_dram_prefetcher_consumer. Attaches every pipe on its receiver cores
            and loops num_iters times of wait_front(1)+pop_front(1), discarding the data, so the
            two transports can be benched head to head.
            Used for debugging purposes, please avoid to use in any production code.

            Args:
                mesh_device: the MeshDevice to enqueue on.
                num_iters (int): total entries each receiver should consume (= num_layers * num_blocks).
                page_size_bytes (int): entry size to Attach at; must match the per-receiver block
                    size the sender pushes.
                prefetcher_pipes (List[PrefetcherPipe]): the DRAM-sender pipes being pushed into,
                    from create_prefetcher_pipes_for_tensor_prefetcher.
                hold_cycles (int): wall-clock cycles each receiver waits before its first pop,
                    holding back every ack for at least that long. Defaults to 0.
        )doc",
        &test_tensor_prefetcher_pipe_consumer,
        nb::arg("mesh_device"),
        nb::arg("num_iters"),
        nb::arg("page_size_bytes"),
        nb::kw_only(),
        nb::arg("prefetcher_pipes"),
        nb::arg("hold_cycles") = 0);

    ttnn::bind_function<"test_dram_prefetcher_validator", "ttnn.experimental.">(
        mod,
        R"doc(
            Byte-for-byte validator receiver: for each pushed page, reads the expected
            tile range from source_tensor via TensorAccessor and memcmps against the
            received bytes. On any mismatch DPRINTs (layer, block, word) + the diverging
            bytes and hangs the core; otherwise DPRINTs progress and a final OK. After
            the expected num_layers * ring_size iterations, polls briefly for extra
            pages (sender overshoot) and hangs on overflow.

            The kernel derives its expected bytes from the (bank, receiver, block) ->
            tile-range mapping documented in
            tt_metal/impl/buffers/prefetcher_matmul_design.md §3 ("Per-block source tiles"). Used for
            debugging purposes; please avoid in any production code.

            Args:
                mesh_device: the MeshDevice to enqueue on.
                source_tensor (ttnn.Tensor): the same width-sharded DRAM tensor the
                    prefetcher is being driven with.
                num_layers (int): number of layers the prefetcher will push.
                print_stride (int): DPRINT every Nth iter; first/last always logged. 0 = first/last only.
                global_cb (GlobalCircularBuffer): the GCB the worker-core prefetcher fills.
                streaming (bool): when True, expect the streaming prefetcher's ring-rotated
                    delivery (block at FIFO position p is physical block (lead_block + p) mod
                    num_blocks). Must match the streaming flag passed to the prefetcher.
                    Defaults to False.
                rotation (List[int]): per-receiver streaming rotation indexed by global ring
                    position (must match the rotation queued to the prefetcher). Empty == identity
                    (lead_block = ring_pos), the natural topology order. Defaults to empty.
        )doc",
        &test_dram_prefetcher_validator,
        nb::arg("mesh_device"),
        nb::arg("source_tensor"),
        nb::arg("num_layers"),
        nb::arg("print_stride"),
        nb::kw_only(),
        nb::arg("global_cb"),
        nb::arg("streaming") = false,
        nb::arg("rotation") = std::vector<uint32_t>{});

    ttnn::bind_function<"test_tensor_prefetcher_pipe_validator", "ttnn.experimental.">(
        mod,
        R"doc(
            Byte-for-byte validator receiver for PrefetcherPipe delivery: the PrefetcherPipe
            counterpart of test_dram_prefetcher_validator. Attaches every pipe on its receiver
            cores and, for each delivered entry, reads the expected tile range from source_tensor
            via TensorAccessor and compares it against the received bytes. On a mismatch it DPRINTs
            (layer, block, word) plus the diverging bytes and hangs the core; otherwise it DPRINTs
            progress and a final OK, then polls briefly for an extra entry (sender overshoot) and
            hangs on overflow.

            Used for debugging purposes; please avoid in any production code.

            Args:
                mesh_device: the MeshDevice to enqueue on.
                source_tensor (ttnn.Tensor): the same receiver-contiguous DRAM tensor the
                    prefetcher is being driven with.
                num_layers (int): number of layers the prefetcher will push.
                print_stride (int): DPRINT every Nth iter; first/last always logged. 0 = first/last only.
                prefetcher_pipes (List[PrefetcherPipe]): the DRAM-sender pipes being pushed into,
                    from create_prefetcher_pipes_for_tensor_prefetcher, in any order.
                bank_to_receivers (List[Tuple[int, CoreRangeSet]]): the bank_to_receivers those
                    pipes were created from; it fixes which slab each receiver expects.
                streaming (bool): when True, expect the streaming prefetcher's ring-rotated
                    delivery (entry at FIFO position p is physical block (lead_block + p) mod
                    num_blocks). Must match the streaming flag passed to the prefetcher.
                    Defaults to False.
                rotation (List[int]): per-receiver streaming rotation indexed by global ring
                    position (must match the rotation queued to the prefetcher). Empty == identity
                    (lead_block = ring_pos), the natural topology order. Defaults to empty.
                groups (List[int]): for a grouped weight (dim -3 counts its groups), the groups the
                    prefetcher delivers, in delivery order, as its group selector picks them: ascending
                    for a mask, the list's own order (repeats included) for an INDEX_LIST selector. At
                    most 256 entries. Empty == every group, ascending. Defaults to empty.
                compare_word_stride (int): compare every Nth word of each block, from its first; 1
                    compares them all. Defaults to 1.
        )doc",
        &test_tensor_prefetcher_pipe_validator,
        nb::arg("mesh_device"),
        nb::arg("source_tensor"),
        nb::arg("num_layers"),
        nb::arg("print_stride"),
        nb::kw_only(),
        nb::arg("prefetcher_pipes"),
        nb::arg("bank_to_receivers"),
        nb::arg("streaming") = false,
        nb::arg("rotation") = std::vector<uint32_t>{},
        nb::arg("groups") = std::vector<uint32_t>{},
        nb::arg("compare_word_stride") = 1u);
}

}  // namespace ttnn::operations::experimental::test
