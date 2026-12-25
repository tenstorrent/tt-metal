# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DRAM read of a weight slice per grid column by one core each, all columns at once, as mlp_ring and ln_split load W1:
per NOC and per placement of the reading cores. python weight_read_probe.py"""

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf.chip_clock import Clock
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor
from models.demos.pplx_embed_v2_context.tt.vision.mlp_ring import KERNEL_DIR, mlp_ring_weights

SRC = (
    """#include "api/dataflow/dataflow_api.h"
#include "%s/slice.hpp"
void kernel_main() {
    constexpr uint32_t NB = get_compile_time_arg_val(0), Q = get_compile_time_arg_val(1), N = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
    const auto w = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t dst = get_arg_val<uint32_t>(1), slice = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    for (uint32_t i = 0; i < N; ++i) {
        if (n) { read_slice<NB, Q>(w, slice, n, dst); }
        noc_async_read_barrier();
    }
}"""
    % KERNEL_DIR
)


def main():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    clock = Clock(dev)
    g = dev.compute_with_storage_grid_size()
    h, k = 3072, 768
    w = mlp_ring_weights(dev, torch.randn(h, k), torch.randn(h), torch.randn(k, h), torch.randn(k))
    n = 25 * -(-97 // g.x)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n * g.x * g.y * 32, 32]),
        ttnn.bfloat8_b,
        ttnn.TILE_LAYOUT,
        dev,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [n * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )
    dram = [dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(g.y)]
    print(
        f"READ grid {g.x}x{g.y}, {w.banks} banks, {n} tiles per slice, {w.q1} per burst, NOC y of the rows {dram}",
        flush=True,
    )
    place = {
        "diagonal": lambda c: (c, c % g.y),
        "row 0": lambda c: (c, 0),
        "last row": lambda c: (c, g.y - 1),
        "one core": lambda c: (c, 0) if c == 0 else None,
    }
    reps = 400
    for name, at in place.items():
        for noc in (0, 1):
            active = {at(c): c for c in range(g.x) if at(c) is not None}
            rt = [
                (
                    ttnn.CoreCoord(x, y),
                    [w.w1.buffer_address(), buf.buffer_address(), active.get((x, y), 0), n if (x, y) in active else 0],
                )
                for x in range(g.x)
                for y in range(g.y)
            ]
            kern = ttnn.KernelDescriptor(
                kernel_source=SRC,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=[w.banks, w.q1, reps, *_accessor(w.w1)],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor() if noc else ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[kern], cbs=[], semaphores=[])
            ttnn.generic_op([w.w1, buf], prog)
            a = clock()
            for _ in range(5):
                ttnn.generic_op([w.w1, buf], prog)
            b = clock()
            cyc = (b[1] - a[1]) / 5 / reps
            print(
                f"READ {name}, NOC {noc}: {cyc:.0f} cycles per slice, {n * 1088 / cyc:.1f} bytes per cycle and core",
                flush=True,
            )
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
