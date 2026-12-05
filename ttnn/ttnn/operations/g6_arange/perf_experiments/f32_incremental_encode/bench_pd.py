# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Program descriptor for the f32_incremental_encode bake-off.

Identical work split / CB / RT args to g6_arange_program_descriptor (reused via its helpers),
only the kernel source points at kernels/arange_writer_variants.cpp and the encode variant is
selected with the ENCODE_VARIANT define. No descriptor cache (one descriptor per launch is fine
for a bench; the kernel binary is still cached by ttnn's program cache key on defines).
"""
from pathlib import Path

import ttnn

from ttnn.operations.g6_arange import g6_arange_program_descriptor as opd

KERNEL = Path(__file__).parent / "kernels" / "arange_writer_variants.cpp"

VARIANTS = {"baseline": 0, "fast32": 1, "incr_unit": 2, "incr_block": 3}


def make_descriptor(output_tensor, start, step, n, device, variant):
    tensor_units = opd._ceil_div(n, opd.UNIT_ELEMS)
    grid = device.compute_with_storage_grid_size()
    kernel, cb = opd._build(output_tensor, tensor_units, grid)
    start_lo, start_hi = opd._split_word64(start)
    step_lo, step_hi = opd._split_word64(step)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL),
        core_ranges=kernel.core_ranges,
        compile_time_args=kernel.compile_time_args,
        runtime_args=kernel.runtime_args,
        common_runtime_args=[output_tensor.buffer_address(), start_lo, start_hi, step_lo, step_hi, n],
        defines=[("ENCODE_VARIANT", str(VARIANTS[variant]))],
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb])


def arange_variant(start, end, step, *, dtype, layout, device, variant):
    from ttnn.operations.g6_arange.g6_arange import validate, _num_elements

    validate(start, end, step, dtype=dtype, layout=layout, device=device)
    n = _num_elements(start, end, step)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n]), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.generic_op([out], make_descriptor(out, start, step, n, device, variant))
