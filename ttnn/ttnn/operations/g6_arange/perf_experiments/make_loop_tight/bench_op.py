# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""make_loop_tight: the g6_arange op with a selectable make_values loop (LOOP_V) and an optional
make-only ablation. Host side reuses the op's descriptor builder; only the kernel source and
defines differ. Not part of the op."""

from pathlib import Path

import ttnn

from ttnn.operations.g6_arange import g6_arange_program_descriptor as pd
from ttnn.operations.g6_arange.g6_arange import validate, _num_elements

KERNEL = Path(__file__).parent / "kernels" / "writer.cpp"
_CACHE = {}


def bench_arange(start, end, step, *, dtype, layout, device, loop_v, make_only=False, opt_level=None):
    validate(start, end, step, dtype=dtype, layout=layout, device=device)
    n = _num_elements(start, end, step)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n]), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    tensor_units = pd._ceil_div(n, pd.UNIT_ELEMS)
    grid = device.compute_with_storage_grid_size()
    key = (tensor_units, dtype, layout, loop_v, make_only, opt_level)
    if key not in _CACHE:
        kernel, cb = pd._build(out, tensor_units, grid)
        kernel.kernel_source = str(KERNEL)
        kernel.defines = [("LOOP_V", str(loop_v)), ("MAKE_ONLY", "1" if make_only else "0")]
        if opt_level is not None:
            kernel.opt_level = opt_level
        _CACHE[key] = (kernel, cb)
    kernel, cb = _CACHE[key]
    s_lo, s_hi = pd._split_word64(start)
    t_lo, t_hi = pd._split_word64(step)
    kernel.common_runtime_args = [out.buffer_address(), s_lo, s_hi, t_lo, t_hi, n]
    return ttnn.generic_op([out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb]))
