# SPDX-License-Identifier: Apache-2.0
"""Three idle cores perform the B1 shared rank sum, routed add and residual writes."""

import ttnn

from ..dense import BF16, coords
from ..gdp.prefill_op import cb, core_set
from ..probe import KERNELS


def split_tail(b, wide, res, recv, routed, update, out, occupied, kernels, buffers):
    assert b.links == 1 and b.ring == 4 and b.payload == 8192
    assert wide.precise and wide.direct_unpack and wide.accum_update and wide.moe_retain_mode == 5
    assert res.dtype == out.dtype == ttnn.float32 and routed.dtype == update.dtype == BF16
    grid = b.mesh_device.compute_with_storage_grid_size()
    free = []
    for x in range(grid.x):
        for y in range(grid.y):
            core = ttnn.CoreCoord(x, y)
            if not occupied.contains(core):
                free.append(core)
    free.sort(key=lambda c: (abs(c.x - b.core.x) + abs(c.y - b.core.y), c.x, c.y))
    if len(free) < 3:
        raise ValueError("B1 expert residuals need three idle workers")
    helpers = free[:3]
    group = core_set(helpers)
    reader, local = kernels[:2]
    assert reader.compile_time_args[0] == 32 and dict(reader.defines).get("MOE") == "1"
    flags = [("NEMO_EXPERT_GAINS", "1")]
    reader.defines = [*reader.defines, *flags]
    local.defines = [*local.defines, *flags]
    args = reader.runtime_args[b.core.x][b.core.y]
    assert len(args) == 3 + 32 + int(bool(wide.substep))
    reader.runtime_args[b.core.x][b.core.y] = [*args, *coords(b.mesh_device, helpers)]

    # Pinned CB12/13 on the leader remain addressable by the helpers.
    # Only these three remote writers produce their pages.
    buffers.extend([cb(group, [3], 3), cb(group, [4], 4, BF16), cb(group, [16], 1, BF16)])
    buffers.extend(cb(group, [index], 1) for index in (12, 14, 15))
    buffers.append(cb(group, [13], 1, BF16))
    math = ttnn.RuntimeArgs()
    for core in helpers:
        math[core.x][core.y] = wide.scalars
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "expert_gains.cpp"),
            core_ranges=group,
            compile_time_args=[],
            runtime_args=math,
            config=wide.compute(res, moe=True, retain=5),
        )
    )
    for port in range(2):
        io = ttnn.RuntimeArgs()
        for tile in range(port, 3, 2):
            core = helpers[tile]
            io[core.x][core.y] = [
                *b.noc_xy,
                res.buffer_address() + tile * 4096,
                recv.buffer_address() + tile * 2048,
                update.buffer_address() + tile * 2048,
                out.buffer_address() + tile * 4096,
                routed.buffer_address() + tile * 2048,
            ]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "parallel_io.cpp"),
                core_ranges=core_set(helpers[port::2]),
                compile_time_args=[4096],
                runtime_args=io,
                defines=flags + ([("NEMO_SUBSTEP", "1")] if wide.substep else []),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[port],
                    noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[port],
                ),
            )
        )
    return occupied.merge(group)
