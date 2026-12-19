# SPDX-License-Identifier: Apache-2.0
"""Split the B1 GDP TP sum and three residual writes over three cores."""

import ttnn

from ..dense import BF16, coords
from ..probe import KERNELS
from .prefill_op import cb, core_set


def add_helpers(mode, b, wide, res, recv, update, out, occupied, kernels, extra, *, gdp_tp=False):
    # Choose only after the expert and projection relays have their roles.
    assert mode in (1, 2) and b.ring == 4 and b.links == 1 and b.payload == 6144
    assert wide.retain_mode == 6 and wide.direct_unpack and wide.accum_update and wide.precise
    assert out.dtype == ttnn.float32 and res.dtype in (BF16, ttnn.float32)
    grid = b.mesh_device.compute_with_storage_grid_size()
    free = []
    for x in range(grid.x):
        for y in range(grid.y):
            core = ttnn.CoreCoord(x, y)
            if not occupied.contains(core) and all(not k.core_ranges.contains(core) for k in kernels):
                free.append(core)
    free.sort(key=lambda c: (abs(c.x - b.core.x) + abs(c.y - b.core.y), c.x, c.y))
    if len(free) < 2:
        raise ValueError("B1 GDP needs two idle workers for the residual")
    helpers = free[:2]
    group = core_set(helpers)
    reader, local = kernels[:2]
    assert reader.compile_time_args[0] == 32 and dict(reader.defines).get("MIXER") == "6"
    reader.defines = [*reader.defines, ("NEMO_PARALLEL_GAINS", "1")]
    a = reader.runtime_args[b.core.x][b.core.y]
    assert len(a) == 3 + 32 + 6 + int(bool(wide.substep))
    reader.runtime_args[b.core.x][b.core.y] = [*a, *coords(b.mesh_device, helpers)]
    source = str(KERNELS / "parallel_gains.cpp")
    tp_flags = [("NEMO_FFN_TP", "1")] if gdp_tp else []
    local.kernel_source = source
    input_flags = [flag for flag in local.defines if flag[0] in ("NEMO_GDP_INPUT", "NEMO_FUSED_MIX")]
    local.defines = [*wide.formats(res, out), ("NEMO_LOCAL_GAINS", "1"), *tp_flags, *input_flags]
    local.config = wide.compute(res, retain=7)
    # Local tile zero owns only these four pages. The two other
    # disjoint pages of each stream come directly from the helpers.
    extra[:] = [c for c in extra if c.format_descriptors[0].buffer_index not in (12, 13, 18)]
    extra.append(b._cb(13, 2048, tensor=update))
    extra.extend(
        ttnn.cb_descriptor_from_sharded_tensor(index, out, j * 3 * 4096, 4096, b.cores)
        for j, index in enumerate((12, 14, 15))
    )
    extra.extend([cb(group, [3], 3, res.dtype), cb(group, [4], 4, BF16), cb(group, [13], 1, BF16)])
    extra.extend(cb(group, [index], 1) for index in (12, 14, 15))
    math = ttnn.RuntimeArgs()
    io = ttnn.RuntimeArgs()
    page = 4096 if res.dtype == ttnn.float32 else 2048
    for tile, core in enumerate(helpers, 1):
        math[core.x][core.y] = wide.scalars
        io[core.x][core.y] = [
            *b.noc_xy,
            res.buffer_address() + tile * page,
            recv.buffer_address() + tile * 2048,
            update.buffer_address() + tile * 2048,
            out.buffer_address() + tile * 4096,
        ]
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=source,
            core_ranges=group,
            compile_time_args=[],
            runtime_args=math,
            defines=tp_flags,
            config=wide.compute(res, retain=7),
        )
    )
    # Mode one shares NoC0. Mode two gives each helper a separate port
    # on the boundary for the four reads and four return writes.
    for port in range(mode):
        workers = helpers[port::mode]
        args = ttnn.RuntimeArgs()
        for core in workers:
            args[core.x][core.y] = list(io[core.x][core.y])
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "parallel_io.cpp"),
                core_ranges=core_set(workers),
                compile_time_args=[page],
                runtime_args=args,
                defines=[("NEMO_SUBSTEP", "1")] if wide.substep else [],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[port],
                    noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[port],
                ),
            )
        )
    return group
