# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated bench: relu2_expert_ffn in-group `a` all-gather, 8 rotating Mcast rounds vs one parallel phase.

Geometry = relu2_expert_ffn core_layout(G=14) on the 12x10 Blackhole grid: rows of 8 (cols 0-7, rows 0-9)
+ four 4x2 blocks (cols 8-11, rows 0-7). All 14 groups gather concurrently, as in the op.
Per core: NCRISC prod_cons.cpp (producer of cb_a_local, consumer/checker of cb_a_gathered),
BRISC (NoC1) gather kernel = the variant.

Variants:
  baseline   rotating ttnn.Mcast (handshake + Flag), exactly the op's writer gather
  par_mcast  all members multicast concurrently (loopback) + multicast atomic counter; free-credit barrier
  par_ucast  same protocol, unicast all-to-all writes + unicast atomic incs
"""

from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
S = 8
BF8_TILE = 1088
A_DEPTH = 2
CB_A_LOCAL, CB_A_GATHERED, CB_SCRATCH = 0, 1, 2
MODES = {"par_ucast": 0, "par_mcast": 1, "par_mcast_ui": 2, "seq_token": 3, "par_ucast_2noc": 4}
VARIANTS = ("baseline", *MODES)


def layout():
    def rect_cores(x0, y0, x1, y1):
        return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

    groups = [rect_cores(0, y, 7, y) for y in range(10)]
    groups += [rect_cores(8, 2 * i, 11, 2 * i + 1) for i in range(4)]
    gather_rects = [((0, 0), (7, 9)), ((8, 0), (11, 7))]
    return groups, gather_rects


def _rect_crs(rect):
    (x0, y0), (x1, y1) = rect
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _dm_cfg(variant, reader):
    """Op's defaults (Reader: RISCV_1/NoC0, Writer: RISCV_0/NoC1); par_ucast_2noc needs DM_DYNAMIC_NOC on both."""
    if variant != "par_ucast_2noc":
        return ttnn.ReaderConfigDescriptor() if reader else ttnn.WriterConfigDescriptor()
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_1 if reader else ttnn.DataMovementProcessor.RISCV_0,
        noc=ttnn.NOC.NOC_0 if reader else ttnn.NOC.NOC_1,
        noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
    )


def build(device, out, variant, n_chunks, slice_tiles, full_check):
    groups, gather_rects = layout()
    all_crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(a[0], a[1]), ttnn.CoreCoord(b[0], b[1])) for a, b in gather_rects]
    )
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * slice_tiles * BF8_TILE,
            core_ranges=all_crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_A_LOCAL, data_format=ttnn.bfloat8_b, page_size=BF8_TILE)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=A_DEPTH * S * slice_tiles * BF8_TILE,
            core_ranges=all_crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_A_GATHERED, data_format=ttnn.bfloat8_b, page_size=BF8_TILE)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=64,
            core_ranges=all_crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=64)
            ],
        ),
    ]
    named = [
        ("group_size", S),
        ("slice_tiles", slice_tiles),
        ("n_chunks", n_chunks),
        ("full_check", int(full_check)),
        ("cb_a_local", CB_A_LOCAL),
        ("cb_a_gathered", CB_A_GATHERED),
        ("cb_scratch", CB_SCRATCH),
        ("mode", MODES.get(variant, 0)),
        ("sem_free", 0),
        ("sem_data", 1),
    ]

    def virt(c):
        v = device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return v.x, v.y

    rt_pc = ttnn.RuntimeArgs()
    rt_g = {}
    for g, grp in enumerate(groups):
        lo, hi = virt(grp[0]), virt(grp[-1])
        rect_noc1 = [hi[0], hi[1], lo[0], lo[1]]  # NoC1 routing order: start = high corner
        coords = [v for c in grp for v in virt(c)]
        for s, (cx, cy) in enumerate(grp):
            rt_pc[cx][cy] = [g, s]
            rt_g[(cx, cy)] = [g, s, *rect_noc1, *coords] if variant != "baseline" else [g, s]

    descriptor = ttnn.ProgramDescriptor(cbs=cbs)
    pc = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "prod_cons.cpp"),
        core_ranges=all_crs,
        compile_time_args=list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=rt_pc,
        common_runtime_args=[out.buffer_address()],
        config=_dm_cfg(variant, reader=True),
    )
    writers = []
    for rect in gather_rects:
        (x0, y0), (x1, y1) = rect
        rt = ttnn.RuntimeArgs()
        for cy in range(y0, y1 + 1):
            for cx in range(x0, x1 + 1):
                rt[cx][cy] = list(rt_g[(cx, cy)])
        src = "gather_baseline.cpp" if variant == "baseline" else "gather_parallel.cpp"
        writers.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / src),
                core_ranges=_rect_crs(rect),
                compile_time_args=[],
                named_compile_time_args=list(named),
                runtime_args=rt,
                config=_dm_cfg(variant, reader=False),
            )
        )
    if variant == "baseline":
        for rect, w in zip(gather_rects, writers):
            m = ttnn.Mcast(
                device, ttnn.McastConfig(noc=ttnn.NOC.NOC_1), _rect_crs(rect), S, ttnn.McastRotatingSenderConfig()
            )
            m.attach(descriptor, "amc", [w], 0)
    else:
        descriptor.semaphores = list(descriptor.semaphores) + [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=all_crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=all_crs, initial_value=0),
        ]
    descriptor.kernels = [pc, *writers]
    return descriptor


def run(device, out, variant, n_chunks, slice_tiles, full_check):
    desc = build(device, out, variant, n_chunks, slice_tiles, full_check)
    return ttnn.generic_op([out], desc)
