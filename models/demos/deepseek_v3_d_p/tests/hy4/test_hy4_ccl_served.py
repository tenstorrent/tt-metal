# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""goal50 / pf, measurement: what ONE stock all-to-all of the 2D MLA's q stem costs AS SERVED, beside an element-wise
program on the same tensor. A trace of k calls (k = 1 and 16), replayed 20 times back to back with one synchronize,
best of three rounds: us a call. With 16 a trace the launch of the trace itself is shared, so the difference of the
two is what a program more in a pass costs; the element-wise program is the same measurement for a program with no
fabric connection. Shapes of the q stem (tt/mla/mla_2d.py _q_stem_2d) at R rows a chip of the SP slab:
    over SP: [1, 2, 8 R, D] -> [1, 16, R, D]      over TP: [1, 16, R, D] -> [1, 64, R / 4, D]
with D = 512 (the latent part) and 64 (the RoPE part); HY4_PF_CCL_ROWS = "128,512" (the short and the long stack).
Nothing is compared: the op is the stack's own. Lines start with HY4_PF ccl.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.tt import prefill_bridge as pb

ROWS = [int(v) for v in os.environ.get("HY4_PF_CCL_ROWS", "128,512").split(",") if v]
WIDTHS = [int(v) for v in os.environ.get("HY4_PF_CCL_WIDTHS", "64,512").split(",") if v]
LINKS = int(os.environ.get("HY4_PF_CCL_LINKS", "2"))  # (ttMLA's ccl_num_links on Blackhole)
# HY4_PF_CCL_DTYPES="bf16,bfp8": the same tensors as bfloat8_b tiles (1,088 B a tile where bf16 has 2,048): what the
# bytes on the links are worth (goal50/pf's "bfp8 on the wire" question), and a typecast bf16 -> bfp8 beside them
DTYPES = [v for v in os.environ.get("HY4_PF_CCL_DTYPES", "bf16").split(",") if v]
TT_DTYPE = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}
REPLAYS, ROUNDS, MANY = 20, 3, 16
SP_AXIS, TP_AXIS = 0, 1


def a2a(axis):
    return lambda x: ttnn.experimental.all_to_all_async_generic(
        x, in_dim=1, out_dim=2, num_links=LINKS, memory_config=ttnn.DRAM_MEMORY_CONFIG, cluster_axis=axis
    )


def served_us(mesh, op, x, k):
    """us a call of ``op(x)``: a trace of k calls, REPLAYS replays back to back, one synchronize; best of ROUNDS."""
    ttnn.deallocate(op(x))  # (compiled before the capture)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(k):
        ttnn.deallocate(op(x))
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    best = None
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(REPLAYS):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        dt = (time.perf_counter() - t0) * 1e6 / (REPLAYS * k)
        best = dt if best is None else min(best, dt)
    ttnn.release_trace(mesh, tid)
    return best


@pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=64 << 20), pb.MESH)],  # (the mesh as every Hy4 job opens it)
    indirect=True,
    ids=["8x4"],
)
@pytest.mark.timeout(0)
def test_ccl_served(mesh_device):
    mesh = mesh_device
    mock = os.environ.get("HY4_MOCK", "0") == "1"
    for rows, width, kind in [(r, w, d) for r in ROWS for w in WIDTHS for d in DTYPES]:
        if True:
            cases = (
                ("all-to-all over SP", a2a(SP_AXIS), [1, 2, 8 * rows, width]),
                ("all-to-all over TP", a2a(TP_AXIS), [1, 16, rows, width]),
                ("multiply (one element-wise program)", lambda x: ttnn.multiply(x, x, memory_config=ttnn.DRAM_MEMORY_CONFIG), [1, 16, rows, width]),
            )  # fmt: skip
            if kind == "bf16" and "bfp8" in DTYPES:
                cases += (
                    ("typecast bf16 -> bfp8", lambda x: ttnn.typecast(x, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG), [1, 16, rows, width]),
                )  # fmt: skip
            for name, op, shape in cases:
                name = f"{name}, {kind}"
                x = ttnn.from_torch(
                    torch.randn(shape),
                    dtype=TT_DTYPE[kind],
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
                y = op(x)
                out = tuple(y.shape)
                ttnn.deallocate(y)
                if mock:
                    logger.info(f"HY4_PF ccl [{rows} rows a chip, width {width}] {name}: {shape} -> {out}: compiled")
                    ttnn.deallocate(x)
                    continue
                one, many = served_us(mesh, op, x, 1), served_us(mesh, op, x, MANY)
                payload = shape[1] * shape[2] * shape[3] * 2
                logger.info(
                    f"HY4_PF ccl [{rows} rows a chip, width {width}] {name}: {shape} -> {list(out)} ({payload >> 10} KB a "
                    f"chip): {one:.1f} us a call with 1 a trace, {many:.1f} us a call with {MANY} a trace"
                )
                ttnn.deallocate(x)


@pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=64 << 20), pb.MESH)],
    indirect=True,
    ids=["8x4"],
)
@pytest.mark.timeout(0)
def test_ccl_links(mesh_device):
    """What the fabric says of its links (no op runs): the links a collective may ask for on each axis by the stack's
    table (tt_ccl.get_num_links) and the fewest links any hop of the axis forwards on (tt_ccl._live_links_on_axis)."""
    from models.demos.deepseek_v3_d_p.tt import tt_ccl

    for axis, name in ((SP_AXIS, "sequence axis (8 chips)"), (TP_AXIS, "hidden axis (4 chips)")):
        try:
            live = tt_ccl._live_links_on_axis(mesh_device, axis)
        except Exception as error:  # (a question to the fabric: never the reason a job fails)
            live = f"not known ({error})"
        logger.info(
            f"HY4_PF ccl links, {name}: the stack's table allows {tt_ccl.get_num_links(mesh_device, axis)}; the fewest "
            f"live links of a hop on the axis: {live}; the stack's ops ask for {LINKS}"
        )
