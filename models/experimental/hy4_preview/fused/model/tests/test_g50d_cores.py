# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The cores of a layer's programs on a chip, as the serving form builds them (the mock only; nothing runs): per
program the kernels of every core and the bytes of its program-allocated circular buffers, and the L1 a core has
below the lowest persistent tensor. Lines start with HY4_G50D_CORES.

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>
"""

import os

from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model import reserve as RS
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

GRID = (12, 10)


def proc(kernel):
    c = kernel.config
    if isinstance(c, ttnn.ComputeConfigDescriptor):
        return "T"
    if not hasattr(c, "processor"):
        return {"WriterConfigDescriptor": "B", "ReaderConfigDescriptor": "N"}.get(type(c).__name__, type(c).__name__)
    return "B" if c.processor == ttnn.DataMovementProcessor.RISCV_0 else "N"


def core_table(desc):
    kernels, cbs, backed = {}, {}, {}
    for k in desc.kernels:
        name = os.path.basename(str(k.kernel_source)).replace(".cpp", "")
        for c in ttnn.corerange_to_cores(k.core_ranges):
            kernels.setdefault((c.x, c.y), []).append(f"{name}:{proc(k)}")
    for cb in desc.cbs:
        is_backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
        for c in ttnn.corerange_to_cores(cb.core_ranges):
            d = backed if is_backed else cbs
            d[(c.x, c.y)] = d.get((c.x, c.y), 0) + cb.total_size
    return kernels, cbs, backed


def test_cores():
    assert is_mock(), "the mock only"
    model = DM.DecodeModel.open(
        layers=TD.LAYERS, max_positions=786_432, check_every=0, mlp_split=TD.SPLIT, tables=True
    )
    st, mesh = model.st, model.mesh
    try:
        text = [int(t) for t in TD.golden_of(3000)["input_ids"]]
        for r in range(ROWS):
            model.bind_row(r, 1000 + r)
        model.step([text[r] for r in range(ROWS)], [1000 + r for r in range(ROWS)])
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        l1 = RS.buffers(mesh, "L1")
        lowest = min(a for (_, a) in l1)
        logger.info(
            f"HY4_G50D_CORES L1: {view.total_bytes_per_bank} B a core, tensors {view.total_bytes_allocated_per_bank}, "
            f"largest free {view.largest_contiguous_bytes_free_per_bank}; {len(l1)} buffers, the lowest at {lowest}, "
            f"the highest end {max(a + s for (_, a), s in l1.items())}"
        )
        root = st.topo.root
        row_chip = (root[0], (root[1] + 1) % 4)
        other = ((root[0] + 1) % 8, (root[1] + 1) % 4)
        head = ((root[0] + 1) % 8, root[1])
        logger.info(f"HY4_G50D_CORES topo: root {root}, mesh {st.topo.mesh_shape}; chips dumped: {root} {row_chip} {head} {other}")
        seen = set()
        for state in st.layers:
            kind = ("full" if state.full else "shared", "dense" if state.mlp.dense else "moe")
            if kind in seen:
                continue
            seen.add(kind)
            a = st._set_of(state)
            st._use(state)
            for coord in (root, row_chip, head, other):
                progs = [("p1", a._p1_chip(coord, True)[0])]
                progs += st._selection_chip(state, coord) if state.full else []
                progs += [("p2", st._p2_chip(coord, "all")[0]), ("mlp", st._mlp_chip(state.mlp, coord, True)[0])]
                for name, desc in progs:
                    kernels, cbs, backed = core_table(desc)
                    used = sorted(set(kernels) | set(cbs))
                    logger.info(
                        f"HY4_G50D_CORES layer {state.key} {kind} chip {coord} {name}: {len(desc.kernels)} kernels, "
                        f"{len(used)} cores; free: "
                        + " ".join(f"{x},{y}" for y in range(GRID[1]) for x in range(GRID[0]) if (x, y) not in used)
                    )
                    groups = {}
                    for core in used:
                        key = (tuple(sorted(kernels.get(core, []))), cbs.get(core, 0), backed.get(core, 0))
                        groups.setdefault(key, []).append(core)
                    for (ks, cb, bk), cores in sorted(groups.items(), key=lambda kv: kv[1]):
                        logger.info(
                            f"HY4_G50D_CORES   {name} {coord} cores {' '.join(f'{x},{y}' for x, y in cores)}: "
                            f"cb {cb} B (+ tensor-backed {bk}); {' '.join(ks)}"
                        )
            a._programs = {}
    finally:
        model.close()
