# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MOCK ONLY: the L1 of a full-indexer layer at 16 token rows (PLAN.md section 19.17; a design question, nothing of
it runs). What exists is put side by side on the mock Galaxy and counted: the 16-row layer (P1 and P2 of a
shared-indexer layer), and beside it, on the same arena, a FULL-indexer layer's 8-row program set with its selection
chain (scan, top-k merge, cut: test_full.py FullQueryCase with ``host=``). Every persistent L1 tensor of the
selection chain is named with its bytes, and every program's largest set of circular buffers is put against what is
left: the 16-row P2's attention cores are the worst core.

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file>
"""

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.collective import collective as cl
from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests import test_full as TF
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import galaxy
from models.experimental.hy4_preview.fused.layer_attn.tests.test_step16 import StepCase
from models.experimental.hy4_preview.fused.merges import topk_merge as tm


@galaxy
def test_l1(mesh_device):
    if not A.is_mock():
        pytest.skip("the mock's size check")
    l1 = lambda: ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_allocated_per_bank
    total = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_per_bank
    case16 = StepCase(mesh_device, rows=16)
    a16 = case16.a
    with16 = l1()
    # the selection chain's objects, each with the L1 address space its construction takes
    taken = {}

    def counted(cls, name):
        init = cls.__init__

        def wrapper(self, *args, **kw):
            before = l1()
            init(self, *args, **kw)
            taken[name] = taken.get(name, 0) + l1() - before

        cls.__init__ = wrapper
        return init

    keep = [
        (isc.Scan, counted(isc.Scan, "the scan")),
        (tm.TopkMergeHub, counted(tm.TopkMergeHub, "the top-k merge (hub form)")),
        (isc.Cut, counted(isc.Cut, "the cut")),
    ]
    try:
        case8 = TF.FullQueryCase(mesh_device, host=a16)
    finally:
        for cls, init in keep:
            cls.__init__ = init
    a8 = case8.a
    held = l1()
    logger.info(
        f"HY4_MK8A full16 mock: persistent L1 per core: the 16-row layer {with16} B; with a full-indexer layer's 8-row program "
        f"set and its selection chain beside it {held} B (+ {held - with16}); of that the selection chain's own tensors: {taken}"
    )
    coord = (0, 1)
    empty = lambda: ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
    progs = {}
    progs["16-row P1 (shared layer)"] = a16._p1_chip(coord, False)[0]
    progs["16-row P2"] = a16._p2_chip(coord, "all")[0]
    progs["8-row P1 of a full layer (latent append, key append, index query)"] = a8._p1_chip(coord, False)[0]
    progs["scan (8 users)"] = case8.scan.append_to(empty(), coord)
    hub = empty()
    frag = cl.Fragment(mesh_device, coord, hub, case8.hub.sender_core, [case8.hub.hub_core], case8.hub.wait_limit)
    case8.hub.append_to(hub, frag, coord)
    frag.finish()
    progs["top-k merge"] = hub
    progs["8-row P2"] = a8._p2_chip(coord, "all")[0]
    for name, desc in progs.items():
        size, core, sems = TF.cb_peak(desc)
        logger.info(
            f"HY4_MK8A full16 mock L1 {name}: largest CB set {size} B on core {core}; with the tensors {size + held} of {total} B: "
            f"{'fits, ' + str(total - size - held) + ' B free' if size + held <= total else 'DOES NOT FIT by ' + str(size + held - total) + ' B'}"
        )
    logger.info(f"HY4_MK8A full16 mock: the arena {a16.lay.arena} B by role {a16.lay.roles}")
