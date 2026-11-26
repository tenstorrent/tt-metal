# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The L1 of the ROOT's site cores through a decode pass: how far each program's own circular buffers reach on them,
against where the tensors start. What lies between is touched by no program of the pass on those cores: it is where
data fetched for a later program's site can wait (the MLP half's site data across P2: goal50/model2 NOTES).

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>          (mock only: nothing runs)

Per program of the step (one line per kind), on the root chip: the end of the program-allocated buffers on each of
the 16 site cores (the buffers are laid out as the host does: a buffer starts at the largest end of the cores it is
on), the largest end on any core of the chip and that core. Lines start with HY4_SL1.
"""

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests.test_launch_ring import DEFAULT_RING, ring_extra

L1_BASE = 41_888 + DEFAULT_RING  # where a core's allocatable L1 starts with the default ring (112,576)


def cb_ends(prog):
    """{core: the end of the program-allocated buffers on it, bytes above the start of the allocatable L1}, the
    tensor-backed buffers aside."""
    end = {}
    for cb in prog.cbs:
        backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
        if backed:
            continue
        cores = [(c.x, c.y) for c in ttnn.corerange_to_cores(cb.core_ranges)]
        at = max((end.get(c, 0) for c in cores), default=0)
        for c in cores:
            end[c] = at + cb.total_size
    return end


@pytest.mark.timeout(0)
def test_site_l1(monkeypatch):
    assert is_mock(), "mock only: HY4_MOCK=1"
    extra = ring_extra(monkeypatch)
    model = DM.DecodeModel.open(layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT)
    try:
        st = model.st
        root = st.topo.root
        mc = ttnn.MeshCoordinate(*root)
        rng = ttnn.MeshCoordinateRange(mc, mc)
        view = ttnn.get_memory_view(model.mesh, ttnn.BufferType.L1)
        bank, tensors = view.total_bytes_per_bank, view.total_bytes_allocated_per_bank
        site = [(c.x, c.y) for c in st.site.cores]
        programs = [(f"IN{'b' * n}", *one) for n, one in enumerate(model.ein.programs(model.ids_in))]
        programs += st.step_programs(first_post=True, last_post=False)
        programs += [("HEAD", *model.head.program(model.ids_out, model.kept))]
        label = f"site L1 [{TD.LAYERS} layers, experts {TD.SPLIT}{f', ring + {extra} B' if extra else ''}]"
        logger.info(
            f"HY4_SL1 {label}: a core's allocatable L1 {bank} B from address {L1_BASE + extra}; tensors {tensors} B at "
            f"its top: the lowest tensor byte at offset {bank - tensors} (address {L1_BASE + extra + bank - tensors})"
        )
        seen, worst_site, worst_any = {}, 0, 0
        for name, _, desc in programs:
            end = cb_ends(desc[rng])
            on_site = [end.get(c, 0) for c in site]
            top = max(end.values(), default=0)
            top_core = max(end, key=end.get) if end else None
            key = (name.split("[")[0], tuple(on_site), top)
            worst_site, worst_any = max(worst_site, max(on_site)), max(worst_any, top)
            if key in seen:
                continue
            seen[key] = True
            logger.info(
                f"HY4_SL1 {label} {name}: on the root's site cores the program's buffers end at "
                f"{sorted(set(on_site))} B (column x = {site[0][0]}: {[end.get(c, 0) for c in site if c[0] == site[0][0]]}, "
                f"the other: {[end.get(c, 0) for c in site if c[0] != site[0][0]]}); the largest on the chip {top} B on core {top_core}"
            )
        # which processors of the site cores each program uses (a data-movement processor that a program leaves
        # idle on them can carry a kernel of the model's own in that program)
        from pathlib import Path

        from models.experimental.hy4_preview.fused.model.tests.test_launch_ring import processors

        shown = set()
        for name, _, desc in programs:
            kind = name.split("[")[0]
            use = {}
            for kernel in desc[rng].kernels:
                for c in ttnn.corerange_to_cores(kernel.core_ranges):
                    if (c.x, c.y) in site:
                        use.setdefault((c.x, c.y), []).append(
                            f"{Path(str(kernel.kernel_source)).stem}:{'+'.join(p[0] + p[-1] if p[0] == 't' else p for p in processors(kernel))}"
                        )
            groups = {}
            for c in site:
                groups.setdefault(tuple(sorted(use.get(c, []))), []).append(c)
            key = (kind, tuple(sorted(groups)))
            if key in shown:
                continue
            shown.add(key)
            logger.info(
                f"HY4_SL1 {label} {name}: kernels on the root's site cores: "
                + "; ".join(f"{cs[0]}..{cs[-1]} ({len(cs)}): {list(ks) or 'none'}" for ks, cs in groups.items())
            )
        free = bank - tensors
        logger.info(
            f"HY4_SL1 {label}: over the whole step the root's site cores' own buffers end at most at {worst_site} B; "
            f"the tensors start at {free} B: {free - worst_site} B of every site core's L1 between them is touched by "
            f"no program of the step on those cores. The largest buffer set of any root core is {worst_any} B "
            f"({free - worst_any} B below the tensors): what a tensor over the whole grid could still take"
        )
    finally:
        model.close()
