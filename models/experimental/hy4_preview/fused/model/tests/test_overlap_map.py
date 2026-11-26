# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which kernel of which program is loaded on which core of a chip through a decode pass, and what two programs
that ran at the same time on one chip would need of each core (the study of two row groups staggered by half a
layer: goal50/overlap NOTES).

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>          (mock only: nothing runs)

For one shared-indexer MoE layer (HY4_OV_LAYER, default 2) and one full-indexer MoE layer (the last), on three chips
(the root, another head, a chip that is no head):
  GRID      per program a 12 x 10 picture of the chip, one letter a core for the set of kernels it carries (the
            legend names the kernels and their processors);
  CORES     per program: cores that carry a kernel, cores with a compute kernel, cores that read DRAM by the kernels'
            names (the list READERS below), the largest set of program buffers on a core;
  PAIR      for every pair of programs that a staggered pass would have on the chip at once (P1 | MLP, P2 | MLP): the
            cores both use, the cores only one uses, the free cores, and on the cores both use the sum of the two
            buffer sets against what is free below the tensors;
  RING      each program's kernel binaries on its largest core (the JIT cache's ELF sizes) and the sum of the
            layer's programs against the kernel config ring.
Lines start with HY4_OV.
"""

import os
import time
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import DEFAULT_RING, ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests.test_launch_ring import Cache, processors, ring_extra
from models.experimental.hy4_preview.fused.model.tests.test_site_l1 import cb_ends

LAYER = int(os.environ.get("HY4_OV_LAYER", "2"))
# kernels whose data-movement side reads weights or rows from DRAM (by source name)
READERS = (
    "stream_reader",  # fused/moe: gate | up, down, router streams
    "proj_reader",  # fused/projections: a unit's weight stream
    "sm_reader",  # fused/sparse_mla: the rows by id
    "sm_attn_io",
    "ihc_site",  # fused/ihc_site: fn pages (a fetching site)
    "site_fetch",
    "attn_append",
    "attn_key",
    "attn_idx",
    "scan",
)


def short(kernel):
    return Path(str(kernel.kernel_source)).stem + ":" + "+".join(
        {"brisc": "B", "ncrisc": "N", "trisc0": "T", "trisc1": "", "trisc2": ""}[p] for p in processors(kernel)
    )


def chip_program(desc, coord):
    mc = ttnn.MeshCoordinate(*coord)
    return desc[ttnn.MeshCoordinateRange(mc, mc)]


def per_core(prog):
    out = {}
    for kernel in prog.kernels:
        for c in ttnn.corerange_to_cores(kernel.core_ranges):
            out.setdefault((c.x, c.y), []).append(short(kernel))
    return {c: tuple(sorted(v)) for c, v in out.items()}


def picture(cores, grid=(12, 10)):
    """(rows of letters, legend) of {core: kernel set}."""
    letters, rows = {}, []
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    for y in range(grid[1]):
        row = ""
        for x in range(grid[0]):
            ks = cores.get((x, y))
            if ks is None:
                row += "."
                continue
            if ks not in letters:
                letters[ks] = alphabet[len(letters) % len(alphabet)]
            row += letters[ks]
        rows.append(row)
    return rows, {v: k for k, v in letters.items()}


@pytest.mark.timeout(0)
def test_overlap_map(monkeypatch):
    assert is_mock(), "mock only: HY4_MOCK=1"
    extra = ring_extra(monkeypatch)
    cache = Cache()
    captured = {}
    real = ttnn.experimental.prepare_generic_op
    state = {"names": None}

    def wrapped(io, desc):
        t0 = time.time_ns() - 2_000_000
        out = real(io, desc)
        if state["names"] is None:
            return out
        name = state["names"].pop(0)
        kernels = []
        rows, cols = tuple(model.mesh.shape)
        for coord in [(r, c) for r in range(rows) for c in range(cols)]:
            try:
                kernels += list(chip_program(desc, coord).kernels)
            except Exception:
                continue
        cache.attribute(kernels, t0)
        captured[name] = desc
        return out

    model = DM.DecodeModel.open(layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT)
    try:
        monkeypatch.setattr(ttnn.experimental, "prepare_generic_op", wrapped)
        st = model.st
        view = ttnn.get_memory_view(model.mesh, ttnn.BufferType.L1)
        bank, tensors = view.total_bytes_per_bank, view.total_bytes_allocated_per_bank
        model.programs = st.step_programs(first_post=True, last_post=False)
        state["names"] = ["IN"] + [name for name, _, _ in model.programs] + ["HEAD"]
        model._inputs([1] * ROWS, [0] * ROWS)
        model._launch()
        topo = st.topo
        root = topo.root
        head = next(c for c in topo.chips if topo.is_head(c) and c != root)
        plain = next(c for c in topo.chips if not topo.is_head(c) and c[0] == head[0])
        full = next(s.key for s in reversed(st.layers) if s.full and not s.mlp.dense)
        label = f"overlap map [{TD.LAYERS} layers, experts {TD.SPLIT}{f', ring + {extra} B' if extra else ''}]"
        free = bank - tensors
        logger.info(
            f"HY4_OV {label}: a core's allocatable L1 {bank} B, tensors {tensors} B (the arena {st.arena_bytes} B in "
            f"them): {free} B for program buffers; the kernel config ring {DEFAULT_RING + extra} B; the root {root}, "
            f"a head {head}, a chip that is no head {plain}; MoE hub {st.hub}, MLP reduce cores {st.mlp_reduce}"
        )
        for layer in (LAYER, full):
            names = [n for n in captured if n.endswith(f"[{layer}]")]
            for coord, what in ((root, "root"), (head, "head"), (plain, "chip")):
                progs = {n.split("[")[0]: chip_program(captured[n], coord) for n in names}
                cores = {k: per_core(p) for k, p in progs.items()}
                ends = {k: cb_ends(p) for k, p in progs.items()}
                for k, p in progs.items():
                    rows, legend = picture(cores[k])
                    compute = [c for c, ks in cores[k].items() if any(":T" in s for s in ks)]
                    readers = [c for c, ks in cores[k].items() if any(s.split(":")[0].startswith(READERS) for s in ks)]
                    worst = max(ends[k], key=ends[k].get) if ends[k] else None
                    text = 0
                    text_core = None
                    for kernel in p.kernels:
                        pass
                    sizes = {}
                    for kernel in p.kernels:
                        b = cache.bytes(kernel)
                        for c in ttnn.corerange_to_cores(kernel.core_ranges):
                            sizes[(c.x, c.y)] = sizes.get((c.x, c.y), 0) + b
                    text_core = max(sizes, key=sizes.get)
                    logger.info(
                        f"HY4_OV {label} GRID layer {layer} {what} {k}: " + " / ".join(rows) + " | "
                        + "; ".join(f"{a} = {', '.join(ks)}" for a, ks in legend.items())
                    )
                    logger.info(
                        f"HY4_OV {label} CORES layer {layer} {what} {k}: {len(cores[k])} cores carry a kernel, "
                        f"{len(compute)} a compute kernel, {len(readers)} a DRAM-reading kernel; {len(p.kernels)} "
                        f"kernels, {len(p.cbs)} buffers; the largest buffer set {ends[k].get(worst, 0)} B on {worst}; "
                        f"the largest binaries {sizes[text_core]} B on {text_core}; binaries by kernel set: "
                        + ", ".join(
                            f"{a} {sizes[next(c for c, ks in cores[k].items() if ks == kset)]}"
                            for a, kset in legend.items()
                        )
                    )
                    progs[k] = (p, sizes)
                for a_name in [n for n in progs if n != "mlp"]:
                    if "mlp" not in progs:
                        continue
                    ca, cm = cores[a_name], cores["mlp"]
                    both = sorted(set(ca) & set(cm))
                    only_a, only_m = sorted(set(ca) - set(cm)), sorted(set(cm) - set(ca))
                    nobody = 120 - len(set(ca) | set(cm))
                    need = {c: ends[a_name].get(c, 0) + ends["mlp"].get(c, 0) for c in both}
                    over = {c: v for c, v in need.items() if v > free}
                    worst = max(need, key=need.get) if need else None
                    text = {c: progs[a_name][1].get(c, 0) + progs["mlp"][1].get(c, 0) for c in both}
                    tworst = max(text, key=text.get) if text else None
                    rows, _ = picture(
                        {
                            **{c: ("a",) for c in only_a},
                            **{c: ("m",) for c in only_m},
                            **{c: ("b",) for c in both},
                        }
                    )
                    marks = {"A": None, "B": None, "C": None}
                    order = []
                    for c in sorted(set(ca) | set(cm), key=lambda c: (c[1], c[0])):
                        kind = "both" if c in both else (a_name if c in only_a else "mlp")
                        if kind not in order:
                            order.append(kind)
                    logger.info(
                        f"HY4_OV {label} PAIR layer {layer} {what} {a_name} | mlp: {len(both)} cores carry kernels of "
                        f"both, {len(only_a)} only {a_name}'s, {len(only_m)} only the MLP program's, {nobody} neither; "
                        f"picture ({' / '.join(rows)}; letters in order of appearance: {order}); on the cores of both "
                        f"the two buffer sets together are at most {need.get(worst, 0)} B (core {worst}; {free} B are "
                        f"free below the tensors; over on {len(over)} cores) and the two programs' binaries at most "
                        f"{text.get(tworst, 0)} B (core {tworst}; ring {DEFAULT_RING + extra} B)"
                    )
                if what == "root":
                    total = sum(max(s.values()) for _, s in progs.values())
                    logger.info(
                        f"HY4_OV {label} RING layer {layer}: the layer's programs' largest binaries together {total} B "
                        f"({', '.join(f'{k} {max(s.values())}' for k, (_, s) in progs.items())}); ring "
                        f"{DEFAULT_RING + extra} B"
                    )
    finally:
        model.close()
