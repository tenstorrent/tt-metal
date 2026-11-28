# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""r5_checkerboard_rule: the ROW_MAJOR -> TILE program (R5 row_major_to_tile, R6 packer_tilize) with
the NoC assignment and the L1 row-read pacing as knobs.

The plan (regime, core split, blocks, CBs) is the op's own compute_plan, untouched. Only these change:

    cb      on | off | l1r<N> | rule: reader NoC1 / writer NoC0 on odd (x + y) cores (on), never (off),
            unless the source is L1 and a row segment is shorter than N bytes (l1r<N>), or per the
            checker_rule hook (rule).
    c       grid bytes per cycle of the L1 pacing (the op: 780); 0 = unpaced.
    mode    grid | noc: the gap is ceil(row_bytes * cores / c) with cores = every working core (grid,
            the op) or only the cores whose reader shares this core's NoC (noc; per kernel group).
    b       burst: reads the pacer lets through unpaced (the op: 32, one tile-row).

    u       c<N>u<M>: checkerboarded cores read rows of at most M bytes unpaced (the candidate rule).

Variant names: "cb{on|off|l1r<N>|rule}-c{N}[u{M}]-{grid|noc}-b{N}", e.g. "cbon-c780-grid-b32" (== the op),
"cbon-c780u512-grid-b32" (the recommended rule).
The kernels are kernels/ here: the op's R5/R6 kernels with the burst made a compile-time arg.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import ttnn
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as pd

KERNEL_DIR = Path(__file__).parent / "kernels"


@dataclass(frozen=True)
class Cfg:
    cb: str = "on"
    c: int = 780
    mode: str = "grid"
    burst: int = 32
    zones: bool = False
    # c<N>u<M>: a checkerboarded core's row reads go unpaced when a row segment is at most M bytes.
    unpaced_max_row: int = 0
    # Which cores swap NoCs: xy = odd (x + y) (the op), x = odd x, k2 = odd (k // 2) for k the core's
    # row-major index on the grid (pairs of consecutive cores alternate), h = x for a DRAM output
    # with H < 32, else xy.
    parity: str = "xy"

    @staticmethod
    def parse(name):
        m = re.fullmatch(r"cb(on|off|rule|l1r\d+)-c(\d+)(?:u(\d+))?-(grid|noc)-b(\d+)(-z)?(?:-p(xy|x|k2|h))?", name)
        if not m:
            raise ValueError(f"bad variant {name!r}")
        return Cfg(
            m.group(1),
            int(m.group(2)),
            m.group(4),
            int(m.group(5)),
            m.group(6) is not None,
            int(m.group(3)) if m.group(3) else 0,
            m.group(7) or "xy",
        )


def checker_rule(plan, input_tensor):
    """Candidate rule hook (cb=rule); replaced by the test when a rule is under study."""
    return True


def _row_bytes(plan):
    g = plan.geometry
    return min(g.width * pd.DATUM_BYTES, plan.block_cols_tiles * pd.TILE_ROW_BYTES)


def _parity(kind, xy, grid, geometry=None, dram_out=False):
    x, y = xy
    if kind == "h":
        # Candidate: column parity for a DRAM output of short images (H < 32: write-bound, a whole tile
        # written per few live rows), the (x + y) checkerboard otherwise.
        kind = "x" if dram_out and geometry.height < pd.TILE_HW else "xy"
    if kind == "x":
        return x % 2
    if kind == "k2":
        return ((y * grid[0] + x) // 2) % 2
    return (x + y) % 2


def build_descriptor(plan, input_tensor, output_tensor, cfg: Cfg):
    """(descriptor, readers, writers) of one ROW_MAJOR -> TILE call."""
    assert plan.regime in pd._TO_TILE_REGIMES, plan.regime
    g = plan.geometry
    all_cores = plan.all_cores
    geometry_ct_args = [
        g.tensor_cols_tiles,
        g.image_rows_tiles,
        g.height,
        g.width,
        plan.block_rows_tiles,
        plan.block_cols_tiles,
        plan.tile_row_stage_rows,
    ]
    bfp8_out = plan.regime == pd.PACKER_TILIZE
    stage_format = ttnn.bfloat16 if bfp8_out else ttnn.uint16
    out_format = output_tensor.dtype if bfp8_out else ttnn.uint16
    cbs = [
        pd._cb(pd.CB_ROW_STAGE, plan.cb_bytes[pd.CB_ROW_STAGE], pd.TILE_BYTES, all_cores, stage_format),
        pd._cb(pd.CB_TILE_BLOCK, plan.cb_bytes[pd.CB_TILE_BLOCK], plan.out_tile_bytes, all_cores, out_format),
    ]
    l1_source = input_tensor.memory_config().buffer_type == ttnn.BufferType.L1
    dram_out = output_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM
    in_args = ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    out_args = ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    defines = [("G6_STAGE_ZONES", "1")] if cfg.zones else []

    if cfg.cb == "on":
        checker = True
    elif cfg.cb == "off":
        checker = False
    elif cfg.cb.startswith("l1r"):
        # Candidate rule: checkerboard unless the source is L1 and a row segment is shorter than N bytes.
        checker = not (l1_source and _row_bytes(plan) < int(cfg.cb[3:]))
    else:
        checker = bool(checker_rule(plan, input_tensor))

    def gap_for(cores):
        if not l1_source or cfg.c == 0:
            return 0
        if checker and _row_bytes(plan) <= cfg.unpaced_max_row:
            return 0
        return pd._div_up(_row_bytes(plan) * cores, cfg.c)

    # (core ranges, rt args, reader cfg, writer cfg, cores sharing the reader's NoC)
    if checker:
        groups = []
        for parity, reader_noc, writer_noc in (
            (0, ttnn.NOC.NOC_0, ttnn.NOC.NOC_1),
            (1, ttnn.NOC.NOC_1, ttnn.NOC.NOC_0),
        ):
            group = [
                (xy, args)
                for xy, args in plan.core_args
                if _parity(cfg.parity, xy, plan.grid, plan.geometry, dram_out) == parity
            ]
            if not group:
                continue
            rt = ttnn.RuntimeArgs()
            for (x, y), args in group:
                rt[x][y] = list(args)
            ranges = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for (x, y), _ in group]
            )
            groups.append(
                (
                    ranges,
                    rt,
                    ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_1, reader_noc),
                    ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_0, writer_noc),
                    len(group),
                )
            )
    else:
        rt = ttnn.RuntimeArgs()
        for (x, y), args in plan.core_args:
            rt[x][y] = list(args)
        groups = [(all_cores, rt, ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor(), plan.num_cores)]

    readers, writers = [], []
    gaps = []
    for ranges, rt, reader_cfg, writer_cfg, noc_cores in groups:
        gap = gap_for(plan.num_cores if cfg.mode == "grid" else noc_cores)
        gaps.append(gap)
        reader_ct = geometry_ct_args + [pd.CB_ROW_STAGE, int(bfp8_out), gap, cfg.burst] + in_args
        writer_ct = geometry_ct_args + [pd.CB_TILE_BLOCK] + out_args
        readers.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_to_layout_row_reader.cpp"),
                core_ranges=ranges,
                compile_time_args=reader_ct,
                runtime_args=rt,
                common_runtime_args=[input_tensor.buffer_address()],
                defines=defines,
                config=reader_cfg,
            )
        )
        writers.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_to_layout_tile_writer.cpp"),
                core_ranges=ranges,
                compile_time_args=writer_ct,
                runtime_args=rt,
                common_runtime_args=[output_tensor.buffer_address()],
                defines=defines,
                config=writer_cfg,
            )
        )
    core_rt = ttnn.RuntimeArgs()
    for (x, y), args in plan.core_args:
        core_rt[x][y] = list(args)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_to_layout_tilize_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=geometry_ct_args + [pd.CB_ROW_STAGE, pd.CB_TILE_BLOCK],
        runtime_args=core_rt,
        defines=defines,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=False,
            dst_full_sync_en=False,
            math_approx_mode=False,
        ),
    )
    kernels = readers + writers + [compute]
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    info = {
        "checker": checker,
        "gaps": gaps,
        "burst": cfg.burst,
        "row_bytes": _row_bytes(plan),
        "parity": cfg.parity,
        "groups": [g[4] for g in groups],
    }
    return desc, readers, writers, kernels, info


class VariantProgram:
    def __init__(self, plan, input_tensor, output_tensor, cfg):
        self.desc, self.readers, self.writers, self.kernels, self.info = build_descriptor(
            plan, input_tensor, output_tensor, cfg
        )

    def descriptor_for(self, input_tensor, output_tensor):
        for r in self.readers:
            r.common_runtime_args = [input_tensor.buffer_address()]
        for w in self.writers:
            w.common_runtime_args = [output_tensor.buffer_address()]
        self.desc.kernels = self.kernels
        return self.desc
