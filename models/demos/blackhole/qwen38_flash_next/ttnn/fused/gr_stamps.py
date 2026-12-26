# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GR stage stamps (measurement only, ``QWEN38_GR_STAMPS=1``): the GR read's two programs and the GR write record
wall-clock marks per data-movement RISC (``gr_read/kernels/gr_stamps.h``) into one DRAM page per device; ``read``
returns the last instance's marks per program, core and RISC. Off, nothing is added to any program."""

from __future__ import annotations

import os

import torch

import ttnn

ENV = "QWEN38_GR_STAMPS"
CB = 40
PROGRAMS = ("read_a", "read_b", "write")
BLOCKS = ("attn", "mlp")
ROW_WORDS = 16
SLOTS = len(PROGRAMS) * len(BLOCKS) * 16 * 16 * 2
_TENSORS: dict[int, object] = {}
block = "attn"  # the GR module whose programs are being built (set by the read and write entry points)


def on() -> bool:
    return os.environ.get(ENV, "") == "1"


def tensor(mesh):
    key = id(mesh)
    if key not in _TENSORS:
        _TENSORS[key] = ttnn.from_torch(
            torch.zeros((1, 1, 1, SLOTS * ROW_WORDS), dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
    return _TENSORS[key]


def prog_id(program: str) -> int:
    return BLOCKS.index(block) * len(PROGRAMS) + PROGRAMS.index(program)


def instrument(mesh, program: str, kernels, cbs, cores: ttnn.CoreRangeSet):
    """``kernels`` with the stamp defines and ``cbs`` with the stamp CB on ``cores``; unchanged when off."""

    if not on():
        return list(kernels), list(cbs)
    from . import program as fp

    defines = [("GR_STAMPS", str(tensor(mesh).buffer_address())), ("GR_STAMP_PROG", str(prog_id(program)))]
    defines.append(("GR_STAMP_CB", str(CB)))
    out = []
    for k in kernels:
        k.defines = list(k.defines) + defines
        out.append(k)
    return out, list(cbs) + [fp.cb_descriptor(CB, ttnn.bfloat16, 64, 2, cores)]


def read(mesh, aiclk_mhz: float = 1350.0) -> list[dict]:
    """Per device: {(block, program): {(x, y, risc): [µs after the device's earliest mark]}} (risc 0 NCRISC, 1 BRISC)."""

    out = []
    stamps = tensor(mesh)
    devices = ttnn.to_torch(stamps, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    for device in devices:
        rows = (device.reshape(-1, ROW_WORDS).to(torch.int64) & 0xFFFFFFFF).tolist()
        firsts = [r[0] for r in rows if 0 < r[15] <= 15]
        t0 = min(firsts) if firsts else 0
        report = {}
        for page, r in enumerate(rows):
            n = r[15]
            if not 0 < n <= 15:
                continue
            risc, x, y, prog = page % 2, (page // 2) % 16, (page // 32) % 16, page // 512
            key = (BLOCKS[prog // len(PROGRAMS)], PROGRAMS[prog % len(PROGRAMS)])
            report.setdefault(key, {})[(x, y, risc)] = [((v - t0) & 0xFFFFFFFF) / aiclk_mhz for v in r[:n]]
        out.append(report)
    return out
