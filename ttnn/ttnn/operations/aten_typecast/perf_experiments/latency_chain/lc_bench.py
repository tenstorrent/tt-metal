# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""latency_chain bake-off: the op's own ProgramDescriptor with the three kernels swapped for this dir's copies
(kernels/lc_*.cpp) and the levers selected by defines.

Variant "base" leaves the op's kernels untouched (the honest baseline); every other variant points the reader, writer
and compute at kernels/lc_*.cpp (all switches off = the op's kernels) and sets its levers' defines. The host side
(work split, CBs, runtime args, compute config) is the op's, unchanged, so the delta is the kernels' alone.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd
from ttnn.operations.aten_typecast.aten_typecast import HOLDER

KDIR = Path(__file__).parent / "kernels"
LC_KERNELS = {
    "aten_typecast_reader.cpp": str(KDIR / "lc_reader.cpp"),
    "aten_typecast_writer.cpp": str(KDIR / "lc_writer.cpp"),
    "aten_typecast_compute.cpp": str(KDIR / "lc_compute.cpp"),
}

# name -> defines (None: the op's kernels untouched)
VARIANTS = {
    "base": None,
    "lc_off": {},
    "c_noreconf": {"LC_C_NORECONF": 1},
    "c_nowait": {"LC_C_NOWAIT": 1},
    "c_early": {"LC_C_EARLY": 1},  # graduation form: zones compute_init -> compute_wait_first -> compute_convert
    "c_early_nz": {"LC_C_EARLY": 2},  # same code, no init / wait zones, no hoisted wait (marker-free floor)
    "c_early_nest": {"LC_C_EARLY": 3},  # compute_wait_first nested in compute_convert (one marker after the wait)
    "c_early_cw": {"LC_C_EARLY": 4},  # =1's zones, caller-owned per-block waits (no redundant block-0 wait)
    "w_noflush": {"LC_W_NOFLUSH_LAST": 1},
    "w_lean": {"LC_W_LEAN": 1},
    "w_both": {"LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 1},
    "w_both2": {"LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 2},
    "r_lean": {"LC_R_LEAN": 1},
    "r_lean2": {"LC_R_LEAN": 2},
    # profiler-marker cost probes (diagnostic): 4 empty zones = 8 markers on one RISC's critical path
    "mk_u": {"LC_MK_U": 4},
    "mk_r": {"LC_MK_R": 4},
    "mk_w": {"LC_MK_W": 4},
    "all": {"LC_C_EARLY": 1, "LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 1, "LC_R_LEAN": 1},
    "all_cw": {"LC_C_EARLY": 4, "LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 1, "LC_R_LEAN": 1},
    "all_cw_r2": {"LC_C_EARLY": 4, "LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 1, "LC_R_LEAN": 2},
    # the recommendation: op zone layout kept (c_early=1), writer noflush + precomputed first page, reader lean2
    "rec": {"LC_C_EARLY": 1, "LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 2, "LC_R_LEAN": 2},
    "best": {"LC_C_EARLY": 4, "LC_W_NOFLUSH_LAST": 1, "LC_W_LEAN": 2, "LC_R_LEAN": 2},
}


def descriptor(x: ttnn.Tensor, out: ttnn.Tensor, src: str, dst: str, variant: str) -> ttnn.ProgramDescriptor:
    desc = op_pd.create_program_descriptor(x, out, op_pd.select_recipe(src, dst))
    defines = VARIANTS[variant]
    if defines is None:
        return desc
    kernels = list(desc.kernels)
    for i, k in enumerate(kernels):
        name = Path(str(k.kernel_source)).name
        assert name in LC_KERNELS, f"unexpected kernel {name}"
        k.kernel_source = LC_KERNELS[name]
        existing = list(k.defines) if k.defines else []
        k.defines = existing + [(n, str(v)) for n, v in defines.items()]
        kernels[i] = k
    desc.kernels = kernels
    return desc


def prefilled_output(shape, dst: str, device, memory_config=None) -> ttnn.Tensor:
    """The output tensor, prefilled with a sentinel no expected value equals, so a page a variant fails to write (or
    writes late) shows up as a mismatch instead of reading back a previous launch's data at a re-used address."""
    import torch  # local: no module-level torch import under ttnn/

    holder = HOLDER[dst]
    if holder == ttnn.int32:
        fill = torch.full(tuple(shape), -1234567, dtype=torch.int32)
    else:
        fill = torch.full(tuple(shape), -3.0e38, dtype=torch.float32 if holder == ttnn.float32 else torch.bfloat16)
    return ttnn.from_torch(
        fill,
        dtype=holder,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )


def run(tx: ttnn.Tensor, out: ttnn.Tensor, src: str, dst: str, variant: str) -> ttnn.Tensor:
    return ttnn.generic_op([tx, out], descriptor(tx, out, src, dst, variant))
