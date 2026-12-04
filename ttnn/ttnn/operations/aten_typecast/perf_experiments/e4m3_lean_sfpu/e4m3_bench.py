# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""e4m3_lean_sfpu bake-off harness: run aten_typecast's float8 recipes with a chosen E4m3V variant, and an isolated
single-tile MATH-thread SFPU bench.

Variant swap (no op file touched): the op's program descriptor reads its module globals KERNEL_DIR and
_recipe_named_ct_args at call time, so `use_variant(v)` points KERNEL_DIR at op_kernels/ (frozen copies of the op's
reader / writer / page walk + a compute kernel identical to the op's except that the float8 recipes run
e4m3_lean::E4m3V<variant>) and appends the named CT arg "e4m3_variant". Variant "op" runs the real op unpatched.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import ttnn

HERE = Path(__file__).resolve().parent
OP_KERNELS = HERE / "op_kernels"
ZONE_KERNEL = HERE / "kernels" / "zone_compute.cpp"

# name -> variant id in e4m3_variants.hpp ("op" = the real, unpatched op)
VARIANTS = {
    "base": 0,
    "magic": 1,
    "magic_nonan": 2,
    "raw1": 3,
    "raw2": 4,
    "raw2_nonan": 5,
    "mad2": 6,
    "mad2_nonan": 7,
    "sgn2": 8,
    "sgn2_nonan": 9,
    "sgn2_tile": 10,
    "sgn2_nonan_tile": 11,
    "mad2_tile": 12,
    "sgn2_nonan_and3_tile": 13,
    "sfpi2_tile": 14,
}
F8 = "float8_e4m3fn"
F8_MAX_INPUT = 464.0
HOLDER = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32}


class _TorchDtypes(dict):
    """torch dtypes by name, resolved on first use (no module-level torch import under ttnn/)."""

    def __missing__(self, name):
        import torch

        return getattr(torch, name)


TORCH = _TorchDtypes()


def selected_variants(default):
    sel = os.environ.get("E4M3_VARIANTS")
    return tuple(sel.split(",")) if sel else tuple(default)


@contextmanager
def use_variant(v):
    if v == "op":
        yield
        return
    import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd

    old_dir, old_args = pd.KERNEL_DIR, pd._recipe_named_ct_args
    pd.KERNEL_DIR = OP_KERNELS
    pd._recipe_named_ct_args = lambda: old_args() + [("e4m3_variant", VARIANTS[v])]
    try:
        yield
    finally:
        pd.KERNEL_DIR, pd._recipe_named_ct_args = old_dir, old_args


def to_device(x: torch.Tensor, src: str, device):
    return ttnn.from_torch(
        x.to(TORCH[src]),
        dtype=HOLDER[src],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def run_f8(x_dev, src: str, v: str):
    from ttnn.operations.aten_typecast import aten_typecast

    with use_variant(v):
        return aten_typecast(x_dev, src=src, dst=F8)


def convert(x: torch.Tensor, src: str, device, v: str) -> torch.Tensor:
    """x (torch, src's dtype) -> the op's float8 output as float32 values (read back from the bfloat16 holder)."""
    import torch  # local: no module-level torch import under ttnn/

    out = run_f8(to_device(x, src, device), src, v)
    return ttnn.to_torch(out).reshape(x.shape).to(torch.float32)


def reference(x: torch.Tensor) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    return x.to(torch.float8_e4m3fn).to(torch.float32)


def check(x: torch.Tensor, actual: torch.Tensor) -> dict:
    """Exact on finite |x| <= 464 (values: -0.0 == +0.0); a summary of what comes back outside it."""
    import torch  # local: no module-level torch import under ttnn/

    xf = x.to(torch.float64)
    inside = torch.isfinite(xf) & (xf.abs() <= F8_MAX_INPUT)
    exp = reference(x)
    a_in, e_in = actual[inside], exp[inside]
    bad = ~(a_in == e_in)
    out = {"n_inside": int(inside.sum()), "n_bad": int(bad.sum()), "bad_examples": []}
    if out["n_bad"]:
        xs = x[inside][bad][:8]
        for xv, av, ev in zip(xs.tolist(), a_in[bad][:8].tolist(), e_in[bad][:8].tolist()):
            xb = torch.tensor([xv], dtype=torch.float32).view(torch.int32).item() & 0xFFFFFFFF
            out["bad_examples"].append(f"x={xv!r} (0x{xb:08x}) got {av!r} torch {ev!r}")
    outside = ~inside
    if bool(outside.any()):
        ao = actual[outside]
        out["outside"] = {
            "n": int(outside.sum()),
            "nan": int(torch.isnan(ao).sum()),
            "inf": int(torch.isinf(ao).sum()),
            "finite": int(torch.isfinite(ao).sum()),
        }
    return out


# ---- isolated single-tile SFPU bench (MATH-thread zone) ------------------------------------------------------------
ZONE_NAME = "E4M3_SFPU"


def _one_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def _sharded_cfg():
    return ttnn.create_sharded_memory_config(
        shape=(32, 32),
        core_grid=_one_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def zone_input(device, x32: torch.Tensor):
    import torch  # local: no module-level torch import under ttnn/

    return ttnn.from_torch(
        x32.to(torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_sharded_cfg()
    )


def run_zone(x_dev, v: str | None, reps: int):
    """v=None: empty reps loop (no SFPU)."""
    device = x_dev.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, device, _sharded_cfg())
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    k = ttnn.KernelDescriptor(
        kernel_source=str(ZONE_KERNEL),
        core_ranges=_one_core(),
        compile_time_args=[VARIANTS[v] if v else 0, 1 if v else 0],
        runtime_args=[(ttnn.CoreCoord(0, 0), [reps])],
        config=cfg,
    )
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, x_dev), ttnn.cb_descriptor_from_sharded_tensor(16, out)]
    return ttnn.generic_op([x_dev, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
