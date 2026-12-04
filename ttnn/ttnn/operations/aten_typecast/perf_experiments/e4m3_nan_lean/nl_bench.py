# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""e4m3_nan_lean bake-off: the op's own ProgramDescriptor with only the compute kernel swapped for this dir's copy
(kernels/nl_compute.cpp: the op's compute with E4m3 replaced by E4m3NL<>, variant by define E4M3_NL_IMPL).

Variant "base" leaves the op's kernels untouched (the honest baseline). The host side (work split, CBs, runtime args,
compute config, reader, writer) is the op's, unchanged, so a delta is the element's alone.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd
from ttnn.operations.aten_typecast.aten_typecast import HOLDER

KDIR = Path(__file__).parent / "kernels"
NL_COMPUTE = str(KDIR / "nl_compute.cpp")
ISO_COMPUTE = str(KDIR / "nl_iso_compute.cpp")

# name -> E4M3_NL_IMPL (None: the op's kernels untouched)
VARIANTS = {
    "base": None,
    "nl_base": 0,  # the op's E4m3 through this dir's compute copy (control: must equal base)
    "lenan5": 1,  # period 5, NaN via SFPSHFT2 + SFPLE + SFPOR (keeps the contract)
    "nonan": 2,  # period 4, no NaN tail (BREAKS the above-464 contract; the cost floor)
    "abl_sfpu": "ablate",  # diagnostic: the op with its SFPU element stubbed (unpack + pack only; wrong by design)
}
KEEPS_CONTRACT = {"base": True, "nl_base": True, "lenan5": True, "nonan": False, "abl_sfpu": False}


def descriptor(x: ttnn.Tensor, out: ttnn.Tensor, src: str, dst: str, variant: str) -> ttnn.ProgramDescriptor:
    impl = VARIANTS[variant]
    if impl == "ablate":
        old, op_pd.ABLATE = op_pd.ABLATE, "sfpu"
        try:
            return op_pd.create_program_descriptor(x, out, op_pd.select_recipe(src, dst))
        finally:
            op_pd.ABLATE = old
    desc = op_pd.create_program_descriptor(x, out, op_pd.select_recipe(src, dst))
    if impl is None:
        return desc
    kernels = list(desc.kernels)
    swapped = 0
    for i, k in enumerate(kernels):
        if Path(str(k.kernel_source)).name == "aten_typecast_compute.cpp":
            k.kernel_source = NL_COMPUTE
            existing = list(k.defines) if k.defines else []
            k.defines = existing + [("E4M3_NL_IMPL", str(impl))]
            kernels[i] = k
            swapped += 1
    assert swapped == 1
    desc.kernels = kernels
    return desc


def prefilled_output(shape, dst: str, device, memory_config=None) -> ttnn.Tensor:
    """The output, prefilled with a sentinel no expected value equals (a page left unwritten cannot pass)."""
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


# ------------------------------------------------------------------------------------------- isolated SFPU bench
def _single_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def sharded_tile_config():
    return ttnn.create_sharded_memory_config(
        shape=(32, 32),
        core_grid=_single_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def run_iso(device, x_dev: ttnn.Tensor, variant: str, reps: int) -> ttnn.Tensor:
    """One core, one tile: copy into DEST, the element `reps` times, pack (same compute config as the op)."""
    impl = VARIANTS[variant]
    impl = 0 if impl is None else impl
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, sharded_tile_config()
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    if x_dev.dtype in (ttnn.float32, ttnn.int32):
        modes = [ttnn.UnpackToDestMode.Default] * op_pd.NUM_CIRCULAR_BUFFERS
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    k = ttnn.KernelDescriptor(
        kernel_source=ISO_COMPUTE,
        core_ranges=_single_core(),
        compile_time_args=[],
        defines=[("E4M3_NL_IMPL", str(impl))],
        runtime_args=[(ttnn.CoreCoord(0, 0), [reps])],
        config=cfg,
    )
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, x_dev), ttnn.cb_descriptor_from_sharded_tensor(16, out)]
    return ttnn.generic_op([x_dev, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
