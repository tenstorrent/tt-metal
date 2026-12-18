# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare cached, already tiled row-major DMA with the checked two-step loader."""

import os
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..fabric import Fabric
from ..generator import VARIANT
from ..roofline import VISITS
from .probe import check
from .weights import load


def run(mesh):
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    fabric = Fabric(mesh, 16)
    for visit in (0, 18, 47):
        for scaled in (True, False):
            expected = None
            for direct in (False, True):
                print("testing", visit, "scaled", scaled, "direct", direct, flush=True)
                start = perf_counter()
                w = load(mesh, ckpt, VISITS[visit], scaled=scaled, direct=direct)
                ttnn.synchronize_device(mesh)
                print("upload_s", visit, scaled, direct, perf_counter() - start, flush=True)
                variant = (*VARIANT, "INK_MOE_OUTER") if scaled else VARIANT
                values = check(fabric, w, golden, visit, variant)
                if expected is not None:
                    for a, b in zip(values, expected):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                    print("exact layer", visit, scaled, flush=True)
                else:
                    expected = values
                del w


if __name__ == "__main__":
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=64 << 20
    )
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
