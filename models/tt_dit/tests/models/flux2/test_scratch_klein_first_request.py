# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: the first request at a new image size against its repeat, for FLUX.2 klein 4B.

The pipeline warms up at 1024x1024 only, untraced. Each case then runs twice, eager, 4 steps, and
the test prints per run the wall time, the program-cache entries it added and the kernel binaries
it compiled. Run with an empty TT_METAL_CACHE so the kernels can be counted. Works on main, whose
pipeline accepts only its resolutions and warms all of them at construction. There it is built with
1024x1024 as its only resolution, and the new sizes are added to its resolutions afterwards, so
they are not warmed.
"""

import time
from pathlib import Path

import os

import pytest

import ttnn

from ....pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from .device_params import line_params_flux2_klein

# (label, width, height, edit)
CASES = [
    ("1184x1024", 1184, 1024, False),
    ("1536x1536", 1536, 1536, False),
    ("1024x2048", 1024, 2048, False),
    ("768x768 edit", 768, 768, True),
    ("1024x512 edit", 1024, 512, True),
]


def _kernels(root: Path) -> int:
    return sum(1 for _ in root.glob("*/kernels/*/*"))


@pytest.mark.timeout(7000)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [[(2, 4), line_params_flux2_klein], [(2, 2), line_params_flux2_klein], [(4, 8), line_params_flux2_klein]],
    ids=["2x4", "2x2", "4x8"],
    indirect=["mesh_device", "device_params"],
)
def test_klein_first_request(*, mesh_device: ttnn.MeshDevice, model_location_generator) -> None:
    from PIL import Image

    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    checkpoint = model_location_generator("black-forest-labs/FLUX.2-klein-4B")
    is_main = not hasattr(Flux2Pipeline, "max_pixels")
    if is_main:
        pipeline = Flux2Pipeline.create_pipeline(
            mesh_device=mesh_device, checkpoint_name=checkpoint, resolutions=[(1024, 1024)], trace_warmup=False
        )
        pipeline._resolutions = (*pipeline._resolutions, *((w, h) for _, w, h, _ in CASES))
    else:
        pipeline = Flux2Pipeline.create_pipeline(
            mesh_device=mesh_device, checkpoint_name=checkpoint, trace_warmup=False
        )

    reference = Image.effect_noise((1536, 1152), 64).convert("RGB")
    lines = [f"{'main' if is_main else 'stack'}, warm-up entries {mesh_device.num_program_cache_entries()}"]
    print(lines[0], flush=True)
    for label, w, h, edit in CASES:
        for run in ("first", "repeat"):
            entries, kernels = mesh_device.num_program_cache_entries(), _kernels(kernel_root)
            t0 = time.perf_counter()
            try:
                pipeline(
                    prompts=["a lighthouse on a cliff, golden hour"],
                    images=[reference] if edit else None,
                    num_inference_steps=4,
                    seed=0,
                    width=w,
                    height=h,
                    traced=False,
                )
                ttnn.synchronize_device(mesh_device)
            except Exception as e:  # noqa: BLE001 - record and go on with the next case
                line = f"KLEIN {label} {run}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:200]}"
                lines.append(line)
                print(line, flush=True)
                break
            line = (
                f"KLEIN {label} {run}: {time.perf_counter() - t0:.2f} s, "
                f"{mesh_device.num_program_cache_entries() - entries} entries, "
                f"{_kernels(kernel_root) - kernels} kernels"
            )
            lines.append(line)
            print(line, flush=True)
    print("\n".join(lines))
