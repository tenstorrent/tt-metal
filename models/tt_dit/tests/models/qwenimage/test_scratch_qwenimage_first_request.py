# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: Qwen-Image-Edit-2511 through the shipped pipeline, warmed up as create_pipeline does, then
asked for sizes it didn't warm: input images of other aspect ratios, and output sizes off its list.
Each case runs twice, and the test prints per run the wall time, the program-cache entries and kernel
binaries it added, and the DRAM per chip before and after. Run with an empty TT_METAL_CACHE so the
kernels can be counted. The images go to QWEN_SCRATCH_OUT (default the working directory)."""

import os
import time
from pathlib import Path

import pytest
from PIL import Image

import ttnn
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline

from .device_params import EDIT_MESH_DEVICE_PARAMS

DOG_IMAGE_PATH = Path(__file__).resolve().parents[4] / "demos" / "multimodal" / "gemma3" / "dog.jpg"

# (name, input image sizes, output size or None for the default). The first is a warmed size.
CASES = [
    ("1024² in, default out (warmed)", [(1024, 1024)], None),
    ("5:4 in, default out", [(1250, 1000)], None),
    ("21:9 in, default out", [(2100, 900)], None),
    ("2:3 in, 1184x864 out", [(800, 1200)], (1184, 864)),
    ("4:3 and 9:16 in, 896x1152 out", [(1200, 900), (720, 1280)], (896, 1152)),
    ("three inputs, 1:1 5:4 3:7, default out", [(1000, 1000), (1250, 1000), (600, 1400)], None),
]


def _kernels(root: Path) -> int:
    return sum(1 for _ in root.glob("*/kernels/*/*"))


def _dram_mb(device: ttnn.MeshDevice) -> float:
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks / 1e6


@pytest.mark.timeout(10000)
@pytest.mark.parametrize(("mesh_device", "device_params"), EDIT_MESH_DEVICE_PARAMS, indirect=True)
def test_qwenimage_first_request(*, mesh_device: ttnn.MeshDevice) -> None:
    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    steps = int(os.environ.get("QWEN_SCRATCH_STEPS", "4"))
    out_dir = Path(os.environ.get("QWEN_SCRATCH_OUT", "."))

    t0 = time.perf_counter()
    pipe = QwenImagePipeline.create_pipeline(mesh_device=mesh_device, checkpoint_name="Qwen/Qwen-Image-Edit-2511")
    devices = pipe._devices

    def entries() -> int:
        return sum(d.num_program_cache_entries() for d in devices)

    print(
        f"QWEN loaded and warmed in {time.perf_counter() - t0:.0f} s, entries {entries()}, "
        f"kernels {_kernels(kernel_root)}, DRAM/chip {_dram_mb(devices[0]):.0f} MB",
        flush=True,
    )
    dog = Image.open(DOG_IMAGE_PATH).convert("RGB")
    for i, (name, input_sizes, output) in enumerate(CASES):
        images = [dog.resize(size) for size in input_sizes]
        size = {"width": output[0], "height": output[1]} if output else {}
        for run in ("first", "repeat"):
            e0, k0, d0 = entries(), _kernels(kernel_root), _dram_mb(devices[0])
            t = time.perf_counter()
            (edited,) = pipe(
                prompts=["Make the dog wear a red knitted scarf."],
                num_inference_steps=steps,
                seed=0,
                image=images,
                **size,
            )
            for d in devices:
                ttnn.synchronize_device(d)
            dt = time.perf_counter() - t
            print(
                f"QWEN {name} -> {edited.size[0]}x{edited.size[1]} {run}: {dt:.2f} s, {entries() - e0} entries, "
                f"{_kernels(kernel_root) - k0} kernels, DRAM/chip {d0:.0f} -> {_dram_mb(devices[0]):.0f} MB",
                flush=True,
            )
        edited.save(out_dir / f"qwen_first_request_{i}.png")
