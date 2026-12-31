# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: MiniMax-H3 t2va through the shipped pipeline and preset (warm-up included), asked for aspect ratios
and frame counts in turn, among them frame counts that no whole-second duration gives (141, 209, 260, 311). Each
case runs twice; the test prints per run the wall time, the program-cache entries and kernel binaries it added,
the pipeline's own miss counts per stage, and the DRAM per chip before and after. Run with an empty
TT_METAL_CACHE so the kernels can be counted.

H3_SCRATCH_CASES: comma-separated `W:HxFRAMES` (default below). H3_SCRATCH_STEPS: denoising steps (default 3).
"""

import gc
import os
import time
from pathlib import Path

import pytest

import ttnn
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

from .common import MESH_4X8_RING, MESH_4X32_RING
from .common_av import CALIBRATED_FOX_PROMPT, weights_dir

_DEFAULT_CASES = "16:9x124,16:9x141,9:16x209,1:1x260,21:9x311,4:3x362,3:4x107"


def _cases() -> list[tuple[dict, str, int]]:
    """`W:HxFRAMES` asks for a published aspect ratio, `HxW@FRAMES` for an explicit canvas."""
    out = []
    for case in os.environ.get("H3_SCRATCH_CASES", _DEFAULT_CASES).split(","):
        if "@" in case:
            canvas, frames = case.split("@")
            h, w = canvas.split("x")
            out.append(({"height": int(h), "width": int(w)}, f"{h}x{w}", int(frames)))
        else:
            ratio, frames = case.split("x")
            w, h = ratio.split(":")
            out.append(({"aspect_ratio": (int(w), int(h))}, ratio, int(frames)))
    return out


def _kernels(root: Path) -> int:
    return sum(1 for _ in root.glob("*/kernels/*/*"))


def _dram_mb(device: ttnn.MeshDevice) -> float:
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks / 1e6


def _live_device_tensors() -> dict[int, ttnn.Tensor]:
    """Every Python-reachable ttnn.Tensor that holds a device buffer, by id."""
    live = {}
    for obj in gc.get_objects():
        if isinstance(obj, ttnn.Tensor):
            try:
                if obj.storage_type() == ttnn.StorageType.DEVICE and obj.is_allocated():
                    live[id(obj)] = obj
            except Exception:  # noqa: BLE001 - a dead or host tensor
                pass
    return live


def _owner(obj) -> str:
    """Where a tensor is held: the attribute or dict key that refers to it, one or two levels up."""
    names = []
    for ref in gc.get_referrers(obj):
        if isinstance(ref, dict):
            key = next((k for k, v in ref.items() if v is obj), None)
            holders = [r for r in gc.get_referrers(ref) if hasattr(r, "__dict__") and r.__dict__ is ref]
            if holders:
                names.append(f"{type(holders[0]).__name__}.{key}")
            else:
                outer = [
                    f"{type(h).__name__}.{k}"
                    for h in gc.get_referrers(ref)
                    if hasattr(h, "__dict__")
                    for k, v in vars(h).items()
                    if v is ref
                ]
                names.append(f"{outer[0] if outer else 'dict'}[{key!r}]")
        elif isinstance(ref, (list, tuple)):
            names.append(type(ref).__name__)
    return ", ".join(names[:3]) or "?"


def _census_diff(before: dict[int, ttnn.Tensor]) -> str:
    after = _live_device_tensors()
    new = [t for i, t in after.items() if i not in before]
    gone = sum(1 for i in before if i not in after)
    rows = sorted(((t.volume() * t.element_size(), tuple(t.shape), str(t.dtype), _owner(t)) for t in new), reverse=True)
    lines = [f"  +{size} B {shape} {dtype} held by {owner}" for size, shape, dtype, owner in rows[:12]]
    return f"{len(new)} new live device tensors, {gone} gone\n" + "\n".join(lines)


_PEAK = {"mb": 0.0, "free_mb": 0.0}


def _watch_stitch_peak(device: ttnn.MeshDevice) -> None:
    """Record DRAM when the gather stitch starts, the point where all waves' gathered tiles are live."""
    from models.tt_dit.models.vae.minimax_h3.stitch_device_minimax_h3 import DeviceTileStitcher

    original = DeviceTileStitcher.stitch

    def stitch(self, *args, **kwargs):
        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        used = view.total_bytes_allocated_per_bank * view.num_banks / 1e6
        if used > _PEAK["mb"]:
            _PEAK["mb"] = used
            _PEAK["free_mb"] = view.largest_contiguous_bytes_free_per_bank * view.num_banks / 1e6
        return original(self, *args, **kwargs)

    DeviceTileStitcher.stitch = stitch


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"), [MESH_4X8_RING, MESH_4X32_RING], indirect=["mesh_device", "device_params"]
)
def test_h3_first_request(mesh_device: ttnn.MeshDevice) -> None:
    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    steps = int(os.environ.get("H3_SCRATCH_STEPS", "3"))
    t0 = time.perf_counter()
    pipe = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
    )
    print(
        f"H3 loaded and warmed up in {time.perf_counter() - t0:.0f} s, dynamic_length {pipe.dynamic_length}, "
        f"entries {mesh_device.num_program_cache_entries()}, kernels {_kernels(kernel_root)}, "
        f"DRAM/chip {_dram_mb(mesh_device):.0f} MB",
        flush=True,
    )
    _watch_stitch_peak(mesh_device)
    for size, label, frames in _cases():
        for run in ("first", "repeat"):
            gc.collect()
            census = _live_device_tensors()
            _PEAK["mb"] = 0.0
            e0, k0, d0 = mesh_device.num_program_cache_entries(), _kernels(kernel_root), _dram_mb(mesh_device)
            t = time.perf_counter()
            pipe(CALIBRATED_FOX_PROMPT, num_frames=frames, num_inference_steps=steps, seed=0, **size)
            ttnn.synchronize_device(mesh_device)
            dt = time.perf_counter() - t
            d1 = _dram_mb(mesh_device)
            misses = {k: v for k, v in pipe.last_program_cache_misses.items() if v}
            print(
                f"H3 {label} x{frames} {run} ({steps} steps): {dt:.2f} s, "
                f"{mesh_device.num_program_cache_entries() - e0} entries, {_kernels(kernel_root) - k0} kernels, "
                f"misses {misses}, DRAM/chip {d0:.0f} -> {d1:.0f} MB ({round((d1 - d0) * 1e6):+d} bytes), "
                f"stitch peak {_PEAK['mb']:.0f} MB with {_PEAK['free_mb']:.0f} MB contiguous free",
                flush=True,
            )
            gc.collect()
            print(f"H3 {label} x{frames} {run} census: {_census_diff(census)}", flush=True)
