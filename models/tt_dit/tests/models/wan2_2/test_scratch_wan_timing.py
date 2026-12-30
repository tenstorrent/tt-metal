# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: end-to-end time of Wan 2.2 I2V through the shipped pipeline and its warm-up, with only
the public API, so the same file runs on main and on the stack. Configured for 832x480x81.

WAN_TIMING_CASES: WxHxF cases after the configured one, run untraced; they need WAN_TIMING_MAX_TOKENS
(the stack's max_tokens, set to the largest case's tokens). WAN_TIMING_STEPS: steps (default 40).
Each case runs twice and prints both times; the configured case also runs traced."""

import os
import time

import pytest
import ttnn

from ....pipelines.wan.pipeline_wan import WanPipelineConfig
from ....pipelines.wan.pipeline_wan_i2v import ImagePrompt, WanPipelineI2V
from ....utils.test import line_params_req_exact_devices, ring_params_8k_req_exact_devices
from .common import DEMO_PROMPT, demo_image

CONFIGURED = (832, 480, 81)


_MESH = tuple(int(n) for n in os.environ.get("WAN_TIMING_MESH", "2x4").split("x"))


@pytest.mark.timeout(10000)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        (
            _MESH,
            # The Blackhole 4x8 preset runs a Ring.
            {
                **(ring_params_8k_req_exact_devices if _MESH == (4, 8) else line_params_req_exact_devices),
                # Main's Wan tests on Blackhole 2x4 neither trace nor reserve a trace region, and main runs
                # out of DRAM in the image encoder with 256 MB reserved. WAN_TIMING_TRACE_MB > 0 reserves one
                # and adds the traced runs.
                "trace_region_size": int(os.environ.get("WAN_TIMING_TRACE_MB", "0")) * 1024 * 1024,
            },
        )
    ],
    indirect=True,
)
def test_wan_timing(*, mesh_device: ttnn.MeshDevice) -> None:
    steps = int(os.environ.get("WAN_TIMING_STEPS", "40"))
    cases = [tuple(int(n) for n in c.split("x")) for c in os.environ.get("WAN_TIMING_CASES", "").split(",") if c]
    extra = {}
    if os.environ.get("WAN_TIMING_MAX_TOKENS"):
        extra["max_tokens"] = max(((f - 1) // 4 + 1) * (h // 16) * (w // 16) for w, h, f in [CONFIGURED, *cases])
    w0, h0, f0 = CONFIGURED
    config = WanPipelineConfig.default(
        mesh_shape=mesh_device.shape,
        model_type="i2v",
        checkpoint_name="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        resolutions=[(w0, h0)],
        num_frames=f0,
        **extra,
    )
    t0 = time.perf_counter()
    pipe = WanPipelineI2V(device=mesh_device, config=config)
    print(f"WAN_TIMING loaded and warmed up in {time.perf_counter() - t0:.1f} s, {extra}", flush=True)
    image = demo_image()
    getattr(ttnn, "_host_time_reset", lambda: None)()  # scratch_host_time_wrapper: count requests only

    def run(w: int, h: int, frames: int, *, traced: bool) -> float:
        kwargs = {"num_frames": frames} if (w, h, frames) != CONFIGURED else {}
        t = time.perf_counter()
        pipe(
            prompts=[DEMO_PROMPT],
            image_prompt=[ImagePrompt(image=image.resize((w, h)), frame_pos=0)],
            num_inference_steps=steps,
            seed=0,
            traced=traced,
            width=w,
            height=h,
            **kwargs,
        )
        ttnn.synchronize_device(mesh_device)
        return time.perf_counter() - t

    for traced in (False, True) if int(os.environ.get("WAN_TIMING_TRACE_MB", "0")) else (False,):
        times = [run(w0, h0, f0, traced=traced) for _ in range(2)]
        mode = "traced" if traced else "untraced"
        print(f"WAN_TIMING {w0}x{h0}x{f0} configured {mode}: {times[0]:.2f} s, {times[1]:.2f} s", flush=True)
    for w, h, frames in cases:
        times = [run(w, h, frames, traced=False) for _ in range(2)]
        print(f"WAN_TIMING {w}x{h}x{frames} new untraced: {times[0]:.2f} s, {times[1]:.2f} s", flush=True)
