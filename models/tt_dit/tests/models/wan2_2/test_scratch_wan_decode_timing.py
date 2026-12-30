# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: times the Wan VAE decode at 832x480x81 with runtime_shape off, on, and on with one piece
switched back (WAN_T_* toggles, read per call)."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.vae import vae_wan2_1
from models.tt_dit.models.vae.vae_wan2_1 import WanVAEDecoderAdapter, set_runtime_shape
from models.tt_dit.parallel.config import ParallelFactor, VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager

CONFIGS = [
    ("static", False, []),
    ("runtime_shape", True, []),
    ("rs + one read", True, ["ONE_READ"]),
    ("rs + old attention", True, ["ATTN_OLD"]),
    ("rs + persistent halo", True, ["HALO_PERSIST"]),
    ("rs + fused norm", True, ["NORM_FUSED"]),
    ("rs + static conv3d", True, ["CONV_STATIC"]),
]


@pytest.mark.parametrize("mesh_device", [(2, 4), (2, 2)], ids=["2x4", "2x2"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 0}],
    indirect=True,
)
def test_wan_decode_timing(mesh_device):
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[1], mesh_axis=1),
        width_parallel=ParallelFactor(factor=tuple(mesh_device.shape)[0], mesh_axis=0),
    )
    vae = WanVAEDecoderAdapter(
        checkpoint_name="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        parallel_config=parallel_config,
        ccl_manager=ccl_manager,
        height=480,
        width=832,
        num_frames=81,
        vae_t_chunk_size=1,
    )
    vae.decoder.load_torch_state_dict(vae.torch_state_dict())

    read_time = [0.0]
    orig = vae_wan2_1.fast_device_to_host

    def timed_read(*a, **k):
        ttnn.synchronize_device(mesh_device)
        t = time.perf_counter()
        r = orig(*a, **k)
        read_time[0] += time.perf_counter() - t
        return r

    vae_wan2_1.fast_device_to_host = timed_read

    torch.manual_seed(0)
    latents = torch.randn(1, 16, 21, 60, 104)
    only = os.environ.get("WAN_T_ONLY")
    results = []
    reference = None
    for name, rs, toggles in CONFIGS:
        if only and name not in only.split(","):
            continue
        set_runtime_shape(vae.decoder, rs)
        for t in ("ONE_READ", "ATTN_OLD", "HALO_PERSIST", "NORM_FUSED", "CONV_STATIC"):
            os.environ[f"WAN_T_{t}"] = "1" if t in toggles else "0"
        times, reads = [], []
        for _ in range(3):
            read_time[0] = 0.0
            ttnn.synchronize_device(mesh_device)
            start = time.perf_counter()
            with ccl_manager.transient_ping_pong_buffers():
                video = vae.decode(latents, output_type="uint8")
            ttnn.synchronize_device(mesh_device)
            times.append(time.perf_counter() - start)
            reads.append(read_time[0])
        if reference is None:
            reference = video
        diff = (video.float() - reference.float()).abs().mean().item()
        results.append((name, times, reads, diff))
        logger.info(
            f"TIMING {name}: total {[round(x, 2) for x in times]} read {[round(x, 2) for x in reads]} mean|diff| {diff:.3f}"
        )
    for name, times, reads, diff in results:
        logger.info(
            f"SUMMARY {name:24s} total {min(times[1:]):6.2f} s  read {min(reads[1:]):5.2f} s  mean|diff| {diff:.3f}"
        )
