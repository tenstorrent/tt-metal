# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Qwen-Image VAE decoder and encoder against diffusers."""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.vae.vae_wan_2d import WanVaeDecoder2DAdapter, WanVaeEncoder2DAdapter
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.cfg import submesh_shape
from models.tt_dit.pipelines.pipeline_api import MissingPresetError
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline, QwenImagePipelineConfig
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import line_params_req_exact_devices

if TYPE_CHECKING:
    from collections.abc import Callable

CHECKPOINT = "Qwen/Qwen-Image"
ITERATIONS = 5


@pytest.mark.parametrize("mesh_device", [(2, 2), (2, 4), (4, 8)], ids=["2x2", "2x4", "4x8"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [pytest.param({**line_params_req_exact_devices, "trace_region_size": 20000000}, id="line")],
    indirect=True,
)
@pytest.mark.parametrize(("height", "width"), [(1024, 1024)])
def test_vae_decoder(*, mesh_device: ttnn.MeshDevice, height: int, width: int) -> None:
    """The decoder against diffusers, untraced and traced, and its decode times."""
    torch.manual_seed(0)

    submesh_device, ccl_manager, parallel_config = _pipeline_vae_setup(mesh_device)

    torch_vae = WanVaeDecoder2DAdapter(
        checkpoint_name=CHECKPOINT, parallel_config=parallel_config, ccl_manager=ccl_manager, use_torch=True
    )
    tt_vae = WanVaeDecoder2DAdapter(
        checkpoint_name=CHECKPOINT, parallel_config=parallel_config, ccl_manager=ccl_manager, use_torch=False
    )

    latents = torch.randn(1, height // 8, width // 8, 16)

    logger.info("running torch VAE decode...")
    torch_out = torch_vae.decode(latents, traced=False)

    for traced in [False, True]:
        times, out = _time_decode(lambda traced=traced: tt_vae.decode(latents, traced=traced), submesh_device)
        logger.info(f"traced={traced}: median {statistics.median(times):.4f} s, all {_fmt(times)}")
        assert out.shape == torch_out.shape, f"{out.shape} != {torch_out.shape}"
        assert_quality(torch_out, out, pcc=0.99, relative_rmse=0.1)


@pytest.mark.parametrize("mesh_device", [(2, 2), (2, 4), (4, 8)], ids=["2x2", "2x4", "4x8"], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [pytest.param({**line_params_req_exact_devices, "trace_region_size": 20000000}, id="line")],
    indirect=True,
)
@pytest.mark.parametrize(("height", "width"), [(1024, 1024)])
def test_vae_encoder(*, mesh_device: ttnn.MeshDevice, height: int, width: int) -> None:
    """The encoder against diffusers, untraced and traced."""
    torch.manual_seed(0)

    submesh_device, ccl_manager, parallel_config = _pipeline_vae_setup(mesh_device)

    torch_vae = WanVaeEncoder2DAdapter(
        checkpoint_name=CHECKPOINT, parallel_config=parallel_config, ccl_manager=ccl_manager, use_torch=True
    )
    tt_vae = WanVaeEncoder2DAdapter(
        checkpoint_name=CHECKPOINT, parallel_config=parallel_config, ccl_manager=ccl_manager, use_torch=False
    )

    images = torch.rand(1, 3, height, width) * 2 - 1

    logger.info("running torch VAE encode...")
    torch_out = torch_vae.encode(images, traced=False)

    for traced in [False, True]:
        out = tt_vae.encode(images, traced=traced)
        assert out.shape == torch_out.shape, f"{out.shape} != {torch_out.shape}"
        assert_quality(torch_out, out, pcc=0.99, relative_rmse=0.1)


def _pipeline_vae_setup(mesh_device: ttnn.MeshDevice) -> tuple[ttnn.MeshDevice, CCLManager, VaeHWParallelConfig]:
    """Returns the submesh, CCL manager and parallel config the pipeline runs the VAE with."""
    try:
        pipeline_config = QwenImagePipeline.get_pipeline_config(tuple(mesh_device.shape))
    except MissingPresetError as error:
        pytest.skip(str(error))
    config = QwenImagePipelineConfig.default(**pipeline_config)
    submesh_device = mesh_device.create_submesh(submesh_shape(config.dit_parallel_config))
    ccl_manager = CCLManager(submesh_device, num_links=config.num_links, topology=config.topology)
    return submesh_device, ccl_manager, config.vae_parallel_config


def _time_decode(decode: Callable[[], torch.Tensor], device: ttnn.MeshDevice) -> tuple[list[float], torch.Tensor]:
    # The first call compiles the programs or captures the trace, so it is not timed.
    out = decode()
    times = []
    for _ in range(ITERATIONS):
        ttnn.synchronize_device(device)
        start = time.perf_counter()
        out = decode()
        times.append(time.perf_counter() - start)
    return times, out


def _fmt(times: list[float]) -> str:
    return " ".join(f"{t:.4f}" for t in times)
