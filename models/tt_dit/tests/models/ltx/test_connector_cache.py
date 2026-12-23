# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The connector cache the LTX pipeline actually loads, on the mesh it actually loads it on.

`tests/unit/test_cache_key.py` covers the key and manifest logic on a stub; this covers the real
modules, the real checkpoint and the real cache directory: the pipeline writes a content-keyed,
verifiable artifact, and a second process hits it.
"""

from __future__ import annotations

import os

import pytest

import ttnn

from ....pipelines.ltx.pipeline_ltx import LTXPipeline
from ....utils import cache
from ....utils.ltx import default_ltx_checkpoint, default_ltx_gemma, skip_without_checkpoint
from .test_pipeline_ltx_distilled import _ltx_checkpoint_cached


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {"l1_small_size": 8192, "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
def test_connector_cache_is_content_keyed(*, mesh_device):
    filename = "ltx-2.3-22b-distilled-1.1.safetensors"
    if not _ltx_checkpoint_cached(filename):
        skip_without_checkpoint("LTX checkpoint not found")
    ckpt = LTXPipeline._resolve_checkpoint_file(default_ltx_checkpoint(filename))

    # checkpoint_name=None keeps the 22B transformer out of this test; the encoder pair is then
    # pointed at the real checkpoint so it keys exactly what the pipeline keys.
    pipe = LTXPipeline.create_pipeline(
        mesh_device, checkpoint_name=None, gemma_path=default_ltx_gemma(), mode="av", dynamic_load=False
    )
    pair = pipe.gemma_encoder_pair
    pair.checkpoint_name = ckpt
    for module, spec in pair.module_specs:
        if module is not pair.gemma_encoder:
            cache.load_model(module, **spec)

    name = os.path.basename(ckpt).removesuffix(".safetensors")
    modules = {
        ("feature_extractor", "bf16"): pair.feature_extractor,
        ("video_connector", "float32"): pair.video_connector,
        ("audio_connector", "float32"): pair.audio_connector,
    }

    for (subfolder, dtype), module in modules.items():
        key = cache.content_key(module, [ckpt])
        cache_dir = cache.model_cache_dir(
            model_name=name,
            subfolder=subfolder,
            parallel_config=pair.parallel_config,
            mesh_shape=tuple(mesh_device.shape),
            mesh_device=mesh_device,
            dtype=dtype,
            content=key,
        )

        # What the pipeline just wrote is what the next process will read.
        assert cache_dir.name.endswith(f"_c{key}"), f"{subfolder} is not content-keyed"
        assert cache._cache_is_complete(cache_dir, module, key), f"{subfolder} would not hit on reload"
