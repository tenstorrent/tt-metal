# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""IndexTeam/Index-anisora V3.2 I2V pipeline.

A thin subclass of :class:`WanPipelineI2V` that:

1. Uses ``Wan-AI/Wan2.2-I2V-A14B-Diffusers`` for tokenizer, text encoder, VAE,
   and scheduler — the AniSora HF repo only ships the DiT experts.
2. Replaces both expert transformer state dicts with AniSora's ``V3.2``
   ``diffusion_pytorch_model.safetensors`` files (high-noise + low-noise pair).
3. Defaults to 40 sampling steps with ``boundary_ratio=0.9`` and
   ``guidance_scale=3.5`` for both stages, matching the upstream config in
   ``anisoraV3.2/wan/configs/wan_i2v_A14B.py``.

AniSora's safetensors use the same original-Wan key naming as the lightx2v
distill checkpoints (verified: 1095 keys, identical layout). The
``wan_lightx2v_to_diffusers_key`` rename function in
:mod:`models.tt_dit.utils.lightx2v_loader` is reused as-is.

A ``random_weights`` mode is provided for smoke-testing without HuggingFace
downloads. It (a) skips the two ~28 GB transformer subfolder downloads by
constructing config-only random ``TorchWanTransformer3DModel`` instances and
(b) feeds those random ``state_dict()``s into the TT model in place of the
AniSora safetensors. Tokenizer, text encoder, VAE, and scheduler still come
from the base diffusers repo (~12 GB total).
"""
from __future__ import annotations

import contextlib
import os
from typing import TYPE_CHECKING

import ttnn
from models.tt_dit.experimental.pipelines.pipeline_wan_distill import _patch_torch_transformer_random
from models.tt_dit.experimental.utils.lightx2v_loader import load_lightx2v_state_dict
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipelineConfig
from models.tt_dit.pipelines.wan.pipeline_wan_i2v import WanPipelineI2V

if TYPE_CHECKING:
    from diffusers.schedulers import SchedulerMixin


class AniSoraPipeline(WanPipelineI2V):
    # Ring on the Blackhole 4x8, as its tests run it (WanPipelineI2V's is Linear).
    _VARIANT_PRESETS_BH = {(4, 8): {"topology": ttnn.Topology.Ring}}

    HF_REPO = "IndexTeam/Index-anisora"
    HIGH_NOISE_FILE = "V3.2/high_noise_model/diffusion_pytorch_model.safetensors"
    LOW_NOISE_FILE = "V3.2/low_noise_model/diffusion_pytorch_model.safetensors"
    CACHE_NAMESPACE = "Index-anisora-V3.2"
    RANDOM_CACHE_NAMESPACE = "Index-anisora-random"
    ANISORA_BOUNDARY_RATIO = 0.9

    @classmethod
    def _variant_defaults(cls) -> dict[str, object]:
        # Matches upstream anisoraV3.2/wan/configs/wan_i2v_A14B.py.
        return {**super()._variant_defaults(), "boundary_ratio": cls.ANISORA_BOUNDARY_RATIO}

    def __init__(
        self,
        *,
        device: ttnn.MeshDevice,
        config: WanPipelineConfig,
        anisora_local_dir: str | None = None,
        allow_download: bool | None = None,
        random_weights: bool | None = None,
        scheduler: SchedulerMixin | None = None,
        run_warmup: bool = True,
        lora_enabled: bool = False,
    ) -> None:
        if allow_download is None:
            allow_download = os.environ.get("TT_DIT_ALLOW_HF_DOWNLOAD") == "1"
        if anisora_local_dir is None:
            anisora_local_dir = os.environ.get("ANISORA_LOCAL_DIR")
        if random_weights is None:
            random_weights = os.environ.get("TT_DIT_RANDOM_WEIGHTS") == "1"

        self._anisora_local_dir = anisora_local_dir
        self._allow_download = allow_download
        self._random_weights = random_weights

        ctx = _patch_torch_transformer_random() if random_weights else contextlib.nullcontext()
        with ctx:
            super().__init__(
                device=device, config=config, scheduler=scheduler, run_warmup=run_warmup, lora_enabled=lora_enabled
            )

    def _transformer_spec(self, idx: int) -> dict:
        spec = super()._transformer_spec(idx)
        if self._random_weights:
            return {**spec, "model_name": self.RANDOM_CACHE_NAMESPACE}

        filename = self.HIGH_NOISE_FILE if idx == 0 else self.LOW_NOISE_FILE
        return {
            **spec,
            "model_name": self.CACHE_NAMESPACE,
            "get_torch_state_dict": lambda: load_lightx2v_state_dict(
                self.HF_REPO,
                filename,
                allow_download=self._allow_download,
                local_dir=self._anisora_local_dir,
            ),
        }
