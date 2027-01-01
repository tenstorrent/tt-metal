# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 with FastVideo's FastH3 4-step DMD student merged in: LoRA, dense diffs and, under
`vsa_config`, the VSA gates (see `MiniMaxH3TurboPipeline._read_safetensors`). `vsa_config` defaults to the
trained sparsity, `FASTH3_VSA_SPARSITY`; `MINIMAX_H3_VSA_SPARSITY` overrides it, and 0 runs dense. The
shifts default to the checkpoint's (12 / 3).

The student is text-to-video+audio only. FastVideo's model card: "This preview supports
text-to-audio-video generation. FL2VA and Ref2VA were not distilled." A request with a keyframe is refused.

The student was distilled on `dmd_denoising_steps = [999, 749, 500, 250]` of 1000. Its grid is that
ladder plus the terminal 0, pushed through each modality's shift; the base `linspace` grid differs at
the first two points.
"""

from __future__ import annotations

import torch

from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig
from .pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT
from .pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from .scheduler import MiniMaxH3Scheduler, shift_sigmas
from .weights_minimax_h3 import resolve_vsa_config

FASTH3_BASE_LADDER = (0.999, 0.749, 0.5, 0.25, 0.0)
FASTH3_NUM_GRID_POINTS = len(FASTH3_BASE_LADDER)
#: The VSA sparsity the student was trained at.
FASTH3_VSA_SPARSITY = 0.9


class MiniMaxH3FastPipeline(MiniMaxH3TurboPipeline):
    """`MiniMaxH3TurboPipeline` on the FastH3 sigma ladder; `num_inference_steps` is fixed at 5."""

    def __init__(self, *, vsa_config: MiniMaxH3VSAConfig | None = None, **kwargs) -> None:
        if vsa_config is None:
            vsa_config = resolve_vsa_config(FASTH3_VSA_SPARSITY)
        super().__init__(vsa_config=vsa_config, **kwargs)

    @classmethod
    def _default_shifts(cls, task: str) -> tuple[float, float]:
        return VIDEO_SHIFT, AUDIO_SHIFT

    def _check_adapter(self) -> None:
        if self.hyperflow is not None:
            raise ValueError(
                f"{self.lora_path} is a HyperFlow adapter, which fixes its own grid; use the HyperFlow pipeline"
            )

    def __call__(self, prompt: str, *, num_inference_steps: int | None = None, **kwargs):
        # Warmup's forced generations pass keyframes; they only compile.
        if (kwargs.get("image") is not None or kwargs.get("last_image") is not None) and not self._warming:
            raise ValueError("FastH3 was distilled for text-to-video+audio only; it takes no image or last_image")
        # Warmup's forced generations run 2 grid points on the base grid; they only compile.
        if num_inference_steps not in (None, FASTH3_NUM_GRID_POINTS) and not self._warming:
            raise ValueError(
                f"FastH3 was distilled for {FASTH3_NUM_GRID_POINTS} grid points, got num_inference_steps={num_inference_steps}"
            )
        return super().__call__(prompt, num_inference_steps=num_inference_steps, **kwargs)

    def default_num_inference_steps(self) -> int:
        return FASTH3_NUM_GRID_POINTS

    def _build_schedulers(self, num_inference_steps: int) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        if self._warming:
            return super()._build_schedulers(num_inference_steps)
        ladder = torch.tensor(FASTH3_BASE_LADDER, dtype=torch.float32)
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
        scheduler.set_timesteps(sigmas=shift_sigmas(ladder, self.video_shift))
        audio_scheduler.set_timesteps(sigmas=shift_sigmas(ladder, self.audio_shift))
        return scheduler, audio_scheduler


__all__ = ["FASTH3_BASE_LADDER", "FASTH3_NUM_GRID_POINTS", "FASTH3_VSA_SPARSITY", "MiniMaxH3FastPipeline"]
