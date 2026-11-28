# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t914 HyperFlow latent dump (from t792's test_t792_dump.py and t908's driver; copied into the job's snapshot tree
for one broker job, removed after; never committed to the code branch).

HyperFlow as sulphur serves it (base H3 + the HyperFlow 8-step LoRA, shifts 12 and 3, t2va, 1344x768, 8 forwards,
Sol off), 243 frames, one clip per seed with its own prompt: saves the latents each clip hands MiniMaxH3Vae.decode
as <T914_HF_LAT>/c<chunks>_s<seed>.pt, the input of the VAE-only arms (drive_t914.py). A rerun skips seeds already
saved. No timing is taken here.
"""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

OUT = Path(os.environ["T914_HF_LAT"])
SEEDS = [0, 1]
DEADLINE = float(os.environ["T914_DEADLINE"])  # epoch: no clip starts that would run past it
# snow and flat sky, as #792's 10Eros seeds 0 and 1: where a tile seam would show first
PROMPTS = [
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly",
    "A wide shot of a calm lake under a clear blue sky at noon, a small sailboat drifts from left to right, "
    "gentle ripples, distant mountains, the camera pans slowly",
]
SAVE_TO: list[Path] = []


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t914_dump(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    decode = MiniMaxH3Vae.decode

    def saving(self, z_BCTHW, **kwargs):
        if SAVE_TO and z_BCTHW.shape[2] > 10:  # not a one-chunk warm decode
            config = self.config
            chunks = -(-(z_BCTHW.shape[2] + config.token_drop) // config.tokens_chunk_size) - int(config.token_drop > 0)
            path = SAVE_TO.pop()
            path = path.with_name(f"c{chunks}_{path.name}")
            torch.save(z_BCTHW.detach().float().cpu().clone(), path.with_suffix(".tmp"))
            os.rename(path.with_suffix(".tmp"), path)
            logger.info(f"t914 dump {path.name} {tuple(z_BCTHW.shape)} {z_BCTHW.dtype}")
        return decode(self, z_BCTHW, **kwargs)

    MiniMaxH3Vae.decode = saving
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va",
            vae_output_type="yuv420",
            warmup=False,
            lora_path=os.environ["T914_LORA"],
            lora_strength=1.0,
            video_shift=12.0,
            audio_shift=3.0,
        )
        first = True
        for seed in SEEDS:
            if list(OUT.glob(f"c*_s{seed}.pt")):
                continue
            # #908's HyperFlow jobs at 243 frames: the process's first clip about 135 s, a later one 24-40 s
            if time.time() + (150 if first else 60) > DEADLINE:
                logger.warning(f"t914 dump out of time before seed {seed}, a rerun resumes")
                return
            SAVE_TO[:] = [OUT / f"s{seed}.pt"]
            started = time.perf_counter()
            pipeline(PROMPTS[seed], seed=seed, num_frames=243, height=768, width=1344, num_inference_steps=9)
            logger.info(f"t914 dump seed {seed} clip took {time.perf_counter() - started:.1f} s")
            assert not SAVE_TO, f"seed {seed}: the clip never reached MiniMaxH3Vae.decode"
            first = False
        (OUT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    finally:
        MiniMaxH3Vae.decode = decode
