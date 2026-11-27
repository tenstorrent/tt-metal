# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t792 latent dump (copied into the snapshot for one broker job; never committed to the code branch).

10Eros t2v at 1344x768, T792_FRAMES frames, 4 forwards, one clip per seed in T792_SEEDS with its own prompt: saves the
latents each clip hands MiniMaxH3Vae.decode as <T792_LATENTS>/c<chunks>_s<seed>.pt, the input of the VAE-only arms
(test_t792_vae.py). A rerun skips seeds already saved. No timing is taken here.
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

OUT = Path(os.environ["T792_LATENTS"])
FRAMES = int(os.environ.get("T792_FRAMES", "243"))
SEEDS = [int(s) for s in os.environ.get("T792_SEEDS", "0,1,2,3,4").split(",")]
DEADLINE = float(os.environ["T792_DEADLINE"])  # epoch: no clip starts past it
# flat sky, snow, water, walls and skin: where a tile seam would show first
PROMPTS = [
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly",
    "A wide shot of a calm lake under a clear blue sky at noon, a small sailboat drifts from left to right, "
    "gentle ripples, distant mountains, the camera pans slowly",
    "A woman in a yellow raincoat walks along a plain white gallery wall, even soft light, the camera follows "
    "her from the side at walking pace",
    "A close-up of a man's face as he talks to the camera in a sunlit kitchen, shallow depth of field, "
    "smooth out-of-focus background",
    "A drone flies low over sand dunes at dusk, long smooth shadows, a clear gradient sky from orange to deep blue",
]
SAVE_TO: list[Path] = []


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t792_dump(mesh_device):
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
            logger.info(f"T792 dump {path.name} {tuple(z_BCTHW.shape)} {z_BCTHW.dtype}")
        return decode(self, z_BCTHW, **kwargs)

    MiniMaxH3Vae.decode = saving
    try:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va",
            vae_output_type="yuv420",
            warmup=False,
        )
        for seed in SEEDS:
            if list(OUT.glob(f"c*_s{seed}.pt")):
                continue
            if time.time() > DEADLINE:
                logger.info(f"T792 dump out of time before seed {seed}")
                return
            SAVE_TO[:] = [OUT / f"s{seed}.pt"]
            started = time.perf_counter()
            pipeline(PROMPTS[seed % len(PROMPTS)], seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=5)
            logger.info(f"T792 dump seed {seed} clip took {time.perf_counter() - started:.1f} s")
            assert not SAVE_TO, f"seed {seed}: the clip never reached MiniMaxH3Vae.decode"
        if "T792_SEAM" in os.environ:  # same model load: the saved latents decoded at overlap 64 and 32
            from models.tt_dit.tests.models.minimax_h3.test_t792_host import _seam

            _seam(pipeline.vae, Path(os.environ["T792_SEAM"]))
    finally:
        MiniMaxH3Vae.decode = decode
