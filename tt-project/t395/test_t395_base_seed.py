# t395: one t2va generation on the base MiniMax-H3 pipeline, no Turbo adapter, at the base model's own
# working point (50 steps, video shift 12, audio shift 3), same canvas, frame count, prompt and seed as
# the #394 Turbo runs. Copied into the blx01 tree by run395.sh for the job and removed after it.
import os

import pytest
from loguru import logger

from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import align_num_frames
from ....utils.video import Audio, export_video_audio_yuv
from .common import GALAXY_MESHES
from .common_av import CALIBRATED_FOX_PROMPT, artifact_dir, is_host, weights_dir

HEIGHT, WIDTH = 768, 1344


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES, indirect=["mesh_device", "device_params"])
def test_t395_base(mesh_device, reset_seeds):
    seed = int(os.environ["T395_SEED"])
    steps = int(os.environ.get("T395_STEPS", 50))
    num_frames = align_num_frames(round(5 * MINIMAX_H3_FPS))
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        dit_fsdp=False,
        vae_output_type="yuv420",
    )
    logger.info(
        f"[t395] base pipeline, no adapter: seed {seed}, {steps} steps, shifts {pipeline.video_shift}/{pipeline.audio_shift}"
    )
    output = pipeline(
        CALIBRATED_FOX_PROMPT,
        num_frames=num_frames,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=steps,
        seed=seed,
    )
    if is_host():
        mp4 = artifact_dir("h3_t395_artifacts") / f"t2va_base_{WIDTH}x{HEIGHT}_5s_{steps}steps_s{seed}.mp4"
        export_video_audio_yuv(
            output.video,
            str(mp4),
            fps=output.fps,
            audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
        )
        logger.info(f"wrote {mp4}")
