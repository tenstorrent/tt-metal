# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 end to end at the test size (1 s clip): the mean CLIP score over 8 frames must clear a floor.

Run: MAGI2_CKPT=<sand-ai/MAGI-2-preview dir> MAGI2_TEXT_ENCODER=<Qwen3.5-27B dir> MAGI2_DIT_CACHE=<dir>
     [MAGI2_REFINER_CACHE=<dir>] [MAGI2_OUTPUT=<dir>] pytest models/tt_dit/tests/models/magi2/test_pipeline_magi2.py
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.magi2 import layers_magi2
from models.tt_dit.models.transformers.magi2.layers_magi2 import text_slots
from models.tt_dit.pipelines.magi2.conditioning_magi2 import ensure_figure_tokens, preprocess_image
from models.tt_dit.pipelines.magi2.pipeline_magi2 import (
    NEGATIVE_PROMPT,
    Magi2Config,
    Magi2Pipeline,
    flow_unipc_scheduler,
    set_flow_timesteps,
)
from models.tt_dit.tests.models.magi2.common import checkpoint_dir
from models.tt_dit.tests.models.magi2.reference_shim_magi2 import stub_module
from models.tt_dit.tests.models.magi2.reference_shim_vae_magi2 import code_dir
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices


# The model is trained on long structured captions (the reference's prompt-enhancement format: global caption, shot and
# audio timelines); a short plain prompt is outside that range and gives oversaturated, speckled frames.
def _prompt(name: str) -> str:
    with open(os.path.join(os.path.dirname(__file__), "prompts", name)) as f:
        return f.read().strip()


PROMPT = _prompt("fox_t2v.txt")
PROMPT2 = _prompt("lighthouse_t2v.txt")
# a third prompt length in the fox / lighthouse text bucket
PROMPT3 = PROMPT2 + " The camera holds still."


def clip_text(prompt: str) -> str:
    """CLIP reads 77 tokens: the structured prompt's core caption."""
    return next(line.split(":", 1)[1].strip() for line in prompt.splitlines() if line.startswith("core_caption:"))


# Floor for the mean CLIP score (x100): the Wan2.2 text-to-video floor (typical 37), low enough to only catch a broken
# pipeline (noise, blank, static or unrelated frames).
CLIP_FLOOR = 30.0
# Mean CLIP floor with reference images: the samples' prompts (written for those images) end on close-ups that CLIP
# scores low against their core caption (e.g. 22.9 on the last frame of a clip that follows the prompt); the first
# frame must match <Figure 1> instead (FIRST_FRAME_PCC).
CLIP_FLOOR_IMAGES = 25.0
SEED = 42
TEST_SECONDS = 1.0

_MESH_PARAMS = {**ring_params_8k_req_exact_devices, "trace_region_size": 640_000_000}
MESH = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**_MESH_PARAMS, "l1_small_size": 32768}, id="4x8")],
    indirect=True,
)


def output_dir(tmp_path, name: str) -> str:
    out = os.path.join(os.environ.get("MAGI2_OUTPUT") or str(tmp_path), name)
    os.makedirs(out, exist_ok=True)
    return out


@MESH
@pytest.mark.timeout(3600)
def test_build_dit_cache(mesh_device):
    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not cache:
        pytest.skip("set MAGI2_DIT_CACHE")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_transformer(cache)
    assert pipe.transformer.cache_exists(cache)


@MESH
@pytest.mark.timeout(2700)
def test_build_refiner_cache(mesh_device):
    cache = os.environ.get("MAGI2_REFINER_CACHE")
    if not cache:
        pytest.skip("set MAGI2_REFINER_CACHE")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_refiner(cache)
    assert pipe.refiner.cache_exists(cache)


STAGES = ("encode_images", "encode_prompts", "sample", "refine", "decode_video", "decode_audio")
LOADS = (
    "load_text_encoder",
    "load_transformer",
    "load_refiner",
    "load_vae",
    "load_audio_decoder",
    "load_image_encoder",
)


def count_stage_programs(pipe, mesh_device, dram: bool = False) -> dict:
    """Wraps the pipeline's stages so each records the device's program cache entries when it returns; the returned
    dict (stage -> entries) fills on every call. `dram`: also logs the DRAM use after each stage and model load."""
    counts = {}
    for name in STAGES + (LOADS if dram else ()):

        def wrapped(*args, _fn=getattr(pipe, name), _name=name, **kwargs):
            out = _fn(*args, **kwargs)
            if _name in STAGES:
                counts[_name] = mesh_device.num_program_cache_entries()
            if dram:
                log_dram(mesh_device, f"after {_name}")
            return out

        setattr(pipe, name, wrapped)
    return counts


def log_dram(mesh_device, what: str) -> None:
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    gib = view.num_banks / 2**30
    logger.info(f"DRAM {what}: used {view.total_bytes_allocated_per_bank * gib:.2f} GiB per chip, largest free block "
                f"{view.largest_contiguous_bytes_free_per_bank * gib:.2f}")  # fmt: skip


def check_frames(frames: np.ndarray, out_dir: str, prompt: str = PROMPT) -> float:
    """Writes 8 evenly spaced frames and returns their mean CLIP score against the prompt's core caption."""
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    clip = CLIPEncoder()
    scores = []
    for i in np.linspace(0, frames.shape[0] - 1, min(8, frames.shape[0]), dtype=int):
        img = Image.fromarray(frames[i])
        img.save(os.path.join(out_dir, f"frame_{i:03d}.png"))
        scores.append(clip.get_clip_score(clip_text(prompt), img).item() * 100.0)
    mean = sum(scores) / len(scores)
    logger.info(f"CLIP scores {[round(s, 2) for s in scores]}, mean {mean:.2f} (floor {CLIP_FLOOR})")
    return mean


def write_video(frames: np.ndarray, fps: float, out_dir: str, audio: np.ndarray | None = None, sample_rate=None):
    import imageio_ffmpeg
    from scipy.io import wavfile

    from models.tt_dit.utils.video import export_to_video

    video = os.path.join(out_dir, "magi2_t2v.mp4")
    export_to_video(frames, video, fps=int(round(fps)))
    if audio is None:
        return
    wav = os.path.join(out_dir, "magi2_t2v_audio.wav")
    wavfile.write(wav, sample_rate, np.clip(audio, -1, 1).astype(np.float32))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", "magi2_t2v.mp4", "-i", "magi2_t2v_audio.wav",
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "magi2_t2v_av.mp4"]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=out_dir)


@MESH
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_pipeline_magi2(mesh_device, low_precision, tmp_path):
    out_dir = output_dir(tmp_path, "low_precision" if low_precision else "lossless")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=Magi2Config(seconds=TEST_SECONDS),
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"), low_precision=low_precision)  # fmt: skip
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    latent, audio_latent = pipe.sample(text, null_text, seed=SEED)
    pipe.transformer.deallocate_weights()
    assert torch.isfinite(latent).all() and torch.isfinite(audio_latent).all()

    pipe.load_vae()
    frames = pipe.decode_video(latent)
    pipe.load_audio_decoder()
    audio = pipe.decode_audio(audio_latent)
    logger.info(f"video {frames.shape}, audio {audio.shape}, timings {pipe.timings}")
    assert frames.shape == (4 * latent.shape[2] - 3, pipe.config.height, pipe.config.width, 3), frames.shape
    assert np.isfinite(audio).all() and audio.shape[1] == 2 and audio.std() > 0
    write_video(frames, pipe.config.fps, out_dir, audio, pipe.audio_sample_rate)

    mean = check_frames(frames, out_dir)
    assert mean >= CLIP_FLOOR, f"mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_magi2_refined(mesh_device, tmp_path, monkeypatch):
    refiner_cache = os.environ.get("MAGI2_REFINER_CACHE")
    if not refiner_cache:
        pytest.skip("set MAGI2_REFINER_CACHE (test_build_refiner_cache writes it)")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=Magi2Config(seconds=TEST_SECONDS),
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"), refiner_cache_dir=refiner_cache)  # fmt: skip
    # four calls on the same pipeline: the models load in the first and stay; the second and fourth prompts have other
    # lengths in the same text bucket; the third repeats the first exactly. The second call may still add programs
    # (first steady-state call); the third and fourth add none.
    tok = pipe._tokenizer()
    lengths = [tok([p], return_tensors="pt")["input_ids"].shape[1] for p in (PROMPT, PROMPT2, PROMPT3)]
    logger.info(f"prompt token counts {lengths}, text slots {[text_slots(n) for n in lengths]}")
    assert len(set(lengths)) == 3 and len({text_slots(n) for n in lengths}) == 1
    counts = count_stage_programs(pipe, mesh_device)
    results = []
    for prompt in (PROMPT, PROMPT2, PROMPT, PROMPT3):
        pipe.timings = {}
        results.append(pipe(prompt, seed=SEED, decode_audio=False))
        call = len(results)
        logger.info(f"PROGRAMS call {call}: program cache entries after each stage {counts}")
        log_dram(mesh_device, f"after call {call}")
        loads = [k for k in pipe.timings if k.endswith("_load_s")]
        if call > 1:
            assert not loads, f"call {call} loaded {loads}"
        if call == 2:
            programs = mesh_device.num_program_cache_entries()
        elif call > 2:
            assert mesh_device.num_program_cache_entries() == programs, f"call {call} made new programs"
    first, second, third, _ = results
    assert torch.equal(first["video_latent"], third["video_latent"])
    assert not torch.equal(first["video_latent"], second["video_latent"])
    # the bucket's padding changes nothing: the second prompt with its text rows unpadded (tile-rounded) gives the same
    # latent; with a coarser bucket (empty refiner text blocks, more preview rows: other program configs) a close one
    monkeypatch.setattr(layers_magi2, "TEXT_BUCKETS", ())
    exact = pipe(PROMPT2, seed=SEED, decode_audio=False)["video_latent"]
    assert torch.equal(exact, second["video_latent"])
    # a coarser bucket runs other program configs, whose rounding the denoising steps and the MoE's top-k near-ties
    # amplify: compare 2 + 1 steps
    monkeypatch.setattr(pipe.config, "num_inference_steps", 2)
    monkeypatch.setattr(pipe.refiner_config, "num_inference_steps", 1)
    short = pipe(PROMPT2, seed=SEED, decode_audio=False)
    monkeypatch.setattr(layers_magi2, "TEXT_BUCKETS", (2048,))
    coarse = pipe(PROMPT2, seed=SEED, decode_audio=False)
    for key in ("preview_latent", "video_latent"):
        a, b = coarse[key], short[key]
        pcc = torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
        logger.info(f"bucket 2048 vs 768, 2 + 1 steps, {key}: PCC {pcc:.6f}, max diff {(a - b).abs().max():.4f}")
        assert torch.isfinite(a).all() and pcc > 0.98, (key, pcc)

    rc = pipe.refiner_config
    for name, prompt, result in (("refined", PROMPT, first), ("refined_2", PROMPT2, second)):
        refined, latent = result["video_latent"], result["preview_latent"]
        logger.info(f"{name}: refined latent {tuple(refined.shape)}, std {refined.std():.3f} / {latent.std():.3f}")
        assert tuple(refined.shape[2:]) == pipe.refiner_latent_shape(latent.shape[2]) and torch.isfinite(refined).all()
        frames = result["video"]
        assert frames.shape == (4 * refined.shape[2] - 3, rc.height, rc.width, 3), frames.shape
        out_dir = output_dir(tmp_path, name)
        write_video(frames, result["fps"], out_dir)
        mean = check_frames(frames, out_dir, prompt)
        assert mean >= CLIP_FLOOR, f"{name}: mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"


def sample_prompt(name: str) -> str:
    """A prompt of the reference repo's assets (MAGI2_CODE), written for its image of the same name."""
    with open(os.path.join(code_dir(), "assets", name)) as f:
        return f.read().strip()


def sample_image(name: str) -> str:
    return os.path.join(code_dir(), "assets", name)


def ref2vid_inputs(clip: int, n_images: int, square: bool = False, fits=None, frames_dir: str | None = None
                   ) -> tuple[str, dict]:  # fmt: skip
    """(prompt, images) of a reference-image clip: clip 1 the reference repo's sample 0 (its prompt, its image as
    <Figure 1>), clip 2 its sample 1; with more images the other sample (and repeats) as <Figure 2>, ... named in the
    prompt. Both samples are 16:9: every image gives the same latent size at either ref_image_type. `square`: 896 x 896
    crops instead (PIL images; each image another crop position), the largest "original" reference image. `fits`
    (prompt -> bool): the sample prompt's last lines dropped until the prompt fits. `frames_dir`: <Figure 3> on are
    its images in name order (frames of other MAGI-2 clips: other scenes) instead of repeats of the samples."""
    names = ["sample_000", "sample_001"] if clip == 1 else ["sample_001", "sample_000"]
    lines = sample_prompt(f"{names[0]}.txt").splitlines()
    suffix = ""
    if n_images > 1:
        others = ", ".join(f"<Figure {i}>" for i in range(2, n_images + 1))
        suffix = f" The scene also shows the characters and places of {others}."
    prompt = "\n".join(lines) + suffix
    while fits is not None and not fits(prompt) and len(lines) > 1:
        lines = lines[:-1]
        prompt = "\n".join(lines).rstrip() + suffix
    paths = [sample_image(f"{names[i % 2]}.jpeg") for i in range(min(n_images, 2) if frames_dir else n_images)]
    if frames_dir:
        extra = sorted(os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith((".jpeg", ".jpg")))
        assert len(extra) >= n_images - 2, f"{frames_dir}: {len(extra)} images, {n_images - 2} needed"
        paths += extra[: n_images - 2]
    if square:
        crops = []
        for i, path in enumerate(paths):
            img = Image.open(path).convert("RGB")
            side = min(img.size)
            x0 = (img.size[0] - side) * ((i // 2) % 3) // 2  # left, centre, right
            crops.append(img.crop((x0, 0, x0 + side, side)).resize((896, 896), Image.Resampling.LANCZOS))
        paths = crops
    return prompt, {f"<Figure {i + 1}>": p for i, p in enumerate(paths)}


def first_frame_pcc(frames: np.ndarray, image: str, pipe) -> float:
    """PCC of the first frame's luma with the reference image as the preview sees it (resized to the frame)."""
    c = pipe.config
    px = preprocess_image(image, c.ref_image_type, c.height, c.width)[:, :, 0]
    px = torch.nn.functional.interpolate(px, size=frames.shape[1:3], mode="bilinear").mean(1).flatten()
    f0 = torch.from_numpy(frames[0]).float().mean(-1).flatten()
    return torch.corrcoef(torch.stack([px, f0]))[0, 1].item()


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_magi2_images(mesh_device, tmp_path):
    """Reference images at the 1 s size (preview only), five calls on one pipeline: image-to-video (one image,
    "original") twice with prompts of one text bucket, then the first again (no new programs, the same latent), one
    image at "square", and two images (ref2vid). CLIP floor on each kind; frames and token counts checked."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=Magi2Config(seconds=TEST_SECONDS),
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"))  # fmt: skip
    counts = count_stage_programs(pipe, mesh_device)
    prompt, images = ref2vid_inputs(1, 1)
    tok = pipe._tokenizer()
    lengths = [tok([ensure_figure_tokens(p)], return_tensors="pt")["input_ids"].shape[1]
               for p in (prompt, prompt + " The camera holds still.")]  # fmt: skip
    assert len({text_slots(n) for n in lengths}) == 1, lengths

    def call(name, prompt, images, kind="original"):
        pipe.config.ref_image_type = kind
        pipe.timings = {}
        result = pipe(prompt, images=images, seed=SEED, refine=False, decode_audio=False)
        info = dict(pipe.run_info)
        logger.info(f"IMAGES {name}: {info}, programs {counts}, timings {pipe.timings}")
        log_dram(mesh_device, f"after {name}")
        frames = result["video"]
        assert frames.shape == (4 * result["video_latent"].shape[2] - 3, pipe.config.height, pipe.config.width, 3)
        hw = (20, 20) if kind == "square" else (30, 56)
        assert info["ref_images"] == len(images) and info["ref_image_tokens"] == [hw[0] * hw[1]] * len(images)
        n_ref = len(images) * (1 + hw[0] * hw[1])
        assert [n - t for n, t in zip(info["preview_tokens"], info["text_tokens"])] == [
            result["video_latent"][0, 0].numel() + 25 + n_ref
        ] * 2
        return result

    first = call("i2v", prompt, images)
    out_dir = output_dir(tmp_path, "i2v")
    write_video(first["video"], pipe.config.fps, out_dir)
    f0 = first_frame_pcc(first["video"], images["<Figure 1>"], pipe)
    logger.info(f"i2v: first frame vs <Figure 1> PCC {f0:.3f}")
    assert f0 > 0.5
    assert check_frames(first["video"], out_dir, prompt) >= CLIP_FLOOR_IMAGES
    call("i2v_2", prompt + " The camera holds still.", images)
    programs = mesh_device.num_program_cache_entries()
    third = call("i2v_3", prompt, images)
    assert mesh_device.num_program_cache_entries() == programs, "a prompt of the same bucket made new programs"
    assert torch.equal(first["video_latent"], third["video_latent"])

    square = call("i2v_square", prompt, images, "square")
    out_dir = output_dir(tmp_path, "i2v_square")
    write_video(square["video"], pipe.config.fps, out_dir)
    assert check_frames(square["video"], out_dir, prompt) >= CLIP_FLOOR_IMAGES

    prompt2, images2 = ref2vid_inputs(1, 2)
    two = call("ref2vid", prompt2, images2)
    out_dir = output_dir(tmp_path, "ref2vid")
    write_video(two["video"], pipe.config.fps, out_dir)
    assert check_frames(two["video"], out_dir, prompt2) >= CLIP_FLOOR_IMAGES
    assert not torch.equal(two["video_latent"], first["video_latent"])
    assert not [k for k in pipe.timings if k.endswith("_load_s")], "a later call loaded a model"


def _reference_scheduler_class():
    """sampler.FlowUniPCMultistepScheduler from $MAGI2_CODE. It needs only diffusers; the imports sampler.py makes for
    Magi2PreviewSampler (torch.distributed, the data proxy) are stubbed while it is imported, and sys.modules / sys.path
    are restored afterwards."""
    is_inference = lambda name: name == "inference" or name.startswith("inference.")  # noqa: E731
    saved_modules = {k: v for k, v in sys.modules.items() if is_inference(k)}
    saved_path = list(sys.path)
    sys.path.insert(0, code_dir())
    try:
        stub_module("inference.infra.distributed", psm=None)
        stub_module("inference.pipeline.preview_data_proxy", CFGConfig=None, Magi2DataProxy=None, ModelInput=None,
                SamplerInput=None)  # fmt: skip
        return importlib.import_module("inference.pipeline.sampler").FlowUniPCMultistepScheduler
    finally:
        sys.path[:] = saved_path
        for k in [k for k in sys.modules if is_inference(k)]:
            del sys.modules[k]
        sys.modules.update(saved_modules)


def test_scheduler_matches_reference():
    ref = _reference_scheduler_class()()
    ref.set_timesteps(100, device="cpu", shift=7.0)
    ours = flow_unipc_scheduler(7.0)
    set_flow_timesteps(ours, 100, 7.0)
    assert torch.equal(ref.timesteps.long(), ours.timesteps.long())
    assert torch.allclose(ref.sigmas.float(), ours.sigmas.float(), atol=1e-6)

    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 48, 4, 8, 8, generator=gen)
    noise = torch.randn(x0.shape, generator=gen)

    def model(x, t):
        return noise - x0 + 0.1 * torch.sin(x * 3 + float(t) / 100)

    xr, xo = noise.clone(), noise.clone()
    for tr, to in zip(ref.timesteps, ours.timesteps):
        xr = ref.step(model(xr, tr), tr, xr, return_dict=False)[0]
        xo = ours.step(model(xo, to), to, xo, return_dict=False)[0]
    diff = float((xr - xo).abs().max())
    logger.info(f"scheduler: 100-step trajectory max |ref - ours| {diff:.3e}")
    assert diff < 1e-4
