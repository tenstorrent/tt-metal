# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 lossy speedups at the production size (10 s clip): each candidate setting (step caching, fewer steps, ...)
against the uncached 100-step run of the same precision, prompt and seed, in one process.

Per candidate a line "LOSSY RESULT {json}" (also appended to $MAGI2_OUTPUT/results.jsonl): its stage times, the
baseline's steady times, PSNR and PCC of the frames and latents against the baseline's, CLIP, the audio's PCC and
lag against the baseline's and the audio-to-motion offset of both, and the mp4 (with audio). The baseline runs first
(it also loads and compiles) and, with MAGI2_LOSSY_TIME=1 (default), again at the end for its steady time.

Candidates: MAGI2_CANDIDATES, comma-separated; each a name of CANDIDATES or several joined by "+" (combined). Opt-in: MAGI2_FULL_SIZE=1; time at 160 W.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.magi2.pipeline_magi2 import SPEED_PRESETS, Magi2Config, Magi2Pipeline, Magi2RefinerConfig
from models.tt_dit.pipelines.magi2.step_cache_magi2 import PreviewCacheConfig
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, checkpoint_dir
from models.tt_dit.tests.models.magi2.test_performance_magi2 import MESH_PRODUCTION, RUN_PARTS
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
    SEED,
    check_frames,
    count_stage_programs,
    log_dram,
    output_dir,
    write_video,
)
from models.tt_dit.utils.dbcache import DBCacheConfig

pytestmark = FULL_SIZE


def _cache(**kw) -> PreviewCacheConfig:
    audio = kw.pop("audio", None)
    return PreviewCacheConfig(DBCacheConfig(**kw), audio_residual_diff_threshold=audio)


# name -> Magi2Config overrides
CANDIDATES = {
    "base": {},
    # step caching: see _cache_candidate
    # fewer preview steps
    "s70": {"num_inference_steps": 70},
    "s50": {"num_inference_steps": 50},
    # a guidance interval: the unconditional sequence on every k-th preview step (after w steps with it)
    **{f"g{k}_w{w}": {"uncond_interval": k, "uncond_warmup": w} for k in (2, 3, 4) for w in (0, 10, 20)},
    # the refiner: its unconditional forward on the first n steps only (0: none), fewer steps
    **{f"ru{n}": {"refiner": {"uncond_steps": n}} for n in (0, 1, 2, 3)},
    **{f"rs{n}": {"refiner": {"num_inference_steps": n}} for n in (1, 2, 3, 4)},
    **{f"rs{n}_ru0": {"refiner": {"num_inference_steps": n, "uncond_steps": 0}} for n in (1, 2, 3, 4)},
}


_CACHE_KEYS = {"w": "max_warmup_steps", "mc": "max_continuous_cached_steps", "t": "taylorseer_order",
               "f": "Fn_compute_blocks", "b": "Bn_compute_blocks", "m": "max_cached_steps"}  # fmt: skip


def _cache_candidate(name: str) -> dict | None:
    """Step caching from its name: "c<threshold>" then "_<key><value>" fields, keys w (warmup steps), mc (most cached
    steps in a row), t (TaylorSeer order), f / b (leading / trailing layers always computed), m (most cached steps),
    a (audio threshold); e.g. "c0.05_w10_mc2_t0_b2". Defaults: DBCacheConfig's."""
    m = re.fullmatch(r"c([0-9.]+)((?:_[a-z]+[0-9.]+)*)", name)
    if m is None:
        return None
    kw, audio, tail = {"residual_diff_threshold": float(m.group(1))}, None, 0
    for key, value in re.findall(r"_([a-z]+)([0-9.]+)", m.group(2)):
        if key == "a":
            audio = float(value)
        elif key == "x":
            kw["max_accumulated_residual_diff_threshold"] = float(value)
        elif key == "e":
            tail = int(value)
        else:
            kw[_CACHE_KEYS[key]] = int(value)
    if tail:  # the last `tail` of the 100 steps always computed (a steps mask; the others gated as usual)
        w = kw.get("max_warmup_steps", 4)
        kw["steps_computation_mask"] = (1,) * w + (0,) * (100 - w - tail) + (1,) * tail
    return {"preview_cache": _cache(**kw, audio=audio)}


def _settings(names: str, mode: str) -> dict:
    """The overrides of '+'-joined candidate names, merged (e.g. "c0.05_w10_mc2_t0+ru0"); a speed preset's name
    (SPEED_PRESETS) gives its settings for `mode`."""
    out = {"refiner": {}}
    for name in names.split("+"):
        if name in SPEED_PRESETS:
            spec = dict(SPEED_PRESETS[name][mode])
        else:
            spec = dict(CANDIDATES[name]) if name in CANDIDATES else _cache_candidate(name)
        if spec is None:
            raise KeyError(f"unknown candidate {name}")
        out["refiner"].update(spec.pop("refiner", {}))
        out.update(spec)
    mask = getattr(out.get("preview_cache"), "dbcache", None)
    steps = out.get("num_inference_steps", Magi2Config.num_inference_steps)
    if mask is not None and mask.steps_computation_mask is not None:
        assert len(mask.steps_computation_mask) == steps, "the 'e' steps mask assumes 100 preview steps"
    return out


def psnr_pcc(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor, peak: float | None = 255.0) -> dict:
    """PSNR (dB; against `peak`, or the reference's range) and PCC of a against reference b, frame by frame on
    the host (a whole refined video is 1.5 GB)."""
    a, b = torch.as_tensor(np.asarray(a)), torch.as_tensor(np.asarray(b))
    assert a.shape == b.shape, (a.shape, b.shape)
    se, n, sums = 0.0, 0, torch.zeros(5, dtype=torch.float64)
    for x, y in zip(a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)):
        x, y = x.double(), y.double()
        se += float((x - y).pow(2).sum())
        n += x.numel()
        sums += torch.stack([x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])
    sx, sy, sxx, syy, sxy = sums.tolist()
    cov = sxy - sx * sy / n
    pcc = cov / max(((sxx - sx * sx / n) * (syy - sy * sy / n)) ** 0.5, 1e-30)
    if peak is None:
        peak = float(b.double().max() - b.double().min())
    mse = se / n
    return {"psnr": round(10 * np.log10(peak**2 / mse), 2) if mse > 0 else float("inf"), "pcc": round(pcc, 5)}


def _envelope(audio: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """RMS of the mono signal in windows of 1 / rate s."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    w = int(round(sr / rate))
    n = len(mono) // w
    return np.sqrt((mono[: n * w].reshape(n, w) ** 2).mean(axis=1))


def _best_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    """The lag (samples; positive: a is late) with the largest normalised cross-correlation, and that correlation."""
    a, b = (a - a.mean()) / (a.std() + 1e-12), (b - b.mean()) / (b.std() + 1e-12)
    best = (0, -2.0)
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[: len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        c = float((x * y).mean()) if len(x) else -2.0
        if c > best[1]:
            best = (lag, c)
    return best


def audio_lag_ms(audio: np.ndarray, ref: np.ndarray, sr: int) -> dict:
    """The candidate's audio envelope against the baseline's (100 Hz): lag (ms) and correlation."""
    a, b = _envelope(audio, sr, 100.0), _envelope(ref, sr, 100.0)
    n = min(len(a), len(b))
    lag, c = _best_lag(a[:n], b[:n], 20)
    return {"lag_ms": lag * 10, "env_corr": round(c, 4)}


def av_offset_ms(frames: np.ndarray, audio: np.ndarray, fps: float, sr: int) -> dict:
    """Audio envelope against the frames' motion energy (mean |frame difference|, at the frame rate): the best lag
    (ms; positive: the sound comes after the motion) within 0.5 s, and its correlation."""
    small = frames[:, ::8, ::8].astype(np.float32).mean(axis=-1)
    motion = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    env = _envelope(audio, sr, fps)[1 : 1 + len(motion)]
    n = min(len(env), len(motion))
    lag, c = _best_lag(env[:n], motion[:n], int(round(0.5 * fps)))
    return {"offset_ms": round(lag * 1000 / fps), "corr": round(c, 4)}


def _prompt_file(name: str) -> str:
    with open(os.path.join(os.path.dirname(__file__), "prompts", name)) as f:
        return f.read().strip()


# text-to-video review inputs: live-action prompts with fine detail (faces, hands, water, lights), then the tests' own
REVIEW_PROMPTS = [
    f"review_{n}.txt"
    for n in ("chef", "city_rain", "waves", "speaker", "cat", "mountain_car", "drummer", "fireworks")
] + ["fox_t2v.txt", "lighthouse_t2v.txt"]
# image-to-video review inputs: real photographs in the repo, each with a plain live-action prompt (prompts/i2v_*)
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
_IMAGENET = "models/demos/vision/classification/resnet50/ttnn_resnet/demo/images/ILSVRC2012_val_000"
REVIEW_IMAGES = [
    ("turnstiles", _IMAGENET + "40016_n04501370.JPEG"),
    ("tandem", _IMAGENET + "40027_n02835271.JPEG"),
    ("sports_car", _IMAGENET + "40009_n04285008.JPEG"),
    ("ship", _IMAGENET + "40013_n03947888.JPEG"),
    ("bears", _IMAGENET + "40005_n02132136.JPEG"),
    ("collie", _IMAGENET + "40015_n02106030.JPEG"),
    ("hay_field", _IMAGENET + "40001_n07802026.JPEG"),
    ("frozen_lake", _IMAGENET + "40012_n09332890.JPEG"),
    ("scarf", _IMAGENET + "40011_n04325704.JPEG"),
    ("dog_lawn", "models/experimental/retinanet/resources/dog_800x800.jpg"),
]


def _inputs(mode: str, index: int):
    """(prompt, images) of review input `index`."""
    if mode == "t2v":
        return _prompt_file(REVIEW_PROMPTS[index]), None
    if mode != "i2v":
        raise ValueError(mode)
    name, image = REVIEW_IMAGES[index]
    return _prompt_file(f"i2v_{name}.txt"), {"<Figure 1>": os.path.join(_REPO, image)}


def side_by_side(base_mp4: str, mp4: str, out: str, labels: tuple[str, str]) -> None:
    """base_mp4 (left) and mp4 (right) in one video, each labelled, with mp4's audio."""
    import subprocess

    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    def label(text: str) -> str:
        return f"drawtext=text='{text}':x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8"

    graph = f"[0:v]{label(labels[0])}[a];[1:v]{label(labels[1])}[b];[a][b]hstack=inputs=2[v]"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", base_mp4, "-i", mp4, "-filter_complex", graph, "-map", "[v]",
           "-map", "1:a:0", "-c:v", "libx264", "-crf", "18", "-c:a", "copy", out]  # fmt: skip
    if subprocess.run(cmd).returncode != 0:  # an ffmpeg without drawtext: unlabelled (the file name says which)
        graph = "[0:v][1:v]hstack=inputs=2[v]"
        cmd[cmd.index("-filter_complex") + 1] = graph
        subprocess.run(cmd, check=True)


@MESH_PRODUCTION
@pytest.mark.timeout(900)
@pytest.mark.parametrize("index", range(10), ids=[f"p{i}" for i in range(10)])
@pytest.mark.parametrize("refine", [True, False], ids=["refine", "preview"])
@pytest.mark.parametrize("mode", ["t2v", "i2v"])
@pytest.mark.parametrize("precision", ["low_precision", "lossless"])
def test_lossy_candidates(mesh_device, precision, mode, refine, index, tmp_path):
    names = [n for n in os.environ.get("MAGI2_CANDIDATES", "c0.05_w4_mc2_t0").split(",") if n and n != "base"]
    timed = os.environ.get("MAGI2_LOSSY_TIME", "1") == "1"
    base_cfg, base_rcfg = Magi2Config(), Magi2RefinerConfig()
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=base_cfg,
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"),
                         low_precision=precision == "low_precision")  # fmt: skip
    count_stage_programs(pipe, mesh_device, dram=True)  # logs the DRAM use after each stage
    prompt, images = _inputs(mode, index)
    tag = f"{mode}-{precision}-{'refine' if refine else 'preview'}-p{index}"
    results_path = os.path.join(os.environ.get("MAGI2_OUTPUT") or str(tmp_path), "results.jsonl")

    def run(name: str) -> tuple[dict, dict]:
        spec = _settings(name, mode)
        pipe.refiner_config = dataclasses.replace(base_rcfg, **spec.pop("refiner"))
        pipe.config = dataclasses.replace(base_cfg, **spec)
        pipe.timings = {}
        programs = mesh_device.num_program_cache_entries()
        try:
            result = pipe(prompt, images=images, seed=SEED, refine=refine)
        except BaseException:
            pipe.config, pipe.refiner_config = base_cfg, base_rcfg
            raise
        info = {"timings": dict(pipe.timings), "run_info": dict(pipe.run_info),
                "new_programs": mesh_device.num_program_cache_entries() - programs}  # fmt: skip
        log_dram(mesh_device, f"after {name}")
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        info["dram_gib"] = {"used": round(view.total_bytes_allocated_per_bank * view.num_banks / 2**30, 3),
                            "largest_free": round(view.largest_contiguous_bytes_free_per_bank * view.num_banks / 2**30, 3)}  # fmt: skip
        return result, info

    def record(name: str, result: dict, info: dict, ref: dict | None, base_t: dict | None) -> None:
        out_dir = output_dir(tmp_path, f"lossy_{tag}_{name}")
        write_video(result["video"], result["fps"], out_dir, result["audio"], result["audio_sample_rate"])
        # the latents, for comparisons across runs (e.g. low precision against lossless)
        torch.save({k: result[k] for k in ("video_latent", "audio_latent", "preview_latent") if k in result},
                   os.path.join(out_dir, "latents.pt"))  # fmt: skip
        t = info["timings"]
        line = {"config": name, "tag": tag, "mode": mode, "precision": precision, "refine": refine,
                "settings": {k: str(v) for k, v in _settings(name, mode).items()},
                "run_s": round(sum(t.get(k, 0.0) for k in RUN_PARTS), 2),
                "preview_s": round(t["preview_denoise_s"], 2), "refiner_s": round(t.get("refiner_denoise_s", 0.0), 2),
                "steps": pipe.config.num_inference_steps, "refiner_steps": pipe.refiner_config.num_inference_steps,
                "forwards": info["run_info"].get("preview_forwards"), "cache": info["run_info"].get("preview_cache"),
                "new_programs": info["new_programs"],
                "dram_gib": info["dram_gib"], "timings": t,
                "clip_score": round(check_frames(result["video"], out_dir, prompt), 2),
                "av": av_offset_ms(result["video"], result["audio"], result["fps"], result["audio_sample_rate"]),
                "mp4": os.path.join(out_dir, "magi2_t2v_av.mp4")}  # fmt: skip
        if ref is not None:
            sbs_dir = output_dir(tmp_path, "side_by_side")
            sbs = os.path.join(sbs_dir, f"{tag}_{name}.mp4")
            side_by_side(os.path.join(output_dir(tmp_path, f"lossy_{tag}_base"), "magi2_t2v_av.mp4"),
                         line["mp4"], sbs, ("base 100 steps uncached", name.replace(":", " ")))  # fmt: skip
            line["side_by_side"] = sbs
            line["frames"] = psnr_pcc(result["video"], ref["video"])
            line["video_latent"] = psnr_pcc(result["video_latent"], ref["video_latent"], peak=None)
            line["audio_latent"] = psnr_pcc(result["audio_latent"], ref["audio_latent"], peak=None)
            line["audio"] = {**psnr_pcc(result["audio"], ref["audio"], peak=2.0),
                             **audio_lag_ms(result["audio"], ref["audio"], result["audio_sample_rate"])}  # fmt: skip
        if base_t is not None:
            line["base_run_s"] = round(sum(base_t.get(k, 0.0) for k in RUN_PARTS), 2)
            line["speedup"] = round(line["base_run_s"] / line["run_s"], 3)
        logger.info(f"LOSSY RESULT {json.dumps(line)}")
        with open(results_path, "a") as f:
            f.write(json.dumps(line) + "\n")

    ref, ref_info = run("base")  # loads and compiles; the reference outputs
    keep = {k: ref[k] for k in ("video", "video_latent", "audio_latent", "audio")}
    record("base", ref, ref_info, None, None)
    outs = []
    for name in names:
        result, info = run(name)
        record(name, result, info, keep, None)
        outs.append((name, info))
        del result
    if timed:
        _, steady = run("base")
        logger.info(f"LOSSY BASE STEADY {tag} {json.dumps(steady['timings'])}")
        for name, info in outs:
            t = info["timings"]
            run_s = sum(t.get(k, 0.0) for k in RUN_PARTS)
            base_s = sum(steady["timings"].get(k, 0.0) for k in RUN_PARTS)
            logger.info(f"LOSSY SPEEDUP {tag} {name}: {run_s:.1f} s vs base {base_s:.1f} s = {base_s / run_s:.3f}x "
                        f"(preview {t['preview_denoise_s']:.1f} vs {steady['timings']['preview_denoise_s']:.1f} s)")  # fmt: skip
    pipe.config, pipe.refiner_config = base_cfg, base_rcfg


@MESH_PRODUCTION
@pytest.mark.timeout(7200)
def test_lossy_setup(mesh_device):
    """Loads every model once, writing the DiT tensor caches and the text encoder's weight cache on a node that lacks
    them (a cold load takes longer than test_lossy_candidates allows); quick on a warm node."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    pipe.load(refine=True, images=True)
    logger.info(f"LOSSY SETUP loads {json.dumps(pipe.timings)}")


def test_compare_latents():
    """Host only: PSNR / PCC of saved latents (latents.pt of test_lossy_candidates runs), pairs from
    MAGI2_COMPARE "a.pt,b.pt;c.pt,d.pt" (a against reference b), logged as "LOSSY COMPARE"."""
    pairs = [p.split(",") for p in os.environ.get("MAGI2_COMPARE", "").split(";") if p]
    if not pairs:
        pytest.skip("set MAGI2_COMPARE")
    for a, b in pairs:
        la, lb = torch.load(a), torch.load(b)
        line = {k: psnr_pcc(la[k], lb[k], peak=None) for k in la if k in lb}
        logger.info(f"LOSSY COMPARE {a} vs {b}: {json.dumps(line)}")


# Floors of test_speed_preset_guard (the fastest preset against the reference sampler, low precision, preview only, the
# chef prompt): measured frames PCC 0.97 / audio PCC 0.78-0.89 / lag 0 / CLIP within 0.3; the floors leave room for
# the run-to-run divergence an unrelated change brings (low precision itself is PCC 0.80 from lossless).
GUARD_FLOORS = {"frames_pcc": 0.90, "audio_pcc": 0.60, "audio_lag_ms": 40, "clip_drop": 1.5}


@MESH_PRODUCTION
@pytest.mark.timeout(900)
def test_speed_preset_guard(mesh_device, tmp_path):
    """The "fastest" speed preset on one review input (t2v p0, low precision, preview only) against the reference
    sampler: frames PCC, audio PCC and lag and CLIP above GUARD_FLOORS, and its second call builds no program."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"), low_precision=True)  # fmt: skip
    prompt, _ = _inputs("t2v", 0)
    out = {}
    for name, preset in (("warm", "fastest"), ("base", None), ("fastest", "fastest")):
        pipe.speed_preset = preset
        programs = mesh_device.num_program_cache_entries()
        out[name] = pipe(prompt, seed=SEED, refine=False)
        out[name]["new_programs"] = mesh_device.num_program_cache_entries() - programs
        out[name]["run_info"] = dict(pipe.run_info)
    base, fast = out["base"], out["fastest"]
    clips = {k: check_frames(out[k]["video"], output_dir(tmp_path, f"guard_{k}"), prompt) for k in ("base", "fastest")}
    frames = psnr_pcc(fast["video"], base["video"])
    audio = {**psnr_pcc(fast["audio"], base["audio"], peak=2.0),
             **audio_lag_ms(fast["audio"], base["audio"], fast["audio_sample_rate"])}  # fmt: skip
    line = {"frames": frames, "audio": audio, "clip": clips, "new_programs": fast["new_programs"],
            "computed": fast["run_info"]["preview_cache"]["pair"]["computed"]}  # fmt: skip
    logger.info(f"LOSSY GUARD {json.dumps(line)}")
    f = GUARD_FLOORS
    assert fast["new_programs"] == 0, line
    assert frames["pcc"] >= f["frames_pcc"], line
    assert audio["pcc"] >= f["audio_pcc"] and abs(audio["lag_ms"]) <= f["audio_lag_ms"], line
    assert clips["fastest"] >= clips["base"] - f["clip_drop"], line
