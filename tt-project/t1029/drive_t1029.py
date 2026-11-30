# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1029 device job: the dense 10Eros-Max v1.0 Turbo text clip of seed 6 with every tensor the torch reference
needs written to disk (from t1022's drive_t1022.py). A correctness dump: nothing is timed. Copied into the job's
tree snapshot for one broker job, removed after; never committed to the code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run1029.sh) with warmup=False, yuv420,
1344x768, 4 forwards, the bucketed path on t985's five-rung ladder, H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 for
every request (arm D: every forward dense at full resolution).
  1. `base`: seed 0 at 10 s, which compiles the programs, its audio decoded untraced; then the audio decode warmed
     and captured, in the order `warmup()` has.
  2. `dev10`: seed 6 at 10 s (243 frames), the clip the user looked at, with the dump.
  3. `dev4a`, `dev4b`: seed 6 at 4 s (107 frames), the length the CPU reference runs, twice (the first compiles the
     4 s rung, the second is warm: the two say whether the device repeats itself), audio decoded untraced.
The dump of a clip, <tag>.pt: the prompt embeddings as `_denoise` gets them (every device's copy when they differ)
and the text tags, the packed layout, both schedules, the starting video and audio rows, both after every forward
(read from the device state the loop's own final readback reads) and the final rows; <tag>.yuv.npy the decoded
frames before the export, <tag>.audio.npy the waveform, <tag>.mp4 the served export. A clip whose mp4 exists is
skipped, so a job resubmitted after a preempt resumes. A 4 s clip that fails is recorded (results.jsonl, `error`)
and the job still ends clean with what it has.
"""

from __future__ import annotations

import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import (
    EROS_MAX_V1_TURBO,
    LOWRES_STEPS_ENV,
    MiniMaxH3Pipeline,
    audio_latent_num_frames,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.tensor import local_device_to_torch
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1029_ROOT"])
DEADLINE = float(os.environ["T1029_DEADLINE"])
CASES = {case["seed"]: case for case in json.loads(Path(os.environ["T1029_CASES"]).read_text())}
JOB = os.environ.get("T1029_JOB", "")
SIZE = dict(height=768, width=1344, num_inference_steps=5)  # 4 forwards
LADDER = (21760, 33536, 48896, 76800, 120320)  # t985's
BASE_ENV = {"H3_SOL_ATTN": "0", LOWRES_STEPS_ENV: "0"}  # every forward dense at full resolution
SEED = 6
NEED, COLD = 40, 60  # seconds a warm request with its dump may take for the deadline check, and more for one that compiles
KEEP = ("low-res", "attention:", "packed sequence", "adaLN tables", "program cache misses", "captur", "warmed", "VAE decode profile")
DUMP = {}  # the clip being dumped: filled by the hooks while "on" is set


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _host(tensor):
    return tensor.detach().float().cpu().clone()


def _hook(pipeline):
    """`_denoise` gets the request's inputs and returns its final rows: record both, and the embeddings before the
    loop frees them."""
    denoise, encode = pipeline._denoise, pipeline.encode_prompt

    def encode_prompt(*args, **kwargs):
        embeds, tags = encode(*args, **kwargs)
        if DUMP.get("on"):
            DUMP["text_token_tags"] = tags.clone()
        return embeds, tags

    def hooked(transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *args, **kwargs):
        if DUMP.get("on"):
            copies = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(prompt_embeds)]
            same = all(c.shape == copies[0].shape and torch.equal(c, copies[0]) for c in copies[1:])
            DUMP.update(
                prompt_embeds=copies[0].clone(),
                prompt_embeds_devices=len(copies),
                prompt_embeds_same_on_every_device=same,
                prompt_embeds_shape=list(prompt_embeds.shape),
                start_video_rows=_host(video_rows),
                start_audio_rows=_host(audio_rows),
                num_condition_video_rows=int(layout.num_condition_video_rows),
                num_condition_audio_rows=int(layout.num_condition_audio_rows),
                sequence_length=int(layout.sequence_length),
                text_indices=layout.text_indices.clone(),
                video_indices=layout.video_indices.clone(),
                audio_indices=layout.audio_indices.clone(),
                token_tags=layout.token_tags.clone(),
                position_ids=layout.position_ids.clone(),
                sigmas=_host(scheduler.sigmas),
                audio_sigmas=_host(audio_scheduler.sigmas),
                timesteps=_host(scheduler.timesteps),
                audio_timesteps=_host(audio_scheduler.timesteps),
                step_coefficients=[float(scheduler.step_coefficient(i)) for i in range(len(scheduler.timesteps))],
                audio_step_coefficients=[float(audio_scheduler.step_coefficient(i)) for i in range(len(audio_scheduler.timesteps))],
                denoise_kwargs={k: repr(v)[:200] for k, v in kwargs.items() if k != "on_event"},
            )
            if not same:
                DUMP["prompt_embeds_all"] = copies
        out = denoise(transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *args, **kwargs)
        if DUMP.get("on"):
            DUMP.update(video_rows=_host(out[0]), audio_rows=_host(out[1]))
        return out

    pipeline.encode_prompt, pipeline._denoise = encode_prompt, hooked


def _gen(pipeline, mesh_device, seed, num_frames, dump):
    lines, steps, sparse = [], [], []
    DUMP.clear()
    DUMP.update(on=dump, video_after=[], audio_after=[])

    def on_event(event):
        if type(event).__name__ != "DenoiseStep":
            return
        steps.append(float(event.sigma))
        try:
            sol = pipeline._transformer.transformer_blocks[-1].attn._sol
            sparse.append(bool(sol["on"] and not sol["dense_step"]))  # the attention's own test for the sparse op
        except Exception as e:
            sparse.append(repr(e)[:80])
        if dump:  # the device state after this forward's Euler step, read as the loop's final readback reads it
            v, a = DUMP["start_video_rows"], DUMP["start_audio_rows"]
            nv, na = v.shape[0] - DUMP["num_condition_video_rows"], a.shape[0] - DUMP["num_condition_audio_rows"]
            DUMP["video_after"].append(local_device_to_torch(pipeline._tt_video.value).reshape(-1, v.shape[-1])[:nv].float().clone())
            DUMP["audio_after"].append(local_device_to_torch(pipeline._tt_audio.value).reshape(-1, a.shape[-1])[:na].float().clone())

    sink = logger.add(lambda m: lines.append(m.record["message"][:300]), level="INFO",
                      filter=lambda r: any(k in r["message"] for k in KEEP))
    before = mesh_device.num_program_cache_entries()
    error = out = None
    try:
        out = pipeline(CASES[seed]["video_prompt"], seed=seed, on_event=on_event, num_frames=num_frames, **SIZE)
    except Exception as e:  # recorded, then raised or kept by the caller
        error = e
        logger.error(f"t1029 request failed: {traceback.format_exc()[-3000:]}")
    finally:
        logger.remove(sink)
        DUMP["on"] = False
    rec = {
        "seed": seed, "num_frames": num_frames, "forwards": len(steps), "step_sigmas": steps, "sparse": sparse,
        "programs_added": mesh_device.num_program_cache_entries() - before,
        "sol_schedule": repr(pipeline._sol_schedule), "log": lines[:60],
    }
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:600]
    return out, rec, error


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1029(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    os.environ.update(BASE_ENV)
    stopped, failed = [], []

    def write(name, rec):
        rec.update(job=JOB, utc=time.strftime("%F %T", time.gmtime()))
        with (ROOT / name).open("a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info(f"t1029 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")

    def fits(tag, need):
        if not stopped and time.time() + need > DEADLINE:
            stopped.append(f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s")
            logger.warning(f"t1029 {stopped[0]}")
        return not stopped

    def clip(tag, seed, num_frames, need, dump=True, must=True):
        """One request; with `dump`, its tensors, frames, sound and mp4 under <tag>.*. None once the job's time no
        longer holds it or, for a clip that need not succeed, when it failed."""
        if dump and (ROOT / f"{tag}.mp4").exists():
            logger.info(f"t1029 {tag}: on disk, skipped")
            return True
        if not fits(tag, need):
            return None
        out, rec, error = _gen(pipeline, mesh_device, seed, num_frames, dump)
        rec.update(tag=tag)
        if error is not None and dump and DUMP.get("video_rows") is not None:
            # the denoise ended and a later stage failed (job 545: the 4 s audio decode): keep the latents
            data = {k: v for k, v in DUMP.items() if k != "on"}
            data.update(tag=tag, seed=seed, num_frames=num_frames, prompt=CASES[seed]["video_prompt"], job=JOB, error=rec["error"])
            torch.save(data, ROOT / f"{tag}.tmp.pt")
            os.replace(ROOT / f"{tag}.tmp.pt", ROOT / f"{tag}.err.pt")
        if error is None and dump:
            data = {k: v for k, v in DUMP.items() if k != "on"}
            data.update(tag=tag, seed=seed, num_frames=num_frames, prompt=CASES[seed]["video_prompt"], job=JOB,
                        fps=float(out.fps), sampling_rate=int(out.sampling_rate), video_format=out.video_format)
            torch.save(data, ROOT / f"{tag}.tmp.pt")
            os.replace(ROOT / f"{tag}.tmp.pt", ROOT / f"{tag}.pt")
            yuv = out.video if isinstance(out.video, np.ndarray) else torch.as_tensor(out.video).cpu().numpy()
            np.save(ROOT / f"{tag}.yuv.npy", yuv)
            np.save(ROOT / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            export_video_audio_yuv(out.video, str(ROOT / f"{tag}.tmp.mp4"), fps=out.fps,
                                   audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
            os.replace(ROOT / f"{tag}.tmp.mp4", ROOT / f"{tag}.mp4")  # the mp4 marks the clip as kept
            rec.update(yuv_shape=list(yuv.shape), yuv_dtype=str(yuv.dtype), text_tokens=int(DUMP["text_token_tags"].shape[0]),
                       prompt_embeds_shape=DUMP["prompt_embeds_shape"], sequence_length=DUMP["sequence_length"],
                       embeds_same_on_every_device=DUMP["prompt_embeds_same_on_every_device"])
        del out
        DUMP.clear()
        write("results.jsonl", rec)
        if error is not None:
            if must:
                raise error
            failed.append(f"{tag}: {rec['error']}")
            return None
        return True

    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    _hook(pipeline)
    write("setup.jsonl", {
        "kind": "load", "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
        "sol_preset": pipeline._sol_preset(), "sol_schedule": repr(pipeline._requested_sol_schedule()),
        "trace_denoise": pipeline.trace_denoise, "trace_audio": pipeline.trace_audio,
        "ladder": list(pipeline.bucket_ladder), "default_requests": pipeline.lowres_default_requests(),
        "video_shift": getattr(pipeline, "video_shift", None), "audio_shift": getattr(pipeline, "audio_shift", None),
        "env": BASE_ENV,
    })
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    # dense: no low-res first stage and no Sol-Attn schedule for any request of this process
    assert pipeline.lowres_default_requests() == [] and pipeline._requested_sol_schedule() is None

    # 1. a server's own full-resolution warm request, its audio decoded untraced; then the audio decode, eager and
    # only then captured: warmup()'s order and its flags, for the 10 s length.
    channels = pipeline.audio_config["latent_channels"]
    pipeline._audio_warm_inputs = lambda: [torch.zeros(2, channels, audio_latent_num_frames(243))]
    trace_audio = pipeline.trace_audio
    captured = False
    if not (ROOT / "dev10.mp4").exists():
        pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
        try:
            clip("base", 0, 243, NEED + 2 * COLD, dump=False)
            if trace_audio and fits("audio warm", COLD):
                pipeline._warm_audio_decode()
        finally:
            pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False
        if trace_audio and not stopped:
            pipeline._capture_audio(trace_audio)
            captured = True
            write("setup.jsonl", {"kind": "audio", "trace_audio": trace_audio})
        # 2. the clip the user looked at
        clip("dev10", SEED, 243, NEED)

    # 3. the reference's length, twice; the audio decode's trace is of the 10 s length, so these decode untraced.
    # An untraced decode raises while a trace of another length is live (job 545, 'release audio traces before
    # eager warmup'): release the audio traces this process captured first. A rerun skips steps 1-2 and holds none.
    if captured and pipeline._audio_decoder is not None:
        pipeline._audio_decoder.release_trace()
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    try:
        if clip("dev4a", SEED, 107, NEED + 2 * COLD, must=False):
            clip("dev4b", SEED, 107, NEED, must=False)
    finally:
        pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False

    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n" + "".join(f"failed {f}\n" for f in failed))
        logger.info(f"t1029 done, failed: {failed or 'none'}")
