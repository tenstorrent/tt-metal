"""Task #1161: the LightX2V text clip with the authors' prompt embeddings, on the device.

One blx04 broker job on the tree and switches of task #1124's lx.d twin (ltx-rt 3159993419c8 with every speed default
of ours switched back: run1161.sh), one model load, clip c4 seed 42 at 448x256, 124 frames, 4 forwards, from the start
noise of reference r3 (the authors' code on CPU). Plan tokens:
  c4-s42-own   the device's own prompt encode: the control (job 225's clip again)
  c4-s42-auth  the first rows of the device's encode replaced by the prompt_embeds the authors' code made on CPU in
               fp32 (ref-r3/text-state.pt), uploaded the way the prompt-reuse path uploads its host copy
Kept per clip, beside what drive_t1124.py keeps: the prompt encode as every device holds it, with token ids and tags
(.emb.pt), the refined text rows prepare_static_sources left for the source table (.refined.pt) and the audio rows
after each forward (.afwd.pt). From tt-project/t1124/drive_t1124.py. Copied into the tree for one broker job and
removed after; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import torch

import ttnn
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1161_ROOT"])
DEADLINE = float(os.environ["T1161_DEADLINE"])
LABEL = os.environ["T1161_LABEL"]
JOB = os.environ.get("T1161_JOB", "")
TREE = os.environ.get("T1161_SHA", "")
COLLECT = os.environ.get("T1161_COLLECT") == "1"
LORA = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
VIDEO_SHIFT, AUDIO_SHIFT, FORWARDS = 6.0, 3.0, 4
WIDTH, HEIGHT, FRAMES = 448, 256, 124
D = Path("/home/smarton/fasth3/data/t1124")
REF = D / "ref-r3"
TIMES = ROOT / "times.json"
KEEP = ("packed sequence", "adaLN tables", "attention: ", "ignored", "low-res", "lowres", "LoFi", "fidelity", "turbo adapter",
        "step cache", "skipped", "canvas", "Sol", "presentation tokens", "prompt encode")


def clip_of(token):
    m = re.fullmatch(r"c4-s42-(own|auth)", token)
    assert m and LABEL == "lx.d", f"plan token {token!r} under {LABEL}"
    return {"name": f"{LABEL}-{token}", "token": token, "arm": m.group(1), "seed": 42, "prompt": (D / "c4-prompt.txt").read_text().strip()}


def plan():
    out = [clip_of(t) for t in os.environ.get("T1161_PLAN", "").split(",") if t]
    assert out and len({c["name"] for c in out}) == len(out), "empty plan or a token twice"
    return out


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _times():
    return json.loads(TIMES.read_text()) if TIMES.exists() else {}


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _host_tensor(x):
    if not isinstance(x, torch.Tensor):
        x = pm.local_device_to_torch(x)
    return x.detach().float().cpu().clone()


def _all_devices(x):
    """Every device's copy of a device tensor, equal copies kept once: the copies and each device's index into them."""
    unique, index = [], []
    for part in ttnn.get_device_tensors(x):
        part = ttnn.to_torch(part).detach().float().cpu()
        k = next((i for i, u in enumerate(unique) if u.shape == part.shape and torch.equal(u, part)), None)
        if k is None:
            unique.append(part.clone())
            k = len(unique) - 1
        index.append(k)
    return {"unique": unique, "index": index, "shape": list(x.shape)}


def _sha(x):
    return hashlib.sha256(x.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _same_noise(out, patch_size):
    """The request's start noise is the reference's saved one: checked, and replaced when it differs."""
    cond, video, audio = out
    rv = pm.patchify_video_latents(torch.load(REF / "noise-video.pt", weights_only=True).float(), patch_size)
    ra = torch.load(REF / "noise-audio.pt", weights_only=True).float()
    assert rv.shape == video.shape and ra.shape == audio.shape, f"noise layouts {list(rv.shape)} {list(video.shape)} {list(ra.shape)} {list(audio.shape)}"
    equal = torch.equal(rv, video.float()) and torch.equal(ra, audio.float())
    note = {"reference": REF.name, "video": _sha(video), "audio": _sha(audio), "ref_video": _sha(rv), "ref_audio": _sha(ra),
            "result": "equal" if equal else "replaced by the reference's"}
    return (cond, rv.to(video.dtype), ra.to(audio.dtype)), note


def _render(pipeline, c, req):
    name = c["name"]
    req.clear()
    req["clip"] = c
    steps, lines, dumps, adumps = [], [], [], []
    t = time.perf_counter()

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep":
            steps.append(time.perf_counter())
            _append("progress.jsonl", {"name": name, "step": len(steps), "sigma": float(getattr(ev, "sigma", float("nan")))})
            try:  # the rows after this forward, beside the reference's forwardNN.pt
                dumps.append(_host_tensor(pipeline._tt_video.value))
                adumps.append(_host_tensor(pipeline._tt_audio.value))
            except Exception as e:  # noqa: BLE001
                req["dump_error"] = f"{type(e).__name__}: {e}"[:300]

    sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
    try:
        out = pipeline(c["prompt"], seed=c["seed"], on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH, num_inference_steps=FORWARDS + 1)
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        frames = np.ascontiguousarray(video)
    finally:
        logger.remove(sink)
    end = time.perf_counter()
    noise = req.get("noise", {})
    rec = {
        "name": name, "token": c["token"], "arm": c["arm"], "case": "c4", "kind": "text", "seed": c["seed"], "forwards": len(steps),
        "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT, "size": f"{WIDTH}x{HEIGHT}", "frames": FRAMES,
        "prompt_sha256": hashlib.sha256(c["prompt"].encode()).hexdigest()[:12], "prompt_chars": len(c["prompt"]), "adapter": LORA,
        "noise": noise, "noise_draws": req.get("draws", 0), "video_sigmas": req.get("video_sigmas"), "audio_sigmas": req.get("audio_sigmas"),
        "prompt_encode": req.get("prompt"), "refined": req.get("refined"), "decode_geometry": req.get("decode_geometry"),
        "errors": {k: req[k] for k in ("dump_error", "rows_error", "prompt_error", "refined_error") if k in req},
        "render_s": round(end - t, 3), "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "tree": TREE,
        "pipeline": type(pipeline).__name__, "switches": _switches(), "lines": lines[:60],
        "warnings": [w for w in (None if len(steps) == FORWARDS else f"{len(steps)} forwards",
                                 None if noise.get("result") in ("equal", "replaced by the reference's") else f"noise: {noise.get('result')}",
                                 None if c["arm"] == "own" or (req.get("prompt") or {}).get("fed") else "the authors' embeddings were not fed") if w],
        "sampling_rate": int(out.sampling_rate), "fps": float(out.fps), "raw": {"shape": list(frames.shape), "dtype": str(frames.dtype)},
    }
    frames.tofile(ROOT / f"{name}.yuv")
    wave = out.audio[0]
    np.save(ROOT / f"{name}.aud.npy", wave.detach().cpu().float().numpy() if hasattr(wave, "detach") else np.asarray(wave, dtype=np.float32))
    torch.save(dumps, ROOT / f"{name}.fwd.pt")
    torch.save(adumps, ROOT / f"{name}.afwd.pt")
    _append("renders.jsonl", rec)
    tmp = ROOT / f"{name}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{name}.json")  # the record marks the clip as kept
    logger.info(f"T1161 clip {name}: {rec['render_s']} s, {len(steps)} forwards, noise {noise.get('result')}, prompt {rec['prompt_encode']}, warnings {rec['warnings'] or 'none'}, errors {rec['errors'] or 'none'}")
    return end - t


def _run(mesh_device):
    todo = [c for c in plan() if not (ROOT / f"{c['name']}.json").exists()]
    if not todo:
        return
    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
        vae_output_type="yuv420", warmup=False, lora_path=LORA, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3), "tree": TREE, "pipeline": type(pipeline).__name__,
                            "dit_weight_mode": pipeline._dit_weight_mode(), "switches": _switches()})
    logger.info(f"T1161 loaded in {time.perf_counter() - t0:.1f} s ({_left():.0f} s left)")

    req = {}
    draw0, build0, decode0, encode0 = pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video, pipeline._encode_request_prompt
    static0 = MiniMaxH3Transformer3DModel.prepare_static_sources

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["draws"] = req.get("draws", 0) + 1
        if req["draws"] > 1 or "clip" not in req:  # only the request's first draw is the start noise
            return out
        out, req["noise"] = _same_noise(out, kw["patch_size"])
        return out

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def encode(flavor, prompt, keyframes):
        embeds, tags = encode0(flavor, prompt, keyframes)
        if "clip" not in req or "prompt" in req:
            return embeds, tags
        c = req["clip"]
        keep = {"own": _all_devices(embeds), "tags": tags.detach().cpu().clone()}
        note = {"shape": list(embeds.shape), "tokens": int(tags.shape[0]), "copies": len(keep["own"]["unique"]), "fed": False}
        try:
            keep["input_ids"] = pipeline._build_presentation(prompt, keyframes)[0].detach().cpu().clone()
        except Exception as e:  # noqa: BLE001
            req["prompt_error"] = f"{type(e).__name__}: {e}"[:300]
        if c["arm"] == "auth":
            ref = torch.load(REF / "text-state.pt", weights_only=True)["values"]
            theirs, n = ref["prompt_embeds"], int(tags.shape[0])
            host = pm.local_device_to_torch(embeds)  # what the prompt-reuse path keeps and uploads again
            assert theirs.shape[-2] == n == ref["text_token_tags"].numel() and theirs.shape[-1] == host.shape[-1], (
                f"the authors' embeds {list(theirs.shape)} against ours {list(host.shape)} with {n} tokens")
            fed = host.clone()
            fed.reshape(-1, host.shape[-1])[:n] = theirs.reshape(n, -1).to(host.dtype)
            embeds = pm.bf16_tensor(fed, device=pipeline.mesh_device)
            keep["fed"] = _all_devices(embeds)
            note |= {"fed": True, "host_dtype": str(host.dtype), "tags_equal": bool(torch.equal(tags.long().flatten().cpu(), ref["text_token_tags"].long().flatten()))}
        torch.save(keep, ROOT / f"{c['name']}.emb.pt")
        req["prompt"] = note
        return embeds, tags

    def static(self, **kw):
        static0(self, **kw)
        if "clip" in req and "refined" not in req:
            try:
                rows = _all_devices(self._pending_prefix[0])
                torch.save({"prompt_len": int(kw["prompt_len"]), "prompt_cap": int(kw["prompt_cap"]), **rows}, ROOT / f"{req['clip']['name']}.refined.pt")
                req["refined"] = {"shape": rows["shape"], "copies": len(rows["unique"]), "prompt_len": int(kw["prompt_len"]), "prompt_cap": int(kw["prompt_cap"])}
            except Exception as e:  # noqa: BLE001
                req["refined_error"] = f"{type(e).__name__}: {e}"[:300]

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        try:
            req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
            torch.save({"rows": _host_tensor(rows), "geometry": req["decode_geometry"]}, ROOT / f"{req['clip']['name']}.rows.pt")
        except Exception as e:  # noqa: BLE001
            req["rows_error"] = f"{type(e).__name__}: {e}"[:300]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video, pipeline._encode_request_prompt = draw, build, decode, encode
    MiniMaxH3Transformer3DModel.prepare_static_sources = static
    pipeline._resolve_explicit_canvas = lambda height, width: (height, width)  # 448x256 as asked, as task 1110
    rendered = 0
    try:
        for c in todo:
            # the first clip of a process compiles or loads every program: it starts with whatever time is left; a later
            # clip only when it fits (the last warm clip's time + 20 s, else 60 s)
            need = 40.0 if rendered == 0 else _times().get("clip_s", 40.0) + 20
            if _left() < need:
                raise OutOfTime(f"{c['name']}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            clip_s = _render(pipeline, c, req)
            rendered += 1
            TIMES.write_text(json.dumps(_times() | {"clip_s" if rendered > 1 else "first_clip_s": round(clip_s, 1)}) + "\n")
    finally:
        pm.draw_request_latents = draw0
        MiniMaxH3Transformer3DModel.prepare_static_sources = static0


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1161(mesh_device):
    if COLLECT:
        logger.info(f"T1161 collect: {LABEL}, {[c['name'] for c in plan()]}")
        return
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1161 stopped: {type(e).__name__}: {e}")
    missing = [c["name"] for c in plan() if not (ROOT / f"{c['name']}.json").exists()]
    if not missing:
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1161 end: clips missing {missing or 'none'}")
