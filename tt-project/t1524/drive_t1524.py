# READY1524
"""drive_t1524.py: task 1524's device jobs (run1524.sh starts it; one job = one model load, arms in priority order).

Question: where does frame 0 of a clip lose luma against its start picture when the clip has references or a first
and a last frame. Case ex4 (chat-int's mode matrix), seed 44, 10 s = 243 frames, 1344x768, base MiniMax H3 only.
  j1  LightX2V fl2v v1.3 (task t2va, transformer, shifts 6 / 3, 4 forwards):  lx-fl (first + last), lx-f (first only)
  j2  LightX2V ref2v v1.0 (task ref2va, transformer_ref, shifts 12 / 3, 4 forwards):
      lxr-rfl (sheet + first + last anchors), lxr-fl (the two anchors only), lxr-rf (sheet + first anchor)
  j3  HyperFlow 8 step v1.0 (task ref2va, transformer_ref, sharded weights, shifts 12 / 3, 8 forwards): hfr-rfl, hfr-fl
Pictures and prompts as serving's matrix sends them: j1 cover-crops first/last to 1344x768 and sends the text after
"Generated video:"; a sheet arm sends the whole pictures and the lock line + the whole text; an arm with anchors and no
sheet is not a serving cell: whole pictures, the text after "Generated video:".
Same noise: every arm's video and audio rows are the draw of seed 44 with no condition ahead of it (the pipeline draws
the conditions' noise first, which would shift the video noise with the layout); each condition's noise has its own
seed by name (first, last, sheet), so a picture has the same noise in every arm and job.
Each arm saves to <root>/<arm>/ (hooks on this side only, nothing under models/ is changed):
  anchors.pt / anchors.json   the encoded pictures' rows, clean (before the 0.999 noise mix), by name
  rows.pt                     the rows handed to _decode_video, with the count of condition rows
  frames.yuv                  the decode's frames, planar yuv420 (frames, height*3/2, width) uint8, written whole
  swap0.yuv                   frames 0-24 of a second decode whose target latent frame 0 is the first picture's clean rows
  arm.json                    written last: the arm is kept (a later run skips it)
Wall-clock per stage is logged for budgeting only. A SIGTERM ends the job cleanly (file `stopped`); the next run goes on.
"""
import hashlib
import json
import math
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ.get("T1524_ROOT", "/home/smarton/fasth3/data/t1524"))
JOB = os.environ.get("T1524_JOB", "j1")
DEADLINE = float(os.environ.get("T1524_DEADLINE", "0") or 0)
BROKER_JOB = os.environ.get("T1524_BROKER_JOB", "")
SHA = os.environ.get("T1524_SHA", "")
COLLECT = os.environ.get("T1524_COLLECT") == "1"
SWAP = os.environ.get("T1524_SWAP", "1") != "0"

EX = Path("/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4")
A = "/home/smarton/models/lightx2v-h3-turbo/"
SEED, FRAMES, WIDTH, HEIGHT = 44, 243, 1344, 768
NOISE_SEEDS = {"first": SEED + 1000003, "last": SEED + 2000003, "sheet": SEED + 3000003}
LOCKLINE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
BASE = ("text_encoder", "vae", "audio_vae")
# arms: (name, layout, seconds that must be left before the deadline). layout letters: r sheet, f first, l last.
# steps None: the HyperFlow file's own grid (8 forwards), as task 1124's arm hf.
JOBS = {
    "j1": dict(model="LightX2V fl2v v1.3", task="t2va", parts=("transformer",) + BASE, fsdp=False, hyperflow=False,
               adapter=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=3.0,
               forwards=4, steps=5, arms=(("lx-fl", "fl", 70), ("lx-f", "f", 45))),
    "j2": dict(model="LightX2V ref2v v1.0", task="ref2va", parts=("transformer_ref",) + BASE, fsdp=False, hyperflow=False,
               adapter=A + "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", video_shift=12.0, audio_shift=3.0,
               forwards=4, steps=5, arms=(("lxr-rfl", "rfl", 120), ("lxr-fl", "fl", 100), ("lxr-rf", "rf", 100))),
    "j3": dict(model="HyperFlow 8 step v1.0", task="ref2va", parts=("transformer_ref",) + BASE, fsdp=True, hyperflow=True,
               adapter=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0,
               forwards=8, steps=None, arms=(("hfr-rfl", "rfl", 160), ("hfr-fl", "fl", 120))),
}
ATTRS = ("task", "video_shift", "audio_shift", "coresident", "trace_denoise", "bucket_denoise", "dynamic_length",
         "trace_audio", "vae_output_type", "dit_fsdp", "max_sequence_length", "transformer_subfolder")
KEEP = ("text-only prompt", "anchors=", "canvas", "hyperflow", "turbo adapter", "chroma", "overlap", "Sol", "step cache",
        "skipped", "program cache misses", "keyframe", "reference", "resolved")


class _Term(KeyboardInterrupt):
    pass


def _term(signum, frame):
    raise _Term(f"signal {signum}")


def _out():
    return ROOT / f"job-{JOB}"


def _append(name, rec):
    _out().mkdir(parents=True, exist_ok=True)
    with open(_out() / name, "a") as f:
        f.write(json.dumps({"t": time.strftime("%F %T"), "job": JOB, "broker_job": BROKER_JOB, **rec}) + "\n")


def _write_json(path, rec):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    os.replace(tmp, path)


def _save_pt(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _host_tensor(x):
    if not isinstance(x, torch.Tensor):
        x = pm.local_device_to_torch(x)
    return x.detach().float().cpu().clone()


def _sha(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def _plain(v):
    return v if isinstance(v, (bool, int, float, str, type(None))) else str(v)


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if re.match(r"H3_|MINIMAX_H3_|TT_DIT_|LTX_", k)}


def cover(img, w, h):
    """Serving's cover crop (and fit1524.py's): scale to fill, centre crop, LANCZOS."""
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def prompts():
    text = (EX / "prompt.txt").read_text()
    sheet = (LOCKLINE + " " + re.sub(r"\s+", " ", text.replace("**", "")).strip())[:4000]
    return {"sheet": sheet, "plain": text.split("Generated video:", 1)[-1].strip()}


def names_of(layout):
    return (["sheet"] if "r" in layout else []) + ["first"] + (["last"] if "l" in layout else [])


def arm_inputs(job, layout):
    """(prompt, prompt kind, the pipeline call's picture arguments) of one arm."""
    first, last, sheet = (Image.open(EX / n).convert("RGB") for n in ("first.jpg", "last.jpg", "sheet.jpg"))
    text = prompts()
    if job["task"] == "t2va":
        if "r" in layout:
            raise ValueError("a sheet needs the ref2va task")
        kw = {"image": cover(first, WIDTH, HEIGHT)}
        if "l" in layout:
            kw["last_image"] = cover(last, WIDTH, HEIGHT)
        return text["plain"], "plain", kw
    refs = [MiniMaxH3Reference(image=sheet)] if "r" in layout else []
    refs.append(MiniMaxH3Reference(image=first, anchor="first"))
    if "l" in layout:
        refs.append(MiniMaxH3Reference(image=last, anchor="last"))
    kind = "sheet" if "r" in layout else "plain"
    return text[kind], kind, {"references": refs}


def same_noise(draw0, names, kw):
    """(condition noise, video rows, audio rows, note): video and audio as seed 44 draws them with no condition ahead;
    each condition's noise from its own seed by name."""
    _, video, audio = draw0(torch.Generator().manual_seed(SEED), **{**kw, "condition_latent_shapes": ()})
    shapes = tuple(kw.get("condition_latent_shapes") or ())
    if not shapes:
        return None, video, audio, "no condition"
    channels, patch = kw["latent_channels"], kw["patch_size"]
    whole = pm.keyframe_condition_noise(shapes, channels, patch, generator=torch.Generator().manual_seed(SEED + 4000003))
    if len(shapes) != len(names) or any(n not in NOISE_SEEDS for n in names):
        return whole, video, audio, f"{len(shapes)} conditions for names {names}: one generator for all (not by name)"
    parts = [pm.keyframe_condition_noise((s,), channels, patch, generator=torch.Generator().manual_seed(NOISE_SEEDS[n]))
             for n, s in zip(names, shapes)]
    cond = torch.cat(parts)
    if cond.shape != whole.shape:
        return whole, video, audio, f"by-name noise is {tuple(cond.shape)}, the pipeline's {tuple(whole.shape)}: one generator"
    return cond, video, audio, "by name: " + ", ".join(f"{n} {tuple(s)}" for n, s in zip(names, shapes))


def _block(name, rows, latent=None, picture=None):
    return {"name": name, "rows": rows, "latent": latent, "picture": picture}


def save_anchors(arm_dir, blocks, source):
    """The clean encoded pictures by name: anchors.pt (rows), anchors.json (what they are), anchor-<name>.png."""
    listed = []
    for b in blocks:
        r = b["rows"]
        listed.append({"name": b["name"], "rows": list(r.shape), "latent": b["latent"], "mean": round(float(r.mean()), 6),
                       "std": round(float(r.std()), 6), "sha": _sha(r)})
        if b["picture"] is not None:
            try:
                picture = Image.fromarray(np.asarray(b["picture"]))
                picture.save(arm_dir / f"anchor-{b['name']}.png")
                listed[-1]["picture"] = [picture.width, picture.height]
            except Exception as e:  # the picture is a side file only
                listed[-1]["picture"] = f"not saved: {e!r}"
    _save_pt({"state": "clean", "blocks": [{k: b[k] for k in ("name", "rows", "latent")} for b in blocks]}, arm_dir / "anchors.pt")
    rec = {"file": "anchors.pt", "state": "clean",
           "meaning": "normalised latent rows as the encoder path returns them (a posterior sample with the encoder's own "
                      "fixed seed), patch rows (h/2 * w/2 a latent frame), BEFORE the noise mix scale_noise(rows, "
                      f"{getattr(pm, 'MINIMAX_H3_KEYFRAME_NOISE_AUG', '?')}, noise); not the noised rows the model reads",
           "source": source, "blocks": listed}
    _write_json(arm_dir / "anchors.json", rec)
    return rec


def _run(mesh_device):
    job, out = JOBS[JOB], _out()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("stopped", "done"):
        (out / name).unlink(missing_ok=True)
    kept = [a[0] for a in job["arms"] if (ROOT / a[0] / "arm.json").exists()]
    if len(kept) == len(job["arms"]):
        _append("arms.jsonl", {"kind": "nothing to do", "kept": kept})
        _write_json(out / "done", {"kept": kept, "skipped": [], "note": "every arm was kept already"})
        return
    for p in [job["adapter"]] + [str(EX / n) for n in ("first.jpg", "last.jpg", "sheet.jpg", "prompt.txt")]:
        if not Path(p).is_file():
            raise FileNotFoundError(p)

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # task 1306's guard: the transformer loads as a cache hit or the job stops
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s and would write a 63 G leaf
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1524 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        res = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        return res

    pm.cache.load_model = load  # stays while the job runs (a later reload must not write either); test_t1524 puts it back
    t0 = time.time()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*job["parts"]), task=job["task"], vae_output_type="yuv420",
        warmup=False, lora_path=job["adapter"], lora_strength=1.0, video_shift=job["video_shift"],
        audio_shift=job["audio_shift"], dit_fsdp=job["fsdp"])
    pipeline._warming_audio_trace, pipeline.trace_audio = True, False  # the audio decode runs eagerly, as task 1109's 10 s clips
    setup = {"kind": "load", "load_s": round(time.time() - t0, 1), "model": job["model"], "adapter": job["adapter"],
             "transformer_cache": cached, "pipeline": type(pipeline).__name__, "tree": SHA,
             "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
             "attrs": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS}, "switches": _switches()}
    try:
        setup["dit_weight_mode"] = str(pipeline._dit_weight_mode())
    except Exception as e:
        setup["dit_weight_mode"] = f"not read: {e!r}"
    _append("setup.jsonl", setup)
    logger.info("T1524 load " + json.dumps(setup, default=str)[:1500])
    wrong = [w for w, bad in (
        ("hyperflow contract", setup["hyperflow"] != job["hyperflow"]),
        ("video shift", float(pipeline.video_shift) != job["video_shift"]),
        ("audio shift", float(pipeline.audio_shift) != job["audio_shift"]),
        ("sharded weights", bool(pipeline.dit_fsdp) != job["fsdp"]),
        ("task", pipeline.task != job["task"])) if bad]
    if wrong:
        raise RuntimeError(f"T1524 the loaded pipeline is not {job['model']}: {wrong}")

    st = {}  # the arm in flight
    lines = []
    sink = logger.add(lambda m: lines.append(str(m).rstrip()[-300:]) if any(k in str(m) for k in KEEP) and len(lines) < 80 else None)

    def note(text):
        st.setdefault("notes", []).append(text)
        logger.warning(f"T1524 {st.get('arm')}: {text}")

    draw0, encref0 = pm.draw_request_latents, pm.encode_references
    enckf0, build0, dec0 = pipeline._encode_keyframes, pipeline._build_schedulers, pipeline._decode_video

    def draw(generator, **kw):
        cond, video, audio, how = same_noise(draw0, st.get("names") or names_of(st["layout"]), kw)
        st.setdefault("draws", []).append({
            "how": how, "video_sha": _sha(video), "audio_sha": _sha(audio), "video_rows": list(video.shape),
            "condition_sha": None if cond is None else _sha(cond), "condition_rows": None if cond is None else list(cond.shape),
            "condition_shapes": [list(s) for s in kw.get("condition_latent_shapes") or ()]})
        return cond, video, audio

    def encode_references(prepared, **kw):
        res = encref0(prepared, **kw)
        try:
            blocks, at, free = [], 0, 0
            host = None if res[0] is None else _host_tensor(res[0])
            for r in prepared:
                if r.kind == "audio" or host is None:
                    continue
                n = int(r.num_video_rows)
                free += r.anchor is None
                name = r.anchor or ("sheet" if free == 1 else f"sheet{free}")
                blocks.append(_block(name, host[at:at + n].clone(), [int(r.num_latent_frames), int(r.latent_height), int(r.latent_width)],
                                     r.image if r.kind == "image" else None))
                at += n
            if host is not None and at != host.shape[0]:
                note(f"reference rows: the blocks cover {at} of {host.shape[0]} rows")
            st["names"], st["blocks"] = [b["name"] for b in blocks], blocks
            st["anchors"] = save_anchors(st["dir"], blocks, "encode_references (clean rows, before scale_noise)")
        except Exception as e:
            note(f"anchors not saved: {e!r}")
        return res

    def encode_keyframes(vae_, keyframes, *a, **k):
        rows = enckf0(vae_, keyframes, *a, **k)
        try:
            host, names = _host_tensor(rows), names_of(st["layout"])
            if len(keyframes) != len(names) or host.shape[0] % len(keyframes):
                note(f"{len(keyframes)} keyframes, {host.shape[0]} rows for names {names}: blocks named by position")
                names = [f"k{i}" for i in range(len(keyframes))]
                names[0] = "first"
            n = host.shape[0] // len(keyframes)
            blocks = [_block(nm, host[i * n:(i + 1) * n].clone(), None, kf) for i, (nm, kf) in enumerate(zip(names, keyframes))]
            st["blocks"] = blocks
            st["anchors"] = save_anchors(st["dir"], blocks, "_encode_keyframes (clean rows, before hold and scale_noise)")
        except Exception as e:
            note(f"anchors not saved: {e!r}")
        return rows

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        try:
            st["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
            st["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        except Exception as e:
            note(f"sigmas not read: {e!r}")
        return scheduler, audio_scheduler

    def swap(vae_, rows, nlf, lh, lw, cond):
        """A second decode with target latent frame 0 = the first picture's clean rows; frames 0-24 to swap0.yuv."""
        marker = st["dir"] / "swap.started"
        first = next((b["rows"] for b in st.get("blocks", []) if b["name"] == "first"), None)
        patch = tuple(getattr(pipeline, "patch_size", (1, 2, 2)))
        per = (lh // patch[1]) * (lw // patch[2])
        why = None
        if not SWAP:
            why = "switched off (T1524_SWAP=0)"
        elif marker.exists():
            why = "an earlier run of this arm ended inside the swap decode"
        elif first is None:
            why = "no clean rows of the first picture were saved"
        elif not isinstance(rows, torch.Tensor):
            why = f"the decode's rows are a {type(rows).__name__}, not a host tensor"
        elif patch[0] != 1 or rows.dim() != 2 or tuple(first.shape) != (per, rows.shape[1]) or rows.shape[0] != cond + nlf * per:
            why = f"layouts do not line up: first {tuple(first.shape)}, rows {tuple(rows.shape)}, {cond} condition rows, {nlf} x {per} target rows"
        elif DEADLINE and DEADLINE - time.time() < 25:
            why = "under 25 s to the deadline"
        if why:
            st["swap"] = {"done": False, "why": why}
            logger.warning(f"T1524 {st['arm']}: swap decode skipped: {why}")
            return
        marker.write_text(time.strftime("%F %T"))
        t1 = time.time()
        try:
            rows2 = rows.clone()
            rows2[cond:cond + per] = first.to(rows2.dtype)
            video2 = dec0(vae_, rows2, nlf, lh, lw, cond)
            part = np.ascontiguousarray(np.asarray(video2)[:25])
            part.tofile(st["dir"] / "swap0.yuv")
        except _Term:
            marker.unlink(missing_ok=True)  # a stop by signal is not a failed swap: the next run tries again
            raise
        st["swap"] = {"done": True, "file": "swap0.yuv", "shape": list(part.shape), "dtype": str(part.dtype), "crc32": zlib.crc32(part.tobytes()),
                      "y_mean": [round(float(part[i, :lh * 16].mean()), 3) for i in (0, 8, 24) if i < len(part)], "swap_s": round(time.time() - t1, 2),
                      "what": "the same rows with target latent frame 0 replaced by the first picture's clean rows; no frames callback"}
        marker.unlink(missing_ok=True)

    def decode(vae_, rows, nlf, lh, lw, cond, *a, **k):
        nlf, lh, lw, cond = int(nlf), int(lh), int(lw), int(cond)
        t1 = time.time()
        d = st["decode"] = {"num_latent_frames": nlf, "latent_height": lh, "latent_width": lw, "num_condition_video_rows": cond,
                            "frames_callback": type(k.get("on_frames")).__name__, "rows_type": type(rows).__name__,
                            "to_decode_s": round(t1 - st["t0"], 2)}
        try:
            host = _host_tensor(rows)
            _save_pt({"rows": host, "num_condition_video_rows": cond, "num_latent_frames": nlf, "latent_height": lh, "latent_width": lw,
                      "note": "the rows handed to _decode_video: condition rows first, then the target rows (normalised latent patch rows)"},
                     st["dir"] / "rows.pt")
            d |= {"rows": list(host.shape), "rows_sha": _sha(host)}
            del host
        except Exception as e:
            note(f"rows not saved: {e!r}")
        t2 = time.time()
        video = dec0(vae_, rows, nlf, lh, lw, cond, *a, **k)
        t3 = time.time()
        try:  # written whole before the second decode, which may reuse the clip's host buffer
            frames = np.ascontiguousarray(np.asarray(video))
            frames.tofile(st["dir"] / "frames.yuv")
            picks = sorted({i for i in (0, 8, 24, 120, len(frames) - 1) if 0 <= i < len(frames)})
            st["frames"] = {"file": "frames.yuv", "shape": list(frames.shape), "dtype": str(frames.dtype), "crc32": zlib.crc32(frames.tobytes()),
                            "y_mean": {str(i): round(float(frames[i, :lh * 16].mean()), 3) for i in picks},
                            "layout": "planar yuv420: frame = height rows of Y, then height/2 rows holding U (left half) and V"}
            del frames
        except Exception as e:
            note(f"frames not saved: {e!r}")
        t4 = time.time()
        d |= {"rows_save_s": round(t2 - t1, 2), "decode_s": round(t3 - t2, 2), "frames_save_s": round(t4 - t3, 2)}
        try:
            swap(vae_, rows, nlf, lh, lw, cond)
        except _Term:
            raise
        except Exception as e:
            st["swap"] = {"done": False, "why": f"failed: {e!r}"}
            logger.warning(f"T1524 {st['arm']}: swap decode failed: {e!r}")
        d["swap_s"] = round(time.time() - t4, 2)
        return video

    def on_event(ev):
        kind = type(ev).__name__
        if kind == "DenoiseStep":
            st["forwards"] = st.get("forwards", 0) + 1
        elif hasattr(ev, "name"):
            st.setdefault("marks", []).append([str(ev.name), round(time.time() - st["t0"], 2)])

    pm.draw_request_latents, pm.encode_references = draw, encode_references
    pipeline._encode_keyframes, pipeline._build_schedulers, pipeline._decode_video = encode_keyframes, build, decode
    skipped = []
    try:
        for arm, layout, need in job["arms"]:
            arm_dir = ROOT / arm
            if (arm_dir / "arm.json").exists():
                continue
            left = DEADLINE - time.time() if DEADLINE else None
            if left is not None and left < need:
                skipped.append(arm)
                _append("arms.jsonl", {"kind": "skipped", "arm": arm, "why": f"needs {need} s before the deadline, {left:.0f} s left"})
                logger.warning(f"T1524 arm {arm} skipped: needs {need} s, {left:.0f} s left")
                continue
            arm_dir.mkdir(parents=True, exist_ok=True)
            prompt, prompt_kind, pictures = arm_inputs(job, layout)
            st.clear()
            del lines[:]
            st |= {"arm": arm, "layout": layout, "dir": arm_dir, "t0": time.time()}
            logger.info(f"T1524 arm {arm} ({layout}) starts, {'no deadline' if left is None else f'{left:.0f} s left'}")
            call = dict(seed=SEED, on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH, **pictures)
            if job["steps"] is not None:
                call["num_inference_steps"] = job["steps"]
            result = pipeline(prompt, **call)
            wall = round(time.time() - st["t0"], 2)
            if st.get("forwards") != job["forwards"]:
                note(f"{st.get('forwards')} forwards counted, {job['forwards']} expected")
            video = getattr(result, "video", None)
            rec = {"arm": arm, "job": JOB, "broker_job": BROKER_JOB, "model": job["model"], "task": job["task"], "layout": layout,
                   "names": st.get("names") or names_of(layout), "seed": SEED, "frames_asked": FRAMES, "size": [WIDTH, HEIGHT],
                   "prompt_kind": prompt_kind, "prompt_chars": len(prompt), "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                   "pictures": {k: ([[r.image.width, r.image.height, r.anchor] for r in v] if k == "references" else [v.width, v.height])
                                for k, v in pictures.items()},
                   "num_inference_steps": call.get("num_inference_steps"), "forwards": st.get("forwards"),
                   "video_sigmas": st.get("video_sigmas"), "audio_sigmas": st.get("audio_sigmas"), "noise": st.get("draws"),
                   "anchors": st.get("anchors"), "decode": st.get("decode"), "frames": st.get("frames"), "swap": st.get("swap"),
                   "output": {"video": None if video is None else list(np.shape(video)), "video_format": getattr(result, "video_format", None),
                              "num_frames": getattr(result, "num_frames", None), "fps": getattr(result, "fps", None)},
                   "wall_s": wall, "marks": st.get("marks"), "notes": st.get("notes", []), "log": list(lines), "tree": SHA,
                   "switches": _switches(), "when": time.strftime("%F %T")}
            del result, video
            if "frames" not in rec or rec["frames"] is None:
                raise RuntimeError(f"T1524 arm {arm}: the decode's frames were not saved ({rec['notes']})")
            _write_json(arm_dir / "arm.json", rec)
            _append("arms.jsonl", {"kind": "kept", "arm": arm, "wall_s": wall, "decode": rec["decode"], "swap": rec["swap"], "notes": rec["notes"]})
            logger.info(f"T1524 arm {arm} kept in {wall} s")
    finally:
        pm.draw_request_latents, pm.encode_references = draw0, encref0
        logger.remove(sink)
    kept = [a[0] for a in job["arms"] if (ROOT / a[0] / "arm.json").exists()]
    if job["arms"][0][0] not in kept:
        raise RuntimeError(f"T1524 {JOB}: the first arm {job['arms'][0][0]} was not kept (skipped: {skipped})")
    _write_json(out / "done", {"kept": kept, "skipped": skipped})


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1524(mesh_device):
    if COLLECT:
        return
    was, load_was = signal.signal(signal.SIGTERM, _term), pm.cache.load_model
    try:
        _run(mesh_device)
    except _Term as e:
        _out().mkdir(parents=True, exist_ok=True)
        (_out() / "stopped").write_text(f"{time.strftime('%F %T')} {e}\n")
        logger.warning(f"T1524 {JOB} stopped by {e}: kept arms stay, the next run goes on")
    finally:
        pm.cache.load_model = load_was
        signal.signal(signal.SIGTERM, was)
