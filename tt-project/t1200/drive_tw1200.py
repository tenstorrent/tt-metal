"""Task #1200: the device twins of the authors' CPU reference (ref1200.py) and the first-forward compare; one model
load and one request a broker job.

One driver for both trees. Label s3hf.<kind><tree>:
  tw = the twin at the authors' size: case ex4 (hedgehog start frame), seed 44, 448x256, 22 frames, Sulphur 3's folder
       copy + HyperFlow at 8 forwards, from the CPU run's start noise (noise-condition/video/audio.npy of T1200_REF, read
       with allow_pickle off: the request's own draw is compared with it and replaced; the record says which);
  ff = the request of the like-main clip (1344x768, 243 frames, seed 44, the tree's own draw, which must be job 226's
       start noise) with the latents after every forward kept: the first-forward compare of step 3(b);
  m = tt-metal main as it is; o = today's ltx-rt head (runtw1200.sh sets its switches: every change of ours off for tw,
      like main wherever a switch exists for ff).
Kept per request: the latents after each forward, <name>.fwd<NN>.npy (the device's video rows as the tree holds them,
padded; the start-frame rows are not among them) and <name>.afwd<NN>.npy (audio rows), written the moment the forward
ends; the rows given to the decode; for tw the decoded frames (yuv420p, lossless) and the waveform; a record json, written
last (it marks the request as kept). No time of any kind is recorded.
The transformer is read from this task's leaf only: a miss raises, nothing is converted or written.
From tt-project/t1124/drive_t1124.py and t1200/drive_ours1200.py. Copied into the tree for one broker job and removed
after; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import torch
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1200_ROOT"])
DEADLINE = float(os.environ["T1200_DEADLINE"])
LABEL = os.environ["T1200_LABEL"]
JOB = os.environ.get("T1200_JOB", "")
TREE = os.environ.get("T1200_SHA", "")
COLLECT = os.environ.get("T1200_COLLECT") == "1"
REQ_ENV = json.loads(os.environ.get("T1200_REQ_ENV") or "{}")  # switches the tree reads per request, set around it only
MODEL, VARIANT = LABEL.split(".")
assert MODEL == "s3hf" and VARIANT in ("twm", "two", "ffm", "ffo"), LABEL
KIND, MAIN = VARIANT[:2], VARIANT.endswith("m")
OWN = "/home/smarton/fasth3/data/t1200/"
WEIGHTS = "/home/smarton/models/sulphur-3/h3-layout"
ADAPTER = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors"
VIDEO_SHIFT, AUDIO_SHIFT, FORWARDS, SEED = 12.0, 3.0, 8, 44
PROMPT = json.loads(Path(OWN + "cases.json").read_text())["ex4"]["video_prompt"]  # the reference's prompt file, to the byte
if KIND == "tw":
    WIDTH, HEIGHT, FRAMES = 448, 256, 22
    REF = Path(os.environ.get("T1200_REF", OWN + "ref/ex4-s44-f22"))
    IMAGE = "/home/smarton/fasth3/data/t1124/ex4-first-448x256.png"  # the reference's start frame file
    NAME = f"s3hf-ex4-f22-f8-{VARIANT}-s{SEED}"
else:
    WIDTH, HEIGHT, FRAMES = 1344, 768, 243
    REF = None
    IMAGE = OWN + "frames/ex4-first.png"
    NAME = f"s3hf-ex4s-10-f8-{VARIANT}-s{SEED}"
JOB226_NOISE = {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018"}  # every 1344x768 seed-44 request starts from it
FIRST = 60.0  # the request starts only with this much of the job left (a guard)
# Built on 448x256 at 22 frames only by the canvas and length overrides below; ours takes no bucket ladder here (as
# task 1188's twin), the full-size request takes the ladder of drive_ours1200.py (padding as the like-main clip).
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
ATTRS = ("video_shift", "audio_shift", "num_inference_steps", "guidance_scale", "audio_guidance_scale", "stg_scale")
KEEP = ("packed sequence", "attention: ", "hyperflow", "turbo adapter", "merged", "ignored", "fidelity", "LoFi", "low-res",
        "lowres", "step cache", "skipped", "AdaLN stays", "anchors=", "T1200")


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}, default=str) + "\n")


def _plain(v):
    return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:200]


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _host_tensor(x):
    if not isinstance(x, torch.Tensor):
        x = pm.local_device_to_torch(x)
    return x.detach().float().cpu().clone()


def _sha(x):
    return hashlib.sha256(x.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _npy(name, x):
    """A float32 .npy without pickle, renamed into place: a killed job leaves no half file under the final name."""
    tmp = ROOT / f"{name}.tmp.npy"
    np.save(tmp, np.ascontiguousarray(_host_tensor(x).numpy(), dtype=np.float32), allow_pickle=False)
    os.replace(tmp, ROOT / name)


def _ref(part):
    return torch.from_numpy(np.load(REF / f"noise-{part}.npy", allow_pickle=False)).float()


def _same_noise(out, patch_size):
    """Compare the drawn (condition, video rows, audio rows) with the reference's saved noise and take the reference's
    where the layouts fit. Returns (out, what happened)."""
    cond, video, audio = out
    note = {"reference": str(REF), "video": _sha(video), "audio": _sha(audio)}
    rv = pm.patchify_video_latents(_ref("video"), patch_size)
    ra = _ref("audio")
    note |= {"ref_video": _sha(rv), "ref_audio": _sha(ra), "ref_video_latents": list(_ref("video").shape), "ref_audio_shape": list(ra.shape)}
    if ra.shape != audio.shape and ra.numel() == audio.numel():
        note["audio_reshaped"] = [list(ra.shape), list(audio.shape)]
        ra = ra.reshape(audio.shape)
    parts = {"video": rv.shape == video.shape and bool(torch.equal(rv, video.float())), "audio": ra.shape == audio.shape and bool(torch.equal(ra, audio.float()))}
    has_cond = isinstance(cond, torch.Tensor) and cond.numel() > 0
    if has_cond != (REF / "noise-condition.npy").exists():
        parts["condition"] = f"this tree draws condition noise: {has_cond}; the reference saved one: {not has_cond}"
    elif has_cond:
        rc = pm.patchify_video_latents(_ref("condition"), patch_size)
        note |= {"condition": _sha(cond), "ref_condition": _sha(rc), "condition_shapes": [list(rc.shape), list(cond.shape)]}
        parts["condition"] = rc.numel() == cond.numel() and bool(torch.equal(rc.reshape(cond.shape), cond.float()))
        if not parts["condition"] and rc.numel() == cond.numel():
            parts["condition_same_values"] = bool(torch.equal(rc.flatten().sort().values, cond.float().flatten().sort().values))
            cond = rc.reshape(cond.shape).to(cond.dtype)
            parts["condition"] = "replaced"
    note["parts"] = parts
    if all(v is True for v in parts.values()):
        return out, note | {"result": "equal"}
    assert rv.shape == video.shape and ra.shape == audio.shape, f"the reference's noise does not fit: {list(rv.shape)} {list(video.shape)} {list(ra.shape)} {list(audio.shape)}"
    assert parts.get("condition", True) in (True, "replaced"), parts["condition"]
    return (cond, rv.to(video.dtype), ra.to(audio.dtype)), note | {"result": "replaced by the reference's"}


def _render(pipeline, req, setup):
    steps, lines = [], []

    def on_event(ev):
        if type(ev).__name__ != "DenoiseStep":
            return
        steps.append(float(getattr(ev, "sigma", float("nan"))))
        n = len(steps)
        for part, holder in (("fwd", "_tt_video"), ("afwd", "_tt_audio")):  # the latents after this forward's Euler step
            try:
                x = _host_tensor(getattr(pipeline, holder).value)
                _npy(f"{NAME}.{part}{n:02d}.npy", x)
                req.setdefault(part, []).append({"forward": n, "shape": list(x.shape), "sha256": _sha(x), "finite": bool(torch.isfinite(x).all())})
            except Exception as e:  # noqa: BLE001 - said in the record: a missing state fails the request below
                req.setdefault(part + "_errors", []).append(f"forward {n}: {type(e).__name__}: {e}"[:300])
        _append("progress.jsonl", {"name": NAME, "forward": n, "sigma": steps[-1]})

    sink = logger.add(lambda m: lines.append(str(m).rstrip()[:400]) if any(k in str(m) for k in KEEP) and len(lines) < 400 else None, level="DEBUG")
    kwargs = {} if MAIN else {"num_inference_steps": FORWARDS + 1}  # main takes the adapter's own grid; ours is asked as serving asks
    image = Image.open(IMAGE).convert("RGB")
    assert image.size == (WIDTH, HEIGHT), f"{IMAGE}: {image.size}"
    error = out = None
    before = {k: os.environ.get(k) for k in REQ_ENV}
    os.environ.update({k: str(v) for k, v in REQ_ENV.items()})
    switches = _switches()
    try:
        out = pipeline(PROMPT, seed=SEED, on_event=on_event, image=image, num_frames=FRAMES, height=HEIGHT, width=WIDTH, **kwargs)
    except Exception as e:  # noqa: BLE001 - recorded, then raised
        error = e
    finally:
        logger.remove(sink)
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    built = {}
    try:  # what block 0 was built with (ours: fidelities, the pins of the matmul mode); a tree without a field says so
        blk = pipeline._transformer.transformer_blocks[0]
        for k, get in (("ff1_math_fidelity", lambda: blk.ff1_compute_kernel_config.math_fidelity), ("qkv_math_fidelity", lambda: blk.attn.qkv_compute_kernel_config.math_fidelity),
                       ("sdpa_matmul_fidelity", lambda: blk.attn.sdpa_matmul_fidelity), ("use_fused_agmm", lambda: blk.use_fused_agmm),
                       ("ff1_pins", lambda: blk._ff1_pins), ("mmrs_pin", lambda: blk._mmrs_pin)):
            try:
                built[k] = str(get())[:600]
            except Exception as e:  # noqa: BLE001
                built[k] = f"(none: {type(e).__name__})"
    except Exception as e:  # noqa: BLE001
        built["error"] = f"{type(e).__name__}: {e}"[:200]
    rec = {
        "name": NAME, "tree": TREE, "main": MAIN, "kind": KIND, "seed": SEED, "width": WIDTH, "height": HEIGHT, "frames": FRAMES,
        "weights": WEIGHTS, "adapter": ADAPTER, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(), "image": IMAGE,
        "image_sha256": hashlib.sha256(Path(IMAGE).read_bytes()).hexdigest(), "asked": kwargs, "forwards": len(steps), "event_sigmas": steps,
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "built_block0": built,
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", "(no such attribute)"))[:300], "switches": switches, "request_switches": REQ_ENV,
        "setup": setup, "log": lines, **{k: v for k, v in req.items() if k != "draws"}, "draws": req.get("draws"),
        "error": None if error is None else f"{type(error).__name__}: {error}"[:600],
    }
    checks = [
        (error is None, f"the request raised {rec['error']}"),
        (len(steps) == FORWARDS, f"{len(steps)} forwards, not {FORWARDS}"),
        (len(req.get("fwd", [])) == FORWARDS and not req.get("fwd_errors"), f"video states kept {len(req.get('fwd', []))} of {FORWARDS}: {req.get('fwd_errors')}"),
        (all(s["finite"] for s in req.get("fwd", [])), "a kept state is not finite"),
        ((pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT), f"shifts {pipeline.video_shift}, {pipeline.audio_shift}"),
    ]
    if KIND == "tw":
        checks.append((req.get("noise", {}).get("result") in ("equal", "replaced by the reference's"), f"start noise: {req.get('noise')}"))
    else:
        first = (req.get("noise_sha256") or [None])[0]
        checks.append((first == JOB226_NOISE, f"start noise {first} is not job 226's {JOB226_NOISE}"))
    if out is not None and KIND == "tw":
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        frames = np.ascontiguousarray(video[0] if isinstance(video, (list, tuple)) else video)
        frames.tofile(ROOT / f"{NAME}.yuv")
        rec |= {"frames_shape": list(frames.shape), "frames_dtype": str(frames.dtype), "frames_crc32": _crc(frames)}
        try:
            audio = out.audio
            audio = audio.result() if hasattr(audio, "result") else audio
            wave = np.ascontiguousarray(np.asarray(audio[0] if isinstance(audio, (list, tuple)) else audio, dtype=np.float32))
            np.save(ROOT / f"{NAME}.aud.npy", wave, allow_pickle=False)
            rec |= {"audio_shape": list(wave.shape), "audio_sample_rate": _plain(getattr(out, "audio_sample_rate", getattr(out, "sample_rate", None)))}
        except Exception as e:  # noqa: BLE001 - sound is not judged by this task
            rec["audio_error"] = f"{type(e).__name__}: {e}"[:300]
    rec["failed_checks"] = [why for ok, why in checks if not ok]
    _append("renders.jsonl", {k: v for k, v in rec.items() if k not in ("log", "switches", "setup")})
    if rec["failed_checks"]:
        (ROOT / f"{NAME}.failed.json").write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1, default=str))
        if error is not None:
            raise error
        raise AssertionError(f"T1200 {NAME}: " + "; ".join(rec["failed_checks"]))
    tmp = ROOT / f"{NAME}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1, default=str))
    os.replace(tmp, ROOT / f"{NAME}.json")  # the record marks the request as kept
    logger.info(f"T1200 kept {NAME}: {len(steps)} forwards, start noise {req.get('noise', {}).get('result') or req.get('noise_sha256')}, states {[s['sha256'] for s in req['fwd']]}")


def _run(mesh_device):
    if (ROOT / f"{NAME}.json").exists():
        return
    assert os.environ.get("MINIMAX_H3_MODEL_PATH") == WEIGHTS, os.environ.get("MINIMAX_H3_MODEL_PATH")
    if KIND == "tw":
        for part in ("video", "audio"):
            assert (REF / f"noise-{part}.npy").exists(), f"the reference's noise-{part}.npy is not in {REF}"
    loads = []
    load0 = cache.load_model

    def load(tt_model, **kw):
        """No load of this job writes a leaf (the other leaves are other tasks' folders, read through links). The
        transformer comes from this task's leaf or the job fails; another model that misses is converted in memory."""
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}
        if sub.startswith("transformer"):
            try:
                leaf = cache.model_cache_dir(**{k: kw[k] for k in ("model_name", "subfolder", "parallel_config", "mesh_shape", "mesh_device", "dtype", "is_fsdp") if k in kw}, required=False)
                entry |= {"leaf": str(leaf), "leaf_real": os.path.realpath(leaf) if leaf else None}
            except Exception as e:  # noqa: BLE001 - a record field only
                entry["leaf"] = f"(not read: {type(e).__name__})"
            if entry.get("leaf_real"):
                assert entry["leaf_real"].startswith(OWN), f"the transformer leaf {entry['leaf_real']} is not this task's"

        def get():
            if sub.startswith("transformer"):
                entry["cache"] = "miss"
                _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
                raise RuntimeError(f"T1200 the leaf of {sub} did not load as a cache hit: nothing converted, nothing written")
            entry["cache"] = "miss: converted in memory, not written"
            return get0()

        kw["get_torch_state_dict"] = get
        kw["create_cache"] = False
        out = load0(tt_model, **kw)
        loads.append(entry)
        logger.info("T1200 weights " + json.dumps(entry))
        return out

    cache.load_model = load  # stays for the whole process: a later reload must not write either
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
                  vae_output_type="yuv420", warmup=False)
    if MAIN:
        common["dit_fsdp"] = False
    elif KIND == "ff":
        common["bucket_ladder"] = LADDER
    logger.info(f"T1200 {LABEL} weights_dir={common['weights_dir']} adapter={ADAPTER} load_switches={json.dumps(_switches())}")
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=ADAPTER, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    assert getattr(pipeline, "hyperflow", None) is not None, "the tree did not read the HyperFlow contract from the adapter"
    assert any(e["cache"] == "read" and e["subfolder"].startswith("transformer") for e in loads), f"no transformer leaf was read: {loads}"
    setup = {"kind": "load", "loads": loads, "tree": TREE, "pipeline": type(pipeline).__name__, "bucket_ladder": "bucket_ladder" in common,
             **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS}}
    try:
        setup["dit_weight_mode"] = _plain(pipeline._dit_weight_mode())
    except Exception as e:  # noqa: BLE001
        setup["dit_weight_mode"] = f"(none: {type(e).__name__})"
    _append("setup.jsonl", setup | {"switches": _switches()})
    logger.info(f"T1200 loaded: {json.dumps(setup, default=str)[:3000]}")

    req = {}
    draw0, build0, decode0 = pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video
    frames0 = policy.validate_num_frames

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["draws"] = req.get("draws", 0) + 1
        if req["draws"] > 1:  # only the request's first draw is its start noise
            return out
        req["geometry"] = {k: _plain(kw.get(k)) for k in ("num_latent_frames", "latent_height", "latent_width", "num_audio_latents", "audio_latent_channels", "latent_channels", "patch_size")}
        req["noise_sha256"] = [{"video": _sha(out[1]), "audio": _sha(out[2])}]
        req["noise_shapes"] = [list(x.shape) if isinstance(x, torch.Tensor) else None for x in out]
        if KIND == "tw":
            out, req["noise"] = _same_noise(out, kw["patch_size"])  # raises when the reference's noise does not fit
        return out

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        try:
            req["step_coefficients"] = [float(scheduler.step_coefficient(i)) for i in range(len(scheduler.sigmas) - 1)]
        except Exception as e:  # noqa: BLE001
            req["step_coefficients"] = f"(none: {type(e).__name__})"
        return scheduler, audio_scheduler

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        try:
            req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
            _npy(f"{NAME}.rows.npy", rows)
        except Exception as e:  # noqa: BLE001
            req["rows_error"] = f"{type(e).__name__}: {e}"[:300]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video = draw, build, decode
    if KIND == "tw":
        # The trees serve 107 to 362 frames and their size grid; the authors' reference fits this host at 448x256 and 22
        # frames only. Both limits are lifted for this request alone (as task 1188's twin); nothing else is changed.
        policy.validate_num_frames = lambda n: None if policy.align_num_frames(n) == policy.align_num_frames(FRAMES) else frames0(n)
        pipeline._resolve_explicit_canvas = lambda height, width: (height, width)
    try:
        if _left() < FIRST:
            raise OutOfTime(f"{NAME}: too little of the job is left to start the request; the next job starts it")
        _render(pipeline, req, setup)
    finally:
        pm.draw_request_latents = draw0
        policy.validate_num_frames = frames0


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1200(mesh_device):
    if COLLECT:
        logger.info(f"T1200 collect: {LABEL}, {NAME}, prompt {hashlib.sha256(PROMPT.encode()).hexdigest()[:12]}")
        return
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1200 stopped: {type(e).__name__}: {e}")
    if (ROOT / f"{NAME}.json").exists():
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1200 end: {NAME} {'kept' if (ROOT / f'{NAME}.json').exists() else 'not kept'}")
