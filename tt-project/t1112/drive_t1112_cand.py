"""Task 1112, the device job of the fix candidate: case ex4, start frame only, 10 s at 1344x768, 8 forwards all dense,
one model load. (drive_t1112.py with the arm `cand`; the render and its checks are that file's, unchanged.)

The candidate is the served Turbo file with the LoRA author's MLP-only file fused at 0.25, in memory when the pipeline
reads the Turbo file: W = (W.float() + strength * (B.float() @ A.float())).to(W.dtype) for every target of the LoRA
file, B @ A on one torch thread (tt-project/t1049/fuse_det.py's key rule and arithmetic). No file is written.
The device weights are built from the fused state in the job and never cached (create_cache off): the cache folder
(TT_DIT_CACHE_DIR) holds only links to the other components and no transformer leaf, before the job and after.
The proof is in pick.json and the job log: the sha256 of 5 fused tensors (3 MLP, 2 audio: the record's picks) as
handed to the loader, against the same 5 fused on the host CPU by fuseproof1112.py (T1112_FUSE_PROOF). A checksum miss is recorded (proof_match false); the job
goes on only when those tensors' sums agree with the CPU proof's to 1 part in 1000, else it stops before the build.
One request per seed, each checked against the job's deadline first; a clip leaves its decoded yuv420 frames, an .ok
marker, its sound (.f32) and a row in renders.jsonl. An error is a recorded row; the job goes on.
"""
import hashlib
import json
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch as st_torch
import torch
from loguru import logger
from PIL import Image
from safetensors import safe_open

import ttnn  # noqa: F401 - the device fixtures need it loaded
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1112_ROOT"])
DEADLINE = float(os.environ["T1112_DEADLINE"])
JOB = os.environ.get("T1112_JOB", "")
ARM = os.environ["T1112_ARM"]
FRAME = Path(os.environ["T1112_FRAME"])
CASES = Path(os.environ["T1112_CASES"])
TURBO = Path(os.environ["T1112_TURBO"])
MYSTIC = Path(os.environ["T1112_MYSTIC"])
LORA = Path(os.environ["T1112_LORA"])
STRENGTH = float(os.environ["T1112_LORA_STRENGTH"])
PROOF = Path(os.environ["T1112_FUSE_PROOF"])
SEEDS = [int(s) for s in os.environ.get("T1112_SEEDS", "42,44").split(",")]
FORWARDS, FRAMES, WIDTH, HEIGHT = 8, 243, 1344, 768
KINDS = {
    "attn": [f"blocks.{n}.attn.{k}.weight" for n in range(50) for k in ("qkv_proj", "out_proj")],
    "mlp": [f"blocks.{n}.mlp.{k}.weight" for n in range(50) for k in ("fc1", "fc2")],
}
AUDIO = ["audio_patch_proj.weight", "final_layer.audio_out.weight"]
SETTINGS = ("MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_STEP_CACHE", "H3_STEPS")
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "attention: ", "anchors=", "keyframe", "ignored",
        "sampler", "canvas", "low-res first", "refine pass", "reading ")
assert ARM in ("cand", "c050", "c100"), ARM  # c050, c100: the same file at 0.5 and 1.0 (the strength ladder)
PRE, LA, LB = "diffusion_model.", ".lora_A.weight", ".lora_B.weight"


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "arm": ARM, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


def _sha_bytes(t):  # the tensor's own bytes (bf16 has no numpy type), as keyset1112.py hashes the files' tensors
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def fuse_state(state, lora, strength, partial=False):
    """strength x (B @ A) added to every target of a LoRA file in a raw Comfy state dict (the Turbo file as read), in
    fp32, cast back to the tensor's own dtype: t1049/fuse_det.py's key rule and arithmetic. B @ A runs on one torch
    thread, as fuse_det.py and fuseproof1112.py run it (a matrix product's bytes may follow the thread count); the
    scale, the add and the cast are per element, the same bytes on any thread count, and keep the caller's threads.
    partial: a test dict that holds only some targets. Returns (targets fused, how many differ from before)."""
    threads = torch.get_num_threads()
    fused = changed = 0
    try:
        with safe_open(str(lora), framework="pt") as f:
            keys = list(f.keys())
            assert all(k.startswith(PRE) and k.endswith((LA, LB)) for k in keys), [k for k in keys if not k.endswith((LA, LB))][:5]
            stems = sorted({k[len(PRE): -len(LA)] for k in keys})
            assert len(keys) == 2 * len(stems), (len(keys), len(stems))
            for stem in stems:
                key = stem + ".weight"
                if partial and key not in state:
                    continue
                a, b, t = f.get_tensor(PRE + stem + LA), f.get_tensor(PRE + stem + LB), state[key]
                assert tuple(t.shape) == (b.shape[0], a.shape[1]), (key, t.shape, a.shape, b.shape)
                torch.set_num_threads(1)
                delta = b.float() @ a.float()
                torch.set_num_threads(threads)
                w = (t.float() + strength * delta).to(t.dtype)
                changed += int(not torch.equal(w, t))
                state[key] = w
                fused += 1
    finally:
        torch.set_num_threads(threads)
    return fused, changed


PICK = {}
_real_load_file = st_torch.load_file


def _load_picked(path, *a, **kw):
    """safetensors.torch.load_file for the pipeline's read of the Turbo file: the LoRA file is fused into the state."""
    state = _real_load_file(path, *a, **kw)
    if Path(str(path)).resolve() != TURBO.resolve():
        return state
    t0 = time.perf_counter()
    proof = json.loads(PROOF.read_text())
    assert (proof["turbo"], proof["lora"], proof["strength"]) == (str(TURBO), str(LORA), STRENGTH), (proof["turbo"], proof["lora"], proof["strength"])
    picks = proof["picks"]
    other = [k for k in [KINDS["attn"][0], KINDS["attn"][51], KINDS["attn"][98]] + AUDIO if k not in proof["fused"]]
    before = {k: _sha_bytes(state[k]) for k in picks}
    fused, changed = fuse_state(state, LORA, STRENGTH)
    assert fused == proof["targets"], (fused, proof["targets"])
    handed = {k: _sha_bytes(state[k]) for k in picks}
    want = {k: proof["fused"][k]["sha256"] for k in picks}
    sums = {k: [float(state[k].double().sum()), float(state[k].double().abs().sum())] for k in picks}
    PICK.update(arm=ARM, base=str(path), lora=str(LORA), strength=STRENGTH, fused=fused, fused_differ_from_base=changed,
                before_fuse=before, handed_fused=handed, cpu_proof=want, proof_match=handed == want, sums=sums,
                handed_other_kind={k: _sha_bytes(state[k]) for k in other},
                fuse_s=round(time.perf_counter() - t0, 1), job=JOB)
    (ROOT / "pick.json").write_text(json.dumps(PICK, indent=1))
    logger.info(f"t1112 fuse {ARM}: {fused} targets of {LORA.name} at {STRENGTH} into {Path(str(path)).name}, {changed} differ; "
                f"handed to the loader: {json.dumps(handed)} CPU proof match: {handed == want}; "
                f"not fused: {json.dumps(PICK['handed_other_kind'])}")
    for k in picks:  # a checksum miss goes on only as a rounding-level one
        got, ref = sums[k], (proof["fused"][k]["sum"], proof["fused"][k]["abs_sum"])
        assert handed == want or all(abs(g - r) <= 1e-3 * ref[1] for g, r in zip(got, ref)), (k, got, ref)
    return state


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1112_job(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in ("stopped", "done"):
        (ROOT / m).unlink(missing_ok=True)
    stopped, short = [], []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    assert {k: v for k, v in switches.items() if k.startswith("H3_SOL_")} == {"H3_SOL_ATTN": "0"}, switches
    assert not any(k in os.environ for k in SETTINGS), "a request setting is in the job's own environment"
    assert os.environ.get("MINIMAX_H3_LOWRES_STEPS") == "0", "the low-res first stage is off for every request, as the sweep task's jobs"
    cache_root = Path(os.environ["TT_DIT_CACHE_DIR"]).resolve()
    assert str(cache_root).startswith("/home/smarton/fasth3/data/t1112/cache-"), cache_root
    errors_file = ROOT / "errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else {}
    prompt = json.loads(CASES.read_text())["ex4"]["video_prompt"]
    assert (len(prompt), hashlib.sha256(prompt.encode()).hexdigest()[:12]) == (1215, "f5588a0c87f7")
    first = Image.open(FRAME)
    first.load()
    assert first.size == (WIDTH, HEIGHT) and first.mode == "RGB", (first.size, first.mode)
    frame_sha = hashlib.sha256(FRAME.read_bytes()).hexdigest()[:16]

    st_torch.load_file = _load_picked
    built = []
    real_load_model = pm.cache.load_model

    def load_model(tt_model, *a, **kw):  # the transformer's device weights: built from the state, never written to a cache
        if getattr(kw.get("get_torch_state_dict"), "__name__", "") == "_read_transformer_state":
            kw["create_cache"] = False
            was = tt_model.is_loaded()
            t = time.perf_counter()
            real_load_model(tt_model, *a, **kw)
            if not was:
                built.append({"subfolder": kw.get("subfolder"), "build_s": round(time.perf_counter() - t, 1), "job": JOB})
                logger.info(f"t1112 transformer device weights built from the state dict, not cached: {built[-1]}")
            return None
        return real_load_model(tt_model, *a, **kw)

    pm.cache.load_model = load_model
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    assert pipeline.transformer_file.resolve() == TURBO.resolve(), pipeline.transformer_file
    assert pipeline._lowres_weights() == policy.EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0)
    assert pipeline._pdd is None and pipeline._requested_sol_schedule() is None
    pipeline._warming_audio_trace, pipeline.trace_audio = getattr(pipeline, "trace_audio", False), False  # as task 1094
    leaf = cache_root / "minimax-h3" / f"{pipeline._transformer_cache_name()}_{pipeline._dit_weight_mode()}"
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3),
                            "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
                            "cache_leaf": str(leaf), "cache_leaf_there_before_the_first_request": leaf.exists(),
                            "transformer_loaded_at_create": pipeline._transformer.is_loaded(), "built": list(built),
                            "trace_denoise": pipeline.trace_denoise, "switches": switches,
                            "attention": "dense (H3_SOL_ATTN=0)", "seeds": SEEDS, "frame_sha256": frame_sha,
                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "prompt_chars": len(prompt)})

    assert not leaf.exists(), f"a transformer leaf is in the arm's cache folder: {leaf}"

    def pick_state():
        """How this job's device weights came to be: built in this job from the state handed to the loader, or nothing."""
        if not built or leaf.exists():
            return None
        return {**PICK, "how": "fused and built in this job", "built": built[0]} if PICK.get("job") == JOB else None

    cur = {}
    sched, draw = pipeline._build_schedulers, pm.draw_request_latents

    def schedulers(n):
        video, audio = sched(n)
        cur["sigmas"] = {k: [round(float(x), 6) for x in torch.as_tensor(getattr(s, "sigmas", [])).flatten().tolist()]
                         for k, s in (("video", video), ("audio", audio))}
        cur["scheduler"] = type(video).__name__
        return video, audio

    def noise(generator, **kw):
        out = draw(generator, **kw)
        if "noise" not in cur:
            cur["noise"] = {k: (_sha(x), list(x.shape)) for k, x in zip(("condition", "video", "audio"), out) if x is not None}
        return out

    pipeline._build_schedulers, pm.draw_request_latents = schedulers, noise

    def render(seed):
        name = f"{ARM}-s{seed}"
        need = 12.0 + FORWARDS * 1.85 * 1.05 + 45.0 + (0.0 if pipeline._transformer.is_loaded() else 200.0)
        if time.time() + need > DEADLINE:
            short.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        marks, steps, lines = {}, [], []
        cur.clear()

        def on_event(event):
            now, k = time.perf_counter(), type(event).__name__
            if k == "DenoiseStep":
                steps.append(now)
            elif k in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300])
                          if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"
        load1 = round(os.getloadavg()[0], 1)
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(prompt, seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES,
                           height=HEIGHT, width=WIDTH, image=first.copy())
        except Exception as e:  # noqa: BLE001 - recorded
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {"name": name, "case": "ex4", "keyframes": "start frame only", "seed": seed, "frames": FRAMES,
               "width": WIDTH, "height": HEIGHT, "num_inference_steps": FORWARDS + 1, "forwards": len(steps),
               "attention": "dense (H3_SOL_ATTN=0)", "attention_log": [x for x in lines if "attention: " in x][:12],
               "sigmas": cur.get("sigmas"), "scheduler": cur.get("scheduler"), "noise": cur.get("noise"),
               "sampler_env": os.environ.get("MINIMAX_H3_SAMPLER", "unset: the pipeline's default"),
               "frame_sha256": frame_sha, "pick": pick_state(),
               "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
               "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
               "load1": load1, "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "log": lines[:80]}
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        if error is None and len(steps) != FORWARDS:
            error = AssertionError(f"{len(steps)} forwards, wanted {FORWARDS}")
        if error is None and any("low-res first" in x or "refine pass" in x for x in lines):
            error = AssertionError("the request took a two-pass branch")
        if error is None and rec["pick"] is None:
            error = AssertionError("the device weights are not this arm's: not built in this job from its state, or a cache leaf exists")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:1200]
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            video = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
            video.tofile(ROOT / f"{name}.yuv")
            rec["raw"] = {"shape": list(video.shape), "dtype": str(video.dtype), "fps": float(out.fps)}
            rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(video)).cast('B')):08x}"
            try:  # the sound, for the export's AAC track: interleaved float32 samples
                au = out.audio.detach().float().cpu().numpy() if hasattr(out.audio, "detach") else np.asarray(out.audio)
                au = au.reshape(-1, au.shape[-1])
                np.ascontiguousarray(au.T, dtype=np.float32).tofile(ROOT / f"{name}.f32")
                rec["audio"] = {"channels": int(au.shape[0]), "samples": int(au.shape[1]), "rate": int(out.sampling_rate)}
            except Exception as e:  # noqa: BLE001 - the clip's frames are the result; a lost sound track is recorded
                rec["audio_error"] = f"{type(e).__name__}: {e}"[:300]
            (ROOT / f"{name}.ok").write_text(JOB + "\n")
            rec["ok"] = True
        _append("renders.jsonl", rec)
        logger.info(f"t1112 {name}: {'ok' if rec.get('ok') else rec.get('error')} render {rec['render_s']} s "
                    f"forwards {len(steps)} attention {rec['attention_log'][:2]}")
        return True

    def todo():
        return [s for s in SEEDS if not (ROOT / f"{ARM}-s{s}.ok").exists() and errors.get(f"{ARM}-s{s}", 0) < 2]

    try:
        for seed in todo():
            try:
                if not render(seed):
                    break
            except Exception as e:  # noqa: BLE001 - a clip's own set-up or saving failed: recorded, the job goes on
                name = f"{ARM}-s{seed}"
                errors[name] = errors.get(name, 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": name, "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1112 {name}: {type(e).__name__}: {e}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    left = [f"{ARM}-s{s}" for s in todo()]
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB} left: {' '.join(left) or 'none'}\n")
    _append("setup.jsonl", {"kind": "end", "stopped": stopped[:1], "short": short[:1], "left": left, "errors": errors})
