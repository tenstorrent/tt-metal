"""drive_t1123.py: task #1123's clips of one arm (label) in one blx04 job, lossless frames out (run1123.sh starts it).

A clip is a plan token <case>-<i|t>-s<seed>: case ex1-ex4, i = serving's start frame of the case, t = text only (both
are sent only the text after `Generated video:`), 10 s, 1344x768; clip name <label>-<token>. T1123_PLAN is what the
job must keep (all kept: the file `done`), T1123_OPT what it adds while the time allows. A clip is kept when
<name>.json exists (written last, after <name>.yuv and <name>.aud.npy); a later job of the label skips kept clips.
No warm-up clip and no in-job mp4: post1123.py exports on the CPU.

Kinds (T1123_KIND, set by run1123.sh):
  rig-lx   a transformer file (H3_TRANSFORMER_FILE, comfy_pruned) + the LightX2V adapter T1123_ADAPTER. The tree
           merges no adapter onto a transformer file (MiniMaxH3TurboPipeline merges in _read_safetensors; a file is
           read by _read_transformer_state), so AdapterOnFile adds the adapter's deltas to the converted state with
           the tree's own merge code (sorted order, bf16 results rounded with generator seed 0). The device weights
           are built from that dict, no cache read or written; the sha of three merged tensors goes to setup.jsonl.
           4 forwards (num_inference_steps 5), shifts 6/3, Euler, no CFG: what the tree and serving run LightX2V at.
  tree-lx  base H3 + the adapter as the tree runs it (cached device weights read, never written). Same settings.
  file     a transformer file as served (t8: the Turbo file, 8 forwards, shifts 12/3; cached weights read).
Attention (T1123_ATT): `dense` = H3_SOL_ATTN=0 at load (no sparse schedule is built, so no ring matmul runs at LoFi
either) and MINIMAX_H3_LOWRES_STEPS=0 (no low-res first steps); `served` = both unset, the tree's defaults for the
loaded weights, and the pattern that ran is recorded. Each clip's record names every speed default in force.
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
import torch
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as turbo
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1123_ROOT"])
DEADLINE = float(os.environ["T1123_DEADLINE"])
LABEL = os.environ.get("T1123_LABEL", "")
JOB = os.environ.get("T1123_JOB", "")
KIND = os.environ.get("T1123_KIND", "")
ATT = os.environ.get("T1123_ATT", "dense")
PLAN = [x for x in os.environ.get("T1123_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1123_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1123_ADAPTER", "")
FRAMES = Path(os.environ.get("T1123_FRAMES", "."))
# kind -> video shift, audio shift, forwards, num_inference_steps
SETTINGS = {"rig-lx": (6.0, 3.0, 4, 5), "tree-lx": (6.0, 3.0, 4, 5), "file": (12.0, 3.0, 8, 9)}
LX_DIGEST, LX_TARGETS = "97b775707bb5", 312

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SWITCHES = ("H3_SOL_ATTN", "H3_SOL_PRESET", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "MINIMAX_H3_LOWRES_STEPS")
REUSE = "MINIMAX_H3_PROMPT_REUSE"
REQUEST_ENV = (policy.SOL_DENSE_JOB_ENV, policy.SOL_DENSE_STEPS_JOB_ENV, REUSE)
FORWARD_S = 1.95
WIDTH, HEIGHT, N = 1344, 768, 243
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1123", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "sampler", "step cache", "AdaLN")
RIG = {}


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), **mem}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _sha(t):
    return hashlib.sha256(t.float().numpy().tobytes()).hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


class AdapterOnFile(MiniMaxH3TurboPipeline):
    """The Turbo pipeline's adapter merge (its _read_safetensors, which a transformer file never reaches) applied to
    the converted state of the transformer file: same loader, order, scale and bf16 rounding."""

    def _read_transformer_state(self):
        t0 = time.time()
        state = super()._read_transformer_state()
        assert self.transformer_file is not None and self.hyperflow is None, (self.transformer_file, self.hyperflow)
        generator = torch.Generator().manual_seed(0)
        shas, keys, picks = {}, [], (0, LX_TARGETS // 2, LX_TARGETS - 1)  # the three tensors check1123.py's "picked" names
        for key, delta in turbo.iter_h3_host_deltas(str(self.lora_path), ("",), scale=self.lora_strength):
            weight = state.get(key)
            if weight is None:
                raise KeyError(f"T1123 the adapter's {key} is not in {self.transformer_file.name}")
            if weight.shape != delta.shape:
                raise ValueError(f"T1123 {key}: file {tuple(weight.shape)}, adapter {tuple(delta.shape)}")
            pick = len(keys) in picks
            before = _sha(weight) if pick else None
            if weight.dtype == torch.bfloat16:
                state[key] = turbo._round_bf16_stochastic(weight.float() + delta, generator)
            else:
                state[key] = weight + delta.to(weight.dtype)
            if pick:
                shas[key] = {"before": before, "after": _sha(state[key]), "dtype": str(weight.dtype)}
            keys.append(key)
        self.merged_targets = len(keys)
        RIG.setdefault("merges", []).append({"targets": len(keys), "seconds": round(time.time() - t0, 1), "picked": shas})
        logger.info("T1123 rig merge " + json.dumps(RIG["merges"][-1]))
        return state


def clip_of(token):
    """token -> the clip's name, prompt case, prompt kind, seed and key-frame files."""
    m = re.fullmatch(r"(ex[1-4])-([it])-s(\d+)", token)
    assert m, f"plan token {token!r}"
    files = {"image": FRAMES / f"{m.group(1)}-first.png"} if m.group(2) == "i" else {}
    return {"name": f"{LABEL}-{token}", "token": token, "case": m.group(1), "prompt_kind": "start frame" if files else "text",
            "job_kind": "image" if files else "text", "seed": int(m.group(3)), "files": files}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1123(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert KIND in SETTINGS, f"kind {KIND!r} of label {LABEL} is not built in this driver"
    assert ATT in ("dense", "served"), ATT
    video_shift, audio_shift, forwards, asked = SETTINGS[KIND]
    cases = json.load(open(os.environ["T1123_CASES"]))
    if ATT == "dense":
        assert os.environ.get("H3_SOL_ATTN") == "0" and os.environ.get("MINIMAX_H3_LOWRES_STEPS") == "0", "a dense label runs with H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0"
    else:
        assert not any(k in os.environ for k in SWITCHES), f"a served label runs with {SWITCHES} unset"
    assert bool(ADAPTER) == (KIND != "file"), (KIND, ADAPTER)
    assert ("H3_TRANSFORMER_FILE" in os.environ) == (KIND != "tree-lx"), KIND
    for k in ("MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_STEP_CACHE", "MINIMAX_H3_SDPA_MM_FIDELITY"):
        assert k not in os.environ, f"{k} is set"
    for k in REQUEST_ENV:
        os.environ.pop(k, None)
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    for c, _ in clips:
        assert c["case"] in cases, c
        for f in c["files"].values():
            with Image.open(f) as im:
                assert im.size == (WIDTH, HEIGHT), f"{f}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1123_"))}

    # device weights: a rig builds them in memory from the merged dict; the other kinds read another owner's cached
    # leaf through a link. No kind writes a cache.
    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith(("transformer", "comfy")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            if KIND.startswith("rig"):
                entry["cache"] = "built in memory"
                return get0()
            entry["cache"] = "miss"  # converting takes 280-450 s (task #1060's jobs 720 and 727): no clip would fit
            _append("setup.jsonl", {"kind": "cache miss", **entry})
            raise RuntimeError(f"T1123 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1123 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)
    t0 = time.perf_counter()
    if KIND == "file":
        pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    else:
        cls = AdapterOnFile if KIND == "rig-lx" else MiniMaxH3TurboPipeline
        pipeline = cls.create_pipeline(**common, lora_path=ADAPTER, lora_strength=1.0, video_shift=video_shift, audio_shift=audio_shift)
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    file = getattr(pipeline, "transformer_file", None)
    file_digest = pm.safetensors_header_digest(file) if file is not None else None
    requested = pipeline._requested_sol_schedule()
    vae = pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "pipeline": type(pipeline).__name__, "run_kind": KIND, "attention_mode": ATT, "weights": weights,
        "transformer_file": str(file), "transformer_file_digest": file_digest, "adapter": ADAPTER or None,
        "adapter_digest": getattr(pipeline, "_lora_digest", None), "merged_targets": getattr(pipeline, "merged_targets", None),
        "rig": RIG or None, "transformer_weights": cached or None, "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
        "dit_weight_mode": pipeline._dit_weight_mode(), "trace_denoise": pipeline.trace_denoise, "switches": switches,
        "requested_sol": str(requested), "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": pipeline._sol_preset(),
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
        "vae": {k: str(getattr(vae, k, None)) for k in ("assemble_beside_decode", "decode_tile_overlap", "decoder_matmul_fidelity")},
        "host": _host(),
    })
    logger.info(f"T1123 load {load_s} s, kind {KIND}, weights {str(weights)[:12]}, file digest {str(file_digest)[:12]}, requested sol {requested}, "
                f"rig {json.dumps(RIG) if RIG else 'no'}")
    assert cached and len(cached) == 1, cached
    if KIND == "rig-lx":
        assert type(pipeline) is AdapterOnFile and pipeline.merged_targets == LX_TARGETS and len(RIG.get("merges", [])) == 1, RIG
        assert cached[0]["cache"] == "built in memory" and file is not None, cached
        assert pipeline._lora_digest.startswith(LX_DIGEST), pipeline._lora_digest
        want = {"a1": policy.EROS_MAX_V1_NON_TURBO, "a2": policy.EROS_MAX_V1_MYSTIC_FULL_025}[LABEL[:2]]
        assert file_digest == want, (file_digest, want)
    elif KIND == "tree-lx":
        assert str(weights).startswith(LX_DIGEST) and file is None and cached[0]["cache"] == "read", (weights, file, cached)
    else:
        assert weights == policy.EROS_MAX_V1_TURBO and cached[0]["cache"] == "read", (weights, cached)
    assert getattr(pipeline, "hyperflow", None) is None
    assert (pipeline.video_shift, pipeline.audio_shift) == (video_shift, audio_shift), (pipeline.video_shift, pipeline.audio_shift)
    assert ATT == "served" or requested is None, f"H3_SOL_ATTN=0 but a sparse schedule is requested: {requested}"
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0, sampler0 = pipeline._decode_video, ttnn.begin_trace_capture, pm.sampler

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": _sha(out[1]), "audio": _sha(out[2])})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    def sampler(*args, **kw):
        out = sampler0(*args, **kw)
        req.setdefault("sampler", []).append({"sampler": str(out), "job": str(args[2]) if len(args) > 2 else None,
                                              "attention": str(args[3]) if len(args) > 3 else None})
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture, pm.sampler = decode, capture, sampler
    compiled = set()

    def per_forward():
        best = 0.0
        try:
            for line in open(ROOT / "progress.jsonl"):
                r = json.loads(line)
                if r.get("job") == JOB and r.get("step", 0) > 1:
                    best = max(best, float(r["step_s"]))
        except OSError:
            pass
        return min(best, 2 * FORWARD_S) or FORWARD_S

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1123 out of time: {stopped[-1]}")
            return True
        return False

    def defaults_of(c):
        """Every speed default of the tree in force on this request, read from the pipeline (not from the switches)."""
        lat = pm.video_latent_num_frames(N)
        out = {}
        for name, call in (
            ("ring_matmul_lofi", lambda: bool(pipeline._ring_matmul_lofi(c["job_kind"], lat))),
            ("step_cache_threshold", lambda: float(pm._step_cache_threshold(
                pipeline._step_cache_default(asked, lat, keyframe_anchors=("first",) if c["files"] else ())))),
            ("sol_preset", lambda: pipeline._sol_preset()),
            ("requested_sol", lambda: str(pipeline._requested_sol_schedule())),
            ("adaln_precompute", lambda: "resident_adaln" in pipeline._dit_weight_mode()),
        ):
            try:
                out[name] = call()
            except Exception as e:
                out[name] = f"unknown: {type(e).__name__}: {e}"[:160]
        return out

    def render(c):
        name = c["name"]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        for k in REQUEST_ENV:
            os.environ.pop(k, None)
        os.environ[REUSE] = "0"
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=N, height=HEIGHT, width=WIDTH, **keys)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        schedule = getattr(pipeline, "_sol_schedule", None)
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        dense_ran = [True] * forwards if schedule is None else flags[-forwards:]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "prompt_kind": c["prompt_kind"], "seed": c["seed"], "forwards": forwards,
            "run_kind": KIND, "attention_mode": ATT, "size": f"{WIDTH}x{HEIGHT}", "frames": N,
            "frame_files": {k: str(f) for k, f in c["files"].items()},
            "frame_sha256": {k: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for k, f in c["files"].items()},
            "prompt_sha256": cases[c["case"]]["sha256"][:12], "prompt_chars": cases[c["case"]]["chars"],
            "weights": weights, "transformer_file": str(file), "transformer_file_digest": file_digest, "adapter": ADAPTER or None,
            "attention": "all dense: H3_SOL_ATTN=0 at load (no sparse schedule built), MINIMAX_H3_LOWRES_STEPS=0" if ATT == "dense"
            else "tree default: Sol and low-res switches unset, the schedule the tree applies to these weights and this job",
            "pattern_ran": "".join("d" if f else "s" for f in dense_ran), "sol_schedule": str(schedule),
            "lowres_first_steps_ran": sum(bool(x) for x in first), "defaults": defaults_of(c),
            "switches": {k: os.environ.get(k) for k in SWITCHES}, **req,
            "num_inference_steps": asked, "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:60],
        }
        checks = [
            (ATT == "served" or len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (ATT == "served" or len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (ATT == "served" or not any(first), "a low-res first stage ran on a dense label"),
            (ATT == "served" or all(dense_ran), f"a dense label ran {rec['pattern_ran']}"),
            (ATT == "served" or rec["defaults"]["ring_matmul_lofi"] is False, f"ring matmuls at LoFi on a dense label: {rec['defaults']}"),
            (rec["defaults"]["step_cache_threshold"] == 0.0, f"the step cache is on: {rec['defaults']}"),
            (all(x["sampler"] != "lcm" for x in req.get("sampler", [])), f"sampler {req.get('sampler')}"),
            (not any("prompt encode reused" in x for x in lines), "the prompt encode was reused with MINIMAX_H3_PROMPT_REUSE=0"),
        ]
        if error is None:
            bad = [why for ok, why in checks if not ok]
            if bad:
                error = AssertionError(f"{name}: {bad[0]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            rows = rows.detach().cpu()
            rec["latent_sha256"] = _sha(rows)
            rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if any(k in x for k in ("attention: ", "low-res", "lowres", "LoFi", "sampler"))][:8]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1123 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {rec['pattern_ran']}, noise {req.get('noise_sha256')}, "
                    f"latent {rec.get('latent_sha256')}, crc {rec['crc32']}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            layout = (len(c["files"]), forwards)
            need = 16.0 + forwards * per_forward() * 1.04 + (45.0 if layout not in compiled else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(layout)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1123 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture, pm.sampler = decode0, capture0, sampler0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1123 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")


# READY1123
