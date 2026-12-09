# READY1549
"""Task #1549, job B (the head to be pushed): one model load of served Mystic, then, in the plan's order:
  warmvae   the pipeline's own decode warm-up (`_warm_vae_decode`), cut to a subset of its canvases for time: the canvas
            that decodes a full wave, 1344x768, and the canvases the loop reaches in its first T1549_WARM_S seconds.
            Each kept canvas is decoded as `_warm_decode` does (served variant, then HiFi4), timed apart, with the
            programs each added. The skipped canvases are counted.
  render    one start-picture request (case ex4st, the static-camera text; seed 44, 4 s, 1344x768, 8 forwards, the
            tree's Euler, as task 1513's arm H1). The soundtrack decode is replaced by a stub (its first run compiles
            for about 100 s and no row here reads it). The rows the request hands its video decode are kept
            (st-s44.rows.npy) with the programs that decode added.
  <latent>:<mode>:<decodes>[:<tag>]   the device decode of a saved latent (`st` is the render's) with the head's
            default (mode default), with H3_VAE_DECODER_MM_FIDELITY=off (mode off), or with HiFi4 on one part of the
            decoder blocks alone (sdpa, attn = to_qkv + to_out, ff = ff1 + ff2). The first decode of an untagged arm
            is kept (<arm>.yuv, planar yuv420); each decode records seconds, crc32, profile and programs added.
An arm that raises is recorded (<arm>.err.json) and the next one runs. run1549b.sh copies this file beside the
minimax_h3 tests and runs it under pytest in one blx04 broker job."""

import hashlib
import importlib.util
import json
import os
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.vae.minimax_h3.decoder_minimax_h3 import MiniMaxH3ViTDecoder3d
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing import patchify_video_latents
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1549_ROOT"])
DEADLINE = float(os.environ["T1549_DEADLINE"])
LABEL = os.environ.get("T1549_LABEL", "")
JOB = os.environ.get("T1549_JOB", "")
PLAN = [t for t in os.environ.get("T1549_PLAN", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1549_LOAD_KEYS", "").split())
WARM_S = float(os.environ.get("T1549_WARM_S", "55"))
KEY = "H3_VAE_DECODER_MM_FIDELITY"
D = "/home/smarton/fasth3/data"
# name: (file, latent frames, what it is). 5D files are normalized latents (1, 24, F, 48, 84); row files are a job's
# token rows with the start picture's 1008 rows first. `st` is the rows of this job's own render.
LATENTS = {
    "ref": (os.environ.get("T1549_REFLAT", ""), 32, "Mystic v1tm025, ex4, seed 44, 4 s, the authors' code on CPU"),
    "o": (f"{D}/t1513/out/O/s44.latent5d.npy", 32, "Mystic v1tm025, ex4, seed 44, 4 s, device (task 1513 arm O)"),
    "m10": (f"{D}/t1125/out/m025/m025-ex4i-10-f8-t-s44.lat.npy", 72, "Mystic v1tm025, ex4i, seed 44, 10 s, device (task 1125)"),
    "st": ("", 32, "Mystic v1tm025, ex4st (static camera), seed 44, 4 s, this job's render"),
}  # fmt: skip
MODES = ("default", "off", "sdpa", "attn", "ff")
RENDER = {"case": "ex4st", "seed": 44, "seconds": 4, "forwards": 8, "height": 768, "width": 1344,
          "env": {"MINIMAX_H3_PROMPT_REUSE": "0", policy.PROMPT_KEYFRAMES_ENV: "0", "H3_SOL_DENSE_JOB": "1"}}  # fmt: skip
STATE_KEYS = ("tile_overlap", "decode_tile_overlap", "pack_spare_columns", "device_stitch", "stitch_exchange", "assemble_beside_decode", "waves_per_device")  # fmt: skip
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))


def _item(t):
    if t in ("warmvae", "render"):
        return (t, None, None, 0, "")
    p = t.split(":")
    assert len(p) in (3, 4) and p[0] in LATENTS and p[1] in MODES and p[2].isdigit() and int(p[2]) >= 1, t
    tag = p[3] if len(p) == 4 else ""
    return ("-".join([p[0], p[1]] + ([tag] if tag else [])), p[0], p[1], int(p[2]), tag)


class _OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 2**20, 1)
    return {**mem, "load1": os.getloadavg()[0]}


def _crc(a):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(a)).cast('B')):08x}"


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.float().numpy() if x.is_floating_point() else x.numpy()
    a = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return a.astype(np.float32) if a.dtype.kind == "f" else a


def _sampler():
    spec = importlib.util.spec_from_file_location("h3_sampler", os.environ["T1549_SAMPLER"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _render_inputs():
    prompt = json.load(open(os.environ["T1549_CASES"]))[RENDER["case"]]["video_prompt"]
    picture = Image.open(Path(os.environ["T1549_FRAMES"]) / "ex4-first.png").convert("RGB")
    frames = policy.get_num_frames(RENDER["seconds"])
    return prompt, picture, frames


def test_collect_names():  # CPU only: the names the job uses exist in the tree
    names = [_item(t)[0] for t in PLAN]
    assert PLAN and len(set(names)) == len(PLAN), PLAN
    assert pm.VAE_DECODER_FIDELITY_ENV == KEY
    for n in ("_decode_video", "_set_decode_tile_overlap", "create_pipeline", "_decoder_fidelity", "_warm_decode",
              "_warm_vae_decode", "_decode_on_frames", "_decode_audio", "_prepare_audio_decoder", "release_traces",
              "_release_denoise_traces"):  # fmt: skip
        assert hasattr(MiniMaxH3Pipeline, n), n
    assert hasattr(MiniMaxH3ViTDecoder3d, "set_matmul_fidelity")
    assert hasattr(ttnn.MathFidelity, "HiFi4") and len(pm.decodable_canvases()) > 1
    for name in {_item(t)[1] for t in PLAN} - {None, "st"}:
        assert os.path.exists(LATENTS[name][0]), LATENTS[name][0]
    if "render" in names:
        prompt, picture, frames = _render_inputs()
        assert len(prompt) > 100 and picture.size == (RENDER["width"], RENDER["height"]), (len(prompt), picture.size)
        assert pm.video_latent_num_frames(frames) == LATENTS["st"][1], frames
        mod = _sampler()
        assert callable(mod.use) and mod.EULER == "euler"
    if any(n.startswith("st-") for n in names):
        assert "render" in names and names.index("render") < min(i for i, n in enumerate(names) if n.startswith("st-"))


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1549(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    items = [_item(t) for t in PLAN]
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_VAE_TILE_OVERLAP") == "32", "as served: H3_VAE_TILE_OVERLAP=32"
    assert KEY not in os.environ, "the head's default: the decoder's fidelity key is unset at load"
    todo = [i for i in items if not (ROOT / f"{i[0]}.json").exists()]
    if not todo:
        (ROOT / "done").write_text(f"{JOB}\n")
        return
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # as task 1513: the transformer's cached weights load as a cache hit or the job ends
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if (
            not (sub.startswith("transformer") or sub.startswith("comfy_pruned"))
            or get0 is None
            or tt_model.is_loaded()
        ):
            return load0(tt_model, **kw)

        def get():
            _append("setup.jsonl", {"kind": "transformer cache miss", "subfolder": sub})
            raise RuntimeError(
                f"T1549 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        return load0(tt_model, **kw)

    pm.cache.load_model = load
    t0 = time.perf_counter()
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    pipeline.trace_audio = False
    pipeline._log_generation = True  # the 'VAE decode profile' line of each decode
    vae = pipeline._vae
    dec = vae.decoder
    programs = mesh_device.num_program_cache_entries
    state = lambda: {k: str(getattr(vae, k, "absent")) for k in STATE_KEYS}
    HIFI4, HIFI2 = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2
    fid = lambda c: str(getattr(c, "math_fidelity", None))

    def block0():  # what the first decoder block runs at
        b = dec.transformer_blocks[0]
        return {"sdpa": fid(b.attn.sdpa_compute_kernel_config), "to_qkv": fid(b.attn.to_qkv.compute_config),
                "to_out": fid(b.attn.to_out.compute_config), "ff1": fid(b.ff1.compute_config), "ff2": fid(b.ff2.compute_config)}  # fmt: skip

    prof = lambda: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in dict(getattr(vae, "last_decode_profile", None) or {}).items()}  # fmt: skip
    # the head's rule, read from the pipeline's own function: HiFi4 on every job but first + last jobs; off: none
    assert pipeline._decoder_fidelity(()) == HIFI4 and pipeline._decoder_fidelity(("first",)) == HIFI4
    assert pipeline._decoder_fidelity(("first", "last")) is None
    released = {"release_traces": 0, "_release_denoise_traces": 0}  # calls that drop traces, counted over the job
    for n in released:

        def counted(*a, _f=getattr(pipeline, n), _n=n, **k):
            released[_n] += 1
            return _f(*a, **k)

        setattr(pipeline, n, counted)
    _append("setup.jsonl", {"kind": "load", "seconds": round(time.perf_counter() - t0, 1), "plan": PLAN, "todo": [i[0] for i in todo],
                            "vae": state(), "block0": block0(), "env": {k: os.environ.get(k) for k in LOAD_KEYS}, "host": _host(),
                            "programs": programs(), "canvases": len(pm.decodable_canvases()), "unit": list(vae.decode_unit_shape()),
                            "coresident": getattr(pipeline, "coresident", None), "commit": os.environ.get("T1549_COMMIT")})  # fmt: skip
    cap = {}  # the render's hand-over to its video decode

    def rows_of(name):
        path, frames, what = LATENTS[name]
        a = np.load(path)
        if a.ndim == 5:
            assert tuple(a.shape) == (1, 24, frames, 48, 84), a.shape
            rows = patchify_video_latents(torch.from_numpy(a).float(), tuple(pipeline.patch_size))
        else:
            assert tuple(a.shape) == ((frames + 1) * 1008, 96), a.shape
            rows = torch.from_numpy(np.ascontiguousarray(a[1008:])).float()
        assert tuple(rows.shape)[-2:] == (frames * 1008, 96), rows.shape
        _append("setup.jsonl", {"kind": "latent", "name": name, "file": path, "what": what, "frames": frames, "std": round(float(rows.std()), 4),
                                "sha": hashlib.sha256(rows.numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
        return rows

    def set_fidelity(mode, anchors):
        if mode in ("default", "off"):  # through the pipeline's own function, as a job with these anchors gets it
            if mode == "off":
                os.environ[KEY] = "off"
            try:
                f = pipeline._decoder_fidelity(anchors)
            finally:
                os.environ.pop(KEY, None)
            assert f == (None if mode == "off" else HIFI4), (mode, f)
            dec.set_matmul_fidelity(f)
        else:  # HiFi4 on one part of every block, the rest at its own
            dec.set_matmul_fidelity(HIFI4)
            hi = [(b.attn.to_qkv.compute_config, b.attn.to_out.compute_config, b.attn.sdpa_compute_kernel_config,
                   b.ff1.compute_config, b.ff2.compute_config) for b in dec.transformer_blocks]  # fmt: skip
            dec.set_matmul_fidelity(None)
            for b, h in zip(dec.transformer_blocks, hi):
                if mode == "attn":
                    b.attn.to_qkv.compute_config, b.attn.to_out.compute_config = h[0], h[1]
                elif mode == "sdpa":
                    b.attn.sdpa_compute_kernel_config = h[2]
                else:
                    b.ff1.compute_config, b.ff2.compute_config = h[3], h[4]
        assert block0()["sdpa"] == str(HIFI4 if mode in ("default", "sdpa") else HIFI2), (mode, block0())

    def left():
        return DEADLINE - time.time()

    def warmvae(rec):
        if left() < 200:
            raise _OutOfTime("warmvae")
        warm0, w0, kept, skipped = pipeline._warm_decode, time.perf_counter(), [], []
        unit = vae.decode_unit_shape()[0]
        rec["vae"] = state()

        def warm(latents, *a):
            if a:  # a call that names its jobs runs as it is
                return warm0(latents, *a)
            shape = tuple(latents.shape[2:])
            wave = shape[0] != unit  # the canvas that decodes a full wave
            if not (wave or shape[1:] == (48, 84) or time.perf_counter() - w0 < WARM_S):
                skipped.append(list(shape))
                return
            for variant, jobs in (("served", (("first", "last"),)), ("hifi4", ((),))):
                p0, t1 = programs(), time.perf_counter()
                warm0(latents, jobs)
                kept.append({"latent": list(shape), "wave": wave, "variant": variant, "block0": block0()["sdpa"],
                             "seconds": round(time.perf_counter() - t1, 3), "programs_added": programs() - p0})  # fmt: skip

        pipeline._warm_decode = warm
        p0 = programs()
        try:
            pipeline._warm_vae_decode()
        finally:
            del pipeline._warm_decode
            hifi = [k for k in kept if k["variant"] == "hifi4"]
            rec.update(decodes=kept, canvases_decoded=len(hifi), canvases_skipped=len(skipped), skipped=skipped[:200],
                       programs_added=programs() - p0, wall_s=round(time.perf_counter() - w0, 2),
                       served_s=round(sum(k["seconds"] for k in kept if k["variant"] == "served"), 2),
                       hifi4_s=round(sum(k["seconds"] for k in hifi), 2),
                       hifi4_programs=[k["programs_added"] for k in hifi],
                       has_wave=any(k["wave"] for k in kept), has_1344x768=any(k["latent"][1:] == [48, 84] for k in kept))  # fmt: skip

    def render(rec):
        if left() < 230:
            raise _OutOfTime("render")
        prompt, picture, frames = _render_inputs()
        h3_sampler, marks, steps = _sampler(), {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                steps.append(round(now, 3))
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        dv0, so0, of0 = pipeline._decode_video, pipeline._set_decode_tile_overlap, pipeline._decode_on_frames

        def dv(vae_, rows, *a, **k):
            cap["rows"], cap["args"], cap["block0"] = rows.detach().clone(), a, block0()
            p0, t1 = programs(), time.perf_counter()
            out = dv0(vae_, rows, *a, **k)
            cap["decode"] = {"wall_s": round(time.perf_counter() - t1, 3), "programs_added": programs() - p0, "profile": prof(),
                             "on_frames": k.get("on_frames") is not None, "released": dict(released)}  # fmt: skip
            return out

        def so(*a, **k):
            cap["overlap"], cap["overlap_kw"] = a, k
            return so0(*a, **k)

        def of(*a, **k):
            cap["on_frames"], cap["on_frames_kw"] = a, k
            return of0(*a, **k)

        # the soundtrack decode is not run: its first run compiles for about 100 s and no row of this task reads it
        stubs = {"_decode_video": dv, "_set_decode_tile_overlap": so, "_decode_on_frames": of,
                 "_decode_audio": lambda *a, **k: torch.zeros(2, 16), "_prepare_audio_decoder": lambda: None}  # fmt: skip
        for k, v in stubs.items():
            setattr(pipeline, k, v)
        os.environ.update(RENDER["env"])
        rec.update(case=RENDER["case"], seed=RENDER["seed"], frames=frames, forwards=RENDER["forwards"], env=RENDER["env"],
                   picture=list(picture.size), prompt_chars=len(prompt), audio="stub (not decoded)", vae0=state(),
                   released0=dict(released), programs0=programs())  # fmt: skip
        t1 = time.perf_counter()
        try:
            with h3_sampler.use(pipeline, h3_sampler.EULER):
                out = pipeline(prompt, seed=RENDER["seed"], on_event=on_event, num_inference_steps=RENDER["forwards"] + 1,
                               num_frames=frames, height=RENDER["height"], width=RENDER["width"], image=picture)  # fmt: skip
        finally:
            for k in stubs:
                del pipeline.__dict__[k]
            for k in RENDER["env"]:
                os.environ.pop(k, None)
        a = _np(out.video)
        rec.update(render_s=round(time.perf_counter() - t1, 2), crc32=_crc(a), shape=list(a.shape), dtype=str(a.dtype),
                   sections={k: round(v[-1] - v[0], 2) for k, v in marks.items() if len(v) > 1}, steps=len(steps),
                   decode=cap.get("decode"), block0=cap.get("block0"), vae=state(), released=dict(released),
                   programs_added=programs() - rec["programs0"], cache_misses=str(getattr(pipeline, "last_program_cache_misses", None)),
                   decode_args=[x for x in cap["args"]], overlap_args=[str(x) for x in cap.get("overlap", ())],
                   rows=list(cap["rows"].shape))  # fmt: skip
        tmp = ROOT / "st-s44.rows.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, cap["rows"].float().numpy())
        os.replace(tmp, ROOT / "st-s44.rows.npy")
        tmp = ROOT / "st-render.yuv.tmp"
        a.tofile(tmp)
        os.replace(tmp, ROOT / "st-render.yuv")

    def decode(rec, name, mode, n, tag):
        frames = LATENTS[name][1]
        if left() < (25 if frames == 32 else 60):
            raise _OutOfTime(rec["arm"])
        if name == "st":
            assert "rows" in cap and "overlap" in cap and "on_frames" in cap, "the render kept no rows"
            rows, overlap, args = cap["rows"], cap["overlap"], cap["args"]
            okw = cap["overlap_kw"]
            anchors = tuple((overlap[1] if len(overlap) > 1 else okw.get("keyframe_anchors")) or ())
            on_frames = lambda: pipeline._decode_on_frames(*cap["on_frames"], **cap["on_frames_kw"])
        else:
            if name not in cache:
                cache[name] = rows_of(name)
            rows, overlap, okw, args, anchors, on_frames = cache[name], (None, (), frames, 48, 84, 8), {}, (frames, 48, 84, 0), (), lambda: None  # fmt: skip
        pipeline._set_decode_tile_overlap(*overlap, **okw)
        set_fidelity(mode, anchors)
        rec.update(latent=name, mode=mode, anchors=list(anchors), block0=block0(), frames=frames, vae=state(), runs=[])
        for i in range(n):
            p0, t1 = programs(), time.perf_counter()
            out = pipeline._decode_video(vae, rows, *args, on_frames=on_frames())
            wall = time.perf_counter() - t1
            a = _np(out)
            rec["runs"].append({"wall_s": round(wall, 3), "crc32": _crc(a), "shape": list(a.shape), "dtype": str(a.dtype),
                                "programs_added": programs() - p0, "host": _host(), "profile": prof()})  # fmt: skip
            if i == 0 and not tag:
                tmp = ROOT / f"{rec['arm']}.yuv.tmp"
                a.tofile(tmp)
                os.replace(tmp, ROOT / f"{rec['arm']}.yuv")
            del out, a
        rec["repeats"] = len({r["crc32"] for r in rec["runs"]}) == 1
        rec["released"] = dict(released)

    cache, errors = {}, []
    try:
        for arm, name, mode, n, tag in todo:
            rec = {"arm": arm, "t0": time.time(), "host0": _host()}
            try:
                if arm == "warmvae":
                    warmvae(rec)
                elif arm == "render":
                    render(rec)
                else:
                    decode(rec, name, mode, n, tag)
            except (_OutOfTime, KeyboardInterrupt):
                raise
            except Exception as e:  # noqa: BLE001  one arm's failure is recorded and the next arm runs
                rec["error"] = repr(e)[:1500]
                errors.append(arm)
                logger.exception(f"T1549 arm {arm} failed")
            finally:
                dec.set_matmul_fidelity(pipeline._decoder_fidelity(()))
            rec["seconds"] = round(time.time() - rec["t0"], 1)
            _append("arms.jsonl", rec)
            tmp = ROOT / f"{arm}.json.tmp"
            tmp.write_text(json.dumps({"job": JOB, **rec}, default=str))
            os.replace(tmp, ROOT / (f"{arm}.err.json" if "error" in rec else f"{arm}.json"))
            logger.info(f"T1549 arm {arm}: {json.dumps(rec, default=str)[:900]}")
    except _OutOfTime as e:
        (ROOT / "stopped").write_text(f"job {JOB}: out of time before arm {e}; kept {[i[0] for i in items if (ROOT / (i[0] + '.json')).exists()]}\n")  # fmt: skip
        logger.info(f"T1549 stopped before arm {e}")
        return
    except KeyboardInterrupt:
        (ROOT / "stopped").write_text(f"job {JOB}: stopped by a signal; kept {[i[0] for i in items if (ROOT / (i[0] + '.json')).exists()]}\n")  # fmt: skip
        raise
    finally:
        os.environ.pop(KEY, None)
    if errors:
        (ROOT / "stopped").write_text(f"job {JOB}: arms that raised: {errors}\n")
        return
    (ROOT / "done").write_text(f"{JOB}\n")
