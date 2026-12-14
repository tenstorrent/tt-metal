"""task 1792: device driver for the per-forward comparison of our Flash with the authors' CPU reference.

One process per case, under the Sol worker env file of task 1779 (H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1
H3_SOL_DENSE_LAYERS=0), seed 42, 6 forwards, 107 frames, 1344x768:

  T1792_CASE=text   scene st1 (cafe prompt), text alone
  T1792_CASE=fl     scene ex4 (plain hedgehog prompt), first + last picture (T1205_FRAME, T1205_END)

  arm     per-job keys                   forwards that run dense (1-based)
  warm    none                           1         the untimed warm-up clip: no dump, no row
  dense   H3_SOL_DENSE_JOB=1             1-6       the attention that is served
  t2      H3_SOL_SPARSE_STEPS_JOB=2-4    1, 5, 6
  nv      H3_SOL_SPARSE_STEPS_JOB=3-6    1, 2      NVIDIA SOL-H3's forward schedule ONLY (its 4 dense edge blocks and
                                                   its INT8 weights are not copied: every block sparse, bf16)
  plain   H3_SOL_DENSE_JOB=1             1-6       the dense clip once more WITHOUT the dump (T1792_PLAIN=0 drops it):
                                                   its hashes against the dense arm's show the dump changes nothing

The machinery is task 1779's drive1779.py, loaded unchanged from the file T1792_BASE names (the pipeline load, the
served ladder, the clip records, the stop path, the test `test_t1205`). This file adds:

  - the keys of each arm: the tree reads the per-job keys from os.environ on every denoise (`_is_sol_dense_step`), so
    one process runs all arms. drive1779's `_render` sets keys from the clip token (-d5, -d2; it cannot name 3-6), so
    the keys are set again here at the pipeline call, after `_render`'s own, and what each forward was set to is
    checked against the arm (line `T1792 arm ... ok=`). drive1779's own `T1762 tail ... ok=False` for the nv and plain
    clips is expected: its rule knows dense tails only.
  - the per-forward dump of tt-project/t1517/drive_dump1517.py, into <out>/<case>-<arm>/ (float32 .npy, row form):
        start-video.npy, start-audio.npy   the host rows handed to the denoise (condition rows first), fp32
        fNN-x.npy,  fNN-xa.npy             forward NN's input latent (video, audio), target rows only, NN from 00
        fNN-v.npy,  fNN-va.npy             forward NN's output (the velocity), target rows only
        final-video.npy, final-audio.npy   what the denoise returns (condition rows first)
    The latent after forward NN is the input of forward NN+1 (the step is applied on the device, in place).
    The dump only reads: each tensor is copied to the host (bf16 on the device, saved as float32). It adds a device
    sync after each forward and the read-back time (`read_back_s`), so the seconds of this job are NOT timing rows.
  - <out>/rows.jsonl: one line per arm (a second line for an arm replaces the first: readers take the last one),
    <out>/warm.jsonl for the warm-up clip, <out>/<case>-<arm>/DONE once the arm's row is written and checked.

Resume: an arm whose DONE file and mp4 exist is skipped (drive1779 skips a clip whose mp4 exists); an arm with an mp4
and no DONE is rendered again.

Env (set by devjob1792.sh): T1792_CASE, T1792_OUT, T1792_BASE, T1792_PLAIN, and drive1779's own (T1205_ROOT = <out>/run,
T1205_LABEL, T1205_CASES, T1205_FRAME, T1205_END, T1205_DEADLINE, T1205_JOB, T1205_STOP_FILE, T1712_SERVED=1,
T1700_ARM=served, ...). T1205_PLAN is set here.
"""
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CASE = os.environ["T1792_CASE"]
OUT = Path(os.environ["T1792_OUT"])
BASE = os.environ["T1792_BASE"]
PLAIN = os.environ.get("T1792_PLAIN", "1") == "1"
LABEL = os.environ["T1205_LABEL"]
SEED, FRAMES = 42, 107
# T1792_FORWARDS=4: the card's 4-step grid (order o885). The base is then task 1801's drive1801.py (drive1779 with the
# clip's own forward count: -d3 every forward dense, -d1 sparse on 2-3, -d0 sparse on 2-4).
FORWARDS = int(os.environ.get("T1792_FORWARDS", "6"))
if FORWARDS not in (4, 6):
    raise RuntimeError(f"T1792 refused: T1792_FORWARDS={FORWARDS} is not 4 or 6")
SCENES = {"text": ("st1", "t"), "fl": ("ex4", "e")}
if CASE not in SCENES:
    raise RuntimeError(f"T1792 refused: T1792_CASE={CASE!r} is not text or fl")
SCENE, MODE = SCENES[CASE]
CORE = f"{SCENE}s-n{FRAMES}-f{FORWARDS}-{MODE}-s{SEED}"
# arm: (drive1779's plan token, the per-job keys, the dense flag of each forward, dump)
if FORWARDS == 6:
    ARMS = {
        "warm": ("w" + CORE, {}, [True, False, False, False, False, False], False),
        "dense": (CORE + "-d5", {"H3_SOL_DENSE_JOB": "1"}, [True] * 6, True),
        "t2": (CORE + "-d2", {"H3_SOL_SPARSE_STEPS_JOB": "2-4"}, [True, False, False, False, True, True], True),
        "nv": (CORE, {"H3_SOL_SPARSE_STEPS_JOB": "3-6"}, [True, True, False, False, False, False], True),
        "plain": (CORE + "-d4", {"H3_SOL_DENSE_JOB": "1"}, [True] * 6, False),
    }
    ORDER = ["warm", "dense", "t2", "nv"] + (["plain"] if PLAIN else [])
else:
    ARMS = {
        "warm": ("w" + CORE, {}, [True, False, False, False], False),
        "dense": (CORE + "-d3", {"H3_SOL_DENSE_JOB": "1"}, [True] * 4, True),
        "s23": (CORE + "-d1", {"H3_SOL_SPARSE_STEPS_JOB": "2-3"}, [True, False, False, True], True),
        "s24": (CORE + "-d0", {"H3_SOL_SPARSE_STEPS_JOB": "2-4"}, [True, False, False, False], True),
        "plain": (CORE + "-d2", {"H3_SOL_DENSE_JOB": "1"}, [True] * 4, False),
    }
    ORDER = ["warm", "dense", "s23", "s24"] + (["plain"] if PLAIN else [])
NAME = {a: f"{LABEL}-{ARMS[a][0]}" for a in ORDER}
ARM_OF = {v: k for k, v in NAME.items()}
FILE_KEYS = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.25", "H3_SOL_DENSE_STEPS": "1", "H3_SOL_DENSE_LAYERS": "0"}
JOB_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_SPARSE_STEPS_JOB")
UNSET_KEYS = ("H3_SOL_SPARSE_STEPS", "H3_SOL_DENSE_STEPS_JOB", "H3_SOL_POOLED")
TIMING_NOTE = (
    "not a timing row: each forward of a dump arm is followed by a device sync and a read-back of 4 tensors "
    "(read_back_s), and the clip is a single sample"
)

_bad = {k: os.environ.get(k) for k, v in FILE_KEYS.items() if os.environ.get(k) != v}
if _bad:  # at import: pytest ends with a collection error, the device is never opened
    raise RuntimeError(f"T1792 refused: the Sol worker env file's keys are {FILE_KEYS}, the environment has {_bad}")
_bad = {k: os.environ[k] for k in (*JOB_KEYS, *UNSET_KEYS) if k in os.environ}
if _bad:
    raise RuntimeError(f"T1792 refused: set in the job's environment, and each arm sets or needs them unset: {_bad}")


def _resume():
    """An arm is kept when its DONE file and its mp4 are both there. Anything less is rendered again: drive1779 skips a
    clip whose mp4 exists, so the mp4 of an arm without DONE goes (its dump is cleared when the arm starts again)."""
    root = Path(os.environ["T1205_ROOT"])
    kept = []
    for arm in ORDER:
        if arm == "warm":
            continue
        done, mp4 = OUT / f"{CASE}-{arm}" / "DONE", root / f"{NAME[arm]}.mp4"
        if done.is_file() and mp4.is_file():
            kept.append(arm)
            continue
        mp4.unlink(missing_ok=True)
        done.unlink(missing_ok=True)
    return kept


OUT.mkdir(parents=True, exist_ok=True)
KEPT = _resume()
os.environ["T1205_PLAN"] = ",".join(ARMS[a][0] for a in ORDER)

_spec = importlib.util.spec_from_file_location("drive1779_base", BASE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1779_base"] = d
_spec.loader.exec_module(d)  # its own refusals raise here, before the device open

import ttnn  # noqa: E402
from loguru import logger  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import (  # noqa: E402
    MiniMaxH3Transformer3DModel,
)
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline  # noqa: E402
from models.tt_dit.utils.tensor import local_device_to_torch  # noqa: E402

if not (d.SOL_ALL and d.SERVED and d.FIRST == "flash" and d.ARM == "served"):
    raise RuntimeError(
        f"T1792 refused: drive1779 read SOL_ALL={d.SOL_ALL} SERVED={d.SERVED} FIRST={d.FIRST} ARM={d.ARM}; "
        "this job is the served Flash load under the Sol worker env file"
    )
_names = [c.get("name") for c in d._plan()]
if _names != [NAME[a] for a in ORDER] or any(c["frames"] != FRAMES or c["seed"] != SEED for c in d._plan()):
    raise RuntimeError(f"T1792 refused: drive1779's plan {_names} is not this driver's {[NAME[a] for a in ORDER]}")

# what the clip at hand is; `live` is set only inside the request's own denoise of a dump arm
ST = {"arm": None, "dir": None, "live": None, "calls": 0, "env": None, "prompt": None, "denoise": [], "warm_denoise": 0}


def _err(e):
    return f"{type(e).__name__}: {e}"[:300]


def _save(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _host_rows(t):
    return np.ascontiguousarray(t.detach().float().cpu().numpy())


def _keep(live, kind, i, tensor):
    """Copy one device tensor to the host and save its real rows. Read only; an error is kept, never raised (the clip
    goes on and the arm fails its check)."""
    name = f"{live['prefix']}f{i:02d}-{kind}.npy"
    try:
        t = local_device_to_torch(tensor).float()
        _save(live["dir"] / name, np.ascontiguousarray(t.reshape(-1, t.shape[-1])[: live["rows"][kind]].numpy()))
        live["files"].append(name)
    except Exception as e:  # noqa: BLE001
        live["errors"].append(f"{name}: {_err(e)}")


# ---- the pipeline call: the arm's keys ----------------------------------------------------------------------------
_call0 = MiniMaxH3FlashPipeline.__call__


def _call1792(self, prompt, *args, **kw):
    arm = ST["arm"]
    if arm is None:
        return _call0(self, prompt, *args, **kw)
    for k in JOB_KEYS:  # drive1779's `_render` set its token's keys just before this call: the arm's replace them
        os.environ.pop(k, None)
    os.environ.update(ARMS[arm][1])
    bad = {k: os.environ[k] for k in UNSET_KEYS if k in os.environ}
    if bad:
        raise RuntimeError(f"T1792: set in the environment at the call of arm {arm}: {bad}")
    ST["calls"] += 1
    ST["env"] = {k: os.environ.get(k) for k in (*FILE_KEYS, *JOB_KEYS, *UNSET_KEYS)}
    ST["prompt"] = {
        "chars": len(prompt),
        "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "pictures": [k for k in ("image", "last_image") if kw.get(k) is not None],
        "request": {k: kw.get(k) for k in ("seed", "num_frames", "height", "width", "num_inference_steps")},
    }
    return _call0(self, prompt, *args, **kw)


MiniMaxH3FlashPipeline.__call__ = _call1792

# ---- the denoise: the rows it gets and returns, and the window in which the forwards are dumped ---------------------
_denoise0 = MiniMaxH3FlashPipeline._denoise  # the base pipeline's, found through the class
_SIG = inspect.signature(_denoise0)


def _denoise1792(self, *args, **kw):
    if ST["arm"] is None:
        return _denoise0(self, *args, **kw)
    if getattr(self, "_warming", False):  # a warm-up denoise inside the call is not the request's
        ST["warm_denoise"] += 1
        return _denoise0(self, *args, **kw)
    n = len(ST["denoise"])
    rec = {"call": n, "errors": []}
    ST["denoise"].append(rec)
    live, folder, prefix = None, ST["dir"], "" if n == 0 else f"c{n}-"
    try:
        b = _SIG.bind(self, *args, **kw).arguments
        layout, video, audio = b["layout"], b["video_rows"], b["audio_rows"]
        cond_v, cond_a = int(layout.num_condition_video_rows), int(layout.num_condition_audio_rows)
        target_v, target_a = int(video.shape[0]) - cond_v, int(audio.shape[0]) - cond_a
        caps = getattr(self, "arena_caps", None)
        rec.update(
            video_rows=int(video.shape[0]),
            audio_rows=int(audio.shape[0]),
            cond_video_rows=cond_v,
            cond_audio_rows=cond_a,
            target_video_rows=target_v,
            target_audio_rows=target_a,
            prompt_rows=int(layout.text_indices.shape[0]),  # the prompt's rows in the packed sequence (`l_len`)
            prompt_cap=None if caps is None else int(caps.prompt),
            sequence_length=int(layout.sequence_length),
            first_stage=bool(b.get("first_stage", False)),
            num_latent_frames=int(b["num_latent_frames"]),
        )
        try:  # the grid the steps are taken on: next = sample + coefficient * output
            for key, sch in (("video", b["scheduler"]), ("audio", b["audio_scheduler"])):
                rec[f"{key}_sigmas"] = [float(s) for s in sch.sigmas]
                rec[f"{key}_step_coefficient"] = [float(sch.step_coefficient(i)) for i in range(len(sch.timesteps))]
        except Exception as e:  # noqa: BLE001 - a record only
            rec["grid_error"] = _err(e)
        if folder is not None:
            _save(folder / f"{prefix}start-video.npy", _host_rows(video))
            _save(folder / f"{prefix}start-audio.npy", _host_rows(audio))
            live = {
                "dir": folder,
                "prefix": prefix,
                "i": 0,
                "rows": {"x": target_v, "v": target_v, "xa": target_a, "va": target_a},
                "mesh": self.mesh_device,
                "forward_s": [],
                "read_s": [],
                "traced": [],
                "files": [f"{prefix}start-video.npy", f"{prefix}start-audio.npy"],
                "errors": [],
            }
    except Exception as e:  # noqa: BLE001 - the clip goes on; the arm then fails its check
        rec["errors"].append(f"before the denoise: {_err(e)}")
        live = None
    ST["live"] = live
    try:
        out = _denoise0(self, *args, **kw)
    finally:
        ST["live"] = None
        if live is not None:
            rec.update(
                forwards=live["i"],
                forward_s=live["forward_s"],
                read_back_s=live["read_s"],
                traced=live["traced"],
                files=live["files"],
            )
            rec["errors"] += live["errors"]
    if folder is not None:
        try:  # what the denoise returns: host rows, condition rows first
            _save(folder / f"{prefix}final-video.npy", _host_rows(out[0]))
            _save(folder / f"{prefix}final-audio.npy", _host_rows(out[1]))
            rec.setdefault("files", []).extend([f"{prefix}final-video.npy", f"{prefix}final-audio.npy"])
        except Exception as e:  # noqa: BLE001
            rec["errors"].append(f"after the denoise: {_err(e)}")
    return out


MiniMaxH3FlashPipeline._denoise = _denoise1792

# ---- the forward: its input latents before, its velocities right after (the step that follows is in place) ----------
_forward0 = MiniMaxH3Transformer3DModel.forward


def _forward1792(self, *args, **kw):
    live = ST["live"]
    if live is None:
        return _forward0(self, *args, **kw)
    i = live["i"]
    live["i"] = i + 1
    t0 = time.perf_counter()
    _keep(live, "x", i, kw.get("video_1BVC"))
    _keep(live, "xa", i, kw.get("audio_1BAC"))
    t1 = time.perf_counter()
    out = _forward0(self, *args, **kw)
    try:  # the forward's own seconds end here; the read-back that follows is counted apart
        ttnn.synchronize_device(live["mesh"])
    except Exception as e:  # noqa: BLE001
        live["errors"].append(f"sync after f{i:02d}: {_err(e)}")
    t2 = time.perf_counter()
    _keep(live, "v", i, out[0])
    _keep(live, "va", i, out[1])
    t3 = time.perf_counter()
    live["forward_s"].append(round(t2 - t1, 4))
    live["read_s"].append(round((t1 - t0) + (t3 - t2), 4))
    live["traced"].append(bool(kw.get("traced", False)))
    return out


MiniMaxH3Transformer3DModel.forward = _forward1792

# ---- one clip: the arm's folder, drive1779's render, the row ----------------------------------------------------------
_render0 = d._render


def _clear(folder):
    for p in folder.iterdir():
        if p.is_file() and (p.suffix in (".npy", ".tmp") or p.name == "DONE"):
            p.unlink()


def _clip_record(name):
    try:
        return json.loads((d.ROOT / f"{name}.json").read_text())
    except Exception:  # noqa: BLE001
        return {}


def _row(arm, c, folder, flags, clip_s):
    token, keys, want, dump = ARMS[arm]
    name = c["name"]
    clip = _clip_record(name)
    den = ST["denoise"]
    one = den[0] if den else {}
    mp4 = d.ROOT / f"{name}.mp4"
    bad = []
    if flags[-FORWARDS:] != want:
        bad.append(f"the forwards' dense flags are {flags}, the arm's are {want}")
    if ST["calls"] < 1:
        bad.append("the pipeline call was not seen: the arm's keys were not set")
    env = ST["env"] or {}
    if {k: env.get(k) for k in JOB_KEYS} != {k: keys.get(k) for k in JOB_KEYS}:
        bad.append(f"per-job keys at the call are {[env.get(k) for k in JOB_KEYS]}, the arm's are {keys}")
    if len(den) != 1:
        bad.append(f"{len(den)} denoise calls of the request (1 expected)")
    if (
        clip.get("seed") != SEED
        or clip.get("forwards") != FORWARDS
        or (clip.get("request") or {}).get("num_frames") != FRAMES
    ):
        bad.append(f"the clip record is not seed 42, {FORWARDS} forwards, 107 frames")
    if not mp4.is_file():
        bad.append("no mp4")
    files = list(one.get("files") or [])
    if dump:
        if one.get("forwards") != FORWARDS:
            bad.append(f"{one.get('forwards')} forwards dumped ({FORWARDS} expected; a step cache or another route ran)")
        if one.get("errors"):
            bad.append(f"dump errors: {one['errors'][:3]}")
        expect = [f"f{i:02d}-{k}.npy" for i in range(FORWARDS) for k in ("x", "xa", "v", "va")]
        expect += ["start-video.npy", "start-audio.npy", "final-video.npy", "final-audio.npy"]
        missing = [f for f in expect if not (folder / f).is_file()]
        if missing:
            bad.append(f"{len(missing)} dump files missing: {missing[:4]}")
    st, fs = clip.get("step_t") or [], clip.get("forward_start_t") or []
    prompt = ST["prompt"] or {}
    row = {
        "task": 1792,
        "case": CASE,
        "arm": arm,
        "ok": not bad,
        "bad": bad,
        "clip": name,
        "scene": SCENE,
        "mode": clip.get("mode"),
        "seed": SEED,
        "frames": FRAMES,
        "forwards": FORWARDS,
        "size": [d.REQUEST.get("width"), d.REQUEST.get("height")],
        "env": env,
        "job_keys": keys,
        "dense_flags": flags[-FORWARDS:],
        "dense_flags_want": want,
        "dense_flags_all": flags,
        "pipeline_calls": ST["calls"],
        "warm_denoise_in_call": ST["warm_denoise"],
        "dump": dump,
        # seconds: the forward alone (with a sync), the dump's read-back, and drive1779's wall time of each forward
        "forward_s": one.get("forward_s"),
        "read_back_s": one.get("read_back_s"),
        "step_wall_s": [round(b - a, 3) for a, b in zip(fs, st)] if len(fs) == len(st) else None,
        "call_s": clip.get("call_s"),
        "clip_s": round(float(clip_s), 3),
        "timing_note": TIMING_NOTE,
        "traced": one.get("traced"),
        "prompt_rows": one.get("prompt_rows"),
        "prompt_cap": one.get("prompt_cap"),
        "prompt_chars": prompt.get("chars"),
        "prompt_sha256": prompt.get("sha256"),
        "prompt_sha256_cases_file": (d.CASES.get(SCENE) or {}).get("sha256"),
        "pictures": prompt.get("pictures"),
        "request": prompt.get("request"),
        "packed_rows": clip.get("rows"),
        "padded": clip.get("padded"),
        "denoise": [
            {k: v for k, v in x.items() if k not in ("files", "forward_s", "read_back_s", "traced")} for x in den
        ],
        "sigmas_events": clip.get("sigmas"),
        "sol_schedule": clip.get("sol_schedule"),
        "noise_sha256": clip.get("noise_sha256"),
        "latent_sha256": clip.get("latent_sha256"),
        "latent_shape": clip.get("latent_shape"),
        "frames_sha256": clip.get("frames_sha256"),
        "audio_sha256": clip.get("audio_sha256"),
        # paths below are relative to out_root (the same after the fetch)
        "out_root": str(OUT),
        "dump_dir": f"{CASE}-{arm}" if dump else None,
        "dump_files": files,
        "final_video": f"{CASE}-{arm}/final-video.npy" if dump else None,
        "final_audio": f"{CASE}-{arm}/final-audio.npy" if dump else None,
        "mp4": f"run/{name}.mp4",
        "decode_rows": f"run/{name}.rows.npy",
        "clip_json": f"run/{name}.json",
        "tree": os.environ.get("T1205_SHA"),
        "build": os.environ.get("T1700_BUILD"),
        "job": d.JOB,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if arm == "plain":  # the dense clip without the dump: equal hashes say the dump changed nothing
        ref = _clip_record(NAME["dense"])
        same = {
            k: (clip.get(k) == ref.get(k) if clip.get(k) and ref.get(k) else None)
            for k in ("latent_sha256", "frames_sha256", "audio_sha256")
        }
        row["same_as_dense"] = same
        logger.info(f"T1792 dump-check {CASE}: plain (no dump) against dense (dump): {json.dumps(same)}")
    with open(OUT / ("warm.jsonl" if arm == "warm" else "rows.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    if arm != "warm" and not bad:
        (folder / "DONE").write_text(f"{name} {row['at']}\n")
    read = one.get("read_back_s")
    logger.info(
        f"T1792 arm {CASE} {arm}: ok={not bad} keys={json.dumps(keys)} flags={json.dumps(flags[-FORWARDS:])} "
        f"forwards_dumped={one.get('forwards') if dump else None} read_back_s={round(sum(read), 2) if read else None} "
        f"call_s={clip.get('call_s')} prompt_rows={one.get('prompt_rows')} bad={json.dumps(bad)}"
    )


def _render1792(pipeline, c, req, image, first, last):
    arm = ARM_OF.get(c["name"])
    if arm is None:
        return _render0(pipeline, c, req, image, first, last)
    dump = ARMS[arm][3]
    folder = OUT / f"{CASE}-{arm}"
    if arm != "warm":
        folder.mkdir(parents=True, exist_ok=True)
        _clear(folder)  # a half-written dump of an earlier process
    ST.update(
        arm=arm, dir=folder if dump else None, live=None, calls=0, env=None, prompt=None, denoise=[], warm_denoise=0
    )
    dense0 = len(d._DENSE_SET)
    try:
        clip_s = _render0(pipeline, c, req, image, first, last)
    finally:
        ST.update(arm=None, dir=None, live=None)
        for k in JOB_KEYS:
            os.environ.pop(k, None)
    try:
        _row(arm, c, folder, [bool(x) for x in d._DENSE_SET[dense0:]], clip_s)
    except Exception as e:  # noqa: BLE001 - the next arm still runs; this one has no DONE
        logger.error(f"T1792 arm {CASE} {arm}: ok=False row not written: {_err(e)}")
    return clip_s


d._render = _render1792  # `_run_plan` looks `_render` up in drive1779's globals at each clip

logger.info(
    f"T1792 driver: case {CASE} (scene {SCENE}, mode {MODE}), plan {os.environ['T1205_PLAN']}, kept from an earlier job "
    f"{KEPT}, out {OUT}, base {BASE}"
)

# pytest collects these from this file: drive1779's stop gate (autouse) and its test, unchanged
_stop_gate = d._stop_gate
test_t1205 = d.test_t1205
