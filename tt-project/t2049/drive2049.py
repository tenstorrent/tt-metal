"""Task 2049: the same-noise pair of the Flash small first forward, on the voice + anchored start picture form
(ref2va, references [start picture anchored "first", the voice], 10 s = 243 frames at 1344x768, 6 forwards).

Arms (T2049_CELLS, e.g. "D:52 S:52 D:42 S:42"; a cell is arm:seed[,seed], run in the order given):
  D  dense, as served: MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0.
  S  small first forward: MINIMAX_H3_FLASH_LOWRES_JOB=1, MINIMAX_H3_LOWRES_STEPS=1, MINIMAX_H3_LOWRES_SIZE=736x416,
     MINIMAX_H3_LOWRES_UPSCALE=learned, H3_SOL_ATTN=0: forward 1 at 736x416 (latent 26x46), the learned upscaler,
     re-noise to the shifted second sigma 0.982656 (raw grid value 0.825217), forwards 2-6 at full size.
The keys are set in the environment before each request (the pipeline reads them per request). The upscaler file
(MINIMAX_H3_LOWRES_UPSCALER) is read when the pipeline is built: the job script exports it for the whole process.

What "same noise" means. Both arms of a seed draw the request's noise once, at full size, through task 1808's hook
(arm b: task 1793's stream; its video and sound noise and the first picture's rows of its condition noise). The
hashes of the video, sound and condition noise of an S row must equal the D row's of the seed; an S row that differs
is rejected. Arm S draws nothing more:
  - its small forward starts from the lowest spatial frequencies of that same full-size video noise (the centre 26x46
    of each frame's 48x84 spectrum), and the start picture's small rows get the low frequencies of the same condition
    noise;
  - at the hand-off the upscaled clean estimate is mixed with the same full-size video noise at sigma 0.982656;
  - the sound noise is the same rows in both arms; its first step is taken beside the small picture.
So it is the same draw, not the same start tensor: forward 1 of S sees a 26x46 view of the noise D starts from, and
forwards 2-6 go on from that noise again. The row of an S clip carries the hashes that show it (small.noise,
small.handoff).

One untimed warm clip (seed 41, nothing kept) runs before an arm's first cell of a process. Resumable: a cell with a
`done` file is skipped; the job stops before its deadline (T1808_DEADLINE), on the `stop` file and on SIGTERM. A clip
that is not its arm's clip (arm S with no small stage, a fallback line, other noise than dense) keeps its frames, is
marked rejected, and stops the job: no further render before someone has looked.

Imports task 1808's driver (the noise hook, inputs, sound files, leaf writer). The bindings record, the clock read,
the event recorder and the save block are copied from tt-project/t2029/drive2029.py: that driver cannot be imported
here (at import it needs task 2011's env, refuses an arm it does not list and patches the attention modules; its _run
is bound to arm a2, a render cap and a 49-block table).
"""
import hashlib
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.environ["T2049_DIR"])
import drive1808 as d  # noqa: E402  (installs the same-noise hook; arm b)

import ttnn  # noqa: E402

d._sha = lambda t: hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()  # whole noise hashes
logger, pf, pm = d.logger, d.pf, d.pm
assert d.ARMS == ["b"] and d.TASK == "ref2va", (d.ARMS, d.TASK)
STAGE = os.environ["T2049_STAGE"]
UPSCALER_ENV = "MINIMAX_H3_LOWRES_UPSCALER"
FULL_HW, SMALL_HW, SIGMA = [48, 84], [26, 46], 0.982656
ARMS = {
    "D": {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"},
    "S": {"MINIMAX_H3_FLASH_LOWRES_JOB": "1", "MINIMAX_H3_LOWRES_STEPS": "1", "MINIMAX_H3_LOWRES_SIZE": "736x416",
          "MINIMAX_H3_LOWRES_UPSCALE": "learned", "H3_SOL_ATTN": "0"},
}
# every key a request of either arm may read: cleared before each request, then the arm's own are set
REQUEST_KEYS = ("MINIMAX_H3_FLASH_LOWRES_JOB", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SIZE",
                "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_REFINE_STEPS",
                "MINIMAX_H3_FLASH_STEPS_JOB", "H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS",
                "H3_SOL_SPARSE_STEPS", "H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB",
                "H3_SOL_POOLED", "H3_SOL_SINKS", "H3_SOL_PRESET", "H3_SOL_COUNT_LOWRES")
# Stage diag (the arm's clips of the pair job broke): the arm again after a dense clip, and the arm with a host
# bicubic hand-off in place of the device upscaler.
ARMS["S2"] = dict(ARMS["S"])
ARMS["SB"] = {**ARMS["S"], "MINIMAX_H3_LOWRES_UPSCALE": "bicubic"}
CELLS = [(c.split(":")[0], int(s)) for c in os.environ["T2049_CELLS"].split() for s in c.split(":")[1].split(",")]
assert CELLS and all(a in ARMS for a, _ in CELLS), CELLS
ENV_KEYS = ("TT_METAL_HOME", "LD_LIBRARY_PATH", "PYTHONPATH", "TT_DIT_CACHE_DIR", "MINIMAX_H3_MODEL_PATH",
            "MINIMAX_H3_FLASH_PATH", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM",
            "TT_METAL_OPERATION_TIMEOUT_SECONDS", "HF_HUB_OFFLINE", UPSCALER_ENV, "T1808_ARMS", "T1808_TASK",
            "T1808_FLASH", "T1808_IN_VOICE", "T1808_IN_PICS", "T1808_BUILD", "T1808_SHA", "T1808_ROOT", "T1808_DEADLINE",
            "T2049_CELLS", "T2049_STAGE")
LINES = ("packed sequence", "condition rows", "low-res first stage", "learned latent upscale", "denoise breakdown",
         "sampler:", "attention:", "program cache misses", "is ignored", "does not run", "text-only")
FELL_BACK = "low-res first stage does not run"
SMALL_LINE = re.compile(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+)x(\d+)")
UPSCALE = re.compile(r"learned latent upscale to \d+x\d+: ([\d.]+)s")
NOISE_KEYS = ("video", "audio", "cond_anchor", "cond_first", "cond_rows", "shapes")

# What the small stage did in the request being rendered: the pipeline's two noise helpers are wrapped. The tensors
# are copied inside the clip's seconds (probe_s says how long that took) and hashed after the clip returned.
SEEN = {"noise": [], "handoff": [], "probe_s": 0.0, "latent": None}
_NOISE_ROWS, _HANDOFF_ROWS = pm.lowres_noise_rows, pm.lowres_handoff_rows


def _noise_rows(*a, **kw):
    out = _NOISE_ROWS(*a, **kw)
    t = time.perf_counter()
    v = inspect.signature(_NOISE_ROWS).bind(*a, **kw).arguments
    SEEN["noise"].append({"frames": int(v["num_latent_frames"]), "from": [int(v["latent_height"]), int(v["latent_width"])],
                          "to": [int(v["lowres_height"]), int(v["lowres_width"])],
                          "_in": v["video_rows"].detach().clone(), "_out": out.detach().clone()})
    SEEN["probe_s"] += time.perf_counter() - t
    return out


def _handoff_rows(*a, **kw):
    t0 = time.perf_counter()
    out = _HANDOFF_ROWS(*a, **kw)
    t = time.perf_counter()
    b = inspect.signature(_HANDOFF_ROWS).bind(*a, **kw)
    b.apply_defaults()
    v = b.arguments
    SEEN["handoff"].append({"frames": int(v["num_latent_frames"]), "from": [int(v["lowres_height"]), int(v["lowres_width"])],
                            "to": [int(v["latent_height"]), int(v["latent_width"])], "sigma": round(float(v["sigma"]), 6),
                            "mode": str(v["mode"]), "s": round(t - t0, 3), "_small": v["lowres_rows"].detach().clone(),
                            "_noise": v["noise_rows"].detach().clone(), "_out": out.detach().clone()})
    SEEN["probe_s"] += time.perf_counter() - t
    return out


pm.lowres_noise_rows, pm.lowres_handoff_rows = _noise_rows, _handoff_rows


def _frame_stats(t, frames):
    """Per latent frame, the largest magnitude and the spread of a block of rows: where a latent goes out of range."""
    try:
        x = t.detach().float().reshape(frames, -1)
        return {"absmax": [round(float(v), 3) for v in x.abs().amax(dim=1)],
                "std": [round(float(v), 4) for v in x.std(dim=1)], "finite": bool(pm.torch.isfinite(x).all())}
    except Exception as exc:  # noqa: BLE001 (a probe never breaks a render)
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


_DECODE_VIDEO = pm.MiniMaxH3Pipeline._decode_video


def _decode_video(self, vae, rows, num_latent_frames, *a, **kw):
    """Stage diag: the rows the decoder gets, per latent frame (its leading condition rows left out)."""
    try:
        cond = int(a[2]) if len(a) > 2 else int(kw.get("num_condition_video_rows", 0))
        SEEN["latent"] = _frame_stats(rows[cond:] if rows.ndim == 2 else rows[:, cond:], int(num_latent_frames))
    except Exception as exc:  # noqa: BLE001
        SEEN["latent"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return _DECODE_VIDEO(self, vae, rows, num_latent_frames, *a, **kw)


if STAGE == "diag":
    pm.MiniMaxH3Pipeline._decode_video = _decode_video


def _hash(t):
    try:
        return d._sha(t)
    except Exception:  # noqa: BLE001 (a type numpy does not take)
        return "f32:" + d._sha(t.float())


def _small(lines):
    """The small stage of the request just run: its shapes, the hand-off and the hashes that tie it to the draw.
    picture_shape is the start picture's block at the small size, (1, 26, 46); stage is the pipeline's own line:
    [forwards, of, latent height, latent width]."""
    video, cond = d.NOISE.get("video"), d.NOISE.get("cond_first")
    calls = {k: [{(n[1:] + "_sha" if n[0] == "_" else n): (_hash(v) if n[0] == "_" else v) for n, v in c.items()}
                 for c in SEEN[k]] for k in ("noise", "handoff")}
    frames = calls["handoff"][0]["frames"] if calls["handoff"] else None  # the clip's latent frames
    for c in calls["noise"]:  # the small rows are cut from the request's own draw: which block, and is it that tensor
        c["of"] = "video" if c["frames"] == frames else "condition"
        c["in_is_request_video"], c["in_is_request_cond_first"] = c["in_sha"] == video, c["in_sha"] == cond
    for c, raw in zip(calls["handoff"], SEEN["handoff"]):
        c["noise_is_request_video"] = c["noise_sha"] == video
        if STAGE == "diag":  # the small stage's estimate, the upscaled latent (taken back out of the hand-off) and the hand-off
            up = (raw["_out"].float() - raw["sigma"] * raw["_noise"].float()) / (1.0 - raw["sigma"])
            c["stats"] = {"small": _frame_stats(raw["_small"], raw["frames"]), "up": _frame_stats(up, raw["frames"]),
                          "out": _frame_stats(raw["_out"], raw["frames"])}
    pic = [[c["frames"], *c["to"]] for c in calls["noise"] if c["of"] == "condition"]
    vid = [[c["frames"], *c["to"]] for c in calls["noise"] if c["of"] == "video"]
    m = next(filter(None, map(SMALL_LINE.search, lines)), None)
    return {"ran": bool(calls["handoff"]), "picture_shape": pic[0] if pic else None, "video_shape": vid[0] if vid else None,
            "line": m.group(0) if m else None, "stage": [int(g) for g in m.groups()] if m else None, **calls,
            "probe_s": round(SEEN["probe_s"], 4)}


def _reject(arm, row, dense):
    """Why the render is not this arm's clip, or None."""
    noise, small = row["noise"], row["small"]
    if not noise.get("video") or not noise.get("hooked"):
        return f"the same-noise rule did not draw this request: {noise}"
    if row["shape"][1:] != [d.H * 3 // 2, d.W]:
        return f"frames are {row['dtype']} {row['shape']}"
    if arm == "D":
        return "a low-res first stage ran in the dense arm" if small["ran"] or small["noise"] else None
    if row["fell_back"]:
        return "the pipeline logged a fallback: " + str(row["fell_back_line"])[-240:]
    if len(small["handoff"]) != 1 or not small["stage"]:
        return (f"the small first forward did not run ({len(small['handoff'])} hand-offs, line {small['line']!r}): "
                "does the tree's Flash gate take MINIMAX_H3_FLASH_LOWRES_JOB=1 for this form?")
    h = small["handoff"][0]
    if small["stage"][0] != 1 or small["stage"][2:] != SMALL_HW:
        return f"the small stage is not the arm's: {small['line']}"
    if h["from"] != SMALL_HW or h["to"] != FULL_HW or h["mode"] != ARMS[arm]["MINIMAX_H3_LOWRES_UPSCALE"] or abs(h["sigma"] - SIGMA) > 1e-4:
        return f"the hand-off is not the arm's: {h['from']} to {h['to']}, mode {h['mode']}, sigma {h['sigma']}"
    if small["picture_shape"] not in (None, [1, *SMALL_HW]):
        return f"the start picture's small rows are {small['picture_shape']}, not {[1, *SMALL_HW]}"
    if dense is not None:
        diff = [k for k in NOISE_KEYS if noise.get(k) != dense.get(k)]
        if diff:
            return f"noise differs from the dense render of the seed in {diff}"
    return None


def _dense_noise(base, seed):
    p = base / "D" / "results.jsonl"
    for ln in p.read_text().splitlines() if p.exists() else []:
        r = json.loads(ln) if ln.strip() else {}
        if r.get("kind") == "clip" and r.get("seed") == seed and r.get("accepted"):
            return r["noise"]
    return None


def _put(folder, name, row):
    with open(folder / name, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _bindings():
    """What the process runs: the files' hashes, the command, the tree's state, the libraries it mapped."""
    here = Path(os.environ["T2049_DIR"])
    out = {"argv": sys.argv, "python": sys.executable, "cwd": os.getcwd(), "ttnn": getattr(ttnn, "__file__", None),
           "files": {}, "env": {k: os.environ.get(k) for k in ENV_KEYS}}
    up = Path(os.environ.get(UPSCALER_ENV) or "/nonexistent")
    for f in (Path(__file__), here / "drive1808.py", here / "job2049.sh", here / "env2049.yaml", here / "blx04-submit.sh", up):
        out["files"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
    tree = Path(pm.__file__).resolve().parent
    for name, cmd in (("head", ["rev-parse", "HEAD"]), ("status", ["status", "--porcelain", "--untracked-files=no"]),
                      ("diff", ["diff", "HEAD"])):
        try:
            text = subprocess.run(["git", "-C", str(tree), *cmd], capture_output=True, timeout=30).stdout
            out["tree_" + name] = (hashlib.sha256(text).hexdigest() if name == "diff" else
                                   text.decode(errors="replace").strip()[:600])
            if name == "diff":
                out["tree_diff_bytes"] = len(text)
        except Exception as exc:  # noqa: BLE001
            out["tree_" + name] = f"missing: {type(exc).__name__}"
    try:
        libs = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if ".so" in ln and "/" in ln.split()[-1]
                       and any(s in ln.split()[-1] for s in ("ttnn", "tt_metal", "tt_stl", "libdevice", "tracy"))})
        out["libs"] = [[p_, os.path.getsize(p_), int(os.path.getmtime(p_))] for p_ in libs][:40]
    except Exception as exc:  # noqa: BLE001
        out["libs"] = f"missing: {type(exc).__name__}"
    return out


def _aiclk():
    v = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            v.append(int(Path(p).read_text().split()[0]))
        except Exception:  # noqa: BLE001
            pass
    return [min(v), max(v), len(v)] if v else None


def _num(v):
    try:
        return round(float(v), 6)
    except Exception:  # noqa: BLE001
        return None


def _audio_sha(result):
    try:
        a = getattr(result, "audio", None)
        if a is None:
            return None
        w = a[0] if isinstance(a, (list, tuple)) or getattr(a, "ndim", 0) == 3 else a
        arr = np.asarray(w.detach().cpu().float()) if hasattr(w, "detach") else np.asarray(w, dtype=np.float32)
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    except Exception as exc:  # noqa: BLE001
        return f"error {type(exc).__name__}"


def _split(st):
    """Seconds per stage (start to end, summed by name) and per forward (end to end; the first from the start of the
    denoise). In arm S the second forward's seconds hold the hand-off (small.handoff[0].s)."""
    began, secs, t_den = {}, {}, None
    for kind, name, t in st["sections"]:
        if kind == "start":
            began[name] = t
            if t_den is None and "denois" in name.lower():
                t_den = t
        elif name in began:
            secs[name] = round(secs.get(name, 0.0) + t - began.pop(name), 3)
    ends = [s[2] for s in st["steps"]]
    return secs, [None if a is None else round(b - a, 3) for a, b in zip([t_den] + ends[:-1], ends)]


def _set_env(arm):
    for k in REQUEST_KEYS:
        os.environ.pop(k, None)
    os.environ.update(ARMS[arm])


def _run(mesh_device):
    base = d.ROOT = d.BASE
    base.mkdir(parents=True, exist_ok=True)
    (base / "stopped").unlink(missing_ok=True)
    done_file = base / f"done-{STAGE}"
    todo = [(a, s) for a, s in CELLS if not (base / a / f"s{s}" / "done").exists()]
    if not todo:
        done_file.write_text("all cells\n")
        return

    def refuse(why):
        _put(base, "setup.jsonl", {"kind": "prerequisite missing", "stage": STAGE, "why": why})
        (base / "failed").write_text(why + "\n")
        logger.info(f"T2049 {why}; no render")

    bad = sorted({a for a, _ in todo if (base / a / "failed").exists()})
    if bad:
        return refuse(f"arm {' '.join(bad)} is marked failed by an earlier job: read its results.jsonl, then remove "
                      f"{base}/<arm>/failed to run it again")
    wants_small = any(a != "D" for a, _ in todo)
    up = os.environ.get(UPSCALER_ENV, "")
    if wants_small and not (up and Path(up).is_file()):
        return refuse(f"{UPSCALER_ENV} is not set to a file ({up!r}): arm S needs the learned upscaler at the load")
    logger.add(lambda m: d.KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: any(s in r["message"] for s in LINES), format="{message}")
    _set_env("D")  # the load sees the dense keys; each request sets its own
    clk0 = _aiclk()
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=d.weights_dir("text_encoder", "vae", "audio_vae"), task=d.TASK,
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=d.FLASH)
    except d.LeafStop as exc:
        logger.info(f"T2049 stops in the leaf writer after {time.time() - t0:.0f} s: {exc} | {json.dumps(d.LEAF)}")
        _put(base, "setup.jsonl", {"kind": "leaf-part", "stage": STAGE, "s": round(time.time() - t0, 1), "leaf": dict(d.LEAF)})
        (base / "stopped").write_text(f"in the leaf writer: {exc}\n")
        return
    except Exception as exc:  # noqa: BLE001 (the row of a load that raises is its error)
        d._fail("create_pipeline", exc)
        return
    ladder = d._serve_ladder(pipeline)
    upscaler = getattr(pipeline, "_latent_upscaler", None)
    setup = {"kind": "load", "stage": STAGE, "cells": todo, "task": str(getattr(pipeline, "task", "?")),
             "pipeline": type(pipeline).__name__, "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "resolved": {k: str(getattr(pipeline, k, None))[:80] for k in
                          ("trace_audio", "trace_denoise", "bucket_denoise", "dynamic_length", "dit_fsdp", "sol_attn",
                           "lowres_steps", "_all_dense")},
             "upscaler": type(upscaler).__name__ if upscaler is not None else None, "upscaler_file": up or None,
             "load_s": round(time.time() - t0, 1), "leaf": dict(d.LEAF), "ladder": ladder, "forwards": d.FORWARDS,
             "tree": os.environ.get("T1808_SHA"), "build": os.environ.get("T1808_BUILD"), "aiclk": clk0,
             "load1": d._load1(), "lines": d.KEPT[:8]}
    _put(base, "setup.jsonl", setup)
    logger.info(f"T2049 loaded: {json.dumps(setup, default=str)[:1500]}")
    if wants_small and upscaler is None:
        return refuse("the pipeline built no latent upscaler: arm S cannot run in this process")
    prompt, call, names, pfile = d._inputs("b")
    _put(base, "setup.jsonl", {"kind": "inputs", "refs": names, "prompt_sha": hashlib.sha256(Path(pfile).read_bytes()).hexdigest()})
    try:
        _put(base, "setup.jsonl", {"kind": "bindings", "stage": STAGE, **_bindings()})
    except Exception as exc:  # noqa: BLE001 (a missing binding is reported as missing, never a reason to render again)
        _put(base, "setup.jsonl", {"kind": "bindings", "stage": STAGE, "missing": f"{type(exc).__name__}: {str(exc)[:300]}"})
    st, state = {}, {"calls": 0, "wall": None, "warm": set()}

    def on_event(ev):
        name = type(ev).__name__
        now = round(time.time() - st["t1"], 3)
        if name == "DenoiseStep":
            st["steps"].append([getattr(ev, "step", None), _num(getattr(ev, "sigma", None)), now])
            if d._stop_asked():
                raise d.Stop()
        elif name in ("SectionStart", "SectionEnd"):
            st["sections"].append([name[7:].lower(), str(getattr(ev, "name", "?")), now])

    def one(arm, seed, warm):
        """One full render and its row. Returns "ok", "stop", or "failed" (the job stops; `failed` is written)."""
        root = d.ROOT = base / arm
        root.mkdir(parents=True, exist_ok=True)
        need = 90.0 if not state["calls"] else (state["wall"] or 20.0) * 1.3 + 30.0
        need += 40.0 if arm != "D" and warm else 0.0  # the small forward's and the upscaler's first run in a process
        left = d.DEADLINE - time.time() if d.DEADLINE else None
        if d._stop_asked() or (left is not None and left < need):
            why = "stop asked" if d._stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T2049 stops before arm {arm} seed {seed}: {why}")
            (base / "stopped").write_text(f"before arm {arm} seed {seed}: {why}\n")
            return "stop"
        _set_env(arm)
        SEEN.update(noise=[], handoff=[], probe_s=0.0, latent=None)
        st.clear()
        st.update(steps=[], sections=[], t1=time.time())
        del d.KEPT[:]
        d.NOISE.clear()
        d.NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=d.FORWARDS + 1, num_frames=d.FRAMES, height=d.H,
                  width=d.W)
        seen_env = {k: os.environ.get(k) for k in REQUEST_KEYS if k in os.environ}
        load, clk = d._load1(), _aiclk()
        st["t1"] = t1 = time.time()
        try:
            result = pipeline(prompt, **call, **kw)
        except d.Stop:
            (base / "stopped").write_text(f"in arm {arm} seed {seed} after {len(st['steps'])} forwards\n")
            state["calls"] += 1
            return "stop"
        except Exception as exc:  # noqa: BLE001 (a failed render is kept as its error row)
            state["calls"] += 1
            d._fail(f"pipeline call, arm {arm} seed {seed}{' (the warm clip)' if warm else ''}", exc)
            (base / "failed").write_text(f"arm {arm} seed {seed}: the pipeline call raised (see {root}/error.txt)\n")
            return "failed"
        wall = time.time() - t1
        frames = np.ascontiguousarray(np.asarray(result.video))
        lines = list(d.KEPT)
        secs, fwd = _split(st)
        seq = getattr(pipeline, "last_seq_len", None)
        upscale = [float(m.group(1)) for m in map(UPSCALE.search, lines) if m]
        row = {"kind": "warm" if warm else "clip", "stage": STAGE, "arm": arm, "seed": seed, "env": dict(ARMS[arm]),
               "env_seen": seen_env, "tree": os.environ.get("T1808_SHA"), "build": os.environ.get("T1808_BUILD"),
               "noise": dict(d.NOISE), "small": _small(lines), "fell_back": any(FELL_BACK in ln for ln in lines),
               "fell_back_line": next((ln for ln in lines if FELL_BACK in ln), None),
               "wall_s": round(wall, 3), "sections_s": secs, "forward_s": fwd, "upscale_s": round(sum(upscale), 3) if upscale else None,
               "steps": st["steps"], "sections": st["sections"], "forwards": len(st["steps"]),
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
               "misses": str(getattr(pipeline, "last_program_cache_misses", None))[:200], "lines": lines[:30],
               "load1": [load, d._load1()], "aiclk": [clk, _aiclk()], "shape": list(frames.shape), "dtype": str(frames.dtype),
               "frames_sha": hashlib.sha256(frames.tobytes()).hexdigest(), "audio_sha": _audio_sha(result),
               "cold": {"proc_call": state["calls"], "first_call_of_process": not state["calls"]}, "pid": os.getpid()}
        if state["calls"]:
            state["wall"] = wall if state["wall"] is None else min(state["wall"], wall)
        state["calls"] += 1
        dense = None if arm == "D" or warm else _dense_noise(base, seed)
        why = _reject(arm, row, dense)
        row["accepted"] = why is None
        if arm != "D" and not warm:
            row["noise_vs_dense"] = ("no accepted dense row of this seed yet: compare when it exists" if dense is None else
                                     "same" if all(row["noise"].get(k) == dense.get(k) for k in NOISE_KEYS) else "differs")
        if why is not None:
            row["rejected"] = "prerequisite missing: " + why
        row["latent"] = SEEN.get("latent")
        if STAGE == "diag" and frames.ndim == 3 and frames.shape[1] >= d.H:  # where frames break, unsaved clips too
            row["y"] = [round(float(v), 3) for v in frames[:, :d.H].mean(axis=(1, 2), dtype=np.float64)]
            row["hf"] = [round(float(np.abs(np.diff(f[:d.H:4].astype(np.int16), axis=1)).mean()), 3) for f in frames]
        if not warm:  # a kept clip: frames (they stay on the box) and sound; a rejected one keeps them too
            out = root / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            if frames.ndim == 3 and frames.shape[1] >= d.H:
                row["y"] = [round(float(v), 3) for v in frames[:, :d.H].mean(axis=(1, 2), dtype=np.float64)]
            frames.tofile(out / "frames.yuv")
            try:
                row["sound"] = d._sound(result, out)
            except Exception as exc:  # noqa: BLE001 (the picture rows stand without the sound file)
                row["sound"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        _put(root, "results.jsonl", row)
        logger.info(f"T2049 ROW {json.dumps({k: v for k, v in row.items() if k not in ('y', 'steps', 'sections')}, default=str)[:1800]}")
        if why is not None:  # not this arm's clip: the job stops, no further render before someone has looked
            (root / "failed").write_text(row["rejected"] + "\n")
            (base / "failed").write_text(f"arm {arm} seed {seed}: {row['rejected']}\n")
            logger.info(f"T2049 arm {arm} seed {seed}: {row['rejected']}; the job stops here")
            return "failed"
        if not warm:
            (root / f"s{seed}" / "done").write_text("ok\n")
        return "ok"

    for arm, seed in todo:
        fam = "D" if arm == "D" else "S"  # S, S2 and SB run the same programs: one unsaved first clip for them
        for s, warm in ([] if fam in state["warm"] else [(d.WARM_SEED, True)]) + [(seed, False)]:
            got = one(arm, s, warm)
            d.ROOT = base
            if got != "ok":
                return
            state["warm"].add(fam)
    done_file.write_text("all cells\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t2049(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    _run(mesh_device)
