# t1870 device driver: one arm of the hedgehog first + last (+ voice) case on HyperFlow H3 Flash, seed 42 only, run by
# tt-project/t1842/drive1842.py itself (loaded as a module, T1870_BASE: same references, noise rule, 243 frames,
# 1344x768), with a dump of every forward, the layout the denoise gets, the step values and the inputs' sha256.
# Made from tt-project/t1841/drive1841.py. One clip of seed 41 is rendered first and not kept; it is not dumped.
# Arms (tt-project/t1870/arm1870.sh): v6 v4 voice + first + last (ref2va), t6 t4 the twin with no voice (first + last),
# p6 the prompt-form arm of FastH3's own (the prompt in the base card's tagged form; not the served case).
#
# Files in $T1870_DUMP (float32 .npy, rows x channels):
#   start-video.npy start-audio.npy   host rows handed to the denoise, [condition | target]
#   fNN-x.npy fNN-xa.npy              input of forward NN (from 00), [condition | target]; both parts read from the device
#   fNN-v.npy fNN-va.npy              output of forward NN, target rows only (the device makes no condition velocity)
#   final-video.npy final-audio.npy   host rows the denoise returns, [condition | target]
#   meta.json, then DONE (only when every file is there, no dump error, and the clip itself is done)
# A dump error is kept in meta.json and never raised: the clip goes on.
# Env: T1870_BASE (the staged drive1842.py), T1870_DUMP, T1870_SHA, T1870_BUILD, and drive1842's own T1809_* keys.
import importlib.util
import inspect
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

SEED = int(os.environ.get("T1870_SEED", "42"))  # 43 and 44: the seeds job of 12-14 (arms <arm>s43, <arm>s44)
if SEED not in (42, 43, 44):
    raise RuntimeError(f"T1870 refused: seed {SEED}")
BASE_FILE = os.environ["T1870_BASE"]
DUMP = Path(os.environ["T1870_DUMP"])
WANT_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}  # one pass at full size, dense attention, every arm
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1870 refused: not this job's env: {_bad}")
T1808_NOISE = {"video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36", "sheet": "38047242dbec3c7ca41e",
               "cond_anchor": "d53b5df415da332cd106", "cond_rows": 1008}  # task 1808, arm a2, seed 42 (results.jsonl)
WHERE = {
    "pm": "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py @ b5fe2096ada7",
    "tr": "models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py @ b5fe2096ada7",
    "host rows [condition | target]": "pm:3185 (video), pm:3191 (audio)",
    "device condition rows, real first": "pm:5010-5026 (_tt_cond_video, _tt_cond_audio)",
    "device target rows, real first": "pm:5106-5117 (_tt_video, _tt_audio), pad rule pm:2335-2339",
    "forward inputs are the target tensors": "pm:5250-5252",
    "forward output, target rows only": "tr:728-730, tr:757-765, out indices pm:5096-5103",
    "step": "pm:5276-5279 (x += step_coefficient * v); host read-back pm:5330-5339",
    "levels per slot": "pm:5122-5137 (condition video max(t, 0.999), condition audio 1.0, r == t for both)",
}
ARM_DIR = Path(os.environ["T1809_ROOT"])  # drive1842.py keeps one root per arm
HAD_DONE = (DUMP / "DONE").exists()


def _prepare():
    """Before the device opens: a dump that is not DONE is taken again from an empty folder, and the clip with it."""
    DUMP.mkdir(parents=True, exist_ok=True)
    if HAD_DONE:
        return
    for p in DUMP.iterdir():
        if p.is_file() and (p.suffix in (".npy", ".tmp") or p.name in ("meta.json", "INCOMPLETE")):
            p.unlink()
    for p in (ARM_DIR / "done", ARM_DIR / "stopped", ARM_DIR / f"s{SEED}" / "done"):
        p.unlink(missing_ok=True)


_prepare()

_spec = importlib.util.spec_from_file_location("drive1808_base", BASE_FILE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
d.SEEDS = [SEED]
d.WARM = d.WARM[:1]  # one untimed clip of seed 41 ahead of the dumped clip, so an arm fits one 570 s job
d.BASE = d.ROOT
d.SWITCHES = sorted(k for k in os.environ if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1809_", "T1842_", "T1870_")))
signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())

import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from loguru import logger  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import (  # noqa: E402
    MiniMaxH3Transformer3DModel,
)
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline  # noqa: E402
from models.tt_dit.utils.tensor import local_device_to_torch  # noqa: E402

ST = {"live": None, "denoise": [], "warm_denoise": 0, "other_denoise": 0, "t0": time.time()}


def _err(e):
    return f"{type(e).__name__}: {e}"[:300]


def _save(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _host_rows(t):
    return np.ascontiguousarray(t.detach().float().cpu().numpy())


def _device_rows(tensor, count, width):
    """The first `count` rows of a device tensor, on the host (read only)."""
    t = local_device_to_torch(tensor).float()
    rows = t.reshape(-1, t.shape[-1])
    if rows.shape[-1] != width or rows.shape[0] < count:
        raise ValueError(f"device tensor rows {tuple(rows.shape)}, wanted {count} x {width}")
    return np.ascontiguousarray(rows[:count].numpy())


def _keep_in(live, kind, i, tensor):
    """Input of forward i: [condition rows read from the device's static tensor | target rows read from the forward's
    input]. If the condition tensor cannot be read, the host rows the denoise got stand in (rounded as the device
    stores them) and meta.json says so."""
    name = f"{live['prefix']}f{i:02d}-{kind}.npy"
    m = live["mod"][kind]
    try:
        target = _device_rows(tensor, m["target"], m["width"])
        parts = [target]
        if m["cond"]:
            try:
                held = getattr(live["pipe"], m["cond_attr"]).value
                cond = _device_rows(held, m["cond"], m["width"])
                source = "device"
            except Exception as e:  # noqa: BLE001
                cond, source = m["cond_host"], f"host rows ({_err(e)})"
            live["cond_source"][kind].append(source)
            if i == 0:
                m["cond0"] = cond
                live["checks"][f"{kind} condition rows, device at forward 0 against the host rows: max abs"] = float(
                    np.abs(cond - m["cond_host32"]).max())
            else:
                live["cond_same"][kind].append(bool(np.array_equal(cond, m["cond0"])))
            parts = [cond, target]
        if i == 0:
            live["checks"][f"{kind} target rows, device at forward 0 against the host rows: max abs"] = float(
                np.abs(target - m["target_host32"]).max())
            m["target_host32"] = None
        _save(live["dir"] / name, np.concatenate(parts) if len(parts) > 1 else target)
        live["files"].append(name)
    except Exception as e:  # noqa: BLE001
        live["errors"].append(f"{name}: {_err(e)}")


def _keep_out(live, kind, i, tensor):
    """Output of forward i: the velocity of the target rows (all the device forward returns)."""
    name = f"{live['prefix']}f{i:02d}-{kind}.npy"
    m = live["mod"]["x" if kind == "v" else "xa"]
    try:
        _save(live["dir"] / name, _device_rows(tensor, m["target"], m["width"]))
        live["files"].append(name)
    except Exception as e:  # noqa: BLE001
        live["errors"].append(f"{name}: {_err(e)}")


# ---- the denoise: the rows it gets and returns, and the window in which the forwards are dumped ---------------------
_denoise0 = MiniMaxH3FlashPipeline._denoise  # the base pipeline's, found through the class
_SIG = inspect.signature(_denoise0)


def _grid(self, b, layout, rec):
    """The grid of the steps and the time levels of each slot, by the pipeline's own rule (pm:5122-5137)."""
    sch, asch = b["scheduler"], b["audio_scheduler"]
    for key, s in (("video", sch), ("audio", asch)):
        rec[f"{key}_sigmas"] = [float(v) for v in s.sigmas]
        rec[f"{key}_timesteps"] = [float(v) for v in s.timesteps]
        rec[f"{key}_step_coefficient"] = [float(s.step_coefficient(i)) for i in range(len(s.timesteps))]
    roles = tuple(pm.build_slot_routing(layout, roles=self.adaln_slot_roles)[1])
    rec["slot_roles"] = list(roles)
    ends = self._step_endpoints(sch, asch)
    aug, cond_audio_t = float(pm.MINIMAX_H3_KEYFRAME_NOISE_AUG), float(pm.MINIMAX_H3_AUDIO_CONDITION_TIMESTEP)
    levels = []
    for i in range(len(sch.timesteps)):
        t, ta = float(sch.timesteps[i]), float(asch.timesteps[i])
        lv = {"video": [t, float(ends[0][i])], "audio": [ta, float(ends[1][i])]}
        if "condition_video" in roles:
            lv["condition_video"] = [max(t, aug), max(t, aug)]
        if "condition_audio" in roles:
            lv["condition_audio"] = [cond_audio_t, cond_audio_t]
        levels.append(lv)
    rec["levels"] = levels  # per forward: role -> [timestep, endpoint r]; timestep = 1 - sigma


def _levels_seen(rec, calls):
    """Whether each forward's rule levels are among the level vectors the pipeline really embedded."""
    roles, seen = rec.get("slot_roles") or [], []
    for lv in rec.get("levels") or []:
        want_t, want_r = [lv[r][0] for r in roles], [lv[r][1] for r in roles]
        hit = False
        for c in calls:
            if c["r"] is None or len(c["t"]) != len(want_t):
                continue
            if max(abs(a - b) for a, b in zip(c["t"] + c["r"], want_t + want_r)) <= 1e-6:
                hit = True
                break
        seen.append(hit)
    return seen


import hashlib  # noqa: E402


def _tinfo(x, depth=0):
    """A record of one value: shape, dtype and sha256 of a tensor; index tensors also as [start, stop) runs."""
    try:
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu()
            arr = np.ascontiguousarray((t.float() if t.dtype == torch.bfloat16 else t).numpy())
            out = {"shape": list(t.shape), "dtype": str(t.dtype), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
            if t.numel() and t.dtype in (torch.int32, torch.int64, torch.bool):
                f = (t.reshape(-1).nonzero().reshape(-1) if t.dtype == torch.bool else t.reshape(-1)).long()
                if t.dtype == torch.bool:
                    out["true"] = int(f.numel())
                if f.numel():
                    out.update(min=int(f.min()), max=int(f.max()), head=f[:4].tolist(), tail=f[-4:].tolist())
                    if t.dim() == 1 or t.dtype == torch.bool:
                        brk = (f[1:] - f[:-1] != 1).nonzero().reshape(-1).tolist()
                        out["runs"] = len(brk) + 1
                        out["spans"] = [[int(f[a]), int(f[b]) + 1] for a, b in zip([0] + [i + 1 for i in brk], brk + [f.numel() - 1])][:48]
            elif t.numel() and t.numel() <= 16:
                out["values"] = [float(v) for v in t.reshape(-1).float().tolist()]
            return out
        if x is None or isinstance(x, (bool, int, float, str)):
            return x
        if depth < 3 and isinstance(x, (list, tuple)) and len(x) <= 64:
            return [_tinfo(v, depth + 1) for v in x]
        if depth < 3 and isinstance(x, dict) and len(x) <= 64:
            return {str(k): _tinfo(v, depth + 1) for k, v in x.items()}
        if depth < 2 and hasattr(x, "__dict__") and not callable(x) and type(x).__module__.startswith("models."):
            return {"type": type(x).__name__, **{k: _tinfo(v, depth + 1) for k, v in list(vars(x).items())[:48]}}
        return f"<{type(x).__name__}>"
    except Exception as e:  # noqa: BLE001 - a record only
        return f"<{type(x).__name__}: {_err(e)}>"


def _extra(self, b, layout, rec):
    """Task 1870: every field of the packed layout and every denoise argument, as shapes, hashes and index runs."""
    fields = {}
    for k in dir(layout):
        if k.startswith("_"):
            continue
        try:
            v = getattr(layout, k)
        except Exception as e:  # noqa: BLE001
            fields[k] = f"<{_err(e)}>"
            continue
        if not callable(v):
            fields[k] = _tinfo(v)
    rec["layout_type"] = type(layout).__name__
    rec["layout"] = fields
    rec["denoise_args"] = {k: _tinfo(v) for k, v in b.items() if k not in ("self", "layout")}
    rec["pipeline"] = {k: _tinfo(getattr(self, k, None)) for k in (
        "task", "last_seq_len", "num_inference_steps", "flash_forwards", "guidance_scale", "shift", "seq_pad_to")}


def _inputs():
    """The job's input files with sha256, and the prompt as sent."""
    out = {}
    try:
        for name in ("prompt.txt", "first.png", "last.png", "voice.wav"):
            f = d.IN / name
            if f.exists():
                raw = f.read_bytes()
                out[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        text = os.environ.get("T1842_PROMPT", "").replace("_", " ") or (d.IN / "prompt.txt").read_text().strip()
        out["prompt_as_sent"] = text
        out["prompt_as_sent_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        out["voice_used"] = d.MODE == "ref"
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _denoise1870(self, *args, **kw):
    if HAD_DONE or d.NOW.get("seed") != SEED:
        ST["other_denoise"] += 1
        return _denoise0(self, *args, **kw)
    if getattr(self, "_warming", False):  # a warm-up denoise inside the call is not the request's
        ST["warm_denoise"] += 1
        return _denoise0(self, *args, **kw)
    n = len(ST["denoise"])
    rec = {"call": n, "errors": [], "notes": []}
    ST["denoise"].append(rec)
    live, prefix = None, "" if n == 0 else f"c{n}-"
    try:
        b = _SIG.bind(self, *args, **kw).arguments
        layout, video, audio = b["layout"], b["video_rows"], b["audio_rows"]
        cond_v, cond_a = int(layout.num_condition_video_rows), int(layout.num_condition_audio_rows)
        target_v, target_a = int(video.shape[0]) - cond_v, int(audio.shape[0]) - cond_a
        caps = getattr(self, "arena_caps", None)
        rec.update(
            cond_video_rows=cond_v,
            cond_audio_rows=cond_a,
            target_video_rows=target_v,
            target_audio_rows=target_a,
            video_width=int(video.shape[-1]),
            audio_width=int(audio.shape[-1]),
            prompt_rows=int(layout.text_indices.shape[0]),
            sequence_length=int(layout.sequence_length),
            caps=None if caps is None else {k: int(getattr(caps, k)) for k in (
                "prompt", "video_rows", "audio_rows", "condition_video_rows", "condition_audio_rows") if hasattr(caps, k)},
            first_stage=bool(b.get("first_stage", False)),
            num_latent_frames=int(b["num_latent_frames"]),
            reference_kinds=[str(k) for k in (b.get("reference_kinds") or [])],
            condition_spec=[[str(m), int(r)] for m, r in (b.get("condition_spec") or [])],
            noise=dict(d.NOISE),
            start_sha20={"video": d._sha(video.float()), "audio": d._sha(audio.float()),
                         "video_target": d._sha(video[cond_v:].float()), "audio_target": d._sha(audio[cond_a:].float())},
        )
        try:
            _grid(self, b, layout, rec)
        except Exception as e:  # noqa: BLE001 - a record only
            rec["notes"].append(f"grid: {_err(e)}")
        try:
            _extra(self, b, layout, rec)
        except Exception as e:  # noqa: BLE001 - a record only
            rec["notes"].append(f"extra: {_err(e)}")
        v32, a32 = _host_rows(video), _host_rows(audio)
        _save(DUMP / f"{prefix}start-video.npy", v32)
        _save(DUMP / f"{prefix}start-audio.npy", a32)

        def as_device(rows):  # the device keeps these rows as bfloat16
            return np.ascontiguousarray(rows.detach().to(torch.bfloat16).float().cpu().numpy())

        live = {
            "dir": DUMP, "prefix": prefix, "i": 0, "pipe": self, "mesh": self.mesh_device,
            "mod": {
                "x": {"target": target_v, "cond": cond_v, "width": int(video.shape[-1]), "cond_attr": "_tt_cond_video",
                      "cond_host": as_device(video[:cond_v]), "cond_host32": v32[:cond_v], "target_host32": v32[cond_v:]},
                "xa": {"target": target_a, "cond": cond_a, "width": int(audio.shape[-1]), "cond_attr": "_tt_cond_audio",
                       "cond_host": as_device(audio[:cond_a]), "cond_host32": a32[:cond_a], "target_host32": a32[cond_a:]},
            },
            "forward_s": [], "read_s": [], "traced": [], "pad_to": [], "ts_calls": [],
            "cond_source": {"x": [], "xa": []}, "cond_same": {"x": [], "xa": []}, "checks": {},
            "files": [f"{prefix}start-video.npy", f"{prefix}start-audio.npy"], "errors": [], "notes": [],
        }
    except Exception as e:  # noqa: BLE001 - the clip goes on; the dump is then not DONE
        rec["errors"].append(f"before the denoise: {_err(e)}")
        live = None
    ST["live"] = live
    try:
        out = _denoise0(self, *args, **kw)
    finally:
        ST["live"] = None
        if live is not None:
            try:
                rec.update(
                    forwards=live["i"], forward_s=live["forward_s"], read_back_s=live["read_s"], traced=live["traced"],
                    pad_to=live["pad_to"], files=live["files"], checks=live["checks"],
                    condition_rows_from={k: sorted(set(v)) for k, v in live["cond_source"].items()},
                    condition_rows_same_at_every_forward={k: all(v) for k, v in live["cond_same"].items()},
                    level_calls=live["ts_calls"], levels_seen_in_calls=_levels_seen(rec, live["ts_calls"]),
                )
            except Exception as e:  # noqa: BLE001
                rec["notes"].append(f"record: {_err(e)}")
            rec["errors"] += live["errors"]
            rec["notes"] += live["notes"]
            if live["i"] == 0:
                rec["errors"].append("the forward hook saw no forward in this denoise")
            live["mod"] = None
    try:  # what the denoise returns: host rows, condition rows first
        _save(DUMP / f"{prefix}final-video.npy", _host_rows(out[0]))
        _save(DUMP / f"{prefix}final-audio.npy", _host_rows(out[1]))
        rec.setdefault("files", []).extend([f"{prefix}final-video.npy", f"{prefix}final-audio.npy"])
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"after the denoise: {_err(e)}")
    _finish(final=False)
    return out


MiniMaxH3FlashPipeline._denoise = _denoise1870

# ---- the forward: its inputs before, its velocities right after (the step that follows is in place) ----------------
_forward0 = MiniMaxH3Transformer3DModel.forward


def _forward1870(self, *args, **kw):
    live = ST["live"]
    if live is None:
        return _forward0(self, *args, **kw)
    i = live["i"]
    live["i"] = i + 1
    t0 = time.perf_counter()
    _keep_in(live, "x", i, kw.get("video_1BVC"))
    _keep_in(live, "xa", i, kw.get("audio_1BAC"))
    t1 = time.perf_counter()
    out = _forward0(self, *args, **kw)
    try:  # the forward's own seconds end here; the read-back that follows is counted apart
        ttnn.synchronize_device(live["mesh"])
    except Exception as e:  # noqa: BLE001
        live["notes"].append(f"sync after f{i:02d}: {_err(e)}")
    t2 = time.perf_counter()
    try:
        _keep_out(live, "v", i, out[0])
        _keep_out(live, "va", i, out[1])
    except Exception as e:  # noqa: BLE001
        live["errors"].append(f"outputs of f{i:02d}: {_err(e)}")
    t3 = time.perf_counter()
    live["forward_s"].append(round(t2 - t1, 4))
    live["read_s"].append(round((t1 - t0) + (t3 - t2), 4))
    live["traced"].append(bool(kw.get("traced", False)))
    live["pad_to"].append(kw.get("pad_to") if isinstance(kw.get("pad_to"), int) else None)
    return out


MiniMaxH3Transformer3DModel.forward = _forward1870

# ---- the time levels the pipeline really embeds (Flash hands the device embedding rows, not the levels) ------------
_tsr0 = MiniMaxH3FlashPipeline._timestep_rows


def _tsr1870(self, timestep, endpoint):
    live = ST["live"]
    if live is not None:
        try:
            live["ts_calls"].append({
                "before_forward": live["i"],
                "t": [float(v) for v in timestep.detach().flatten()],
                "r": None if endpoint is None else [float(v) for v in endpoint.detach().flatten()],
            })
        except Exception as e:  # noqa: BLE001 - a record only
            live["notes"].append(f"levels: {_err(e)}")
    return _tsr0(self, timestep, endpoint)


MiniMaxH3FlashPipeline._timestep_rows = _tsr1870


# ---- meta.json and DONE ---------------------------------------------------------------------------------------------
def _clip_row():
    try:
        rows = [json.loads(line) for line in (ARM_DIR / "results.jsonl").read_text().splitlines() if line.strip()]
        rows = [r for r in rows if (r.get("seed") == SEED and r.get("kind") in ("clip", "timed")) or r.get("kind") == "error"]
        if not rows:
            return None
        row = dict(rows[-1])  # the last clip row of seed 42, or the error that came after it
        row.pop("y", None)
        return row
    except Exception as e:  # noqa: BLE001
        return {"error": _err(e)}


def _finish(final=True):
    """Write meta.json (after the denoise, and again when the clip is over); DONE last, only on a whole dump."""
    if HAD_DONE:
        return
    try:
        recs = ST["denoise"]
        rec = recs[0] if recs else {}
        forwards = int(d.FORWARDS)
        want = ["start-video.npy", "start-audio.npy", "final-video.npy", "final-audio.npy"]
        want += [f"f{i:02d}-{k}.npy" for i in range(forwards) for k in ("x", "xa", "v", "va")]
        missing = [n for n in want if not (DUMP / n).exists()]
        errors = [e for r in recs for e in r.get("errors", [])]
        if not recs:
            errors.append("no denoise of the seed 42 clip was seen")
        if len(recs) > 1:
            errors.append(f"{len(recs)} denoise calls in the clip; files of the later ones carry the prefix cN-")
        if recs and rec.get("forwards") != forwards:
            errors.append(f"{rec.get('forwards')} forwards dumped, {forwards} wanted")
        noise = rec.get("noise") or {}
        clip_done = (ARM_DIR / f"s{SEED}" / "done").exists()
        cv, ca = rec.get("cond_video_rows"), rec.get("cond_audio_rows")
        tv, ta = rec.get("target_video_rows"), rec.get("target_audio_rows")
        meta = {
            "task": 1870, "what": "HyperFlow H3 Flash, hedgehog first + last (+ voice), forward dump", "arm": os.environ.get("T1809_ARM"),
            "mode": os.environ.get("T1809_MODE"), "inputs": _inputs(),
            "seed": SEED, "frames": int(d.FRAMES), "size": [int(d.W), int(d.H)], "forwards": forwards,
            "tree": os.environ.get("T1870_SHA"), "build": os.environ.get("T1870_BUILD"),
            "env": {k: os.environ.get(k) for k in d.SWITCHES},
            "rows": {"video": {"condition": cv, "target": tv, "width": rec.get("video_width")},
                     "audio": {"condition": ca, "target": ta, "width": rec.get("audio_width")}},
            "order": {
                "start-video.npy": f"[{cv} condition (picture reference) rows | {tv} target rows], host rows",
                "start-audio.npy": f"[{ca} condition (reference voice) rows | {ta} target rows], host rows",
                "fNN-x.npy": f"[{cv} condition rows from the device's _tt_cond_video | {tv} target rows from the forward's video_1BVC]",
                "fNN-xa.npy": f"[{ca} condition rows from the device's _tt_cond_audio | {ta} target rows from the forward's audio_1BAC]",
                "fNN-v.npy": f"{tv} target rows only: the device forward returns no velocity for condition rows",
                "fNN-va.npy": f"{ta} target rows only: the device forward returns no velocity for condition rows",
                "final-video.npy": f"[{cv} condition rows | {tv} target rows], host rows the denoise returns",
                "final-audio.npy": f"[{ca} condition rows | {ta} target rows], host rows the denoise returns",
                "bucket padding": "none in any file",
            },
            "where_at_b5fe2096ada7": WHERE,  # line numbers of task 1870's base driver read at b5fe2096ada7; the tip may have moved them
            "convention": "timestep = 1 - sigma; next x = x + step_coefficient * v, step_coefficient = sigma[i] - sigma[i+1]",
            "noise": noise,
            "denoise": recs, "warm_denoise_calls": ST["warm_denoise"], "other_denoise_calls": ST["other_denoise"],
            "clip": _clip_row(), "clip_done": clip_done,
            "seconds_note": "forward_s ends at a device sync; the clip's wall_s holds the read-backs and is no timing row",
            "missing": missing, "errors": errors, "final": bool(final),
            "process_s": round(time.time() - ST["t0"], 1),
        }
        tmp = DUMP / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1, default=str) + "\n")
        os.replace(tmp, DUMP / "meta.json")
        if not final:
            return
        why = errors + [f"missing {n}" for n in missing] + ([] if clip_done else ["the clip itself is not done"])
        if why:
            (DUMP / "INCOMPLETE").write_text("\n".join(why)[:4000] + "\n")
            logger.info(f"T1870 dump INCOMPLETE: {'; '.join(why)[:900]}")
        else:
            (DUMP / "INCOMPLETE").unlink(missing_ok=True)
            (DUMP / "DONE").write_text("ok\n")
            logger.info(f"T1870 dump DONE: {len(want)} files, forward_s {rec.get('forward_s')}, read_back_s "
                        f"{rec.get('read_back_s')}, checks {json.dumps(rec.get('checks'))[:500]}")
    except Exception as e:  # noqa: BLE001 - never over the clip
        try:
            (DUMP / "INCOMPLETE").write_text(f"meta: {_err(e)}\n")
            logger.info(f"T1870 meta FAILED: {_err(e)}")
        except Exception:  # noqa: BLE001
            pass


# ---- the decode split (coordinator update of 02:02 PST 12-14): one terminal latent, the device float RGB -------------
# The served job decodes to YUV 4:2:0 on the device, so no float RGB exists in it. This keeps the latents that enter
# the VAE (vae-latent.npy, every arm) and, where T1870_RGB=1, decodes the same latents once more on the device with
# output_type="float" after the clip is over and the dump is DONE (so the clip's own picture and sound are untouched):
# vae-rgb-raw.npy is the VAE's output as returned. With the default vae_output_type="yuv420" the VAE is built with
# pixel_denorm set, so the de-normalize is folded into its last layer: the array is 2*rgb-1 ([-1, 1] coordinates),
# before the clamp. Display RGB = clamp((raw + 1) / 2, 0, 1). (Corrected 2026-12-14 03:36 PST: jobs 109 and 110 ran
# with the old text, which called it ImageNet-normalized; their decode-split.json carries that wrong text.)
STASH = {}
_decode_video0 = MiniMaxH3FlashPipeline._decode_video


def _decode1870(self, vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *a, **kw):
    if not HAD_DONE and d.NOW.get("seed") == SEED:
        try:
            lat = pm.unpatchify_video_tokens(rows[num_condition_video_rows:], num_latent_frames, latent_height,
                                             latent_width, self.vae_config.latent_channels, self.patch_size)
            lat = self._denormalize(lat, self.vae_config.latents_mean, self.vae_config.latents_std)
            arr = np.ascontiguousarray(lat.detach().float().cpu().numpy())
            _save(DUMP / "vae-latent.npy", arr)
            STASH.update(pipe=self, vae=vae, lat=lat, info={
                "vae_latent": {"file": "vae-latent.npy", "shape": list(arr.shape), "dtype": str(arr.dtype),
                               "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                               "what": "the denoised target latents as they enter vae.decode: unpatchified, "
                                       "de-normalized with the VAE's latents_mean and latents_std",
                               "condition_rows_dropped": int(num_condition_video_rows),
                               "latent_frames_h_w": [int(num_latent_frames), int(latent_height), int(latent_width)]}})
        except Exception as e:  # noqa: BLE001 - never over the clip
            STASH["info"] = {"vae_latent_error": _err(e)}
    return _decode_video0(self, vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows,
                          *a, **kw)


MiniMaxH3FlashPipeline._decode_video = _decode1870


def _rgb1870():
    """After the clip and its DONE: the same latents through the device VAE once more, as float RGB."""
    info = STASH.get("info") or {}
    try:
        if os.environ.get("T1870_RGB") == "1" and "lat" in STASH and not (DUMP / "vae-rgb-raw.npy").exists():
            left = float(os.environ.get("T1809_DEADLINE") or 0) - time.time()
            if left < 60:
                info["rgb"] = {"not_run": f"{left:.0f} s left before the job's deadline, 60 wanted"}
            else:
                t0 = time.time()
                video = STASH["vae"].decode(STASH["lat"], output_type="float")
                arr = np.ascontiguousarray(video.detach().float().cpu().numpy())
                _save(DUMP / "vae-rgb-raw.npy", arr)
                info["rgb"] = {"file": "vae-rgb-raw.npy", "shape": list(arr.shape), "dtype": str(arr.dtype),
                               "seconds": round(time.time() - t0, 1), "min": float(arr.min()), "max": float(arr.max()),
                               "mean": float(arr.mean(dtype=np.float64)),
                               "what": "device VAE output with output_type=float as returned; with pixel_denorm set on the "
                                       "VAE (output yuv420 or uint8) the de-normalize is folded into the last layer "
                                       "and the array is 2*rgb-1 before the clamp: rgb = clamp((raw + 1) / 2, 0, 1); "
                                       "with pixel_denorm None it is ImageNet-normalized: clamp(raw * std + mean, 0, 1)",
                               "vae_pixel_denorm_set": getattr(STASH["vae"], "pixel_denorm", None) is not None,
                               "vae_readback_uint8": bool(getattr(STASH["vae"], "readback_uint8", False)),
                               "vae_device_stitch": bool(getattr(STASH["vae"], "device_stitch", False)),
                               "pixel_mean": [float(x) for x in pm.MINIMAX_H3_PIXEL_MEAN],
                               "pixel_std": [float(x) for x in pm.MINIMAX_H3_PIXEL_STD]}
    except Exception as e:  # noqa: BLE001
        info["rgb"] = {"error": _err(e)}
    try:
        if info:
            (DUMP / "decode-split.json").write_text(json.dumps(info, indent=1) + "\n")
            logger.info(f"T1870 decode split: {json.dumps(info)[:600]}")
    except Exception:  # noqa: BLE001
        pass


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1870(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    if HAD_DONE:
        logger.info("T1870: the dump is DONE already; nothing rendered")
        return
    try:
        d._run(mesh_device)
    finally:
        _finish(final=True)
    _rgb1870()
