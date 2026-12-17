"""Task 2076: where the sound of the C2S coarse-only arm of HyperFlow-Flash departs from the dense arm.

Both arms from the same start noise (hedgehog packet, seed 42, as blx04 job 432), one job. The clip flow (arms as
blocks, warm clip, noise hashes, wav and row files) is task 2069's driver, loaded from my own copy as a module; this
file adds read-only dumps around it (the hooks of task 1870's drive1870.py): per denoise call the rows it gets and
returns, the layout (positions, tags, indices), the schedules and levels; per forward the picture and sound rows going
in (condition rows first), the two velocities coming out, the levels really embedded. In the coarse arm the denoise
runs twice (call 0: the 2 coarse forwards, call 1: the 4 full-size forwards): c0-final-audio against c1-start-audio
is the read of whether the return to the full grid touches the sound rows.

One more arm, `audio4`, is a candidate test done by this driver's hook alone (nothing in the tree changes): C2S
coarse with the sound rows held at their start noise through the 2 coarse forwards and stepped only in the 4
full-size forwards, on Flash's own 4-forward sound grid. It runs last and its failure is contained.

Files: $T2069_OUT/dump/<arm>/{meta.json, [cN-]start-*.npy, [cN-]fNN-{x,xa,v,va}.npy, [cN-]final-*.npy, layout}.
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

BASE_FILE = os.environ["T2076_BASE"]  # my copy of task 2069's drive2069.py
_spec = importlib.util.spec_from_file_location("drive2069_base", BASE_FILE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive2069_base"] = d
_spec.loader.exec_module(d)

import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import (  # noqa: E402
    MiniMaxH3Transformer3DModel,
)
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler  # noqa: E402
from models.tt_dit.utils.tensor import local_device_to_torch  # noqa: E402

CAND_ARMS = ("audio4",)  # C2S coarse; the sound rows are stepped only in the full-size forwards
for _a in CAND_ARMS:
    d.ARM_VALUE[_a] = "coarse"
NOW = {"arm": None, "seed": None}
CAND = {}  # arm -> what the candidate hook did
DUMP_VIDEO = os.environ.get("T2076_DUMP_VIDEO", "1") == "1"

# ---- helpers of task 1870's drive1870.py, lines 87-258, unchanged ---------------------------------------------------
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




# ---- task 2076: one dump folder per arm ------------------------------------------------------------------------------
def _arm_dir():
    p = d.OUT / "dump" / str(NOW["arm"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_meta():
    arm = NOW["arm"]
    try:
        rec = {
            "task": 2076,
            "arm": arm,
            "c2s_key": os.environ.get(d.C2S_KEY),
            "seed": NOW["seed"],
            "denoise": ST["denoise"],
            "warm_denoise": ST["warm_denoise"],
            "other_denoise": ST["other_denoise"],
            "candidate": CAND.get(arm),
            "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        path = _arm_dir() / "meta.json"
        tmp = path.with_name("meta.json.tmp")
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001 - a record only
        print(f"t2076: meta not written: {_err(e)}", flush=True)


def _kinfo(v):
    """A forward argument: a device tensor as its shape and type, the rest as `_tinfo` has it."""
    try:
        if isinstance(v, ttnn.Tensor):
            return {"ttnn": [int(s) for s in v.shape], "dtype": str(v.dtype)}
    except Exception as e:  # noqa: BLE001
        return f"<{_err(e)}>"
    return _tinfo(v)


def _layout_files(layout, b, folder, prefix, rec):
    """The layout's index and position tensors and the prompt rows, as files (small)."""
    kept = {}
    for k in ("position_ids", "token_tags", "audio_indices", "video_indices", "text_indices"):
        try:
            v = getattr(layout, k)
            a = np.ascontiguousarray(v.detach().cpu().numpy())
            _save(folder / f"{prefix}layout-{k}.npy", a)
            kept[k] = {"shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
        except Exception as e:  # noqa: BLE001
            kept[k] = f"<{_err(e)}>"
    try:  # the text rows the transformer gets: a host tensor or a device tensor
        p = b.get("prompt_embeds")
        t = p.detach().float().cpu() if isinstance(p, torch.Tensor) else local_device_to_torch(p).float()
        a = np.ascontiguousarray(t.numpy())
        _save(folder / f"{prefix}prompt-embeds.npy", a.astype(np.float16))
        kept["prompt_embeds"] = {"shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                                 "kind": type(p).__name__}
    except Exception as e:  # noqa: BLE001
        kept["prompt_embeds"] = f"<{_err(e)}>"
    rec["layout_files"] = kept


# ---- the denoise: the rows it gets and returns, and the window in which the forwards are dumped ---------------------
_denoise0 = MiniMaxH3FlashPipeline._denoise  # the base pipeline's, found through the class
_SIG = inspect.signature(_denoise0)
_HELD = {}


def _run_denoise(self, args, kw):
    """The tree's denoise. In a candidate arm: the first stage's stepped sound rows are dropped (the stage returns the
    sound rows it got), and the stage after it steps them on Flash's own grid for its number of forwards."""
    arm = NOW["arm"]
    if arm not in CAND_ARMS or getattr(self, "_warming", False):
        return _denoise0(self, *args, **kw)
    b = _SIG.bind(self, *args, **kw)
    note = CAND.setdefault(arm, {"calls": []})
    if bool(b.arguments.get("first_stage", False)):
        held = b.arguments["audio_rows"].clone()
        out = _denoise0(*b.args, **b.kwargs)
        _HELD["on"] = True
        note["calls"].append({"seed": NOW["seed"], "stage": "first", "sound_rows": "returned as they came in",
                              "held_sha20": d._sha20(held.float())})
        return (out[0], held) + tuple(out[2:])
    if _HELD.pop("on", False):
        n = int(len(b.arguments["scheduler"].timesteps))
        s = MiniMaxH3Scheduler(shift=self.audio_shift)
        s.set_timesteps(sigmas=self.contract(n).modality_sigmas(self.audio_shift))
        try:
            was = [float(v) for v in b.arguments["audio_scheduler"].sigmas]
        except Exception as e:  # noqa: BLE001 - a record only
            was = f"<{_err(e)}>"
        b.arguments["audio_scheduler"] = s
        note["calls"].append({"seed": NOW["seed"], "stage": "after the coarse stage", "forwards": n,
                              "sound_sigmas_were": was, "sound_sigmas": [float(v) for v in s.sigmas]})
        return _denoise0(*b.args, **b.kwargs)
    note["calls"].append({"seed": NOW["seed"], "stage": "other", "note": "no first stage ran before this denoise"})
    return _denoise0(self, *args, **kw)


def _denoise2076(self, *args, **kw):
    if NOW["arm"] is None or NOW["seed"] != d.SEED:
        ST["other_denoise"] += 1
        return _run_denoise(self, args, kw)
    if getattr(self, "_warming", False):  # a warm-up denoise inside the call is not the request's
        ST["warm_denoise"] += 1
        return _run_denoise(self, args, kw)
    DUMP = _arm_dir()
    n = len(ST["denoise"])
    rec = {"call": n, "errors": [], "notes": []}
    ST["denoise"].append(rec)
    live, prefix = None, f"c{n}-"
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
            start_sha20={"video": d._sha20(video.float()), "audio": d._sha20(audio.float()),
                         "video_target": d._sha20(video[cond_v:].float()),
                         "audio_target": d._sha20(audio[cond_a:].float())},
        )
        try:
            _grid(self, b, layout, rec)
        except Exception as e:  # noqa: BLE001 - a record only
            rec["notes"].append(f"grid: {_err(e)}")
        try:
            _extra(self, b, layout, rec)
        except Exception as e:  # noqa: BLE001 - a record only
            rec["notes"].append(f"extra: {_err(e)}")
        try:
            _layout_files(layout, b, DUMP, prefix, rec)
        except Exception as e:  # noqa: BLE001 - a record only
            rec["notes"].append(f"layout files: {_err(e)}")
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
            "forward_s": [], "read_s": [], "traced": [], "pad_to": [], "ts_calls": [], "kwargs": [],
            "cond_source": {"x": [], "xa": []}, "cond_same": {"x": [], "xa": []}, "checks": {},
            "files": [f"{prefix}start-video.npy", f"{prefix}start-audio.npy"], "errors": [], "notes": [],
        }
    except Exception as e:  # noqa: BLE001 - the clip goes on
        rec["errors"].append(f"before the denoise: {_err(e)}")
        live = None
    ST["live"] = live
    try:
        out = _run_denoise(self, args, kw)
    finally:
        ST["live"] = None
        if live is not None:
            try:
                rec.update(
                    forwards=live["i"], forward_s=live["forward_s"], read_back_s=live["read_s"], traced=live["traced"],
                    pad_to=live["pad_to"], files=live["files"], checks=live["checks"], forward_kwargs=live["kwargs"],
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
    _write_meta()
    return out


MiniMaxH3FlashPipeline._denoise = _denoise2076

# ---- the forward: its inputs before, its velocities right after (the step that follows is in place) ----------------
_forward0 = MiniMaxH3Transformer3DModel.forward


def _forward2076(self, *args, **kw):
    live = ST["live"]
    if live is None:
        return _forward0(self, *args, **kw)
    i = live["i"]
    live["i"] = i + 1
    t0 = time.perf_counter()
    if DUMP_VIDEO:
        _keep_in(live, "x", i, kw.get("video_1BVC"))
    _keep_in(live, "xa", i, kw.get("audio_1BAC"))
    try:
        live["kwargs"].append({k: _kinfo(v) for k, v in kw.items()})
    except Exception as e:  # noqa: BLE001 - a record only
        live["notes"].append(f"kwargs of f{i:02d}: {_err(e)}")
    t1 = time.perf_counter()
    out = _forward0(self, *args, **kw)
    try:  # the forward's own seconds end here; the read-back that follows is counted apart
        ttnn.synchronize_device(live["mesh"])
    except Exception as e:  # noqa: BLE001
        live["notes"].append(f"sync after f{i:02d}: {_err(e)}")
    t2 = time.perf_counter()
    try:
        if DUMP_VIDEO:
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


MiniMaxH3Transformer3DModel.forward = _forward2076

# ---- the time levels the pipeline really embeds (Flash hands the device embedding rows, not the levels) ------------
_tsr0 = MiniMaxH3FlashPipeline._timestep_rows


def _tsr2076(self, timestep, endpoint):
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


MiniMaxH3FlashPipeline._timestep_rows = _tsr2076

# ---- task 2069's flow, with the arm and the seed made known to the hooks --------------------------------------------
_render0 = d._render
_arm0 = d._arm


def _render2076(pipeline, prompt, refs, frames, seed):
    NOW["seed"] = seed
    try:
        return _render0(pipeline, prompt, refs, frames, seed)
    finally:
        NOW["seed"] = None


def _arm2076(pipeline, arm, prompt, refs, ctx, state):
    NOW["arm"] = arm
    ST["denoise"], ST["warm_denoise"], ST["other_denoise"] = [], 0, 0
    _HELD.clear()
    try:
        return _arm0(pipeline, arm, prompt, refs, ctx, state)
    except d.OutOfTime:
        raise
    except Exception as e:  # noqa: BLE001
        if arm not in CAND_ARMS:
            raise
        # A candidate arm's failure does not make the job fail or send it again: its row says what happened.
        import traceback

        text = traceback.format_exc()
        print(f"t2076: candidate arm {arm} failed: {_err(e)}\n{text}", flush=True)
        d._row_path(arm).write_text(json.dumps({"arm": arm, "failed": _err(e), "traceback": text[-3000:]}, indent=1))
        return None
    finally:
        if arm in CAND_ARMS or ST["denoise"]:
            _write_meta()
        NOW["arm"] = None


d._render = _render2076
d._arm = _arm2076


@pytest.mark.parametrize(("mesh_device", "device_params"), d._MESHES, indirect=["mesh_device", "device_params"])
def test_t2076(mesh_device, reset_seeds):
    d.test_t2069(mesh_device, reset_seeds)
