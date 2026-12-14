"""t1870p rig driver: the voice-row substitution control at one fixed forward-0 state (design: ltx-rt-mac).

Flash first + last + voice (ref2va), hedgehog seed 42, 243 frames 1344x768, six-forward schedule. The request's one
`_denoise` call is replaced by one call per arm with the same arguments (host rows cloned, keep_prompt=True); each
arm runs exactly ONE transformer forward (forward 0), the velocities are read back and a private exception stops the
loop before any scheduler write. After the last arm the base driver's Stop ends the request: no decode, no clip.

Arms (T1870P_ARMS): D production rows untouched; sham the substitution path with D's own rows; R the authors' rows
(R.npy); Z zeros in the 510 normalized voice rows; R0 / Z0 = R / Z with the 2016 endpoint-latent rows zeroed.
Every forward is written to the ledger T1870P_LEDGER first; the rig refuses a forward past 6 in total.
Rig only: nothing of this goes on ltx-rt. T1870P_SELFTEST=1 + `python drive1870p.py`: the flow with stand-ins, no device.
"""

import hashlib
import importlib.util
import inspect
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT = Path(os.environ["T1870P_OUT"])
ARMS = [a for a in os.environ["T1870P_ARMS"].split(",") if a]
ROWS = Path(os.environ["T1870P_ROWS"])
LEDGER = Path(os.environ["T1870P_LEDGER"])
SELF = os.environ.get("T1870P_SELFTEST") == "1"
BASE_FILE = os.environ["T1870_BASE"]
CAP = 6  # single forwards in total, over every job of this task
VOICE, ENDPOINT, CH_A, CH_V = 510, 2016, 32, 96
FIRST, SECOND = ("D", "sham", "R", "Z"), ("R0", "Z0")
WANT_ENV = {
    "MINIMAX_H3_LOWRES_STEPS": "0",
    "H3_SOL_ATTN": "0",
    "MINIMAX_H3_AUDIO_T_SHARD": "0",
    "MINIMAX_H3_DYNAMIC_LENGTH": "0",
    "T1809_MODE": "ref",
    "T1809_CELL": "voice",
    "T1809_FORWARDS": "6",
    "MINIMAX_H3_STEP_CACHE": None,
}
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1870P refused: not this job's env: {_bad}")
if not ARMS or len(set(ARMS)) != len(ARMS) or not (set(ARMS) <= set(FIRST) or set(ARMS) <= set(SECOND)):
    raise RuntimeError(f"T1870P refused: arms {ARMS}")
if set(ARMS) <= set(FIRST) and ARMS[0] != "D":
    raise RuntimeError("T1870P refused: the first job starts with arm D (the denominator)")

_spec = importlib.util.spec_from_file_location("drive1808_base", BASE_FILE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)
d.SEEDS = [42]
d.WARM = []  # no warm clip: every forward of the job is one of the control's
d.BASE = d.ROOT
d.SWITCHES = sorted(
    k for k in os.environ if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1809_", "T1842_", "T1870_", "T1870P_"))
)

import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from loguru import logger  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel,
)  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline  # noqa: E402
from models.tt_dit.utils.tensor import local_device_to_torch  # noqa: E402

ST = {
    "live": None,
    "ran": False,
    "arms": {},
    "order": [],
    "notes": [],
    "request": None,
    "t0": time.time(),
    "saved": set(),
}


class _Halt(BaseException):
    """Stops an arm right after its one forward; not an Exception, so no handler of the tree swallows it."""


def _err(e):
    return f"{type(e).__name__}: {str(e)[:300]}"


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _fsha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _save(name, array):
    path = OUT / name
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)
    return name


def _np(t):
    """A host tensor as numpy; bfloat16 as float32 (exact)."""
    t = t.detach().cpu()
    return np.ascontiguousarray((t.float() if t.dtype == torch.bfloat16 else t).numpy())


def _bf(t):
    """Host rows after the device's dtype cast (bfloat16), as float32."""
    return np.ascontiguousarray(t.detach().float().to(torch.bfloat16).float().cpu().numpy())


def _whole(tensor):
    """The tensor of the mesh's FIRST local device as torch (local_device_to_torch stops at the first local one)."""
    return tensor if isinstance(tensor, torch.Tensor) else local_device_to_torch(tensor)


def _parts(tensor):
    return [tensor] if isinstance(tensor, torch.Tensor) else [ttnn.to_torch(x) for x in ttnn.get_device_tensors(tensor)]


def _device_rows(tensor, count, width):
    t = _whole(tensor).float()
    rows = t.reshape(-1, t.shape[-1])
    if rows.shape[-1] != width or rows.shape[0] < count:
        raise ValueError(f"device tensor {tuple(t.shape)}: wanted at least {count} rows of {width}")
    return np.ascontiguousarray(rows[:count].numpy()), int(rows.shape[0])


def _is_dev(x):
    return isinstance(x, torch.Tensor) or isinstance(x, ttnn.Tensor)


def _dev_info(tensor, full=True):
    """Shape, dtype and a sha256 per device (all devices, or the first and the last for a big tensor after arm 1)."""
    out = {"shape": [int(v) for v in tensor.shape], "dtype": str(tensor.dtype)}
    if isinstance(tensor, torch.Tensor) or full:
        parts = _parts(tensor)
        digs = [_sha(_np(p)) for p in parts]
        out["devices_read"] = len(digs)
        out["unique"] = {k: digs.count(k) for k in sorted(set(digs))}
        out["first"], out["last"] = digs[0], digs[-1]
        last = parts[-1]
    else:
        devs = ttnn.get_device_tensors(tensor)
        first, last = ttnn.to_torch(devs[0]), ttnn.to_torch(devs[-1])
        out["devices_read"] = 2 if len(devs) > 1 else 1
        out["first"], out["last"] = _sha(_np(first)), _sha(_np(last))
    if last.numel() <= 16:
        out["values"] = [float(v) for v in last.reshape(-1).float().tolist()]
    return out, last


def _used():
    try:
        return sum(1 for line in LEDGER.read_text().splitlines() if line.strip())
    except FileNotFoundError:
        return 0


def _ledger(arm):
    with open(LEDGER, "a") as f:
        f.write(f"{int(time.time())} {os.environ.get('T1809_JOB', '?')} {arm}\n")
        f.flush()
        os.fsync(f.fileno())


def _voice_rows(arm, d_rows):
    """The 510 x 32 rows an arm writes into the voice slot; None: the production rows stay as they are (arm D)."""
    if arm == "D":
        return None
    if arm == "sham":
        return d_rows.clone()
    if arm in ("R", "R0"):
        r = np.load(ROWS / "R.npy")
        assert r.shape == (VOICE, CH_A) and r.dtype == np.float32, (r.shape, r.dtype)
        return torch.from_numpy(r.copy())
    return torch.zeros(VOICE, CH_A)


_denoise0 = MiniMaxH3FlashPipeline._denoise
_SIG = inspect.signature(_denoise0)


def _denoise1870p(self, *args, **kw):
    if getattr(self, "_warming", False) or ST["ran"]:
        raise RuntimeError("T1870P refused: a denoise that is not the control's one request")
    ST["ran"] = True
    b = _SIG.bind(self, *args, **kw)
    a = b.arguments
    layout, video0, audio0 = a["layout"], a["video_rows"], a["audio_rows"]
    cond_v, cond_a = int(layout.num_condition_video_rows), int(layout.num_condition_audio_rows)
    req = {
        "cond_video_rows": cond_v,
        "cond_audio_rows": cond_a,
        "video_rows": list(video0.shape),
        "audio_rows": list(audio0.shape),
        "video_dtype": str(video0.dtype),
        "audio_dtype": str(audio0.dtype),
        "video_rows_sha256": _sha(_np(video0)),
        "audio_rows_sha256": _sha(_np(audio0)),
        "denoise_args": {
            k: (v if v is None or isinstance(v, (bool, int, float, str)) else f"<{type(v).__name__}>")
            for k, v in a.items()
            if k not in ("self", "video_rows", "audio_rows")
        },
    }
    ST["request"] = req
    if (cond_v, cond_a) != (ENDPOINT, VOICE) or video0.shape[-1] != CH_V or audio0.shape[-1] != CH_A:
        raise RuntimeError(f"T1870P refused: not the control's layout: {req}")
    d_rows = audio0[:VOICE].clone()
    try:
        d32, dbf = np.load(ROWS / "D32.npy"), np.load(ROWS / "D.npy")
        req["production voice rows equal the prepared D32 bit for bit"] = bool(np.array_equal(_np(d_rows.float()), d32))
        req["their bfloat16 cast equals the prepared D bit for bit"] = bool(np.array_equal(_bf(d_rows), dbf))
        req["production voice rows against the prepared D32: max abs"] = float(np.abs(_np(d_rows.float()) - d32).max())
    except Exception as e:  # noqa: BLE001 - a record only
        ST["notes"].append(f"prepared rows compare: {_err(e)}")
    try:
        caps = getattr(self, "arena_caps", None)
        req["caps"] = {
            k: int(getattr(caps, k))
            for k in ("prompt", "condition_video_rows", "condition_audio_rows", "video_rows", "audio_rows")
        }
        req["roles"] = [str(r) for r in pm.build_slot_routing(layout, roles=self.adaln_slot_roles)[1]]
        req["task"] = str(getattr(self, "task", None))
    except Exception as e:  # noqa: BLE001
        ST["notes"].append(f"request record: {_err(e)}")
    for n, arm in enumerate(ARMS):
        if d.DEADLINE and d.DEADLINE - time.time() < 60:
            ST["notes"].append(f"arm {arm} not started: under 60 s to the deadline")
            break
        video, audio = video0.clone(), audio0.clone()
        sub = _voice_rows(arm, d_rows)
        if sub is not None:
            audio[:VOICE] = sub.to(audio.dtype)
        if arm in SECOND:
            video[:ENDPOINT] = 0
        rec = {
            "arm": arm,
            "order": n,
            "errors": [],
            "notes": [],
            "levels": [],
            "files": [],
            "fatal": None,
            "voice rows fed sha256 (host float32)": _sha(_np(audio[:VOICE].float())),
            "voice rows fed after the bfloat16 cast sha256": _sha(_bf(audio[:VOICE])),
            "endpoint rows fed after the bfloat16 cast sha256": _sha(_bf(video[:ENDPOINT])),
            "fed voice rows equal production rows bit for bit": bool(torch.equal(audio[:VOICE], d_rows)),
            "fed rows outside the voice slot equal the request's": bool(
                torch.equal(audio[VOICE:], audio0[VOICE:])
                and torch.equal(video[ENDPOINT:], video0[ENDPOINT:])
                and (arm in SECOND or torch.equal(video, video0))
            ),
        }
        ST["arms"][arm] = rec
        ST["order"].append(arm)
        _save(f"{arm}-voice-fed.npy", _np(audio[:VOICE].float()))
        keep_v, keep_a = video.clone(), audio.clone()
        live = {"arm": arm, "rec": rec, "pipe": self, "forwards": 0, "video": video, "audio": audio, "first": n == 0}
        ST["live"] = live
        a["video_rows"], a["audio_rows"], a["keep_prompt"] = video, audio, True
        halted = False
        t0 = time.time()
        calls, undo = _count_scheduler({k: a.get(k) for k in ("scheduler", "audio_scheduler")}, live)
        try:
            _denoise0(*b.args, **b.kwargs)
        except _Halt:
            halted = True
        finally:
            ST["live"] = None
            undo()
        rec["halted right after forward 0"] = halted
        rec["arm_s"] = round(time.time() - t0, 2)
        rec["host rows untouched by the arm"] = bool(torch.equal(video, keep_v) and torch.equal(audio, keep_a))
        rec[K_SCHED] = {k: calls[k] for k in ("counted", "before the forward", "after the forward")}
        # the loop multiplies the velocity by scheduler.step_coefficient(i) after the forward returns: the halt is
        # raised inside the forward hook, so that line is never reached; the count and the host rows say so
        rec[K_NOWRITE] = bool(halted and calls["after the forward"] == 0 and rec["host rows untouched by the arm"])
        logger.info(
            f"T1870P arm {arm}: halted {halted}, {rec['arm_s']} s, errors {len(rec['errors'])}, fatal {rec['fatal']}"
        )
        _flush()
        if not halted or rec["fatal"]:
            ST["notes"].append(f"arms after {arm} not run: halted {halted}, fatal {rec['fatal']}")
            break
    raise d.Stop()


MiniMaxH3FlashPipeline._denoise = _denoise1870p


K_SEGS = "prefix segments (refined text, picture projection, voice projection)"
KINDS = ("text", "endpoint latents", "voice", "target audio", "target video")  # the source table's order
# ltx-rt-mac's design file, line 29 (the bound old hedgehog layout): judged by rows1870p.py, recorded here; a real
# arm whose bound tensors give other numbers gets an error line (the stand-ins of the self test have sizes of their own)
WANT_LAYOUT = {
    "logical_n": 78205,
    "pad_to": 79872,
    "target audio rows": 810,
    "sequence": {
        "voice": [[2293, 2803]],
        "endpoint latents": [[2803, 4819]],
        "target audio": [[4819, 5629]],
        "target video": [[5629, 78205]],
        "padding": [[78205, 79872]],
    },
}


K_SCHED = "scheduler step calls in the arm (step, step_coefficient)"
K_NOWRITE = "halted before any scheduler write"


def _count_scheduler(schedulers, live):
    """Counts the calls of step / step_coefficient on the request's two schedulers during one arm, apart for before
    and after the arm's forward. Returns the counts and the undo. A scheduler that cannot be wrapped is named in
    'not counted'; nothing here is fatal."""
    calls = {"counted": [], "not counted": [], "before the forward": 0, "after the forward": 0}
    saved, seen = [], set()
    for name, s in schedulers.items():
        if s is None or id(s) in seen:
            continue
        seen.add(id(s))
        for m in ("step", "step_coefficient"):
            f = getattr(s, m, None)
            if not callable(f):
                continue

            def w(*a, _f=f, **k):
                calls["after the forward" if live["forwards"] >= 1 else "before the forward"] += 1
                return _f(*a, **k)

            try:
                had = m in vars(s)
                old = vars(s).get(m)
                setattr(s, m, w)
                saved.append((s, m, had, old))
                calls["counted"].append(f"{name}.{m}")
            except Exception as e:  # noqa: BLE001
                calls["not counted"].append(f"{name}.{m}: {_err(e)}")

    def undo():
        for s, m, had, old in reversed(saved):
            try:
                if had:
                    setattr(s, m, old)
                else:
                    delattr(s, m)
            except Exception:  # noqa: BLE001
                pass

    return calls, undo


def _runs(mask):
    """The [start, stop) runs of the True positions of a 1-D bool array."""
    m = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(m[1:] != m[:-1])
    return [[int(x), int(y)] for x, y in zip(edges[::2], edges[1::2])]


def _layout(tr, live, kw, args, segs):
    """Where each kind of row sits in the packed sequence, read from the tensors bound to this forward: the
    logical length (the `logical_n` tensor), the padded length (`pad_to`), the source-table rows of each kind (the
    three prefix segments' first rows, the transformer's static prefix rows, the two streams' capacities) and the
    packed order (`assembly_indices`: the source-table row of each packed row). Nothing here is a constant of ours
    but the 510 / 2016 the request was already refused on."""
    out = {
        "how": "logical_n and pad_to as bound to the forward; each packed row < logical_n is given the kind of "
        "the source-table row that assembly_indices names for it; rows >= logical_n are padding",
        "voice rows": VOICE,
        "endpoint rows": ENDPOINT,
        "target audio rows": int(live["audio"].shape[0]) - VOICE,
        "target video rows": int(live["video"].shape[0]) - ENDPOINT,
    }
    vals = (args.get("logical_n") or {}).get("values") if isinstance(args.get("logical_n"), dict) else None
    out["logical_n"] = int(vals[0]) if vals and len(set(vals)) == 1 else vals
    pad = kw.get("pad_to")
    out["pad_to"] = int(pad) if isinstance(pad, int) else None
    prefix = int(getattr(tr, "_static_prefix_rows", 0) or 0)
    a_cap, v_cap = int(kw["audio_1BAC"].shape[2]), int(kw["video_1BVC"].shape[2])
    out["static prefix rows"] = prefix
    out["stream capacities (audio, video)"] = [a_cap, v_cap]
    idx = live.get("assembly")
    if idx is None or len(segs) != 3 or not isinstance(out["logical_n"], int):
        out["sequence"] = None
        out["why no sequence"] = "assembly_indices, the three prefix segments or logical_n could not be read"
        return out
    starts = [int(g["first_row"]) for g in segs] + [prefix, prefix + a_cap]
    out["source table first rows"] = dict(zip(KINDS, starts))
    out["source table rows"] = prefix + a_cap + v_cap
    out["assembly_indices rows"] = int(idx.size)
    if starts != sorted(starts):
        out["sequence"] = None
        out["why no sequence"] = f"the source table's first rows are not in the order {KINDS}"
        return out
    n = min(out["logical_n"], int(idx.size))
    kind = np.searchsorted(np.asarray(starts), idx[:n], side="right") - 1
    seq = {name: _runs(kind == j) for j, name in enumerate(KINDS)}
    seq["padding"] = [[n, int(idx.size)]] if idx.size > n else []
    out["sequence"] = seq
    out["rows per kind"] = {name: sum(y - x for x, y in runs) for name, runs in seq.items()}
    out["source rows the padding points at"] = sorted({int(v) for v in np.unique(idx[n:])})[:8]
    for j, name in enumerate(KINDS):  # each kind's packed rows read its source rows in order, none twice
        got = idx[:n][kind == j]
        out.setdefault("in order", {})[name] = bool(got.size == 0 or np.array_equal(got, got[0] + np.arange(got.size)))
    return out


def _layout_errors(lay):
    """A real arm's layout against the design's numbers (rows1870p.py judges it again from the record)."""
    if SELF:
        return []
    bad = []
    for k in ("logical_n", "pad_to", "target audio rows"):
        if lay.get(k) != WANT_LAYOUT[k]:
            bad.append(f"{k} {lay.get(k)}, {WANT_LAYOUT[k]} in the design")
    seq = lay.get("sequence") or {}
    for k, want in WANT_LAYOUT["sequence"].items():
        if seq.get(k) != want:
            bad.append(f"sequence rows of {k}: {str(seq.get(k))[:80]}, {want} in the design")
    return bad


def _before(tr, live, kw):
    """Reads before the forward. Raises (before any forward is used) when the consumed voice rows are not the fed."""
    rec, pipe, arm, first = live["rec"], live["pipe"], live["arm"], live["first"]
    held = pipe._tt_cond_audio.value
    got, total = _device_rows(held, VOICE, CH_A)  # no host fallback: an unreadable buffer stops the arm
    want = _bf(live["audio"][:VOICE])
    rec["consumed voice rows sha256 (device, as float32)"] = _sha(got)
    rec["consumed voice rows equal the bfloat16 cast of the fed rows bit for bit"] = bool(np.array_equal(got, want))
    rec["files"].append(_save(f"{arm}-voice-consumed.npy", got))
    if not np.array_equal(got, want):
        raise RuntimeError(
            f"T1870P refused before the forward: arm {arm} consumed voice rows differ from the cast of the fed rows"
            f" (max abs {float(np.abs(got - want).max())})"
        )
    try:
        info, last = _dev_info(held)
        rec["voice buffer"] = info
        tail = last.float().reshape(-1, CH_A)[VOICE:]
        rec["voice buffer rows past 510: count, max abs"] = [
            int(tail.shape[0]),
            float(tail.abs().max()) if tail.numel() else 0.0,
        ]
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"voice buffer: {_err(e)}")
    for name in ("_tt_cond_video_short", "_tt_cond_video"):
        try:
            val = getattr(getattr(pipe, name, None), "value", None)
            if val is None:
                rec[f"{name}"] = None
                continue
            rows, total = _device_rows(val, ENDPOINT, CH_V)
            rec[name] = {
                "rows": total,
                "sha256 of the first 2016 rows": _sha(rows),
                "equal the bfloat16 cast of the fed endpoint rows bit for bit": bool(
                    np.array_equal(rows, _bf(live["video"][:ENDPOINT]))
                ),
                "max abs": float(np.abs(rows).max()),
            }
            rec[name]["devices"] = _dev_info(val)[0]
        except Exception as e:  # noqa: BLE001
            rec["errors"].append(f"{name}: {_err(e)}")
    try:
        tv, _ = _device_rows(kw["video_1BVC"], int(live["video"].shape[0]) - ENDPOINT, CH_V)
        ta, _ = _device_rows(kw["audio_1BAC"], int(live["audio"].shape[0]) - VOICE, CH_A)
        rec["target video rows in: sha256"], rec["target audio rows in: sha256"] = _sha(tv), _sha(ta)
        rec["target video rows in equal the cast of the fed rows"] = bool(
            np.array_equal(tv, _bf(live["video"][ENDPOINT:]))
        )
        rec["target audio rows in equal the cast of the fed rows"] = bool(
            np.array_equal(ta, _bf(live["audio"][VOICE:]))
        )
        rec["files"].append(_save(f"{arm}-in-a.npy", ta))
        if first:
            rec["files"].append(_save(f"{arm}-in-v.npy", tv))
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"target rows in: {_err(e)}")
    args = {}
    for k, v in kw.items():
        try:
            if _is_dev(v):
                big = int(np.prod([int(s) for s in v.shape])) > 4_000_000
                info, last = _dev_info(v, full=first or not big)
                args[k] = info
                if k == "assembly_indices":
                    live["assembly"] = _np(last).reshape(-1).astype(np.int64)
                if first and not big and "int" in str(last.dtype) and (f"idx-{k}") not in ST["saved"]:
                    ST["saved"].add(f"idx-{k}")
                    rec["files"].append(_save(f"idx-{k}.npy", _np(last)))
            else:
                args[k] = v if v is None or isinstance(v, (bool, int, float, str)) else f"<{type(v).__name__}>"
        except Exception as e:  # noqa: BLE001
            args[k] = f"<read failed: {_err(e)}>"
            rec["errors"].append(f"forward argument {k}: {_err(e)}")
    rec["forward arguments"] = args
    try:
        segs = []
        pend = getattr(tr, "_pending_prefix", None) or []
        for j, (seg, row) in enumerate(pend):
            big = int(np.prod([int(x) for x in seg.shape])) > 4_000_000
            info, last = _dev_info(seg, full=j == len(pend) - 1 or not big)  # a big segment: first + last device
            info["first_row"] = int(row)
            segs.append(info)
            if j == len(pend) - 1:  # the voice projection: the last segment, at prompt cap + condition video cap
                live["voice_row"] = int(row)
                proj = last.float().reshape(-1, last.shape[-1])[:VOICE]
                rec["files"].append(_save(f"{arm}-voice-proj.npy", np.ascontiguousarray(proj.numpy())))
                rec["voice projection rows sha256 (first 510, last device)"] = _sha(proj.numpy())
                # the projection is split by channel over the mesh (4 different device tensors in job a1), so the
                # source table is compared device by device, never one device against another (a1's flag did that)
                live["proj_devs"] = [_sha(q.float().reshape(-1, q.shape[-1])[:VOICE].numpy()) for q in _parts(seg)]
                rec["voice projection rows sha256 per device (first 510)"] = live["proj_devs"]
        rec[K_SEGS] = segs
        if len(segs) != 3:
            rec["errors"].append(f"{len(segs)} prefix segments at the forward, 3 expected")
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"prefix segments: {_err(e)}")
    try:
        rec["layout"] = _layout(tr, live, kw, args, rec.get(K_SEGS) or [])
        for line in _layout_errors(rec["layout"]):
            rec["errors"].append(f"layout: {line}")
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"layout: {_err(e)}")


def _after(tr, live, out):
    rec, arm = live["rec"], live["arm"]
    try:
        vv, _ = _device_rows(out[0], int(live["video"].shape[0]) - ENDPOINT, CH_V)
        va, _ = _device_rows(out[1], int(live["audio"].shape[0]) - VOICE, CH_A)
        rec["files"] += [_save(f"{arm}-vel-v.npy", vv), _save(f"{arm}-vel-a.npy", va)]
        rec["velocity"] = {
            "video": {
                "shape": list(vv.shape),
                "sha256": _sha(vv),
                "finite": bool(np.isfinite(vv).all()),
                "rms": float(np.sqrt(np.mean(np.square(vv.astype(np.float64))))),
            },
            "audio": {
                "shape": list(va.shape),
                "sha256": _sha(va),
                "finite": bool(np.isfinite(va).all()),
                "rms": float(np.sqrt(np.mean(np.square(va.astype(np.float64))))),
            },
        }
    except Exception as e:  # noqa: BLE001
        rec["fatal"] = f"velocity read: {_err(e)}"
        rec["errors"].append(rec["fatal"])
        return
    try:
        rec["velocity"]["audio"]["devices"] = _dev_info(out[1])[0]
        rec["velocity"]["video"]["devices"] = _dev_info(out[0], full=False)[0]
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"velocity per device: {_err(e)}")
    if SELF:
        return
    try:  # the cached projection the forward used: the voice rows of the source table, after the forward
        table = tr._source_table
        row = int(live["voice_row"])  # the first row of the voice projection segment, read before the forward
        width = int(table.shape[-1])
        cut = ttnn.slice(table, [0, 0, row, 0], [1, 1, row + VOICE, width])
        gots = [_sha(q.float().reshape(-1, width).numpy()) for q in _parts(cut)]
        ttnn.deallocate(cut)
        rec["source table voice rows after the forward: first row, sha256"] = [row, gots[0]]  # the first device
        rec["source table voice rows after the forward: sha256 per device"] = gots
        rec["source table voice rows equal the voice projection read before the forward"] = bool(
            len(gots) > 0 and gots == live.get("proj_devs")
        )
    except Exception as e:  # noqa: BLE001
        rec["notes"].append(f"source table read: {_err(e)}")


_forward0 = MiniMaxH3Transformer3DModel.forward


def _forward1870p(self, *args, **kw):
    live = ST["live"]
    if live is None or live["forwards"] >= 1 or _used() >= CAP or args:
        raise RuntimeError("T1870P refused: a forward that is not an arm's one forward (or past 6 in total)")
    rec = live["rec"]
    t0 = time.time()
    _before(self, live, kw)
    _ledger(live["arm"])
    live["forwards"] += 1
    t1 = time.time()
    out = _forward0(self, **kw)
    if not SELF:
        try:
            ttnn.synchronize_device(live["pipe"].mesh_device)
        except Exception as e:  # noqa: BLE001
            rec["notes"].append(f"sync: {_err(e)}")
    t2 = time.time()
    _after(self, live, out)
    del out
    rec["traced"], rec["pad_to"] = bool(kw.get("traced", False)), (
        kw.get("pad_to") if isinstance(kw.get("pad_to"), int) else None
    )
    rec["seconds (not a timing row): reads before, forward, reads after"] = [
        round(t1 - t0, 2),
        round(t2 - t1, 2),
        round(time.time() - t2, 2),
    ]
    raise _Halt()


MiniMaxH3Transformer3DModel.forward = _forward1870p

_tsr0 = MiniMaxH3FlashPipeline._timestep_rows


def _tsr1870p(self, timestep, endpoint):
    live = ST["live"]
    if live is not None:
        try:
            live["rec"]["levels"].append(
                {
                    "before_forward": live["forwards"],
                    "t": [float(v) for v in timestep.detach().flatten()],
                    "r": None if endpoint is None else [float(v) for v in endpoint.detach().flatten()],
                }
            )
        except Exception as e:  # noqa: BLE001
            live["rec"]["notes"].append(f"levels: {_err(e)}")
    return _tsr0(self, timestep, endpoint)


MiniMaxH3FlashPipeline._timestep_rows = _tsr1870p


def _libs():
    out = {}
    try:
        paths = sorted(
            {line.split()[-1] for line in open("/proc/self/maps") if line.rstrip().endswith(".so") or ".so." in line}
        )
        for p in paths:
            if "/build" in p and ("tt" in os.path.basename(p).lower()):
                out[p] = {"sha256": _fsha(p), "bytes": os.path.getsize(p)}
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _identities():
    """What this process loaded, by path, size and hash. Named variables only; the weights are not hashed here
    (26 G): their sums file is, with the size and time of each file it names."""
    out = {"interpreter": sys.executable, "python": sys.version.split()[0], "argv": list(sys.argv)}
    try:
        out["cwd"] = os.getcwd()
        names = ("T1870P_TREE", "TT_METAL_HOME", "TT_METAL_KERNEL_PATH", "PYTHONPATH", "LD_LIBRARY_PATH")
        names += ("MINIMAX_H3_FLASH_PATH", "MINIMAX_H3_MODEL_PATH", "TT_DIT_CACHE_DIR", "TT_METAL_CACHE")
        out["variables"] = {k: os.environ.get(k) for k in names}
        out["modules"] = {m.__name__: getattr(m, "__file__", None) for m in (ttnn, pm, torch, np)}
        out["versions"] = {"torch": torch.__version__, "numpy": np.__version__}
        kernel = os.environ.get("TT_METAL_KERNEL_PATH")
        if kernel and (Path(kernel) / "COMMIT").is_file():
            out["tree COMMIT file"] = (Path(kernel) / "COMMIT").read_text().strip()
        flash = os.environ.get("MINIMAX_H3_FLASH_PATH")
        if flash:
            folder = Path(flash) / "ref2va_bf16"
            out["flash weights"] = {
                "folder": str(folder),
                "resolved": str(folder.resolve()),
                "files (name, bytes, mtime)": [
                    [q.name, q.stat().st_size, int(q.stat().st_mtime)] for q in sorted(folder.iterdir()) if q.is_file()
                ][:40],
            }
            sums = Path(flash) / "SHA256SUMS.ref2va_bf16"
            if sums.is_file() and sums.stat().st_size < 65536:
                out["flash weights"]["sums file"] = {"path": str(sums), "sha256": _fsha(sums), "text": sums.read_text()}
        model = os.environ.get("MINIMAX_H3_MODEL_PATH")
        if model:
            found = sorted(Path(model).glob("*.json")) + sorted(Path(model).glob("*/*.json"))
            out["model configs sha256"] = {str(q): _fsha(q) for q in found[:40] if q.stat().st_size < (1 << 24)}
        for k in ("TT_DIT_CACHE_DIR", "TT_METAL_CACHE"):
            v = os.environ.get(k)
            if v and Path(v).is_dir():
                out[f"{k} top names"] = sorted(q.name for q in Path(v).iterdir())[:40]
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _inputs():
    out = {}
    rows = sorted(q for q in ROWS.iterdir() if q.is_file()) if ROWS.is_dir() else []
    for p in [d.IN / n for n in ("prompt.txt", "first.png", "last.png", "voice.wav")] + rows:
        try:
            out[str(p)] = _fsha(p)
        except Exception as e:  # noqa: BLE001
            out[str(p)] = _err(e)
    return out


def _flush(final=False):
    done = [
        a
        for a in ARMS
        if a in ST["arms"]
        and ST["arms"][a].get("halted right after forward 0")
        and not ST["arms"][a]["fatal"]
        and "velocity" in ST["arms"][a]
    ]
    meta = {
        "what": "t1870p voice-row substitution control, one forward per arm at forward 0; no verdict in this file",
        "job": os.environ.get("T1809_JOB"),
        "selftest": SELF,
        "arms_asked": ARMS,
        "arms_run": ST["order"],
        "arms_complete": done,
        "complete": done == ARMS,
        "forwards_in_ledger": _used(),
        "cap": CAP,
        "request": ST["request"],
        "arms": ST["arms"],
        "notes": ST["notes"],
        "tree": os.environ.get("T1870P_TREE"),
        "switches": {k: os.environ.get(k) for k in d.SWITCHES},
        "seconds_since_import": round(time.time() - ST["t0"], 1),
    }
    if final:
        meta["inputs_sha256"] = _inputs()
        meta["loaded_libraries"] = _libs()
        meta["identities"] = _identities()
        try:
            meta["ledger"] = LEDGER.read_text().splitlines()
        except Exception as e:  # noqa: BLE001
            meta["ledger"] = _err(e)
    tmp = OUT / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, default=str))
    os.replace(tmp, OUT / "meta.json")
    if final and done == ARMS:
        (OUT / "DONE").write_text(f"{' '.join(ARMS)}\n")
    return meta


@pytest.mark.parametrize(
    ("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"]
)
def test_t1870p(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    if (OUT / "started").exists() or _used() + len(ARMS) > CAP:
        raise RuntimeError(f"T1870P refused: tag already started, or {_used()} forwards used + {len(ARMS)} arms > {CAP}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "started").write_text(f"{int(time.time())} {' '.join(ARMS)}\n")
    try:
        d._run(mesh_device)
    finally:
        meta = _flush(final=True)
        logger.info(
            f"T1870P end: complete {meta['complete']}, arms {meta['arms_complete']}, ledger {meta['forwards_in_ledger']}"
        )


def _selftest():
    """The flow with stand-ins for the pipeline, the denoise and the forward: no device, no ledger of the real job."""
    global _denoise0, _forward0, _tsr0
    bf = torch.bfloat16

    def fake_denoise(
        self,
        transformer,
        layout,
        prompt_embeds,
        video_rows,
        audio_rows,
        scheduler,
        audio_scheduler,
        *a,
        keep_prompt=False,
        **k,
    ):
        assert keep_prompt
        pad = torch.zeros(2432, CH_A)
        pad[:VOICE] = audio_rows[:VOICE]
        self._tt_cond_audio = SimpleNamespace(value=pad.to(bf).reshape(1, 1, -1, CH_A))
        padv = torch.zeros(8192, CH_V)
        padv[:ENDPOINT] = video_rows[:ENDPOINT]
        self._tt_cond_video_short = SimpleNamespace(value=padv.to(bf).reshape(1, 1, -1, CH_V))
        transformer._pending_prefix = [
            (torch.ones(1, 1, 64, 8), 0),
            (padv[:, :8].reshape(1, 1, -1, 8) * 2, 64),
            (pad.to(bf).float()[:, :8].reshape(1, 1, -1, 8) * 3, 64 + 8192),
        ]
        self._timestep_rows(torch.tensor([0.0, 0.0, 0.999, 1.0]), torch.tensor([0.017, 0.066, 0.999, 1.0]))
        tv = torch.zeros(4000, CH_V)
        tv[: video_rows.shape[0] - ENDPOINT] = video_rows[ENDPOINT:]
        ta = torch.zeros(1216, CH_A)
        ta[: audio_rows.shape[0] - VOICE] = audio_rows[VOICE:]
        src = [(0, 64), (64 + 8192, VOICE), (64, ENDPOINT), (10688, 810), (10688 + 1216, 1200)]
        idx = torch.cat([torch.arange(x, x + n) for x, n in src] + [torch.zeros(4864 - 4600, dtype=torch.long)])
        scheduler.step_coefficient(0)
        for _ in range(2):  # the second forward must never start
            transformer.forward(
                video_1BVC=tv.to(bf).reshape(1, 1, -1, CH_V),
                audio_1BAC=ta.to(bf).reshape(1, 1, -1, CH_A),
                assembly_indices=idx.to(torch.int32).reshape(1, 1, 1, -1),
                rope_cos=torch.linspace(0, 1, 4864 * 8).cos().reshape(1, 1, 4864, 8),
                rope_sin=torch.linspace(0, 1, 4864 * 8).sin().reshape(1, 1, 4864, 8),
                logical_n=torch.tensor([[[[4600]]]], dtype=torch.int32),
                pad_to=4864,
                traced=False,
            )
            audio_scheduler.step_coefficient(0)  # never reached: the forward hook halts the arm

    def fake_forward(self, **kw):
        # every consumed voice row moves both velocities (the audio more); the endpoint rows move them weakly
        pipe = ST["live"]["pipe"]
        voice = pipe._tt_cond_audio.value.float().reshape(-1, CH_A)[:VOICE]
        ends = pipe._tt_cond_video_short.value.float().reshape(-1, CH_V)[:ENDPOINT]
        v, a = kw["video_1BVC"].float(), kw["audio_1BAC"].float()
        nv, na = v.shape[2], a.shape[2]
        v = v + 0.1 * voice.repeat(-(-nv // VOICE), CH_V // CH_A)[:nv] + 0.02 * ends.repeat(-(-nv // ENDPOINT), 1)[:nv]
        a = a + 0.5 * voice.repeat(-(-na // VOICE), 1)[:na] + 0.02 * ends[:, :CH_A].repeat(-(-na // ENDPOINT), 1)[:na]
        return v.to(bf), a.to(bf)

    class Tr:
        forward = _forward1870p
        _static_prefix_rows = 64 + 8192 + 2432

    class Pipe:
        _warming = False
        mesh_device = None
        arena_caps = SimpleNamespace(
            prompt=64, condition_video_rows=8192, condition_audio_rows=2432, video_rows=4000, audio_rows=1216
        )
        adaln_slot_roles = None
        _denoise = _denoise1870p
        _timestep_rows = _tsr1870p

    _denoise0, _forward0, _tsr0 = fake_denoise, fake_forward, (lambda self, t, e: None)
    OUT.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(1)
    video = torch.randn(ENDPOINT + 1200, CH_V, generator=g)
    audio = torch.randn(VOICE + 810, CH_A, generator=g)
    audio[:VOICE] = torch.from_numpy(np.load(ROWS / "D32.npy"))
    nv, na = int(video.shape[0]), int(audio.shape[0])
    layout = SimpleNamespace(  # with what build_slot_routing reads, so the request record carries the slot roles
        num_condition_video_rows=ENDPOINT,
        num_condition_audio_rows=VOICE,
        sequence_length=nv + na,
        video_indices=torch.arange(nv),
        audio_indices=torch.arange(nv, nv + na),
    )
    try:
        sch = [SimpleNamespace(step_coefficient=lambda i: 1.0) for _ in range(2)]
        Pipe()._denoise(Tr(), layout, None, video, audio, sch[0], sch[1], num_latent_frames=31)
    except d.Stop:
        pass
    meta = _flush(final=True)
    print(
        "SELFTEST",
        json.dumps(
            {
                "complete": meta["complete"],
                "arms": meta["arms_complete"],
                "ledger": meta["forwards_in_ledger"],
                "notes": meta["notes"],
                "errors": {a: r["errors"] for a, r in meta["arms"].items()},
                "layout": sorted({json.dumps((r.get("layout") or {}).get("sequence")) for r in meta["arms"].values()}),
                "scheduler": sorted({json.dumps(r.get(K_SCHED)) for r in meta["arms"].values()}),
                "no scheduler write": all(r.get(K_NOWRITE) for r in meta["arms"].values()),
                "second forward": (
                    "refused" if all(r["halted right after forward 0"] for r in meta["arms"].values()) else "?"
                ),
            }
        )[:2500],
    )


if SELF and __name__ == "__main__":
    try:
        _selftest()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
