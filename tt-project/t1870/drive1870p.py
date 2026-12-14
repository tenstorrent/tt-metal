"""t1870p rig driver: the bound D and R pair at forward 0 (contract: ltx-rt-mac note 9309bb51d2fda920).

Flash first + last + voice (ref2va), hedgehog seed 42, 243 frames 1344x768, six-forward schedule; a child of
drive1896.py (jobs 259 and 265, whose six-forward ledger stays as it is). The request's one `_denoise` call is
replaced by one call per arm with the same arguments (host rows cloned, keep_prompt=True); each arm runs exactly ONE
transformer forward (forward 0), the velocities are read back and a private exception stops the loop before any
scheduler write. After the last arm the base driver's Stop ends the request: no decode, no clip.

Arms: exactly D (production rows untouched) then R (the authors' rows, R.npy, in the 510 voice rows).
New against the parent: the prompt tensor is read back from every device at the bind (before `_denoise0`, so before
forward 0) with its shapes, dtype, layout, storage, memory config, all device ids and digests, and each distinct copy
is saved as float32 with the round trip to the original bfloat16 bits checked; the text token tags are captured where
the request encodes its prompt (`_encode_request_prompt`), so a reused encode cannot go around the capture; the
request rows, the layout arrays, the sources, the loaded libraries and module files are bound before any forward;
both arms read every device; an arm's inputs are sealed (a file, its sha256 in the ledger line) before its ledger
line, arm R only when everything outside the voice slot equals arm D's. A mandatory read that fails raises before the
forward: no forward, no ledger line, no placeholder in the record.
Every forward is written to the ledger T1870P_LEDGER first; the rig refuses a forward past 2 in total.
Equal hashes with jobs 259 / 265 are a regression cross-check only, never proof of those jobs' prompt bytes.
Rig only: nothing of this goes on ltx-rt. T1870P_SELFTEST=1 + `python drive1870p.py`: the flow with stand-ins, no
device (T1870P_SELFBREAK=1|2|3: a changed prompt, an unreadable buffer, arm R differing: each must be refused).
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
CAP = 2  # single forwards in total: the new D and R pair, one forward each
CONTRACT = "ltx-rt-mac note 9309bb51d2fda920"
K_DIGS = "sha256 per device (original bits)"
VOICE, ENDPOINT, CH_A, CH_V = 510, 2016, 32, 96
FIRST, SECOND = ("D", "R"), ()
WANT_ENV = {
    "MINIMAX_H3_LOWRES_STEPS": "0",
    "H3_SOL_ATTN": "0",
    "MINIMAX_H3_AUDIO_T_SHARD": "0",
    "MINIMAX_H3_DYNAMIC_LENGTH": "0",
    "T1809_MODE": "ref",
    "T1809_CELL": "voice",
    "T1809_FORWARDS": "6",
    "MINIMAX_H3_STEP_CACHE": None,
    "MINIMAX_H3_PROMPT_REUSE": None,
}
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1870P refused: not this job's env: {_bad}")
if ARMS != ["D", "R"]:
    raise RuntimeError(f"T1870P refused: arms {ARMS}: exactly D,R (the denominator first)")

_spec = importlib.util.spec_from_file_location("drive1808_base", BASE_FILE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)
d.SEEDS = [42]
d.WARM = []  # no warm clip: every forward of the job is one of the control's
d.BASE = d.ROOT
# named, non-sensitive variables only: the environment is never listed
d.SWITCHES = (
    "MINIMAX_H3_MODEL_PATH",
    "MINIMAX_H3_FLASH_PATH",
    "MINIMAX_H3_DYNAMIC_LENGTH",
    "MINIMAX_H3_LOWRES_STEPS",
    "MINIMAX_H3_AUDIO_T_SHARD",
    "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM",
    "MINIMAX_H3_STEP_CACHE",
    "MINIMAX_H3_PROMPT_REUSE",
    "H3_SOL_ATTN",
    "LTX_TRACED",
    "T1809_FLASH",
    "T1809_CELL",
    "T1809_MODE",
    "T1809_FORWARDS",
    "T1809_ROOT",
    "T1809_IN",
    "T1809_ARM",
    "T1809_OVR",
    "T1809_DEADLINE",
    "T1809_SHA",
    "T1809_JOB",
    "T1809_CMP",
    "T1842_RUNG",
    "T1842_PROMPT",
    "T1870_BASE",
    "T1870P_OUT",
    "T1870P_ARMS",
    "T1870P_ROWS",
    "T1870P_LEDGER",
    "T1870P_TREE",
    "T1870P_TREE_PARENT",
    "T1870P_OLD_LEDGER",
    "T1870P_SELFTEST",
    "T1870P_SELFBREAK",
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
    "encodes": [],
    "prompt": None,
    "bound": None,
    "files": {},
    "seals": {},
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


def _must(cond, text):
    """A mandatory read or equality of the contract: when it fails no forward runs and nothing stands in for it."""
    if not cond:
        ST["notes"].append(f"refused: {text}")
        raise RuntimeError(f"T1870P refused before the forward: {text}")


def _raw(p):
    """A host tensor's original bits as numpy (bfloat16 as int16)."""
    p = p.detach().cpu().contiguous()
    return np.ascontiguousarray((p.view(torch.int16) if p.dtype == torch.bfloat16 else p).numpy())


def _stored(p, raw):
    """The array a copy is stored as (bfloat16 as float32) and whether it returns the original bits."""
    p = p.detach().cpu().contiguous()
    if p.dtype != torch.bfloat16:
        return raw, True
    f32 = np.ascontiguousarray(p.float().numpy())
    back = torch.from_numpy(f32).to(torch.bfloat16).view(torch.int16).numpy()
    return f32, bool(np.array_equal(raw, back))


def _facts(t):
    """What binds a tensor as consumed: logical and padded shape, dtype, layout, storage and memory config."""
    if isinstance(t, torch.Tensor):
        return {"host": True, "shape": [int(v) for v in t.shape], "dtype": str(t.dtype)}
    mc = t.memory_config()
    sharded = mc.is_sharded
    return {
        "host": False,
        "shape": [int(v) for v in t.shape],
        "padded_shape": [int(v) for v in t.padded_shape],
        "dtype": str(t.dtype),
        "layout": str(t.layout),
        "storage_type": str(t.storage_type()),
        "allocated": bool(t.is_allocated()),
        "memory_layout": str(mc.memory_layout),
        "buffer_type": str(mc.buffer_type),
        "shard_spec": str(mc.shard_spec),
        "sharded": bool(sharded() if callable(sharded) else sharded),
        "memory_config": str(mc),
    }


def _mesh_ids(pipe):
    mesh = getattr(pipe, "mesh_device", None)
    return None if mesh is None else [int(v) for v in mesh.get_device_ids()]


def _savef(name, array):
    """Saves an array and binds the file: its sha256, the sha256 of the array bytes, shape and dtype."""
    _save(name, array)
    out = {
        "file": name,
        "file_sha256": _fsha(OUT / name),
        "sha256": _sha(array),
        "shape": [int(v) for v in array.shape],
        "dtype": str(array.dtype),
    }
    ST["files"][name] = out
    return out


def _copies(prefix, tensor, save=True):
    """Every device's copy of a tensor: a digest of the original bits per device (mesh order), and each DISTINCT
    copy stored (bfloat16 as float32, the round trip to the original bits checked)."""
    parts = _parts(tensor)
    digs, distinct, ok = [], {}, True
    for p in parts:
        raw = _raw(p)
        dig = _sha(raw)
        if dig not in distinct:
            arr, rt = _stored(p, raw)
            ok = ok and rt
            distinct[dig] = {
                "variant": len(distinct),
                "read dtype": str(p.dtype),
                "read shape": [int(v) for v in p.shape],
                "sha256 of the stored array": _sha(arr),
                "stored dtype": str(arr.dtype),
            }
            if save:
                distinct[dig]["file"] = _savef(f"{prefix}-v{distinct[dig]['variant']}.npy", arr)
        digs.append(dig)
    return {
        "facts": _facts(tensor),
        "devices": len(parts),
        K_DIGS: digs,
        "variant per device": [distinct[g]["variant"] for g in digs],
        "distinct": distinct,
        "stored copies return the original bits": ok,
    }


def _argrec(k, v):
    """A denoise argument for the record: a value, a tensor bound with its copies, or what it is."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if _is_dev(v):
        return _copies(f"denoise-{k}", v)
    if isinstance(v, (list, tuple, dict)):
        return {"type": type(v).__name__, "len": len(v), "repr": repr(v)[:2000]}
    return f"<{type(v).__name__}>"


def _used():
    try:
        return sum(1 for line in LEDGER.read_text().splitlines() if line.strip())
    except FileNotFoundError:
        return 0


def _ledger(arm, seal):
    with open(LEDGER, "a") as f:
        f.write(f"{int(time.time())} {os.environ.get('T1809_JOB', '?')} {arm} {seal}\n")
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


_encode0 = MiniMaxH3FlashPipeline._encode_request_prompt


def _encode1870p(self, *args, **kw):
    """Captures the prompt tensor and the text token tags where the request gets them, so a reused encode cannot go
    around the capture. The prompt text is never written: only its sha256."""
    info = {"at_s": round(time.time() - ST["t0"], 2), "warming": bool(getattr(self, "_warming", False))}
    try:
        a = inspect.signature(_encode0).bind(self, *args, **kw).arguments
        info["flavor"] = str(a.get("flavor"))
        info["prompt text sha256 (utf-8; the text is not written)"] = hashlib.sha256(
            str(a.get("prompt")).encode()
        ).hexdigest()
        info["keyframes"], info["references"] = len(a.get("keyframes") or ()), len(a.get("references") or ())
        info["MINIMAX_H3_PROMPT_REUSE"] = os.environ.get("MINIMAX_H3_PROMPT_REUSE")
        store = getattr(self, "_prompt_reuse", None)
        info["kept encodes before the call"] = None if store is None else len(store)
        if store is not None and not SELF:
            key = pm.prompt_reuse_key(a.get("flavor"), a.get("prompt"), a.get("keyframes"), a.get("references", ()))
            info["key seen before"] = bool(key in store)
            info["a kept host copy is uploaded instead of a new encode"] = bool(store.get(key) is not None)
    except Exception as e:  # noqa: BLE001 - the bind refuses a record with an error
        info["error"] = _err(e)
    out = _encode0(self, *args, **kw)
    embeds, tags = out
    ST["encodes"].append({"info": info, "embeds": embeds, "tags": tags.detach().clone()})
    return out


MiniMaxH3FlashPipeline._encode_request_prompt = _encode1870p


def _bind(pipe, a, layout, video0, audio0, req):
    """The contract's bind at the driver boundary, before `_denoise0` and so before forward 0: every shared input is
    read, hashed and saved. A read that fails raises here: no forward, no ledger line."""
    encs = ST["encodes"]
    _must(len(encs) == 1, f"{len(encs)} prompt encodes captured, exactly 1 wanted")
    enc = encs[0]
    _must("error" not in enc["info"], f"the encode record failed: {enc['info'].get('error')}")
    prompt = a["prompt_embeds"]
    _must(prompt is enc["embeds"], "the denoise's prompt tensor is not the object the request's encode returned")
    ids = _mesh_ids(pipe)
    _must(SELF or (ids is not None and len(ids) == 32 and len(set(ids)) == 32), f"device ids {ids}: 32 wanted")
    rec = _copies("prompt-embeds", prompt)
    _must(rec["stored copies return the original bits"], "a stored prompt copy does not return the original bits")
    if not SELF:
        _must(rec["devices"] == 32, f"{rec['devices']} device copies of the prompt, 32 wanted")
        _must(rec["facts"]["allocated"], "the prompt tensor is not allocated at the bind")
        _must(
            "BFLOAT16" in rec["facts"]["dtype"].upper()
            and all(v["read dtype"] == "torch.bfloat16" for v in rec["distinct"].values()),
            f"the prompt is not consumed and read as bfloat16: {rec['facts']['dtype']}",
        )
    rec["device ids (mesh order)"] = ids
    rec["sha256 by device id"] = None if ids is None else {str(i): g for i, g in zip(ids, rec[K_DIGS])}
    rec["encode"] = enc["info"]
    rec["cast state"] = (
        "bfloat16 on the devices as the request's encode returned it; stored copies are float32 of the same bits"
    )
    rec["text token tags"] = _savef("text-token-tags.npy", _np(enc["tags"]))
    ST["prompt"] = rec
    req["denoise_args"]["prompt_embeds"] = "bound: see `prompt` (read back from every device, each distinct copy saved)"
    lay = {
        "type": type(layout).__name__,
        "sequence_length": int(layout.sequence_length),
        "num_condition_video_rows": int(layout.num_condition_video_rows),
        "num_condition_audio_rows": int(layout.num_condition_audio_rows),
        "digest": layout.digest().hex(),
    }
    for k in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"):
        v = getattr(layout, k)
        lay[k] = None if v is None else _savef(f"layout-{k}.npy", _np(v))
    _must(lay["token_tags"] and lay["position_ids"], "the layout has no token tags or position ids")
    try:
        at_text = _np(layout.token_tags)[_np(layout.text_indices).reshape(-1)]
        lay["token tags at the text indices equal the encode's text token tags"] = bool(
            np.array_equal(at_text.reshape(-1), _np(enc["tags"]).reshape(-1))
        )
    except Exception as e:  # noqa: BLE001 - a reading aid, the arrays themselves are saved
        lay["token tags at the text indices equal the encode's text token tags"] = _err(e)
    bound = {
        "request rows": {
            "video": _copies("request-video-rows", video0),
            "audio": _copies("request-audio-rows", audio0),
        },
        "layout": lay,
        "sources": _sources(),
        "libraries": _libs(),
        "identities": _identities(),
        "inputs": _inputs(),
    }
    _must("error" not in bound["libraries"], f"loaded libraries: {bound['libraries'].get('error')}")
    _must("error" not in bound["identities"], f"identities: {bound['identities'].get('error')}")
    if not SELF:
        _must(bound["libraries"], "no loaded library of the build was found")
        _must(bound["sources"]["drive1896.py"], "the parent driver is not beside this driver")
        _must(bound["sources"]["count"] > 0, "no loaded module file of the tree was found")
        bad = [k for k, v in bound["inputs"].items() if len(str(v)) != 64]
        _must(not bad, f"input files without a hash: {bad}")
    ST["bound"] = bound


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
            k: _argrec(k, v)
            for k, v in a.items()
            if k not in ("self", "video_rows", "audio_rows", "prompt_embeds")
        },
    }
    ST["request"] = req
    if (cond_v, cond_a) != (ENDPOINT, VOICE) or video0.shape[-1] != CH_V or audio0.shape[-1] != CH_A:
        raise RuntimeError(f"T1870P refused: not the control's layout: {req}")
    _bind(self, a, layout, video0, audio0, req)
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
        _must(rec["fed rows outside the voice slot equal the request's"], f"arm {arm}: fed rows differ outside the voice")
        again = _copies("prompt-embeds", a["prompt_embeds"], save=False)
        _must(
            again[K_DIGS] == ST["prompt"][K_DIGS] and again["facts"] == ST["prompt"]["facts"],
            f"arm {arm}: the prompt on the devices at the arm's start is not the bound one",
        )
        rec["prompt at the arm's start equals the bound prompt on every device"] = True
        _save(f"{arm}-voice-fed.npy", _np(audio[:VOICE].float()))
        keep_v, keep_a = video.clone(), audio.clone()
        live = {"arm": arm, "rec": rec, "pipe": self, "forwards": 0, "video": video, "audio": audio, "first": n == 0}
        live["prompt"] = a["prompt_embeds"]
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
    for e in ST["encodes"]:  # no device tensor is held past the request
        e["embeds"] = None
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
        rec["files"].append(_save(f"{arm}-in-v.npy", tv))
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"target rows in: {_err(e)}")
    args = {}
    for k, v in kw.items():
        try:
            if _is_dev(v):
                big = int(np.prod([int(s) for s in v.shape])) > 4_000_000
                info, last = _dev_info(v)  # every device, both arms
                args[k] = info
                if k == "assembly_indices":
                    live["assembly"] = _np(last).reshape(-1).astype(np.int64)
                if first and not big and "int" in str(last.dtype) and (f"idx-{k}") not in ST["saved"]:
                    ST["saved"].add(f"idx-{k}")
                    rec["files"].append(_save(f"idx-{k}.npy", _np(last)))
            else:
                args[k] = v if v is None or isinstance(v, (bool, int, float, str)) else f"<{type(v).__name__}>"
        except Exception as e:  # noqa: BLE001 - no placeholder: the error entry stops the arm at its seal
            rec["errors"].append(f"forward argument {k}: {_err(e)}")
    rec["forward arguments"] = args
    try:
        segs = []
        pend = getattr(tr, "_pending_prefix", None) or []
        for j, (seg, row) in enumerate(pend):
            info, last = _dev_info(seg)  # every device, both arms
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


def _seal(tr, live, kw):
    """Seals an arm's inputs before its ledger line: no failed read, the prompt still the bound bits, every consumed
    tensor bound (saved once), arm R equal to arm D outside the voice slot. Raises: then no forward and no line."""
    rec, pipe, arm, first = live["rec"], live["pipe"], live["arm"], live["first"]
    _must(not rec["errors"], f"arm {arm}: a read before the forward failed: {rec['errors'][:3]}")
    _must(rec.get("levels"), f"arm {arm}: no t / r level was recorded before the forward")
    prompt = live["prompt"]
    if isinstance(prompt, torch.Tensor) or prompt.is_allocated():
        now = _copies("prompt-embeds", prompt, save=False)
        _must(now[K_DIGS] == ST["prompt"][K_DIGS], f"arm {arm}: the prompt at the forward is not the bound one")
        rec["prompt at the forward"] = "read again on every device: the bound bits"
    else:
        rec["prompt at the forward"] = "released by the pipeline before the forward; read again at the arm's start"
    cons = {}
    for k, v in kw.items():
        if _is_dev(v):
            c = _copies(f"arg-{k}", v, save=first)
            _must(c["stored copies return the original bits"], f"arm {arm}: argument {k} does not store exactly")
            cons[k] = c
        else:
            cons[k] = v if v is None or isinstance(v, (bool, int, float, str)) else f"<{type(v).__name__}>"
    rec["forward arguments bound"] = cons
    bufs = {}
    for name in ("_tt_cond_video_short", "_tt_cond_video"):
        val = getattr(getattr(pipe, name, None), "value", None)
        bufs[name] = None if val is None else _copies(f"cond{name[8:].replace('_', '-')}", val, save=first)
    rec["condition video buffers bound"] = bufs
    voice = _copies(f"{arm}-cond-audio", pipe._tt_cond_audio.value)
    rec["voice buffer bound"] = voice
    segs = rec.get(K_SEGS) or []
    _must(len(segs) == 3, f"arm {arm}: {len(segs)} prefix segments, 3 wanted")
    pair = lambda c: None if c is None else ([c["facts"], c[K_DIGS]] if isinstance(c, dict) else c)  # noqa: E731
    shared = {
        "prompt": ST["prompt"][K_DIGS],
        "text token tags": ST["prompt"]["text token tags"]["sha256"],
        "request rows": {k: v[K_DIGS] for k, v in ST["bound"]["request rows"].items()},
        "layout digest": ST["bound"]["layout"]["digest"],
        "fed endpoint rows": rec["endpoint rows fed after the bfloat16 cast sha256"],
        "forward arguments": {k: pair(c) for k, c in cons.items()},
        "forward arguments, the parent's digests": rec["forward arguments"],
        "condition video buffers": {k: pair(c) for k, c in bufs.items()},
        "target rows in": [rec.get("target video rows in: sha256"), rec.get("target audio rows in: sha256")],
        "prefix segments 0 and 1": segs[:2],
        "t and r": {k: rec["levels"][-1].get(k) for k in ("t", "r")},
    }
    _must(all(shared["target rows in"]), f"arm {arm}: target rows in were not read")
    if not first:
        ref = ST["seals"][ARMS[0]]["shared"]
        diff = [k for k in shared if shared[k] != ref.get(k)]
        _must(not diff, f"arm {arm}: inputs outside the voice slot differ from arm {ARMS[0]}'s: {diff}")
        rec["inputs outside the voice slot equal the first arm's"] = True
        rec["layout record equals the first arm's"] = bool(rec.get("layout") == ST["arms"][ARMS[0]].get("layout"))
    seal = {
        "contract": CONTRACT,
        "arm": arm,
        "job": os.environ.get("T1809_JOB"),
        "tree": os.environ.get("T1870P_TREE"),
        "device ids (mesh order)": ST["prompt"]["device ids (mesh order)"],
        "shared": shared,
        "voice": {
            "fed (host float32) sha256": rec["voice rows fed sha256 (host float32)"],
            "fed after the bfloat16 cast sha256": rec["voice rows fed after the bfloat16 cast sha256"],
            "consumed (device, as float32) sha256": rec["consumed voice rows sha256 (device, as float32)"],
            "buffer": pair(voice),
            "projection per device (first 510 rows)": rec.get("voice projection rows sha256 per device (first 510)"),
            "prefix segment 2": segs[2],
        },
        "bound files (sha256 of each file)": {n: f["file_sha256"] for n, f in sorted(ST["files"].items())},
        "arm files (sha256 of each file)": {n: _fsha(OUT / n) for n in sorted(set(rec["files"]))},
        "sources sha256": hashlib.sha256(
            json.dumps(ST["bound"]["sources"], sort_keys=True, default=str).encode()
        ).hexdigest(),
        "libraries": ST["bound"]["libraries"],
    }
    text = json.dumps(seal, sort_keys=True, indent=1, default=str)
    name = f"{arm}-inputs-seal.json"
    tmp = OUT / (name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, OUT / name)
    sha = _fsha(OUT / name)
    ST["seals"][arm] = {"file": name, "sha256": sha, "shared": shared}
    rec["inputs seal"] = {"file": name, "sha256": sha, "in the ledger line": True}
    return sha


_forward0 = MiniMaxH3Transformer3DModel.forward


def _forward1870p(self, *args, **kw):
    live = ST["live"]
    if live is None or live["forwards"] >= 1 or _used() >= CAP or args:
        raise RuntimeError("T1870P refused: a forward that is not an arm's one forward (or past 2 in total)")
    rec = live["rec"]
    t0 = time.time()
    _before(self, live, kw)
    _ledger(live["arm"], _seal(self, live, kw))  # the seal raises before any ledger line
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


def _sources():
    """sha256 of this driver, its parent, the base driver, the wrapper, and of every loaded module file under the
    tree and the build: the driver and model source as this process imported them."""
    here = Path(__file__).resolve()
    out = {"driver": {"path": str(here), "sha256": _fsha(here)}, "base driver": {"path": BASE_FILE, "sha256": _fsha(BASE_FILE)}}
    for n in ("drive1896.py", "arm1870p.sh"):
        p = here.parent / n
        out[n] = {"path": str(p), "sha256": _fsha(p)} if p.is_file() else None
    roots = [os.environ.get(k) for k in ("TT_METAL_KERNEL_PATH", "TT_METAL_HOME")]
    roots = [str(Path(r).resolve()) + os.sep for r in roots if r]
    mods = {}
    for name, m in sorted(list(sys.modules.items())):
        try:
            f = getattr(m, "__file__", None)
            if isinstance(f, str) and roots and str(Path(f).resolve()).startswith(tuple(roots)) and os.path.isfile(f):
                mods[name] = {"path": f, "sha256": _fsha(f)}
        except Exception as e:  # noqa: BLE001 # one odd module is on record, it does not end the request
            mods[name] = {"path": repr(getattr(m, "__file__", None))[:200], "error": _err(e)}
    out["loaded modules under the tree and the build"] = mods
    out["count"] = len(mods)
    out["tree commit"], out["tree parent commit"] = os.environ.get("T1870P_TREE"), os.environ.get("T1870P_TREE_PARENT")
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
        "what": "t1870p: the bound D and R pair, one forward each at forward 0; no verdict in this file",
        "contract": CONTRACT,
        "reading": "equal hashes with jobs 259 / 265 are a regression cross-check, never proof of their prompt bytes",
        "old ledger (kept as it is)": os.environ.get("T1870P_OLD_LEDGER"),
        "prompt": ST["prompt"],
        "bound": ST["bound"],
        "files": ST["files"],
        "seals": {k: {"file": v["file"], "sha256": v["sha256"]} for k, v in ST["seals"].items()},
        "encodes": [e["info"] for e in ST["encodes"]],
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
            meta["loaded modules at the end equal the bound sources"] = bool(
                ST["bound"] and _sources() == ST["bound"]["sources"]
            )
        except Exception as e:  # noqa: BLE001
            meta["loaded modules at the end equal the bound sources"] = _err(e)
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
    global _denoise0, _forward0, _tsr0, _encode0
    bf = torch.bfloat16
    brk = os.environ.get("T1870P_SELFBREAK", "")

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
        if brk == "1":  # the prompt changes after the bind: the seal must refuse the forward
            bits = prompt_embeds.view(torch.int16)
            bits[0, 0, 0] = bits[0, 0, 0] ^ 1
        if brk == "2":  # a buffer that cannot be read: no forward, no placeholder
            self._tt_cond_video_short = SimpleNamespace(value=object())
        if brk == "3" and ST["live"]["arm"] != "D":  # arm R with another shared input: refused after D's forward
            tv[3999, 0] += 1.0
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
        _encode_request_prompt = _encode1870p
        _prompt_reuse = {}

    def fake_encode(self, flavor, prompt, keyframes, references=()):
        return torch.randn(1, 64, 16, generator=torch.Generator().manual_seed(2)).to(bf), tags.clone()

    _denoise0, _forward0, _tsr0, _encode0 = fake_denoise, fake_forward, (lambda self, t, e: None), fake_encode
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
        text_indices=torch.arange(nv + na, nv + na + 64),
        token_tags=torch.arange(nv + na + 64) % 7,
        position_ids=torch.zeros(nv + na + 64, 3, dtype=torch.long),
        digest=lambda: bytes(32),
    )
    tags = layout.token_tags[layout.text_indices]
    want = {"1": 0, "2": 0, "3": 1}
    try:
        sch = [SimpleNamespace(step_coefficient=lambda i: 1.0) for _ in range(2)]
        pipe = Pipe()
        prompt, _ = pipe._encode_request_prompt("ref2va", "a stand-in prompt", [], [])
        pipe._denoise(Tr(), layout, prompt, video, audio, sch[0], sch[1], num_latent_frames=31)
    except d.Stop:
        pass
    except RuntimeError as e:
        if not brk:
            raise
        ok = "refused before the forward" in str(e) and _used() == want.get(brk)
        print("SELFBREAK", brk, json.dumps({"ok": ok, "ledger": _used(), "want": want.get(brk), "refusal": str(e)[:260]}))
        sys.exit(0 if ok else 1)
    if brk:
        print("SELFBREAK", brk, json.dumps({"ok": False, "ledger": _used(), "refusal": None}))
        sys.exit(1)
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
                "prompt": [meta["prompt"]["devices"], meta["prompt"]["stored copies return the original bits"]],
                "seals": meta["seals"],
                "files": len(meta["files"]),
                "ledger lines": meta.get("ledger"),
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
