"""Task 2011: the Flash voice clip (task 1808's arm a2: a voice and one plain picture reference, 6 forwards) from the
same start noise under Sol-Attn schedules, for ltx-rt-mac's attention audit (note 301cc257529f9b3f).

Arms (T2011_CELLS, e.g. "D:42,51,52 M234:42 N:42 NE:42"):
  D     every forward dense (H3_SOL_ATTN=0: what the tree runs for Flash today, so arm C of the note is D)
  M234  sparse on forwards 2-4 of 6, every layer
  N     sparse on forwards 3-6, blocks 0, 1, n-2, n-1 dense
  NE    sparse on forwards 3-4, the same blocks dense
The sparse arms share tau 1.25, the tree's 64-token blocks, pooled term and sinks. The Sol keys are set in the
environment before each request (the pipeline reads them per request). The dense edge blocks of N and NE are kept by a
wrapper of the pipeline's _before_step, the one source of that override: it is valid only on an untraced denoise.

One full render per cell (arm, seed), and no other pipeline call: no warm-up pass, no dense reference pass, no repeat
for seconds (ltx-rt-mac's correction a2bee89b2f220e1c). renders.jsonl in the out folder counts every full render (one
that returned or raised); a render is refused at 5 in the pilot stage and at 11 in all. A render stopped by the job's
limit is a 'partial' row and is not counted.

Per render the driver records a table of 6 forwards by n blocks from what the attention modules ran ('S' sparse, 'D'
dense, 'm' both, '.' not called), the calls per block, the sigmas and the times of the stages and forwards. A render is
accepted only when the whole table equals the arm's expected one on 49 blocks, the noise is the hooked draw and, where
a dense row of the seed exists, the same as its noise: else the arm is 'prerequisite missing', its frames stay, and
the job stops (no further render until someone has looked). The masks of a few layers are read inside the one render
of M234 and N on seed 42, on every sparse forward but the last, which stays a clean one; the row marks the forwards
with reads, the first call of the process and the first sparse call of the process (cold parts).
"""
import functools
import hashlib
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
import torch

sys.path.insert(0, os.environ["T2011_DIR"])
import drive1808 as d  # noqa: E402  (installs the same-noise hook; arm a2)

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as am  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sp  # noqa: E402

d._sha = lambda t: hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()  # whole noise hashes
logger = d.logger
pf = d.pf
STAGE = os.environ["T2011_STAGE"]
SPARSE = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.25", "H3_SOL_DENSE_STEPS": "1", "H3_SOL_DENSE_LAYERS": "0"}
# arm -> (Sol keys of the request, dense edge blocks kept, forwards (from 0) the arm runs sparse)
ARMS = {
    "D": ({"H3_SOL_ATTN": "0"}, False, ()),
    "M234": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "2-4"}, False, (1, 2, 3)),
    "N": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "3-6"}, True, (2, 3, 4, 5)),
    "NE": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "3-4"}, True, (2, 3)),
    "NE4": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "3-6"}, True, (2, 3, 4, 5)),
    # K: N-E4's table through the tree's key H3_SOL_DENSE_BLOCKS, with no driver override (drive2029k.py only)
    "K": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "3-6", "H3_SOL_DENSE_BLOCKS": "0,1,2,3,45,46,47,48"}, False,
          (2, 3, 4, 5)),
}
EDGE_WIDTH = {"NE4": 4}  # dense blocks kept at each end of the stack; an arm not named here keeps 2
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS", "H3_SOL_SPARSE_STEPS",
            "H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB", "H3_SOL_POOLED", "H3_SOL_SINKS",
            "H3_SOL_PRESET", "H3_SOL_DENSE_BLOCKS")
MASK_ARMS = ("M234", "N")
MASK_CAP_S, MASK_HARD_S = 40.0, 70.0
PILOT_CAP, TOTAL_CAP, N_BLOCKS = 5, 11, 49
CELLS = [(c.split(":")[0], [int(s) for s in c.split(":")[1].split(",")]) for c in os.environ["T2011_CELLS"].split()]
assert all(a in ARMS for a, _ in CELLS), CELLS
ENV_KEYS = ("TT_METAL_HOME", "LD_LIBRARY_PATH", "PYTHONPATH", "TT_DIT_CACHE_DIR", "MINIMAX_H3_MODEL_PATH",
            "MINIMAX_H3_FLASH_PATH", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM",
            "MINIMAX_H3_LOWRES_STEPS", "TT_METAL_OPERATION_TIMEOUT_SECONDS", "HF_HUB_OFFLINE", "T1808_ARMS", "T1808_TASK",
            "T1808_FLASH", "T1808_IN_VOICE", "T1808_IN_PICS", "T1808_BUILD", "T1808_SHA", "T1808_ROOT", "T1808_DEADLINE",
            "T2011_CELLS", "T2011_STAGE", "T2011_LOAD_SOL", "MINIMAX_H3_FLASH_VOICE_OWN_LENGTH",
            "MINIMAX_H3_FLASH_AUDIO_LIMIT")
LINES = ("packed sequence", "condition rows", "attention:", "denoise breakdown", "sampler:", "adaLN", "program cache",
         "device (dispatch)", "blend")
CUR = {"edges": False, "arm": None, "fwd": None, "block": None, "calls": {}, "sparse": {}, "idx": {}, "n": None, "tdense": {},
       "mask": None, "notes": []}


def _edge_blocks(n, arm=None):
    w = EDGE_WIDTH.get(arm, 2)
    return tuple(range(w)) + tuple(range(n - w, n))


_before = pf.MiniMaxH3FlashPipeline._before_step


@functools.wraps(_before)
def _before_step(self, transformer, step):
    _before(self, transformer, step)
    blocks = transformer.transformer_blocks
    n = len(blocks)
    if CUR["n"] != n or not CUR["idx"]:
        CUR["idx"] = {id(b.attn): i for i, b in enumerate(blocks)}
        CUR["n"] = n
    CUR["fwd"] = int(step)
    CUR["tdense"][int(step)] = bool(getattr(transformer, "_sol_dense_step", True))
    if CUR["edges"] and not getattr(transformer, "_sol_dense_step", True):
        for i in _edge_blocks(n, CUR["arm"]):
            blocks[i].attn._sol["dense_step"] = True


pf.MiniMaxH3FlashPipeline._before_step = _before_step
_attn_forward = am.MiniMaxH3Attention.forward
_attn_sol = am.MiniMaxH3Attention._sol_attention


@functools.wraps(_attn_forward)
def _forward(self, *a, **k):
    i = CUR["idx"].get(id(self))
    if i is not None and CUR["fwd"] is not None:
        key = (CUR["fwd"], i)
        CUR["calls"][key] = CUR["calls"].get(key, 0) + 1
        CUR["block"] = i
    return _attn_forward(self, *a, **k)


@functools.wraps(_attn_sol)
def _sol_attention(self, *a, **k):
    i = CUR["idx"].get(id(self))
    if i is not None and CUR["fwd"] is not None:
        key = (CUR["fwd"], i)
        CUR["sparse"][key] = CUR["sparse"].get(key, 0) + 1
        CUR["block"] = i
    return _attn_sol(self, *a, **k)


am.MiniMaxH3Attention.forward = _forward
am.MiniMaxH3Attention._sol_attention = _sol_attention
_route = sp.SolPrepass._run_route


def _want(m, f, b):
    if not m["thr"]:
        n = CUR["n"]
        m["thr"] = sorted({0, 2, n // 2, n - 3, n - 1})
    th = [t for t in m["thr"] if t <= b and (f, t) not in m["hit"]]
    if not th:
        return False
    m["hit"].update((f, t) for t in th)
    first = not any(r["fwd"] == f for r in m["rows"])
    if m["spent"] + (m["last"] or 3.0) > (MASK_HARD_S if first else MASK_CAP_S):
        m["skipped"] += 1
        return False
    return True


def _read_mask(pre, mask, m):
    f, b = CUR["fwd"], CUR["block"]
    m["calls"].append([f, b])
    if f is None or b is None or f == m["clean"] or not _want(m, f, b):
        return
    t = time.time()
    geo = pre.geo
    shape = tuple(pre.mesh_device.shape)
    # the tree's own read (sol_prepass.py, the report_density branch of forward)
    host = ttnn.to_torch(mask, mesh_composer=ttnn.ConcatMesh2dToTensor(
        pre.mesh_device, dims=[0, 1] if pre.sp_axis == 0 else [1, 0], mesh_shape=shape))
    sub = host[:, : host.shape[1] // shape[1 - pre.sp_axis], : geo.nb]
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(geo.shards)])
    sel = sub[..., cols]
    heads = int(sel.shape[1])
    summed = (sel != 0).to(torch.int32).sum(1)  # [shards, nb, shards * nb]: heads that keep the pair of blocks
    m["geo"] = [int(geo.rows), int(geo.block), int(geo.nb), int(geo.nb_pad), int(geo.shards), int(geo.logical_n), heads]
    m["maps"].append(summed.to(torch.uint8 if heads <= 255 else torch.int16).numpy())
    dt = time.time() - t
    m["rows"].append({"fwd": f, "block": b, "density_tree": round(float(summed.sum()) / (heads * summed.numel()), 5),
                      "host_shape": list(host.shape), "s": round(dt, 2)})
    m["spent"] += dt
    m["last"] = dt


@functools.wraps(_route)
def _run_route(self, *a, **k):
    out = _route(self, *a, **k)
    m = CUR["mask"]
    if m is not None:
        try:
            _read_mask(self, out[0] if isinstance(out, (tuple, list)) else out, m)
        except Exception as exc:  # noqa: BLE001 (a failed read must not change the render)
            m["errors"].append(f"{type(exc).__name__}: {str(exc)[:200]}")
            if len(m["errors"]) >= 3:
                CUR["mask"] = None
    return out


sp.SolPrepass._run_route = _run_route


def _shares(m, sink):
    """Per read: density over real blocks, the share of kept pairs in sink columns and in prefix rows, and the density
    of the video-to-video part (query and key blocks both past the sink prefix)."""
    rows, block, nb, _nb_pad, shards, logical, heads = m["geo"]
    tok = (np.arange(shards)[:, None] * rows + np.arange(nb)[None, :] * block).astype(np.int64)  # first token of a block
    qv = tok < logical
    kv = tok.reshape(-1) < logical
    out = []
    for r, mp in zip(m["rows"], m["maps"]):
        kept = mp.astype(np.float64) * qv[:, :, None] * kv[None, None, :]
        total = kept.sum()
        row = dict(r, density_real=round(float(total / max(1.0, heads * qv.sum() * kv.sum())), 5),
                   share_padding=round(float(1.0 - total / max(1.0, float(mp.sum(dtype=np.float64)))), 5),
                   real_blocks=[int(qv.sum()), int(qv.size)])
        if sink is not None:
            qs, ks = (tok < sink) & qv, (tok.reshape(-1) < sink) & kv
            qr, kr = qv & ~qs, kv & ~ks
            vv = (kept * qr[:, :, None] * kr[None, None, :]).sum()
            row.update(sink=int(sink), sink_blocks=int(ks.sum()),
                       share_sink_cols=round(float((kept * qr[:, :, None] * ks[None, None, :]).sum() / max(total, 1.0)), 5),
                       share_prefix_rows=round(float((kept * qs[:, :, None]).sum() / max(total, 1.0)), 5),
                       share_v2v=round(float(vv / max(total, 1.0)), 5),
                       density_v2v=round(float(vv / max(1.0, heads * qr.sum() * kr.sum())), 5))
        out.append(row)
    return out


def _table():
    n = CUR["n"] or 0
    rows = []
    for f in range(d.FORWARDS):
        rows.append("".join(_cell(CUR["calls"].get((f, i), 0), CUR["sparse"].get((f, i), 0)) for i in range(n)))
    return rows


def _cell(calls, sparse):
    return "." if not calls else "D" if not sparse else "S" if sparse == calls else "m"


def _calls():
    """Per forward: [blocks called, fewest calls of a block, most calls of a block, sparse calls]."""
    n = CUR["n"] or 0
    out = []
    for f in range(d.FORWARDS):
        c = [CUR["calls"].get((f, i), 0) for i in range(n)]
        out.append([sum(v > 0 for v in c), min(c) if c else 0, max(c) if c else 0,
                    sum(CUR["sparse"].get((f, i), 0) for i in range(n))])
    return out


def _reject(arm, row, dense_noise):
    """Why the render is not this arm's clip, or None. The whole dispatch table must be the expected one."""
    n = row["n_blocks"]
    if n != N_BLOCKS:
        return f"{n} blocks, not {N_BLOCKS}: the protected blocks were given for {N_BLOCKS}"
    want = _expected(arm, n)
    if row["table"] != want:
        bad = [f"forward {f + 1}: " + ("no attention call" if set(got) == {"."} else
               f"{sum(a != b for a, b in zip(got, exp))} of {n} blocks differ (ran {got.count('S')} sparse, "
               f"{got.count('D')} dense, {got.count('.')} not called, {got.count('m')} mixed; expected "
               f"{exp.count('S')} sparse)") for f, (got, exp) in enumerate(zip(row["table"], want)) if got != exp]
        return "dispatch table differs from the arm's: " + "; ".join(bad)
    noise = row["noise"]
    if not noise.get("video") or not noise.get("hooked"):
        return f"the same-noise rule did not draw this request: {noise}"
    if dense_noise is not None:
        diff = [k for k in ("video", "audio", "sheet", "cond_anchor") if noise.get(k) != dense_noise.get(k)]
        if diff:
            return f"noise differs from the dense render of the seed in {diff}"
    if row["shape"][1:] != [d.H * 3 // 2, d.W]:
        return f"frames are {row['dtype']} {row['shape']}"
    return None


def _renders(base):
    """(full renders of the pilot stage, full renders in all) from the count file."""
    p = base / "renders.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []
    full = [r for r in rows if r.get("full")]
    return sum(r.get("stage") == "pilot" for r in full), len(full)


def _counted(base, row):
    with open(base / "renders.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _dense_noise(base, seed):
    p = base / "D" / "results.jsonl"
    if not p.exists():
        return None
    for ln in p.read_text().splitlines():
        r = json.loads(ln) if ln.strip() else {}
        if r.get("kind") == "clip" and r.get("seed") == seed and r.get("accepted"):
            return r["noise"]
    return None


def _bindings():
    """What the process runs: the files' hashes, the command, the tree's state, the libraries it mapped."""
    here = Path(os.environ["T2011_DIR"])
    out = {"argv": sys.argv, "python": sys.executable, "cwd": os.getcwd(), "ttnn": getattr(ttnn, "__file__", None),
           "files": {}, "env": {k: os.environ.get(k) for k in ENV_KEYS}}
    for f in (Path(__file__), here / "drive1808.py", here / "job2011.sh", here / "env2011.yaml", here / "blx04-submit.sh"):
        out["files"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    tree = Path(am.__file__).resolve().parent
    for name, cmd in (("head", ["rev-parse", "HEAD"]), ("status", ["status", "--porcelain", "--untracked-files=no"]),
                      ("diff", ["diff", "HEAD"])):
        try:
            r = subprocess.run(["git", "-C", str(tree), *cmd], capture_output=True, timeout=30)
            text = r.stdout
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


def _expected(arm, n):
    _, edges, sparse = ARMS[arm]
    named = {int(i) for i in ARMS[arm][0].get("H3_SOL_DENSE_BLOCKS", "").split(",") if i}
    keep = set(_edge_blocks(n, arm)) if edges else named
    return ["".join("S" if f in sparse and i not in keep else "D" for i in range(n)) for f in range(d.FORWARDS)]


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


def _set_env(arm):
    for k in SOL_KEYS:
        os.environ.pop(k, None)
    os.environ.update(ARMS[arm][0])
    CUR["edges"] = ARMS[arm][1]
    CUR["arm"] = arm


def _run(mesh_device):
    base = d.BASE
    base.mkdir(parents=True, exist_ok=True)
    (base / "stopped").unlink(missing_ok=True)
    done_file = base / f"done-{STAGE}"
    cells = []
    for arm, seeds in CELLS:
        if (base / arm / "failed").exists():
            continue
        todo = [s for s in seeds if not (base / arm / f"s{s}" / "done").exists()]
        if todo:
            cells.append((arm, todo))
    if not cells:
        done_file.write_text("all cells\n")
        return
    logger.add(lambda m: d.KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: any(s in r["message"] for s in LINES), format="{message}")
    d.ROOT = base
    _set_env("D")  # the load sees a dense pipeline; each request sets its own keys
    if os.environ.get("T2011_LOAD_SOL") == "1":  # fallback: load with Sol-Attn on, should a request not switch it on
        os.environ.update(SPARSE)
    clk0 = _aiclk()
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=d.weights_dir("text_encoder", "vae", "audio_vae"), task=d.TASK,
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=d.FLASH)
    except d.LeafStop as exc:
        logger.info(f"T2011 stops in the leaf writer after {time.time() - t0:.0f} s: {exc} | {json.dumps(d.LEAF)}")
        (base / "stopped").write_text(f"in the leaf writer: {exc}\n")
        return
    except Exception as exc:  # noqa: BLE001 (the row of a load that raises is its error)
        d._fail("create_pipeline", exc)
        return
    ladder = d._serve_ladder(pipeline)
    try:
        preset = pipeline._sol_preset()
    except Exception as exc:  # noqa: BLE001
        preset = f"error {type(exc).__name__}"
    traced = bool(getattr(pipeline, "trace_denoise", False))
    setup = {"kind": "load", "stage": STAGE, "cells": cells, "task": str(getattr(pipeline, "task", "?")),
             "pipeline": type(pipeline).__name__, "mro": [c.__name__ for c in type(pipeline).__mro__[:3]],
             "sol_preset": preset, "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "resolved": {k: str(getattr(pipeline, k, None))[:80] for k in
                          ("trace_audio", "trace_denoise", "bucket_denoise", "dynamic_length", "dit_fsdp", "sol_attn",
                           "lowres_steps", "_all_dense")},
             "load_s": round(time.time() - t0, 1), "leaf": dict(d.LEAF), "ladder": ladder, "forwards": d.FORWARDS,
             "tree": os.environ.get("T1808_SHA"), "build": os.environ.get("T1808_BUILD"), "aiclk": clk0,
             "load1": d._load1(), "lines": d.KEPT[:8]}
    blocks = getattr(getattr(pipeline, "_transformer", None), "transformer_blocks", None)
    setup["n_blocks_at_load"] = len(blocks) if blocks is not None else None
    d._append("setup.jsonl", setup)
    logger.info(f"T2011 loaded: {json.dumps(setup, default=str)[:1500]}")
    if blocks is not None and len(blocks) != N_BLOCKS:  # known before any render: none is spent on it
        why = f"prerequisite missing: the loaded transformer has {len(blocks)} blocks, not {N_BLOCKS}"
        d._append("setup.jsonl", {"kind": "prerequisite missing", "stage": STAGE, "why": why})
        (base / "failed").write_text(why + "\n")
        logger.info(f"T2011 {why}; no render")
        return
    st = {}

    def on_event(ev):
        name = type(ev).__name__
        now = round(time.time() - st["t1"], 3)
        if name == "DenoiseStep":
            st["steps"].append([getattr(ev, "step", None), _num(getattr(ev, "sigma", None)), now])
            if d._stop_asked():
                raise d.Stop()
        elif name in ("SectionStart", "SectionEnd"):
            st["sections"].append([name[7:].lower(), str(getattr(ev, "name", "?")), now])

    prompt, call, names, pfile = d._inputs("a2")
    d._append("setup.jsonl", {"kind": "inputs", "refs": names, "prompt_sha": hashlib.sha256(Path(pfile).read_bytes()).hexdigest()})
    try:
        d._append("setup.jsonl", {"kind": "bindings", "stage": STAGE, **_bindings()})
    except Exception as exc:  # noqa: BLE001 (a missing binding is reported as missing, never a reason to render again)
        d._append("setup.jsonl", {"kind": "bindings", "stage": STAGE, "missing": f"{type(exc).__name__}: {str(exc)[:300]}"})
    state = {"calls": 0, "wall": None, "sparse": False}

    def halt(arm, seed, why):
        """A render that is not its arm's clip stops the job: no further render before someone has looked."""
        (base / arm / "failed").write_text(why + "\n")
        (base / "failed").write_text(f"arm {arm} seed {seed}: {why}\n")
        logger.info(f"T2011 arm {arm} seed {seed}: {why}; the job stops here")

    def one(arm, seed, masks):
        """One full render. Returns (row, frames, result), "stop", "cap", or None when the call raised."""
        root = base / arm
        need = (90.0 if not state["calls"] else (state["wall"] or 20.0) * 1.3 + 30.0) + (MASK_HARD_S if masks else 0.0)
        need += 0.0 if state["sparse"] or not ARMS[arm][2] else 40.0  # the first sparse forwards of a process
        left = d.DEADLINE - time.time() if d.DEADLINE else None
        if d._stop_asked() or (left is not None and left < need):
            why = "stop asked" if d._stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T2011 stops before arm {arm} seed {seed}: {why}")
            (base / "stopped").write_text(f"before arm {arm} seed {seed}: {why}\n")
            return "stop"
        pilot, total = _renders(base)
        if total >= TOTAL_CAP or (STAGE == "pilot" and pilot >= PILOT_CAP):
            logger.info(f"T2011 render cap: {pilot} pilot and {total} full renders counted; arm {arm} seed {seed} not run")
            return "cap"
        _set_env(arm)
        CUR.update(fwd=None, block=None, calls={}, sparse={}, tdense={},
                   mask={"thr": [], "hit": set(), "rows": [], "maps": [], "calls": [], "errors": [], "spent": 0.0,
                         "last": None, "skipped": 0, "geo": None, "clean": max(ARMS[arm][2])} if masks else None)
        st.clear()
        st.update(steps=[], sections=[], t1=time.time())
        del d.KEPT[:]
        d.NOISE.clear()
        d.NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=d.FORWARDS + 1, num_frames=d.FRAMES, height=d.H,
                  width=d.W)
        load, clk = d._load1(), _aiclk()
        count = {"stage": STAGE, "arm": arm, "seed": seed, "proc_call": state["calls"], "pid": os.getpid(),
                 "t": round(time.time(), 1)}
        st["t1"] = t1 = time.time()
        try:
            result = pipeline(prompt, **call, **kw)
        except d.Stop:
            (base / "stopped").write_text(f"in arm {arm} seed {seed} after {len(st['steps'])} forwards\n")
            _counted(base, dict(count, full=False, outcome=f"partial: stopped after {len(st['steps'])} forwards",
                                wall_s=round(time.time() - t1, 2)))
            state["calls"] += 1
            return "stop"
        except Exception as exc:  # noqa: BLE001 (a failed render is kept as its error row, and counted)
            _counted(base, dict(count, full=True, outcome=f"raised {type(exc).__name__}", wall_s=round(time.time() - t1, 2)))
            state["calls"] += 1
            d._fail(f"pipeline call, arm {arm} seed {seed}; table {_table()}", exc)
            return None
        wall = time.time() - t1
        _counted(base, dict(count, full=True, outcome="returned", wall_s=round(wall, 2)))
        m, CUR["mask"] = CUR["mask"], None
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = getattr(pipeline, "last_seq_len", None)
        table = _table()
        attn = [ln for ln in d.KEPT if "attention:" in ln]
        ran_sparse = sorted({f for f, _ in CUR["sparse"]})
        read_by = {}
        for r in (m["rows"] if m is not None else []):
            read_by[r["fwd"]] = round(read_by.get(r["fwd"], 0.0) + r["s"], 2)
        row = {"kind": "clip", "stage": STAGE, "arm": arm, "seed": seed, "env": dict(ARMS[arm][0]), "edges": ARMS[arm][1],
               "edge_blocks": list(_edge_blocks(CUR["n"], arm)) if ARMS[arm][1] and CUR["n"] else [],
               "wall_s": round(wall, 3), "steps": st["steps"], "sections": st["sections"], "table": table,
               "calls": _calls(), "n_blocks": CUR["n"],
               "tdense": [CUR["tdense"].get(f) for f in range(d.FORWARDS)], "trace_denoise": traced,
               "sol_schedule": str(getattr(pipeline, "_sol_schedule", None))[:240], "sol_preset": preset,
               "attention": attn[-2:], "lines": [ln for ln in d.KEPT if "attention:" not in ln][:24],
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "noise": dict(d.NOISE),
               "misses": str(getattr(pipeline, "last_program_cache_misses", None))[:60],
               "load1": [load, d._load1()], "aiclk": [clk, _aiclk()], "shape": list(frames.shape), "dtype": str(frames.dtype),
               "frames_sha": hashlib.sha256(frames.tobytes()).hexdigest(), "audio_sha": _audio_sha(result),
               # the parts of the seconds that are not a steady forward: the first call of the process (every stage and
               # forward 1 cold), the first sparse forward of the process, and the forwards with a mask read (seconds each)
               "cold": {"proc_call": state["calls"], "first_call_of_process": not state["calls"],
                        "first_sparse_forward_of_process": None if state["sparse"] or not ran_sparse else ran_sparse[0]},
               "instrumented": bool(masks), "mask_read_s_by_forward": read_by,
               "clean_sparse_forward": max(ARMS[arm][2]) if masks else None, "pid": os.getpid()}
        state["calls"] += 1
        state["sparse"] = state["sparse"] or bool(ran_sparse)
        clean = wall - sum(read_by.values())
        if not row["cold"]["first_call_of_process"]:
            state["wall"] = clean if state["wall"] is None else min(state["wall"], clean)
        if m is not None:
            sink = None
            for ln in attn:
                g = re.search(r"sink (\d+)", ln)
                sink = int(g.group(1)) if g else sink
            try:
                rows = _shares(m, sink) if m["maps"] else []
                if m["maps"]:
                    np.savez_compressed(root / f"masks-s{seed}.npz", maps=np.stack(m["maps"]), geo=np.array(m["geo"]),
                                        fwd=np.array([r["fwd"] for r in m["rows"]]),
                                        block=np.array([r["block"] for r in m["rows"]]), sink=np.array(sink or -1))
            except Exception as exc:  # noqa: BLE001
                rows = m["rows"]
                m["errors"].append(f"summary: {type(exc).__name__}: {str(exc)[:200]}")
            row["masks"] = {"rows": rows, "read_s": round(m["spent"], 1), "skipped": m["skipped"], "errors": m["errors"],
                            "geo": m["geo"], "route_calls": len(m["calls"]),
                            "route_blocks": sorted({c[1] for c in m["calls"] if c[1] is not None})[:60]}
        return row, frames, result

    capped = []
    for arm, todo in cells:
        root = d.ROOT = base / arm
        root.mkdir(parents=True, exist_ok=True)
        if ARMS[arm][1] and traced:
            d._append("results.jsonl", {"kind": "prerequisite missing", "arm": arm,
                                        "why": "the denoise is traced: a per-block dense override is not valid"})
            (root / "failed").write_text("prerequisite missing: traced denoise\n")
            continue
        for seed in todo:
            got = one(arm, seed, arm in MASK_ARMS and seed == 42)
            if got == "stop":
                d.ROOT = base
                return
            if got == "cap":
                capped.append(f"{arm}:{seed}")
                continue
            if got is None:  # the call raised: its error row and the arm's `failed` are written
                (base / "failed").write_text(f"arm {arm} seed {seed}: the pipeline call raised (see {root}/error.txt)\n")
                d.ROOT = base
                return
            row, frames, result = got
            out = root / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            if frames.ndim == 3 and frames.shape[1] >= d.H:
                row["y"] = [round(float(v), 3) for v in frames[:, :d.H].mean(axis=(1, 2), dtype=np.float64)]
            frames.tofile(out / "frames.yuv")  # stays on the box; a render that is not accepted keeps its frames too
            try:
                row["sound"] = d._sound(result, out)
            except Exception as exc:  # noqa: BLE001 (the picture rows stand without the sound file)
                row["sound"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            why = _reject(arm, row, None if arm == "D" else _dense_noise(base, seed))
            row["accepted"] = why is None
            row["expected"] = _expected(arm, row["n_blocks"] or 0)
            if arm != "D" and _dense_noise(base, seed) is None:
                row["noise_vs_dense"] = "no accepted dense row of this seed yet: compare when it exists"
            if why is not None:
                row["rejected"] = "prerequisite missing: " + why
            d._append("results.jsonl", row)
            logger.info(f"T2011 ROW {json.dumps({k: v for k, v in row.items() if k != 'y'}, default=str)[:1800]}")
            del frames, result
            if why is not None:
                halt(arm, seed, row["rejected"])
                d.ROOT = base
                return
            (out / "done").write_text("ok\n")
    d.ROOT = base
    done_file.write_text("all cells\n" + (f"not run at the render cap: {' '.join(capped)}\n" if capped else ""))


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t2011(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    _run(mesh_device)
