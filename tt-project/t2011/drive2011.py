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

Per pass the driver records a table of 6 forwards by n blocks from what the attention modules ran ('S' sparse, 'D'
dense, '.' not called), the sigmas, the times of the stages and forwards, and on the first pass of M234 and N the block
masks of a few layers. Each arm's first pass is dropped for seconds; the kept clip of a seed is the pass after it.
"""
import functools
import hashlib
import json
import os
import re
import signal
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
}
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS", "H3_SOL_SPARSE_STEPS",
            "H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB", "H3_SOL_POOLED", "H3_SOL_SINKS",
            "H3_SOL_PRESET")
MASK_ARMS = ("M234", "N")
MASK_CAP_S, MASK_HARD_S = 40.0, 70.0
CELLS = [(c.split(":")[0], [int(s) for s in c.split(":")[1].split(",")]) for c in os.environ["T2011_CELLS"].split()]
assert all(a in ARMS for a, _ in CELLS), CELLS
LINES = ("packed sequence", "condition rows", "attention:", "denoise breakdown", "sampler:", "adaLN", "program cache",
         "device (dispatch)", "blend")
CUR = {"edges": False, "fwd": None, "block": None, "calls": {}, "sparse": set(), "idx": {}, "n": None, "tdense": {},
       "mask": None, "notes": []}


def _edge_blocks(n):
    return (0, 1, n - 2, n - 1)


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
        for i in _edge_blocks(n):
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
        CUR["sparse"].add((CUR["fwd"], i))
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
    if f is None or b is None or not _want(m, f, b):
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
        row = dict(r, density_real=round(float(total / max(1.0, heads * qv.sum() * kv.sum())), 5))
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
        rows.append("".join("S" if (f, i) in CUR["sparse"] else ("D" if CUR["calls"].get((f, i)) else ".")
                            for i in range(n)))
    return rows


def _expected(arm, n):
    _, edges, sparse = ARMS[arm]
    keep = set(_edge_blocks(n)) if edges else set()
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
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:20]
    except Exception as exc:  # noqa: BLE001
        return f"error {type(exc).__name__}"


def _psnr(a, b):
    se = 0.0
    for i in range(0, a.shape[0], 16):
        x = a[i:i + 16].astype(np.int16) - b[i:i + 16].astype(np.int16)
        se += float((x.astype(np.int32) ** 2).sum())
    mse = se / a.size
    return 99.0 if mse == 0 else round(float(10 * np.log10(255.0 ** 2 / mse)), 2)


def _set_env(arm):
    for k in SOL_KEYS:
        os.environ.pop(k, None)
    os.environ.update(ARMS[arm][0])
    CUR["edges"] = ARMS[arm][1]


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
    d._append("setup.jsonl", setup)
    logger.info(f"T2011 loaded: {json.dumps(setup, default=str)[:1500]}")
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
    # a job with no dense cell of its own times one dense pass, so every job has both sides of its seconds
    state = {"clips": 0, "wall": None, "dref": any(a == "D" for a, _ in cells)}

    def one(arm, seed, kind, masks):
        """One request. Returns (row, frames, result) or None when the job must stop or the arm failed."""
        root = base / arm
        need = (150.0 if not state["clips"] else 60.0) + (MASK_HARD_S if masks else 0.0) if kind == "first" else (
            (state["wall"] or 20.0) * 1.3 + 30.0)
        left = d.DEADLINE - time.time() if d.DEADLINE else None
        if d._stop_asked() or (left is not None and left < need):
            why = "stop asked" if d._stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T2011 stops before arm {arm} seed {seed} ({kind}): {why}")
            (base / "stopped").write_text(f"before arm {arm} seed {seed} ({kind}): {why}\n")
            return "stop"
        _set_env(arm)
        CUR.update(fwd=None, block=None, calls={}, sparse=set(), tdense={},
                   mask={"thr": [], "hit": set(), "rows": [], "maps": [], "calls": [], "errors": [], "spent": 0.0,
                         "last": None, "skipped": 0, "geo": None} if masks else None)
        st.clear()
        st.update(steps=[], sections=[], t1=time.time())
        del d.KEPT[:]
        d.NOISE.clear()
        d.NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=d.FORWARDS + 1, num_frames=d.FRAMES, height=d.H,
                  width=d.W)
        load, clk = d._load1(), _aiclk()
        st["t1"] = t1 = time.time()
        try:
            result = pipeline(prompt, **call, **kw)
        except d.Stop:
            (base / "stopped").write_text(f"in arm {arm} seed {seed} ({kind}) after {len(st['steps'])} forwards\n")
            return "stop"
        except Exception as exc:  # noqa: BLE001 (a failed render is kept as its error row)
            d._fail(f"pipeline call, arm {arm} seed {seed} ({kind}); table {_table()}", exc)
            return None
        wall = time.time() - t1
        m, CUR["mask"] = CUR["mask"], None
        state["clips"] += 1
        if kind != "first":
            state["wall"] = wall
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = getattr(pipeline, "last_seq_len", None)
        table = _table()
        attn = [ln for ln in d.KEPT if "attention:" in ln]
        row = {"kind": kind, "stage": STAGE, "arm": arm, "seed": seed, "env": dict(ARMS[arm][0]), "edges": ARMS[arm][1],
               "edge_blocks": list(_edge_blocks(CUR["n"])) if ARMS[arm][1] and CUR["n"] else [],
               "wall_s": round(wall, 3), "steps": st["steps"], "sections": st["sections"], "table": table,
               "table_ok": table == _expected(arm, CUR["n"] or 0), "n_blocks": CUR["n"],
               "tdense": [CUR["tdense"].get(f) for f in range(d.FORWARDS)], "trace_denoise": traced,
               "sol_schedule": str(getattr(pipeline, "_sol_schedule", None))[:240], "sol_preset": preset,
               "attention": attn[-2:], "lines": [ln for ln in d.KEPT if "attention:" not in ln][:24],
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "noise": dict(d.NOISE),
               "misses": str(getattr(pipeline, "last_program_cache_misses", None))[:60],
               "load1": [load, d._load1()], "aiclk": [clk, _aiclk()], "shape": list(frames.shape),
               "frames_sha": hashlib.sha256(frames.tobytes()).hexdigest()[:20], "audio_sha": _audio_sha(result),
               "instrumented": bool(masks)}
        if m is not None:
            sink = None
            for ln in attn:
                g = re.search(r"sink (\d+)", ln)
                sink = int(g.group(1)) if g else sink
            try:
                rows = _shares(m, sink) if m["maps"] else []
                if m["maps"]:
                    np.savez_compressed(root / "masks.npz", maps=np.stack(m["maps"]), geo=np.array(m["geo"]),
                                        fwd=np.array([r["fwd"] for r in m["rows"]]),
                                        block=np.array([r["block"] for r in m["rows"]]), sink=np.array(sink or -1))
            except Exception as exc:  # noqa: BLE001
                rows = m["rows"]
                m["errors"].append(f"summary: {type(exc).__name__}: {str(exc)[:200]}")
            row["masks"] = {"rows": rows, "read_s": round(m["spent"], 1), "skipped": m["skipped"], "errors": m["errors"],
                            "geo": m["geo"], "route_calls": len(m["calls"]),
                            "route_blocks": sorted({c[1] for c in m["calls"] if c[1] is not None})[:60]}
        return row, frames, result

    for arm, todo in cells:
        root = d.ROOT = base / arm
        root.mkdir(parents=True, exist_ok=True)
        if ARMS[arm][1] and traced:
            d._append("results.jsonl", {"kind": "prerequisite missing", "arm": arm,
                                        "why": "the denoise is traced: a per-block dense override is not valid"})
            (root / "failed").write_text("prerequisite missing: traced denoise\n")
            continue
        masks = arm in MASK_ARMS and not (root / "masks.npz").exists()
        got = one(arm, todo[0], "first", masks)
        if got == "stop":
            d.ROOT = base
            return
        if got is None:
            continue
        row0, frames0, _ = got
        y0 = frames0[:, :d.H].copy()
        del frames0
        d._append("results.jsonl", row0)
        logger.info(f"T2011 ROW {json.dumps(row0, default=str)[:1800]}")
        if arm != "D" and not any("S" in r for r in row0["table"]):
            (root / "failed").write_text("prerequisite missing: the request ran no sparse attention\n")
            logger.info(f"T2011 arm {arm}: no sparse dispatch, arm dropped; table {row0['table']}")
            continue
        if not state["dref"]:
            state["dref"] = True
            d.ROOT = base / "dref"
            d.ROOT.mkdir(parents=True, exist_ok=True)
            got = one("D", 42, "dref", False)
            if got == "stop":
                d.ROOT = base
                return
            if got is not None:
                d._append("results.jsonl", got[0])
                logger.info(f"T2011 ROW {json.dumps(got[0], default=str)[:1200]}")
                del got
            d.ROOT = root
        bad = False
        for j, seed in enumerate(todo):
            got = one(arm, seed, "clip", False)
            if got == "stop":
                d.ROOT = base
                return
            if got is None:
                bad = True
                break
            row, frames, result = got
            assert frames.dtype == np.uint8 and frames.shape[1:] == (d.H * 3 // 2, d.W), (frames.dtype, frames.shape)
            assert d.NOISE.get("video"), "the noise hook saw no draw"
            out = root / f"s{seed}"
            out.mkdir(parents=True, exist_ok=True)
            row["y"] = [round(float(v), 3) for v in frames[:, :d.H].mean(axis=(1, 2), dtype=np.float64)]
            if j == 0:  # the dropped first pass of the arm ran the same request: its distance is the repeat figure
                row["first_pass"] = {"same_bytes": row["frames_sha"] == row0["frames_sha"],
                                     "psnr_y": _psnr(frames[:, :d.H], y0), "instrumented": row0["instrumented"],
                                     "audio_same": row["audio_sha"] == row0["audio_sha"]}
            frames.tofile(out / "frames.yuv")  # stays on the box
            try:
                row["sound"] = d._sound(result, out)
            except Exception as exc:  # noqa: BLE001 (the picture rows stand without the sound file)
                row["sound"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            d._append("results.jsonl", row)
            (out / "done").write_text("ok\n")
            logger.info(f"T2011 ROW {json.dumps({k: v for k, v in row.items() if k != 'y'}, default=str)[:1800]}")
            del frames, result
        del y0
        if not bad and len(todo) == 1:  # a second timed pass of the same request, for the seconds
            got = one(arm, todo[0], "repeat", False)
            if got == "stop":
                d.ROOT = base
                return
            if got is not None:
                d._append("results.jsonl", got[0])
                logger.info(f"T2011 ROW {json.dumps(got[0], default=str)[:1200]}")
                del got
    d.ROOT = base
    done_file.write_text("all cells\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t2011(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    _run(mesh_device)
