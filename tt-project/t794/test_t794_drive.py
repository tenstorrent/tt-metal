# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t794 device driver (copied into the run tree for one exabox job, removed after; never on the code branch).

Question: why do two Sol gens of one seed differ at 243 frames, and does the K-gather barrier (a182fbb4a6a5) end it?
10Eros-Max as sulphur serves it (t2va, yuv420, warmup off, 9 steps = 8 forwards, 1344x768), H3_SOL_ATTN=1, one seed,
the gens of T794_PLAN in order (`mode` or `mode@frames`). The plan is one batch cut into 10 min jobs: each job loads
the model once and goes on where the last one stopped ($T794_OUT/progress.json). The modes change only how the
pre-pass is driven:
  sync      device sync before every pre-pass call, K gather without the barrier: the base code with no chip ahead
            of another. Its output is the reference; a job that resumes behind it runs one first.
  plain     K gather without the barrier (the base code, f5a3c0431f34)
  fix       the tree's code (K gather behind the ring barrier)
  kv        barrier on the K and on the V gather
  synchash  sync + crc32 per chip of the pre-pass tensors in forwards 1..T794_HASH_FWDS: the reference hashes
  hash      plain + the same crc32s, compared with the reference as they come; stops hashing 3 calls after the
            first difference
  dense     H3_SOL_ATTN off
Every gen: md5 of video and audio, the `denoise breakdown` line, and (Sol modes) the crc32 of the latent after every
forward, taken outside the timed step. Results: $T794_OUT/result-<job>.json and hashes-<job>.json, rewritten after
every gen.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod
from models.tt_dit.pipelines.events import DenoiseStep
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
OUT = Path(os.environ["T794_OUT"])
FRAMES = int(os.environ["T794_FRAMES"])
STEPS = int(os.environ.get("T794_STEPS", "9"))
SEED = int(os.environ.get("T794_SEED", "0"))
DEADLINE = float(os.environ["T794_DEADLINE"])
PLAN = os.environ.get(
    "T794_PLAN",
    "sync,plain,fix,plain,fix,fix,synchash,hash,sync@158,fix@158,fix@158,plain@158,hash,dense,dense",
).split(",")
HASH_FWDS = int(os.environ.get("T794_HASH_FWDS", "3"))
ADDR_GENS, ADDR_CALLS = 3, 150  # buffer addresses (host metadata) of the first calls of the first gens of a job
HASHED = ("synchash", "hash")
JOB = os.environ.get("SLURM_JOB_ID", str(os.getpid()))

ST = {"mode": "fix", "gen": -1, "counts": Counter(), "call": 0, "fwd": 0, "breakdown": None, "layers": 50,
      "addr": {}, "href": None, "hashes": {}, "latent_err": None, "ref": {}, "dense_ref": {}}
ORIG = {}


def _ring(prepass, t):
    """The device tensors of the SP ring of TP rank 0."""
    devs = ttnn.get_device_tensors(t)
    cols = tuple(prepass.mesh_device.shape)[1]
    return [devs[s * cols] if prepass.sp_axis == 0 else devs[s] for s in range(prepass.geo.shards)]


def _addr(t):
    try:
        return t.buffer_address()
    except Exception:  # per-core allocated: no single address
        return None


def _crc(x):
    t = ttnn.to_torch(x).contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)  # the raw bits, no copy
    elif t.dtype not in (torch.float32, torch.int32, torch.int16, torch.uint8, torch.int64):
        t = t.long()
    return zlib.crc32(t.numpy().reshape(-1).view(np.uint8))


def _hash_call(prepass, out):
    pool = prepass._state["pool_outs"]
    named = {"q_bar": pool[0], "kc_local": pool[1], "vc_local": pool[2], "mask": out["block_mask"],
             "pooled_k": out["pooled_k"], "pooled_v": out["pooled_v"]}
    return {n: [_crc(x) for x in _ring(prepass, t)] for n, t in named.items()}


def _install():
    cls = sol_mod.SolPrepass
    ORIG.update(gather=cls._gather, forward=cls.forward)

    def gather(self, t, *, barrier=False):
        mode = ST["mode"]
        if mode in ("sync", "plain", "synchash", "hash"):
            barrier = False
        elif mode == "kv":
            barrier = True
        ST["counts"]["gather_barrier" if barrier else "gather_plain"] += 1
        r = ORIG["gather"](self, t, barrier=barrier)
        ST.setdefault("addr_row", []).append(_addr(r))
        return r

    def forward(self, q, k, v, *, scale, report_density=False):
        mode, call = ST["mode"], ST["call"]
        ST["call"] += 1
        if mode in ("sync", "synchash"):
            ttnn.synchronize_device(self.mesh_device)
        ST["addr_row"] = []
        out = ORIG["forward"](self, q, k, v, scale=scale, report_density=report_density)
        if ST["gen"] < ADDR_GENS and call < ADDR_CALLS:  # [K gather out, V gather out, mask, pooled K, pooled V]
            ST["addr"].setdefault(f"{ST['gen']}:{mode}", []).append(
                ST["addr_row"] + [_addr(out[n]) for n in ("block_mask", "pooled_k", "pooled_v")]
            )
        if call == 0 and ST["gen"] == 0:
            logger.info(f"t794 pre-pass dtypes q {q.dtype} k {k.dtype} v {v.dtype} pooled {self.pooled_dtype} "
                        f"mask_reuse {self.mask_reuse} geo rows {self.geo.rows} nb_pad {self.geo.nb_pad}")
        if mode in HASHED and ST["fwd"] < HASH_FWDS and ST["hash_stop"] is None:
            try:
                row = _hash_call(self, out)
            except Exception as e:  # a failed readback never fails the gen
                logger.warning(f"t794 hash failed at call {call}: {e!r}")
                ST["hash_stop"] = call
                return out
            rows = ST["hashes"].setdefault(f"{ST['gen']}:{mode}", [])
            rows.append(row)
            ref = ST["href"]
            if mode == "hash" and ref is not None and len(rows) <= len(ref):
                want = ref[len(rows) - 1]
                if ST["first_diff"] is None and row != want:
                    chips = {n: [i for i, (a, b) in enumerate(zip(row[n], want[n])) if a != b]
                             for n in row if row[n] != want[n]}
                    ST["first_diff"] = {"call": call, "forward": call // ST["layers"] + 1,
                                        "layer": call % ST["layers"], "chips_differing": chips}
                    logger.info(f"t794 first difference from the reference: {json.dumps(ST['first_diff'])}")
                if ST["first_diff"] is not None and call >= ST["first_diff"]["call"] + 3:
                    ST["hash_stop"] = call
        return out

    cls._gather, cls.forward = gather, forward
    logger.add(lambda m: ST.update(breakdown=m.record["message"]) if "denoise breakdown" in m.record["message"] else None,
               level="INFO")


def _on_event(pipeline):
    def cb(ev):
        if not isinstance(ev, DenoiseStep):
            return
        ST["fwd"] = ev.step
        if ST["mode"] == "dense" or ST["latent_err"]:
            return
        try:
            prepass = pipeline._transformer.transformer_blocks[0].attn._sol["prepass"]
            prepass = prepass[0] if isinstance(prepass, (list, tuple)) else prepass
            ST["latent"].append([_crc(x) for x in _ring(prepass, pipeline._tt_video.value)])
        except Exception as e:  # a failed readback never fails the gen
            ST["latent_err"] = repr(e)[:500]
            logger.warning(f"t794 latent crc off: {e!r}")

    return cb


def _psnr(a, b):
    if a.shape != b.shape or np.array_equal(a, b):
        return None
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return round(10 * np.log10(255.0**2 / mse), 2)


def _gen(pipeline, mode, frames):
    ST["gen"] += 1
    ST.update(mode=mode, breakdown=None, counts=Counter(), call=0, fwd=0, latent=[], first_diff=None, hash_stop=None)
    if mode == "dense":
        os.environ.pop("H3_SOL_ATTN", None)
    t = time.perf_counter()
    try:
        out = pipeline(PROMPT, seed=SEED, on_event=ST["cb"], num_frames=frames, height=768, width=1344,
                       num_inference_steps=STEPS)
    finally:
        os.environ["H3_SOL_ATTN"] = "1"
    wall = time.perf_counter() - t
    m = re.search(r"first step ([\d.]+)s \| steady ([\d.]+)s over (\d+) steps \((\d+) ms/step\)", ST["breakdown"] or "")
    video = np.ascontiguousarray(out.video)
    audio = out.audio.cpu().numpy() if hasattr(out.audio, "cpu") else np.asarray(out.audio)
    ref = ST["dense_ref" if mode == "dense" else "ref"].setdefault(frames, video)  # Sol: this job's first `sync` gen
    hashed = ST["hashes"].get(f"{ST['gen']}:{mode}", [])
    if mode == "synchash" and ST["href"] is None:
        ST["href"] = hashed
        (OUT / "href.json").write_text(json.dumps(hashed))
    row = {
        "gen": ST["gen"],
        "mode": mode,
        "frames": frames,
        "wall_s": round(wall, 3),
        "first_step_s": float(m.group(1)) if m else None,
        "ms_per_step": int(m.group(4)) if m else None,
        "breakdown": ST["breakdown"],
        "md5_video": hashlib.md5(video).hexdigest(),
        "md5_audio": hashlib.md5(np.ascontiguousarray(audio).tobytes()).hexdigest(),
        "same_as_ref": bool(np.array_equal(video, ref)),
        "psnr_vs_ref_db": _psnr(video, ref),
        "latent_crc_per_forward": [zlib.crc32(json.dumps(c).encode()) for c in ST["latent"]],
        "calls": ST["call"],
        "counts": dict(ST["counts"]),
        "hashed_calls": len(hashed),
        "first_diff_from_ref_hashes": ST["first_diff"],
    }
    logger.info(f"t794 gen {json.dumps(row)}")
    return row


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t794_eros(mesh_device):
    _install()
    os.environ["H3_SOL_ATTN"] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    prog_file = OUT / "progress.json"  # done: plan entries finished; tries: entries a job died in, by name
    prog = json.loads(prog_file.read_text()) if prog_file.exists() else {"done": 0, "tries": {}}
    if (OUT / "href.json").exists():
        ST["href"] = json.loads((OUT / "href.json").read_text())
    t_load = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    ST["layers"] = len(pipeline._transformer.transformer_blocks)
    ST["cb"] = _on_event(pipeline)
    results = {"job": JOB, "frames": FRAMES, "steps": STEPS, "seed": SEED, "prompt": PROMPT, "plan": PLAN,
               "resumed_at": prog["done"], "layers": ST["layers"], "load_s": round(time.perf_counter() - t_load, 1),
               "gens": []}
    longest = {}  # (dense or sol, frames) -> the longest warm gen so far, s

    def flush():
        results.update(latent_err=ST["latent_err"], done=prog["done"])
        (OUT / f"result-{JOB}.json").write_text(json.dumps(results, indent=1))
        (OUT / f"hashes-{JOB}.json").write_text(json.dumps({"hashes": ST["hashes"], "addr": ST["addr"]}))
        tmp = OUT / "progress.tmp"
        tmp.write_text(json.dumps(prog))
        tmp.replace(prog_file)

    def run(mode, frames, index):
        """One gen, or None when it would not fit before the deadline (a job's first gen always runs)."""
        key = ("dense" if mode == "dense" else "sol", frames)
        if results["gens"]:  # a first gen of a kind compiles or loads its kernels; a hashed gen reads back ~70 s
            need = 1.3 * longest[key] + (75 if mode in HASHED else 15) if key in longest else 120
            if time.time() + need > DEADLINE:
                logger.warning(f"t794 stopping before {mode}@{frames}: {DEADLINE - time.time():.0f} s left")
                results["stopped_before"] = f"{mode}@{frames}"
                return None
        row = _gen(pipeline, mode, frames)
        row["plan_index"] = index
        if mode not in HASHED:
            longest[key] = max(longest[key], row["wall_s"]) if key in longest else 20.0
        results["gens"].append(row)
        return row

    flush()
    while prog["done"] < len(PLAN):
        entry = PLAN[prog["done"]]
        mode, _, fr = entry.partition("@")
        frames = int(fr) if fr else FRAMES
        if prog["tries"].get(entry, 0) >= 2:  # two jobs died in this arm: skip it and its repeats
            results.setdefault("skipped", []).append(entry)
            prog["done"] += 1
            flush()
            continue
        if mode not in ("dense", "sync") and frames not in ST["ref"] and run("sync", frames, None) is None:
            break
        flush()
        prog["tries"][entry] = prog["tries"].get(entry, 0) + 1
        flush()
        row = run(mode, frames, prog["done"])
        prog["tries"][entry] -= 1
        if row is None:
            break
        prog["done"] += 1
        flush()
    flush()
    by_mode = {}
    for r in results["gens"]:
        by_mode.setdefault(f"{r['mode']}@{r['frames']}", []).append(r["md5_video"])
    logger.info(f"t794 md5 by mode {json.dumps(by_mode)}")
    logger.info(f"t794 plan {'complete' if prog['done'] >= len(PLAN) else 'open'}: {prog['done']} of {len(PLAN)} done")
