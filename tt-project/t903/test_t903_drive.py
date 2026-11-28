# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t903 device driver (copied into the job's tree snapshot for one device job; never on the code branch).

10Eros-Max as served (t2va, yuv420, 1344x768, warmup off), one model load per process, one clip length per job
(T903_SECONDS). T903_FIRST says how this process's clips read their canvases back: `old` (Tensor.cpu(): new host
memory per read, the base path) or `new` (host tensors kept from read to read, the task's change). Two whole
clips at 4 forwards: the first is the process's first decode, counted per thread (/proc/self/task/*/stat: minor
and major faults, user and system seconds) over the whole decode and inside the calls that start a read; the
second is the timed whole clip, and its latents are kept. Then the kept latents are decoded again in blocks
(T903_PLAN: arm, mode, count; a block's first decode is dropped): mode `time` is untouched, `trace` counts per
thread as above, `sync` sets the VAE's profile flag, so `device` is the chips' time and `readback_join` the host
tail. Every clip and decode is a line of results.jsonl (the VAE's profile, wall time, sha256 of the frames, host
load and memory); `<first>.ok` marks a process that passed, and a rerun skips it. The test fails if any decode's
frames differ from the whole clip's or a decode raised (the other arm's decodes still run).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.policy import get_num_frames
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import yuv_d2h

OUT = Path(os.environ["T903_OUT"])
SECONDS = int(os.environ["T903_SECONDS"])
FIRST = os.environ["T903_FIRST"]
PLAN = [(a, m, int(n)) for a, m, n in (b.split(":") for b in os.environ["T903_PLAN"].split(","))]
FORWARDS = 4
TICK = os.sysconf("SC_CLK_TCK")
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "VAE decode profile", "program cache misses")


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _sha(frames) -> str:
    return hashlib.sha256(np.ascontiguousarray(frames)).hexdigest()


def _profile(vae) -> dict:
    return {k: round(float(v), 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}


def _threads() -> dict:
    """Per thread of this process: (minor faults, major faults, user s, system s)."""
    out = {}
    for tid in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{tid}/stat") as f:
                rest = f.read().rsplit(") ", 1)[1].split()
        except OSError:
            continue  # the thread ended
        out[int(tid)] = (int(rest[7]), int(rest[9]), int(rest[11]) / TICK, int(rest[12]) / TICK)
    return out


def _add(into: dict, a: dict, b: dict):
    for tid, now in b.items():
        was = a.get(tid, (0, 0, 0.0, 0.0))
        acc = into.setdefault(tid, [0, 0, 0.0, 0.0])
        for i in range(4):
            acc[i] += now[i] - was[i]


_COMM = {}


def _group(tid: int, names: dict) -> str:
    name = names.get(tid)
    if name is not None:
        return re.sub(r"[-_]\d+\b", "", name)
    if tid not in _COMM:
        try:
            _COMM[tid] = Path(f"/proc/self/task/{tid}/comm").read_text().strip()
        except OSError:
            _COMM[tid] = "?"
    return f"native:{_COMM[tid]}"  # not a Python thread: ttnn's pools, torch's, the allocator's


def _groups(per_tid: dict) -> dict:
    """{thread group: [minor faults, major faults, user s, system s, threads that did anything, top faults]}."""
    names = {t.native_id: t.name for t in threading.enumerate()}
    out = {}
    for tid, d in per_tid.items():
        if not any(d):
            continue
        g = out.setdefault(_group(tid, names), [0, 0, 0.0, 0.0, 0, []])
        for i in range(4):
            g[i] += d[i]
        g[4] += 1
        g[5].append(d[0])
    return {k: [v[0], v[1], round(v[2], 3), round(v[3], 3), v[4], sorted(v[5], reverse=True)[:6]] for k, v in out.items()}


def _host() -> dict:
    mem = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    rss = re.search(r"VmRSS:\s+(\d+)", Path("/proc/self/status").read_text())
    return {
        "load1": round(os.getloadavg()[0], 1),
        "mem_available_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
        "rss_mb": int(rss.group(1)) // 1024,
        "n_threads": len(os.listdir("/proc/self/task")),
    }


class Trace:
    """Per-thread counters over one decode, and over its read-start calls alone."""

    def __init__(self):
        self.on = False
        self.read = {}
        self.read_s = 0.0
        self.read_calls = 0
        self.real = yuv_d2h._read_planes
        yuv_d2h._read_planes = self._read_planes

    def _read_planes(self, planes, mesh_device, kept):
        if not self.on:
            return self.real(planes, mesh_device, kept)
        a, mark = _threads(), time.perf_counter()
        try:
            return self.real(planes, mesh_device, kept)
        finally:
            self.read_s += time.perf_counter() - mark
            self.read_calls += 1
            _add(self.read, a, _threads())

    def run(self, fn):
        self.read, self.read_s, self.read_calls, self.on = {}, 0.0, 0, True
        whole = {}
        a, self_a = _threads(), resource.getrusage(resource.RUSAGE_SELF)
        try:
            out = fn()
        finally:
            self.on = False
        self_b = resource.getrusage(resource.RUSAGE_SELF)
        _add(whole, a, _threads())
        rec = {
            "threads": _groups(whole),
            "threads_in_read_start": _groups(self.read),
            "read_start_s": round(self.read_s, 4),
            "read_start_calls": self.read_calls,
            # the process's own count: what the per-thread sum misses is threads that ended during the decode
            "process_minflt": self_b.ru_minflt - self_a.ru_minflt,
            "process_system_s": round(self_b.ru_stime - self_a.ru_stime, 3),
        }
        return out, rec


def _clip(pipeline, frames, seed):
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: any(key in r["message"] for key in KEEP),
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT,
            seed=seed,
            num_frames=frames,
            height=768,
            width=1344,
            num_inference_steps=FORWARDS + 1,
            on_event=on_event,
        )
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    open_, dur, start, steps = {}, {}, {}, []
    for name_kind, name, t in ev:
        if name_kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif name_kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
        elif name_kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "log": lines,
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t903(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{FIRST}.ok").exists():
        return
    log = OUT / "results.jsonl"
    job = os.environ.get("T903_JOB", "")

    def write(rec):
        rec.update(job=job, first=FIRST, seconds=SECONDS, utc=time.strftime("%F %T", time.gmtime()), **_host())
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t903 {json.dumps(rec)}")

    pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    vae = pipeline._vae
    planes = vae._host_planes
    trace = Trace()

    def use(arm):
        vae._host_planes = planes if arm == "new" else None

    def kept_mb():
        per_set = lambda key: sum(int(np.prod(shape)) for shape, _, _ in key) * mesh_device.get_num_devices()
        return round(sum(per_set(key) * len(free) for key, free in planes.items()) / 2**20, 1)

    use(FIRST)
    vae_decode = vae.decode
    kept = {"trace": True}

    def decode(latents, **kwargs):
        kept["latents"] = latents.clone()
        if not kept["trace"]:
            return vae_decode(latents, **kwargs)
        out, kept["threads"] = trace.run(lambda: vae_decode(latents, **kwargs))
        return out

    vae.decode = decode
    frames = get_num_frames(SECONDS)
    failures = []
    for kind in ("clip_first", "clip"):
        kept.pop("threads", None)
        out, rec = _clip(pipeline, frames, seed=0)
        video = out.video
        rec.update(kind=kind, arm=FIRST, frames=frames, shape=list(video.shape), profile=_profile(vae))
        rec.update(kept.pop("threads", {}), kept_mb=kept_mb())
        write(rec)
        kept["trace"] = False
    want = _sha(video)
    write({"kind": "clip_sha", "sha": want})
    del out, video
    latents = kept["latents"]
    broken = set()
    i = 0
    for block, (arm, mode, count) in enumerate(PLAN):
        for n in range(count):
            if arm in broken:
                break
            i += 1
            use(arm)
            was = vae.profile
            vae.profile = mode == "sync"
            rec = {"kind": "decode", "arm": arm, "mode": mode, "block": block, "i": i, "dropped": n == 0}
            try:
                t0 = time.perf_counter()
                if mode == "trace":
                    result, threads = trace.run(lambda: vae_decode(latents, output_type="yuv420"))
                    rec.update(threads)
                else:
                    result = vae_decode(latents, output_type="yuv420")
                wall = time.perf_counter() - t0
            except Exception as e:  # the other arm's decodes are still worth having
                broken.add(arm)
                failures.append(f"decode {i} ({arm}, {mode}) raised: {e!r}"[:600])
                write({"kind": "error", "arm": arm, "mode": mode, "i": i, "error": repr(e)[:600]})
                continue
            finally:
                vae.profile = was
                use(FIRST)
            sha = _sha(result)
            del result
            rec.update(wall_s=round(wall, 4), profile=_profile(vae), sha=sha, same=sha == want, kept_mb=kept_mb())
            write(rec)
            if sha != want:
                failures.append(f"decode {i} ({arm}, {mode}): frames differ from the whole clip's")
    if failures:
        write({"kind": "failed", "failures": failures})
    else:
        (OUT / f"{FIRST}.ok").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    assert not failures, failures
