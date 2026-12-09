# READY1549
"""Task #1549: the device VAE decode of saved latents with the head's default decoder fidelity (HiFi4 on every job but
first + last jobs) and with the off value (H3_VAE_DECODER_MM_FIDELITY=off, each op's own fidelity, the served bytes).
No clip is rendered. run1549.sh copies this file beside the minimax_h3 tests and runs it under pytest in one blx04
broker job. A plan item is <latent>:<mode>:<decodes>[:<tag>]; the first decode of an untagged arm is kept (<arm>.yuv,
planar yuv420); each decode records its seconds, crc32, profile and the programs it added. `warm` is the pipeline's own
decode warm-up of the 1344x768 canvas, served variant then HiFi4 variant. A kept arm (<arm>.json) is skipped by a
later job."""

import hashlib
import json
import os
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing import patchify_video_latents
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1549_ROOT"])
DEADLINE = float(os.environ["T1549_DEADLINE"])
LABEL = os.environ.get("T1549_LABEL", "")
JOB = os.environ.get("T1549_JOB", "")
PLAN = [t for t in os.environ.get("T1549_PLAN", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1549_LOAD_KEYS", "").split())
KEY = "H3_VAE_DECODER_MM_FIDELITY"
D = "/home/smarton/fasth3/data"
# name: (file, latent frames, what it is). 5D files are normalized latents (1, 24, F, 48, 84); row files are a job's
# token rows with the start picture's 1008 rows first.
LATENTS = {
    "ref": (os.environ.get("T1549_REFLAT", ""), 32, "Mystic v1tm025, ex4, seed 44, 4 s, the authors' code on CPU"),
    "o": (f"{D}/t1513/out/O/s44.latent5d.npy", 32, "Mystic v1tm025, ex4, seed 44, 4 s, device (task 1513 arm O)"),
    "hf": (f"{D}/t1419/out/hfs/hfs-ex4s-n107-f8-a-s44.rows.npy", 32, "HyperFlow on base H3, ex4s, seed 44, 4 s, device (task 1419)"),
    "m10": (f"{D}/t1125/out/m025/m025-ex4i-10-f8-t-s44.lat.npy", 72, "Mystic v1tm025, ex4i, seed 44, 10 s, device (task 1125)"),
    "em": (f"{D}/t1482/out/v1th/v1th-ex4s-10-f8-2r-s44.lat.npy", 72, "ErosMax v1t, ex4s, seed 44, 10 s two passes, device (task 1482)"),
}  # fmt: skip
MODES = ("default", "off")
STATE_KEYS = ("tile_overlap", "decode_tile_overlap", "pack_spare_columns", "device_stitch", "stitch_exchange", "assemble_beside_decode", "decoder_matmul_fidelity", "waves_per_device")  # fmt: skip
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))


def _item(t):
    if t == "warm":
        return ("warm", None, None, 0, "")
    p = t.split(":")
    assert len(p) in (3, 4) and p[0] in LATENTS and p[1] in MODES and p[2].isdigit() and int(p[2]) >= 1, t
    tag = p[3] if len(p) == 4 else ""
    return ("-".join([p[0], p[1]] + ([tag] if tag else [])), p[0], p[1], int(p[2]), tag)


class _OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 2**20, 1)
    return {**mem, "load1": os.getloadavg()[0]}


def _crc(a):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(a)).cast('B')):08x}"


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.float().numpy() if x.is_floating_point() else x.numpy()
    a = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return a.astype(np.float32) if a.dtype.kind == "f" else a


def test_collect_names():  # CPU only: the names the job uses exist in the tree
    assert PLAN and len({_item(t)[0] for t in PLAN}) == len(PLAN), PLAN
    assert pm.VAE_DECODER_FIDELITY_ENV == KEY
    for n in ("_decode_video", "_set_decode_tile_overlap", "create_pipeline", "_decoder_fidelity", "_warm_decode"):
        assert hasattr(MiniMaxH3Pipeline, n), n
    from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae as V  # noqa: PLC0415

    for n in ("set_decoder_matmul_fidelity", "decode", "decode_unit_shape"):
        assert hasattr(V, n), n
    assert hasattr(ttnn.MathFidelity, "HiFi4")
    for name in {_item(t)[1] for t in PLAN} - {None}:
        assert os.path.exists(LATENTS[name][0]), LATENTS[name][0]


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1549(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    items = [_item(t) for t in PLAN]
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_VAE_TILE_OVERLAP") == "32", "as served: H3_VAE_TILE_OVERLAP=32"
    assert KEY not in os.environ, "the head's default: the decoder's fidelity key is unset at load"
    todo = [i for i in items if not (ROOT / f"{i[0]}.json").exists()]
    if not todo:
        (ROOT / "done").write_text(f"{JOB}\n")
        return
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # as task 1513: the transformer's cached weights load as a cache hit or the job ends
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if (
            not (sub.startswith("transformer") or sub.startswith("comfy_pruned"))
            or get0 is None
            or tt_model.is_loaded()
        ):
            return load0(tt_model, **kw)

        def get():
            _append("setup.jsonl", {"kind": "transformer cache miss", "subfolder": sub})
            raise RuntimeError(
                f"T1549 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        return load0(tt_model, **kw)

    pm.cache.load_model = load
    t0 = time.perf_counter()
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    pipeline.trace_audio = False
    pipeline._log_generation = True  # the 'VAE decode profile' line of each decode
    vae = pipeline._vae
    programs = mesh_device.num_program_cache_entries
    state = lambda: {k: str(getattr(vae, k, "absent")) for k in STATE_KEYS}
    HIFI4 = ttnn.MathFidelity.HiFi4
    # the head's rule, read from the pipeline's own function: HiFi4 on every job but first + last jobs; off: none
    assert pipeline._decoder_fidelity(()) == HIFI4 and pipeline._decoder_fidelity(("first",)) == HIFI4
    assert pipeline._decoder_fidelity(("first", "last")) is None
    assert vae.decoder_matmul_fidelity == HIFI4, state()
    _append("setup.jsonl", {"kind": "load", "seconds": round(time.perf_counter() - t0, 1), "plan": PLAN, "todo": [i[0] for i in todo],
                            "vae": state(), "env": {k: os.environ.get(k) for k in LOAD_KEYS}, "host": _host(),
                            "programs": programs(), "canvases": len(pm.decodable_canvases()) if hasattr(pm, "decodable_canvases") else None,
                            "unit": list(vae.decode_unit_shape())})  # fmt: skip

    def rows_of(name):
        path, frames, what = LATENTS[name]
        a = np.load(path)
        if a.ndim == 5:
            assert tuple(a.shape) == (1, 24, frames, 48, 84), a.shape
            rows = patchify_video_latents(torch.from_numpy(a).float(), tuple(pipeline.patch_size))
        else:
            assert tuple(a.shape) == ((frames + 1) * 1008, 96), a.shape
            rows = torch.from_numpy(np.ascontiguousarray(a[1008:])).float()
        assert tuple(rows.shape)[-2:] == (frames * 1008, 96), rows.shape
        _append("setup.jsonl", {"kind": "latent", "name": name, "file": path, "what": what, "frames": frames, "std": round(float(rows.std()), 4),
                                "sha": hashlib.sha256(rows.numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
        return rows

    def fidelity(mode):  # through the pipeline's own function, as a text or start-picture job gets it
        if mode == "off":
            os.environ[KEY] = "off"
        try:
            f = pipeline._decoder_fidelity(())
        finally:
            os.environ.pop(KEY, None)
        assert f == (None if mode == "off" else HIFI4), (mode, f)
        return f

    def left():
        return DEADLINE - time.time()

    cache = {}
    try:
        for arm, name, mode, n, tag in todo:
            rec = {"arm": arm, "t0": time.time(), "host0": _host()}
            if arm == "warm":
                if left() < 120:
                    raise _OutOfTime(arm)
                pipeline._set_decode_tile_overlap(None, (), 32, 48, 84, 8)
                rec["vae"] = state()
                lat = torch.zeros(1, pipeline.vae_config.latent_channels, vae.decode_unit_shape()[0], 48, 84)
                for label, jobs in (
                    ("served", (("first", "last"),)),
                    ("hifi4", ((),)),
                    ("both again", (("first", "last"), ())),
                ):
                    p0, t1 = programs(), time.perf_counter()
                    pipeline._warm_decode(lat, jobs)
                    rec[label] = {"seconds": round(time.perf_counter() - t1, 3), "programs_added": programs() - p0}
            else:
                frames = LATENTS[name][1]
                if left() < (40 if frames == 32 else 90):
                    raise _OutOfTime(arm)
                if name not in cache:
                    cache[name] = rows_of(name)
                rows = cache[name]
                pipeline._set_decode_tile_overlap(None, (), frames, 48, 84, 8)
                f = fidelity(mode)
                vae.set_decoder_matmul_fidelity(f)
                assert vae.decoder_matmul_fidelity == f
                rec.update(latent=name, mode=mode, fidelity=str(f), frames=frames, vae=state(), runs=[])
                for i in range(n):
                    p0, t1 = programs(), time.perf_counter()
                    out = pipeline._decode_video(vae, rows, frames, 48, 84, 0)
                    wall = time.perf_counter() - t1
                    a = _np(out)
                    rec["runs"].append({"wall_s": round(wall, 3), "crc32": _crc(a), "shape": list(a.shape), "dtype": str(a.dtype),
                                        "programs_added": programs() - p0, "host": _host(),
                                        "profile": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in dict(getattr(vae, "last_decode_profile", None) or {}).items()}})  # fmt: skip
                    if i == 0 and not tag:
                        tmp = ROOT / f"{arm}.yuv.tmp"
                        a.tofile(tmp)
                        os.replace(tmp, ROOT / f"{arm}.yuv")
                    del out, a
                rec["repeats"] = len({r["crc32"] for r in rec["runs"]}) == 1
            rec["seconds"] = round(time.time() - rec["t0"], 1)
            _append("arms.jsonl", rec)
            tmp = ROOT / f"{arm}.json.tmp"
            tmp.write_text(json.dumps({"job": JOB, **rec}, default=str))
            os.replace(tmp, ROOT / f"{arm}.json")
            logger.info(f"T1549 arm {arm}: {json.dumps(rec, default=str)[:900]}")
    except _OutOfTime as e:
        (ROOT / "stopped").write_text(f"job {JOB}: out of time before arm {e}; kept {[i[0] for i in items if (ROOT / (i[0] + '.json')).exists()]}\n")  # fmt: skip
        logger.info(f"T1549 stopped before arm {e}")
        return
    except KeyboardInterrupt:
        (ROOT / "stopped").write_text(f"job {JOB}: stopped by a signal; kept {[i[0] for i in items if (ROOT / (i[0] + '.json')).exists()]}\n")  # fmt: skip
        raise
    finally:
        os.environ.pop(KEY, None)
    (ROOT / "done").write_text(f"{JOB}\n")
