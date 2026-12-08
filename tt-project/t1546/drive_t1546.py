# READY1546
"""Task #1546: the device VAE decode of one latent, once per decode option (arm), each changed alone. No clip is
rendered. run1546.sh copies this file beside the minimax_h3 tests and runs it under pytest in one blx04 broker job.
Arms and their order: RULE-1546.txt and RULE-1546-ADDENDUM.txt. Each arm is decoded twice: the first decode is kept
(<arm>.yuv, planar yuv420, or <arm>.f32.npy, the float pixels), the second gives the warm seconds and says whether the
bytes repeat. A kept arm (<arm>.json) is skipped by a later job."""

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

ROOT = Path(os.environ["T1546_ROOT"])
DEADLINE = float(os.environ["T1546_DEADLINE"])
LABEL = os.environ.get("T1546_LABEL", "")
JOB = os.environ.get("T1546_JOB", "")
PLAN = [t for t in os.environ.get("T1546_PLAN", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1546_LOAD_KEYS", "").split())
REFLAT = os.environ.get("T1546_REFLAT", "")
OLAT = "/home/smarton/fasth3/data/t1513/out/O/s44.latent5d.npy"
SERVED_CRC = "02a7562c"
# seconds an arm must have left to start (other arm, HiFi4 arm); job 1: 60 and 100 of a 570 s job
RESERVE = tuple(int(x) for x in os.environ.get("T1546_RESERVE", "60,100").split(","))
ARMS = ("served", "served2", "float", "o-served", "o-float", "ov64", "hoststitch", "gather", "nopack", "nobeside", "neighbor", "hifi4", "o-hifi4", "hifi4-float")  # fmt: skip
FLOAT_ARMS = ("float", "o-float", "hoststitch", "hifi4-float")
# job 2: the arms of the rebuilt HiFi4 decoder (o-hifi4: the second latent; hifi4-float: the one combined arm, float output)
HIFI4_ARMS = ("hifi4", "o-hifi4", "hifi4-float")


def _hifi4_last(plan):  # the rebuild restores nothing: every HiFi4 arm comes after every other arm
    k = [a in HIFI4_ARMS for a in plan]
    return k == sorted(k)
STATE_KEYS = ("tile_overlap", "decode_tile_overlap", "pack_spare_columns", "device_stitch", "stitch_exchange", "assemble_beside_decode", "decoder_matmul_fidelity", "waves_per_device")  # fmt: skip
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))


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
    assert PLAN and all(a in ARMS for a in PLAN), PLAN
    assert _hifi4_last(PLAN), "the HiFi4 arms rebuild the decoder and restore nothing: they go last"
    for n in ("unpatchify_video_tokens", "cache"):
        assert hasattr(pm, n), n
    for n in ("_decode_video", "_denormalize", "_set_decode_tile_overlap", "create_pipeline"):
        assert hasattr(MiniMaxH3Pipeline, n), n
    from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae as V  # noqa: PLC0415

    for n in ("set_decode_tile_overlap", "_release_decode_caches", "_make_decoder", "decode", "weight_loader"):
        assert hasattr(V, n) or n == "weight_loader", n
    assert hasattr(ttnn.MathFidelity, "HiFi4")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1546(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert PLAN and all(a in ARMS for a in PLAN), PLAN
    assert _hifi4_last(PLAN), "the HiFi4 arms go last"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_VAE_TILE_OVERLAP") == "32", "as served: H3_VAE_TILE_OVERLAP=32"
    assert "H3_VAE_DECODER_MM_FIDELITY" not in os.environ, "as served: the decoder's matmul fidelity is unset"
    todo = [a for a in PLAN if not (ROOT / f"{a}.json").exists()]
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
                f"T1546 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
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
    state = lambda: {k: str(getattr(vae, k, "absent")) for k in STATE_KEYS}
    _append("setup.jsonl", {"kind": "load", "seconds": round(time.perf_counter() - t0, 1), "plan": PLAN, "todo": todo, "vae": state(),
                            "env": {k: os.environ.get(k) for k in LOAD_KEYS}, "host": _host()})  # fmt: skip

    def rows_of(path):
        lat = torch.from_numpy(np.load(path)).float()
        assert tuple(lat.shape) == (1, 24, 32, 48, 84), lat.shape
        rows = patchify_video_latents(lat, tuple(pipeline.patch_size))
        return rows, hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]

    latents = {"ref": rows_of(REFLAT), "o": rows_of(OLAT)}
    _append("setup.jsonl", {"kind": "latents", "ref": [REFLAT, latents["ref"][1]], "o": [OLAT, latents["o"][1]]})

    def served_overlap():  # as the pipeline does on each request under H3_VAE_TILE_OVERLAP=32
        try:
            pipeline._set_decode_tile_overlap(None, (), 32, 48, 84, 8)
            how = "pipeline._set_decode_tile_overlap"
        except Exception as e:  # noqa: BLE001
            vae.set_decode_tile_overlap(32)
            how = "vae.set_decode_tile_overlap(32) after " + repr(e)[:200]
        assert vae.decode_tile_overlap == 32 and vae.pack_spare_columns is True, state()
        return how

    def dec_yuv(rows):
        return pipeline._decode_video(vae, rows, 32, 48, 84, 0)

    def dec_float(rows):
        lat = pm.unpatchify_video_tokens(rows, 32, 48, 84, pipeline.vae_config.latent_channels, pipeline.patch_size)
        lat = pipeline._denormalize(lat, pipeline.vae_config.latents_mean, pipeline.vae_config.latents_std)
        vae.log_profile = True
        return vae.decode(lat, output_type="float")

    def rebuild_hifi4():
        if vae.decoder_matmul_fidelity == ttnn.MathFidelity.HiFi4:  # a HiFi4 arm before this one rebuilt it
            return
        (ROOT / "hifi4.started").write_text(f"{JOB}\n")
        vae._release_decode_caches()
        vae.decoder.deallocate_weights()
        vae.decoder_matmul_fidelity = ttnn.MathFidelity.HiFi4
        vae.decoder = vae._make_decoder()
        vae.decoder.register_eviction_hook(vae._release_decode_caches)
        vae.modules = tuple(m for m in (vae.decoder, vae.image_encoder, vae.video_encoder) if m is not None)

    beside0, exchange0 = vae.assemble_beside_decode, vae.stitch_exchange

    def set_to(**kw):
        def go():
            vae._release_decode_caches()
            for k, v in kw.items():
                setattr(vae, k, v)

        return go

    def back():
        vae._release_decode_caches()
        vae.device_stitch, vae.stitch_exchange, vae.assemble_beside_decode = True, exchange0, beside0
        served_overlap()

    def ov64():
        vae._release_decode_caches()
        vae.set_decode_tile_overlap(None)

    switch = {"ov64": ov64, "hoststitch": set_to(device_stitch=False), "gather": set_to(stitch_exchange="gather"),
              "nopack": set_to(pack_spare_columns=False), "nobeside": set_to(assemble_beside_decode=False),
              "neighbor": set_to(stitch_exchange="neighbor"), **{a: rebuild_hifi4 for a in HIFI4_ARMS}}  # fmt: skip

    def run_arm(arm):
        reserve = RESERVE[arm in HIFI4_ARMS]
        if time.time() > DEADLINE - reserve:
            raise _OutOfTime(arm)
        rows = latents["o" if arm.startswith("o-") else "ref"][0]
        is_float = arm in FLOAT_ARMS
        rec = {
            "arm": arm,
            "output": "float" if is_float else "yuv420",
            "overlap_set_by": served_overlap(),
            "before": state(),
        }
        try:
            if arm in HIFI4_ARMS and vae.decoder_matmul_fidelity != ttnn.MathFidelity.HiFi4 and (ROOT / "hifi4.started").exists():
                raise RuntimeError("the decoder rebuild in the job did not finish in an earlier job: not tried again")
            if arm in switch:
                switch[arm]()
            rec["state"] = state()
            for i in (0, 1):
                if i and time.time() > DEADLINE - 12:
                    rec["run1"] = "no time left for the second decode"
                    break
                t = time.time()
                out = (dec_float if is_float else dec_yuv)(rows)
                wall = time.time() - t
                a = _np(out)
                run = {"wall_s": round(wall, 3), "crc32": _crc(a), "shape": list(a.shape), "dtype": str(a.dtype),
                       "profile": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in dict(getattr(vae, "last_decode_profile", None) or {}).items()},
                       "host": _host()}  # fmt: skip
                if i == 0:
                    if is_float:
                        some = torch.from_numpy(np.ascontiguousarray(a.reshape(-1)[::4099]))
                        run.update(min=float(a.min()), max=float(a.max()), mean=float(a.mean(dtype=np.float64)),
                                   f16_exact=bool((some.half().float() == some).all()),
                                   bf16_exact=bool((some.to(torch.bfloat16).float() == some).all()))  # fmt: skip
                        tmp = ROOT / f"{arm}.tmp.npy"
                        np.save(tmp, a)
                        os.replace(tmp, ROOT / f"{arm}.f32.npy")
                    else:
                        tmp = ROOT / f"{arm}.yuv.tmp"
                        a.tofile(tmp)
                        os.replace(tmp, ROOT / f"{arm}.yuv")
                rec[f"run{i}"] = run
                del out, a
            if isinstance(rec.get("run1"), dict):
                rec["repeats"] = rec["run0"]["crc32"] == rec["run1"]["crc32"]
            if arm in ("served", "served2"):
                rec["is_1513_bytes"] = rec["run0"]["crc32"] == SERVED_CRC
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception(f"T1546 arm {arm} did not run")
            rec["error"] = repr(e)[:800]
        finally:
            if arm not in HIFI4_ARMS:
                try:
                    back()
                except Exception as e:  # noqa: BLE001
                    rec["restore_error"] = repr(e)[:400]
            rec["after"] = state()
        _append("arms.jsonl", rec)
        tmp = ROOT / f"{arm}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, **rec}, default=str, indent=1))
        os.replace(tmp, ROOT / f"{arm}.json")
        logger.info(
            f"T1546 arm {arm}: {json.dumps({k: rec.get(k) for k in ('run0', 'run1', 'repeats', 'error')}, default=str)[:700]}"
        )

    try:
        for arm in todo:
            run_arm(arm)
    except _OutOfTime as e:
        (ROOT / "stopped").write_text(
            f"job {JOB}: no time left before arm {e}; kept {[a for a in PLAN if (ROOT / (a + '.json')).exists()]}\n"
        )
        return
    except KeyboardInterrupt:
        (ROOT / "stopped").write_text(
            f"job {JOB}: stopped by a signal; kept {[a for a in PLAN if (ROOT / (a + '.json')).exists()]}\n"
        )
        raise
    (ROOT / "done").write_text(f"{JOB}\n")
