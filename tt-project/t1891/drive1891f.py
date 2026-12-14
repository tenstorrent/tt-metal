"""t1891, the Flash matched clip: one Flash first + last + voice clip an arm, what it consumes dumped and compared.

Arms (job1891f.sh): boff = the base tree with MINIMAX_H3_AUDIO_T_SHARD=0, off = the fix tree with the key =0, on = the
fix tree with the key =1. An arm loads Flash in the order of this task's LightX2V jobs (the voice encoder kept, the
transformer, the audio decode warmed and its traces captured), runs one clip and writes dump-<arm>/<name>.npy with
meta.json (sha256, shape, dtype of each): the voice encoder's input, mean and log-variance, the reference rows, every
tensor the denoise takes (prompt embeddings, start rows, the packed layout, the schedules), the final rows, the frames
and the sound. Then it compares its arrays with the dump folders named in T1891_CMP (colon-separated), one `compare`
row each. An `identity` row says what ran: tree, loaded sources, mapped build libraries, weights manifest, device set.
"""

import dataclasses
import faulthandler
import hashlib
import json
import math
import os
import re
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

import models.tt_dit.utils.test as mesh_rows
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.pipelines.minimax_h3 import references as refs_mod
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1891_ROOT"])
IN = Path(os.environ["T1891_IN"])
FLASH = os.environ["T1891_FLASH"]
ARM = os.environ["T1891_ARM"]  # boff, off, on
DEADLINE = float(os.environ["T1891_DEADLINE"])
SEED = int(os.environ.get("T1891_SEED", "51"))
CMP = [Path(p) for p in os.environ.get("T1891_CMP", "").split(":") if p]
MESH = os.environ.get("T1891_MESH", "line")
HOP = getattr(refs_mod, "MINIMAX_H3_AUDIO_HOP", 800)
FRAMES, H, W = 243, 768, 1344
DUMP = ROOT / f"dump-{ARM}"
TREE = Path(pm.__file__).resolve().parents[4]
PARAMS = {
    **(mesh_rows.line_params_8k if MESH == "line8k" else mesh_rows.line_params),
    "trace_region_size": 640 << 20,
    "l1_small_size": 32768,
}
KEYS = (
    "MINIMAX_H3_AUDIO_T_SHARD MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_ATTN MINIMAX_H3_LOWRES_STEPS "
    "MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_FLASH_PATH MINIMAX_H3_MODEL_PATH TT_METAL_HOME "
    "TT_METAL_KERNEL_PATH TT_METAL_CACHE TT_DIT_CACHE_DIR TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY "
    "TT_METAL_KERNEL_PREWARM TT_DIT_CACHE_VERIFY TT_METAL_OPERATION_TIMEOUT_SECONDS"
).split()
T0 = time.time()
META, PLAIN = {}, {}


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1891 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf


def _append(row):
    row = {"arm": ARM, "at": round(time.time() - T0, 1), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    logger.info("T1891 ROW " + json.dumps(row, default=str)[:3000])


def _fail(where, exc):
    """The row of a run that raised. A device timeout is a hang (True): the caller ends the process at once."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (ROOT / f"error-{ARM}.txt").write_text(f"{where}\n{text}")
    hang = "TIMEOUT" in text or "potential hang" in text
    _append({"kind": "hang" if hang else "error", "where": where, "error": f"{type(exc).__name__}: {str(exc)[:600]}"})
    (ROOT / (f"failed-{ARM}" if hang else f"soft-{ARM}")).write_text(f"{where}\n")
    logger.info(f"T1891 FAILED {ARM} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1891 TRACE " + text[-2500:])
    return hang


class _Stage:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        logger.info(f"T1891 STAGE {ARM} {self.name} start")

    def __exit__(self, kind, exc, tb):
        if kind is None:
            _append({"kind": "stage", "name": self.name, "s": round(time.time() - self.t, 2)})


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _host_array(t):
    t = t.detach().cpu()
    return (t.float() if t.dtype == torch.bfloat16 else t).contiguous().numpy()  # bf16 to fp32 is exact


def _arr(x):
    """(array, where it came from). A device tensor is read from every device: one copy if all are equal, else stacked."""
    if isinstance(x, ttnn.Tensor):
        try:
            parts = [_host_array(ttnn.to_torch(t)) for t in ttnn.get_device_tensors(x)]
        except Exception:  # noqa: BLE001 (a host tensor with one buffer)
            parts = [_host_array(ttnn.to_torch(x))]
        kind = f"ttnn {x.dtype} x{len(parts)}"
        if all(p.shape == parts[0].shape and np.array_equal(p, parts[0], equal_nan=True) for p in parts[1:]):
            return parts[0], kind + " equal"
        if all(p.shape == parts[0].shape for p in parts):
            return np.stack(parts), kind + " stacked"
        return np.concatenate([p.reshape(-1) for p in parts]), kind + " flat"
    if isinstance(x, torch.Tensor):
        return _host_array(x), f"torch {x.dtype}"
    return np.asarray(x), f"numpy {np.asarray(x).dtype}"


def _dump(name, x):
    if len(META) >= 400:
        return
    try:
        arr, kind = _arr(x)
        arr = np.ascontiguousarray(arr)
        np.save(DUMP / f"{name}.npy", arr)
        META[name] = {
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "src": kind,
        }
    except Exception as exc:  # noqa: BLE001 (a tensor that cannot be read is named, the clip goes on)
        META[name] = {"unread": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _walk(name, x, depth=0):
    """Dump every tensor under x (lists, dicts, and one level of an object's fields); plain values go to PLAIN."""
    if x is None or isinstance(x, (bool, int, float, str)):
        PLAIN[name] = x
    elif isinstance(x, (torch.Tensor, ttnn.Tensor, np.ndarray)):
        _dump(name, x)
    elif isinstance(x, (list, tuple)):
        try:
            PLAIN[name] = json.loads(json.dumps(x))
        except (TypeError, ValueError):
            for i, y in enumerate(x):
                _walk(f"{name}.{i}", y, depth)
    elif isinstance(x, dict):
        for k, y in x.items():
            _walk(f"{name}.{k}", y, depth)
    elif depth < 1 and (dataclasses.is_dataclass(x) or not callable(x)):
        fields = (
            [f.name for f in dataclasses.fields(x)]
            if dataclasses.is_dataclass(x)
            else list(vars(x))
            if hasattr(x, "__dict__")
            else []
        )
        PLAIN[name] = f"<{type(x).__name__}: {len(fields)} fields>"
        for f in fields:
            try:
                y = getattr(x, f)
            except Exception:  # noqa: BLE001
                continue
            _walk(f"{name}.{f}", y, depth + 1)
    else:
        PLAIN[name] = f"<{type(x).__name__}>"


def _hooks(pipeline):
    """Dump what each stage of the request hands on: the voice encoder, the reference rows, the denoise's inputs and rows."""
    real_enc, real_dd, real_dn = pm.encode_references, pipeline._denoise_and_decode, pipeline._denoise
    real_prep, calls = pipeline._prepare_audio_encoder, {"n": 0}

    class _Enc:
        def __init__(self, enc):
            self._enc = enc

        def __getattr__(self, key):
            return getattr(self._enc, key)

        def __call__(self, waveform, *a, **k):
            out = self._enc(waveform, *a, **k)
            tag = "enc" if calls["n"] == 0 else f"enc{calls['n']}"
            calls["n"] += 1
            _dump(f"{tag}_wave", waveform)
            _dump(f"{tag}_mean", out[0])
            _dump(f"{tag}_logs", out[1])
            return out

    def prep(*a, **k):
        return _Enc(real_prep(*a, **k))

    def enc(*a, **k):
        out = real_enc(*a, **k)
        _walk("ref_video_rows", out[0])
        _walk("ref_audio_rows", out[1])
        return out

    def dd(*a, **k):
        for key, val in k.items():
            if key not in ("on_event", "on_video_frames", "on_audio"):
                _walk(f"start.{key}", val)
        return real_dd(*a, **k)

    def dn(*a, **k):
        out = real_dn(*a, **k)
        _walk("final_video_rows", out[0])
        _walk("final_audio_rows", out[1])
        return out

    pipeline._prepare_audio_encoder = prep
    pm.encode_references, pipeline._denoise_and_decode, pipeline._denoise = enc, dd, dn


def _listing(root, depth):
    """Names, sizes and mtimes under root to a depth, as one digest."""
    root, lines = str(root), []
    for base, dirs, files in os.walk(root):
        if base[len(root) :].count(os.sep) >= depth:
            dirs[:] = []
        for name in sorted(files):
            try:
                stat = os.stat(os.path.join(base, name))
            except OSError:
                continue
            lines.append(f"{os.path.join(base, name)[len(root) + 1:]} {stat.st_size} {stat.st_mtime_ns}")
        if len(lines) > 50000:
            break
    lines.sort()
    return {"dir": root, "files": len(lines), "names_sizes_mtimes_sha256": _text_sha("\n".join(lines))}


def _identity(pipeline, mesh_device):
    t, out = time.perf_counter(), {"kind": "identity"}
    build, tree = os.environ.get("TT_METAL_HOME", "-"), str(TREE)
    src, bsrc = {}, {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        f = os.path.realpath(f)
        if f.startswith(tree + "/"):
            src[f[len(tree) + 1 :]] = _file_sha(f)
        elif f.startswith(build + "/"):
            bsrc[f[len(build) + 1 :]] = _file_sha(f)
    lines = "\n".join(f"{k} {v}" for k, v in sorted(src.items()))
    blines = "\n".join(f"{k} {v}" for k, v in sorted(bsrc.items()))
    (DUMP / "source.txt").write_text(lines + "\n" + blines + "\n")
    key_files = ("layers/audio_ops.py", "encoder_minimax_h3_audio.py", "pipeline_minimax_h3.py",
                 "pipeline_minimax_h3_flash.py", "minimax_h3/references.py", "packing_ref2va.py")  # fmt: skip
    out["tree"] = {
        "dir": tree,
        "commit": (TREE / "COMMIT").read_text().strip(),
        "loaded_py": len(src),
        "loaded_py_sha256": _text_sha(lines),
        "key_files": {k: v for k, v in sorted(src.items()) if k.endswith(key_files)},
    }
    out["build"] = {"dir": build, "loaded_py": len(bsrc), "loaded_py_sha256": _text_sha(blines)}
    libs, other = {}, []
    try:
        mapped = sorted(
            {
                ln.split(None, 5)[5].strip()
                for ln in open("/proc/self/maps")
                if len(ln.split(None, 5)) == 6 and re.search(r"\.so(\.|$)", ln.strip())
            }
        )
        for path in mapped:
            if not os.path.isfile(path):
                continue
            stat = os.stat(path)
            if path.startswith(build):
                libs[path[len(build) :].lstrip("/")] = {
                    "sha256": _file_sha(path),
                    "mib": round(stat.st_size / 2**20, 1),
                }
            else:
                other.append(f"{path} {stat.st_size} {stat.st_mtime_ns}")
        out["build"]["libs"] = libs
        out["build"]["libs_other"] = {"count": len(other), "names_sizes_mtimes_sha256": _text_sha("\n".join(other))}
    except Exception as exc:  # noqa: BLE001
        out["build"]["libs_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    out["driver"] = {
        Path(p).name: _file_sha(p) for p in (__file__, os.environ.get("T1891_JOB", "")) if p and os.path.isfile(p)
    }
    try:
        out["kmd"] = Path("/sys/module/tenstorrent/version").read_text().strip()
    except OSError:
        out["kmd"] = None
    try:
        path = Path(os.environ["T1891_WEIGHTS"])
        manifest = json.loads(path.read_text())
        files = manifest["files"]
        changed = [
            w["path"]
            for w in files
            if not os.path.isfile(w["path"])
            or (os.stat(w["path"]).st_size, os.stat(w["path"]).st_mtime_ns) != (w["size"], w["mtime_ns"])
        ]
        flash_dir = os.path.realpath(FLASH)
        out["weights"] = {
            "manifest": path.name,
            "manifest_sha256": _file_sha(path),
            "files": len(files),
            "gib": round(sum(w["size"] for w in files) / 2**30, 1),
            "hashed_at": manifest.get("at"),
            "changed_since": changed[:20],
            "flash": {
                w["path"][len(flash_dir) + 1 :]: w["sha256"] for w in files if w["path"].startswith(flash_dir + "/")
            },
            "sha256_of_sha256s": _text_sha("\n".join(f"{w['path']} {w['sha256']}" for w in files)),
        }
    except Exception as exc:  # noqa: BLE001
        out["weights"] = f"no manifest check: {type(exc).__name__}: {str(exc)[:120]}"
    out["flash_dir"] = _listing(FLASH, 3)
    out["caches"] = {}
    for top in sorted(Path(os.environ.get("TT_DIT_CACHE_DIR", "/nonexistent")).glob("*/*")):
        if top.is_dir():  # one digest a cache leaf (names, sizes, mtimes)
            leaf = _listing(top, 3)
            out["caches"][f"{top.parent.name}/{top.name}"] = [leaf["files"], leaf["names_sizes_mtimes_sha256"]]
    sums, check = Path(FLASH) / "SHA256SUMS.ref2va_bf16", Path(os.environ.get("T1891_FLASHCHECK", "/nonexistent"))
    out["flash_sums"] = {
        "file": sums.name,
        "sha256": _file_sha(sums) if sums.is_file() else None,
        # sha256sum -c of that list, run once on the box off the device: lines that end OK, and all lines
        "checked_ok": (
            [check.read_text().count(": OK\n"), len(check.read_text().splitlines())] if check.is_file() else None
        ),
    }
    out["inputs"] = {p.name: _file_sha(p) for p in sorted(IN.iterdir()) if p.is_file() and p.stat().st_size < 1 << 28}
    fabric = {}
    for name in dir(ttnn):
        if name.startswith("get_tt_fabric_") or name == "get_fabric_config":
            try:
                fabric[name] = str(getattr(ttnn, name)())
            except Exception as exc:  # noqa: BLE001
                fabric[name] = f"{type(exc).__name__}"
    try:
        payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    except Exception as exc:  # noqa: BLE001
        payload = type(exc).__name__
    out["device"] = {
        "payload_bytes": payload,
        "fabric": fabric,
        "mesh": tuple(mesh_device.shape),
        "devices": mesh_device.get_num_devices(),
        "mesh_params": MESH,
        "params": {k: str(v) for k, v in PARAMS.items()},
    }
    try:
        spec = repr(pipeline._audio_encoder_spec())[:600]
    except Exception as exc:  # noqa: BLE001
        spec = f"{type(exc).__name__}: {str(exc)[:120]}"
    out["pipeline"] = {
        "class": type(pipeline).__name__,
        "task": pipeline.task,
        "audio_t_shard": pipeline.audio_t_shard,
        "trace_audio": pipeline.trace_audio,
        "trace_denoise": pipeline.trace_denoise,
        "keep_audio_encoder": getattr(pipeline, "keep_audio_encoder", None),
        "voice_pad_to_max": pipeline._reference_audio_pad_to_max_duration,
        "forwards": pf.FLASH_DEFAULT_FORWARDS,
        "audio_encoder_spec": spec,
        "order": "create, keep the voice encoder, transformer, audio decode warm, audio traces captured, clip",
    }
    out["keys"] = {k: os.environ.get(k) for k in KEYS}
    out["hash_s"] = round(time.perf_counter() - t, 2)
    return out


def _valid():
    """The voice's own latent count: half the reference voice rows (left channel, then right), else from the samples."""
    for name in ("ref_audio_rows", "ref_audio_rows.0"):
        if "shape" in META.get(name, {}):
            return META[name]["shape"][0] // 2
    wave = META.get("enc_wave", {}).get("shape")
    return math.ceil(wave[-1] / HOP) if wave else None


def _compare(other):
    try:
        meta = json.loads((other / "meta.json").read_text())
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "compare", "with": str(other), "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        return
    theirs, diff, n = meta["arrays"], {}, _valid()
    names = sorted(set(META) | set(theirs))
    for name in names:
        a, b = META.get(name), theirs.get(name)
        if a is None or b is None:
            diff[name] = "only here" if b is None else "only there"
        elif "sha256" not in a or "sha256" not in b:
            diff[name] = "unread"
        elif (a["shape"], a["dtype"]) != (b["shape"], b["dtype"]):
            diff[name] = f"{a['shape']} {a['dtype']} here, {b['shape']} {b['dtype']} there"
        elif a["sha256"] != b["sha256"]:
            x = np.load(DUMP / f"{name}.npy", mmap_mode="r")
            y = np.load(other / f"{name}.npy", mmap_mode="r")
            diff[name] = int(np.count_nonzero(x != y))
    enc = {}
    for part in ("enc_mean", "enc_logs"):
        a, b = META.get(part, {}), theirs.get(part, {})
        if "sha256" not in a or "sha256" not in b or a["shape"] != b["shape"] or not n:
            enc[part] = "not comparable"
            continue
        x, y = np.load(DUMP / f"{part}.npy"), np.load(other / f"{part}.npy")
        enc[part] = {
            "shape": a["shape"],
            "dtype": a["dtype"],
            "valid_T": n,
            "valid_values": [int(x[c, ..., :n].size) for c in range(x.shape[0])],
            "unequal_valid": [int(np.count_nonzero(x[c, ..., :n] != y[c, ..., :n])) for c in range(x.shape[0])],
            "unequal_all": [int(np.count_nonzero(x[c] != y[c])) for c in range(x.shape[0])],
            "sha256": [a["sha256"], b["sha256"]],
        }
    plain = sorted(k for k in set(PLAIN) | set(meta.get("plain", {})) if PLAIN.get(k) != meta.get("plain", {}).get(k))
    _append(
        {
            "kind": "compare",
            "with_arm": meta.get("arm"),
            "with_commit": meta.get("commit"),
            "with": str(other),
            "arrays": len(names),
            "equal": len(names) - len(diff),
            "unequal": diff,
            "enc": enc,
            "plain": len(PLAIN),
            "plain_unequal": plain[:40],
            "frames_sha256": [META.get("frames", {}).get("sha256"), theirs.get("frames", {}).get("sha256")],
            "sound_sha256": [META.get("sound", {}).get("sha256"), theirs.get("sound", {}).get("sha256")],
        }
    )


def _clip(pipeline, stacks):
    prompt = (IN / "prompt.txt").read_text().strip()
    first = Image.open(IN / "first.png").convert("RGB")
    last = Image.open(IN / "last.png").convert("RGB")
    wave_, rate = decode_reference_audio(str(IN / "voice.wav"))
    _dump("in_voice", wave_)
    _dump("in_first", np.asarray(first))
    _dump("in_last", np.asarray(last))
    PLAIN.update({"in.rate": rate, "in.prompt_sha256": _text_sha(prompt), "in.seed": SEED})
    refs = [
        MiniMaxH3Reference(image=first, anchor="first"),
        MiniMaxH3Reference(image=last, anchor="last"),
        MiniMaxH3Reference(audio=wave_, sample_rate=rate),
    ]
    st = {"open": {}, "sec": {}, "steps": []}

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            st["open"][ev.name] = now
        elif kind == "SectionEnd":
            st["sec"][ev.name] = round(st["sec"].get(ev.name, 0.0) + now - st["open"].pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            st["steps"].append(round(now - st["t1"], 3))

    _hooks(pipeline)
    pipeline._reference_rows.clear()
    row = {"kind": "clip", "n": 0, "voice": "voice", "seed": SEED, "load1": round(os.getloadavg()[0], 1)}
    logger.info(f"T1891 CLIP {ARM} flash voice seed={SEED} start")
    st["t1"] = time.perf_counter()
    faulthandler.dump_traceback_later(45, repeat=True, file=stacks)
    try:
        result = pipeline(
            prompt,
            references=refs,
            seed=SEED,
            on_event=on_event,
            num_inference_steps=pf.FLASH_DEFAULT_FORWARDS + 1,
            num_frames=FRAMES,
            height=H,
            width=W,
        )
    except Exception as exc:  # noqa: BLE001
        row.update(s_to_throw=round(time.perf_counter() - st["t1"], 1), sections_s=st["sec"], step_end_s=st["steps"])
        row["open"] = sorted(st["open"])
        _append(row)
        if _fail(f"clip flash voice seed {SEED}", exc):
            stacks.flush()
            os._exit(6)
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
    wall = time.perf_counter() - st["t1"]
    frames = np.ascontiguousarray(np.asarray(result.video))
    sound = np.asarray(result.audio.float().cpu() if torch.is_tensor(result.audio) else result.audio)
    _dump("frames", frames)
    _dump("sound", sound)
    row.update(
        wall_s=round(wall, 3),
        sections_s=st["sec"],
        step_end_s=st["steps"],
        frames=list(frames.shape),
        sha=META["frames"].get("sha256", "")[:16],
        sound=list(sound.shape),
        sound_sha=META["sound"].get("sha256", "")[:16],
        load1_end=round(os.getloadavg()[0], 1),
        enc_calls=sum(1 for k in META if k.endswith("_mean")),
        arrays=len(META),
    )
    _append(row)


def _run(mesh_device):
    DUMP.mkdir(parents=True, exist_ok=True)
    stacks = open(ROOT / f"stacks-{ARM}.txt", "a")
    faulthandler.enable(file=stacks)
    try:
        with _Stage("create_pipeline"):
            pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
                task="ref2va",
                dit_fsdp=False,
                vae_output_type="yuv420",
                warmup=False,
                flash_path=FLASH,
            )
        _append(
            {
                "kind": "pipeline",
                "model": "flash",
                "audio_t_shard": pipeline.audio_t_shard,
                "trace_audio": pipeline.trace_audio,
                "trace_denoise": pipeline.trace_denoise,
                "key": os.environ.get("MINIMAX_H3_AUDIO_T_SHARD"),
                "mesh": tuple(mesh_device.shape),
                "mesh_params": MESH,
                "payload_bytes": ttnn.get_tt_fabric_max_payload_size_bytes(),
                "tree": (TREE / "COMMIT").read_text().strip()[:12],
            }
        )
        assert pipeline.audio_t_shard == (ARM == "on"), (pipeline.audio_t_shard, ARM)
        pipeline.keep_audio_encoder = True
        pipeline._register_residency()
        with _Stage("dit"):
            pipeline._prepare_transformer()
        trace_audio = pipeline.trace_audio
        if trace_audio:
            pipeline._warming_audio_trace = True
            pipeline.trace_audio = False
            try:
                with _Stage("audio_decode_warm"):
                    pipeline._warm_audio_decode()
                with _Stage("audio_trace_capture"):
                    pipeline._capture_audio(True)
            finally:
                pipeline.trace_audio = trace_audio
                pipeline._warming_audio_trace = False
    except Exception as exc:  # noqa: BLE001 (the row of a run that raises is its error)
        if _fail("load", exc):
            stacks.flush()
            os._exit(6)
        raise

    left = DEADLINE - time.time()
    if (ROOT / "stop").exists() or left < 150:
        _append({"kind": "clips_stop", "before": 0, "left_s": round(left), "need_s": 150})
        return
    _clip(pipeline, stacks)
    _append({"kind": "clips_end", "clips": 1})
    try:
        ident = _identity(pipeline, mesh_device)
    except Exception as exc:  # noqa: BLE001
        ident = {"kind": "identity", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    _append(ident)
    meta = {
        "arm": ARM,
        "commit": (TREE / "COMMIT").read_text().strip(),
        "valid_T": _valid(),
        "arrays": META,
        "plain": json.loads(json.dumps(PLAIN, default=str)),
        "identity": json.loads(json.dumps(ident, default=str)),
    }
    (DUMP / "meta.json").write_text(json.dumps(meta, indent=1))
    PLAIN.clear()
    PLAIN.update(meta["plain"])
    _append(
        {
            "kind": "dump",
            "dir": str(DUMP),
            "arrays": len(META),
            "unread": sorted(k for k, v in META.items() if "unread" in v)[:20],
            "valid_T": meta["valid_T"],
            "enc": {
                k: [META[k].get("shape"), META[k].get("dtype"), META[k].get("sha256")]
                for k in sorted(META)
                if k.startswith("enc")
            },
        }
    )
    for other in CMP:
        _compare(other)
    (ROOT / f"done-{ARM}").write_text("1\n")


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), PARAMS, id="4x8_" + MESH)],
    indirect=["mesh_device", "device_params"],
)
def test_t1891(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
