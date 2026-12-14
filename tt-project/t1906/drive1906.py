"""tt-project/t1906/drive1906.py: task 1901's driver (tt-project/t1901/drive1901.py) for task 1906, which runs it once
per device parameter set inside one broker job (box/r1906.sh). Two changes: the memory rows also read the L1 and L1_SMALL
views, and the seconds the first clip of a process must have left come from T1906_FIRST_NEED (150 when unset).
The rest is task 1901's text:

tt-project/t1901/drive1901.py: job kinds alternated in one process (task 1901): does a first + last job pay the
first-of-kind cost again after each text job, and what is freed or built again.

Task 1893's driver (drive1893.py) with watches of its own, all on the driver's side: the count of compiled programs
(mesh_device.num_program_cache_entries) at the clip start, at the first forward, after each forward and at the end,
and per stage mark; each weight load (cache.load_model), each weight free (Module.deallocate_weights, the outermost
call), each trace release, with its offset in the clip; which modules are loaded before and after the clip; device
memory (DRAM and trace region, ttnn.get_memory_view) before and after the clip, outside the timed window.

From task 1842's timing driver (drive1842.py, the one the clean re-times of task 1868 used), with the kit's stage marks
(templates/broker-box/stage_marks.py, copied beside this file on the box). One worker process, one model load, the
clips of a plan file (T1901_PLAN, JSON): {"sets": {name: {"prompt": text or "@file", "first": path, "last": path,
"voice": path}}, "clips": [{"kind": "text|fl|voice", "tag": ..., "set": name, "seed": n, "sync": 0|1, "export": 0|1}]}.
Each clip reads its own inputs inside its timed window (pictures and voice from their files, as a request would).
Tags: warm (the kit's warm clips, no quiet mark), warm_timed and warm_sync (seen inputs, syncs off / on: the price of
the syncs), fresh (inputs this process has not seen), repeat and repeat2 (the same job again: the prompt cache gives
its rows from the third run, the keyframe cache from the second), fresh_len (new prompt text of a token count already
seen), fresh_nosync (other new inputs, syncs off: the true fresh total), fresh_voice (a new voice alone).
No model code is changed and no cache leaf is written. Rows go to results.jsonl in T1809_ROOT; fresh_rows.py reads them.
"""
import glob
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401 (must load before the pipeline modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_marks as sm  # noqa: E402

ROOT = Path(os.environ["T1809_ROOT"])
ARM = os.environ["T1809_ARM"]
MODE = os.environ["T1809_MODE"]  # fl: the t2va worker (text and first + last); ref: the ref2va worker (voice)
MODEL = os.environ.get("T1901_MODEL") or "flash"  # flash | lightx2v (Turbo pipeline + adapter) | erosmax (v1t, two passes)
FLASH = os.environ.get("T1809_FLASH")
ADAPTER = os.environ.get("T1901_ADAPTER")
DEADLINE = float(os.environ.get("T1809_DEADLINE", "0") or 0)
PLAN = json.loads(Path(os.environ["T1901_PLAN"]).read_text())
QSH = os.environ.get("QUIET_SH")
# request keys of the plan (serving sets them per request): set for each pipeline call, gone at load
REQ = {str(k): str(v) for k, v in (PLAN.get("request_env") or {}).items()}
for _k in REQ:
    os.environ.pop(_k, None)
W, H = 1344, 768
FRAMES = 243
FORWARDS = int(os.environ.get("T1809_FORWARDS") or pf.FLASH_DEFAULT_FORWARDS)
SWITCHES = ("MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "MINIMAX_H3_LOWRES_STEPS",
            "H3_SOL_ATTN", "MINIMAX_H3_AUDIO_T_SHARD", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_KEYFRAME_REUSE",
            "MINIMAX_H3_REFERENCE_ROWS_KEPT", "H3_TRANSFORMER_LAYOUT", "H3_TRANSFORMER_FILE", "H3_VAE_TILE_OVERLAP",
            "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_FF_UP_MM_FIDELITY",
            "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_LOWRES_UPSCALER")
KEEP = re.compile(r"packed sequence|denoise breakdown|adaLN|audio enc|encoder|recaptur|trace|prompt encode|keyframe encode"
                  r"|reused|presentation|rotary|rope|reference|evict|dealloc|residen|programs|captur|load", re.I)
KEPT = []
WATCH = {"on": False, "t1": 0.0, "depth": 0, "mesh": None, "loads": [], "frees": [], "traces": [], "marks": {},
         "fwd1": None, "steps": []}


class Stop(Exception):
    pass


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1901 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _aiclk():
    """The chips' clock in MHz from the driver's sysfs files, now: [lowest, highest, chips read]."""
    v = []
    for f in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            v.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(v), max(v), len(v)] if v else None


def _host():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {"pid": os.getpid(), "load1": round(os.getloadavg()[0], 1), "aiclk": _aiclk(),
            "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1)}


def _stop_asked():
    return (ROOT / "stop").exists()


def _serve_ladder(pipeline):
    """The serving project's rung rule (from tt-project/t1761/drive_da1761.py): rungs every 2048 rows."""
    ladder, sp = pipeline.bucket_ladder, pipeline.sp_factor
    step = 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


def _fail(where, exc):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (ROOT / "error.txt").write_text(f"{where}\n{text}")
    _append("results.jsonl", {"kind": "error", "arm": ARM, "where": where,
                              "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "log": KEPT[-12:]})
    (ROOT / "failed").write_text(f"{where}\n")
    logger.info(f"T1901 FAILED arm {ARM} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1901 TRACE " + text[-3000:])


def _quiet(*args):
    """The kit's quiet.sh (gate, mark start, mark end), outside every timed window; nothing when the job is not quiet."""
    if not QSH:
        return None
    try:
        return subprocess.Popen(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        logger.info(f"T1901 quiet {args}: {exc}")
        return None


def _wait(p, seconds):
    if p is not None:
        try:
            p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            logger.info("T1901 quiet call still runs: not waited for")


def _programs():
    return int(WATCH["mesh"].num_program_cache_entries())


def _traces_live():
    """Captured traces alive on all chips together (the tracer's own count), or None."""
    try:
        from models.tt_dit.utils.tracing import Tracer

        return int(sum(Tracer._traces_live.values()))
    except Exception:  # noqa: BLE001
        return None


def _sha(path, digest="sha256"):
    h = hashlib.new(digest)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _hashes():
    """What this process runs, by sha256: the native libraries it has mapped from the build, the driver files, the
    plan's inputs, and the weights manifest made at staging (weights.json beside the driver: checked here by size and
    mtime only, 85 GB is not hashed inside a device job)."""
    t, here, out = time.perf_counter(), Path(__file__).resolve().parent, {}
    build, libs, other = os.environ.get("TT_METAL_HOME", "-"), {}, []
    try:
        mapped = sorted({ln.split(None, 5)[5].strip() for ln in open("/proc/self/maps") if ln.count(" ") >= 5
                         and re.search(r"\.so(\.|$)", ln.strip())})
        for path in mapped:
            if not os.path.isfile(path):
                continue
            stat = os.stat(path)
            if path.startswith(build):
                libs[path[len(build):].lstrip("/")] = {"sha256": _sha(path), "mib": round(stat.st_size / 2**20, 1)}
            else:
                other.append(f"{path} {stat.st_size} {stat.st_mtime_ns}")
        out["libs_build"] = libs
        out["libs_other"] = {"count": len(other), "names_sizes_mtimes_sha256": hashlib.sha256("\n".join(other).encode()).hexdigest()}
    except Exception as exc:  # noqa: BLE001
        out["libs_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    out["driver"] = {f.name: _sha(f) for f in (Path(__file__), Path(sm.__file__), Path(os.environ["T1901_PLAN"]))}
    inputs = {}
    for name, ins in PLAN["sets"].items():
        row = {"prompt_sha256": hashlib.sha256(_text(ins["prompt"]).encode()).hexdigest()}
        for key in ("first", "last", "voice"):
            if ins.get(key):
                row[f"{key}_sha256"] = _sha(ins[key])
        inputs[name] = row
    out["inputs"] = inputs
    try:
        manifest = json.loads((here / "weights.json").read_text())
        changed = [w["path"] for w in manifest["files"] if not os.path.isfile(w["path"])
                   or (os.stat(w["path"]).st_size, os.stat(w["path"]).st_mtime_ns) != (w["size"], w["mtime_ns"])]
        out["weights"] = {"manifest_sha256": _sha(here / "weights.json"), "files": len(manifest["files"]),
                          "gib": round(sum(w["size"] for w in manifest["files"]) / 2**30, 1), "hashed_at": manifest.get("at"),
                          "changed_since": changed[:20]}
    except Exception as exc:  # noqa: BLE001
        out["weights"] = f"no manifest check: {type(exc).__name__}: {str(exc)[:120]}"
    out["seeds"] = sorted({int(c["seed"]) for c in PLAN["clips"]})
    out["hash_s"] = round(time.perf_counter() - t, 2)
    return out


def _rec(key, label, fn, top_only=False):
    """Record a call of `fn` inside a clip: what, offset in the clip, seconds, programs compiled inside it."""

    def wrapped(*a, **k):
        if not WATCH["on"] or (top_only and WATCH["depth"]):
            return fn(*a, **k)
        try:
            what = label(*a, **k)
        except Exception:  # noqa: BLE001 (a label only)
            what = "?"
        if what is None:
            return fn(*a, **k)
        t, before, live = time.perf_counter(), _programs(), _traces_live()
        WATCH["depth"] += int(top_only)
        try:
            return fn(*a, **k)
        finally:
            WATCH["depth"] -= int(top_only)
            WATCH[key].append({"what": what, "at_s": round(t - WATCH["t1"], 3), "s": round(time.perf_counter() - t, 3),
                               "programs": _programs() - before, "traces_live": [live, _traces_live()]})

    return wrapped


def _watch(mesh_device):
    """Before the pipeline is built: the residency binds `release_traces` when it registers a module."""
    from models.tt_dit.layers.module import Module

    WATCH["mesh"] = mesh_device
    cache.load_model = _rec("loads", lambda module, *a, **k: type(module).__name__, cache.load_model)
    Module.deallocate_weights = _rec(
        "frees", lambda self: type(self).__name__ if self.is_loaded() else None, Module.deallocate_weights, top_only=True)
    for name in ("release_traces", "_release_denoise_traces"):
        for cls in pf.MiniMaxH3FlashPipeline.__mro__:
            if name in cls.__dict__:
                setattr(cls, name, _rec("traces", lambda *a, name=name, **k: name, cls.__dict__[name]))
                break
    inner = sm.mark

    def counted(name, fn, sync=False):  # the kit's stage mark, plus the programs compiled inside it
        marked = inner(name, fn, sync)

        def wrapped(*a, **k):
            if not WATCH["on"]:
                return marked(*a, **k)
            before = _programs()
            try:
                return marked(*a, **k)
            finally:
                new = _programs() - before
                if new:
                    WATCH["marks"][name] = WATCH["marks"].get(name, 0) + new

        wrapped.stage_mark = True
        return wrapped

    sm.mark = counted


def _first_forward_programs(pipeline):
    inner = getattr(pipeline, "_before_step", None)
    if not callable(inner):
        return

    def before_step(*a, **k):
        if WATCH["on"] and WATCH["fwd1"] is None:
            WATCH["fwd1"] = _programs()
        return inner(*a, **k)

    pipeline._before_step = before_step


def _loaded(pipeline):
    """Module name -> loaded, for every module the pipeline's residency knows."""
    out = {}
    try:
        for module in pipeline.residency._entries:
            name = type(module).__name__
            while name in out:
                name += "'"
            out[name] = bool(module.is_loaded())
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
    return out


def _device_memory(mesh_device):
    """MiB per bank as ttnn.get_memory_view gives them for the mesh: DRAM free and largest free block, trace region used."""
    out = {}
    for label, kind in (("dram", "DRAM"), ("trace", "TRACE"), ("l1", "L1"), ("l1_small", "L1_SMALL")):
        try:
            view = ttnn.get_memory_view(mesh_device, getattr(ttnn.BufferType, kind))
            out[label] = {key: round(getattr(view, attr) / 2**20, 1) for key, attr in (
                ("used_mib", "total_bytes_allocated_per_bank"), ("free_mib", "total_bytes_free_per_bank"),
                ("largest_free_mib", "largest_contiguous_bytes_free_per_bank")) if hasattr(view, attr)}
        except Exception as exc:  # noqa: BLE001
            out[label] = f"{type(exc).__name__}: {str(exc)[:80]}"
    return out


def _text(spec):
    parts = spec if isinstance(spec, list) else [spec]
    return " ".join(Path(p[1:]).read_text().strip() if p.startswith("@") else p for p in parts)


_pictures = sm.mark("read_pictures", lambda paths: [Image.open(p).convert("RGB") for p in paths])
_voice = sm.mark("read_voice", lambda path: decode_reference_audio(str(path)))


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    for f in ("stop", "stopped", "done", "failed"):
        (ROOT / f).unlink(missing_ok=True)
    task = "ref2va" if MODE == "ref" else "t2va"
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]), filter=lambda r: bool(KEEP.search(r["message"])),
               format="{message}")
    t0 = time.time()
    try:
        _watch(mesh_device)
        if MODEL == "flash":
            pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
                mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task=task,
                dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=FLASH)
        elif MODEL == "lightx2v":  # as served: the first + last adapter on the base weights, task t2va
            from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

            pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
                mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task=task, dit_fsdp=False, vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0)
        elif MODEL == "erosmax":  # the weights file and its load keys come from the job's environment
            pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
                mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task=task, vae_output_type="yuv420", warmup=False)
        else:
            raise ValueError(f"T1901_MODEL {MODEL}: flash, lightx2v or erosmax")
        ladder = _serve_ladder(pipeline)
        missing = sm.install(pm, pipeline, mesh_device)
        _first_forward_programs(pipeline)
    except Exception as exc:  # noqa: BLE001
        _fail("create_pipeline", exc)
        return
    try:
        hashes = _hashes()
    except Exception as exc:  # noqa: BLE001 (a record only: the clips still run)
        hashes = {"error": f"{type(exc).__name__}: {str(exc)[:200]}", "inputs": {}}
    logger.info(f"T1901 HASH {json.dumps({k: v for k, v in hashes.items() if k != 'inputs'})[:1500]}")
    gate = _quiet("gate")  # waits for a quiet host while the warm clips run
    _append("setup.jsonl", {"kind": "load", "arm": ARM, "mode": MODE, "task": pipeline.task, **_host(),
                            "load_s": round(time.time() - t0, 1), "ladder_near": [r for r in ladder if 71000 < r < 84000],
                            "forwards": FORWARDS, "model": MODEL, "adapter": ADAPTER and os.path.basename(ADAPTER),
                            "request_env": REQ, "tree": os.environ.get("T1809_SHA"), "job": os.environ.get("T1809_JOB"),
                            "marks_missing": missing, "quiet": bool(QSH), "clips": len(PLAN["clips"]), "hashes": hashes,
                            "switches": {k: os.environ[k] for k in SWITCHES if k in os.environ}, "log": KEPT[:40]})
    logger.info(f"T1901 LOAD {time.time() - t0:.1f} s task {pipeline.task} marks missing {missing}")

    st = {"sec": {}, "open": {}, "start": {}, "steps": [], "t1": 0.0}

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            st["open"][ev.name] = now
            st["start"].setdefault(ev.name, round(now - st["t1"], 4))
        elif kind == "SectionEnd":
            st["sec"][ev.name] = st["sec"].get(ev.name, 0.0) + now - st["open"].pop(ev.name, now)
        elif kind == "DenoiseStep":
            st["steps"].append(now - st["t1"])
            WATCH["steps"].append(_programs())
            if _stop_asked():
                raise Stop()

    seen_tokens, seen_seq, seen_rung, exports, need, gated = set(), set(), set(), [], float(os.environ.get("T1906_FIRST_NEED", "150")), False
    for n, clip in enumerate(PLAN["clips"]):
        tag, kind, seed = clip["tag"], clip["kind"], int(clip["seed"])
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            (ROOT / "stopped").write_text(f"before clip {n} ({kind} {tag}): {why}\n")
            logger.info(f"T1901 STOP before clip {n} ({kind} {tag}): {why}")
            break
        timed = tag != "warm" and not clip.get("ungated")  # ungated: the first clip of the process, no wait before it
        if timed and not gated:
            _wait(gate, 200)
            gated = True
        ins = PLAN["sets"][clip["set"]]
        prompt = _text(ins["prompt"])
        try:
            tokens = len(pipeline.tokenizer(prompt)["input_ids"])
        except Exception:  # noqa: BLE001 (the count is a label only)
            tokens = None
        del KEPT[:]
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES, height=H, width=W)
        if timed:
            _wait(_quiet("mark", "start"), 20)
        host = _host()
        mem0, loaded0, p0, live0 = _device_memory(mesh_device), _loaded(pipeline), _programs(), _traces_live()
        st.update(open={}, sec={}, start={}, steps=[])
        WATCH.update(loads=[], frees=[], traces=[], marks={}, fwd1=None, steps=[], depth=0)
        os.environ.update(REQ)
        st["t1"] = sm.clip_start(bool(clip.get("sync")))
        WATCH.update(t1=st["t1"], on=True)
        try:
            pics = _pictures([ins["first"], ins["last"]]) if kind != "text" else []
            if MODE == "ref":
                refs = [MiniMaxH3Reference(image=pics[0], anchor="first"), MiniMaxH3Reference(image=pics[1], anchor="last")]
                if kind == "voice":
                    wave_, rate = _voice(ins["voice"])
                    refs.append(MiniMaxH3Reference(audio=wave_, sample_rate=rate))
                result = pipeline(prompt, references=refs, **kw)
            elif kind == "text":
                result = pipeline(prompt, **kw)
            else:
                result = pipeline(prompt, image=pics[0], last_image=pics[1], **kw)
        except Stop:
            WATCH["on"] = False
            sm.clip_end()
            for k in REQ:
                os.environ.pop(k, None)
            (ROOT / "stopped").write_text(f"inside clip {n} ({kind} {tag}): stop asked\n")
            break
        except Exception as exc:  # noqa: BLE001
            WATCH["on"] = False
            sm.clip_end()
            _fail(f"pipeline call, clip {n} ({kind} {tag}, seed {seed})", exc)
            return
        wall = time.perf_counter() - st["t1"]
        WATCH["on"] = False
        p1 = _programs()
        marks = sm.clip_end()
        fwd1 = p1 if WATCH["fwd1"] is None else WATCH["fwd1"]
        steps_p = WATCH["steps"]
        watch = {"programs": {"start": p0, "end": p1, "new": p1 - p0, "new_before_fwd1": fwd1 - p0,
                              "new_per_forward": [b - a for a, b in zip([fwd1, *steps_p], steps_p)],
                              "new_after_forwards": p1 - (steps_p[-1] if steps_p else fwd1),
                              "by_mark": dict(WATCH["marks"])},
                 "loads": WATCH["loads"][:40], "frees": WATCH["frees"][:40], "trace_releases": WATCH["traces"][:40],
                 "traces_live": [live0, _traces_live()], "loaded_before": loaded0, "loaded_after": _loaded(pipeline),
                 "device_mem_before": mem0, "device_mem_after": _device_memory(mesh_device)}
        for k in REQ:
            os.environ.pop(k, None)
        load_end = round(os.getloadavg()[0], 1)
        if timed:
            _wait(_quiet("mark", "end"), 20)
        need = wall * 1.3 + 12.0 if n else 30.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        try:
            sound = np.ascontiguousarray(np.asarray(result.audio))
            sound_sha = hashlib.blake2b(sound.tobytes(), digest_size=10).hexdigest()
            sound_shape = [list(sound.shape), str(sound.dtype), int(result.sampling_rate)]
        except Exception as exc:  # noqa: BLE001
            sound_sha, sound_shape = f"{type(exc).__name__}: {str(exc)[:80]}", None
        seq = pipeline.last_seq_len
        seq = [int(seq.logical), int(seq.padded)]
        row = {"kind": kind, "tag": tag, "set": clip["set"], "seed": seed, "n": n, "arm": ARM, "mode": MODE, "model": MODEL,
               "job": os.environ.get("T1809_JOB"), "wall_s": round(wall, 3), "pre1_s": marks["pre1_s"],
               "sections_s": {k: round(v, 3) for k, v in st["sec"].items()}, "section_start_s": dict(st["start"]),
               "step_end_s": [round(v, 3) for v in st["steps"]], "fwd_start_s": marks["fwd_start_s"], "sync": marks["sync"],
               "seq": seq, "new_seq": seq[0] not in seen_seq, "new_rung": seq[1] not in seen_rung,
               "tokens": tokens, "new_tokens": tokens not in seen_tokens, "prompt_chars": len(prompt),
               "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
               "sha": hashlib.blake2b(frames.tobytes(), digest_size=10).hexdigest(), "frames_shape": list(frames.shape),
               "sound_sha": sound_sha, "sound_shape": sound_shape, "inputs": hashes.get("inputs", {}).get(clip["set"]),
               **host, "load1_end": load_end,
               "marks_pre": marks["pre"], "marks_all": marks["all"], "watch": watch, "log": KEPT[:80]}
        seen_tokens.add(tokens)
        seen_seq.add(seq[0])
        seen_rung.add(seq[1])
        _append("results.jsonl", row)
        short = {k: row[k] for k in ("kind", "tag", "seed", "wall_s", "pre1_s", "sections_s", "step_end_s", "seq", "tokens",
                                     "new_tokens", "load1", "load1_end", "sha", "sound_sha")}
        logger.info(f"T1901 ROW {json.dumps(short)[:900]}")
        logger.info(f"T1901 WATCH {kind} {tag} " + json.dumps({k: watch[k] for k in ("programs", "loads", "frees",
                                                                                    "trace_releases", "traces_live")})[:1500])
        if clip.get("export"):
            exports.append((kind, tag, frames, result.audio, result.sampling_rate))
        del frames, result
    else:
        (ROOT / "done").write_text("all clips\n")
    # the export step of a served job (host, after the clip): timed here, after the clips, so it loads no timed clip
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    for kind, tag, frames, audio, rate in exports:
        if DEADLINE and DEADLINE + 20 - time.time() < 10:
            break
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"t1901-{os.getpid()}-{kind}-{tag}.mp4")
        try:
            t = time.perf_counter()
            export_video_audio_yuv(frames, path, fps=24, audio=Audio(waveform=audio[0], sampling_rate=rate))
            row = {"kind": "export", "of": kind, "tag": tag, "export_s": round(time.perf_counter() - t, 3),
                   "mp4_mb": round(os.path.getsize(path) / 2**20, 2), "load1": round(os.getloadavg()[0], 1)}
        except Exception as exc:  # noqa: BLE001
            row = {"kind": "export", "of": kind, "tag": tag, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        finally:
            if os.path.exists(path):
                os.unlink(path)
        _append("results.jsonl", row)
        logger.info(f"T1901 ROW {json.dumps(row)}")


_MESHES = GALAXY_MESHES[:1]
if os.environ.get("T1901_MESH") == "serving":
    # The second arm: the serving worker's device parameters (as task 1891's job g4): the fabric's default packet payload
    # (4352 B; the tree's test row asks for 8192 B), l1_small_size 32768 (the row: 65536), its 640 MiB trace region.
    from models.tt_dit.utils.test import ring_params

    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]
elif os.environ.get("T1901_MESH") == "proposed":
    # The set the serving project proposed for H3 (its note 1ade5085a29d15d0): the tree's 4x8 row (FABRIC_1D_RING, 8192 B
    # payload, l1_small 65536) with serving's 640 MiB trace region: the tree's own `4x8_audio_trace` row.
    _MESHES = [pytest.param((4, 8), {**GALAXY_MESHES[0].values[1], "trace_region_size": 640 << 20}, id="4x8_proposed")]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1901(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
