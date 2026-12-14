"""tt-project/t1893/drive1893.py: fresh-input seconds per stage before the first forward (task 1893).

From task 1842's timing driver (drive1842.py, the one the clean re-times of task 1868 used), with the kit's stage marks
(templates/broker-box/stage_marks.py, copied beside this file on the box). One worker process, one model load, the
clips of a plan file (T1893_PLAN, JSON): {"sets": {name: {"prompt": text or "@file", "first": path, "last": path,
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
MODEL = os.environ.get("T1893_MODEL") or "flash"  # flash | lightx2v (Turbo pipeline + adapter) | erosmax (v1t, two passes)
FLASH = os.environ.get("T1809_FLASH")
ADAPTER = os.environ.get("T1893_ADAPTER")
DEADLINE = float(os.environ.get("T1809_DEADLINE", "0") or 0)
PLAN = json.loads(Path(os.environ["T1893_PLAN"]).read_text())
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
                  r"|reused|presentation|rotary|rope|reference", re.I)
KEPT = []


class Stop(Exception):
    pass


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1893 writes no cache leaf: {cache_dir} is not on the box")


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
    logger.info(f"T1893 FAILED arm {ARM} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1893 TRACE " + text[-3000:])


def _quiet(*args):
    """The kit's quiet.sh (gate, mark start, mark end), outside every timed window; nothing when the job is not quiet."""
    if not QSH:
        return None
    try:
        return subprocess.Popen(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        logger.info(f"T1893 quiet {args}: {exc}")
        return None


def _wait(p, seconds):
    if p is not None:
        try:
            p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            logger.info("T1893 quiet call still runs: not waited for")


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
            raise ValueError(f"T1893_MODEL {MODEL}: flash, lightx2v or erosmax")
        ladder = _serve_ladder(pipeline)
        missing = sm.install(pm, pipeline, mesh_device)
    except Exception as exc:  # noqa: BLE001
        _fail("create_pipeline", exc)
        return
    gate = _quiet("gate")  # waits for a quiet host while the warm clips run
    _append("setup.jsonl", {"kind": "load", "arm": ARM, "mode": MODE, "task": pipeline.task, **_host(),
                            "load_s": round(time.time() - t0, 1), "ladder_near": [r for r in ladder if 71000 < r < 84000],
                            "forwards": FORWARDS, "model": MODEL, "adapter": ADAPTER and os.path.basename(ADAPTER),
                            "request_env": REQ, "tree": os.environ.get("T1809_SHA"), "job": os.environ.get("T1809_JOB"),
                            "marks_missing": missing, "quiet": bool(QSH), "clips": len(PLAN["clips"]),
                            "switches": {k: os.environ[k] for k in SWITCHES if k in os.environ}, "log": KEPT[:40]})
    logger.info(f"T1893 LOAD {time.time() - t0:.1f} s task {pipeline.task} marks missing {missing}")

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
            if _stop_asked():
                raise Stop()

    seen_tokens, seen_seq, seen_rung, exports, need, gated = set(), set(), set(), [], 150.0, False
    for n, clip in enumerate(PLAN["clips"]):
        tag, kind, seed = clip["tag"], clip["kind"], int(clip["seed"])
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            (ROOT / "stopped").write_text(f"before clip {n} ({kind} {tag}): {why}\n")
            logger.info(f"T1893 STOP before clip {n} ({kind} {tag}): {why}")
            break
        timed = tag != "warm"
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
        st.update(open={}, sec={}, start={}, steps=[])
        os.environ.update(REQ)
        st["t1"] = sm.clip_start(bool(clip.get("sync")))
        try:
            pics = _pictures([ins["first"]] + ([] if kind == "i" else [ins["last"]])) if kind != "text" else []
            if MODE == "ref":
                refs = [MiniMaxH3Reference(image=pics[0], anchor="first"), MiniMaxH3Reference(image=pics[1], anchor="last")]
                if kind == "voice":
                    wave_, rate = _voice(ins["voice"])
                    refs.append(MiniMaxH3Reference(audio=wave_, sample_rate=rate))
                result = pipeline(prompt, references=refs, **kw)
            elif kind == "text":
                result = pipeline(prompt, **kw)
            elif kind == "i":  # task 1899: a start picture only
                result = pipeline(prompt, image=pics[0], **kw)
            else:
                result = pipeline(prompt, image=pics[0], last_image=pics[1], **kw)
        except Stop:
            sm.clip_end()
            for k in REQ:
                os.environ.pop(k, None)
            (ROOT / "stopped").write_text(f"inside clip {n} ({kind} {tag}): stop asked\n")
            break
        except Exception as exc:  # noqa: BLE001
            sm.clip_end()
            _fail(f"pipeline call, clip {n} ({kind} {tag}, seed {seed})", exc)
            return
        wall = time.perf_counter() - st["t1"]
        marks = sm.clip_end()
        for k in REQ:
            os.environ.pop(k, None)
        load_end = round(os.getloadavg()[0], 1)
        if timed:
            _wait(_quiet("mark", "end"), 20)
        need = wall * 1.3 + 12.0 if n else 30.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = pipeline.last_seq_len
        seq = [int(seq.logical), int(seq.padded)]
        row = {"kind": kind, "tag": tag, "set": clip["set"], "seed": seed, "n": n, "arm": ARM, "mode": MODE, "model": MODEL,
               "job": os.environ.get("T1809_JOB"), "wall_s": round(wall, 3), "pre1_s": marks["pre1_s"],
               "sections_s": {k: round(v, 3) for k, v in st["sec"].items()}, "section_start_s": dict(st["start"]),
               "step_end_s": [round(v, 3) for v in st["steps"]], "fwd_start_s": marks["fwd_start_s"], "sync": marks["sync"],
               "seq": seq, "new_seq": seq[0] not in seen_seq, "new_rung": seq[1] not in seen_rung,
               "tokens": tokens, "new_tokens": tokens not in seen_tokens, "prompt_chars": len(prompt),
               "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
               "sha": hashlib.blake2b(frames.tobytes(), digest_size=10).hexdigest(), **host, "load1_end": load_end,
               "marks_pre": marks["pre"], "marks_all": marks["all"], "log": KEPT[:60]}
        seen_tokens.add(tokens)
        seen_seq.add(seq[0])
        seen_rung.add(seq[1])
        _append("results.jsonl", row)
        short = {k: row[k] for k in ("kind", "tag", "seed", "wall_s", "pre1_s", "sections_s", "step_end_s", "seq", "tokens",
                                     "new_tokens", "load1", "load1_end", "sha")}
        logger.info(f"T1893 ROW {json.dumps(short)[:900]}")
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
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"t1893-{os.getpid()}-{kind}-{tag}.mp4")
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
        logger.info(f"T1893 ROW {json.dumps(row)}")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1899(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
