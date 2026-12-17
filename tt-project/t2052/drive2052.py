# t2052 driver (from tt-project/t1809/drive1809.py): Flash's balanced pins on the 10 s 1344x768 voice and sheet forms.
# 243 frames, start + last pictures, 6 forwards, seeds T2052_SEEDS behind two untimed clips of seed 41.
# One process is one arm of one cell (the pins are read when the model is built):
#   arm served: MINIMAX_H3_FLASH_VOICE_PINS=0 (the job script sets it), the tree's floor table as served
#   arm pins:   the key unset: the balanced pins at 79872 for this 6-forward cell
# Both arms: task ref2va, cell voice (voice reference) or cell pics (the picture sheet). Each timed row carries what
# tt-project/harness/bin/fasth3_ab.py reads (wall_s, sections_s, step_end_s, log), what the tree did to the pins
# (pin_calls) and the clip set against the other arm's clip of the same noise (T2052_CMP: name=folder ...).
# Env: T2052_ROOT, T2052_IN, T2052_ARM, T2052_CELL, T2052_FLASH, T2052_DEADLINE, T2052_CMP, T2052_SEEDS.
import hashlib
import json
import os
import re
import signal
import time
import traceback
import wave as wavelib
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.pipelines.minimax_h3.conditioning import keyframe_condition_noise
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T2052_ROOT"])
IN = Path(os.environ["T2052_IN"])
ARM = os.environ["T2052_ARM"]
CELL = os.environ["T2052_CELL"]
MODE = "ref"
FLASH = os.environ["T2052_FLASH"]
DEADLINE = float(os.environ.get("T2052_DEADLINE", "0") or 0)
CMP = dict(item.split("=", 1) for item in os.environ.get("T2052_CMP", "").split())
assert CELL in ("voice", "pics") and ARM in ("served", "pins"), (CELL, ARM)
assert (os.environ.get("MINIMAX_H3_FLASH_VOICE_PINS") == "0") == (ARM == "served"), (
    ARM,
    os.environ.get("MINIMAX_H3_FLASH_VOICE_PINS"),
)
N_ANCHOR = 2
SEEDS = [int(v) for v in os.environ.get("T2052_SEEDS", "42,43,44,52").split(",")]
WARM = [41, 41]
SHEET_SEED_ADD = 3000003
W, H = 1344, 768
FRAMES = 243
FORWARDS = int(os.environ.get("T2052_FORWARDS") or pf.FLASH_DEFAULT_FORWARDS)
REF_RUNG = 79872
REF_KEY = ("ref2va", 4, 8)
KEEP = re.compile(
    r"packed sequence|denoise breakdown|tile-row|adaLN|VAE decode profile|device \(dispatch\)|blend\s"
    r"|audio enc|audio dec|encoder|recaptur|trace|floor|pins",
    re.I,
)
KEPT = []
NOISE = {}
NOW = {"seed": None}


class Stop(Exception):
    pass


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    """Same start noise for the cell and its twin, as tt-project/t1793/drive1793.py draws it."""
    shapes = tuple(tuple(int(v) for v in s) for s in (kw.get("condition_latent_shapes") or ()))
    facts = {}
    if MODE == "ref" and len(shapes) > N_ANCHOR:
        n = N_ANCHOR
        frame = (1, int(kw["latent_height"]), int(kw["latent_width"]))
        assert CELL == "pics" and len(shapes) == n + 1 and all(s == frame for s in shapes[-n:]), (shapes, frame)
        want = _orig_draw(torch.Generator().manual_seed(0), **kw)[0].shape
        base, video, audio = _orig_draw(generator, **{**kw, "condition_latent_shapes": shapes[-n:]})
        g2 = torch.Generator().manual_seed(int(NOW["seed"]) + SHEET_SEED_ADD)
        sheet = keyframe_condition_noise(shapes[:-n], kw["latent_channels"], kw["patch_size"], generator=g2)
        cond = torch.cat([sheet, base])
        assert cond.shape == want, (cond.shape, want)
        facts.update(cond_anchor=_sha(base), sheet=_sha(sheet))
        out = (cond, video, audio)
    else:
        out = _orig_draw(generator, **kw)
        facts.update(cond_anchor=_sha(out[0]) if out[0] is not None else None)
    facts.update(video=_sha(out[1]), audio=_sha(out[2]))
    NOISE.clear()
    NOISE.update(facts)
    return out


pm.draw_request_latents = _draw


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2052 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf

POINTS = []


def _install_probe():
    from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm

    orig = tm.MiniMaxH3Transformer3DModel.set_balanced_rows_pins

    def probe(self, on, floor_free=False):
        POINTS.append([bool(on), bool(floor_free)])
        return orig(self, on, floor_free)

    tm.MiniMaxH3Transformer3DModel.set_balanced_rows_pins = probe


_install_probe()


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _host():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "pid": os.getpid(),
        "load1": round(os.getloadavg()[0], 1),
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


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
    _append(
        "results.jsonl",
        {
            "kind": "error",
            "arm": ARM,
            "where": where,
            "error": f"{type(exc).__name__}: {str(exc)[:1500]}",
            "log": KEPT[-12:],
        },
    )
    (ROOT / "failed").write_text(f"{where}\n")
    logger.info(f"T2052 FAILED arm {ARM} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T2052 TRACE " + text[-3000:])


def _sound(result, d):
    audio = getattr(result, "audio", None)
    if audio is None:
        return None, {"audio": None}
    wave = audio[0] if isinstance(audio, (list, tuple)) or getattr(audio, "ndim", 0) == 3 else audio
    a = np.asarray(
        torch.as_tensor(np.asarray(wave.detach().cpu()) if hasattr(wave, "detach") else np.asarray(wave)).float()
    )
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] > 8:
        a = a.T
    a = a.astype(np.float32)
    rate = int(getattr(result, "sampling_rate", 0) or 0)
    np.save(d / "audio.npy", a)
    if rate > 0 and a.size:
        pcm = (np.clip(np.nan_to_num(a), -1.0, 1.0) * 32767.0).astype("<i2").T
        with wavelib.open(str(d / "audio.wav"), "wb") as f:
            f.setnchannels(pcm.shape[1])
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes(np.ascontiguousarray(pcm).tobytes())
    return a, _sound_facts(a) | {"rate": rate}


def _sound_facts(a):
    return {
        "shape": list(a.shape),
        "peak": round(float(np.abs(a).max()), 4),
        "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12)), 2),
        "clipped": round(float((np.abs(a) >= 0.999).mean()), 6),
        "finite": bool(np.isfinite(a).all()),
    }


def _against(frames, sound, seed):
    """This clip against each earlier clip of the same noise: the picture by hash and by pixel, the sound by sample."""
    out = {}
    for name, folder in CMP.items():
        d = Path(folder) / f"s{seed}"
        if not (d / "frames.yuv").exists():
            out[name] = None
            continue
        other = np.memmap(d / "frames.yuv", dtype=np.uint8, mode="r")
        row = {"bytes": [int(frames.size), int(other.size)]}
        if other.size == frames.size:
            other = other.reshape(frames.shape)
            worst, total, top, sq = 0.0, 0.0, 0, 0.0
            for i in range(frames.shape[0]):
                diff = np.abs(frames[i].astype(np.int16) - other[i].astype(np.int16))
                total += float(diff.sum())
                top = max(top, int(diff.max()))
                worst = max(worst, float(diff.mean()))
                sq += float((diff[:H].astype(np.float64) ** 2).sum())
            mse = sq / (frames.shape[0] * H * W)
            row.update(
                same=top == 0,
                max=top,
                mean=round(total / frames.size, 5),
                worst_frame_mean=round(worst, 5),
                psnr_y=None if mse == 0 else round(float(10 * np.log10(255.0**2 / mse)), 2),
            )
        if sound is not None and (d / "audio.npy").exists():
            b = np.load(d / "audio.npy")
            row["sound"] = {"shape": list(b.shape)}
            if b.shape == sound.shape:
                x, y = sound.astype(np.float64).ravel(), b.astype(np.float64).ravel()
                row["sound"] = {
                    "same": bool(np.array_equal(sound, b)),
                    "max": round(float(np.abs(x - y).max()), 6),
                    "cos": round(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)), 6),
                    "other": _sound_facts(b),
                }
        out[name] = row
    return out


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    todo = [s for s in SEEDS if not (ROOT / f"s{s}" / "done").exists()]
    if not todo:
        (ROOT / "done").write_text("all seeds\n")
        return
    prompt = (IN / "prompt.txt").read_text().strip()
    first = Image.open(IN / "first.png").convert("RGB")
    last = Image.open(IN / "last.png").convert("RGB")
    assert first.size == (W, H) and last.size == (W, H), (first.size, last.size)
    refs = None
    if MODE == "ref":
        anchors = [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]
        if CELL == "voice":
            wave_, rate = decode_reference_audio(str(IN / "voice.wav"))
            refs = anchors + [MiniMaxH3Reference(audio=wave_, sample_rate=rate)]
        else:
            sheet = Image.open(IN / "sheet.png").convert("RGB")
            assert sheet.size == (W, H), sheet.size
            refs = [MiniMaxH3Reference(image=sheet)] + anchors
    task = "ref2va" if MODE == "ref" else "t2va"
    logger.add(
        lambda m: KEPT.append(str(m).strip()[-300:]),
        filter=lambda r: bool(KEEP.search(r["message"])),
        format="{message}",
    )
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
            task=task,
            dit_fsdp=False,
            vae_output_type="yuv420",
            warmup=False,
            flash_path=FLASH,
        )
        ladder = _serve_ladder(pipeline)
    except Exception as exc:  # noqa: BLE001 (the row of an arm that raises is its error)
        _fail("create_pipeline", exc)
        return
    setup = {
        "kind": "load",
        "arm": ARM,
        "cell": CELL,
        "mode": MODE,
        "task": pipeline.task,
        "load_s": round(time.time() - t0, 1),
        "ladder_near": [r for r in ladder if 73000 < r < 84000],
        "floor_rungs": list(pipeline._table_floor_rungs()),
        "pin_rows": sorted(pipeline._balanced_pin_rows()),
        "pins_only": sorted(pipeline._pins_only_rows()),
        "pins_key": os.environ.get("MINIMAX_H3_FLASH_VOICE_PINS"),
        "floor_flag": os.environ.get(pf.TABLE_FLOOR_FLAG),
        "forwards": FORWARDS,
        "tree": os.environ.get("T2052_SHA"),
        "log": KEPT[:40],
    }
    _append("setup.jsonl", setup)
    logger.info(f"T2052 loaded: {json.dumps(setup, default=str)[:1500]}")
    st = {}

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            st["open"][ev.name] = now
        elif kind == "SectionEnd":
            st["sec"][ev.name] = st["sec"].get(ev.name, 0.0) + now - st["open"].pop(ev.name, now)
        elif kind == "DenoiseStep":
            st["steps"].append(now - st["open"].get("denoising", st["t1"]))
            if _stop_asked():
                raise Stop()

    need = 150.0
    for n, seed in enumerate(WARM + todo):
        warm = n < len(WARM)
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T2052 stops before seed {seed}: {why}")
            (ROOT / "stopped").write_text(f"before seed {seed}: {why}\n")
            return
        del KEPT[:]
        del POINTS[:]
        NOISE.clear()
        NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES, height=H, width=W)
        host = _host()
        st.update(open={}, sec={}, steps=[], t1=time.perf_counter())
        try:
            if MODE == "ref":
                result = pipeline(prompt, references=refs, **kw)
            else:
                result = pipeline(prompt, image=first, last_image=last, **kw)
        except Stop:
            (ROOT / "stopped").write_text(f"in seed {seed} after {len(st['steps'])} forwards\n")
            return
        except Exception as exc:  # noqa: BLE001
            _fail(f"pipeline call, seed {seed}, clip {n} of the process", exc)
            return
        wall = time.perf_counter() - st["t1"]
        need = wall * 1.3 + 12.0 if n else 30.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = pipeline.last_seq_len
        row = {
            "kind": "warm" if warm else "timed",
            "arm": ARM,
            "seed": seed,
            "job": os.environ.get("T2052_JOB"),
            "wall_s": round(wall, 3),
            "sections_s": {k: round(v, 3) for k, v in st["sec"].items()},
            "step_end_s": [round(v, 3) for v in st["steps"]],
            "seq": [int(seq.logical), int(seq.padded)],
            "noise": dict(NOISE),
            "pin_calls": [list(p) for p in POINTS][:12],
            "log": KEPT[:60],
            **host,
        }
        if not warm:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            d = ROOT / f"s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            row["sha"] = hashlib.sha256(frames.tobytes()).hexdigest()[:20]
            frames.tofile(d / "frames.yuv")  # stays on the box
            sound, row["sound"] = _sound(result, d)
            row["against"] = _against(frames, sound, seed)
            _append("results.jsonl", row)
            (d / "done").write_text("ok\n")
        else:
            _append("results.jsonl", row)
        logger.info(f"T2052 ROW {json.dumps({k: v for k, v in row.items() if k != 'log'})[:1400]}")
    (ROOT / "done").write_text("all seeds\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t2052(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
