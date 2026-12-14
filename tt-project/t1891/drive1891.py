"""t1891: the reference voice encode alone, after a reload, looped, on one arm per process.

Arm `off` runs with MINIMAX_H3_AUDIO_T_SHARD=0 (set by job1891.sh), arm `on` with the 4x8 preset's split.
Load like the serving worker: LightX2V reference weights, the audio decode warmed at the served lengths and
its traces captured and kept. Then tries: unload the voice encoder, load it again, encode one padded voice
under the scopes the pipeline's reference encode holds. One row per try in rows.jsonl. A device timeout
(TT_METAL_OPERATION_TIMEOUT_SECONDS, 60 s in the job) ends the process with code 6 and stacks-<arm>.txt.

T1891_CLIPS=n runs n whole clips first (voice + first and last picture, 243 frames, 5 steps), one row each with
its seconds, sections, picture and sound hash and the host's load; T1891_WARMUP=1 loads with the pipeline's warm-up.
"""

import faulthandler
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.pipelines.minimax_h3.references import pad_waveform_to_max_duration, prepare_references
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1891_ROOT"])
IN = Path(os.environ["T1891_IN"])
LORA = os.environ["T1891_LORA"]
ARM = os.environ["T1891_ARM"]
DEADLINE = float(os.environ["T1891_DEADLINE"])
TRIES = int(os.environ.get("T1891_TRIES", "12"))
VOICES = os.environ.get("T1891_VOICES", "male0,female0").split(",")
LOAD = set(filter(None, os.environ.get("T1891_LOAD", "dit,traces").split(",")))
PIPE = os.environ.get("T1891_PIPE", "0") == "1"
CLIPS = int(os.environ.get("T1891_CLIPS", "0"))
SEEDS = [int(x) for x in os.environ.get("T1891_SEEDS", "42").split(",")]
WARMUP = os.environ.get("T1891_WARMUP", "0") == "1"
TRACE = os.environ.get("T1891_TRACE", "0") == "1"  # trace_denoise=True, as the serving worker builds it
UNTIMED = int(os.environ.get("T1891_UNTIMED", "1"))  # the first clips compile and capture: not timed
QUIET = [os.environ.get(k, "") for k in ("QUIET_SH", "QUIET_DIR", "QUIET_TAG")]
HANG_MARGIN = float(os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS", "60")) + 15
KEEP = os.environ.get("T1891_KEEP", "0") == "1"  # keep_audio_encoder=True, as the serving worker sets it
SEMRESET = os.environ.get("T1891_SEMRESET", "0") == "1"  # reset the audio CCL semaphores before each clip
NEWVOICE = os.environ.get("T1891_NEWVOICE", "0") == "1"  # a level no kept row has: each clip encodes its voice
TRIAGE_AFTER = int(os.environ.get("T1891_TRIAGE_AFTER", "-1"))  # healthy-state check of the triage kit after this clip
STAGES = os.environ.get("T1891_STAGES", "0") == "1"  # each clip row gets hashes of the request's stages
TAIL = int(os.environ.get("T1891_TAIL", "0"))  # request-path tries stopped before the pack, a new voice each
TAIL_WHOLE = int(os.environ.get("T1891_TAIL_WHOLE", "0"))  # every n-th tail try runs its whole clip
FRAMES, H, W = 243, 768, 1344
T0 = time.time()


class _Stop(Exception):
    pass


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1891 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf


def _append(row):
    row = {"arm": ARM, "at": round(time.time() - T0, 1), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    logger.info("T1891 ROW " + json.dumps(row, default=str))


def _fail(where, exc):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (ROOT / f"error-{ARM}.txt").write_text(f"{where}\n{text}")
    hang = "TIMEOUT" in text or "potential hang" in text
    _append({"kind": "hang" if hang else "error", "where": where, "error": f"{type(exc).__name__}: {str(exc)[:600]}"})
    (ROOT / f"failed-{ARM}").write_text(f"{where}\n")
    logger.info(f"T1891 FAILED {ARM} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1891 TRACE " + text[-2500:])


class _Stage:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        logger.info(f"T1891 STAGE {ARM} {self.name} start")

    def __exit__(self, kind, exc, tb):
        if kind is None:
            _append({"kind": "stage", "name": self.name, "s": round(time.time() - self.t, 2)})


def _watch(stacks, on, every=None):
    if on:
        faulthandler.dump_traceback_later(every or HANG_MARGIN - 30, repeat=bool(every), file=stacks)
    else:
        faulthandler.cancel_dump_traceback_later()


def _host():
    clk = sorted(int(open(f).read().split()[0]) for f in glob("/sys/class/tenstorrent/*/tt_aiclk"))
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "load1": round(os.getloadavg()[0], 1),
        "aiclk": [clk[0], clk[-1]] if clk else None,
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _quiet(*args):
    """The broker kit's quiet-timing marks (quiet.sh): the gate before the first timed clip, a mark at each end."""
    if all(QUIET):
        subprocess.run(["bash", QUIET[0], *args, "--dir", QUIET[1], "--tag", QUIET[2]], check=False, timeout=150)


def _sha(x):
    """A short hash of a stage's tensors (a device tensor: its first device's copy), None where there is none."""
    if isinstance(x, (list, tuple)):
        return [_sha(y) for y in x]
    if isinstance(x, ttnn.Tensor):
        try:
            x = ttnn.to_torch(ttnn.get_device_tensors(x)[0])
        except Exception as exc:  # noqa: BLE001 (a stage that cannot be read is named, the clip goes on)
            return f"unread:{type(exc).__name__}"
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().contiguous().numpy()
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]
    return None


def _stage_hooks(pipeline, st):
    """T1891_STAGES: hash what each stage of a reference request hands on (reference rows, prompt, start, final rows)."""
    real_enc, real_dd, real_dn = pm.encode_references, pipeline._denoise_and_decode, pipeline._denoise

    def enc(*a, **k):
        out = real_enc(*a, **k)
        st["hash"].update(ref_rows=_sha(out[0]), ref_audio_rows=_sha(out[1]))
        return out

    def dd(*a, **k):
        st["hash"].update(
            {f"start_{name}": _sha(k.get(name)) for name in ("prompt_embeds", "video_rows", "audio_rows")}
        )
        return real_dd(*a, **k)

    def dn(*a, **k):
        out = real_dn(*a, **k)
        st["hash"].update(final_video_rows=_sha(out[0]), final_audio_rows=_sha(out[1]))
        return out

    pm.encode_references, pipeline._denoise_and_decode, pipeline._denoise = enc, dd, dn


def _clips(pipeline, stacks):
    """Whole clips through the pipeline's own request path: the voice, the first and the last picture."""
    prompt = (IN / "prompt.txt").read_text().strip()
    first = Image.open(IN / "first.jpg").convert("RGB")
    last = Image.open(IN / "last.jpg").convert("RGB")
    st = {}

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            st["open"][ev.name] = now
        elif kind == "SectionEnd":
            st["sec"][ev.name] = round(st["sec"].get(ev.name, 0.0) + now - st["open"].pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            st["steps"].append(round(now - st["t1"], 3))

    if STAGES:
        _stage_hooks(pipeline, st)
    need = float(os.environ.get("T1891_FIRST_CLIP_S", "200"))
    for n in range(CLIPS):
        left = DEADLINE - time.time()
        if (ROOT / "stop").exists() or left < max(need, HANG_MARGIN) + 20:
            _append({"kind": "clips_stop", "before": n, "left_s": round(left), "need_s": round(need)})
            return n
        voice, seed = VOICES[n % len(VOICES)], SEEDS[n % len(SEEDS)]
        wave_, rate = decode_reference_audio(str(IN / f"{voice}.wav"))
        again = n // len(VOICES)  # a later pass of the leg order: the same voices at a level no kept row has
        new = NEWVOICE and again > 0
        if new:
            wave_ = wave_ * (1.0 - 0.003 * again)
        refs = [
            MiniMaxH3Reference(image=first, anchor="first"),
            MiniMaxH3Reference(image=last, anchor="last"),
            MiniMaxH3Reference(audio=wave_, sample_rate=rate),
        ]
        timed = n >= UNTIMED
        if n == UNTIMED:
            _quiet("gate")
        if timed:
            _quiet("mark", "start")
        row = {"kind": "clip", "n": n, "timed": timed, "voice": voice, "new": bool(new), "seed": seed, **_host()}
        logger.info(f"T1891 CLIP {ARM} {n} voice={voice} seed={seed} start")
        if SEMRESET:  # the candidate cause: counts left on the audio manager's semaphores by a replayed decode trace
            ttnn.synchronize_device(pipeline.mesh_device)
            pipeline.audio_ccl_manager.reset_global_semaphores(all_pools=True)
        if STAGES:  # every clip encodes its references anew: no kept row hides a stage
            pipeline._reference_rows.clear()
        st.update(open={}, sec={}, steps=[], hash={}, t1=time.perf_counter())
        _watch(stacks, True, 45)
        try:
            result = pipeline(
                prompt,
                references=refs,
                seed=seed,
                on_event=on_event,
                num_inference_steps=5,
                num_frames=FRAMES,
                height=H,
                width=W,
            )
        except Exception as exc:  # noqa: BLE001
            row.update(
                s_to_throw=round(time.perf_counter() - st["t1"], 1), sections_s=st["sec"], step_end_s=st["steps"]
            )
            row["open"] = sorted(st["open"])
            _append(row)
            _fail(f"clip {n} voice {voice} seed {seed}", exc)
            stacks.flush()
            os._exit(6)
        _watch(stacks, False)
        wall = time.perf_counter() - st["t1"]
        if timed:
            _quiet("mark", "end")
        need = wall * 1.3 + 12.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        sound = np.ascontiguousarray(
            np.asarray(result.audio.float().cpu() if torch.is_tensor(result.audio) else result.audio)
        )
        row.update(
            wall_s=round(wall, 3),
            sections_s=st["sec"],
            step_end_s=st["steps"],
            frames=list(frames.shape),
            sha=hashlib.sha256(frames.tobytes()).hexdigest()[:16],
            sound=list(sound.shape),
            sound_sha=hashlib.sha256(sound.tobytes()).hexdigest()[:16],
            load1_end=round(os.getloadavg()[0], 1),
        )
        if STAGES:
            row["stage_sha"] = st["hash"]
        _append(row)
        if n == TRIAGE_AFTER:
            # The triage wrapper on the healthy, idle device (reads only): proves the kit before a hanging job uses it.
            t0 = time.time()
            env = {**os.environ, "T1891_DEADLINE": str(int(min(DEADLINE, t0 + 215))), "T1891_TRIAGE_TAG": "pre"}
            rc = subprocess.run([os.environ["T1891_TRIAGE_CMD"]], env=env).returncode
            _append({"kind": "triage", "after": n, "rc": rc, "s": round(time.time() - t0, 1)})
    return CLIPS


def _encode(pipeline, enc, wave):
    with pipeline.vae_ccl_manager.transient_ping_pong_buffers(), pipeline._audio_ccl_transient():
        return enc(wave)[0].float().cpu()


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    stacks = open(ROOT / f"stacks-{ARM}.txt", "a")
    faulthandler.enable(file=stacks)
    waves = {}
    try:
        with _Stage("create_pipeline"):
            pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
                task="ref2va",
                vae_output_type="yuv420",
                warmup=WARMUP,
                lora_path=LORA,
                lora_strength=1.0,
                dit_fsdp=False,
                **({"trace_denoise": True} if TRACE else {}),
            )
        _append(
            {
                "kind": "pipeline",
                "audio_t_shard": pipeline.audio_t_shard,
                "trace_audio": pipeline.trace_audio,
                "trace_denoise": pipeline.trace_denoise,
                "key": os.environ.get("MINIMAX_H3_AUDIO_T_SHARD"),
                "mesh": tuple(mesh_device.shape),
                "mesh_params": os.environ.get("T1891_MESH", "tree"),
                "timeout_s": os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS"),
                "load": sorted(LOAD),
                "voices": VOICES,
            }
        )
        assert pipeline.audio_t_shard == (ARM == "on"), (pipeline.audio_t_shard, ARM)
        if KEEP:
            pipeline.keep_audio_encoder = True
            pipeline._register_residency()
            _append({"kind": "keep", "keep_audio_encoder": True})
        first = Image.open(IN / "first.jpg").convert("RGB")
        last = Image.open(IN / "last.jpg").convert("RGB")
        for voice in VOICES:
            wave_, rate = decode_reference_audio(str(IN / f"{voice}.wav"))
            refs = [
                MiniMaxH3Reference(image=first, anchor="first"),
                MiniMaxH3Reference(image=last, anchor="last"),
                MiniMaxH3Reference(audio=wave_, sample_rate=rate),
            ]
            prepared, _ = prepare_references(
                refs,
                FRAMES,
                pipeline.audio_sampling_rate,
                reference_resize_mode="match",
                target_height=H,
                target_width=W,
            )
            wave = next(p.waveform for p in prepared if getattr(p, "waveform", None) is not None)
            waves[voice] = pad_waveform_to_max_duration(wave)[:, None]
            _append({"kind": "wave", "voice": voice, "shape": list(waves[voice].shape)})
        if "dit" in LOAD:
            with _Stage("dit"):
                pipeline._prepare_transformer()
        trace_audio = pipeline.trace_audio
        if "vaewarm" in LOAD:
            with _Stage("vae_decode_warm"):
                pipeline._warm_vae_decode()
        if "traces" in LOAD and trace_audio:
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
        _fail("load", exc)
        stacks.flush()
        os._exit(6)

    if CLIPS:
        ran = _clips(pipeline, stacks)
        _append({"kind": "clips_end", "clips": ran})

    if PIPE or TAIL:
        # Tries through the pipeline's own request path, stopped before the pack (no denoise). With T1891_TAIL each
        # has a voice at a level no kept row has, so each one encodes; every T1891_TAIL_WHOLE-th runs its whole clip.
        prompt = (IN / "prompt.txt").read_text().strip()
        first = Image.open(IN / "first.jpg").convert("RGB")
        last = Image.open(IN / "last.jpg").convert("RGB")

        def _stop_pack(*a, **k):
            raise _Stop()

        ran = 0
        for j in range(TAIL or 1):
            if (ROOT / "stop").exists() or time.time() > DEADLINE - HANG_MARGIN - 5:
                break
            voice, seed = VOICES[j % len(VOICES)], SEEDS[j % len(SEEDS)]
            wave_, rate = decode_reference_audio(str(IN / f"{voice}.wav"))
            if TAIL:
                wave_ = wave_ * (0.9 - 0.0005 * j)
            refs = [
                MiniMaxH3Reference(image=first, anchor="first"),
                MiniMaxH3Reference(image=last, anchor="last"),
                MiniMaxH3Reference(audio=wave_, sample_rate=rate),
            ]
            whole = bool(TAIL_WHOLE) and j % TAIL_WHOLE == TAIL_WHOLE - 1
            row = {"kind": "pipe", "j": j, "voice": voice, "seed": seed, "whole": whole}
            real = pm.build_ref2va_packed_sequence
            if not whole:
                pm.build_ref2va_packed_sequence = _stop_pack
            t = time.time()
            logger.info(f"T1891 TRY {ARM} pipe {j} voice={voice} seed={seed} whole={whole} start")
            _watch(stacks, True, 45)
            try:
                pipeline(
                    prompt, references=refs, seed=seed, num_inference_steps=5, num_frames=FRAMES, height=H, width=W
                )
                row["ran_through"] = True
            except _Stop:
                pass
            except Exception as exc:  # noqa: BLE001
                row["s_to_throw"] = round(time.time() - t, 1)
                _append(row)
                _fail(f"pipe {j} voice {voice} seed {seed} whole {whole}", exc)
                stacks.flush()
                os._exit(6)
            finally:
                _watch(stacks, False)
                pm.build_ref2va_packed_sequence = real
            row.update(s=round(time.time() - t, 2), ok=True)
            _append(row)
            ran += 1
        _append({"kind": "pipe_end", "tries": ran})

    sums = {}
    done = 0
    for i in range(TRIES):
        if (ROOT / "stop").exists() or time.time() > DEADLINE - HANG_MARGIN:
            break
        voice = VOICES[i % len(VOICES)]
        reload = i % 4 != 3  # every fourth try encodes on the loaded encoder, like a job with no reload line
        row = {"kind": "try", "i": i, "voice": voice, "reload": reload}
        logger.info(f"T1891 TRY {ARM} {i} voice={voice} reload={reload} start")
        _watch(stacks, True)
        try:
            enc = pipeline._audio_encoder
            if reload and enc is not None and enc.is_loaded():
                enc.deallocate_weights()
            t = time.time()
            enc = pipeline._prepare_audio_encoder()
            row["load_s"] = round(time.time() - t, 2)
            logger.info(f"T1891 TRY {ARM} {i} encoder loaded, encode start")
            t = time.time()
            lat = _encode(pipeline, enc, waves[voice])
            row["encode_s"] = round(time.time() - t, 2)
        except Exception as exc:  # noqa: BLE001
            _watch(stacks, False)
            row["s_to_throw"] = round(time.time() - t, 1)
            _append(row)
            _fail(f"try {i} voice {voice} reload {reload}", exc)
            stacks.flush()
            os._exit(6)
        _watch(stacks, False)
        row["sha"] = hashlib.sha256(lat.contiguous().numpy().tobytes()).hexdigest()[:12]
        row["shape"] = list(lat.shape)
        row["mean"], row["std"] = round(float(lat.mean()), 5), round(float(lat.std()), 5)
        row["finite"] = bool(torch.isfinite(lat).all())
        row["same"] = sums.setdefault(voice, row["sha"]) == row["sha"]
        _append(row)
        done += 1
    _append({"kind": "end", "tries": done, "sums": sums})
    (ROOT / f"done-{ARM}").write_text(f"{done}\n")


_MESHES = GALAXY_MESHES[:1]
if os.environ.get("T1891_MESH") == "serving":
    # The serving worker's device params (ltx_server/worker.py, the mesh open): the fabric's default packet payload
    # (4352 B; the tree's test row asks for 8192 B), l1_small_size 32768 (the row: 65536), its 640 MiB trace region.
    from models.tt_dit.utils.test import ring_params

    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]
if os.environ.get("T1891_MESH") == "serving8k":
    # The serving worker's params with one change, the tree's 8192 B packet payload: clean here while "serving"
    # hangs names the payload as the trigger.
    from models.tt_dit.utils.test import ring_params_8k

    _MESHES = [
        pytest.param(
            (4, 8), {**ring_params_8k, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving8k"
        )
    ]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1891(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
