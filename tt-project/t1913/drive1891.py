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
FWD = os.environ.get("T1891_FWD", "0") == "1"  # hash each forward's inputs, blocks and outputs on every device
FWD_BUDGET = float(os.environ.get("T1891_FWD_BUDGET", "60"))  # seconds of read-back a process may spend
SETUP = "first" if "traces" in LOAD else "lazy"  # audio decode traces captured before the first forward, or not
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


class _Fwd:
    """T1891_FWD: hash what each denoise forward reads and hands on, on every device, down to a block's parts.

    One row per point in fwd-<setup>.jsonl (forward, point, per-device digests of the raw bytes, the program cache
    count, the first device's buffer address), a sample of each point and the whole outputs in fwd-<setup>-f<N>.npz.
    The second set-up of a job reads the first one's rows and names the first point that differs.
    """

    def __init__(self, pipeline, transformer):
        self.dev = pipeline.mesh_device
        self.tr = transformer
        self.f = -1
        self.spent = 0.0
        self.rows, self.keep, self.calls = [], {}, {}
        self.block = None
        self.live = False
        self.pc0 = None
        self.diverged = None
        self.stop_sub = None
        self.other = {}
        other = ROOT / "fwd-lazy.jsonl"
        if SETUP != "lazy" and other.exists():
            for line in other.read_text().splitlines():
                r = json.loads(line)
                self.other[(r["f"], r["at"])] = r["sha"]
        put = object.__setattr__
        put(transformer, "prologue", self._prologue(transformer.prologue))
        put(transformer, "epilogue", self._epilogue(transformer.epilogue))
        seen = set()
        for i, block in enumerate(transformer.transformer_blocks):
            put(block, "forward", self._wrap(block.forward, None, "blk", i))
            for part in ("norm1", "attn", "norm2", "ff"):
                mod = getattr(block, part, None)
                if mod is not None and hasattr(mod, "forward") and id(mod) not in seen:
                    seen.add(id(mod))
                    put(mod, "forward", self._wrap(mod.forward, part, "sub", None))
        _append({"kind": "fwd_hooks", "setup": SETUP, "blocks": i + 1, "parts": len(seen), "other": len(self.other)})

    def _pc(self):
        try:
            return int(self.dev.num_program_cache_entries())
        except Exception:  # noqa: BLE001
            return None

    def _mem(self):
        out = {}
        for kind in ("DRAM", "L1", "TRACE"):
            try:
                v = ttnn.get_memory_view(self.dev, getattr(ttnn.BufferType, kind))
                out[kind] = [int(v.total_bytes_allocated_per_bank), int(v.largest_contiguous_bytes_free_per_bank)]
            except Exception as exc:  # noqa: BLE001
                out[kind] = f"unread:{type(exc).__name__}"
        return out

    def _mode(self, level):
        """Every device, the first device only, or no read: by the level and the read-back seconds spent."""
        if level == "fwd":
            return "all"
        if level == "one":
            return "one"
        if level == "blk":
            return "all" if self.spent < FWD_BUDGET else ("one" if self.spent < 1.3 * FWD_BUDGET else None)
        if self.f != 0 or self.spent >= 0.5 * FWD_BUDGET:
            return None
        if self.stop_sub is not None and (self.block or 0) > self.stop_sub:
            return None
        return "all"

    def _leaves(self, name, x):
        if isinstance(x, (ttnn.Tensor, torch.Tensor, np.ndarray)) or isinstance(x, (bool, int, float, str)):
            yield name, x
        elif isinstance(x, dict):
            for key, val in x.items():
                yield from self._leaves(f"{name}.{key}", val)
        elif isinstance(x, (list, tuple)):
            for n, val in enumerate(x):
                yield from self._leaves(f"{name}.{n}", val)

    def _read(self, x, mode):
        """Per-device digests of the raw bytes, a sample of the values, the arrays themselves."""
        if isinstance(x, ttnn.Tensor):
            parts = ttnn.get_device_tensors(x)
            parts = [ttnn.to_torch(p) for p in (parts if mode == "all" else parts[:1])]
        else:
            parts = [torch.as_tensor(x)]
        digs, samples, full = [], [], []
        for t in parts:
            t = t.detach().cpu().contiguous()
            raw = t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
            digs.append(hashlib.blake2b(np.ascontiguousarray(raw), digest_size=4).hexdigest())
            flat = t.reshape(-1)
            samples.append(flat[:: max(1, flat.numel() // 1024)][:1024].float().numpy())
            full.append(flat)
        return digs, samples, full

    def _point(self, at, x, level, keep=False):
        mode = self._mode(level)
        if mode is None:
            return
        t0 = time.perf_counter()
        pc = self._pc()
        for name, leaf in self._leaves(at, x):
            row = {"f": self.f, "at": name, "lvl": level, "pc": pc}
            if isinstance(leaf, (bool, int, float, str)):
                row.update(val=repr(leaf)[:80], sha=repr(leaf)[:80])
            else:
                try:
                    digs, samples, full = self._read(leaf, mode)
                    row.update(
                        shape=[int(d) for d in leaf.shape],
                        dtype=str(leaf.dtype).split(".")[-1],
                        ndev=len(digs),
                        sha=hashlib.blake2b("".join(digs).encode(), digest_size=6).hexdigest(),
                        dev=digs,
                    )
                    self.keep[name.replace("/", "_")] = np.concatenate(samples)
                    if keep:
                        self.keep["full." + name] = np.concatenate([f.float().numpy() for f in full])
                except Exception as exc:  # noqa: BLE001 (a point that cannot be read is named, the clip goes on)
                    row["sha"] = f"unread:{type(exc).__name__}:{str(exc)[:80]}"
                try:
                    row["addr"] = int(leaf.buffer_address())
                except Exception:  # noqa: BLE001
                    pass
            self.rows.append(row)
            want = self.other.get((self.f, name))
            if want is not None and want != row["sha"] and self.diverged is None:
                self.diverged = {"f": self.f, "at": name, "lvl": level}
                self.stop_sub = (self.block or 0) + 1
                _append(
                    {
                        "kind": "fwd_diverged",
                        "setup": SETUP,
                        "f": self.f,
                        "point": name,
                        "lvl": level,
                        "lazy": want,
                        "here": row["sha"],
                    }
                )
        self.spent += time.perf_counter() - t0

    def _prologue(self, inner):
        def run(*a, **k):
            self.f += 1
            self.rows, self.keep, self.calls = [], {}, {}
            self.block = None
            self.live = not k.get("traced")
            self.pc0 = self._pc()
            self.rows.append(
                {
                    "f": self.f,
                    "at": "start",
                    "lvl": "fwd",
                    "pc": self.pc0,
                    "traced": bool(k.get("traced")),
                    "mem": self._mem(),
                    "sha": "-",
                }
            )
            self._point("in", {key: val for key, val in k.items() if key != "traced"}, "fwd")
            if self.f == 0:
                self._point("adaln", getattr(self.tr, "_adaln_tables", None), "one")
            hidden, carry = inner(*a, **k)
            self._point("pro.hidden", hidden, "fwd")
            self._point("pro.args", tuple(carry.stack_args), "fwd")
            self._point("pro.kwargs", dict(carry.stack_kwargs or {}), "one")
            return hidden, carry

        return run

    def _wrap(self, inner, part, level, index):
        def run(*a, **k):
            if level == "blk":
                self.block = index
            out = inner(*a, **k)
            if self.live:
                name = "b--" if self.block is None else f"b{self.block:02d}"
                name = name if part is None else f"{name}.{part}"
                n = self.calls.get(name, 0)
                self.calls[name] = n + 1
                self._point(name if not n else f"{name}#{n}", out, level)
            return out

        return run

    def _epilogue(self, inner):
        def run(*a, **k):
            self.block = None
            out = inner(*a, **k)
            self._point("out", out, "fwd", keep=True)
            self._end()
            return out

        return run

    def _end(self):
        t0 = time.perf_counter()
        with open(ROOT / f"fwd-{SETUP}.jsonl", "a") as f:
            for row in self.rows:
                f.write(json.dumps(row) + "\n")
        np.savez(ROOT / f"fwd-{SETUP}-f{self.f}.npz", **self.keep)
        out = [r["sha"] for r in self.rows if r["at"].startswith("out")]
        self.spent += time.perf_counter() - t0
        _append(
            {
                "kind": "fwd",
                "setup": SETUP,
                "f": self.f,
                "points": len(self.rows),
                "spent_s": round(self.spent, 1),
                "pc0": self.pc0,
                "pc1": self._pc(),
                "out_sha": out,
                "diverged": self.diverged,
            }
        )
        self.rows, self.keep = [], {}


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
        if FWD:
            np.save(ROOT / f"clip-{SETUP}-frames.npy", frames)
            np.save(ROOT / f"clip-{SETUP}-sound.npy", sound)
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
                transformer = pipeline._prepare_transformer()
            if FWD:
                _Fwd(pipeline, transformer)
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
if os.environ.get("T1891_MESH") in ("line", "line8k"):
    # The serving worker opens the line fabric (FABRIC_1D), not the ring: "line" is its real set (default 4352 B
    # payload, l1_small_size 32768, 640 MiB trace region), "line8k" the same with the tree's 8192 B payload.
    import models.tt_dit.utils.test as _mesh_rows

    _line = _mesh_rows.line_params if os.environ["T1891_MESH"] == "line" else _mesh_rows.line_params_8k
    _MESHES = [
        pytest.param(
            (4, 8),
            {**_line, "trace_region_size": 640 << 20, "l1_small_size": 32768},
            id="4x8_" + os.environ["T1891_MESH"],
        )
    ]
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
