# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1510.py: task #1510 (the Flash pipeline's own 77824 rung and block-table floor), run1510.sh's driver.
A copy of tt-project/t1474/drive_flash1474.py with one change: the LightX2V 4-step adapter (T1205_LIGHTX2V) beside the
8-step HyperFlow one. A plan token that starts `l` (after `w`) is a clip of the Turbo pipeline built with that adapter
(4 forwards, num_inference_steps=5), as `h` is the HyperFlow clip; T1205_FIRST=lightx2v builds it, as
T1205_FIRST=hyperflow builds the HyperFlow pipeline. Nothing here adds a rung or sets the floor: the tree does both by
default and MINIMAX_H3_AGMM_TABLE_FLOOR=0 (the job's environment) turns both off. T1510_VSA and T1510_LADDER are
task 1474's options, kept but never set by run1510.sh. What follows is task 1474's text.

The timing arms D, P, X and V of HyperFlow Flash from the port's head (task 1474's run script).
A copy of tt-project/t1444/drive_flash1444.py with three changes: the moving-camera scene `cam` (text alone, as
`mo`), room for a first clip of a kind that captures two traces (Sol-Attn), and T1510_VSA=<sparsity>, which builds
the pipeline with vsa_config=MiniMaxH3VSAConfig(sparsity=...) (arm V, the author's mechanism). What follows is
task 1444's text.


From tt-project/t1445/drive_flash1445.py (arm A, the author's branch on main), so a clip of this driver and its
arm-A twin share the request, the start-noise record and the kept files. The tree's own MiniMaxH3FlashPipeline
(task t2va, dit_fsdp=False, yuv420, warmup=False), weights from MINIMAX_H3_FLASH_PATH (fl2va_bf16). The arm is the
job's load-time environment, set by run1444.sh from the label (flashs*, flasho*, flashw*).
Plan tokens (T1205_PLAN), in order:
  [w][h](ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)   one clip; w = warm-up clip (rendered again in
      every process, no row), h = rendered by the 8-step HyperFlow adapter (f8, its own grid) instead of Flash;
      e = start + last picture, a = start picture only, t = text alone (the tracking shot, scene mo).
  swaph | swapf   swap the live pipeline to the 8-step HyperFlow adapter, or to Flash, in this process: the class and
      its attributes are put on the live object as serving's hot swap does (Flash through the tree's own
      MiniMaxH3FlashPipeline.adopt), then the tree's weights-switch steps of test_transformer_switch_minimax_h3.py.
T1205_FIRST=hyperflow builds the 8-step HyperFlow pipeline first (a swap job that goes to Flash).
The load wrapper only times each load and refuses to convert a transformer or text encoder that has no leaf (this
job writes nothing large). Kept per row clip: frames/<clip>.yuv (lossless yuv420p), frames/<clip>.audio.npy,
<clip>.rows.npy, <clip>.mp4 by the tree's exporter and <clip>.json (written last); a warm-up clip keeps its mp4 and
json only. Never on a code branch.
"""
# READY1205

import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

from safetensors import safe_open

import ttnn
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
ADAPTER = os.environ.get("T1205_ADAPTER", "")
LIGHT = os.environ.get("T1205_LIGHTX2V", "")  # the LightX2V 4-step adapter (FIRST=lightx2v, `l` clips)
LETTER = {"h": "hyperflow", "l": "lightx2v", None: "flash"}
SHORT = {"hyperflow": "h", "lightx2v": "l", "flash": ""}
FIRST = os.environ.get("T1205_FIRST", "flash")
VSA = os.environ.get("T1510_VSA", "")  # arm V: the sparsity of the author's VSA config; unset: no vsa_config
# task 1510: T1510_Q="9728:96,14208:320:384" sets the ring SDPA Q chunk (and k; 512 if not given) at those per-device lengths, on the
# length-keyed table the non-dynamic path reads (MINIMAX_H3_DYNAMIC_LENGTH=0, as served). Unset: today's table.
QCHUNK = os.environ.get("T1510_Q", "")
if QCHUNK:
    MiniMaxH3Attention.measured_sdpa_chunk_sizes = MiniMaxH3Attention.measured_sdpa_chunk_sizes | {
        int(f[0]): (int(f[1]), int(f[2]) if len(f) > 2 else 512) for f in (x.split(":") for x in QCHUNK.split(","))
    }
# task 1581: T1581_DENSE_LAST=<n> keeps the last n transformer blocks dense under Sol-Attn, as the edge_blocks of NVIDIA's
# sol_hyperflow_flash/config.py do: (0, 1, 48, 49) of its 50-block numbering = blocks 0, 1, 45, 46 of the 47 Flash blocks
# here. The tree has no key for dense last blocks, so the one function that hands the request to the blocks is replaced
# in this driver (no tree change). Unset or 0: the tree's own function.
DENSE_LAST = int(os.environ.get("T1581_DENSE_LAST", "0") or 0)
SOL_DENSE = {}  # block count and dense block indices of the last sparse request, written into each clip's record
if DENSE_LAST:
    from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    def _set_sol_request_1581(self, request, *, tau=1.0, dense_layers=0, pooled=True):
        constants = None if request is None else self._sol_route_constants(request)
        count = len(self.transformer_blocks)
        dense = [i for i in range(count) if i < dense_layers or i >= count - DENSE_LAST]
        for index, block in enumerate(self.transformer_blocks):
            block.attn.set_sol_request(None if index in dense else request, tau=tau, constants=constants, pooled=pooled)
        if request is not None:
            SOL_DENSE.update(blocks=count, dense=dense, tau=tau, calls=SOL_DENSE.get("calls", 0) + 1)
            logger.info(f"T1581 sol request: tau {tau}, {count} blocks, dense blocks {dense}")

    MiniMaxH3Transformer3DModel.set_sol_request = _set_sol_request_1581
LADDER = os.environ.get("T1510_LADDER", "")  # arms LD, LP: padded lengths added as rungs to the tree's 4x8 ladder
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token
REQUEST = dict(num_frames=FRAMES, height=768, width=1344)
SEEDS = (44,)
TIMES = ROOT / "times.json"
ATTRS = (
    "task",
    "video_shift",
    "audio_shift",
    "coresident",
    "vae_residency_mode",
    "trace_denoise",
    "bucket_denoise",
    "dynamic_length",
    "encoder_dynamic_length",
    "agmm_mode",
    "trace_audio",
    "bucket_ladder",
    "vae_output_type",
    "dit_fsdp",
    "max_sequence_length",
    "transformer_subfolder",
    "lora_strength",
)


TOKEN = re.compile(r"(w)?(h|l)?(ex4|mo|cam)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)")
COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 362: 170.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


def _plan():
    """One dict per plan token: a clip (ex4s-n243-f6-e-s44, its warm-up wex4s-n243-f6-e-s44, the HyperFlow clip
    hex4s-n243-f8-e-s44) or a swap (swaph, swapf)."""
    todo = []
    for tok in PLAN:
        if tok in ("swaph", "swapf"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash"}[tok], name=f"{MODEL}-{tok}"))
            continue
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(
            swap=None,
            warm=bool(m.group(1)),
            hyper=m.group(2) == "h",
            model=LETTER[m.group(2)],
            scene=m.group(3),
            frames=int(m.group(4)),
            forwards=int(m.group(5)),
            mode=m.group(6),
            seed=int(m.group(7)),
            name=f"{MODEL}-{tok}",
        )
        ok = {
            "hyperflow": c["forwards"] == 8,
            "lightx2v": c["forwards"] == 4,
            "flash": c["forwards"] in FLASH_SIGMA_GRIDS,
        }[c["model"]]
        assert ok, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] in ("mo", "cam")) == (
            c["mode"] == "t"
        ), f"{tok}: the tracking shot and the pan are text alone, the hedgehog has pictures"
        todo.append(c)
    return todo


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "model": MODEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _times():
    return json.loads(TIMES.read_text()) if TIMES.exists() else {}


def _set_time(key, value):
    times = _times()
    times[key] = round(float(value), 1)
    TIMES.write_text(json.dumps(times) + "\n")


def _plain(v):
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return str(v)


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "mem_available_mb": mem.get("MemAvailable"), "mem_free_mb": mem.get("MemFree")}


# ---- the load and the swap ------------------------------------------------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if (
        sub.startswith(("transformer", "text_encoder"))
        and kw.get("get_torch_state_dict") is not None
        and not tt_model.is_loaded()
    ):

        def refuse():
            raise RuntimeError(f"T1205 no converted leaf for '{sub}': this job converts and writes nothing large")

        kw = kw | {"get_torch_state_dict": refuse}
    t0 = time.perf_counter()
    out = _orig_load_model(tt_model, **kw)
    loads.append({"subfolder": sub, "seconds": round(time.perf_counter() - t0, 1)})
    logger.info(f"T1205 load '{sub}': {loads[-1]['seconds']} s ({_left():.0f} s left)")
    return out


def _as_hyperflow(pipeline):
    """The Turbo class and its adapter attributes on the live pipeline, what MiniMaxH3TurboPipeline.__init__ sets."""
    settings = pt.resolve_adapter_settings(
        lora_path=ADAPTER,
        lora_strength=1.0,
        video_shift=None,
        audio_shift=None,
        default_video_shift=pm.VIDEO_SHIFT,
        default_audio_shift=pm.AUDIO_SHIFT,
    )
    with safe_open(str(settings.lora_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    pipeline.__class__ = pt.MiniMaxH3TurboPipeline
    pipeline.lora_path, pipeline.lora_strength = settings.lora_path, 1.0
    pipeline._lora_digest = pt._file_digest(settings.lora_path)
    pipeline.merged_targets = pipeline.merged_dense = pipeline.merged_sets = None
    pipeline._time_embedder_states = None
    pipeline.video_shift, pipeline.audio_shift = settings.video_shift, settings.audio_shift
    pipeline.hyperflow = pt.MiniMaxH3HyperFlow.from_adapter_metadata(
        metadata, video_shift=settings.video_shift, audio_shift=settings.audio_shift
    )


def _swap(pipeline, to):
    """One swap of the live pipeline's model: the new class and attributes, then the tree's weights-switch steps."""
    t0 = time.perf_counter()
    before = (type(pipeline).__name__, pipeline._dit_weight_mode())
    if to == "flash":
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=FLASH)
    else:
        _as_hyperflow(pipeline)
    new = pipeline._build_transformer()
    pipeline.release_traces()
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False
    pipeline._transformer.deallocate_weights()
    cache.load_model(new, **pipeline._transformer_spec())
    pipeline._transformer = new
    rec = {
        "kind": "swap",
        "to": to,
        "from": list(before),
        "now": [type(pipeline).__name__, pipeline._dit_weight_mode()],
        "seconds": round(time.perf_counter() - t0, 1),
    }
    rec.update(
        video_shift=pipeline.video_shift,
        audio_shift=pipeline.audio_shift,
        blocks=len(new.transformer_blocks) if hasattr(new, "transformer_blocks") else None,
    )
    _append("setup.jsonl", rec)
    logger.info(f"T1205 swap: {json.dumps(rec)} ({_left():.0f} s left)")


# ---- the clips ---------------------------------------------------------------------------------------------------


def _save_noise(seed, out, kw, kind):
    """The request's start noise: what `draw_request_latents` returned for torch.Generator().manual_seed(seed); the
    rows themselves once per seed."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {
        "model": MODEL,
        "seed": seed,
        "generator": "torch.Generator().manual_seed(seed)",
        "request": dict(REQUEST),
        "tree": os.environ.get("T1205_SHA"),
    }
    meta["draw_kwargs"] = {k: _plain(v) for k, v in kw.items() if isinstance(v, (int, float, str, tuple, list))}
    sums = {}
    for part, rows in (("video", out[1]), ("audio", out[2])):
        a = np.ascontiguousarray(rows.float().numpy())
        sums[part] = hashlib.sha256(a.tobytes()).hexdigest()
        meta[part] = {
            "file": f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}-{part}.npy",
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "sha256_of_bytes": sums[part],
        }
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
    (folder / f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}"
    steps, marks = [], {}
    if FP32:
        _arm_fp32(pipeline._transformer)
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = round(time.perf_counter() - t, 3)
        rec = {"clip": name, "kind": kind, "t": now}
        if kind == "DenoiseStep":
            rec.update(step=ev.step, total=ev.total, sigma=float(ev.sigma))
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
        elif hasattr(ev, "name"):
            rec["name"] = ev.name
            marks[f"{ev.name}:{'start' if kind == 'SectionStart' else 'end'}"] = now
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    pics = {} if mode == "t" else {"image": image} if mode == "a" else {"image": image, "last_image": last}
    steps_kw = {} if c["hyper"] else {"num_inference_steps": forwards + 1}  # the adapter runs its own grid
    out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": scene,
        "mode": {"t": "text alone", "a": "start frame only (image=)", "e": "start + last frame (image=, last_image=)"}[
            mode
        ],
        "end_picture": END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": forwards + 1,
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]) if c["model"] == "flash" else None,
        "model": c["model"],
        "adapter": {"hyperflow": ADAPTER, "lightx2v": LIGHT, "flash": None}[c["model"]],
        "rendered_by": type(pipeline).__name__,
        "sol_schedule": repr(getattr(pipeline, "_sol_schedule", None)),
        "sol_dense_blocks": dict(SOL_DENSE) or None,
        "vsa_sparsity": VSA or None,
        "extra_rungs": LADDER or None,
        "q_chunks": QCHUNK or None,
        "dynamic_length": getattr(pipeline, "dynamic_length", None),
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "request": dict(REQUEST),
        "start_picture": FRAME if mode != "t" else None,
        "first_clip_of_process": first,
        "first_of_kind_in_process": c["first_of_kind"],
        "first_of_grid_in_process": c["first_of_grid"],
        "warm_up_clip": c["warm"],
        "call_s": round(call_s, 3),
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "frames_shape": list(video.shape),
        "frames_dtype": str(video.dtype),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "host": _host(),
        "t1623": _fp32_state(pipeline),
    }
    if FP32:  # an fp32 clip that no fp32 attention call made is not this arm
        st = rec["t1623"]
        assert st["fp32_calls"] > 0 and st["pair"] and st["blocks_fp32"] == st["blocks"] > 0, f"T1623: not the fp32 arm: {st}"
    (ROOT / "frames").mkdir(exist_ok=True)
    if not c["warm"]:  # a warm-up clip is no row: its lossless frames are not kept
        video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
        os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
    os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    if req.get("rows") is not None and not c["warm"]:
        rows = req.pop("rows")
        np.save(ROOT / f"{name}.rows.tmp.npy", rows)
        os.replace(ROOT / f"{name}.rows.tmp.npy", ROOT / f"{name}.rows.npy")
        rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
    t1 = time.perf_counter()
    export_video_audio_yuv(
        video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate)
    )
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
    (ROOT / f"{name}.json").write_text(
        json.dumps({"job": JOB, "tree": os.environ.get("T1205_SHA"), **rec}, indent=1) + "\n"
    )
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t


# ---- task 1623: fp32 accumulation on the attention op (task 1608's arm, t1608/drive_blocks1608.py) --------------------
# T1623_SDPA_FP32=1: every block's ring attention op gets a compute config with fp32_dest_acc_en on (HiFi2, approx off).
# The op's fp32 path refuses a matmul fidelity (MINIMAX_H3_SDPA_MM_FIDELITY must be unset) and, at 4 s, refused the
# model's own chunk pair (256, 512) for L1 (task 1608, blx04 job 397), so the pairs of T1623_PAIRS are used in order,
# never the model's own pair unless it is in that list. The wrapper is called while a trace is captured; a replayed
# trace runs the programs captured with it, so the trace store must be off (no stored arm-O trace can be replayed).
FP32 = os.environ.get("T1623_SDPA_FP32", "") == "1"
PAIRS = [tuple(int(v) for v in p.split("x")) for p in os.environ.get("T1623_PAIRS", "128x512,128x256").split(",") if p]
T1623 = {"fp32": FP32, "armed_blocks": 0, "calls": 0, "fp32_calls": 0, "own_pair": None, "pair": None, "refused": []}
_T1623_PC = {"pc": None}
_ring_stock = ttnn.transformer.ring_joint_scaled_dot_product_attention


def _ring_fp32(*args, **kw):
    ck, pc = kw.get("compute_kernel_config"), kw.get("program_config")
    T1623["calls"] += 1
    if ck is None or pc is None or not ck.fp32_dest_acc_en:
        return _ring_stock(*args, **kw)
    T1623["fp32_calls"] += 1
    if _T1623_PC["pc"] is not None:  # settled by the first fp32 call
        kw["program_config"] = _T1623_PC["pc"]
        return _ring_stock(*args, **kw)
    T1623["own_pair"] = [int(pc.q_chunk_size), int(pc.k_chunk_size)]
    last = None
    for pair in PAIRS:
        cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
            q_chunk_size=pair[0],
            k_chunk_size=pair[1],
            exp_approx_mode=pc.exp_approx_mode,
            min_blocked_pack_tiles=pc.min_blocked_pack_tiles,
            matmul_math_fidelity=pc.matmul_math_fidelity,
        )
        try:
            out = _ring_stock(*args, **{**kw, "program_config": cfg})
            ttnn.synchronize_device(kw["mesh_device"])
        except Exception as e:  # the op refused this pair: keep its first line, try the next
            last = e
            T1623["refused"].append({"pair": list(pair), "error": str(e).strip().splitlines()[0][:400]})
            logger.warning(f"T1623 fp32 attention op refused chunk pair {pair}: {T1623['refused'][-1]['error']}")
            continue
        T1623["pair"] = list(pair)
        _T1623_PC["pc"] = cfg
        logger.info(f"T1623 fp32 attention op runs with chunk pair {pair} (the model's own: {T1623['own_pair']})")
        return out
    raise last


def _arm_fp32(tr):
    """fp32 accumulation on every block's attention op of the transformer `tr`; idempotent (a transformer the pipeline
    built again is armed again)."""
    assert os.environ.get("TT_DIT_TRACE_STORE") != "1", "T1623: the trace store is on: a stored trace could be replayed"
    assert "MINIMAX_H3_SDPA_MM_FIDELITY" not in os.environ, "T1623: the fp32 path refuses a matmul fidelity"
    n = 0
    for i, block in enumerate(tr.transformer_blocks):
        attn = block.attn
        if getattr(attn.sdpa_compute_kernel_config, "fp32_dest_acc_en", False):
            continue
        assert attn.sdpa_matmul_fidelity is None, f"block {i}: sdpa_matmul_fidelity {attn.sdpa_matmul_fidelity}"
        assert attn.use_ring and not attn.use_exp_ring_sdpa, f"block {i}: use_ring {attn.use_ring}, exp ring {attn.use_exp_ring_sdpa}"
        attn.sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            tr.mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True
        )
        n += 1
    ttnn.transformer.ring_joint_scaled_dot_product_attention = _ring_fp32
    if n:
        T1623["armed_blocks"] += n
        logger.info(f"T1623 armed fp32 accumulation on the attention op of {n} blocks (transformer {id(tr):#x})")
    return n


def _fp32_state(pipeline):
    """What a record says of the arm: the counters and, per block of the live transformer, whether fp32 is on."""
    tr = getattr(pipeline, "_transformer", None)
    on = [bool(getattr(b.attn.sdpa_compute_kernel_config, "fp32_dest_acc_en", False)) for b in tr.transformer_blocks] if tr is not None else []
    return {**{k: (list(v) if isinstance(v, list) else v) for k, v in T1623.items()}, "blocks": len(on), "blocks_fp32": sum(on), "pairs": [list(p) for p in PAIRS]}


def _run(mesh_device):
    todo = _plan()
    if all((ROOT / f"{c['name']}.mp4").exists() for c in todo if not c["swap"] and not c["warm"]):
        (ROOT / "done").write_text("all clips exist\n")
        return
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    cache.load_model = _load_model  # stays for the whole run: residency may load a module at its first use
    t0 = time.perf_counter()
    assert FIRST in ("flash", "hyperflow", "lightx2v"), f"T1205_FIRST={FIRST}"
    if FIRST in ("hyperflow", "lightx2v"):
        lora = ADAPTER if FIRST == "hyperflow" else LIGHT
        assert lora and Path(lora).is_file(), f"no adapter file for {FIRST}: '{lora}'"
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=lora, lora_strength=1.0)
    else:
        vsa = {"vsa_config": pm.MiniMaxH3VSAConfig(sparsity=float(VSA))} if VSA else {}
        # fit512: a rung every 512 rows (64-row tiles x 8 devices), so a VSA request pads to its own shortest length
        extra = (
            set(range(19456, max(pm.MINIMAX_H3_BUCKET_LADDER_4X8) + 1, 512))
            if LADDER == "fit512"
            else {int(x) for x in LADDER.split(",") if x}
        )
        ladder = {"bucket_ladder": tuple(sorted(set(pm.MINIMAX_H3_BUCKET_LADDER_4X8) | extra))} if extra else {}
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH, **vsa, **ladder)
    live = FIRST
    if FP32:
        assert FIRST == "flash" and getattr(pipeline, "_transformer", None) is not None, "T1623: no built Flash transformer to arm"
        _arm_fp32(pipeline._transformer)
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": list(loads),
        "tree": os.environ.get("T1205_SHA"),
        "first": FIRST,
        "flash_path": FLASH,
        "adapter": {"hyperflow": ADAPTER, "lightx2v": LIGHT}.get(FIRST),
        "lora_path": str(getattr(pipeline, "lora_path", "")) or None,
        "hyperflow_grid": getattr(pipeline, "hyperflow", None) is not None,
        "flash": {
            k: _plain(getattr(pipeline, k, "(no such attribute)"))
            for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")
        },
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "warm_up": "warmup=False; warm-up clips rendered by the driver instead",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
        "t1623": _fp32_state(pipeline),
    }
    _append("setup.jsonl", setup)
    logger.info(
        f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}"
    )

    image = Image.open(FRAME).convert("RGB")
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req and "noise_sha256" not in req:  # the request's own draw is the first one
            try:
                req["noise_sha256"] = _save_noise(req["seed"], out, kw, req["kind"])
            except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    last = None
    if any(c.get("mode") == "e" for c in todo):
        last = Image.open(END).convert("RGB")
        assert last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
    decode0 = pipeline._decode_video
    held = {}

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["args"] = (
            vae_,
            int(num_latent_frames),
            int(latent_height),
            int(latent_width),
            int(num_condition_video_rows),
        )
        req["decode_geometry"] = list(held["args"][1:])
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        return decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )

    pipeline._decode_video = decode
    pm.draw_request_latents = draw
    rendered = 0
    seen, grids = set(), set()
    try:
        for i, c in enumerate(todo):
            name = c["name"]
            if c["swap"]:
                # a swap is redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                if _left() < 150:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, a swap and its clip need about 150 s")
                _swap(pipeline, c["swap"])
                live = c["swap"]
                seen.clear()  # the traces went with the old transformer
                grids.clear()
                continue
            frames, kind = c["frames"], (c["model"], c["scene"], c["mode"], c["frames"], c["forwards"])
            assert c["model"] == live, f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    if not x["warm"] and (x["model"], x["scene"], x["mode"], x["frames"], x["forwards"]) == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            key = f"clip_s_{SHORT[c['model']]}n{frames}_f{c['forwards']}_{c['mode']}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = (
                40.0
                if rendered == 0
                else COLD_S[frames]
                if kind not in seen
                else _times().get(key, WARM_S[frames]) + 15
            )
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, (c["model"], c["forwards"]) not in grids
            clip_s = _render(pipeline, c, req, image, rendered == 0, last)
            rendered += 1
            if not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
            seen.add(kind)
            grids.add((c["model"], c["forwards"]))
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        cache.load_model = _orig_load_model
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
