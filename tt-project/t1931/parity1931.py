"""t1931: the reference voice encoder's rows with the time split off against on (4x8, the serving device set).

The encoder is built as the pipeline builds it (`MiniMaxH3Pipeline._build_audio_encoder`, the tree's own test
`test_audio_encode_as_the_pipeline_builds_it` does the same on a pipeline object with no other module), and each
voice window is trimmed, padded and cut as `prepare_reference_waveform` and `encode_references` do it:
`waveform[:, :int(frames / fps * rate)]`, zeros to 604 hops on the host (`pad_waveform_to_max_duration`, the
pipeline's default) or to a whole hop (`pad_waveform_to_hop`), rows `[:num_latents]` kept.

Builds in one process, in this order: off (t_factor 1), on (t_factor 8), off2, on2 (each built again after the
other split's encoder was dropped; the audio CCL manager and its buffers stay, as in the pipeline). Every build
runs the same list of encodes, so a row of one build has its twin in the other at the same place in the history.
A time check runs only between encodes and before a build (T1931_STOP_AT, an epoch second): nothing cuts an encode.
Rows: T1931 ROW {json} in the log and in <root>/rows.jsonl; the encoded rows as <root>/<build>-<case>.npy.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import decode_reference_audio
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline, resolve_mesh_preset
from models.tt_dit.pipelines.minimax_h3.references import (
    MINIMAX_H3_AUDIO_HOP,
    MINIMAX_H3_FPS,
    MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS,
    pad_waveform_to_hop,
    pad_waveform_to_max_duration,
    prepare_reference_waveform,
    reference_media_key,
)
from models.tt_dit.tests.models.minimax_h3.common import load_config, weights_subdir
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ.get("T1931_ROOT") or ".")
IN = Path(os.environ.get("T1931_IN") or ".")
STOP_AT = float(os.environ.get("T1931_STOP_AT") or 0)
BUILDS = [b for b in (os.environ.get("T1931_BUILDS") or "off,on,off2,on2").split(",") if b]
BUILD_NEED = float(os.environ.get("T1931_BUILD_NEED") or 200)  # a build whose kernels may be cold
RATE = 32000
HOP = MINIMAX_H3_AUDIO_HOP
MAX_HOPS = MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS
PART = 76  # hops per time part with the split on: 608 hops over the 8 columns

# (case, voice, window in seconds or frames, host pad). A window in frames is the clip length the pipeline trims a
# voice to (frames / fps). `long` is the four staged voices one after the other, cut at 604 hops.
F = lambda frames: frames / MINIMAX_H3_FPS  # noqa: E731
MAX_CASES = [
    ("c01-male0-10s", "male0", F(243), "max"),  # the 10 s job's own encode: male0 whole (6.375 s, 255 hops)
    ("c02-male0-10s-again", "male0", F(243), "max"),  # the same voice twice
    ("c03-long-10s", "long", F(243), "max"),  # 405 hops
    ("c04-long-2s", "long", F(51), "max"),  # 85 hops, a shorter window after a longer one
    ("c05-long-6.6s", "long", F(159), "max"),  # 265 hops
    ("c06-long-3.3s", "long", F(79), "max"),  # 105333 samples: not a whole hop (132 after the host pad)
    ("c07-long-5s", "long", F(123), "max"),  # 205 hops
    ("c08-long-1.9s", "long", 1.9, "max"),  # 76 hops: one whole time part
    ("c09-long-3.8s", "long", 3.8, "max"),  # 152 hops: two whole time parts
    ("c10-long-15s", "long", F(363), "max"),  # 604 hops: the encoder's whole length
    ("c11-long-2s-again", "long", F(51), "max"),  # the short window again, after the longest
    ("c12-male0-10s-third", "male0", F(243), "max"),
    ("c13-male0-2s", "male0", F(51), "max"),  # a short window of the control's voice (85 hops)
    ("c14-male0-5s", "male0", F(123), "max"),  # 205 hops
    ("c15-male0-3.3s", "male0", F(79), "max"),  # not a whole hop
]
HOP_CASES = [
    ("h01-male0-10s", "male0", F(243), "hop"),
    ("h02-long-2s", "long", F(51), "hop"),
    ("h03-long-3.3s", "long", F(79), "hop"),
    ("h04-long-5s", "long", F(123), "hop"),
    ("h05-long-1.9s", "long", 1.9, "hop"),
    ("h06-long-10s", "long", F(243), "hop"),
    ("h07-long-2s-again", "long", F(51), "hop"),
    ("h08-male0-10s-again", "male0", F(243), "hop"),
]
REBUILD_CASES = [MAX_CASES[0], MAX_CASES[3], MAX_CASES[2], MAX_CASES[10], HOP_CASES[1]]
# a repeat against the first encode of the same window in the same build
REPEATS = {
    "c02-male0-10s-again": "c01-male0-10s",
    "c12-male0-10s-third": "c01-male0-10s",
    "c11-long-2s-again": "c04-long-2s",
    "h07-long-2s-again": "h02-long-2s",
    "h08-male0-10s-again": "h01-male0-10s",
    "c13-male0-2s": "c04-long-2s",  # `long` starts with male0: these three windows hold the same samples
    "c14-male0-5s": "c07-long-5s",
    "c15-male0-3.3s": "c06-long-3.3s",
}
# a pad-to-hop encode against the pad-to-max encode of the same window in the same build
PAD_TWINS = {
    "h01-male0-10s": "c01-male0-10s",
    "h02-long-2s": "c04-long-2s",
    "h03-long-3.3s": "c06-long-3.3s",
    "h04-long-5s": "c07-long-5s",
    "h05-long-1.9s": "c08-long-1.9s",
    "h06-long-10s": "c03-long-10s",
}

# Builds whose name ends with p (offp, onp; a second job): the four cases, then every persistent buffer of the audio CCL
# manager is filled with POISON in place (as the manager zero-fills it once, at its first use), then the four again.
POISON = 512.0  # exact in bfloat16
POISON_CASES = [MAX_CASES[0], MAX_CASES[3], MAX_CASES[2], MAX_CASES[9]]
POISON_RUN = POISON_CASES + [("POISON", None, 0.0, None)] + [(c + "p", v, sec, pad) for c, v, sec, pad in POISON_CASES]


def _buffers(manager):
    for key, buffers in list(getattr(manager, "_ping_pong_buffer_cache", {}).items()):
        try:
            name = [str(key[0]), [int(x) for x in key[1]], str(key[2])]
        except Exception:  # noqa: BLE001
            name = [str(key)]
        yield name, list(buffers)


def _poison_fill(manager, build):
    filled, errors, keys = 0, [], []
    for name, buffers in _buffers(manager):
        keys.append(name)
        for buf in buffers:
            try:
                ttnn.fill(buf, POISON, output_tensor=buf)
                filled += 1
            except Exception as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {str(e)[:160]}")
    ttnn.synchronize_device(manager.mesh_device)
    _row(kind="poison-fill", build=build, value=POISON, keys=len(keys), buffers=filled, errors=errors[:3])
    _poison_left(manager, build, "after-fill", keys_max=2)


def _poison_left(manager, build, when, keys_max=64):
    """Elements that still hold POISON, per buffer, on the 8 devices of mesh row 0 (the 8 time parts)."""
    for n, (name, buffers) in enumerate(_buffers(manager)):
        if n >= keys_max or _left() < 60:
            break
        for index, buf in enumerate(buffers):
            try:
                parts = ttnn.get_device_tensors(buf)[:8]
                left, size, first = [], [], []
                for part in parts:
                    t = ttnn.to_torch(part).float()
                    hit = t == POISON
                    left.append(int(hit.sum()))
                    size.append(int(t.numel()))
                    spans = []  # per axis: first and last index with poison left, and how many indices
                    for axis in range(hit.dim()):
                        others = [d for d in range(hit.dim()) if d != axis]
                        along = (hit.sum(dim=others) > 0 if others else hit).nonzero().flatten()
                        spans.append([int(along[0]), int(along[-1]), int(along.numel())] if along.numel() else None)
                    first.append(spans if left[-1] else None)
                _row(kind="poison-left", build=build, when=when, key=name, buffer=index, left=left, size=size, spans=first)
            except Exception as e:  # noqa: BLE001
                _row(kind="poison-left", build=build, when=when, key=name, buffer=index, error=f"{type(e).__name__}: {str(e)[:200]}")


_MESHES = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")]
_stop = {"sig": False}


def _row(**row):
    row["t"] = round(time.time(), 1)
    line = json.dumps(row, sort_keys=True)
    logger.info(f"T1931 ROW {line}")
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _left() -> float:
    return STOP_AT - time.time() if STOP_AT else 1e9


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _compare(kind: str, case: str, a_name: str, b_name: str, a: np.ndarray, b: np.ndarray, **more):
    """a, b: (2, C, T) kept rows. The first row (time index) that differs, and its time part with the split on."""
    row = dict(kind=kind, case=case, a=a_name, b=b_name, shape=list(a.shape), **more)
    if a.shape != b.shape:
        _row(equal=False, why=f"shapes {a.shape} and {b.shape}", **row)
        return
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    equal = bool(np.array_equal(a, b))
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    pcc = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
    row.update(equal=equal, max_abs=float(diff.max()), pcc=pcc, absmax_a=float(np.abs(a).max()))
    if not equal:
        per_t = diff.max(axis=(0, 1))  # (T,)
        bad = np.nonzero(per_t > 0)[0]
        worst = np.unravel_index(int(diff.argmax()), diff.shape)
        row.update(
            first_row=int(bad[0]),
            first_part=int(bad[0] // PART),
            last_row=int(bad[-1]),
            rows_differ=int(bad.size),
            worst_at=[int(i) for i in worst],
            parts_differ=sorted({int(t // PART) for t in bad}),
            nan_a=int(np.isnan(a).sum()),
            nan_b=int(np.isnan(b).sum()),
        )
    _row(**row)


def _voices():
    waves = {}
    for name in ("male0", "female0", "male1", "female6"):
        wave, rate = decode_reference_audio(str(IN / f"{name}.wav"))
        assert rate == RATE, f"{name}: {rate} Hz"  # no resample between the file and the encoder
        waves[name] = torch.as_tensor(wave).to(torch.float32)
        assert waves[name].shape[0] == 2, tuple(waves[name].shape)
    long = torch.cat([waves["male0"], waves["female0"], waves["male1"], waves["female6"]], dim=1)[:, : MAX_HOPS * HOP]
    assert long.shape[1] == MAX_HOPS * HOP, tuple(long.shape)
    return {"male0": waves["male0"], "long": long.contiguous()}


def _encode(encoder, voices, case, voice, seconds, pad):
    """One encode as `encode_references` does it. Returns the kept rows (2, C, num_latents) and the row's facts."""
    window = prepare_reference_waveform(voices[voice], RATE, RATE, max_duration=seconds)
    num_latents = -(-window.shape[-1] // HOP)
    padded = (pad_waveform_to_max_duration if pad == "max" else pad_waveform_to_hop)(window)
    start = time.perf_counter()
    mean, _ = encoder(padded[:, None])
    took = time.perf_counter() - start
    mean = mean.float().cpu().numpy()
    kept = np.ascontiguousarray(mean[:, :, :num_latents])
    facts = dict(
        case=case,
        voice=voice,
        pad=pad,
        window_s=round(seconds, 4),
        samples=int(window.shape[-1]),
        hops=num_latents,
        whole_hop=window.shape[-1] % HOP == 0,
        whole_part=num_latents % PART == 0,
        fed_hops=int(padded.shape[-1] // HOP),
        out_shape=list(mean.shape),
        wave=reference_media_key(window)[2][:12],
        sha=_sha(kept),
        sha_all=_sha(mean),
        s=round(took, 3),
    )
    return kept, mean, facts


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1931_voice_split_parity(mesh_device):
    from safetensors.torch import load_file

    from models.tt_dit.models.audio_vae.minimax_h3.convert_minimax_h3_audio import convert_minimax_h3_audio_state_dict

    signal.signal(signal.SIGTERM, lambda *_: _stop.__setitem__("sig", True))
    ROOT.mkdir(parents=True, exist_ok=True)
    weights_dir = weights_subdir("audio_vae")
    assert weights_dir, "no audio_vae under MINIMAX_H3_MODEL_PATH"
    converted = convert_minimax_h3_audio_state_dict(
        load_file(os.path.join(weights_dir, "diffusion_pytorch_model.safetensors"))
    )
    encoder_state = {
        k: v for k, v in converted.items() if k.startswith(("encoder.", "pre_block.", "mean_proj.", "logs_proj."))
    }
    voices = _voices()
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.mesh_device = mesh_device
    pipeline.audio_config = load_config(weights_dir)
    pipeline.audio_ccl_manager = CCLManager(
        mesh_device=mesh_device,
        num_links=resolve_mesh_preset(tuple(mesh_device.shape))["num_links"],
        topology=ttnn.Topology.Linear,
    )
    _row(kind="start", builds=BUILDS, left_s=round(_left()), mesh=list(tuple(mesh_device.shape)), max_hops=MAX_HOPS)

    rows: dict[tuple[str, str], np.ndarray] = {}  # (build, case) -> kept rows
    for build, case in ((p.stem.split("-", 1)[0], p.stem.split("-", 1)[1]) for p in sorted(ROOT.glob("*.npy"))):
        if (ROOT / f"done-{build}").exists():
            rows[(build, case)] = np.load(ROOT / f"{build}-{case}.npy")
    cost: dict[bool, float] = {}  # split -> seconds of a build with its first encode
    stopped = None
    try:
        for build in BUILDS:
            if (ROOT / f"done-{build}").exists():
                _row(kind="build-skipped", build=build, why="done in an earlier job of this tag")
                continue
            t_shard = build.startswith("on")
            need = cost[t_shard] * 1.5 + 15 if t_shard in cost else BUILD_NEED
            if _stop["sig"] or _left() < need:
                stopped = f"before build {build}: {round(_left())} s left, {round(need)} s needed"
                break
            start = time.perf_counter()
            pipeline._preset_audio_t_shard = t_shard
            pipeline._build_audio_encoder()
            encoder = pipeline._audio_encoder
            encoder.load_torch_state_dict(dict(encoder_state))
            built = time.perf_counter() - start
            silence = torch.zeros(2, 1, MAX_HOPS * HOP)
            start = time.perf_counter()
            encoder(silence)  # compiles, as the pipeline's warm-up does for a kept encoder
            first = time.perf_counter() - start
            cost[t_shard] = built + first
            _row(
                kind="build",
                build=build,
                t_shard=t_shard,
                t_sharded=pipeline._audio_encoder_t_sharded,
                build_s=round(built, 2),
                first_encode_s=round(first, 2),
            )
            cases = REBUILD_CASES if build.endswith("2") else POISON_RUN if build.endswith("p") else MAX_CASES + HOP_CASES
            slowest, ran = first if build.endswith("2") else 5.0, 0
            for case, voice, seconds, pad in cases:
                if _stop["sig"] or _left() < max(10.0, 3 * slowest):
                    stopped = f"in build {build} before {case}: {round(_left())} s left"
                    break
                if case == "POISON":
                    _poison_fill(pipeline.audio_ccl_manager, build)
                    continue
                kept, _, facts = _encode(encoder, voices, case, voice, seconds, pad)
                slowest, ran = max(slowest if ran else 0.0, facts["s"]), ran + 1
                np.save(ROOT / f"{build}-{case}.npy", kept)
                rows[(build, case)] = kept
                _row(kind="encode", build=build, **facts)
                if build.endswith("p") and case.endswith("p") and (build, case[:-1]) in rows:  # after the fill against before
                    _compare("poison", case, f"{build}:{case[:-1]}", f"{build}:{case}", rows[(build, case[:-1])], kept)
                first_case = REPEATS.get(case)
                if first_case and (build, first_case) in rows:
                    _compare("repeat", case, f"{build}:{first_case}", f"{build}:{case}", rows[(build, first_case)], kept)
                twin = PAD_TWINS.get(case)
                if twin and (build, twin) in rows:
                    _compare("padpath", case, f"{build}:{twin}", f"{build}:{case}", rows[(build, twin)], kept)
                base = build.rstrip("2")
                if build.endswith("2") and (base, case) in rows:  # the same split, built again after the other one
                    _compare("rebuild", case, f"{base}:{case}", f"{build}:{case}", rows[(base, case)], kept)
                for other in ("off", "off2", "offp") if t_shard else ("on", "on2", "onp"):  # split off against on
                    if (other, case) in rows:
                        a, b = (other, build) if t_shard else (build, other)
                        _compare(
                            "split", case, f"{a}:{case}", f"{b}:{case}", rows[(a, case)], rows[(b, case)],
                            hops=facts["hops"], pad=pad, voice=voice,
                        )
            if build.endswith("p") and not stopped:
                _poison_left(pipeline.audio_ccl_manager, build, "after-encodes")
            trunk = encoder.encoder
            masks = sum(len(getattr(m, "_tail_mask_cache", None) or ()) for m in (trunk, *trunk.block))
            _row(kind="build-end", build=build, encodes=ran, tail_masks_left=masks, stopped=bool(stopped))
            del encoder, trunk, pipeline._audio_encoder
            gc.collect()
            if stopped:
                break
            (ROOT / f"done-{build}").touch()
    except BaseException as e:  # noqa: BLE001
        (ROOT / "failed").write_text(traceback.format_exc())
        _row(kind="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
        raise
    if stopped:
        (ROOT / "warmstop").write_text(stopped + "\n")
        _row(kind="stopped", why=stopped)
    else:
        (ROOT / "done").touch()
        _row(kind="done", builds=BUILDS)
