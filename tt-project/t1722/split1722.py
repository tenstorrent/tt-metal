"""Task 1722, device job 1: where the H3 audio encoder's forward (0.74 s for a new reference soundtrack) goes.

Encoder only, built as the pipeline builds it for `ref2va` (stereo over the mesh rows, unsharded in time, fp32), fed
the real reference soundtracks of task 1707. One JSON row per arm in $T1722_OUT/results.jsonl, written as each ends:

  served    the encoder's own forward, as the pipeline calls it (604 hops)
  staged    the same forward in parts, a device sync after each part (seconds per part)
  dispatch  the same parts with no sync: seconds until the op calls return, then the wait for the device
  nologs    without the logs conv and its readback (the pipeline uses the mean only)
  short<N>  the same encoder on a soundtrack padded to N hops instead of 604 (a shorter program)
  tshard8   a second encoder, time-sharded over the 8 columns (MINIMAX_H3_AUDIO_T_SHARD=1)
  traced    the device part replayed from a captured trace

Every arm gives the sha256 of the rows the pipeline keeps (mean[:, :, :num_latents]) and the largest difference from arm served.
"""

import hashlib
import json
import os
import signal
import statistics
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.tt_dit.layers.audio_ops import Snake
from models.tt_dit.models.audio_vae.minimax_h3.convert_minimax_h3_audio import convert_minimax_h3_audio_state_dict
from models.tt_dit.models.audio_vae.minimax_h3.encoder_minimax_h3_audio import (
    MiniMaxH3AudioEncoder,
    MiniMaxH3AudioEncoderBlock,
    _snake_row_major,
)
from models.tt_dit.parallel.config import ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import decode_reference_audio, prepare_reference_waveform
from models.tt_dit.pipelines.minimax_h3.references import pad_waveform_to_max_duration
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES, load_config, psnr, weights_subdir
from models.tt_dit.utils.tracing import Tracer

OUT = Path(os.environ.get("T1722_OUT", "/tmp/t1722-split"))
DEADLINE = float(os.environ.get("T1722_DEADLINE", "0"))
ARMS = os.environ.get("T1722_ARMS", "served,staged,dispatch,nologs,short,tshard8,traced").split(",")
HOP = 800
RATE = 32000
clock = time.perf_counter


def _row(rec):
    load1 = Path("/proc/loadavg").read_text().split()[0]
    rec = {"box": "blx04", "sha": os.environ.get("T1722_SHA", "?"), "load1": float(load1), **rec}
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("T1722_ROW", json.dumps(rec), flush=True)


def _on_term(signum, frame):
    """A preemption: end the test at once through pytest's own teardown (the mesh closes); a second signal is ignored."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stopped").write_text("SIGTERM\n")
    raise KeyboardInterrupt("SIGTERM")


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _sha(rows):
    return hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()[:12]


def _stats(seconds):
    return {"best": round(min(seconds), 4), "median": round(statistics.median(seconds), 4), "n": len(seconds)}


def _waveform(path):
    wave, rate = decode_reference_audio(str(path))
    return prepare_reference_waveform(wave, rate, RATE, max_duration=10.0)


def _pad(waveform, hops):
    return torch.nn.functional.pad(waveform, (0, hops * HOP - waveform.shape[-1]))


def _build(mesh_device, state, config, factor):
    pc = ParallelFactor(factor=factor, mesh_axis=1) if factor > 1 else None
    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Linear) if pc else None
    encoder = MiniMaxH3AudioEncoder(
        encoder_dim=config["encoder_dim"],
        encoder_rates=tuple(config["encoder_rates"]),
        latent_dim=config["latent_dim"],
        latent_channels=config["latent_channels"],
        num_attention_heads=config["num_attention_heads"],
        mesh_device=mesh_device,
        stereo_split_axis=0,
        parallel_config=pc,
        ccl_manager=ccl,
        split_mode="weight",
    )
    t0 = clock()
    encoder.load_torch_state_dict(dict(state))
    return encoder, clock() - t0


def _upload_host(encoder, wave_B1T, mesh_device, *, device):
    """The encoder's own input staging: (B, 1, T) -> (rows, T, 1) on the mesh, one channel a mesh row."""
    x = wave_B1T.transpose(1, 2).float().contiguous()
    rows, cols = tuple(mesh_device.shape)
    x = x[[i % wave_B1T.shape[0] for i in range(rows)]]
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, None))
    return ttnn.from_torch(
        x,
        device=mesh_device if device else None,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=encoder.dtype,
        mesh_mapper=mapper,
    )


def _read(tensor, mesh_device, batch):
    shards = ttnn.get_device_tensors(tensor)
    cols = tuple(mesh_device.shape)[1]
    return torch.cat([ttnn.to_torch(shards[r * cols]).float() for r in range(batch)], dim=0)


def _staged(encoder, wave_B1T, mesh_device, *, sync, logs=True):
    """`MiniMaxH3AudioEncoder.forward` (unsharded, stereo split) in parts. Returns (mean_BCT, seconds per part)."""
    parts = {}

    def mark(name, t0):
        if sync:
            ttnn.synchronize_device(mesh_device)
        parts[name] = parts.get(name, 0.0) + clock() - t0

    batch = wave_B1T.shape[0]
    t0 = clock()
    x = _upload_host(encoder, wave_B1T, mesh_device, device=False)
    parts["host_prep"] = clock() - t0
    t0 = clock()
    x = x.to(mesh_device)
    mark("upload", t0)
    blocks = 0
    for layer in encoder.encoder.block:
        t0 = clock()
        if isinstance(layer, Snake):
            x = _snake_row_major(layer, x)
            name = "trunk_snake"
        elif isinstance(layer, MiniMaxH3AudioEncoderBlock):
            x = layer(x, tail_rows=0)
            blocks += 1
            name = f"trunk_block{blocks}_x{layer.stride}"
        else:
            x = layer(x)
            name = "trunk_conv_in" if blocks == 0 else "trunk_conv_out"
        mark(name, t0)
    t0 = clock()
    projected = encoder.pre_block(ttnn.to_layout(x, ttnn.TILE_LAYOUT))
    projected = ttnn.to_layout(projected, ttnn.ROW_MAJOR_LAYOUT)
    mark("pre_block", t0)
    t0 = clock()
    mean_dev = encoder.mean_proj(projected)
    mark("mean_proj", t0)
    if not sync:
        t0 = clock()
        ttnn.synchronize_device(mesh_device)
        parts["device_wait"] = clock() - t0
    t0 = clock()
    mean = _read(mean_dev, mesh_device, batch)
    parts["mean_read"] = clock() - t0
    if logs:
        t0 = clock()
        logs_dev = encoder.logs_proj(projected)
        mark("logs_proj", t0)
        t0 = clock()
        _read(logs_dev, mesh_device, batch)
        parts["logs_read"] = clock() - t0
    return mean.transpose(1, 2).contiguous(), parts


def _repeat(fn, n):
    seconds, last = [], None
    for _ in range(n):
        t0 = clock()
        last = fn()
        seconds.append(clock() - t0)
    return seconds, last


def _mean_parts(runs):
    keys = runs[0].keys()
    return {k: round(statistics.median(r[k] for r in runs), 4) for k in keys}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1722_split(mesh_device):
    OUT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, _on_term)
    weights_dir = weights_subdir("audio_vae")
    assert weights_dir, "no audio_vae weights"
    config = load_config(weights_dir)
    converted = convert_minimax_h3_audio_state_dict(
        load_file(os.path.join(weights_dir, "diffusion_pytorch_model.safetensors"))
    )
    state = {k: v for k, v in converted.items() if k.startswith(("encoder.", "pre_block.", "mean_proj.", "logs_proj."))}
    waves = {name: _waveform(os.environ[f"T1722_{name.upper()}"]) for name in ("a5", "a8")}
    latents = {name: -(-w.shape[-1] // HOP) for name, w in waves.items()}
    full = {name: pad_waveform_to_max_duration(w)[:, None] for name, w in waves.items()}
    full_hops = full["a8"].shape[-1] // HOP
    _row({"arm": "setup", "mesh": list(tuple(mesh_device.shape)), "full_hops": full_hops, "latents": latents})

    encoder, load_s = _build(mesh_device, state, config, 1)
    kept = {}  # name -> the rows the pipeline keeps, from arm served

    def keep(name, mean_BCT):
        return mean_BCT[:, :, : latents[name]]

    def compare(name, mean_BCT):
        rows = keep(name, mean_BCT)
        ref = kept[name]
        return {
            "sha": _sha(rows),
            "equal": bool(torch.equal(rows, ref)),
            "max_abs": float((rows - ref).abs().max()),
            "psnr_db": round(psnr(ref, rows), 2),
        }

    # served: cold call, then warm calls, alternating the two soundtracks as new requests would.
    t0 = clock()
    mean, _ = encoder(full["a5"])
    cold = clock() - t0
    for name in ("a5", "a8"):
        seconds, (mean, _) = _repeat(lambda: encoder(full[name]), 5)
        kept[name] = keep(name, mean).clone()
        _row(
            {
                "arm": "served",
                "wave": name,
                "hops": full_hops,
                "load_s": round(load_s, 3),
                "cold_s": round(cold, 3),
                **_stats(seconds),
                "sha": _sha(kept[name]),
                "absmax": float(kept[name].abs().max()),
            }
        )

    if "staged" in ARMS:
        runs = [_staged(encoder, full["a8"], mesh_device, sync=True) for _ in range(4)][1:]
        parts = _mean_parts([r[1] for r in runs])
        _row(
            {
                "arm": "staged",
                "wave": "a8",
                "hops": full_hops,
                "total": round(sum(parts.values()), 4),
                "parts": parts,
                **compare("a8", runs[-1][0]),
            }
        )

    if "dispatch" in ARMS:
        runs = [_staged(encoder, full["a8"], mesh_device, sync=False) for _ in range(4)][1:]
        parts = _mean_parts([r[1] for r in runs])
        dispatch = sum(v for k, v in parts.items() if k.startswith(("trunk", "pre_block", "mean_proj")))
        _row(
            {
                "arm": "dispatch",
                "wave": "a8",
                "hops": full_hops,
                "total": round(sum(parts.values()), 4),
                "dispatch_s": round(dispatch, 4),
                "device_wait_s": parts["device_wait"],
                "parts": parts,
                **compare("a8", runs[-1][0]),
            }
        )

    if "nologs" in ARMS:
        seconds, last = _repeat(lambda: _staged(encoder, full["a8"], mesh_device, sync=False, logs=False), 4)
        _row({"arm": "nologs", "wave": "a8", "hops": full_hops, **_stats(seconds[1:]), **compare("a8", last[0])})

    if "short" in ARMS:
        for name, hops in (("a8", 332), ("a8", 320), ("a5", 212), ("a5", 200)):
            if _left() < 60:
                break
            wave = _pad(waves[name], hops)[:, None]
            t0 = clock()
            encoder(wave)
            first = clock() - t0
            seconds, (mean, _) = _repeat(lambda: encoder(wave), 4)
            _row(
                {
                    "arm": f"short{hops}",
                    "wave": name,
                    "hops": hops,
                    "first_s": round(first, 3),
                    **_stats(seconds),
                    **compare(name, mean),
                }
            )

    if "tshard8" in ARMS and _left() > 60:
        try:
            sharded, load_t = _build(mesh_device, state, config, tuple(mesh_device.shape)[1])
            t0 = clock()
            sharded(full["a5"])
            cold_t = clock() - t0
            for name in ("a5", "a8"):
                seconds, (mean, _) = _repeat(lambda: sharded(full[name]), 5)
                _row(
                    {
                        "arm": "tshard8",
                        "wave": name,
                        "hops": full_hops,
                        "load_s": round(load_t, 3),
                        "cold_s": round(cold_t, 3),
                        **_stats(seconds),
                        **compare(name, mean),
                    }
                )
            if _left() > 45:
                wave = _pad(waves["a8"], 336)[:, None]
                t0 = clock()
                sharded(wave)
                first = clock() - t0
                seconds, (mean, _) = _repeat(lambda: sharded(wave), 4)
                _row(
                    {
                        "arm": "tshard8_short336",
                        "wave": "a8",
                        "hops": 336,
                        "first_s": round(first, 3),
                        **_stats(seconds),
                        **compare("a8", mean),
                    }
                )
        except Exception as error:  # noqa: BLE001 - an arm that cannot run is a row, the later arms still run
            _row({"arm": "tshard8", "error": f"{type(error).__name__}: {str(error)[:300]}"})

    if "traced" in ARMS and _left() > 45:
        try:

            def device_part(x):
                trunk = encoder.encoder(x, tail_rows=0)
                projected = encoder.pre_block(ttnn.to_layout(trunk, ttnn.TILE_LAYOUT))
                return encoder.mean_proj(ttnn.to_layout(projected, ttnn.ROW_MAJOR_LAYOUT))

            tracer = Tracer(device_part, device=mesh_device, prep_run=False, clone_prep_inputs=False)
            t0 = clock()
            out = tracer(_upload_host(encoder, full["a5"], mesh_device, device=False))
            _read(out, mesh_device, 2)
            capture = clock() - t0

            def replay(name):
                parts = {}
                t0 = clock()
                x = _upload_host(encoder, full[name], mesh_device, device=False)
                parts["host_prep"] = clock() - t0
                t0 = clock()
                out = tracer(x)
                parts["copy_and_execute"] = clock() - t0
                t0 = clock()
                mean = _read(out, mesh_device, 2).transpose(1, 2).contiguous()
                parts["mean_read"] = clock() - t0
                return mean, parts

            replay("a5")
            for name in ("a5", "a8", "a5", "a8"):
                runs = [replay(name) for _ in range(3)]
                parts = _mean_parts([r[1] for r in runs])
                _row(
                    {
                        "arm": "traced",
                        "wave": name,
                        "hops": full_hops,
                        "capture_s": round(capture, 3),
                        "total": round(sum(parts.values()), 4),
                        "parts": parts,
                        **compare(name, runs[-1][0]),
                    }
                )
        except Exception as error:  # noqa: BLE001
            _row({"arm": "traced", "error": f"{type(error).__name__}: {str(error)[:300]}"})

    (OUT / "done").write_text("done\n")
