# t1886 device driver of sides par / par0: the reference-voice encoder alone, as the Flash pipeline builds it
# (`_build_audio_encoder`: one 604-hop device shape, the pad rows zeroed after each conv), against the authors'
# AutoencoderKLMiniMaxH3Audio on CPU fp32 (vae_audio_mod.py beside this file), for ltx-rt-mac's contract (its note
# 48d5642ba8048e7b). par: the preset's split across chips (t_factor 8, 608 physical hops); par0: the split off
# (MINIMAX_H3_AUDIO_T_SHARD=0, 604 physical hops). Per length (1, 799, 800, 801, 204000 and 483200 random samples,
# and voice.wav), both stereo rows:
#   A  the device encode in the one fixed shape (the candidate), R the authors' encode at the hop-padded own length,
#   B  the device encode at the own length (pad_samples 0: no pad at all with the split off).
# Rows (par.jsonl, one per length): A against R, B against R and A against B for the posterior mean (all rows, the
# last 16, each stereo row) and for logs, the normalized packed rows of the real encode_references from A and from R,
# the program-cache entries before and after each encode, and the masks alive before and after the release.
# The tensors go to par.pt, so the two jobs are set against each other on the host. No clip is rendered.
# Task 1892 (the shard edges): T1886_LENGTHS=<samples,...> replaces the length list (each case's noise then comes from
# a generator seeded by its length, and voice.wav is left out); par.pt is written after the A loop and after each B;
# a B with under 60 s to T1809_DEADLINE is skipped with a row; T1886_SMALL_B=1 also tries B under 64 hops with the
# split on (a refused shape is an error row), last, and then encodes the longest case once more in the fixed shape
# (row A2: bit-equal to its A or not).
import importlib.util
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import torch

WANT_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1886 refused: not this job's env: {_bad}")

_spec = importlib.util.spec_from_file_location("drive1808_base", os.environ["T1870_BASE"])
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors.torch import load_file  # noqa: E402
from vae_audio_mod import AutoencoderKLMiniMaxH3Audio  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import packing_ref2va as rp  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import references  # noqa: E402

HOP = references.MINIMAX_H3_AUDIO_HOP
PAD = references.MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS * HOP
_OWN = [int(n) for n in os.environ.get("T1886_LENGTHS", "").split(",") if n.strip()]
LENGTHS = _OWN or [1, 799, 800, 801, 204000, PAD]
SMALL_B = os.environ.get("T1886_SMALL_B") == "1"
DEADLINE = int(os.environ.get("T1809_DEADLINE") or 0)
STOP = []


def _cmp(a, b):  # b is the reference; the denominator of rel_rmse is b's RMS
    a, b = a.double(), b.double()
    diff = a - b
    rmse, den = diff.pow(2).mean().sqrt().item(), b.pow(2).mean().sqrt().item()
    row = {"equal": bool(torch.equal(a, b)), "max_abs": diff.abs().max().item(), "rmse": rmse, "ref_rms": den,
           "rel_rmse": rmse / den if den else None, "ref_min": b.min().item(), "ref_max": b.max().item()}
    if a.numel() > 2 and a.std() > 0 and b.std() > 0:
        row["pcc"] = torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
    return {k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()}


def _both(a, b):  # (2, C, T) each: all rows, the last 16 rows, each stereo row
    return {"all": _cmp(a, b), "last16": _cmp(a[..., -16:], b[..., -16:]),
            "stereo_max_abs": [_cmp(a[i], b[i])["max_abs"] for i in range(a.shape[0])]}


import pytest  # noqa: E402


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1886par(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
    root = d.ROOT
    root.mkdir(parents=True, exist_ok=True)
    (root / "par.jsonl").unlink(missing_ok=True)

    def put(row):
        with open(root / "par.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print("PAR", json.dumps(row)[:1500], flush=True)

    torch.set_num_threads(16)
    folder = Path(os.environ["MINIMAX_H3_MODEL_PATH"]) / "audio_vae"
    cfg = json.load(open(folder / "config.json"))
    lat_mean, lat_std = cfg["latents_mean"], cfg["latents_std"]
    ref = AutoencoderKLMiniMaxH3Audio(**{k: v for k, v in cfg.items() if not k.startswith("_")}).eval()
    ref.load_state_dict(load_file(str(folder / "diffusion_pytorch_model.safetensors")))

    t0 = time.time()
    pipeline = d.pf.MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=d.weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
        dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=d.FLASH)
    enc = pipeline._prepare_audio_encoder()
    trunk = enc.encoder
    pc = trunk.parallel_config
    factor = pc.factor if pc is not None else 1
    entries = mesh_device.num_program_cache_entries
    alive = lambda: sum(len(getattr(m, "_tail_mask_cache", {})) for m in (trunk, *trunk.block))  # noqa: E731
    at_release = []
    release0 = trunk.release_tail_masks
    try:
        trunk.release_tail_masks = lambda: (at_release.append(alive()), release0())[1]
    except Exception as exc:  # noqa: BLE001 (the masks alive at the release are then not read)
        put({"kind": "note", "release_hook": repr(exc)[:200]})
    put({"kind": "load", "sha": os.environ.get("T1809_SHA"), "job": os.environ.get("T1809_JOB"), "t_factor": factor,
         "audio_t_shard": bool(pipeline.audio_t_shard), "pad_samples": enc.pad_samples, "split_mode": enc.split_mode,
         "pad_policy": pipeline._reference_audio_pad_to_max_duration, "pipeline": type(pipeline).__name__,
         "encoder": type(enc).__module__, "mesh": list(tuple(mesh_device.shape)), "load_s": round(time.time() - t0, 1),
         "torch": torch.__version__, "programs": entries()})
    assert enc.pad_samples == PAD and pipeline._reference_audio_pad_to_max_duration is False

    if _OWN:
        assert all(0 < n <= PAD for n in LENGTHS) and len(set(LENGTHS)) == len(LENGTHS), LENGTHS
        cases = [(f"randn{n}", torch.randn(2, n, generator=torch.Generator().manual_seed(1886 + n)) * 0.1)
                 for n in LENGTHS]
    else:
        torch.manual_seed(1886)
        cases = [(f"randn{n}", torch.randn(2, n) * 0.1) for n in LENGTHS]
        wave, rate = d.decode_reference_audio(str(d.IN / "voice.wav"))
        wave = wave.float()[..., :PAD]
        cases.append(("voice.wav", wave if wave.shape[0] == 2 else wave[:1].repeat(2, 1)))
    kept = {}

    def save():
        torch.save(kept, root / "par.pt.tmp")
        os.replace(root / "par.pt.tmp", root / "par.pt")

    for name, wave in cases:  # A: every length in the one fixed shape, before any other shape is compiled
        if STOP:
            break
        n = wave.shape[-1]
        hops = math.ceil(n / HOP)
        x = torch.nn.functional.pad(wave, (0, hops * HOP - n))[:, None]
        with torch.no_grad():
            post = ref.encode(x, return_dict=False)[0]
        r_mean, r_logs = post.mode().float(), post.logs.float()
        c0, t1, m0, n_rel = entries(), time.time(), alive(), len(at_release)
        a_mean, a_logs = enc(x)
        a_s, c1 = time.time() - t1, entries()
        a_mean, a_logs = a_mean.float().cpu(), a_logs.float().cpu()

        def rows_of(latents, x=x, wave=wave):
            def encode_audio(w):
                assert torch.equal(w, x), "encode_references pads the voice to a whole hop, as this driver does"
                return latents

            voice = rp.MiniMaxH3PreparedReference(kind="audio", has_audio=True, waveform=wave)
            _, rows = references.encode_references(
                [voice], encode_clip=None, encode_video=None, encode_audio=encode_audio, latents_mean=[0.0],
                latents_std=[1.0], audio_latents_mean=lat_mean, audio_latents_std=lat_std,
                audio_latent_channels=len(lat_mean), audio_pad_to_max_duration=False)
            return rows.float()

        rows_a, rows_r = rows_of(a_mean), rows_of(r_mean)
        kept[name] = {"x": x, "a_mean": a_mean, "a_logs": a_logs, "r_mean": r_mean, "r_logs": r_logs, "rows_a": rows_a}
        put({"kind": "A", "case": name, "samples": n, "hops": hops, "t_factor": factor, "shape": list(a_mean.shape),
             "ref_shape": list(r_mean.shape), "dtype": str(a_mean.dtype), "encode_s": round(a_s, 3),
             "programs_before": c0, "programs_after": c1, "masks_before": m0, "masks_at_release": at_release[n_rel:],
             "masks_after": alive(), "mean_A_R": _both(a_mean, r_mean), "logs_A_R": _both(a_logs, r_logs),
             "packed_rows_A_R": {"shape": list(rows_a.shape), "dtype": str(rows_a.dtype), **_cmp(rows_a, rows_r)}})
    save()
    small = lambda k: factor > 1 and k["x"].shape[-1] < 64 * HOP  # noqa: E731 (a few rows a chip)
    order = [n for n in kept if not small(kept[n])]
    if SMALL_B:  # last, the longest first: a shape the halo exchange refuses is an error row
        order += sorted((n for n in kept if small(kept[n])), key=lambda n: -kept[n]["x"].shape[-1])
    for name in order:  # B: the own length on the device (new shapes, new programs)
        k = kept[name]
        if STOP:
            break
        if DEADLINE and time.time() > DEADLINE - 60:
            put({"kind": "B", "case": name, "t_factor": factor, "skipped": "under 60 s to the deadline"})
            continue
        try:
            enc.pad_samples = 0
            c0, t1 = entries(), time.time()
            b_mean, b_logs = enc(k["x"])
            b_s, c1 = time.time() - t1, entries()
        except Exception as exc:  # noqa: BLE001 (a side read: the row says so and the job goes on)
            put({"kind": "B", "case": name, "t_factor": factor, "error": repr(exc)[:300]})
            continue
        finally:
            enc.pad_samples = PAD
        k["b_mean"], k["b_logs"] = b_mean.float().cpu(), b_logs.float().cpu()
        put({"kind": "B", "case": name, "t_factor": factor, "encode_s": round(b_s, 3), "programs_before": c0,
             "programs_after": c1, "masks_after": alive(), "mean_B_R": _both(k["b_mean"], k["r_mean"]),
             "hops": k["x"].shape[-1] // HOP, "shape": list(k["b_mean"].shape),
             "mean_A_B": _both(k["a_mean"], k["b_mean"]), "logs_A_B": _both(k["a_logs"], k["b_logs"])})
        save()
    if SMALL_B and not STOP:  # the fixed shape once more, after the small shapes and what they were refused
        name = max(kept, key=lambda n: kept[n]["x"].shape[-1])
        c0, t1 = entries(), time.time()
        a2_mean, a2_logs = enc(kept[name]["x"])
        put({"kind": "A2", "case": name, "t_factor": factor, "encode_s": round(time.time() - t1, 3),
             "programs_before": c0, "programs_after": entries(),
             "mean_A2_A": _both(a2_mean.float().cpu(), kept[name]["a_mean"]),
             "logs_A2_A": _both(a2_logs.float().cpu(), kept[name]["a_logs"])})
    save()
    if STOP:
        (root / "stopped").write_text("SIGTERM\n")
        return
    (root / "done").write_text("par\n")
