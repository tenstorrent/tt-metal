#!/usr/bin/env python
# early1841.py (task 1841): an early read of a Flash run's sound from a saved forward, before the run ends.
#
# After forward k the loop holds the audio rows xa (reference voice rows first) and the model's velocity va for the
# target rows. With timestep = 1 - sigma and next x = x + (sigma[k] - sigma[k+1]) * v, the model's own estimate of the
# clean rows at that forward is xa + sigma[k] * va. This script takes that estimate (or final rows as they are) and
# decodes it the way the authors' pipeline does (diffusers minimax_h3 decoders.py: drop the reference rows, rows are
# channel-major, (2, rows, 32) -> (2, 32, rows), times latents_std plus latents_mean, AutoencoderKLMiniMaxH3Audio.decode).
#
# Items:  NAME=pt:FILE        a forwardNN.pt of ref1841.py (the authors' run); the forward is read from the file name
#         NAME=npy:DIR:K      fKK-xa.npy and fKK-va.npy of our port's device dump (K is 0-based, as in the file names)
#         NAME=rows:FILE.npy  final rows of our port's dump, decoded as they are
#         NAME=ptrows:FILE    final-audio-latents.pt style: a tensor, decoded as it is (already unpacked or packed rows)
# Writes OUT/NAME.wav (stereo, 32 kHz, 16 bit) and one JSON line a name on stdout. CPU only.
import argparse
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np
import torch

BASE = [1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0]  # Flash, 6 forwards
AUDIO_SHIFT = 3.0
SIGMA = [AUDIO_SHIFT * b / (1 + (AUDIO_SHIFT - 1) * b) for b in BASE]

p = argparse.ArgumentParser()
p.add_argument("--audio-vae", required=True)
p.add_argument("--out", required=True)
p.add_argument("--cond-rows", type=int, default=510)
p.add_argument("--target-rows", type=int, default=810)
p.add_argument("--threads", type=int, default=4)
p.add_argument("items", nargs="+")
a = p.parse_args()
torch.set_num_threads(a.threads)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

from diffusers.models import AutoencoderKLMiniMaxH3Audio  # noqa: E402

vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(a.audio_vae, torch_dtype=torch.float32).eval()
if hasattr(vae, "set_attention_backend"):
    vae.set_attention_backend("native")
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1)
rate = int(vae.config.sampling_rate)


def rows2(t):
    t = torch.as_tensor(np.asarray(t) if not torch.is_tensor(t) else t).float()
    while t.dim() > 2 and t.shape[0] == 1:
        t = t[0]
    return t


def decode(rows):
    """rows: (target rows, 32), channel-major -> waveform (2, samples)."""
    lat = rows.reshape(2, rows.shape[0] // 2, rows.shape[-1]).permute(0, 2, 1).contiguous()
    with torch.no_grad():
        audio = vae.decode(lat * std + mean, return_dict=False)[0]
    return audio.float().reshape(2, -1)


def estimate(xa, va, k, name, t_file=None):
    xa, va = rows2(xa), rows2(va)
    tgt, v = xa[-a.target_rows:], va[-a.target_rows:]
    sigma = SIGMA[k]
    info = {"forward": k + 1, "sigma_audio": round(sigma, 6), "xa": list(xa.shape), "va": list(va.shape)}
    if t_file is not None:
        ts = sorted({round(float(x), 4) for x in torch.as_tensor(t_file).flatten().tolist()})
        info["timesteps_in_file"] = ts[:6]
        # the audio timestep is 1 - sigma (or 1000 times it): say whether the file agrees with the grid
        info["grid_agrees"] = any(abs(x - (1 - sigma)) < 2e-3 or abs(x / 1000 - (1 - sigma)) < 2e-3 for x in ts)
    return tgt + sigma * v, info


for item in a.items:
    name, spec = item.split("=", 1)
    kind, rest = spec.split(":", 1)
    info = {"name": name, "kind": kind}
    if kind == "pt":
        d = torch.load(rest, map_location="cpu", weights_only=True)
        k = int(re.search(r"forward(\d+)\.pt$", rest).group(1))
        rows, more = estimate(d["xa"], d["va"], k, name, d.get("timestep"))
        info.update(more)
    elif kind == "npy":
        folder, k = rest.rsplit(":", 1)
        k = int(k)
        xa, va = np.load(f"{folder}/f{k:02d}-xa.npy"), np.load(f"{folder}/f{k:02d}-va.npy")
        rows, more = estimate(xa, va, k, name)
        info.update(more)
        nxt = Path(folder) / (f"f{k + 1:02d}-xa.npy" if k < 5 else "final-audio.npy")
        if nxt.exists():  # the step rule, checked on the dump itself
            step = rows2(xa)[-a.target_rows:] + (SIGMA[k] - SIGMA[k + 1]) * rows2(va)[-a.target_rows:]
            info["step_rule_max_diff"] = round(float((step - rows2(np.load(nxt))[-a.target_rows:]).abs().max()), 5)
    elif kind == "rows":
        rows = rows2(np.load(rest))[-a.target_rows:]
    elif kind == "ptrows":
        t = torch.load(rest, map_location="cpu", weights_only=True)
        t = t if torch.is_tensor(t) else next(v for v in (t.values() if isinstance(t, dict) else t) if torch.is_tensor(v))
        t = t.float()
        if t.dim() == 3 and t.shape[0] == 2 and t.shape[1] == mean.shape[1]:  # already (2, 32, rows): maybe denormalized
            info["note"] = "tensor is (2, 32, rows): taken as the decode's own input"
            with torch.no_grad():
                wav = vae.decode(t, return_dict=False)[0].float().reshape(2, -1)
            rows = None
        else:
            rows = rows2(t)[-a.target_rows:]
    else:
        sys.exit(f"unknown item kind {kind}")
    if rows is not None:
        info["rows_std"] = round(float(rows.std()), 4)
        wav = decode(rows)
    pcm = (wav.clamp(-1, 1).t().contiguous().numpy() * 32767.0).astype("<i2")
    with wave.open(str(out / f"{name}.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    info.update({"seconds": round(wav.shape[1] / rate, 3), "rate": rate, "peak": round(float(wav.abs().max()), 4),
                 "rms": round(float(wav.pow(2).mean().sqrt()), 5)})
    print("EARLY", json.dumps(info), flush=True)
