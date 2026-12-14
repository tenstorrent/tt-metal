"""t1896 step 2: the voice rows R, Q and D of the fixed-state control, on CPU, no denoiser forward.

R  the authors' rows: start-rows.pt xa[0, :510] of task 1870's constructed CPU reference, made by the authors'
   vae_encoder block (their loader, their audio VAE in fp32 with the real weights, posterior mode, their
   normalization with audio_vae.config latents_mean / latents_std, their reshape(-1, 32)).
R2 the same rows made a second way: the authors' fp32 mean kept by the parity job (par0, r_mean) put through the
   authors' formula here. R against R2 says whether the two author preparations agree.
Q  the device encoder mean of the same job (a_mean, split off, F = 1) through the same statistics and packing.
D  the rows the port feeds: encode_references of the tree on that device mean (rows_a), after the device's
   bfloat16 cast. The job reads the consumed rows back from the device and checks them against this.

Also saved: the two encoder means before the statistics (r_mean.npy authors, a_mean.npy device, float32 [2, 32, 255]:
stereo half x channel x latent frame) and the statistics (latents_mean.npy, latents_std.npy, float32 [32]).

Run: fasth3-cpu <venv-ref>/bin/python -I prep1896.py <out dir>
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(sys.argv[1])
PAR = Path("/home/smarton/fasth3/data/t1886/par/par0/par.pt")
START = Path("/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/ref-flv-s42/start-rows.pt")
VAE = Path("/home/smarton/models/minimax-h3/audio_vae")
VOICE = Path("/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav")
ROWS, CH = 510, 32
HALF, TAIL = 255, 15  # rows of one stereo half, rows of the "last 15" bucket


def fsha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def tsha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


def rel(a, b, den):
    """Relative RMS of a - b over the fixed denominator den: overall, per group of 8 channels, per stereo half."""
    d = a.astype(np.float64) - b.astype(np.float64)
    out = {
        "overall": rms(d) / rms(den),
        "max_abs": float(np.abs(d).max()),
        "cos": float(
            (a.astype(np.float64) * b).sum()
            / (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)))
        ),
        "bit_equal": bool(np.array_equal(a, b)),
    }
    for g in range(4):
        s = slice(8 * g, 8 * g + 8)
        out[f"ch{8 * g}-{8 * g + 7}"] = rms(d[:, s]) / rms(den[:, s])
    out["left rows 0-254"] = rms(d[:255]) / rms(den[:255])
    out["right rows 255-509"] = rms(d[255:]) / rms(den[255:])
    return out


def detail(a, ref):
    """a against ref: relative RMS per channel (over the rms of ref in that channel) and row buckets per stereo half
    (row index inside the half): rows before the last 15, the last 15, the last row, rows 30 and 74."""
    d = a.astype(np.float64) - ref.astype(np.float64)
    out = {"rel_rms_per_channel": [rms(d[:, c]) / rms(ref[:, c]) for c in range(CH)], "rows": {}}
    buckets = (
        (f"earlier 0-{HALF - TAIL - 1}", slice(0, HALF - TAIL)),
        (f"last 15 {HALF - TAIL}-{HALF - 1}", slice(HALF - TAIL, HALF)),
        (f"last row {HALF - 1}", slice(HALF - 1, HALF)),
        ("row 30", slice(30, 31)),
        ("row 74", slice(74, 75)),
    )
    for h, half in enumerate(("left", "right")):
        dh, rh = d[h * HALF : (h + 1) * HALF], ref[h * HALF : (h + 1) * HALF]
        out["rows"][half] = {
            k: {"rms_diff": rms(dh[s]), "ref_rms": rms(rh[s]), "max_abs": float(np.abs(dh[s]).max())}
            for k, s in buckets
        }
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((VAE / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, 1, -1)
    std = torch.tensor(cfg["latents_std"]).view(1, 1, -1)
    assert mean.shape[-1] == CH and std.shape[-1] == CH

    def pack(m):
        # the authors' lines (diffusers 0.40.0 modular_pipelines/minimax_h3/encoders.py, vae_encoder block):
        #   latents = posterior.mode().float().cpu().transpose(1, 2)
        #   normalized = (latents - audio_latents_mean) / audio_latents_std
        #   normalized.reshape(-1, audio_latent_channels)
        latents = m.float().transpose(1, 2)
        return ((latents - mean) / std).reshape(-1, CH)

    par = torch.load(PAR, map_location="cpu", weights_only=True)["voice.wav"]
    start = torch.load(START, map_location="cpu", weights_only=True)
    assert tuple(par["a_mean"].shape) == (2, CH, 255) and tuple(par["r_mean"].shape) == (2, CH, 255)
    R = start["xa"][0, :ROWS].float().numpy()
    R2 = pack(par["r_mean"]).numpy()
    Q = pack(par["a_mean"]).numpy()
    D32 = par["rows_a"].float().numpy()
    D = par["rows_a"].float().to(torch.bfloat16).float().numpy()
    Rbf = torch.from_numpy(R).to(torch.bfloat16).float().numpy()
    for name, a in (("R", R), ("R2", R2), ("Q", Q), ("D", D), ("D32", D32)):
        assert a.shape == (ROWS, CH) and a.dtype == np.float32 and np.isfinite(a).all(), name
        np.save(OUT / f"{name}.npy", a)
    extra = {
        "r_mean": par["r_mean"].float().numpy(),
        "a_mean": par["a_mean"].float().numpy(),
        "latents_mean": mean.view(-1).numpy(),
        "latents_std": std.view(-1).numpy(),
    }
    for name, a in extra.items():
        assert a.dtype == np.float32 and np.isfinite(a).all(), name
        np.save(OUT / f"{name}.npy", a)
    res = {
        "what": "t1896 prepared voice rows; relative RMS = rms(a - b) / rms(R), "
        "the same fixed denominator in every line",
        "shape": [ROWS, CH],
        "rms": {k: rms(v) for k, v in (("R", R), ("R2", R2), ("Q", Q), ("D", D))},
        "D-Q": rel(D, Q, R),
        "Q-R": rel(Q, R, R),
        "D-R": rel(D, R, R),
        "R2-R (two author preparations)": rel(R2, R, R),
        "Q-R2": rel(Q, R2, R),
        "D32-Q (port rows before the cast)": rel(D32, Q, R),
        "D-D32 (the bfloat16 cast of the port rows)": rel(D, D32, R),
        "bf16(R)-R (the cast R takes on the device)": rel(Rbf, R, R),
        "allclose rtol=1e-6 atol=1e-6": {
            "R2 vs R": bool(np.allclose(R2, R, rtol=1e-6, atol=1e-6)),
            "D32 vs Q": bool(np.allclose(D32, Q, rtol=1e-6, atol=1e-6)),
        },
        "Q-R by channel and rows": detail(Q, R),
        "D-R by channel and rows": detail(D, R),
        "saved before the statistics": {f"{k}.npy": [str(v.dtype), list(v.shape)] for k, v in extra.items()},
        "sha256": {
            "R.npy float32 [510,32]": tsha(R),
            "R2": tsha(R2),
            "Q": tsha(Q),
            "D (after bfloat16, as float32)": tsha(D),
            "D32 (port rows float32)": tsha(D32),
            "bf16(R) as float32": tsha(Rbf),
            "a_mean (device, float32 [2,32,255])": tsha(par["a_mean"].float().numpy()),
            "r_mean (authors, float32 [2,32,255])": tsha(par["r_mean"].float().numpy()),
            "x (waveform the parity job encoded, [2,1,204000])": tsha(par["x"].float().numpy()),
            "latents_mean float32": tsha(mean.numpy()),
            "latents_std float32": tsha(std.numpy()),
            "audio_vae/config.json": fsha(VAE / "config.json"),
            "audio_vae/diffusion_pytorch_model.safetensors": fsha(VAE / "diffusion_pytorch_model.safetensors"),
            "voice.wav": fsha(VOICE),
            "par0/par.pt": fsha(PAR),
            "ref-flv-s42/start-rows.pt": fsha(START),
        },
        "sources": {
            "R": f"{START} xa[0, :510]",
            "R2/Q/D": f"{PAR} key voice.wav (r_mean, a_mean, rows_a)",
            "statistics": f"{VAE}/config.json latents_mean, latents_std",
        },
        "torch": torch.__version__,
    }
    (OUT / "prep.json").write_text(json.dumps(res, indent=1))
    for k in (
        "D-Q",
        "Q-R",
        "D-R",
        "R2-R (two author preparations)",
        "Q-R2",
        "D32-Q (port rows before the cast)",
        "D-D32 (the bfloat16 cast of the port rows)",
        "bf16(R)-R (the cast R takes on the device)",
    ):
        print(k, json.dumps({a: (round(b, 6) if isinstance(b, float) else b) for a, b in res[k].items()}))
    print("allclose rtol=1e-6 atol=1e-6", json.dumps(res["allclose rtol=1e-6 atol=1e-6"]))
    for k in ("Q-R by channel and rows", "D-R by channel and rows"):
        ch = res[k]["rel_rms_per_channel"]
        print(k, "channels min %.6f median %.6f max %.6f (ch %d)" % (min(ch), np.median(ch), max(ch), np.argmax(ch)))
        for half, rows in res[k]["rows"].items():
            for b, v in rows.items():
                print(" ", half, b, json.dumps({a: round(x, 6) for a, x in v.items()}))
    print("rms", json.dumps(res["rms"]))
    for k, v in res["sha256"].items():
        print(v[:16], k)


main()
