"""t1161: the forward-1 split table of the LightX2V text clip (c4, seed 42, 448x256, 124 frames) from saved tensors.

Every arm starts from r3's noise; an arm is its forward-1 update of the video rows (and of the audio rows). A device
arm's update is its state after forward 1 minus the noise; a CPU arm's is its velocity times r3's own step factor.
A row is `a against b`: PCC and the rms of the difference over the rms of b's update (the "25%" of task 1124).

usage: split1161.py [<out json>]     run with the reference venv's python, -I
"""
import json
import sys
from pathlib import Path

import torch

D, R = Path("/home/smarton/fasth3/data/t1124"), Path("/home/smarton/fasth3/data/t1161")
f0 = torch.load(D / "ref-r3/forward00.pt", weights_only=True)
f1 = torch.load(D / "ref-r3/forward01.pt", weights_only=True)
x0, x1, a0, a1 = (t.double().reshape(-1, t.shape[-1]) for t in (f0["x"], f1["x"], f0["xa"], f1["xa"]))
ref = {"video": x1 - x0, "audio": a1 - a0}
v_ref = {"video": f0["v"].double().reshape(-1, 96), "audio": f0["va"].double().reshape(-1, 32)}
# r3's own step: update = factor * velocity, read off its two saved forwards
factor = {k: float((ref[k] * v_ref[k]).sum() / (v_ref[k] ** 2).sum()) for k in ref}
fit = {k: float((ref[k] - factor[k] * v_ref[k]).norm() / ref[k].norm()) for k in ref}
print(f"r3: update = factor * v with factor {factor} (misfit {fit}); noise std {float(x0.std()):.4f}")


def device(stem):
    video = torch.load(stem.with_name(stem.name + ".fwd.pt"), weights_only=True)[0].double().reshape(-1, 96)[: x0.shape[0]]
    arm = {"video": video - x0}
    audio = stem.with_name(stem.name + ".afwd.pt")
    if audio.exists():
        arm["audio"] = torch.load(audio, weights_only=True)[0].double().reshape(-1, 32)[: a0.shape[0]] - a0
    return arm


def cpu(folder):
    f = torch.load(folder / "forward00.pt", weights_only=True)
    assert torch.equal(f["timestep"].float(), f0["timestep"].float()), f"{folder}: forward 1's timestep is not r3's"
    for key in ("x", "xa"):  # a bf16 transformer may be handed its input rounded to bf16
        off = float((f[key].double() - f0[key].double()).norm() / f0[key].double().norm())
        assert off < 5e-3, f"{folder}: forward 1's {key} is {off:.4f} off r3's"
        if off:
            print(f"{folder.name}: forward 1's {key} is {off:.5f} rel rms off r3's (rounding)")
    return {"video": factor["video"] * f["v"].double().reshape(-1, 96), "audio": factor["audio"] * f["va"].double().reshape(-1, 32)}


arms = {"authors (r3, fp32 CPU)": ref}
for name, load, path in (
    ("device, own encode (job 225)", device, D / "out/lx.d/lx.d-c4-s42"),
    ("device, tt-metal main ef845e9eb28a (1124)", device, D / "out/lx.e/lx.e-c4-s42"),
    ("device, own encode", device, R / "out/lx.d/lx.d-c4-s42-own"),
    ("device, authors' embeddings", device, R / "out/lx.d/lx.d-c4-s42-auth"),
    ("authors' code, authors' embeddings as bf16", cpu, R / "cpu-auth-bf16"),
    ("authors' code, device's embeddings", cpu, R / "cpu-own"),
    ("authors' code, transformer in bf16", cpu, R / "cpu-t-bf16"),
    ("authors' code, adapter merged our way", cpu, R / "cpu-merged"),
    ("authors' code, text encoder in bf16", cpu, R / "cpu-enc-bf16"),
    ("device, authors' embeddings, block dumps", device, R / "out/lx.d/lx.d-c4-s42-blk"),
    ("device input rows, authors' blocks 0-49", cpu, R / "cpu-force/sw00"),
    *((f"device blocks 0-{k - 1}, authors' blocks {k}-49", cpu, R / f"cpu-force/sw{k}") for k in (12, 24, 36, 48)),
    ("device blocks 0-49, authors' output head", cpu, R / "cpu-force"),
    ("device, own encode, host float32 time embedding (job 301)", device, R / "out/lx.d/lx.d-c4-s42-fix"),
):
    probe = path / "forward00.pt" if load is cpu else path.with_name(path.name + ".fwd.pt")
    if probe.exists():
        arms[name] = load(path)
    else:
        print(f"not on disk: {name} ({probe})")


def both(a, b):
    a, b = a.flatten(), b.flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1]), float((a - b).norm() / b.norm())


rows = []
names = list(arms)
for i, a in enumerate(names):
    for b in names[:i]:
        row = {"a": a, "b": b}
        for kind in ("video", "audio"):
            if kind in arms[a] and kind in arms[b]:
                row[kind + "_pcc"], row[kind + "_rel"] = both(arms[a][kind], arms[b][kind])
        rows.append(row)
print(f"\n{'a':44s} {'against b':44s} {'video pcc':>9s} {'rel rms':>8s} {'audio pcc':>9s} {'rel rms':>8s}")
for r in rows:
    cells = [f"{r[k]:9.5f}" if k in r else f"{'-':>9s}" for k in ("video_pcc", "video_rel", "audio_pcc", "audio_rel")]
    print(f"{r['a']:44s} {r['b']:44s} {cells[0]} {cells[1][1:]} {cells[2]} {cells[3][1:]}")
T, H, W = 37, 8, 14
print("\nvideo rel rms by latent frame, against the authors':")
for name in names[1:]:
    d, r = (arms[name]["video"] - ref["video"]).reshape(T, -1), ref["video"].reshape(T, -1)
    print(f"  {name}: " + " ".join(f"{float(d[t].norm() / r[t].norm()):.2f}" for t in range(T)))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps({"factor": factor, "factor_misfit": fit, "rows": rows}, indent=1) + "\n")
