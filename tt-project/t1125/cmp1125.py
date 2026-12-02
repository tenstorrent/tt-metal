#!/usr/bin/env python
"""cmp1125.py <twin folder> <out.txt>: the device twins of task #1125 against the ComfyUI reference R2, in numbers. CPU only.

For every <name>.json in the twin folder that names a reference folder (ref1125.py's output):
  sigmas   the record's video and audio lists against the reference's sigmas.npy
  forward  LCM arms (c, l; <name>.fwd.pt): per forward n kept on both sides, the rows we fed the model against the
           reference's x-in-n, and our clean estimate (sample + sigma * model_output) against the reference's x0-n
  final    the rows our decode took (<name>.lat.npy) against x0-7 and against latent-video (after ComfyUI's latent-out)
  keyframe our encoded start-frame rows (<name>.kf.npy) against keyframe0-latent.npy
Each pair: PCC, relative error |ours - ref| / |ref| and the least-squares scale of ours on ref.
Layouts: video (1, 24, T, H, W) -> frame-major rows of 96 (packing.patchify_video_latents, patch 1x2x2); audio
(1, 32, 2, A) -> [2A, 32]. ComfyUI carries audio at the video schedule's scale: its clean audio estimate is
(video shift / audio shift) = 4 times ours at every step, and its audio input is ours times sigma_video / sigma_audio.
Arm c is fed the reference's start noise and step noise, so every forward compares like with like; arm l shares only
the start noise (forward 1); arm e (Euler, no .fwd.pt) only the final rows. Run with -I from a folder that holds no
downloaded tree.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path("/home/smarton/fasth3/data/t1125/tree-3159993419c8")
spec = importlib.util.spec_from_file_location("packing1125", TREE / "models/tt_dit/pipelines/minimax_h3/packing.py")
packing = importlib.util.module_from_spec(spec)
sys.modules["packing1125"] = packing
spec.loader.exec_module(packing)
PATCH, SHIFT_RATIO = (1, 2, 2), 4.0


def rows(path, stream):
    x = torch.from_numpy(np.load(path)).double()
    if stream == "video":
        return packing.patchify_video_latents(x, PATCH)
    return x[0].permute(1, 2, 0).reshape(-1, x.shape[1])


def pair(ours, ref):
    ours, ref = ours.double().flatten(), ref.double().flatten()
    if ours.shape != ref.shape:
        return f"shapes differ: ours {tuple(ours.shape)} reference {tuple(ref.shape)}"
    pcc = float(torch.corrcoef(torch.stack([ours, ref]))[0, 1])
    rel = float((ours - ref).norm() / ref.norm())
    scale = float((ours * ref).sum() / (ref * ref).sum())
    return f"PCC {pcc:.5f}  rel err {rel:.4f}  scale {scale:.4f}"


def clip(rec_path, out):
    rec = json.loads(rec_path.read_text())
    if not rec.get("reference"):
        return
    name, ref = rec_path.stem, Path(rec["reference"])
    out.append(f"== {name}  (reference {ref.name}; job {rec.get('job')}; arm env {rec.get('arm_env')})")
    out.append(f"   noise: {json.dumps(rec.get('noise'))[:400]}")
    out.append(f"   step noise fed: {len(rec.get('step_noise') or [])}; warnings: {rec.get('warnings')}")
    sig = np.load(ref / "sigmas.npy").astype(np.float64).reshape(-1)
    for key in ("video_sigmas6", "audio_sigmas6", "video_sigmas", "audio_sigmas"):
        if rec.get(key) is not None:
            ours = np.asarray(rec[key], dtype=np.float64).reshape(-1)
            same = f"max |ours - reference video list| {np.abs(ours - sig).max():.2e}" if ours.shape == sig.shape else "length differs"
            out.append(f"   {key}: {[round(float(v), 6) for v in ours]}  {same if key.startswith('video') else ''}")
    out.append(f"   reference sigmas.npy: {[round(float(v), 6) for v in sig]}")
    fwd = rec_path.with_name(name + ".fwd.pt")
    if fwd.exists():
        kept = torch.load(fwd, map_location="cpu")
        vsig = {int(f["i"]): float(f["sigma"]) for f in kept["video"]}
        for stream in ("video", "audio"):
            for f in kept[stream]:
                n, sigma = int(f["i"]), float(f["sigma"])
                x_in, x0 = ref / f"x-in-{n}-{stream}.npy", ref / f"x0-{n}-{stream}.npy"
                if not (x_in.exists() and x0.exists()):
                    out.append(f"   {stream} forward {n + 1}: the reference has not written it yet")
                    continue
                r_in, r_x0 = rows(x_in, stream), rows(x0, stream)
                if stream == "audio":  # the reference's sampler space -> our audio rows
                    r_in, r_x0 = r_in * (sigma / vsig[n]), r_x0 / SHIFT_RATIO
                clean = f["sample"].double() + sigma * f["model_output"].double()
                out.append(f"   {stream} forward {n + 1} (sigma {sigma:.6f}): input  {pair(f['sample'], r_in)}")
                out.append(f"   {stream} forward {n + 1} (sigma {sigma:.6f}): clean  {pair(clean, r_x0)}")
    else:
        out.append("   no per-forward rows kept (Euler arm, or no reference): final rows only")
    lat = rec_path.with_name(name + ".lat.npy")
    if lat.exists():
        ours = torch.from_numpy(np.load(lat)).double()
        cond = int((rec.get("decode_geometry") or [0, 0, 0, 0])[3])
        for f in ("x0-7-video.npy", "latent-video.npy"):
            if (ref / f).exists():
                r = rows(ref / f, "video")
                o = ours[cond:] if ours.shape[0] == r.shape[0] + cond else ours
                out.append(f"   final rows {tuple(ours.shape)} (condition rows {cond}) against {f}: {pair(o, r)}")
            else:
                out.append(f"   final rows against {f}: the reference has not written it yet")
    kf = rec_path.with_name(name + ".kf.npy")
    if kf.exists() and (ref / "keyframe0-latent.npy").exists():
        ours, r = torch.from_numpy(np.load(kf)).double(), rows(ref / "keyframe0-latent.npy", "video")
        out.append(f"   keyframe rows {tuple(ours.shape)} against keyframe0-latent {tuple(r.shape)}: {pair(ours, r)}")
        if ours.shape[0] > r.shape[0]:
            out.append(f"   keyframe, our first {r.shape[0]} rows: {pair(ours[: r.shape[0]], r)}")


def main():
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    out = []
    for rec_path in sorted(folder.glob("*.json")):
        try:
            clip(rec_path, out)
        except Exception as e:  # one clip's missing file must not hide the others
            out.append(f"   {rec_path.name}: {type(e).__name__}: {e}")
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n")
    tmp.rename(target)
    print(f"{len(out)} lines -> {target}")


if __name__ == "__main__":
    main()
