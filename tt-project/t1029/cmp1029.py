#!/usr/bin/env python3
"""t1029: the device dump (drive_t1029.py) beside the torch reference (ref1029.py). CPU only, read only on both.

  cmp1029.py early  --dump DIR --ref4 DIR --embeds FILE [--out FILE.json]
      inputs and forwards: starting noise, prompt embeddings, sigmas, the two 4 s device clips against each other, and
      the latents after each forward the reference has finished (PCC and relative error; the velocity too).
  cmp1029.py rows   --dump DIR --tag dev10 --out FILE.pt
      the device clip's final latents as a file ref1029.py decode reads (keys video_rows, audio_rows).
  cmp1029.py frames --a FILE --b FILE [--mp4] --csv FILE [--from N --to M]
      per-frame PSNR of two clips; each is .rgb.npy (F, H, W, 3), .yuv.npy (F, H*3/2, W planar yuv420, BT.601 limited)
      or .mp4. Luma is compared on the Y plane (RGB turned to BT.601 limited Y), colour as RGB after swscale.
  cmp1029.py png    --a FILE [--b FILE ...] --frames 150,152,155 --out DIR [--crop x,y,w,h]
      frames as png files, for a look.

PCC: Pearson correlation of the flattened tensors. Relative error: |device - reference| / |reference| (L2).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def pair(a, b):
    return {"pcc": round(pcc(a, b), 6), "rel_err": round(rel(a, b), 6), "max_abs": round(float((a - b).abs().max()), 6)}


def cmd_early(a):
    dump, ref = Path(a.dump), Path(a.ref4)
    out = {}
    dev = {t: torch.load(dump / f"{t}.pt") for t in ("dev4a", "dev4b", "dev10") if (dump / f"{t}.pt").exists()}
    out["device_clips"] = sorted(dev)
    start = torch.load(ref / "start.pt")
    for tag, d in dev.items():
        r = out[tag] = {"num_frames": d["num_frames"], "sequence_length": d["sequence_length"],
                        "text_tokens": int(d["text_token_tags"].shape[0]), "sparse": d.get("sparse"),
                        "sigmas": [round(float(x), 5) for x in d["sigmas"]],
                        "audio_sigmas": [round(float(x), 5) for x in d["audio_sigmas"]],
                        "step_coefficients": [round(float(x), 5) for x in d["step_coefficients"]],
                        "condition_rows": [d["num_condition_video_rows"], d["num_condition_audio_rows"]],
                        "embeds_same_on_every_device": d["prompt_embeds_same_on_every_device"],
                        "final_equals_last_step": bool(torch.equal(d["video_rows"].float(), d["video_after"][-1]))}
    if "dev4a" in dev:
        d = dev["dev4a"]
        nv, na = d["num_condition_video_rows"], d["num_condition_audio_rows"]
        v0, a0 = d["start_video_rows"][nv:].float(), d["start_audio_rows"][na:].float()
        out["noise"] = {"video_shape": list(v0.shape), "ref_video_shape": list(start["video_rows"].shape),
                        "video_equal": bool(v0.shape == start["video_rows"].shape and torch.equal(v0, start["video_rows"])),
                        "audio_equal": bool(a0.shape == start["audio_rows"].shape and torch.equal(a0, start["audio_rows"]))}
        if v0.shape == start["video_rows"].shape:
            out["noise"]["video"] = pair(v0, start["video_rows"])
            out["noise"]["audio"] = pair(a0, start["audio_rows"])
        out["sigmas_equal"] = {
            "video": bool(torch.allclose(d["sigmas"].float(), start["sigmas"].float(), atol=1e-6)),
            "audio": bool(torch.allclose(d["audio_sigmas"].float(), start["audio_sigmas"].float(), atol=1e-6)),
            "ref_video": [round(float(x), 5) for x in start["sigmas"]],
            "ref_audio": [round(float(x), 5) for x in start["audio_sigmas"]]}
        for k in ("video_indices", "audio_indices", "text_indices", "token_tags", "position_ids"):
            out.setdefault("layout_equal", {})[k] = bool(torch.equal(torch.as_tensor(d[k]).long().cpu(), start[k].long()))
        # text encoder: the device's rows for the prompt's own tokens against the fp32 torch encoder
        te = torch.load(a.embeds)
        ref_e = te["prompt_embeds"].float().reshape(-1, te["prompt_embeds"].shape[-1])
        n = int(d["text_token_tags"].shape[0])
        dev_e = d["prompt_embeds"].float().reshape(-1, ref_e.shape[-1])
        out["text_encoder"] = {"device_shape": list(d["prompt_embeds"].shape), "device_tokens": n,
                               "torch_tokens": int(ref_e.shape[0])}
        if n == ref_e.shape[0]:
            de = dev_e[:n]
            per = torch.tensor([pcc(de[i], ref_e[i]) for i in range(n)])
            out["text_encoder"].update(pair(de, ref_e), rms_device=round(float(de.pow(2).mean().sqrt()), 4),
                                       rms_torch=round(float(ref_e.pow(2).mean().sqrt()), 4),
                                       per_token_pcc_min=round(float(per.min()), 6),
                                       per_token_pcc_mean=round(float(per.mean()), 6),
                                       worst_token=int(per.argmin()),
                                       rows_past_the_prompt_rms=round(float(dev_e[n:].pow(2).mean().sqrt()), 4) if dev_e.shape[0] > n else None)
        if "dev4b" in dev:
            b = dev["dev4b"]
            out["device_repeat"] = {"noise_equal": bool(torch.equal(b["start_video_rows"], d["start_video_rows"])),
                                    "embeds_equal": bool(torch.equal(b["prompt_embeds"], d["prompt_embeds"])),
                                    "after": [pair(b["video_after"][i], d["video_after"][i]) for i in range(len(d["video_after"]))]}
        # forwards: state after each forward, and that forward's velocity, device against reference (free running:
        # each side continues from its own state, so a later forward also carries the earlier ones' difference)
        sig, asig = d["sigmas"].double(), d["audio_sigmas"].double()
        rows = []
        for i in range(len(d["video_after"])):
            f = ref / f"fwd{i + 1}.pt"
            if not f.exists():
                break
            r = torch.load(f)
            prev_v = v0 if i == 0 else d["video_after"][i - 1]
            prev_a = a0 if i == 0 else d["audio_after"][i - 1]
            dv = (d["video_after"][i].double() - prev_v.double()) / (sig[i + 1] - sig[i])
            da = (d["audio_after"][i].double() - prev_a.double()) / (asig[i + 1] - asig[i])
            rv, ra = r["video_velocity"].double(), r["audio_velocity"].double()
            ref_prev_v = start["video_rows"] if i == 0 else torch.load(ref / f"fwd{i}.pt")["video_rows"]
            # the clean-latent estimate of this forward: x - sigma * v
            x0_dev = prev_v.double() - sig[i] * dv
            x0_ref = ref_prev_v.double() - sig[i] * rv
            rows.append({"forward": i + 1, "sigma": round(float(sig[i]), 5),
                         "video_state": pair(d["video_after"][i], r["video_rows"]),
                         "video_velocity": pair(dv, rv), "video_x0": pair(x0_dev, x0_ref),
                         "audio_state": pair(d["audio_after"][i], r["audio_rows"]),
                         "audio_velocity": pair(da, ra),
                         "velocity_rms": [round(float(dv.pow(2).mean().sqrt()), 4), round(float(rv.pow(2).mean().sqrt()), 4)]})
        out["forwards"] = rows
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


def cmd_rows(a):
    d = torch.load(Path(a.dump) / f"{a.tag}.pt")
    nv, na = d["num_condition_video_rows"], d["num_condition_audio_rows"]
    key = ("video_rows", "audio_rows") if a.step is None else None
    v = d["video_rows"] if key else d["video_after"][a.step - 1]
    au = d["audio_rows"] if key else d["audio_after"][a.step - 1]
    if key and v.shape[0] == d["start_video_rows"].shape[0]:
        v, au = v[nv:], au[na:]
    if a.window:  # latent frames lo..hi-1 only: rows are frame-major, 1008 rows a latent frame
        lo, hi = [int(x) for x in a.window.split(",")]
        per = (768 // 32) * (1344 // 32)
        assert v.shape[0] % per == 0 and hi * per <= v.shape[0], (v.shape, per, lo, hi)
        v = v[lo * per : hi * per]
    torch.save({"video_rows": v.float().clone(), "audio_rows": au.float().clone(), "from": f"{a.dump}/{a.tag}.pt"}, a.out)
    print(f"{a.tag}: video rows {tuple(v.shape)} audio rows {tuple(au.shape)} -> {a.out}")


def load_clip(path):
    """-> (Y plane (F, H, W) uint8 BT.601 limited, RGB (F, H, W, 3) uint8)."""
    import av

    p = str(path)
    if p.endswith(".rgb.npy"):
        rgb = np.load(p)
        f = rgb.astype(np.float32)
        y = (16.0 + (65.481 * f[..., 0] + 128.553 * f[..., 1] + 24.966 * f[..., 2]) / 255.0).round().clip(0, 255).astype(np.uint8)
        return y, rgb
    if p.endswith(".yuv.npy"):
        yuv = np.load(p)
        h = yuv.shape[1] * 2 // 3
        rgb = np.stack([av.VideoFrame.from_ndarray(fr, format="yuv420p").to_ndarray(format="rgb24") for fr in yuv])
        return yuv[:, :h], rgb
    with av.open(p) as c:
        ys, rgbs = [], []
        for fr in c.decode(video=0):
            ys.append(fr.to_ndarray(format="yuv420p")[: fr.height])
            rgbs.append(fr.to_ndarray(format="rgb24"))
    return np.stack(ys), np.stack(rgbs)


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).reshape(a.shape[0], -1).mean(1)
    return 10 * np.log10(255.0**2 / np.maximum(mse, 1e-12))


def cmd_frames(a):
    ya, ra = load_clip(a.a)
    yb, rb = load_clip(a.b)
    # --a-first / --b-first: the clip frame number of a file's first frame (a file that holds a window of the clip)
    f0 = max(a.a_first, a.b_first)
    f1 = min(a.a_first + len(ya), a.b_first + len(yb))
    sa, sb = slice(f0 - a.a_first, f1 - a.a_first), slice(f0 - a.b_first, f1 - a.b_first)
    n = f1 - f0
    py, pr = psnr(ya[sa], yb[sb]), psnr(ra[sa], rb[sb])
    lines = ["frame,psnr_y_db,psnr_rgb_db"] + [f"{f0 + i},{py[i]:.3f},{pr[i]:.3f}" for i in range(n)]
    Path(a.csv).write_text("\n".join(lines) + "\n")
    lo, hi = max(a.lo, f0), min(a.hi if a.hi else f1, f1)
    part = py[lo - f0 : hi - f0] if hi > lo else py
    print(json.dumps({"a": a.a, "b": a.b, "frames": [len(ya), len(yb)], "compared": [f0, f1], "shape": list(ya.shape[1:]),
                      "psnr_y_db": {"mean": round(float(py.mean()), 2), "min": round(float(py.min()), 2),
                                    "min_frame": f0 + int(py.argmin()), f"mean_{lo}_{hi}": round(float(part.mean()), 2)},
                      "psnr_rgb_db": {"mean": round(float(pr.mean()), 2), "min": round(float(pr.min()), 2)},
                      "csv": a.csv}))


def cmd_png(a):
    from PIL import Image

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    crop = [int(x) for x in a.crop.split(",")] if a.crop else None
    for src in [a.a] + (a.more or []):
        _, rgb = load_clip(src)
        name = Path(src).name.replace(".npy", "").replace(".", "_")
        for i in [int(x) for x in a.frames.split(",")]:
            if i >= len(rgb):
                continue
            im = Image.fromarray(rgb[i])
            if crop:
                x, y, w, h = crop
                im = im.crop((x, y, x + w, y + h)).resize((w * a.zoom, h * a.zoom), Image.LANCZOS)
            im.save(out / f"{name}_f{i:03d}{'_crop' if crop else ''}.png")
        print(f"{src}: {len(rgb)} frames -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["early", "rows", "frames", "png"])
    p.add_argument("--dump")
    p.add_argument("--ref4")
    p.add_argument("--embeds")
    p.add_argument("--tag", default="dev10")
    p.add_argument("--step", type=int)
    p.add_argument("--window", help="rows: latent frames lo,hi (hi not included)")
    p.add_argument("--a-first", type=int, default=0)
    p.add_argument("--b-first", type=int, default=0)
    p.add_argument("--a")
    p.add_argument("--b")
    p.add_argument("--more", nargs="*")
    p.add_argument("--csv")
    p.add_argument("--from", dest="lo", type=int, default=0)
    p.add_argument("--to", dest="hi", type=int, default=0)
    p.add_argument("--frames")
    p.add_argument("--crop")
    p.add_argument("--zoom", type=int, default=2)
    p.add_argument("--out")
    a = p.parse_args()
    {"early": cmd_early, "rows": cmd_rows, "frames": cmd_frames, "png": cmd_png}[a.cmd](a)


if __name__ == "__main__":
    main()
