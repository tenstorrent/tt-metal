#!/usr/bin/env python
"""look1466.py: the look of task #1466 (Addendum 12 of /home/smarton/fasth3/private/head-dip/RULE.txt: the decoded head
crops of the first forward that leaves, ours beside the authors', same decode, are opened before a number of it is
quoted). CPU only; run by post1466.sh with the authors' ComfyUI environment, inside its harness/bin/fasth3-cpu hold.

  look1466.py pick [<label>]     the forward the look shows, from forwards1466.json, as JSON
  look1466.py auto <out folder>  pick, decode what is not decoded yet, the sheet and the rows after each decode
  look1466.py sheet <out folder> the sheet and the rows again from the frames kept there
  look1466.py self <out folder>  a short test of the decode and the sheet code on an 8 x 8 cut of the authors' latent

The pick: the first fed forward that counts and meets line (i); else the first fed forward that meets it without
counting; else the first free-running forward that meets it; else the free-running forward where latent frame 1's
head window falls furthest under frames 2-6. Decoded, each with the authors' VAE (ComfyUI code, fp32, CPU, the whole
7 latent frames): the authors' x0 of that forward (`ref`), ours of the request that leaves, and for a pass-1 forward
ours of the other request too. x0 is the clean estimate after that forward (the step hook's input + sigma x the
model's output); no clip is exported.

Kept in <out>: <tag>.frames.npy (frames 0-12, uint8), look-head-f0-8.jpg (one row a tag, frames 0-8, the head window
of row R1 drawn, 2x nearest, nothing sharpened; small-size frames are first resized to 1344x768 bicubic, as
tt-project/t1324/measure1324.py does), look-head-f0-4.jpg (the same, frames 0-4) and look1466.json (the pick, the
decode seconds and, per tag, the measure's search on these frames: dy of frames 1-12 against frame 0 at 24 px and its
D; a reading on decoded x0 frames, not row R1's D of an exported clip). look1466.json is also copied beside this file.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1324"))
sys.path.insert(0, str(HERE))
import cmp1466 as c  # noqa: E402
import measure1324 as m  # noqa: E402

COMFY = "/home/smarton/fasth3/data/t1125/comfyui"
VAE = "/home/smarton/fasth3/data/t1342/comfy-models/minimax_h3_video_vae_fp16.safetensors"
W, H, N = m.W, m.H, m.KEEP
X0, Y0, BW, BH = m.HEAD
PAD = 56


def pick(label="full"):
    doc = json.loads((HERE / "forwards1466.json").read_text())
    req = {r["mode"]: [f for f in r["forwards"] if "head" in f] for r in doc["requests"] if r["label"] == label}
    fed, free = req.get("fed", []), req.get("free", [])
    tries = ((fed, "fed", lambda f: f["counts"] and f["line_i"], "the first fed forward that counts and meets line (i) of Addendum 12"),
             (fed, "fed", lambda f: f["line_i"], "the first fed forward that meets line (i) (its input does not count: PCC under 0.9999)"),
             (free, "free", lambda f: f["line_i"], "no fed forward meets line (i); the first free-running forward that meets it"))
    for rows, mode, test, why in tries:
        f = next((f for f in rows if test(f)), None)
        if f:
            break
    else:
        if not free:
            return None
        f, mode = min(free, key=lambda f: f["lf1"] - f["low26"]), "free"
        why = "no forward meets line (i); the free-running forward where latent frame 1 falls furthest under frames 2-6"
    return {"label": label, "fwd": f["fwd"], "pass": f["pass"], "i": f["i"], "leaves": mode, "why": why,
            "lf1": f["lf1"], "low26": f["low26"], "in_pcc": f.get("in_pcc")}


def latents(pk):
    p, i, label = pk["pass"], pk["i"], pk["label"]
    ref = c.load(f"p{p}-x0-{i}-video.npy")
    out = {"ref": ref}
    order = [pk["leaves"]] + [x for x in ("free", "fed") if x != pk["leaves"]]
    for mode in order[: 2 if p == 1 else 1]:
        f = c.OUT / label / f"{label}-{mode}.x0.p{p}.{i}.video.npy"
        if f.exists():
            out[mode] = c.clip(np.load(f, allow_pickle=False), ref)[None]
    return out


def decoder(threads=4):
    """The authors' VAE as tt-project/t1342/xdec1342.py loads it. Returns f(latent 1, C, F, H, W) -> uint8 frames."""
    sys.argv = [sys.argv[0], "--cpu", "--fp32-unet", "--fp32-vae", "--fp32-text-enc", "--disable-dynamic-vram"]
    sys.path.insert(0, COMFY)
    import comfy.options

    comfy.options.enable_args_parsing()
    import torch

    torch.set_num_threads(threads)
    import comfy.sd
    import comfy.utils

    sd, metadata = comfy.utils.load_torch_file(VAE, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)

    def run(x):
        with torch.no_grad():
            im = vae.decode(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
        if len(im.shape) == 5:
            im = im.reshape(-1, im.shape[-3], im.shape[-2], im.shape[-1])
        return (im.clamp(0, 1) * 255.0).round().byte().cpu().numpy()

    return run


def full_size(rgb):
    if rgb.shape[1:3] == (H, W):
        return rgb
    return np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC)) for f in rgb])


def luma(rgb):
    y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    if y.shape[1:] == (H, W):
        return list(y)
    return [np.asarray(Image.fromarray(f, "F").resize((W, H), Image.BICUBIC), np.float32) for f in y]


def sheet(out, tags, pk, extra=None):
    rows, strips = {}, []
    for tag in tags:
        rgb = np.load(out / f"{tag}.frames.npy", allow_pickle=False)
        r = m.reading(luma(rgb))["r24"]
        dy = [r["shift"][str(t)][1] for t in range(1, N)]
        rows[tag] = {"size": [int(rgb.shape[2]), int(rgb.shape[1])], "dy_1_12": dy, "dx_1_12": [r["shift"][str(t)][0] for t in range(1, N)],
                     "D": r["D"], "edge": r["edge"]}
        big, cells = full_size(rgb[:9]), []
        for t in range(9):
            im = Image.fromarray(big[t][Y0 - PAD:Y0 + BH + PAD, X0 - PAD:X0 + BW + PAD])
            im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
            d = ImageDraw.Draw(im)
            d.rectangle([PAD * 2, PAD * 2, (PAD + BW) * 2, (PAD + BH) * 2], outline=(255, 255, 0))
            d.text((6, 4), f"{tag} x0 {pk['fwd']} f{t} dy {0 if t == 0 else dy[t - 1]}", fill=(255, 255, 255))
            cells.append(np.asarray(im))
        strips.append(cells)
        print("look1466", tag, "D", r["D"], "dy 1..12", dy, flush=True)
    for name, n in (("look-head-f0-8.jpg", 9), ("look-head-f0-4.jpg", 5)):
        Image.fromarray(np.concatenate([np.concatenate(s[:n], axis=1) for s in strips], axis=0)).save(out / name, quality=92)
    doc = {"pick": pk, "tags": rows, "sheets": [str(out / "look-head-f0-8.jpg"), str(out / "look-head-f0-4.jpg")],
           "note": "dy and D: measure1324's search on decoded x0 frames (the authors' VAE on CPU), not row R1's D of an exported clip"}
    doc.update(extra or {})
    for path in (out / "look1466.json", HERE / "look1466.json"):
        path.with_suffix(".json.tmp").write_text(json.dumps(doc, indent=1) + "\n")
        path.with_suffix(".json.tmp").replace(path)


def auto(out, lat, pk, name="decode.json"):
    out.mkdir(parents=True, exist_ok=True)
    secs = json.loads((out / name).read_text()) if (out / name).exists() else {}
    if secs.get("pick") != pk:
        secs = {"pick": pk}
        for f in out.glob("*.frames.npy"):
            f.unlink()  # frames of another pick
    run, done = None, []
    for tag, x in lat.items():
        f = out / f"{tag}.frames.npy"
        if not f.exists():
            run = run or decoder()
            t = time.time()
            frames = run(x)
            secs[tag] = {"latent": list(x.shape), "frames": int(frames.shape[0]), "size": [int(frames.shape[2]), int(frames.shape[1])],
                         "decode_s": round(time.time() - t, 1)}
            assert frames.shape[0] >= N, frames.shape
            np.save(out / f"{tag}.frames.tmp.npy", frames[:N])
            (out / f"{tag}.frames.tmp.npy").replace(f)
            (out / name).write_text(json.dumps(secs, indent=1) + "\n")
            print("look1466 decoded", tag, json.dumps(secs[tag]), flush=True)
        done.append(tag)
        sheet(out, done, pk, {"decode": {k: v for k, v in secs.items() if k != "pick"}})


def main():
    mode, out = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if mode == "pick":
        print(json.dumps(pick(*sys.argv[2:3])))
        return 0
    if mode == "self":
        ref = c.load("p1-x0-7-video.npy")[:, :, :4, 8:16, 8:16]
        pk = {"label": "self", "fwd": "p1.7", "pass": 1, "i": 7, "leaves": "free", "why": "self test"}
        global HERE
        HERE = out  # the copy of look1466.json stays in the test folder
        auto(out, {"ref": ref, "free": np.roll(ref, 1, axis=3)}, pk)
        got = json.loads((out / "look1466.json").read_text())
        ok = set(got["tags"]) == {"ref", "free"} and (out / "look-head-f0-8.jpg").stat().st_size > 0
        print("look1466 self:", "ok" if ok else "FAIL", json.dumps(got["decode"]))
        return 0 if ok else 1
    pk = pick()
    if pk is None:
        print("look1466: forwards1466.json has no free-running rows of full: nothing to show")
        return 4
    print("look1466 pick", json.dumps(pk), flush=True)
    if mode == "sheet":
        sheet(out, [t for t in ("ref", "free", "fed") if (out / f"{t}.frames.npy").exists()], pk)
        return 0
    auto(out, latents(pk), pk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
