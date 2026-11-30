#!/usr/bin/env python
"""t1029: put the parity deliverables in the user's folder and write its index.html from the comparison files.

  final1029.py assemble --text TEXT.json [--data D] [--folder F]

TEXT.json is written by the worker who judged the results: {"answer": "...", "stage": "...", "cause": "...",
"paras": ["..."]} (plain text; "paras" are the paragraphs under the answer). Only files that exist are copied, so it
also serves an interim page while the free-running reference is still on its way. Top-level files only: the folder's
approximations.md, EXACT.txt, exact/, ladder/ and shift/ belong to task 1030 and are never touched. PARITY.txt is
not written here: it is written last, by hand, when the answer is final.
"""
import argparse
import html
import json
import shutil
from pathlib import Path

D = "/home/smarton/fasth3/data/t1029"
F = "/home/smarton/fasth3/private/dense-parity-v1t"
COPIES = [  # source under the data folder, name in the user's folder, what it is
    ("deliver4/side-by-side-4s.mp4", "side-by-side.mp4", "torch reference (left) beside the device clip (right), the reference's sound"),
    ("deliver4/reference-4s.mp4", "reference.mp4", "the torch reference alone, with sound"),
    ("out/4dd5215c522c-dump/dev4a.mp4", "device.mp4", "the device dense clip alone, with sound (blx04 job 548)"),
    ("deliver4/face-crop-2x-4s.mp4", "face-crop-2x.mp4", "the seated person at 2x, reference left, device right"),
    ("deliver4/psnr.csv", "psnr.csv", "PSNR per frame, device against the reference (luma and RGB)"),
    ("deliver4/psnr.png", "psnr.png", "its plot"),
    ("tf4/deliver/side-by-side-4s-fwd4.mp4", "forward4-from-device-input_side-by-side.mp4",
     "torch forward 4 run from the device's own state after forward 3 (left) beside the device clip (right)"),
    ("tf4/deliver/reference-fwd4-4s-fwd4.mp4", "forward4-from-device-input_reference.mp4", "that torch clip alone, with sound"),
    ("tf4/deliver/face-crop-2x-4s-fwd4.mp4", "forward4-from-device-input_face-crop-2x.mp4", "the seated person at 2x in that pair"),
    ("tf4/deliver/psnr-4s-fwd4.csv", "forward4-from-device-input_psnr.csv", "PSNR per frame of that pair"),
    ("tf4/deliver/psnr-4s-fwd4.png", "forward4-from-device-input_psnr.png", "its plot"),
    ("dec10/strip_140_160.png", "frames140-160_10s_torchVAE-vs-device.png",
     "10 s device clip, frames 140-160: the torch VAE on the device's latents (top) against the device's own decode"),
    ("dec10/psnr_torchdecode_vs_device.csv", "frames119-174_10s_torchVAE-vs-device_psnr.csv", "PSNR per frame of that pair"),
    ("deliver4/shimser.json", "shimmer-per-frame_each-side-from-the-noise.json", "shimmer per frame pair of the first pair: where its spikes sit in both clips"),
    ("tf4/shimser-fwd4.json", "shimmer-per-frame_forward4-from-device-input.json", "the same for the forward-4 pair"),
]


ENC = "libx264 medium, crf 18, yuv420p, 24 fps"
OWN = "the pipeline's own export (h264 Constrained Baseline, about 13 Mb/s)"
P1, P2, P3 = "4 s, each side from the noise", "4 s, torch forward 4 from the device's state", "10 s device clip, frames 119-174: the VAE alone"
SHIMMER = [  # file, clip, pair, latents, attention, decode, export, compared
    ("deliver4/shimmer.jsonl", "reference-4s.mp4", P1, "torch fp32, all 4 forwards", "exact (torch)", "torch VAE", ENC, True),
    ("deliver4/shimmer.jsonl", "device-sameenc.mp4", P1, "device, all 4 forwards (blx04 job 548)", "dense (H3_SOL_ATTN=0)", "device VAE", ENC, True),
    ("tf4/shimmer.jsonl", "reference-fwd4-4s-fwd4.mp4", P2, "device forwards 1-3, then torch fp32 forward 4",
     "dense on the device forwards, exact in torch", "torch VAE", ENC, True),
    ("tf4/shimmer.jsonl", "device-sameenc.mp4", P2, "device, all 4 forwards (blx04 job 548)", "dense (H3_SOL_ATTN=0)", "device VAE", ENC, True),
    ("dec10/shimmer.jsonl", "vae-torch-119-174.mp4", P3, "device, all 4 forwards (blx04 job 545)", "dense (H3_SOL_ATTN=0)", "torch VAE", ENC, True),
    ("dec10/shimmer.jsonl", "vae-device-119-174.mp4", P3, "device, all 4 forwards (blx04 job 545)", "dense (H3_SOL_ATTN=0)", "device VAE", ENC, True),
    ("deliver4/shimmer.jsonl", "dev4a.mp4", "4 s, the device's own mp4", "device, all 4 forwards (blx04 job 548)", "dense (H3_SOL_ATTN=0)",
     "device VAE", OWN, False),
]


def shim_line(path, clip):
    for ln in path.read_text().splitlines() if path.exists() else []:
        try:
            j = json.loads(ln)
        except ValueError:
            continue
        if Path(str(j.get("clip", ""))).name == clip and "shimmer" in j:
            return j
    return None


def load(p):
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        return json.loads(p.read_text())
    except ValueError:
        return None


def e(x):
    return html.escape(str(x))


def table(head, rows):
    out = ["<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>")
    return "\n".join(out + ["</table>"])


def fwd_cells(row, part):
    r = row[part]
    v, c = r["velocity"], r["channels"]
    return [row["forward"], row["kind"], row["sigma"], part, r["verdict"], f"{v['pcc']:.4f}", f"{v['rel_err']:.3f}", v["psnr_db"],
            f"{v['max_abs']:.3f}", f"{r['x0']['pcc']:.4f}", f"{r['state']['pcc']:.5f}", c["mean_gap_max"],
            f"{c['std_ratio_min']}-{c['std_ratio_max']}"]


def cmd_assemble(a):
    data, folder = Path(a.data), Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.loads(Path(a.text).read_text())
    have = []
    for src, name, what in COPIES:
        s = data / src
        if s.exists() and s.stat().st_size:
            shutil.copyfile(s, folder / (name + ".part"))
            (folder / (name + ".part")).replace(folder / name)
            have.append((name, what))
    # the forwards: the newest free-running comparison holds every forward so far; the teacher-forced ones beside it
    judged = []
    for i in (4, 3, 2, 1):
        j = load(data / f"tf4/early_f{i}.json") or (load(data / "out/4dd5215c522c-dump/early.json") if i == 4 else None)
        if j and len(j.get("judged", [])) >= i:
            judged = j["judged"][:]
            break
    for f in sorted(data.glob("tf*/tf*.json")):
        j = load(f)
        if j:
            judged.append(j)
    inp = load(data / "tf4/early_in.json") or {}
    (folder / "parity-forwards.json").write_text(json.dumps({"inputs": {k: inp.get(k) for k in (
        "noise", "sigmas_equal", "layout_equal", "text_encoder", "device_repeat")}, "forwards": judged}, indent=1) + "\n")
    h = ["<!doctype html><meta charset=utf-8><title>Device dense path against the torch reference: 10Eros-Max v1.0 Turbo, seed 6</title>",
         "<style>body{font:15px/1.45 sans-serif;max-width:1100px;margin:1.5em auto;padding:0 1em}table{border-collapse:collapse;margin:.6em 0}"
         "td,th{border:1px solid #bbb;padding:3px 7px;font-size:13px;text-align:left}video,img{max-width:100%}h2{margin-top:1.6em}</style>",
         "<h1>Device dense path against the torch reference</h1>",
         f"<p><b>Answer: {e(text['answer'])}</b></p>", f"<p><b>First departing stage:</b> {e(text['stage'])}</p>",
         f"<p><b>Cause:</b> {e(text['cause'])}</p>"]
    h += [f"<p>{e(p)}</p>" for p in text.get("paras", [])]
    if inp:
        te, n = inp.get("text_encoder", {}), inp.get("noise", {})
        h += ["<h2>Inputs</h2>", table(["what", "result"], [
            ["starting noise, video and audio", "bit-equal" if n.get("video_equal") and n.get("audio_equal") else "differs"],
            ["sigmas", "equal" if all(inp.get("sigmas_equal", {}).get(k) for k in ("video", "audio")) else "differ"],
            ["token layout and position ids", "equal" if all(inp.get("layout_equal", {}).values()) else "differ"],
            ["text encoder output (device against fp32 torch)", f"PCC {te.get('pcc')}, relative error {te.get('rel_err')}, "
             f"lowest token PCC {te.get('per_token_pcc_min')} ({te.get('torch_tokens')} tokens)"],
            ["device run repeated (same job)", "bit-identical after every forward" if all(
                x.get("max_abs") == 0 for x in inp.get("device_repeat", {}).get("after", [{}])) else "differs"]])]
    if judged:
        rows = [fwd_cells(r, p) for r in judged for p in ("video", "audio")]
        h += ["<h2>Each forward</h2>",
              "<p>free-running: each side continues from its own state, so a later forward also carries the earlier ones' difference. "
              "teacher-forced: the torch forward is run from the device's own input of that forward, so it judges that forward alone. "
              "velocity is the model's output of the forward; x0 its clean-latent estimate; state the latent after the forward.</p>",
              table(["forward", "kind", "sigma", "latent", "verdict", "velocity PCC", "rel err", "PSNR dB", "max abs diff", "x0 PCC",
                     "state PCC", "channel mean gap (std)", "channel std ratio"], rows)]
    rows = []
    for name, f in (("VAE, 10 s clip frames 119-174: torch VAE on the device's latents against the device's frames before export", "dec10/frames_torch_vs_device.json"),
                    ("export, 10 s clip: mp4 against the frames before export", "dec10/frames_mp4_vs_pre.json"),
                    ("VAE, 4 s clip: torch VAE on the device's latents against the device's frames before export", "dec4/frames_torch_vs_device.json"),
                    ("export, 4 s clip: mp4 against the frames before export", "dec4/frames_mp4_vs_pre.json")):
        j = load(data / f)
        if j:
            y = j["psnr_y_db"]
            rows.append([name, y["mean"], f"{y['min']} (frame {y['min_frame']})", "; ".join(f"{k[5:].replace('_', '-')}: {v}" for k, v in y.items() if k.startswith("mean_")),
                         j["psnr_rgb_db"]["mean"]])
    for name, f in (("4 s clip: device against the torch reference", "deliver4.json"),
                    ("4 s clip: device against torch forward 4 from the device's input", "tf4/deliver.json")):
        j = load(data / f)
        if j:
            rows.append([name, j["psnr_y_mean"], j["psnr_y_min"], "", j["psnr_rgb_mean"]])
    if rows:
        h += ["<h2>Decode, export and the finished clip</h2>", table(["pair", "luma PSNR mean, dB", "lowest frame", "frames", "RGB PSNR mean, dB"], rows)]
    probe = data / "dec10/ffprobe.txt"
    if probe.exists():
        h.append(f"<p>Export of the device clip (ffprobe): <code>{e(probe.read_text().strip())}</code></p>")
    rows, last = [], {}
    for f, clip, pair, latents, attn, vae, enc, cmp_ in SHIMMER:
        j = shim_line(data / f, clip)
        if not j:
            continue
        over = ""
        if cmp_ and last.get(pair):
            over = f"{(j['shimmer'] / last[pair] - 1) * 100:+.1f}%"
        elif cmp_:
            last[pair] = j["shimmer"]
            over = "(the reference of this pair)"
        else:
            over = "not compared (another export)"
        rows.append([pair, clip, latents, attn, vae, enc, j.get("frames"), j["shimmer"], j.get("shimmer_p90"), j.get("noise_rms"),
                     j.get("detail"), over])
    if rows:
        h += ["<h2>Shimmer (the chat agent's measure, /home/smarton/chat-run/shimmer.py)</h2>",
              f"<p>export: {e(ENC)} for every compared row, written from the frames before export; arms are compared at this one "
              "export only and only inside a pair (same length and pixel size). The device's own mp4 (the pipeline's export) is "
              "listed apart and not compared. Numbers of different pairs do not compare with each other, nor with shimmer numbers "
              "of other pages (another export or another length).</p>",
              table(["pair", "clip", "latents from", "attention", "decode", "export", "frames", "shimmer", "p90", "noise rms",
                     "detail", "device over reference"], rows)]
    h.append("<h2>Files</h2>")
    for name, what in have:
        if name.endswith(".mp4"):
            h.append(f"<p>{e(what)}: <a href='{e(name)}'>{e(name)}</a><br><video src='{e(name)}' controls loop muted width=1100></video></p>")
        elif name.endswith(".png"):
            h.append(f"<p>{e(what)}: <a href='{e(name)}'>{e(name)}</a><br><img src='{e(name)}'></p>")
        else:
            h.append(f"<p>{e(what)}: <a href='{e(name)}'>{e(name)}</a></p>")
    h.append("<p>The numbers of the tables: <a href='parity-forwards.json'>parity-forwards.json</a>. Task 1030's files in this folder "
             "(approximations.md, EXACT.txt, exact/, ladder/, shift/) are the device's own exact-settings and step-count renders.</p>")
    (folder / "index.html.part").write_text("\n".join(h) + "\n")
    (folder / "index.html.part").replace(folder / "index.html")
    print(json.dumps({"folder": str(folder), "files": [n for n, _ in have], "forwards": len(judged)}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["assemble"])
    p.add_argument("--text", required=True)
    p.add_argument("--data", default=D)
    p.add_argument("--folder", default=F)
    a = p.parse_args()
    cmd_assemble(a)


if __name__ == "__main__":
    main()
