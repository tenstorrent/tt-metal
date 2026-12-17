#!/usr/bin/env python3
"""Task 2058: the pair folder of one case (CPU only; run through fasth3-cpu, never in a device job).

pair2058.py <token> [--arms a,b,...] [--base ARM] [--out DIR]
For each arm that rendered <token> (out/<arm>/<arm>-<token>.json and frames/<arm>-<token>.yuv) it writes to
/home/smarton/fasth3/private/t2058/pairs/<token>/:
  <arm>-<token>.ffv1.mkv       the frames, lossless (FFV1, the pipeline's own yuv420; decoded back and compared)
  <arm>-<token>.mp4            the playable clip (x264 crf 14, with the sound where the arm gave one)
  pair-<base>-vs-<arm>-<token>.mp4   baseline left, arm right, full size, labelled
  grid-<token>.mp4             all arms in one picture (two per line)
  sheet-<token>.png            stills at frames 0, 8, 24, the middle and the last, one line per arm
  manifest.json                prompt, picture, sizes, seed, start-noise hashes, settings and sha256 of every file
A row of Parshwa's tree is the labelled proxy: 'proxy; Console deployed identity unverified'.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest2068 as m68  # inputs, per-call settings and sound of a clip (task 2068)

Q = Path(os.environ.get("T2058_Q", "/home/smarton/fasth3/data/t2058"))
P = Path(os.environ.get("T2058_P", "/home/smarton/fasth3/private/t2058"))
W, H, FPS, BAR = 1344, 768, 24, 48
PROXY = "proxy; Console deployed identity unverified"
LABELS = {
    "hfs": f"Parshwa's main a1a79798, Flash 6 forwards, Sol sparse tau 1.25 ({PROXY})",
    "hfd": "Parshwa's main a1a79798, Flash 6 forwards, dense",
    "hhs": f"Parshwa's main a1a79798, HyperFlow 8 forwards, Sol sparse tau 1.25 ({PROXY})",
    "hhd": "Parshwa's main a1a79798, HyperFlow 8 forwards, dense",
    "ofd": "ours ltx-rt 0f426385, Flash 6 forwards, as served (dense)",
    "ofc": "ours ltx-rt 0f426385, Flash 6 forwards, Sol tau 1.25, every forward and block sparse",
    "ohd": "ours ltx-rt 0f426385, HyperFlow 8 forwards, as served (dense)",
    "ohc": "ours ltx-rt 0f426385, HyperFlow 8 forwards, Sol tau 1.25, every forward and block sparse",
    "ohk": "ours ltx-rt 0f426385, HyperFlow 8 forwards, the card's Sol set-up (2 dense forwards, tau 1.0)",
}
for _n in "123":  # the same-submit pair (pairjob2058.sh)
    LABELS["phs" + _n] = LABELS["hhs"] + ", same broker job as the other arm"
    LABELS["poc" + _n] = LABELS["ohc"] + ", same broker job as the other arm"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def font(size):
    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(name):
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def bar(text, width):
    img = Image.new("RGB", (width, BAR), (16, 16, 16))
    ImageDraw.Draw(img).text((10, 10), text, fill=(240, 240, 240), font=font(22))
    return np.asarray(img)


def rgb(plane):
    return av.VideoFrame.from_ndarray(plane, format="yuv420p").to_ndarray(format="rgb24")


def write_ffv1(video, path):
    c = av.open(str(path), mode="w", format="matroska")
    s = c.add_stream("ffv1", rate=FPS)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    s.options = {"level": "3"}
    for plane in video:
        for pkt in s.encode(av.VideoFrame.from_ndarray(plane, format="yuv420p")):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    c.close()
    h = hashlib.sha256()
    n = 0
    with av.open(str(path)) as r:
        for frame in r.decode(video=0):
            h.update(frame.to_ndarray(format="yuv420p").tobytes())
            n += 1
    return n, h.hexdigest()


def write_x264(frames, path, width, height, wave=None, rate=None, yuv=False):
    c = av.open(str(path), mode="w", format="mp4")
    s = c.add_stream("libx264", rate=FPS)
    s.width, s.height, s.pix_fmt = width, height, "yuv420p"
    s.options = {"preset": "medium", "crf": "14"}
    a = None
    if wave is not None and rate:
        try:
            a = c.add_stream("aac", rate=int(rate))
        except Exception:
            a = None
    for f in frames:
        vf = av.VideoFrame.from_ndarray(f, format="yuv420p" if yuv else "rgb24")
        for pkt in s.encode(vf):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    if a is not None:
        try:
            w = np.asarray(wave, dtype=np.float32)
            w = w[None] if w.ndim == 1 else w
            w = w if w.shape[0] <= 2 else w.T
            af = av.AudioFrame.from_ndarray(np.ascontiguousarray(w), format="fltp", layout="stereo" if w.shape[0] == 2 else "mono")
            af.sample_rate = int(rate)
            for pkt in a.encode(af):
                c.mux(pkt)
            for pkt in a.encode():
                c.mux(pkt)
        except Exception as e:
            print(f"pair2058: no sound in {path.name}: {type(e).__name__}: {e}"[:200])
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("token")
    ap.add_argument("--arms", default="hfs,hfd,ofd,ofc")
    ap.add_argument("--base", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    token = args.token
    out = Path(args.out) if args.out else P / "pairs" / token
    out.mkdir(parents=True, exist_ok=True)
    arms, vids, rows, arm_rows = [], {}, {}, {}
    for arm in args.arms.split(","):
        rj, raw = Q / "out" / arm / f"{arm}-{token}.json", Q / "out" / arm / "frames" / f"{arm}-{token}.yuv"
        if not (rj.exists() and raw.exists()):
            continue
        row = json.loads(rj.read_text())
        arm_rows[arm] = [json.loads(f.read_text()) for f in sorted(rj.parent.glob(f"{arm}-*.json")) if f != rj and '"job": "%s"' % row.get("job") in f.read_text()]
        v = np.fromfile(raw, dtype=np.uint8).reshape(row["frames"], H * 3 // 2, W)
        got = hashlib.sha256(v.tobytes()).hexdigest()
        assert got == row["frames_sha256"], f"{arm}: frames on disk differ from the row's hash"
        arms.append(arm)
        vids[arm], rows[arm] = v, row
    if not arms:
        print(f"pair2058: no arm has {token}")
        return 3
    base = args.base if args.base in arms else arms[0]
    man = {
        "token": token,
        "case": rows[base].get("case"),
        "kind": rows[base].get("kind"),
        "frames": rows[base]["frames"],
        "width": W,
        "height": H,
        "fps": FPS,
        "seed": rows[base]["seed"],
        "baseline": base,
        "baseline_note": PROXY if base.startswith("h") else "ours",
        "arms": {},
        "files": {},
    }
    inp = m68.inputs(man["case"], man["kind"])  # the case file and pictures the driver bound (cases2064.json for vo)
    man["prompt"], man["prompt_sha256"], man["prompt_source"] = inp["prompt"], inp["prompt_sha256"], inp["prompt_source"]
    man["pictures"], man["voice"] = inp["pictures"], inp["voice"]
    for arm in arms:
        row, v = rows[arm], vids[arm]
        name = f"{arm}-{token}"
        n, back = write_ffv1(v, out / f"{name}.ffv1.mkv")
        wave, rate = None, row.get("sampling_rate")
        npy = Q / "out" / arm / f"{name}.audio.npy"
        if npy.exists() and rate:
            wave = np.load(npy)
        write_x264(v, out / f"{name}.mp4", W, H, wave, rate, yuv=True)
        setup = {}
        sj = Q / "out" / arm / "setup.jsonl"
        if sj.exists():
            setup = json.loads(sj.read_text().strip().splitlines()[-1])
        man["arms"][arm] = {
            "label": LABELS.get(arm, arm),
            "baseline_role": row.get("baseline_role"),
            "source": row.get("sha"),
            "job": row.get("job"),
            "timed": row.get("timed"),
            "call_s": row.get("call_s"),
            "forward_s": row.get("forward_s"),
            "forwards": row.get("forwards"),
            "sigmas": row.get("sigmas"),
            "noise": row.get("noise"),
            "prompt_sha256_12": row.get("prompt_sha256"),
            "frames_sha256": row["frames_sha256"],
            "lossless_frames": n,
            "lossless_matches_frames": back == row["frames_sha256"],
            "leaf_note": row.get("leaf_note"),
            "process_env_at_load": setup.get("switches"),  # not the per-call settings: see "effective"
            "effective": m68.effective(row, setup, arm_rows.get(arm, [])),
            "sound": m68.sound(npy, row, out / f"{name}.mp4"),
            "pins": setup.get("pins"),
            "info": {k: setup.get(k) for k in ("flash_dir", "sol_config", "sol_kwargs", "load_s") if k in setup},
        }
    man["same_start_noise"] = len({json.dumps(rows[a].get("noise"), sort_keys=True) for a in arms}) == 1
    frames = rows[base]["frames"]
    others = [a for a in arms if a != base]
    for arm in others:
        top = np.concatenate([bar("baseline: " + LABELS.get(base, base), W), bar(LABELS.get(arm, arm), W)], axis=1)
        gen = (np.concatenate([top, np.concatenate([rgb(vids[base][i]), rgb(vids[arm][i])], axis=1)]) for i in range(frames))
        write_x264(gen, out / f"pair-{base}-vs-{arm}-{token}.mp4", 2 * W, H + BAR)
    if len(arms) >= 3:
        order = [base] + others
        if len(order) % 2:
            order.append(None)

        def tile(a, i):
            if a is None:
                return np.zeros((H + BAR, W, 3), np.uint8)
            return np.concatenate([bar(("baseline: " if a == base else "") + LABELS.get(a, a), W), rgb(vids[a][i])])

        gen = (
            np.concatenate([np.concatenate([tile(order[j], i), tile(order[j + 1], i)], axis=1) for j in range(0, len(order), 2)])
            for i in range(frames)
        )
        write_x264(gen, out / f"grid-{token}.mp4", 2 * W, (H + BAR) * (len(order) // 2))
    idx = sorted({i for i in (0, 8, 24, frames // 2, frames - 1) if 0 <= i < frames})
    lines = []
    for a in [base] + others:
        cells = [np.asarray(Image.fromarray(rgb(vids[a][i])).resize((W // 2, H // 2), Image.LANCZOS)) for i in idx]
        lines.append(np.concatenate([bar(LABELS.get(a, a) + "   frames " + ", ".join(map(str, idx)), (W // 2) * len(idx)), np.concatenate(cells, axis=1)]))
    Image.fromarray(np.concatenate(lines)).save(out / f"sheet-{token}.png")
    for f in sorted(out.iterdir()):
        if f.name != "manifest.json" and f.is_file():
            man["files"][f.name] = {"sha256": sha(f), "bytes": f.stat().st_size}
    (out / "manifest.json.tmp").write_text(json.dumps(man, indent=1) + "\n")
    os.replace(out / "manifest.json.tmp", out / "manifest.json")
    ok = all(m["lossless_matches_frames"] for m in man["arms"].values())
    print(f"PAIR {out} arms {','.join(arms)} base {base} same_noise {man['same_start_noise']} lossless {ok}")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
