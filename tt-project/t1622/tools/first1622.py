#!/usr/bin/env python3
"""Task 1622, CPU only, run with python -I. OFF and ON are clip prefixes: <out>/<label>/<label>-<TOK> (no extension).

first1622.py valid OFF ON EXPECT_OFF EXPECT_ON WxH
    Rule A2's valid-arm check. Prints each arm's `bucket` and `buckets_seen` (clip json), the start-noise sha256 of
    both arms (clip json `noise_sha256`, and the arm's noise/*.json files of this clip's frame count and seed) and the
    size of the lossless frames; the last line is one JSON record. Exit 0 = valid; exit 3 = not valid, with the
    reasons on lines that start with NOT VALID.
first1622.py first OFF ON
    The first pass of tt-project/t1488/qual1488.sh (its inline FIRST code, OFF in the dense place and ON in the
    sparse place, same keys and digits): noise sha256 equal, luma PSNR of the lossless frames (size from the json's
    frames_shape), PCC of the denoised latent (.rows.npy), cosine of the sound (frames/<clip>.audio.npy). Added keys:
    size, bucket and buckets_seen in each arm's record.
first1622.py labels OFF ON CELL BOX COMMIT OUTDIR
    The label of each arm's look files, written to OUTDIR: OFF.l1.txt / ON.l1.txt (arm, rung, cell), OFF.l2.txt /
    ON.l2.txt (render date, box, build commit) for ffmpeg's drawtext, and OFF.side.txt / ON.side.txt (the side text).
    Render date = the `at` of the clip's row in the arm's results.jsonl (UTC), else the clip json's file time.
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np


def rec(p):
    v = json.load(open(p + ".json"))
    return v[0] if isinstance(v, list) else v


def fr(p, ext):
    return os.path.join(os.path.dirname(p), "frames", os.path.basename(p) + ext)


def size_of(r):
    sh = r.get("frames_shape") or [0, 1152, 1344]
    return int(sh[2]), int(sh[1]) * 2 // 3


def noise_files(p):
    """the arm's noise/*.json of this clip's frame count and seed: {file name: {video, audio}}"""
    m = re.search(r"-n(\d+)-.*-s(\d+)$", os.path.basename(p))
    out = {}
    if m:
        for f in sorted(glob.glob(os.path.join(os.path.dirname(p), "noise", f"*-n{m.group(1)}-s{m.group(2)}.json"))):
            try:
                j = json.load(open(f))
                out[os.path.basename(f)] = {k: (j.get(k) or {}).get("sha256_of_bytes") for k in ("video", "audio")}
            except Exception as e:
                out[os.path.basename(f)] = {"error": f"{type(e).__name__}: {e}"[:120]}
    return out


def valid(off, on, want_off, want_on, canvas):
    W, H = [int(v) for v in canvas.split("x")]
    bad, out = [], {"canvas": canvas}
    for arm, p, want in (("OFF", off, int(want_off)), ("ON", on, int(want_on))):
        try:
            r = rec(p)
        except Exception as e:
            bad.append(f"{arm}: no clip json ({type(e).__name__}: {e})"[:200])
            continue
        nf = noise_files(p)
        size = size_of(r) if r.get("frames_shape") else None
        try:
            ybytes = os.path.getsize(fr(p, ".yuv"))
        except OSError:
            ybytes = None
        o = {"clip": os.path.basename(p), "bucket": r.get("bucket"), "buckets_seen": r.get("buckets_seen"), "expected": want,
             "noise_sha256": r.get("noise_sha256"), "noise_error": r.get("noise_error"), "noise_files": nf, "size": size,
             "frames_shape": r.get("frames_shape"), "yuv_bytes": ybytes, "job": r.get("job"), "tree": r.get("tree"), "host": r.get("host")}
        out[arm] = o
        print(f"{arm:3} {o['clip']}: bucket {o['bucket']} (expected {want}), buckets_seen {o['buckets_seen']}")
        print(f"    noise_sha256 (clip json): {json.dumps(o['noise_sha256'])}" + (f"  noise_error {o['noise_error']}" if o["noise_error"] else ""))
        for name, h in nf.items():
            print(f"    noise/{name}: {json.dumps(h)}")
        if not nf:
            print("    noise/: no json of this frame count and seed (the clip json's hashes stand alone)")
        print(f"    frames_shape {o['frames_shape']} = {size}, {ybytes} bytes of lossless frames, job {o['job']}, tree {str(o['tree'])[:12]}, host {o['host']}")
        if o["bucket"] != want:
            bad.append(f"{arm}: rung (bucket) is {o['bucket']}, not {want}")
        if o["buckets_seen"] and any(b != o["bucket"] for b in o["buckets_seen"]):
            print(f"    NOTE: buckets_seen holds a rung other than the last one: {o['buckets_seen']}")
        if size != (W, H):
            bad.append(f"{arm}: frames are {size}, not {W}x{H}")
        elif ybytes is None or ybytes == 0 or ybytes % (W * H * 3 // 2) or ybytes // (W * H * 3 // 2) != int(o["frames_shape"][0]):
            bad.append(f"{arm}: {ybytes} bytes of lossless frames are not {o['frames_shape'][0]} whole {W}x{H} yuv420p frames")
        ns = o["noise_sha256"]
        if not (isinstance(ns, dict) and ns and all(ns.values())):
            bad.append(f"{arm}: no start-noise sha256 in the clip json ({o['noise_error'] or 'empty'})")
        for name, h in nf.items():
            if isinstance(ns, dict) and "error" not in h and any(ns.get(k) and h.get(k) and ns[k] != h[k] for k in ("video", "audio")):
                print(f"    NOTE: noise/{name} was written by another clip of this folder with another draw than this clip's json names")
    if "OFF" in out and "ON" in out:
        a, b = out["OFF"]["noise_sha256"], out["ON"]["noise_sha256"]
        out["noise_equal"] = bool(a) and a == b and (all(a.values()) if isinstance(a, dict) else True)
        if not out["noise_equal"]:
            bad.append(f"start-noise sha256 differ or are missing: OFF {json.dumps(a)} ON {json.dumps(b)}")
        print(f"start noise sha256 of the two clip jsons: {'equal' if out['noise_equal'] else 'DIFFER'}")
    out["valid"], out["why"] = not bad, bad
    for b in bad:
        print("NOT VALID:", b)
    print(json.dumps(out))
    return 0 if not bad else 3


def first(dn, sp):
    rd, rp = rec(dn), rec(sp)
    nd, ns = rd.get("noise_sha256"), rp.get("noise_sha256")
    out = {"noise_dense": nd, "noise_sparse": ns, "noise_equal": bool(nd) and nd == ns and all(nd.values()) if isinstance(nd, dict) else bool(nd) and nd == ns}
    for k, r in (("dense", rd), ("sparse", rp)):
        out[k] = {x: r.get(x) for x in ("job", "tree", "sol_schedule", "vsa_sparsity", "dynamic_length", "forwards", "call_s", "noise_error", "bucket", "buckets_seen")}
    W, H = size_of(rd)
    out["size"] = [W, H]
    fs = W * H * 3 // 2
    a, b = np.memmap(fr(dn, ".yuv"), np.uint8, "r"), np.memmap(fr(sp, ".yuv"), np.uint8, "r")
    if size_of(rp) != (W, H):
        out["psnr_why"] = f"the two arms' frames_shape differ ({rd.get('frames_shape')} and {rp.get('frames_shape')})"
    elif a.size == b.size and a.size and a.size % fs == 0:
        per = []
        for i in range(a.size // fs):
            d = a[i * fs:i * fs + W * H].astype(np.float32) - b[i * fs:i * fs + W * H].astype(np.float32)
            mse = float(np.mean(d * d, dtype=np.float64))
            per.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
        out.update(frames=len(per), psnr_mean=round(float(np.mean(per)), 2), psnr_min=round(float(np.min(per)), 2), psnr_min_at=int(np.argmin(per)))
    else:
        out["psnr_why"] = f"frame files differ in size or are not whole {W}x{H} frames ({a.size} and {b.size} bytes)"
    for key, ext, f in (("pcc_latent", ".rows.npy", lambda p, e: p + e), ("audio_cos", ".audio.npy", fr)):
        try:
            x, y = (np.load(f(p, ext)).astype(np.float64).ravel() for p in (dn, sp))
            if x.size != y.size:
                out[key + "_why"] = f"sizes differ ({x.size} and {y.size})"
            elif key == "pcc_latent":
                out[key] = round(float(np.corrcoef(x, y)[0, 1]), 5)
            else:
                out[key] = round(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)), 5)
        except Exception as e:
            out[key + "_why"] = f"{type(e).__name__}: {e}"[:120]
    print(json.dumps(out))
    return 0


def when(p):
    name, at = os.path.basename(p), None
    try:
        for ln in open(os.path.join(os.path.dirname(p), "results.jsonl")):
            if ln.strip().startswith("{"):
                r = json.loads(ln)
                if r.get("clip") == name and r.get("at"):
                    at = str(r["at"])
    except Exception:
        pass
    if at and re.fullmatch(r"[0-9T:Z .+-]{10,40}", at):
        return at.replace("T", " ").replace("Z", " UTC"), "results.jsonl"
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(os.path.getmtime(p + ".json"))), "the clip json's file time"


def labels(off, on, cell, box, commit, outdir):
    safe = lambda v: re.sub(r"[^0-9A-Za-z_.,:+ -]", "?", str(v))
    for arm, p, what in (("OFF", off, "table floor off"), ("ON", on, "table floor on")):
        r = rec(p)
        at, src = when(p)
        l1 = f"{arm}  {what}, rung {safe(r.get('bucket'))}  {safe(cell)} seed {safe(r.get('seed', 44))}"
        l2 = f"rendered {at}  {safe(box)}  {safe(commit)}"
        side = [f"clip: {os.path.basename(p)}", f"arm: {arm} ({what}), rung (clip json bucket) {r.get('bucket')}, buckets_seen {r.get('buckets_seen')}",
                f"cell: {cell}, frames_shape {r.get('frames_shape')}, seed {r.get('seed')}, forwards {r.get('forwards')}",
                f"rendered: {at} (from {src})", f"box: {box} (clip json host: {r.get('host')})",
                f"build: serve commit {commit} (clip json tree: {r.get('tree')}, job {r.get('job')})",
                f"start noise sha256: {json.dumps(r.get('noise_sha256'))}"]
        for ext, text in (("l1", l1), ("l2", l2), ("side", "\n".join(side))):
            with open(os.path.join(outdir, f"{arm}.{ext}.txt"), "w") as f:
                f.write(text + "\n")
        print(l1 + " | " + l2)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 8 and sys.argv[1] == "labels":
        sys.exit(labels(*sys.argv[2:8]))
    if len(sys.argv) >= 7 and sys.argv[1] == "valid":
        sys.exit(valid(*sys.argv[2:7]))
    if len(sys.argv) >= 4 and sys.argv[1] == "first":
        sys.exit(first(sys.argv[2], sys.argv[3]))
    sys.exit(__doc__)
