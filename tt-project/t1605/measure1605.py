#!/usr/bin/env python3
"""measure1605.py: task 1605's picture rows from clips on record (CPU only; ffmpeg, first.py and bgstab.py go through
fasth3-cpu, one process at a time). No device, no render.

Per arm and clip with lossless frames on record: the one encode (x264 veryfast crf 17 from the .yuv), first.py's line
against the start picture (start-picture clips), the colour clip over its frame-difference video (x8), the side-by-side
pair against the 8-step as served on the same seed, and bgstab.py's background row against the 8-step as served.
Writes /home/smarton/fasth3/data/t1605/rows.json and the clips under /home/smarton/fasth3/private/sol-vs-flash.
A rerun skips what exists.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data")
ROOT = D / "t1605"
PRIV = Path("/home/smarton/fasth3/private/sol-vs-flash")
CPU = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu"
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
PIC = "/home/smarton/fasth3/data/t1444/frames/ex4-first.png"
BGSTAB = "/home/smarton/fasth3/tt-metal/tt-project/t990/bgstab.py"
X264 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()
STACK = ("[%d:v]split[a%d][b%d];[a%d]format=yuv420p[c%d];[b%d]format=gbrp,tblend=all_mode=difference,"
         "lutrgb=r=min(val*8\\,255):g=min(val*8\\,255):b=min(val*8\\,255),format=yuv420p[d%d];[c%d][d%d]vstack=inputs=2")
# arm -> (folder, start-picture stem, text stem); {s} is the seed
ARMS = {
    "hf8-served": (D / "t1586/out/splithf1", "splithf1-hex4s-n243-f8-a-s{s}-armS", "splithf1-hmos-n243-f8-t-s{s}-armS"),
    "hf8-lowres": (D / "t1586/out/splithf1", "splithf1-hex4s-n243-f8-a-s{s}-armL", "splithf1-hmos-n243-f8-t-s{s}-armL"),
    "hf8-sol": (D / "t1586/out/splithf2", "splithf2-hex4s-n243-f8-a-s{s}-armA", "splithf2-hmos-n243-f8-t-s{s}-armA"),
    "flash-served": (D / "t1526/out/flashon-b21574", "flashon-b21574-ex4s-n243-f6-a-s{s}", "flashon-b21574-mos-n243-f6-t-s{s}"),
    "flash-authorlen": (D / "t1526/out/flashld-s1574b2", "flashld-s1574b2-ex4s-n243-f6-a-s{s}", "flashld-s1574b2-mos-n243-f6-t-s{s}"),
}
REF = "hf8-served"
SEEDS = {"pic": [44, 42, 43], "text": [42, 43, 44]}


def run(cmd, **kw):
    return subprocess.run([CPU] + [str(c) for c in cmd], capture_output=True, text=True, **kw)


def crf17(folder, stem):
    yuv = folder / "frames" / (stem + ".yuv")
    if not yuv.exists():
        return None
    out = ROOT / "crf17" / (stem + "-crf17.mp4")
    if not out.exists():
        tmp = out.with_suffix(".tmp.mp4")
        rc = run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1344x768",
                  "-r", "24", "-i", yuv, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                  "-an", tmp], timeout=600)
        if rc.returncode or not tmp.exists():
            print("ENCODE_FAILED", stem, rc.stderr[-300:], flush=True)
            return None
        tmp.rename(out)
    return out


def first(path):
    out = run([PY, "-I", "/home/smarton/chat-run/first.py", PIC, path], cwd=ROOT / "tmp", timeout=900)
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", out.stdout)
    if not m:
        print("FIRST_FAILED", path.name, out.stderr[-300:], flush=True)
        return None
    return dict(text=float(m.group(1)), leaves=float(m.group(2)), line=out.stdout.strip().splitlines()[-1])


def video(inputs, graph, out):
    if out.exists():
        return out
    tmp = out.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "4"]
    for i in inputs:
        cmd += ["-i", i]
    rc = run(cmd + ["-filter_complex", graph] + X264 + ["-an", tmp], timeout=1200)
    if rc.returncode or not tmp.exists():
        print("VIDEO_FAILED", out.name, rc.stderr[-300:], flush=True)
        return None
    tmp.rename(out)
    return out


def stack(i):
    return STACK % ((i,) * 9)


def record(folder, stem):
    f = folder / (stem + ".json")
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    h = d.get("host") if isinstance(d.get("host"), dict) else {}
    n = d.get("noise_sha256")
    return dict(tree=str(d.get("tree"))[:12], job=d.get("job"), bucket=d.get("bucket"), call_s=d.get("call_s"),
                load1=h.get("load1"), noise=(n.get("video") if isinstance(n, dict) else n), sol=str(d.get("sol_schedule")),
                forwards=d.get("forwards"), frames_sha256=str(d.get("frames_sha256"))[:16])


def main():
    for sub in ("crf17", "tmp", "bg"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("clips", "pairs"):
        (PRIV / sub).mkdir(parents=True, exist_ok=True)
    cache = ROOT / "rows.json"
    rows = json.loads(cache.read_text()) if cache.exists() else {}

    def save():
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=1))
        tmp.rename(cache)

    # 1. one encode + first.py + colour over difference
    for kind, idx in (("pic", 1), ("text", 2)):
        for seed in SEEDS[kind]:
            for arm, spec in ARMS.items():
                key = "%s/%s/s%d" % (arm, kind, seed)
                stem = spec[idx].format(s=seed)
                row = rows.setdefault(key, {})
                row.update(arm=arm, kind=kind, seed=seed, stem=stem, **record(spec[0], stem))
                clip = crf17(spec[0], stem)
                if clip is None:
                    row["clip"] = None
                    save()
                    continue
                row["clip"] = str(clip)
                if kind == "pic" and "first" not in row:
                    row["first"] = first(clip)
                if seed == SEEDS[kind][0]:
                    look = video([clip], stack(0), PRIV / "clips" / ("%s-%s-s%d-colour-over-diff.mp4" % (arm, kind, seed)))
                    row["look"] = str(look) if look else None
                save()
                print("ROW", key, (row.get("first") or {}).get("line", "")[-150:], flush=True)
    # 2. pairs against the 8-step as served (left) on the first seed of each clip, colour over difference
    for kind in ("pic", "text"):
        seed = SEEDS[kind][0]
        ref = rows.get("%s/%s/s%d" % (REF, kind, seed), {}).get("clip")
        for arm in ARMS:
            row = rows.get("%s/%s/s%d" % (arm, kind, seed), {})
            if arm == REF or not ref or not row.get("clip"):
                continue
            out = PRIV / "pairs" / ("%s-left-%s-right-%s-s%d.mp4" % (REF, arm, kind, seed))
            pair = video([ref, row["clip"]], stack(0) + "[l];" + stack(1) + "[r];[l][r]hstack=inputs=2", out)
            row["pair"] = str(pair) if pair else None
            save()
            print("PAIR", out.name, bool(pair), flush=True)
    # 3. background stability against the 8-step as served, same seed
    todo = []
    for key, row in sorted(rows.items()):
        ref = rows.get("%s/%s/s%d" % (REF, row["kind"], row["seed"]), {}).get("clip")
        if row["arm"] != REF and ref and row.get("clip") and "bg" not in row:
            todo.append((key, ref, row["clip"]))
    for key, ref, clip in todo:
        label = key.replace("/", "_")
        pairs, out = ROOT / "bg" / (label + ".pairs"), ROOT / "bg" / (label + ".jsonl")
        pairs.write_text("%s %s %s\n" % (label, ref, clip))
        if out.exists():
            out.unlink()
        rc = run([PY, BGSTAB, "--pairs", pairs, "--out", out, "--viz", ROOT / "bg" / "viz", "--cell", label], timeout=1500)
        if rc.returncode or not out.exists():
            print("BG_FAILED", key, rc.stderr[-300:], flush=True)
            continue
        rows[key]["bg"] = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
        save()
        print("BG", key, json.dumps(rows[key]["bg"])[:400], flush=True)
    print("MEASURE_DONE", len(rows), flush=True)


if __name__ == "__main__":
    sys.exit(main())
