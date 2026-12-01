"""t1063: two add-ons to t1048's QKV confirm from the clips already on disk (no render, no device).
audio: loudness, range and peak of every confirm clip's own sound track (ffmpeg ebur128) -> audio.jsonl
stills: three frames of chosen side-by-side pairs, stacked -> look/<pair>-t1063.png
Run each through tt-project/harness/bin/fasth3-cpu (one process, 4 threads, nice 19)."""
import json, os, re, subprocess, sys

Q = "/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/qkv-confirm"
FFMPEG = "/usr/bin/ffmpeg"
CELLS = {"turbo8-sol-qkv": ("turbo-euler-cq{}-sol", (42, 43, 44)), "mystic025-8-dense-qkv": ("mystic-euler-cq{}-dense", (42, 43, 44, 45)),
         "turbo6-sol-qkv": ("turbo-euler-cq{}-sol6", (42, 43, 44))}
STILLS = ["turbo-euler-cqqkv-sol-c4-s43", "turbo-euler-cqqkv-sol-c2-s42", "mystic-euler-cqqkv-dense-c4-s42", "mystic-euler-cqqkv-dense-c4-s44",
          "turbo-euler-cqqkv-sol6-c2-s42", "turbo-euler-cqqkv-sol6-c4-s42"]


def audio():
    out = os.path.join(Q, "audio.jsonl")
    done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for cell, (pat, seeds) in CELLS.items():
            for part in ("base", "qkv"):
                for s in seeds:
                    for c in (4, 1, 2, 3):
                        name = f"{pat.format(part)}-c{c}-s{s}"
                        if name in done:
                            continue
                        p = subprocess.run([FFMPEG, "-nostats", "-hide_banner", "-threads", "4", "-i", f"{Q}/clips/{name}.mp4", "-vn", "-af", "ebur128=peak=true",
                                            "-f", "null", "-"], capture_output=True, text=True)
                        t = p.stderr[p.stderr.rfind("Summary:"):] if "Summary:" in p.stderr else ""
                        g = lambda pat_: (lambda m: float(m.group(1)) if m else None)(re.search(pat_, t))
                        row = {"name": name, "cell": cell, "part": "control" if part == "base" else "qkv", "rc": p.returncode, "lufs": g(r"I:\s+(-?[\d.]+) LUFS"),
                               "lra": g(r"LRA:\s+(-?[\d.]+) LU"), "peak_dbfs": g(r"Peak:\s+(-?[\d.]+) dBFS")}
                        f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())
    rows = [json.loads(l) for l in open(out)]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    for cell in CELLS:
        for part in ("control", "qkv"):
            r = [x for x in rows if x["cell"] == cell and x["part"] == part]
            ok = [x for x in r if x["lufs"] is not None]
            print(cell, part, "clips", len(r), "with sound", len(ok), "loudness", mean([x["lufs"] for x in ok]), "LUFS (", min(x["lufs"] for x in ok), "to",
                  max(x["lufs"] for x in ok), ") range", mean([x["lra"] for x in ok]), "LU peak max", max(x["peak_dbfs"] for x in ok), "dBFS")


def stills():
    os.makedirs(f"{Q}/look", exist_ok=True)
    for name in STILLS:
        dst = f"{Q}/look/{name}-t1063.png"
        if os.path.exists(dst):
            continue
        tmp = dst + ".tmp.png"
        ins = [a for t in ("2.5", "6.25", "9.5") for a in ("-ss", t, "-i", f"{Q}/pairs/{name}.mp4")]
        p = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-threads", "4", *ins, "-filter_complex", "[0:v][1:v][2:v]vstack=inputs=3", "-frames:v", "1", tmp])
        if p.returncode == 0:
            os.replace(tmp, dst)
        print(name, "rc", p.returncode, dst)


if __name__ == "__main__":
    {"audio": audio, "stills": stills}[sys.argv[1]]()
