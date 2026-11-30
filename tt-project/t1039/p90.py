#!/usr/bin/env python3
"""t1039: shimmer facts beside the floor25 table (update 04:06 PST 11-30, message id 1848). CPU only; run it as
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python p90.py run`.
  run    every Euler and LCM clip in /home/smarton/fasth3/private/lcm-sampler/ through /home/smarton/chat-run/shimmer.py
         (median and worst tenth of frame pairs) and shimser.py (the per-frame-pair series), both read in place, and
         its mean luma (gray levels, every frame). Appends to shimmer.jsonl, shimser.jsonl and luma.jsonl there; a clip
         already in a file is skipped, so a rerun resumes. Ends with `table`.
  table  P90.txt: per model, step count and arm the mean median, mean worst tenth, spike height and detail, the pairs
         where LCM is lower, and the mean luma per case. Facts only: RULES.txt has no shimmer line.
Spike height: the series is folded on the 17-frame-pair cycle the chat agent found (message id 1848); frame pairs 0, 4,
8, 12 and 16 of each cycle are the spikes (the VAE's latent-frame borders), the other 12 the level between them. A
clip's spike height is the mean of its series at the spike pairs, x1000; the range is over the arm's clips.
"""
import importlib.util, json, re, statistics, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DEST = Path("/home/smarton/fasth3/private/lcm-sampler")
TOOLS = {"shimmer": "/home/smarton/chat-run/shimmer.py", "shimser": "/home/smarton/chat-run/shimser.py"}
NAME = re.compile(r"^(v1t|mystic)-(euler|lcm)-(\d+)f_ex(\d+)_s(\d+)$")
CYCLE = 17


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def luma(path):
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            "scale=336:192",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return {"clip": path.name, "luma": round(float(np.frombuffer(raw, np.uint8).mean()), 2)}


def tool(kind):
    """The chat agent's measure(), read in place: no bytecode is written beside it and its own command line is empty."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(f"chat_{kind}", TOOLS[kind])
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod.measure


def run():
    """One process, 4 threads (fasth3-cpu's limit); v1t before mystic, 8 forwards before 6."""
    measure = {"shimser": tool("shimser"), "shimmer": tool("shimmer"), "luma": luma}
    clips = sorted(
        (p for p in DEST.glob("*.mp4") if NAME.match(p.stem)),
        key=lambda p: (NAME.match(p.stem).group(1) != "v1t", -int(NAME.match(p.stem).group(3)), p.name),
    )
    have = {kind: {r["clip"] for r in rows(DEST / f"{kind}.jsonl")} for kind in measure}
    todo = [(kind, clip) for clip in clips for kind in measure if clip.name not in have[kind]]
    lock = threading.Lock()

    def one(job):
        kind, clip = job
        rec = measure[kind](clip if kind == "luma" else str(clip))
        with lock, (DEST / f"{kind}.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(kind, clip.name, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, todo))
    table()


SPIKES = (0, 4, 8, 12, 16)


def spike(sh):
    """(spike height, level between the spikes), x1000, of one clip's series."""
    sh = np.asarray(sh, np.float64)
    at = np.isin(np.arange(len(sh)) % CYCLE, SPIKES)
    return 1000 * float(sh[at].mean()), 1000 * float(sh[~at].mean())


def table():
    shim = {r["clip"][:-4]: r for r in rows(DEST / "shimmer.jsonl")}
    ser = {r["clip"][:-4]: spike(r["sh"]) for r in rows(DEST / "shimser.jsonl") if r["sh"]}
    lum = {r["clip"][:-4]: r["luma"] for r in rows(DEST / "luma.jsonl")}
    keys = sorted(k for k in shim if NAME.match(k) and k in ser)
    L = [
        "Shimmer facts, still-camera cases 1-4 (no rule reads these: RULES.txt was written before them).",
        "shimmer.py: share of the fine detail that changes from one frame to the next after motion is taken out;",
        "median and worst tenth (p90) of a clip's frame pairs. shimser.py: the same per frame pair; spike = pairs 0, 4,",
        "8, 12, 16 of each 17 (the VAE's latent-frame borders), between = the other 12; x1000. Lower = calmer.",
        "detail = fine-detail RMS in gray levels (how much there is to shimmer). Pairs share their starting noise.",
        "",
    ]
    for model in ("v1t", "mystic"):
        for fw in sorted({int(NAME.match(k).group(3)) for k in keys if k.startswith(model + "-")}, reverse=True):
            arm = {
                a: {NAME.match(k).group(4, 5): k for k in keys if k.startswith(f"{model}-{a}-{fw}f_")}
                for a in ("euler", "lcm")
            }
            pairs = sorted(set(arm["euler"]) & set(arm["lcm"]))
            if not pairs:
                continue
            L.append(f"{model} {fw} forwards, {len(pairs)} pairs:")
            for a in ("euler", "lcm"):
                ks = [arm[a][p] for p in pairs]
                sp, bt = [ser[k][0] for k in ks], [ser[k][1] for k in ks]
                L.append(
                    f"  {a:5s} median {statistics.mean(shim[k]['shimmer'] for k in ks):.4f}  "
                    f"worst tenth {statistics.mean(shim[k]['shimmer_p90'] for k in ks):.4f}  "
                    f"spike {min(sp):.0f}-{max(sp):.0f} (mean {statistics.mean(sp):.1f})  "
                    f"between {min(bt):.0f}-{max(bt):.0f} (mean {statistics.mean(bt):.1f})  "
                    f"detail {statistics.mean(shim[k]['detail'] for k in ks):.2f}"
                )

            def lower(f):
                return sum(f(arm["lcm"][p]) < f(arm["euler"][p]) for p in pairs)

            L.append(
                f"  LCM lower in: worst tenth {lower(lambda k: shim[k]['shimmer_p90'])} of {len(pairs)} pairs, "
                f"median {lower(lambda k: shim[k]['shimmer'])}, spike {lower(lambda k: ser[k][0])}, "
                f"detail {lower(lambda k: shim[k]['detail'])}"
            )
            per = []
            for case in sorted({c for c, _ in pairs}):
                e = [arm["euler"][p] for p in pairs if p[0] == case]
                l = [arm["lcm"][p] for p in pairs if p[0] == case]
                per.append(
                    f"case {case}: p90 {statistics.mean(shim[k]['shimmer_p90'] for k in e):.4f}/"
                    f"{statistics.mean(shim[k]['shimmer_p90'] for k in l):.4f}, luma "
                    f"{statistics.mean(lum[k] for k in e):.1f}/{statistics.mean(lum[k] for k in l):.1f}"
                )
            L.append("  per case Euler/LCM (worst tenth; mean luma in gray levels 0-255): " + "; ".join(per))
            L.append("")
    (DEST / "P90.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
